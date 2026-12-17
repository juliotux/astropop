# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Non-VizieR archive query backends for selected VizieR catalog adapters."""

from __future__ import annotations

import io
import typing as _t

import numpy as np
import requests
from astropy import units as _u
from astropy.coordinates import Angle, SkyCoord
from astropy.io import votable
from astropy.table import Table, vstack as _vstack

from ..logger import logger
from ._online_tools import _masked_to_float, _timeout_retry

_DEFAULT_TIMEOUT = 30.0
_DEFAULT_MAXREC = 100000
_MAST_PS1_PAGESIZE = 50000

_GSC242_BAND_MAP: dict[str, tuple[str, str]] = {
    'G': ('gaiaGMag', 'gaiaGMagErr'),
    'RP': ('gaiaRpMag', 'gaiaRpMagErr'),
    'BP': ('gaiaBpMag', 'gaiaBpMagErr'),
    'Bj': ('JpgMag', 'JpgMagErr'),
    'Fpg': ('FpgMag', 'FpgMagErr'),
    'Epg': ('EpgMag', 'EpgMagErr'),
    'Npg': ('NpgMag', 'NpgMagErr'),
    'U': ('UMag', 'UMagErr'),
    'B': ('BMag', 'BMagErr'),
    'V': ('VMag', 'VMagErr'),
    'u': ('SDSSuMag', 'SDSSuMagErr'),
    'g': ('SDSSgMag', 'SDSSgMagErr'),
    'r': ('SDSSrMag', 'SDSSrMagErr'),
    'i': ('SDSSiMag', 'SDSSiMagErr'),
    'z': ('SDSSzMag', 'SDSSzMagErr'),
    'y': ('PS1yMag', 'PS1yMagErr'),
    'J': ('tmassJMag', 'tmassJMagErr'),
    'H': ('tmassHMag', 'tmassHMagErr'),
    'Ks': ('tmassKsMag', 'tmassKsMagErr'),
    'Z': ('vistaZMag', 'vistaZMagErr'),
    'Y': ('vistaYMag', 'vistaYMagErr'),
    'W1': ('WISEw1Mag', 'WISEw1MagErr'),
    'W2': ('WISEw2Mag', 'WISEw2MagErr'),
    'W3': ('WISEw3Mag', 'WISEw3MagErr'),
    'W4': ('WISEw4Mag', 'WISEw4MagErr'),
    'FUV': ('FUVMag', 'FUVMagErr'),
    'NUV': ('NUVMag', 'NUVMagErr'),
}

_GAIA_SYNTPHOT_BAND_MAP: dict[str, str] = {
    'U': 'u_jkc_mag',
    'B': 'b_jkc_mag',
    'V': 'v_jkc_mag',
    'R': 'r_jkc_mag',
    'I': 'i_jkc_mag',
    'u': 'u_sdss_mag',
    'g': 'g_sdss_mag',
    'r': 'r_sdss_mag',
    'i': 'i_sdss_mag',
    'z': 'z_sdss_mag',
    'y': 'y_ps1_mag',
}


def _get_with_retry(
    url: str,
    params: _t.Mapping[str, _t.Any],
    timeout: float=_DEFAULT_TIMEOUT,
) -> requests.Response:
    """Perform an HTTP GET request with transient-error retries."""
    def _do_get() -> requests.Response:
        response = requests.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        return response

    return _timeout_retry(_do_get)


def _parse_votable_response(content: bytes) -> Table:
    """Parse a VOTable HTTP payload, checking IVOA status INFO elements."""
    vo_tree = votable.parse(io.BytesIO(content), verify='ignore')
    infos = list(vo_tree.infos)
    for resource in vo_tree.resources:
        infos.extend(resource.infos)

    for info in infos:
        name = str(info.name or '')
        value = str(info.value or '').strip()
        if name == 'Error' or (name == 'QUERY_STATUS' and value.upper() == 'ERROR'):
            detail = f'{value} {info.content or ""}'.strip()
            raise RuntimeError(f'Archive query error: {detail}')
        if name == 'QUERY_STATUS' and value.upper() == 'OVERFLOW':
            logger.warning('Archive query hit server row limit (OVERFLOW).')

    tables = list(vo_tree.iter_tables())
    if not tables:
        return Table()
    return tables[0].to_table(use_names_over_ids=True)


def _rename_columns(table: Table, mapping: _t.Mapping[str, str]) -> None:
    """Rename matching source columns in place."""
    for src, dst in mapping.items():
        if src in table.colnames and src != dst:
            table.rename_column(src, dst)


def _sort_by_separation(
    table: Table,
    center: SkyCoord,
    ra_col: str,
    dec_col: str,
) -> Table:
    """Sort query rows by angular separation from ``center`` and set ``_r``."""
    if len(table) == 0:
        return table
    coords = SkyCoord(table[ra_col], table[dec_col], unit=_u.deg)
    sep_arcmin = coords.separation(center).to(_u.arcmin)
    order = np.argsort(sep_arcmin.value)
    sorted_table = table[order]
    sorted_table['_r'] = sep_arcmin[order]
    return sorted_table


def _mask_sentinel(table: Table, colname: str, sentinel: float=-999.0) -> None:
    """Replace sentinel/non-finite numeric values with NaN in place."""
    if colname not in table.colnames or len(table) == 0:
        return
    vals = _masked_to_float(table[colname])
    invalid = ~np.isfinite(vals) | (vals <= sentinel)
    if np.any(invalid):
        vals = np.array(vals, dtype=float, copy=True)
        vals[invalid] = np.nan
    unit = getattr(table[colname], 'unit', None)
    table[colname] = vals * unit if unit is not None else vals


def _query_gsc242_stsci(
    center: SkyCoord,
    radius: Angle,
    filters: _t.Sequence[str] | None,
) -> Table:
    """Query GSC 2.4.2 via STScI GSSS IVOA ConeSearch."""
    response = _get_with_retry(
        'https://gsss.stsci.edu/webservices/vo/ConeSearch.aspx',
        params={
            'CAT': 'GSC242',
            'RA': f'{center.ra.deg:.8f}',
            'DEC': f'{center.dec.deg:.8f}',
            'SR': f'{radius.deg:.8f}',
        },
    )
    table = _parse_votable_response(response.content)
    if len(table) == 0:
        return table

    mapping = {
        'hstID': 'GSC2',
        'ra': 'RA_ICRS',
        'dec': 'DE_ICRS',
        'rapm': 'pmRA',
        'decpm': 'pmDE',
        'epoch': 'Epoch',
    }
    for band in filters or ():
        if band in _GSC242_BAND_MAP:
            mag_src, err_src = _GSC242_BAND_MAP[band]
            mapping[mag_src] = f'{band}mag'
            mapping[err_src] = f'e_{band}mag'

    _rename_columns(table, mapping)
    keep = ['GSC2', 'RA_ICRS', 'DE_ICRS', 'pmRA', 'pmDE', 'Epoch']
    for band in filters or ():
        keep.extend([f'{band}mag', f'e_{band}mag'])
    table = table[[c for c in keep if c in table.colnames]]
    return _sort_by_separation(table, center, 'RA_ICRS', 'DE_ICRS')


def _query_skymapper_tap(
    center: SkyCoord,
    radius: Angle,
    filters: _t.Sequence[str] | None,
) -> Table:
    """Query SkyMapper DR4 via the ANU/NCI TAP service."""
    cols = ['object_id', 'smss_j', 'raj2000', 'dej2000',
            'mean_epoch', 'flags', 'class_star']
    for band in filters or ():
        cols.extend([f'{band}_psf', f'e_{band}_psf'])
    query = (
        f'SELECT {", ".join(cols)} FROM dr4.master '
        f"WHERE 1=CONTAINS(POINT('ICRS', raj2000, dej2000), "
        f"CIRCLE('ICRS', {center.ra.deg:.8f}, {center.dec.deg:.8f}, "
        f'{radius.deg:.8f}))'
    )
    response = _get_with_retry(
        'https://api.skymapper.nci.org.au/public/tap/sync',
        params={
            'REQUEST': 'doQuery',
            'LANG': 'ADQL',
            'FORMAT': 'votable',
            'MAXREC': _DEFAULT_MAXREC,
            'QUERY': query,
        },
    )
    table = _parse_votable_response(response.content)
    if len(table) == 0:
        return table

    mapping = {
        'object_id': 'ObjectId',
        'smss_j': 'SMSS',
        'raj2000': 'RAICRS',
        'dej2000': 'DEICRS',
        'mean_epoch': 'EpMean',
        'class_star': 'ClassStar',
    }
    for band in filters or ():
        mapping[f'{band}_psf'] = f'{band}PSF'
        mapping[f'e_{band}_psf'] = f'e_{band}PSF'
    _rename_columns(table, mapping)
    return _sort_by_separation(table, center, 'RAICRS', 'DEICRS')


def _query_ps1_mast(
    center: SkyCoord,
    radius: Angle,
    filters: _t.Sequence[str] | None,
) -> Table:
    """Query Pan-STARRS DR1 via the STScI MAST catalog API."""
    cols = ['objID', 'raMean', 'decMean', 'epochMean',
            'qualityFlag', 'nDetections']
    for band in filters or ():
        cols.extend([f'{band}MeanPSFMag', f'{band}MeanPSFMagErr'])

    chunks: list[Table] = []
    page = 1
    while True:
        response = _get_with_retry(
            'https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr1/mean.csv',
            params={
                'ra': f'{center.ra.deg:.8f}',
                'dec': f'{center.dec.deg:.8f}',
                'radius': f'{radius.deg:.8f}',
                'pagesize': _MAST_PS1_PAGESIZE,
                'page': page,
                'columns': f'[{",".join(cols)}]',
            },
        )
        text = response.text.strip()
        if not text:
            break
        chunk = Table.read(io.BytesIO(text.encode('utf-8')), format='ascii.csv')
        if len(chunk) == 0:
            break
        chunks.append(chunk)
        if len(chunk) < _MAST_PS1_PAGESIZE:
            break
        page += 1

    if not chunks:
        return Table()
    table = chunks[0] if len(chunks) == 1 else _vstack(chunks)

    mapping = {
        'raMean': 'RAJ2000',
        'decMean': 'DEJ2000',
        'epochMean': 'Epoch',
        'qualityFlag': 'Qual',
        'nDetections': 'Nd',
    }
    for band in filters or ():
        mapping[f'{band}MeanPSFMag'] = f'{band}mag'
        mapping[f'{band}MeanPSFMagErr'] = f'e_{band}mag'
    _rename_columns(table, mapping)

    for coord_col in ('RAJ2000', 'DEJ2000'):
        table[coord_col].unit = _u.deg
    _mask_sentinel(table, 'Epoch')
    for band in filters or ():
        for mag_col in (f'{band}mag', f'e_{band}mag'):
            if mag_col in table.colnames:
                table[mag_col].unit = _u.mag
                _mask_sentinel(table, mag_col)

    return _sort_by_separation(table, center, 'RAJ2000', 'DEJ2000')


def _query_gaia_syntphot_esa(
    center: SkyCoord,
    radius: Angle,
    filters: _t.Sequence[str] | None,
) -> Table:
    """Query Gaia DR3 synthetic photometry via the ESA Gaia Archive TAP."""
    cols = ['g.source_id', 'g.ra', 'g.dec', 's.c_star']
    for band in filters or ():
        if band in _GAIA_SYNTPHOT_BAND_MAP:
            cols.append(f's.{_GAIA_SYNTPHOT_BAND_MAP[band]}')
    query = (
        f'SELECT {", ".join(cols)} '
        'FROM gaiadr3.gaia_source AS g '
        'JOIN gaiadr3.synthetic_photometry_gspc AS s USING(source_id) '
        f"WHERE 1=CONTAINS(POINT('ICRS', g.ra, g.dec), "
        f"CIRCLE('ICRS', {center.ra.deg:.8f}, {center.dec.deg:.8f}, "
        f'{radius.deg:.8f}))'
    )
    response = _get_with_retry(
        'https://gea.esac.esa.int/tap-server/tap/sync',
        params={
            'REQUEST': 'doQuery',
            'LANG': 'ADQL',
            'FORMAT': 'votable',
            'MAXREC': _DEFAULT_MAXREC,
            'QUERY': query,
        },
    )
    table = _parse_votable_response(response.content)
    if len(table) == 0:
        return table

    mapping = {
        'source_id': 'Source',
        'ra': 'RA_ICRS',
        'dec': 'DE_ICRS',
        'c_star': 'E(BP/RP)corr',
    }
    for band in filters or ():
        if band in _GAIA_SYNTPHOT_BAND_MAP:
            mapping[_GAIA_SYNTPHOT_BAND_MAP[band]] = f'{band}mag'
    _rename_columns(table, mapping)
    return _sort_by_separation(table, center, 'RA_ICRS', 'DE_ICRS')


_BackendFn = _t.Callable[[SkyCoord, Angle, _t.Sequence[str] | None], Table]

_ALTERNATIVE_BACKENDS: dict[str, tuple[str, _BackendFn]] = {
    'gsc242': ('STScI GSSS GSC 2.4.2 ConeSearch', _query_gsc242_stsci),
    'skymapper': ('ANU SkyMapper DR4 TAP', _query_skymapper_tap),
    'ps1': ('STScI MAST Pan-STARRS DR1 API', _query_ps1_mast),
    'gaia_syntphot': ('ESA Gaia Archive TAP', _query_gaia_syntphot_esa),
}


def has_alternative_backend(catalog_name: str) -> bool:
    """Return True if a bundled catalog has a configured non-VizieR fallback."""
    return catalog_name in _ALTERNATIVE_BACKENDS


def alternative_backend_name(catalog_name: str) -> str | None:
    """Return the human-readable alternative archive label, if configured."""
    entry = _ALTERNATIVE_BACKENDS.get(catalog_name)
    return None if entry is None else entry[0]


def query_alternative_backend(
    catalog_name: str,
    center: SkyCoord,
    radius: Angle,
    filters: _t.Sequence[str] | None=None,
) -> Table:
    """Query the non-VizieR archive backend for ``catalog_name``."""
    entry = _ALTERNATIVE_BACKENDS.get(catalog_name)
    if entry is None:
        raise ValueError(
            f'No alternative backend available for catalog {catalog_name!r}.'
        )
    _, query_fn = entry
    return query_fn(center, radius, filters)
