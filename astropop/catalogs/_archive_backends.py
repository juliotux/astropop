# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Non-VizieR archive query backends for selected VizieR catalog adapters."""

from __future__ import annotations

import io
import typing as _t

import numpy as np
import requests
from astroquery.exceptions import (RemoteServiceError, TableParseError,
                                   TimeoutError as AstroqueryTimeoutError)
from astropy import units as _u
from astropy.coordinates import Angle, SkyCoord
from astropy.io import votable
from astropy.table import Table, vstack as _vstack

from ..logger import logger
from ._sources_catalog import EmptyCatalogError
from ._online_tools import (_append_unique_columns, _coord_deg, _masked_to_float,
                            _masked_to_int, _timeout_retry, _vizier_available_columns,
                            _vizier_query_region)

_DEFAULT_TIMEOUT = 30.0
_DEFAULT_MAXREC = 100000
_MAST_PS1_PAGESIZE = 50000

_ESA_GAIA_TAP_URL = 'https://gea.esac.esa.int/tap-server/tap/sync'
_GAVO_TAP_URL = 'https://dc.g-vo.org/tap/sync'
_IRSA_TAP_URL = 'https://irsa.ipac.caltech.edu/TAP/sync'
_SDSS16_SKYSERVER_URL = 'https://skyserver.sdss.org/dr16/SkyServerWS/SearchTools/SqlSearch'
_SKYMAPPER_TAP_URL = 'https://api.skymapper.nci.org.au/public/tap/sync'
_GSC242_SCS_URL = 'https://gsss.stsci.edu/webservices/vo/ConeSearch.aspx'
_MAST_PS1_URL = 'https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr1/mean.csv'
_MAST_PS1_METADATA_URL = (
    'https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr1/mean/metadata.json'
)

_APASS9_BAND_MAP: dict[str, tuple[str, str, str, str]] = {
    'B': ('bmag', 'e_bmag', 'Bmag', 'e_Bmag'), 'V': ('vmag', 'e_vmag', 'Vmag', 'e_Vmag'),
    'g_': ('g_mag', 'e_g_mag', "g'mag", "e_g'mag"),
    'r_': ('r_mag', 'e_r_mag', "r'mag", "e_r'mag"),
    'i_': ('i_mag', 'e_i_mag', "i'mag", "e_i'mag")
}

_WISE_BAND_MAP: dict[str, tuple[str, str]] = {
    'W1': ('w1mpro', 'w1sigmpro'), 'W2': ('w2mpro', 'w2sigmpro'),
    'W3': ('w3mpro', 'w3sigmpro'), 'W4': ('w4mpro', 'w4sigmpro'),
    'J': ('j_m_2mass', 'j_msig_2mass'), 'H': ('h_m_2mass', 'h_msig_2mass'),
    'K': ('k_m_2mass', 'k_msig_2mass')
}

_UCAC4_BAND_MAP: dict[str, tuple[str, str]] = {
    'J': ('magj', 'sigmagj'), 'H': ('magh', 'sigmagh'), 'K': ('magk_s', 'sigmagk_s'),
    'B': ('magb', 'sigmagb'), 'V': ('magv', 'sigmagv'),
    'g': ('magg', 'sigmagg'), 'r': ('magr', 'sigmagr'), 'i': ('magi', 'sigmagi')
}

_UCAC5_BAND_MAP: dict[str, str] = {
    'G': 'gmag', 'R': 'rmag', 'J': 'jmag', 'H': 'hmag', 'K': 'kmag', 'f.': 'umag'
}

_GSC242_BAND_MAP: dict[str, tuple[str, str]] = {
    'G': ('gaiaGMag', 'gaiaGMagErr'), 'RP': ('gaiaRpMag', 'gaiaRpMagErr'),
    'BP': ('gaiaBpMag', 'gaiaBpMagErr'), 'Bj': ('JpgMag', 'JpgMagErr'),
    'Fpg': ('FpgMag', 'FpgMagErr'), 'Epg': ('EpgMag', 'EpgMagErr'),
    'Npg': ('NpgMag', 'NpgMagErr'), 'U': ('UMag', 'UMagErr'),
    'B': ('BMag', 'BMagErr'), 'V': ('VMag', 'VMagErr'),
    'u': ('SDSSuMag', 'SDSSuMagErr'), 'g': ('SDSSgMag', 'SDSSgMagErr'),
    'r': ('SDSSrMag', 'SDSSrMagErr'), 'i': ('SDSSiMag', 'SDSSiMagErr'),
    'z': ('SDSSzMag', 'SDSSzMagErr'), 'y': ('PS1yMag', 'PS1yMagErr'),
    'J': ('tmassJMag', 'tmassJMagErr'), 'H': ('tmassHMag', 'tmassHMagErr'),
    'Ks': ('tmassKsMag', 'tmassKsMagErr'), 'Z': ('vistaZMag', 'vistaZMagErr'),
    'Y': ('vistaYMag', 'vistaYMagErr'), 'W1': ('WISEw1Mag', 'WISEw1MagErr'),
    'W2': ('WISEw2Mag', 'WISEw2MagErr'), 'W3': ('WISEw3Mag', 'WISEw3MagErr'),
    'W4': ('WISEw4Mag', 'WISEw4MagErr'), 'FUV': ('FUVMag', 'FUVMagErr'),
    'NUV': ('NUVMag', 'NUVMagErr')
}

_GAIA_SYNTPHOT_BAND_MAP: dict[str, str] = {
    'U': 'u_jkc_mag', 'B': 'b_jkc_mag', 'V': 'v_jkc_mag', 'R': 'r_jkc_mag',
    'I': 'i_jkc_mag', 'u': 'u_sdss_mag', 'g': 'g_sdss_mag', 'r': 'r_sdss_mag',
    'i': 'i_sdss_mag', 'z': 'z_sdss_mag', 'y': 'y_ps1_mag'
}


def _get_with_retry(url: str, params: _t.Mapping[str, _t.Any],
                    timeout: float=_DEFAULT_TIMEOUT) -> requests.Response:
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
            detail = f"{value} {info.content or ''}".strip()
            raise RuntimeError(f'Archive query error: {detail}')
        if name == 'QUERY_STATUS' and value.upper() == 'OVERFLOW':
            logger.warning('Archive query hit server row limit (OVERFLOW).')

    tables = list(vo_tree.iter_tables())
    if not tables:
        return Table()
    return tables[0].to_table(use_names_over_ids=True)


def _query_tap_votable(url: str, query: str) -> Table:
    """Execute a synchronous ADQL query and parse the VOTable response."""
    response = _get_with_retry(
        url,
        params={'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'votable',
                'MAXREC': _DEFAULT_MAXREC, 'QUERY': query}
    )
    return _parse_votable_response(response.content)


def _rename_columns(table: Table, mapping: _t.Mapping[str, str]) -> None:
    """Rename matching source columns in place."""
    for src, dst in mapping.items():
        if src in table.colnames and src != dst and dst not in table.colnames:
            table.rename_column(src, dst)


def _sort_by_separation(table: Table, center: SkyCoord, ra_col: str, dec_col: str) -> Table:
    """Sort query rows by angular separation from ``center`` and set ``_r``."""
    if len(table) == 0:
        return table
    ra_unit = getattr(table[ra_col], 'unit', None) or _u.deg
    coords = SkyCoord(table[ra_col], table[dec_col], unit=ra_unit)
    sep_arcmin = coords.separation(center).to(_u.arcmin)
    order = np.argsort(sep_arcmin.value)
    sorted_table = table[order]
    sorted_table['_r'] = sep_arcmin[order]  # type: ignore[index]
    return sorted_table  # type: ignore[return-value]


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


def _query_gsc242_stsci(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                        extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query GSC 2.4.2 via STScI GSSS IVOA ConeSearch."""
    ra_deg, dec_deg = _coord_deg(center)
    response = _get_with_retry(
        _GSC242_SCS_URL,
        params={'CAT': 'GSC242', 'RA': f'{ra_deg:.8f}',
                'DEC': f'{dec_deg:.8f}', 'SR': f'{radius.deg:.8f}'}
    )
    table = _parse_votable_response(response.content)
    if len(table) == 0:
        return table

    mapping = {'hstID': 'GSC2', 'ra': 'RA_ICRS', 'dec': 'DE_ICRS',
               'rapm': 'pmRA', 'decpm': 'pmDE', 'epoch': 'Epoch'}
    for band in filters or ():
        if band in _GSC242_BAND_MAP:
            mag_src, err_src = _GSC242_BAND_MAP[band]
            mapping[mag_src] = f'{band}mag'
            mapping[err_src] = f'e_{band}mag'

    _rename_columns(table, mapping)
    keep = ['GSC2', 'RA_ICRS', 'DE_ICRS', 'pmRA', 'pmDE', 'Epoch']
    for band in filters or ():
        keep.extend([f'{band}mag', f'e_{band}mag'])
    keep = _append_unique_columns(keep, extra_columns)
    sub_table = table[[c for c in keep if c in table.colnames]]
    return _sort_by_separation(sub_table, center, 'RA_ICRS', 'DE_ICRS')  # type: ignore[arg-type]


def _query_skymapper_tap(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                         extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query SkyMapper DR4 via the ANU/NCI TAP service."""
    cols = ['object_id', 'smss_j', 'raj2000', 'dej2000', 'mean_epoch', 'flags', 'class_star']
    for band in filters or ():
        cols.extend([f'{band}_psf', f'e_{band}_psf'])
    cols = _append_unique_columns(cols, extra_columns)
    ra_deg, dec_deg = _coord_deg(center)
    query = (
        f"SELECT {', '.join(cols)} FROM dr4.master "
        f"WHERE 1=CONTAINS(POINT('ICRS', raj2000, dej2000), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius.deg:.8f}))"
    )
    table = _query_tap_votable(_SKYMAPPER_TAP_URL, query)
    if len(table) == 0:
        return table

    mapping = {'object_id': 'ObjectId', 'smss_j': 'SMSS', 'raj2000': 'RAICRS',
               'dej2000': 'DEICRS', 'mean_epoch': 'EpMean', 'class_star': 'ClassStar'}
    for band in filters or ():
        mapping[f'{band}_psf'] = f'{band}PSF'
        mapping[f'e_{band}_psf'] = f'e_{band}PSF'
    _rename_columns(table, mapping)
    return _sort_by_separation(table, center, 'RAICRS', 'DEICRS')


def _query_ps1_mast(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                    extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query Pan-STARRS DR1 via the STScI MAST catalog API."""
    cols = ['objID', 'raMean', 'decMean', 'epochMean',
            'qualityFlag', 'nDetections']
    for band in filters or ():
        cols.extend([f'{band}MeanPSFMag', f'{band}MeanPSFMagErr'])
    cols = _append_unique_columns(cols, extra_columns)

    ra_deg, dec_deg = _coord_deg(center)
    chunks: list[Table] = []
    page = 1
    while True:
        response = _get_with_retry(
            _MAST_PS1_URL,
            params={
                'ra': f'{ra_deg:.8f}',
                'dec': f'{dec_deg:.8f}',
                'radius': f'{radius.deg:.8f}',
                'pagesize': _MAST_PS1_PAGESIZE, 'page': page,
                'columns': f"[{','.join(cols)}]"
            }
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

    mapping = {'raMean': 'RAJ2000', 'decMean': 'DEJ2000', 'epochMean': 'Epoch',
               'qualityFlag': 'Qual', 'nDetections': 'Nd'}
    for band in filters or ():
        mapping[f'{band}MeanPSFMag'] = f'{band}mag'
        mapping[f'{band}MeanPSFMagErr'] = f'e_{band}mag'
    _rename_columns(table, mapping)

    for coord_col in ('RAJ2000', 'DEJ2000'):
        table[coord_col].unit = _u.deg  # type: ignore[union-attr]
    _mask_sentinel(table, 'Epoch')
    for band in filters or ():
        for mag_col in (f'{band}mag', f'e_{band}mag'):
            if mag_col in table.colnames:
                table[mag_col].unit = _u.mag  # type: ignore[union-attr]
                _mask_sentinel(table, mag_col)

    return _sort_by_separation(table, center, 'RAJ2000', 'DEJ2000')


def _query_gaia_syntphot_esa(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                             extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query Gaia DR3 synthetic photometry via the ESA Gaia Archive TAP."""
    cols = ['g.source_id', 'g.ra', 'g.dec', 's.c_star']
    for band in filters or ():
        if band in _GAIA_SYNTPHOT_BAND_MAP:
            cols.append(f's.{_GAIA_SYNTPHOT_BAND_MAP[band]}')
    existing_bare = {c.split('.')[-1] for c in cols}
    for col in extra_columns or ():
        if col in existing_bare or col in cols:
            continue
        cols.append(col if '.' in col else f's.{col}')
    ra_deg, dec_deg = _coord_deg(center)
    query = (
        f"SELECT {', '.join(cols)} FROM gaiadr3.gaia_source AS g "
        'JOIN gaiadr3.synthetic_photometry_gspc AS s USING(source_id) '
        f"WHERE 1=CONTAINS(POINT('ICRS', g.ra, g.dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius.deg:.8f}))"
    )
    table = _query_tap_votable(_ESA_GAIA_TAP_URL, query)
    if len(table) == 0:
        return table

    mapping = {'source_id': 'Source', 'ra': 'RA_ICRS', 'dec': 'DE_ICRS', 'c_star': 'E(BP/RP)corr'}
    for band in filters or ():
        if band in _GAIA_SYNTPHOT_BAND_MAP:
            mapping[_GAIA_SYNTPHOT_BAND_MAP[band]] = f'{band}mag'
    _rename_columns(table, mapping)
    return _sort_by_separation(table, center, 'RA_ICRS', 'DE_ICRS')


def query_gaiadr3_esa(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None=None,
                      max_g_mag: float | None=None, extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query Gaia DR3 via the ESA Gaia Archive TAP service."""
    cols = ['source_id', 'designation', 'ra', 'dec', 'pmra', 'pmdec', 'parallax',
            'parallax_error', 'radial_velocity', 'radial_velocity_error',
            'phot_variable_flag', 'non_single_star', 'in_galaxy_candidates',
            'in_qso_candidates', 'duplicated_source']
    bands = list(filters or ())
    for band in bands:
        b = band.lower()
        cols.extend([f'phot_{b}_mean_mag', f'phot_{b}_mean_flux_over_error'])
    cols = _append_unique_columns(cols, extra_columns)

    ra_deg, dec_deg = _coord_deg(center)
    where = (
        f"1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, "
        f'{radius.deg:.8f}))'
    )
    if max_g_mag is not None:
        where += f' AND phot_g_mean_mag < {float(max_g_mag)}'

    table = _query_tap_votable(
        _ESA_GAIA_TAP_URL,
        f"SELECT {', '.join(cols)} FROM gaiadr3.gaia_source WHERE {where}"
    )
    if len(table) == 0:
        return table

    mapping = {
        'source_id': 'Source', 'designation': 'DR3Name', 'ra': 'RA_ICRS', 'dec': 'DE_ICRS',
        'pmra': 'pmRA', 'pmdec': 'pmDE', 'parallax': 'Plx', 'parallax_error': 'e_Plx',
        'radial_velocity': 'RV', 'radial_velocity_error': 'e_RV',
        'phot_variable_flag': 'VarFlag', 'non_single_star': 'NSS',
        'in_galaxy_candidates': 'Gal', 'in_qso_candidates': 'QSO', 'duplicated_source': 'Dup'
    }
    for band in bands:
        b = band.lower()
        mapping[f'phot_{b}_mean_mag'] = f'{band}mag'
    _rename_columns(table, mapping)

    mag_coeff = 2.5 / np.log(10.0)
    for band in bands:
        snr_col = f'phot_{band.lower()}_mean_flux_over_error'
        if snr_col in table.colnames:
            snr = _masked_to_float(table[snr_col])
            err = np.full(len(table), np.nan, dtype=float)
            valid = snr > 0
            err[valid] = mag_coeff / snr[valid]
            table[f'e_{band}mag'] = err * _u.mag
            table.remove_column(snr_col)

    return _sort_by_separation(table, center, 'RA_ICRS', 'DE_ICRS')


def _query_apass9_esa(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                      extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query APASS DR9 via the ESA Gaia Archive TAP (``external.apassdr9``)."""
    cols = ['raj2000', 'dej2000']
    mapping = {'raj2000': 'RAJ2000', 'dej2000': 'DEJ2000'}
    for band in filters or ():
        if band in _APASS9_BAND_MAP:
            mag_src, err_src, mag_dst, err_dst = _APASS9_BAND_MAP[band]
            cols.extend([mag_src, err_src])
            mapping[mag_src] = mag_dst
            mapping[err_src] = err_dst
    cols = _append_unique_columns(cols, extra_columns)

    ra_deg, dec_deg = _coord_deg(center)
    query = (
        f"SELECT {', '.join(cols)} FROM external.apassdr9 "
        f"WHERE 1=CONTAINS(POINT('ICRS', raj2000, dej2000), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius.deg:.8f}))"
    )
    table = _query_tap_votable(_ESA_GAIA_TAP_URL, query)
    if len(table) == 0:
        return table
    _rename_columns(table, mapping)
    return _sort_by_separation(table, center, 'RAJ2000', 'DEJ2000')


def _query_tycho2_esa(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                      extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query Tycho-2 via the ESA Gaia Archive TAP (``public.tycho2``)."""
    cols = ['tyc1', 'tyc2', 'tyc3', 'ra', 'dec', 'ra_mdeg', 'de_mdeg', 'pm_ra', 'pm_de']
    mapping = {'ra_mdeg': 'RAmdeg', 'de_mdeg': 'DEmdeg', 'pm_ra': 'pmRA', 'pm_de': 'pmDE'}
    for band in filters or ():
        if band in ('BT', 'VT'):
            b = band.lower()
            cols.extend([f'{b}_mag', f'e_{b}_mag'])
            mapping[f'{b}_mag'] = f'{band}mag'
            mapping[f'e_{b}_mag'] = f'e_{band}mag'
    cols = _append_unique_columns(cols, extra_columns)

    ra_deg, dec_deg = _coord_deg(center)
    query = (
        f"SELECT {', '.join(cols)} FROM public.tycho2 "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius.deg:.8f}))"
    )
    table = _query_tap_votable(_ESA_GAIA_TAP_URL, query)
    if len(table) == 0:
        return table

    for mean_col, fallback_col in (('ra_mdeg', 'ra'), ('de_mdeg', 'dec')):
        vals = _masked_to_float(table[mean_col])
        missing = ~np.isfinite(vals)
        if np.any(missing):
            vals[missing] = _masked_to_float(table[fallback_col])[missing]
        table[mean_col] = vals * _u.deg
    requested_extra = set(extra_columns or ())
    drop_cols = [c for c in ('ra', 'dec') if c not in requested_extra]
    if drop_cols:
        table.remove_columns(drop_cols)

    for idx_col in ('tyc1', 'tyc2', 'tyc3'):
        table[idx_col.upper()] = _masked_to_int(table[idx_col], dtype=np.int32)
        if idx_col not in requested_extra:
            table.remove_column(idx_col)

    _rename_columns(table, mapping)
    return _sort_by_separation(table, center, 'RAmdeg', 'DEmdeg')


def _query_hip_esa(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                   extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query Hipparcos New Reduction via the ESA Gaia Archive TAP."""
    cols = ['hip', 'ra_rad', 'de_rad', 'pm_ra', 'pm_de', 'plx', 'e_plx', 'sn', 'f2']
    mapping = {'hip': 'HIP', 'ra_rad': 'RArad', 'de_rad': 'DErad', 'pm_ra': 'pmRA',
               'pm_de': 'pmDE', 'plx': 'Plx', 'e_plx': 'e_Plx', 'sn': 'Sn', 'f2': 'F2'}
    if filters and 'Hp' in filters:
        cols.extend(['hp_mag', 'e_hp_mag'])
        mapping['hp_mag'] = 'Hpmag'
        mapping['e_hp_mag'] = 'e_Hpmag'
    cols = _append_unique_columns(cols, extra_columns)

    ra_deg, dec_deg = _coord_deg(center)
    query = (
        f"SELECT {', '.join(cols)} FROM public.hipparcos_newreduction "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius.deg:.8f}))"
    )
    table = _query_tap_votable(_ESA_GAIA_TAP_URL, query)
    if len(table) == 0:
        return table
    _rename_columns(table, mapping)
    return _sort_by_separation(table, center, 'RArad', 'DErad')


def _query_twomass_irsa(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                        extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query the 2MASS Point Source Catalog via NASA/IPAC IRSA TAP."""
    cols = ['designation', 'ra', 'dec', 'jdate']
    mapping = {'designation': '_2MASS', 'ra': 'RAJ2000', 'dec': 'DEJ2000', 'jdate': 'JD'}
    for band in filters or ():
        b = band.lower()
        if b in ('j', 'h', 'k'):
            cols.extend([f'{b}_m', f'{b}_msigcom'])
            mapping[f'{b}_m'] = f'{band}mag'
            mapping[f'{b}_msigcom'] = f'e_{band}mag'
    cols = _append_unique_columns(cols, extra_columns)

    ra_deg, dec_deg = _coord_deg(center)
    query = (
        f"SELECT {', '.join(cols)} FROM fp_psc "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius.deg:.8f}))"
    )
    table = _query_tap_votable(_IRSA_TAP_URL, query)
    if len(table) == 0:
        return table

    _rename_columns(table, mapping)
    return _sort_by_separation(table, center, 'RAJ2000', 'DEJ2000')


def _query_wise_irsa_table(table_name: str, id_col: str, center: SkyCoord, radius: Angle,
                           filters: _t.Sequence[str] | None, *, include_pm: bool=False,
                           extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query WISE or AllWISE tables via NASA/IPAC IRSA TAP."""
    cols = ['designation', 'ra', 'dec']
    mapping = {'designation': id_col, 'ra': 'RAJ2000', 'dec': 'DEJ2000'}
    if include_pm:
        cols.extend(['pmra', 'pmdec'])
        mapping['pmra'] = 'pmRA'
        mapping['pmdec'] = 'pmDE'
    for band in filters or ():
        if band in _WISE_BAND_MAP:
            mag_src, err_src = _WISE_BAND_MAP[band]
            cols.extend([mag_src, err_src])
            mapping[mag_src] = f'{band}mag'
            mapping[err_src] = f'e_{band}mag'
    cols = _append_unique_columns(cols, extra_columns)

    ra_deg, dec_deg = _coord_deg(center)
    query = (
        f"SELECT {', '.join(cols)} FROM {table_name} "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius.deg:.8f}))"
    )
    table = _query_tap_votable(_IRSA_TAP_URL, query)
    if len(table) == 0:
        return table
    _rename_columns(table, mapping)
    return _sort_by_separation(table, center, 'RAJ2000', 'DEJ2000')


def _query_wise_irsa(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                     extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query WISE All-Sky via NASA/IPAC IRSA TAP."""
    return _query_wise_irsa_table('allsky_4band_p3as_psd', 'WISE', center, radius, filters,
                                  extra_columns=extra_columns)


def _query_allwise_irsa(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                        extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query AllWISE via NASA/IPAC IRSA TAP."""
    return _query_wise_irsa_table('allwise_p3as_psd', 'AllWISE', center, radius, filters,
                                  include_pm=True, extra_columns=extra_columns)


def _convert_deg_yr_to_mas_yr(table: Table, cols: _t.Sequence[str]) -> None:
    """Convert proper-motion columns from deg/yr (GAVO TAP) to mas/yr."""
    for col in cols:
        if col in table.colnames:
            table[col] = (_masked_to_float(table[col]) * 3600000.0) * (_u.mas / _u.yr)


def _query_ucac4_gavo(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                      extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query UCAC4 via GAVO Data Center TAP (``ucac4.main``)."""
    cols = ['ucacid', 'raj2000', 'dej2000', 'pmra', 'pmde', 'cepra']
    mapping = {'ucacid': 'UCAC4', 'raj2000': 'RAJ2000', 'dej2000': 'DEJ2000',
               'pmra': 'pmRA', 'pmde': 'pmDE', 'cepra': 'EpRA'}
    for band in filters or ():
        if band in _UCAC4_BAND_MAP:
            mag_src, err_src = _UCAC4_BAND_MAP[band]
            cols.extend([mag_src, err_src])
            mapping[mag_src] = f'{band}mag'
            mapping[err_src] = f'e_{band}mag'
    cols = _append_unique_columns(cols, extra_columns)

    ra_deg, dec_deg = _coord_deg(center)
    query = (
        f"SELECT {', '.join(cols)} FROM ucac4.main "
        f"WHERE 1=CONTAINS(POINT('ICRS', raj2000, dej2000), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius.deg:.8f}))"
    )
    table = _query_tap_votable(_GAVO_TAP_URL, query)
    if len(table) == 0:
        return table
    lower_cols = {c.lower(): c for c in table.colnames}
    resolved_mapping = {lower_cols[k.lower()]: v for k, v in mapping.items()
                        if k.lower() in lower_cols}
    _rename_columns(table, resolved_mapping)
    _convert_deg_yr_to_mas_yr(table, ('pmRA', 'pmDE'))
    return _sort_by_separation(table, center, 'RAJ2000', 'DEJ2000')


def _query_ucac5_gavo(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                      extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query UCAC5 via GAVO Data Center TAP (``ucac5.main``)."""
    cols = ['source_id', 'ra', 'dec', 'pmra', 'pmde']
    mapping = {'source_id': 'SrcIDgaia', 'ra': 'RAgaia', 'dec': 'DEgaia',
               'pmra': 'pmRA', 'pmde': 'pmDE'}
    for band in filters or ():
        if band in _UCAC5_BAND_MAP:
            mag_src = _UCAC5_BAND_MAP[band]
            cols.append(mag_src)
            mapping[mag_src] = 'f.mag' if band == 'f.' else f'{band}mag'
    cols = _append_unique_columns(cols, extra_columns)

    ra_deg, dec_deg = _coord_deg(center)
    query = (
        f"SELECT {', '.join(cols)} FROM ucac5.main "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius.deg:.8f}))"
    )
    table = _query_tap_votable(_GAVO_TAP_URL, query)
    if len(table) == 0:
        return table
    _rename_columns(table, mapping)
    _convert_deg_yr_to_mas_yr(table, ('pmRA', 'pmDE'))
    return _sort_by_separation(table, center, 'RAgaia', 'DEgaia')


def _query_sdss16_skyserver(center: SkyCoord, radius: Angle, filters: _t.Sequence[str] | None,
                            extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query SDSS DR16 via the SDSS SkyServer SQL Search API."""
    cols = ['p.objID', 'p.ra', 'p.dec', 'p.mjd', 'p.mode',
            'p.type AS class', 'p.clean', 'p.flags']
    mapping = {'ra': 'RA_ICRS', 'dec': 'DE_ICRS', 'mjd': 'MJD'}
    for band in filters or ():
        if band in ('u', 'g', 'r', 'i', 'z'):
            cols.extend([f'p.psfMag_{band}', f'p.psfMagErr_{band}'])
            mapping[f'psfMag_{band}'] = f'{band}pmag'
            mapping[f'psfMagErr_{band}'] = f'e_{band}pmag'
    for col in extra_columns or ():
        col_ref = col if '.' in col else f'p.{col}'
        if col_ref not in cols:
            cols.append(col_ref)

    ra_deg, dec_deg = _coord_deg(center)
    radius_arcmin = float(radius.to_value(_u.arcmin))  # type: ignore[arg-type]
    sql = (
        f"SELECT {', '.join(cols)} FROM PhotoPrimary AS p "
        f"JOIN dbo.fGetNearbyObjEq({ra_deg:.8f}, {dec_deg:.8f}, {radius_arcmin:.8f}) AS n "
        'ON p.objID = n.objID'
    )
    response = _get_with_retry(_SDSS16_SKYSERVER_URL, params={'cmd': sql, 'format': 'csv'})
    lines = [ln for ln in response.text.splitlines() if ln.strip() and not ln.startswith('#')]
    if len(lines) <= 1:
        return Table()
    table = Table.read(io.BytesIO('\n'.join(lines).encode('utf-8')), format='ascii.csv')

    _rename_columns(table, mapping)
    for coord_col in ('RA_ICRS', 'DE_ICRS'):
        table[coord_col].unit = _u.deg  # type: ignore[union-attr]
    for band in filters or ():
        for mag_col in (f'{band}pmag', f'e_{band}pmag'):
            if mag_col in table.colnames:
                table[mag_col].unit = _u.mag  # type: ignore[union-attr]
                _mask_sentinel(table, mag_col)
    return _sort_by_separation(table, center, 'RA_ICRS', 'DE_ICRS')


_BackendFn = _t.Callable[[SkyCoord, Angle, _t.Sequence[str] | None, _t.Sequence[str] | None], Table]

_ALTERNATIVE_BACKENDS: dict[str, tuple[str, _BackendFn]] = {
    'gaiadr3': (
        'ESA Gaia Archive TAP',
        lambda center, radius, filters=None, extra_columns=None: (
            query_gaiadr3_esa(center, radius, filters, extra_columns=extra_columns)
        )
    ),
    'gsc242': ('STScI GSSS GSC 2.4.2 ConeSearch', _query_gsc242_stsci),
    'skymapper': ('ANU SkyMapper DR4 TAP', _query_skymapper_tap),
    'ps1': ('STScI MAST Pan-STARRS DR1 API', _query_ps1_mast),
    'gaia_syntphot': ('ESA Gaia Archive TAP', _query_gaia_syntphot_esa),
    'apass9': ('ESA Gaia Archive TAP (APASS DR9)', _query_apass9_esa),
    'tycho2': ('ESA Gaia Archive TAP (Tycho-2)', _query_tycho2_esa),
    'hip': ('ESA Gaia Archive TAP (Hipparcos-2)', _query_hip_esa),
    'twomass': ('NASA/IPAC IRSA 2MASS TAP', _query_twomass_irsa),
    'wise': ('NASA/IPAC IRSA WISE TAP', _query_wise_irsa),
    'allwise': ('NASA/IPAC IRSA AllWISE TAP', _query_allwise_irsa),
    'ucac4': ('GAVO Data Center TAP (UCAC4)', _query_ucac4_gavo),
    'ucac5': ('GAVO Data Center TAP (UCAC5)', _query_ucac5_gavo),
    'sdss16': ('SDSS DR16 SkyServer SQL API', _query_sdss16_skyserver)
}

_VIZIER_FALLBACK_ERRORS = (TimeoutError, AstroqueryTimeoutError, requests.exceptions.RequestException,
                           TableParseError, RemoteServiceError)


def validate_backend(backend: str, catalog_name: str) -> _t.Literal['auto', 'vizier', 'alternative']:
    """Validate backend mode selection for a catalog adapter."""
    if backend not in ('auto', 'vizier', 'alternative'):
        raise ValueError(f'Unknown backend {backend!r}. Expected "auto", "vizier", or "alternative".')
    if backend == 'alternative' and not has_alternative_backend(catalog_name):
        raise ValueError(f'No alternative backend available for catalog {catalog_name!r}.')
    return _t.cast(_t.Literal['auto', 'vizier', 'alternative'], backend)


def query_with_vizier_fallback(catalog_name: str, backend: str, vizier_client: _t.Any,
                               center: SkyCoord, radius: Angle,
                               alternative_fn: _t.Callable[[], Table], *,
                               empty_error: str='An error occured during online query.') -> Table:
    """Query VizieR first and optionally fall back to alternative backend."""
    if backend == 'alternative':
        return alternative_fn()

    can_fallback = backend == 'auto' and has_alternative_backend(catalog_name)
    try:
        q = _vizier_query_region(vizier_client, center, radius)
    except _VIZIER_FALLBACK_ERRORS as exc:
        if not can_fallback:
            raise
        logger.warning('VizieR query failed for %r (%s); falling back to %s.',
                       catalog_name, exc, alternative_backend_name(catalog_name))
        return alternative_fn()

    if q is not None and len(q) > 0:
        return q[0]

    if can_fallback:
        logger.warning('VizieR returned no rows for %r; falling back to %s.',
                       catalog_name, alternative_backend_name(catalog_name))
        return alternative_fn()

    if q is not None:
        raise EmptyCatalogError(
            f'No sources found in {catalog_name!r} for the requested region.'
        )

    raise RuntimeError(empty_error)


def has_alternative_backend(catalog_name: str) -> bool:
    """Return True if a bundled catalog has a non-VizieR fallback."""
    return catalog_name in _ALTERNATIVE_BACKENDS


def alternative_backend_name(catalog_name: str) -> str | None:
    """Return the human-readable alternative archive label, if configured."""
    entry = _ALTERNATIVE_BACKENDS.get(catalog_name)
    return None if entry is None else entry[0]


_TAP_SCHEMA_TABLES: dict[str, tuple[str, str]] = {
    'gaiadr3': (_ESA_GAIA_TAP_URL, 'gaiadr3.gaia_source'),
    'gaia_syntphot': (_ESA_GAIA_TAP_URL, 'gaiadr3.synthetic_photometry_gspc'),
    'apass9': (_ESA_GAIA_TAP_URL, 'external.apassdr9'),
    'tycho2': (_ESA_GAIA_TAP_URL, 'public.tycho2'),
    'hip': (_ESA_GAIA_TAP_URL, 'public.hipparcos_newreduction'),
    'skymapper': (_SKYMAPPER_TAP_URL, 'dr4.master'),
    'twomass': (_IRSA_TAP_URL, 'fp_psc'),
    'wise': (_IRSA_TAP_URL, 'allsky_4band_p3as_psd'),
    'allwise': (_IRSA_TAP_URL, 'allwise_p3as_psd'),
    'ucac4': (_GAVO_TAP_URL, 'ucac4.main'),
    'ucac5': (_GAVO_TAP_URL, 'ucac5.main')
}


def alternative_available_columns(catalog_name: str) -> list[str]:
    """Return available column names from the non-VizieR archive backend."""
    if not has_alternative_backend(catalog_name):
        raise ValueError(f'No alternative backend available for catalog {catalog_name!r}.')
    if catalog_name in _TAP_SCHEMA_TABLES:
        url, table_name = _TAP_SCHEMA_TABLES[catalog_name]
        table = _query_tap_votable(
            url, f"SELECT column_name FROM tap_schema.columns WHERE table_name = '{table_name}'"
        )
        cols = [str(name) for name in table['column_name']]
        if catalog_name == 'gaia_syntphot':
            return _append_unique_columns(['ra', 'dec'], cols)
        return cols

    if catalog_name == 'sdss16':
        response = _get_with_retry(
            _SDSS16_SKYSERVER_URL,
            params={'cmd': "SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='PhotoPrimary'",
                    'format': 'csv'}
        )
        lines = [ln.strip() for ln in response.text.splitlines() if ln.strip() and not ln.startswith('#')]
        return lines[1:] if len(lines) > 1 else []

    if catalog_name == 'ps1':
        response = _get_with_retry(_MAST_PS1_METADATA_URL, params={})
        return [str(entry['name']) for entry in response.json()]

    response = _get_with_retry(_GSC242_SCS_URL,
                               params={'CAT': 'GSC242', 'RA': '0.0', 'DEC': '0.0', 'SR': '0.0'})
    vo_tree = votable.parse(io.BytesIO(response.content), verify='ignore')
    return [str(field.name) for field in vo_tree.get_first_table().fields]


def available_columns_with_fallback(catalog_name: str, vizier_table: str, backend: str='auto', *,
                                    find_mirror: bool=False) -> list[str]:
    """Return available columns from VizieR or its alternative backend."""
    resolved = validate_backend(backend, catalog_name)
    if resolved == 'alternative':
        return alternative_available_columns(catalog_name)

    can_fallback = resolved == 'auto' and has_alternative_backend(catalog_name)
    try:
        cols = _vizier_available_columns(vizier_table, find_mirror=find_mirror)
    except _VIZIER_FALLBACK_ERRORS as exc:
        if not can_fallback:
            raise
        logger.warning('VizieR schema lookup failed for %r (%s); falling back to %s.',
                       catalog_name, exc, alternative_backend_name(catalog_name))
        return alternative_available_columns(catalog_name)

    if cols:
        return cols

    if can_fallback:
        logger.warning('VizieR returned no schema columns for %r; falling back to %s.',
                       catalog_name, alternative_backend_name(catalog_name))
        return alternative_available_columns(catalog_name)

    raise RuntimeError('Could not retrieve available columns from VizieR.')


def query_alternative_backend(catalog_name: str, center: SkyCoord, radius: Angle,
                              filters: _t.Sequence[str] | None=None,
                              extra_columns: _t.Sequence[str] | None=None) -> Table:
    """Query the non-VizieR archive backend for ``catalog_name``."""
    entry = _ALTERNATIVE_BACKENDS.get(catalog_name)
    if entry is None:
        raise ValueError(f'No alternative backend available for catalog {catalog_name!r}.')
    _, query_fn = entry
    return query_fn(center, radius, filters, extra_columns)
