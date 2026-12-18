# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Class-based astronomical survey catalogs with multi-backend support."""

from __future__ import annotations

import io
import typing as _t

import numpy as np
from astropy import units as _u
from astropy.coordinates import Angle, SkyCoord
from astropy.table import Table as _Table, vstack as _vstack
from astropy.time import Time

from ..math import QFloat, qfloat
from ..py_utils import string_fix
from ._online_tools import (_append_unique_columns, _column_quantity, _coord_deg,
                            _masked_to_float, _masked_to_int)
from ._sources_catalog import _OnlineSourcesCatalog, SourcesCatalog
from .backends import (CatalogBackend, ConeSearchBackend, ESAGaiaTAPBackend,
                       GAVOTAPBackend, IRSATAPBackend, TAPBackend, VizierBackend,
                       convert_deg_yr_to_mas_yr, mask_sentinel, rename_columns,
                       sort_by_separation)
from .backends._base import _DEFAULT_TIMEOUT, _get_with_retry

__all__ = [
    'SurveyCatalog', 'AllWISECatalog', 'APASS9Catalog', 'APASS10Catalog',
    'DENISCatalog', 'GSC242Catalog', 'HipparcosCatalog', 'MASTPS1Backend',
    'PS1Catalog', 'SDSS16Catalog', 'SDSSSkyServerBackend', 'SkyMapperCatalog',
    'TwoMASSCatalog', 'Tycho2Catalog', 'UCAC4Catalog', 'UCAC5Catalog',
    'VSXCatalog', 'WISECatalog',
    'allwise', 'apass9', 'apass10', 'denis', 'gsc242', 'hip', 'ps1', 'sdss16',
    'skymapper', 'twomass', 'tycho2', 'ucac4', 'ucac5', 'vsx', 'wise'
]


class SurveyCatalog(_OnlineSourcesCatalog):
    """Base class for tabular astronomical survey catalogs.

    Subclasses declare their survey metadata, supported ``backends`` (for
    example VizieR plus a native archive TAP/API backend), coordinate/epoch/ID
    column contracts, and per-backend normalization in
    ``_query_backend`` / ``_normalize_backend_table``.
    """

    vizier_columns: tuple[str, ...] = ('+_r', '**')
    column_aliases: _t.Mapping[str, str] = {}

    ra_column: str = 'RAJ2000'
    dec_column: str = 'DEJ2000'
    pm_ra_column: str | None = None
    pm_dec_column: str | None = None
    frame: str = 'icrs'

    mag_column: str | None = '{band}mag'
    err_mag_column: str | None = 'e_{band}mag'

    epoch_value: float | str | None = None
    epoch_columns: tuple[str, ...] = ()
    epoch_format: str | None = None

    id_columns: tuple[str, ...] = ()
    id_prepend: str = ''
    id_separator: str = ''

    def _get_mag_columns(self, filters: _t.Sequence[str] | None=None) -> list[str]:
        """Expand configured magnitude and error column templates for bands."""
        bands = self.filters if filters is None else list(filters)
        mag_cols: list[str] = []
        if self.mag_column is not None and bands:
            mag_cols.extend(self.mag_column.format(band=band) for band in bands)
            if self.err_mag_column is not None:
                mag_cols.extend(self.err_mag_column.format(band=band) for band in bands)
        return mag_cols

    def _vizier_query_columns(self) -> list[str]:
        """Build the column list sent to ``VizierBackend``."""
        raw_cols = _append_unique_columns(
            list(self.vizier_columns) + self._get_mag_columns(self.filters),
            self._extra_columns
        )
        raw_for_alias = {alias: orig for orig, alias in self.column_aliases.items()}
        return [raw_for_alias.get(col, col) for col in raw_cols]

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query the selected backend with catalog-specific column selection."""
        if isinstance(backend, VizierBackend):
            return backend.query_region(
                self._center, self._radius,
                columns=self._vizier_query_columns(),
                find_mirror=self._find_mirror
            )
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Normalize raw backend columns to this catalog's canonical schema.

        Subclasses override this hook to rename columns, convert units, or
        mask sentinel values for non-VizieR backends before ``_parse_table``
        extracts coordinates, IDs, epochs, and magnitudes.
        """
        return table

    def _filter_ids(self, query: _Table) -> list[str]:
        """Extract formatted source identifiers from the normalized table."""
        if not self.id_columns:
            return [''] * len(query)
        id_parts = [query[col] for col in self.id_columns]
        prepend = f'{self.id_prepend} ' if self.id_prepend else ''
        ids: list[str] = []
        for row in zip(*id_parts):
            if any(np.ma.is_masked(val) for val in row):
                ids.append('')
            else:
                joined = self.id_separator.join(string_fix(val) for val in row)
                ids.append(f'{prepend}{joined}')
        return ids

    def _filter_magnitudes(self, query: _Table, band: str) -> QFloat:
        """Extract QFloat magnitudes and uncertainties for one band."""
        if self.mag_column is None:
            raise ValueError(f'Catalog {self.name!r} has no magnitude column configured.')
        mag_key = self.mag_column.format(band=band)
        unit = query[mag_key].unit  # type: ignore[union-attr]
        if unit is None or isinstance(unit, _u.UnrecognizedUnit):
            unit = _u.mag
        mag = _masked_to_float(query[mag_key])
        mag_err = None
        if self.err_mag_column is not None:
            err_mag_key = self.err_mag_column.format(band=band)
            if err_mag_key in query.colnames:
                err_col = query[err_mag_key]
                err_unit = getattr(err_col, 'unit', None)
                if err_col.dtype.kind in ('U', 'S', 'O'):  # type: ignore[union-attr]
                    vals = [string_fix(i) if not np.ma.is_masked(i) else ''
                            for i in err_col]
                    mag_err = np.array([float(i) if i != '' else np.nan
                                        for i in vals], dtype=float)
                else:
                    mag_err = _masked_to_float(err_col)
                if str(err_unit) == 'cmag':
                    mag_err = mag_err / 100.0
        return qfloat(mag, uncertainty=mag_err, unit=unit)

    def _filter_epoch(self, query: _Table) -> Time | None:
        """Extract observation epoch as an Astropy ``Time`` if available."""
        if self.epoch_value is not None:
            return Time(self.epoch_value, format=self.epoch_format)
        for col_name in self.epoch_columns:
            if col_name in query.colnames:
                col = query[col_name]
                if col.dtype.kind in ('i', 'u', 'f'):  # type: ignore[union-attr]
                    vals = _masked_to_float(col)
                    invalid = ~np.isfinite(vals)
                    if np.any(invalid):
                        if np.all(invalid):
                            return None
                        safe = np.where(invalid, 0.0, vals)
                        return Time(np.ma.array(safe, mask=invalid),
                                    format=self.epoch_format)
                    return Time(vals, format=self.epoch_format)
                return Time(col, format=self.epoch_format)
        return None

    def _filter_coordinates(self, query: _Table, obstime: Time | None) -> SkyCoord:
        """Construct the ``SkyCoord`` model with optional proper motion."""
        ra = _column_quantity(query[self.ra_column], _u.deg)
        dec = _column_quantity(query[self.dec_column], _u.deg)
        pm_ra = None
        pm_dec = None
        if self.pm_ra_column and self.pm_dec_column:
            if self.pm_ra_column in query.colnames and self.pm_dec_column in query.colnames:
                pm_ra = _column_quantity(query[self.pm_ra_column], _u.mas / _u.yr)
                pm_dec = _column_quantity(query[self.pm_dec_column], _u.mas / _u.yr)
        return SkyCoord(ra, dec, frame=self.frame, obstime=obstime,
                        pm_ra_cosdec=pm_ra, pm_dec=pm_dec)

    def _parse_table(self, table: _Table, backend: CatalogBackend) -> None:
        """Normalize backend results and initialize ``SourcesCatalog``."""
        table = self._normalize_backend_table(table, backend)
        self._query = table
        rename_columns(self._query, self.column_aliases)
        ids = self._filter_ids(self._query)
        mag = {filt: self._filter_magnitudes(self._query, filt)
               for filt in self.filters}
        obstime = self._filter_epoch(self._query)
        sk = self._filter_coordinates(self._query, obstime)
        SourcesCatalog.__init__(self, sk, ids=ids, mag=mag)


class UCAC4Catalog(SurveyCatalog):
    """UCAC4 Catalogue (Zacharias+, 2012) via VizieR or GAVO TAP."""

    name = 'ucac4'
    description = 'UCAC4 Catalogue (Zacharias+, 2012)'
    bibcode = '2012yCat.1322....0Z'
    available_filters_doc = {
        'J': '2MASS J magnitude (1.2um)',
        'H': '2MASS H magnitude (1.6um)',
        'K': '2MASS Ks magnitude (2.2um)',
        'B': 'B magnitude from APASS',
        'V': 'V magnitude from APASS',
        'g': 'g magnitude from APASS',
        'r': 'r magnitude from APASS',
        'i': 'i magnitude from APASS'
    }
    backends = (
        VizierBackend('ucac4'),
        GAVOTAPBackend('ucac4.main', ra_col='raj2000', dec_col='dej2000')
    )
    vizier_columns = ('+_r', 'UCAC4', 'RAJ2000', 'DEJ2000', 'pmRA', 'pmDE', 'EpRA')
    ra_column = 'RAJ2000'
    dec_column = 'DEJ2000'
    pm_ra_column = 'pmRA'
    pm_dec_column = 'pmDE'
    epoch_columns = ('EpRA',)
    epoch_format = 'jyear'
    id_columns = ('UCAC4',)
    id_prepend = 'UCAC4'

    _GAVO_BAND_MAP: dict[str, tuple[str, str]] = {
        'J': ('magj', 'sigmagj'), 'H': ('magh', 'sigmagh'), 'K': ('magk_s', 'sigmagk_s'),
        'B': ('magb', 'sigmagb'), 'V': ('magv', 'sigmagv'),
        'g': ('magg', 'sigmagg'), 'r': ('magr', 'sigmagr'), 'i': ('magi', 'sigmagi')
    }

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR or GAVO ``ucac4.main``."""
        if backend.name == 'gavo':
            cols = ['ucacid', 'raj2000', 'dej2000', 'pmra', 'pmde', 'cepra']
            for band in self.filters:
                cols.extend(self._GAVO_BAND_MAP[band])
            cols = _append_unique_columns(cols, self._extra_columns)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Normalize GAVO UCAC4 columns and convert deg/yr PM to mas/yr."""
        if backend.name != 'gavo':
            return table
        mapping = {'ucacid': 'UCAC4', 'raj2000': 'RAJ2000', 'dej2000': 'DEJ2000',
                   'pmra': 'pmRA', 'pmde': 'pmDE', 'cepra': 'EpRA'}
        for band in self.filters:
            mag_src, err_src = self._GAVO_BAND_MAP[band]
            mapping[mag_src] = f'{band}mag'
            mapping[err_src] = f'e_{band}mag'
        rename_columns(table, mapping, case_insensitive=True)
        convert_deg_yr_to_mas_yr(table, ('pmRA', 'pmDE'))
        return sort_by_separation(table, self._center, 'RAJ2000', 'DEJ2000')


class UCAC5Catalog(SurveyCatalog):
    """UCAC5 Catalogue (Zacharias+, 2017) via VizieR or GAVO TAP."""

    name = 'ucac5'
    description = 'UCAC5 Catalogue (Zacharias+ 2017)'
    bibcode = '2017yCat.1340....0Z'
    available_filters_doc = {
        'G': 'Gaia G magnitude',
        'R': 'Photographic R magnitude from NOMAD',
        'J': '2MASS J magnitude',
        'H': '2MASS H magnitude',
        'K': '2MASS K magnitude',
        'f.': 'Means UCAC model magnitude'
    }
    backends = (
        VizierBackend('ucac5'),
        GAVOTAPBackend('ucac5.main')
    )
    vizier_columns = ('+_r', '**')
    ra_column = 'RAgaia'
    dec_column = 'DEgaia'
    pm_ra_column = 'pmRA'
    pm_dec_column = 'pmDE'
    epoch_value = 2015.0
    epoch_format = 'jyear'
    id_columns = ('SrcIDgaia',)
    id_prepend = 'Gaia'

    _GAVO_BAND_MAP: dict[str, str] = {
        'G': 'gmag', 'R': 'rmag', 'J': 'jmag', 'H': 'hmag', 'K': 'kmag', 'f.': 'umag'
    }

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR or GAVO ``ucac5.main``."""
        if backend.name == 'gavo':
            cols = ['source_id', 'ra', 'dec', 'pmra', 'pmde']
            for band in self.filters:
                cols.append(self._GAVO_BAND_MAP[band])
            cols = _append_unique_columns(cols, self._extra_columns)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Normalize GAVO UCAC5 columns and convert deg/yr PM to mas/yr."""
        if backend.name != 'gavo':
            return table
        mapping = {'source_id': 'SrcIDgaia', 'ra': 'RAgaia', 'dec': 'DEgaia',
                   'pmra': 'pmRA', 'pmde': 'pmDE'}
        for band in self.filters:
            mag_src = self._GAVO_BAND_MAP[band]
            mapping[mag_src] = 'f.mag' if band == 'f.' else f'{band}mag'
        rename_columns(table, mapping)
        convert_deg_yr_to_mas_yr(table, ('pmRA', 'pmDE'))
        return sort_by_separation(table, self._center, 'RAgaia', 'DEgaia')


class APASS9Catalog(SurveyCatalog):
    """AAVSO Photometric All Sky Survey (APASS) DR9 via VizieR or ESA TAP."""

    name = 'apass9'
    description = 'AAVSO Photometric All Sky Survey (APASS) DR9 (Henden+, 2016)'
    bibcode = '2015AAS...22533616H'
    available_filters_doc = {
        'B': 'Johnson B-band magnitude',
        'V': 'Johnson V-band magnitude',
        'g_': "g'-band AB magnitude, Sloan filter",
        'r_': "r'-band AB magnitude, Sloan filter",
        'i_': "i'-band AB magnitude, Sloan filter"
    }
    backends = (
        VizierBackend('II/336/apass9'),
        ESAGaiaTAPBackend('external.apassdr9', ra_col='raj2000', dec_col='dej2000')
    )
    vizier_columns = ('+_r', '**')
    column_aliases = {
        "g'mag": 'g_mag', "e_g'mag": 'e_g_mag',
        "r'mag": 'r_mag', "e_r'mag": 'e_r_mag',
        "i'mag": 'i_mag', "e_i'mag": 'e_i_mag'
    }
    ra_column = 'RAJ2000'
    dec_column = 'DEJ2000'
    epoch_columns = ('EpRA',)
    epoch_format = 'jyear'

    _ESA_BAND_MAP: dict[str, tuple[str, str, str, str]] = {
        'B': ('bmag', 'e_bmag', 'Bmag', 'e_Bmag'),
        'V': ('vmag', 'e_vmag', 'Vmag', 'e_Vmag'),
        'g_': ('g_mag', 'e_g_mag', "g'mag", "e_g'mag"),
        'r_': ('r_mag', 'e_r_mag', "r'mag", "e_r'mag"),
        'i_': ('i_mag', 'e_i_mag', "i'mag", "e_i'mag")
    }

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR or ESA Gaia Archive ``external.apassdr9``."""
        if backend.name == 'esa':
            cols = ['raj2000', 'dej2000']
            for band in self.filters:
                mag_src, err_src, _, _ = self._ESA_BAND_MAP[band]
                cols.extend([mag_src, err_src])
            cols = _append_unique_columns(cols, self._extra_columns)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Normalize ESA APASS9 column names and sort by separation."""
        if backend.name != 'esa':
            return table
        mapping = {'raj2000': 'RAJ2000', 'dej2000': 'DEJ2000'}
        for band in self.filters:
            mag_src, err_src, mag_dst, err_dst = self._ESA_BAND_MAP[band]
            mapping[mag_src] = mag_dst
            mapping[err_src] = err_dst
        rename_columns(table, mapping)
        return sort_by_separation(table, self._center, 'RAJ2000', 'DEJ2000')


class APASS10Catalog(SurveyCatalog):
    """AAVSO Photometric All Sky Survey (APASS) DR10 via GAVO TAP or SCS."""

    name = 'apass10'
    description = 'AAVSO Photometric All Sky Survey (APASS) DR10 (Henden+, 2018)'
    bibcode = '2018AAS...23222306H'
    available_filters_doc = {
        'B': 'Johnson B-band magnitude (Vega system)',
        'V': 'Johnson V-band magnitude (Vega system)',
        'u': "Sloan u'-band AB magnitude",
        'g': "Sloan g'-band AB magnitude",
        'r': "Sloan r'-band AB magnitude",
        'i': "Sloan i'-band AB magnitude",
        'z_s': 'Sloan z_s-band AB magnitude',
        'Y': 'Sloan Y-band AB magnitude'
    }
    backends = (
        GAVOTAPBackend('apass.dr10'),
        ConeSearchBackend(
            'https://dc.g-vo.org/apass/q/cone/scs.xml',
            name='gavo_scs',
            label='GAVO APASS DR10 Cone Search'
        )
    )
    ra_column = 'ra'
    dec_column = 'dec'
    mag_column = 'mag_{band}'
    err_mag_column = 'err_mag_{band}'
    column_aliases = {
        'mag_b': 'mag_B', 'err_mag_b': 'err_mag_B',
        'mag_v': 'mag_V', 'err_mag_v': 'err_mag_V',
        'mag_y': 'mag_Y', 'err_mag_y': 'err_mag_Y'
    }
    id_columns = ('id',)
    id_prepend = 'APASS'

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query GAVO ``apass.dr10`` TAP or Cone Search."""
        if backend.name == 'gavo':
            cols = ['id', 'ra', 'dec']
            for band in self.filters:
                b = band.lower()
                cols.extend([f'mag_{b}', f'err_mag_{b}'])
            cols = _append_unique_columns(cols, self._extra_columns)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Assign degree units to GAVO coordinates and sort by separation."""
        for coord_col in ('ra', 'dec'):
            table[coord_col].unit = _u.deg  # type: ignore[union-attr]
        return sort_by_separation(table, self._center, 'ra', 'dec')


class GSC242Catalog(SurveyCatalog):
    """Guide Star Catalog Version 2.4.2 via VizieR or STScI ConeSearch."""

    name = 'gsc242'
    description = 'The Guide Star Catalog, Version 2.4.2 (GSC2.4.2) (STScI, 2020)'
    bibcode = '2008AJ....136..735L'
    available_filters_doc = {
        'G': 'Gaia G band magnitude',
        'RP': 'Gaia Rp band magnitude',
        'BP': 'Gaia Bp band magnitude',
        'Bj': 'Photographic Blue magnitude',
        'Fpg': 'Photographic Red magnitude',
        'Epg': 'Photographic E band magnitude',
        'Npg': 'Photographic Near-IR magnitude',
        'U': 'U band magnitude',
        'B': 'B band magnitude',
        'V': 'V band magnitude',
        'u': 'SDSS u band magnitude',
        'g': 'SDSS g band magnitude',
        'r': 'SDSS r band magnitude',
        'i': 'SDSS i band magnitude',
        'z': 'SDSS z band magnitude',
        'y': 'PanSTARRS y band magnitude',
        'J': '2MASS J band magnitude',
        'H': '2MASS H band magnitude',
        'Ks': '2MASS Ks band magnitude',
        'Z': 'VISTA Z band magnitude',
        'Y': 'VISTA Y band magnitude',
        'W1': 'WISE W1 (3.4um) band magnitude',
        'W2': 'WISE W2 (4.6um) band magnitude',
        'W3': 'WISE W3 (12um) band magnitude',
        'W4': 'WISE W4 (22um) band magnitude',
        'FUV': 'GALEX FUV band magnitude',
        'NUV': 'GALEX NUV band magnitude'
    }
    backends = (
        VizierBackend('I/353/gsc242'),
        ConeSearchBackend(
            'https://gsss.stsci.edu/webservices/vo/ConeSearch.aspx',
            extra_params={'CAT': 'GSC242'}, name='stsci',
            label='STScI GSSS GSC 2.4.2 ConeSearch'
        )
    )
    vizier_columns = ('+_r', 'GSC2', 'RA_ICRS', 'DE_ICRS', 'pmRA', 'pmDE', 'Epoch')
    ra_column = 'RA_ICRS'
    dec_column = 'DE_ICRS'
    pm_ra_column = 'pmRA'
    pm_dec_column = 'pmDE'
    epoch_columns = ('Epoch', '_tab1_11')
    epoch_format = 'jyear'
    id_columns = ('GSC2',)
    id_prepend = 'GSC2'

    _STSCI_BAND_MAP: dict[str, tuple[str, str]] = {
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

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Rename STScI ConeSearch columns and keep requested columns."""
        if backend.name != 'stsci':
            return table
        mapping = {'hstID': 'GSC2', 'ra': 'RA_ICRS', 'dec': 'DE_ICRS',
                   'rapm': 'pmRA', 'decpm': 'pmDE', 'epoch': 'Epoch'}
        for band in self.filters:
            mag_src, err_src = self._STSCI_BAND_MAP[band]
            mapping[mag_src] = f'{band}mag'
            mapping[err_src] = f'e_{band}mag'
        rename_columns(table, mapping)
        keep = ['GSC2', 'RA_ICRS', 'DE_ICRS', 'pmRA', 'pmDE', 'Epoch']
        for band in self.filters:
            keep.extend([f'{band}mag', f'e_{band}mag'])
        keep = _append_unique_columns(keep, self._extra_columns)
        sub_table = table[[c for c in keep if c in table.colnames]]
        return sort_by_separation(sub_table, self._center, 'RA_ICRS', 'DE_ICRS')  # type: ignore[arg-type]


class SkyMapperCatalog(SurveyCatalog):
    """SkyMapper Southern Survey DR4 via VizieR or ANU/NCI TAP."""

    name = 'skymapper'
    description = 'SkyMapper Southern Survey (SMSS) DR4 (Onken+, 2024)'
    bibcode = '2024yCat.2379....0O'
    available_filters_doc = {
        'u': 'SkyMapper u-band PSF magnitude',
        'v': 'SkyMapper v-band PSF magnitude',
        'g': 'SkyMapper g-band PSF magnitude',
        'r': 'SkyMapper r-band PSF magnitude',
        'i': 'SkyMapper i-band PSF magnitude',
        'z': 'SkyMapper z-band PSF magnitude'
    }
    backends = (
        VizierBackend('II/379/smssdr4'),
        TAPBackend(
            'https://api.skymapper.nci.org.au/public/tap/sync', 'dr4.master',
            ra_col='raj2000', dec_col='dej2000',
            name='skymapper', label='ANU SkyMapper DR4 TAP'
        )
    )
    vizier_columns = ('+_r', 'SMSS', 'RAICRS', 'DEICRS', 'EpMean',
                      'ObjectId', 'flags', 'ClassStar')
    ra_column = 'RAICRS'
    dec_column = 'DEICRS'
    mag_column = '{band}PSF'
    err_mag_column = 'e_{band}PSF'
    epoch_columns = ('EpMean',)
    epoch_format = 'mjd'
    id_columns = ('ObjectId',)
    id_prepend = 'SMSS-DR4'

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR or ANU SkyMapper DR4 TAP."""
        if backend.name == 'skymapper':
            cols = ['object_id', 'smss_j', 'raj2000', 'dej2000', 'mean_epoch',
                    'flags', 'class_star']
            for band in self.filters:
                cols.extend([f'{band}_psf', f'e_{band}_psf'])
            cols = _append_unique_columns(cols, self._extra_columns)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Normalize SkyMapper TAP column names and sort by separation."""
        if backend.name != 'skymapper':
            return table
        mapping = {'object_id': 'ObjectId', 'smss_j': 'SMSS', 'raj2000': 'RAICRS',
                   'dej2000': 'DEICRS', 'mean_epoch': 'EpMean', 'class_star': 'ClassStar'}
        for band in self.filters:
            mapping[f'{band}_psf'] = f'{band}PSF'
            mapping[f'e_{band}_psf'] = f'e_{band}PSF'
        rename_columns(table, mapping)
        return sort_by_separation(table, self._center, 'RAICRS', 'DEICRS')


class MASTPS1Backend(CatalogBackend):
    """Paginated CSV catalog API backend for STScI MAST Pan-STARRS DR1."""

    URL = 'https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr1/mean.csv'
    METADATA_URL = 'https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr1/mean/metadata.json'
    PAGESIZE = 50000

    def __init__(self, *, name: str='mast',
                 label: str='STScI MAST Pan-STARRS DR1 API',
                 timeout: float=_DEFAULT_TIMEOUT) -> None:
        """Configure MAST Pan-STARRS DR1 backend metadata."""
        self.name = name
        self.label = label
        self.timeout = timeout

    def query_region(self, center: SkyCoord, radius: Angle,
                     columns: _t.Sequence[str] | None=None, **kwargs: _t.Any) -> _Table:
        """Fetch all CSV pages for a cone search from the MAST PS1 API."""
        ra_deg, dec_deg = _coord_deg(center)
        chunks: list[_Table] = []
        page = 1
        while True:
            params: dict[str, _t.Any] = {
                'ra': f'{ra_deg:.8f}', 'dec': f'{dec_deg:.8f}',
                'radius': f'{radius.deg:.8f}',
                'pagesize': self.PAGESIZE, 'page': page
            }
            if columns:
                params['columns'] = f"[{','.join(columns)}]"
            response = _get_with_retry(self.URL, params=params, timeout=self.timeout)
            text = response.text.strip()
            if not text:
                break
            chunk = _Table.read(io.BytesIO(text.encode('utf-8')), format='ascii.csv')
            if len(chunk) == 0:
                break
            chunks.append(chunk)
            if len(chunk) < self.PAGESIZE:
                break
            page += 1
        if not chunks:
            return _Table()
        return chunks[0] if len(chunks) == 1 else _vstack(chunks)

    def available_columns(self, **kwargs: _t.Any) -> list[str]:
        """Fetch column names from the MAST PS1 JSON metadata endpoint."""
        response = _get_with_retry(self.METADATA_URL, params={}, timeout=self.timeout)
        return [str(entry['name']) for entry in response.json()]


class PS1Catalog(SurveyCatalog):
    """Pan-STARRS Release 1 (PS1) Survey DR1 via VizieR or STScI MAST API."""

    name = 'ps1'
    description = 'The Pan-STARRS Release 1 (PS1) Survey - DR1 (Chambers+, 2016)'
    bibcode = '2020ApJS..251....7F'
    available_filters_doc = {
        'g': 'Pan-STARRS g-band mean PSF AB magnitude (4866A)',
        'r': 'Pan-STARRS r-band mean PSF AB magnitude (6215A)',
        'i': 'Pan-STARRS i-band mean PSF AB magnitude (7545A)',
        'z': 'Pan-STARRS z-band mean PSF AB magnitude (8679A)',
        'y': 'Pan-STARRS y-band mean PSF AB magnitude (9633A)'
    }
    backends = (
        VizierBackend('II/349/ps1'),
        MASTPS1Backend()
    )
    vizier_columns = ('+_r', 'objID', 'RAJ2000', 'DEJ2000', 'Epoch', 'Qual', 'Ns', 'Nd')
    ra_column = 'RAJ2000'
    dec_column = 'DEJ2000'
    epoch_columns = ('Epoch',)
    epoch_format = 'mjd'
    id_columns = ('objID',)
    id_prepend = 'PS1'

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR or STScI MAST Pan-STARRS DR1 API."""
        if backend.name == 'mast':
            cols = ['objID', 'raMean', 'decMean', 'epochMean',
                    'qualityFlag', 'nDetections']
            for band in self.filters:
                cols.extend([f'{band}MeanPSFMag', f'{band}MeanPSFMagErr'])
            cols = _append_unique_columns(cols, self._extra_columns)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Rename MAST columns, assign units, and mask -999 sentinels."""
        if backend.name != 'mast':
            return table
        mapping = {'raMean': 'RAJ2000', 'decMean': 'DEJ2000', 'epochMean': 'Epoch',
                   'qualityFlag': 'Qual', 'nDetections': 'Nd'}
        for band in self.filters:
            mapping[f'{band}MeanPSFMag'] = f'{band}mag'
            mapping[f'{band}MeanPSFMagErr'] = f'e_{band}mag'
        rename_columns(table, mapping)
        for coord_col in ('RAJ2000', 'DEJ2000'):
            table[coord_col].unit = _u.deg  # type: ignore[union-attr]
        mask_sentinel(table, 'Epoch')
        for band in self.filters:
            for mag_col in (f'{band}mag', f'e_{band}mag'):
                if mag_col in table.colnames:
                    table[mag_col].unit = _u.mag  # type: ignore[union-attr]
                    mask_sentinel(table, mag_col)
        return sort_by_separation(table, self._center, 'RAJ2000', 'DEJ2000')


class SDSSSkyServerBackend(CatalogBackend):
    """SQL Search CSV backend for the SDSS DR16 SkyServer API."""

    URL = 'https://skyserver.sdss.org/dr16/SkyServerWS/SearchTools/SqlSearch'

    def __init__(self, table: str='PhotoPrimary', *, name: str='skyserver',
                 label: str='SDSS DR16 SkyServer SQL API',
                 timeout: float=_DEFAULT_TIMEOUT) -> None:
        """Configure SDSS SkyServer SQL table and timeout."""
        self.table = table
        self.name = name
        self.label = label
        self.timeout = timeout

    def query_region(self, center: SkyCoord, radius: Angle,
                     columns: _t.Sequence[str] | None=None, **kwargs: _t.Any) -> _Table:
        """Query nearby objects via ``dbo.fGetNearbyObjEq`` and parse CSV."""
        ra_deg, dec_deg = _coord_deg(center)
        radius_arcmin = float(radius.to_value(_u.arcmin))  # type: ignore[arg-type]
        select_cols = ', '.join(columns) if columns else 'p.*'
        sql = (
            f'SELECT {select_cols} FROM {self.table} AS p '
            f'JOIN dbo.fGetNearbyObjEq({ra_deg:.8f}, {dec_deg:.8f}, {radius_arcmin:.8f}) AS n '
            'ON p.objID = n.objID'
        )
        response = _get_with_retry(self.URL, params={'cmd': sql, 'format': 'csv'},
                                   timeout=self.timeout)
        lines = [ln for ln in response.text.splitlines()
                 if ln.strip() and not ln.startswith('#')]
        if len(lines) <= 1:
            return _Table()
        return _Table.read(io.BytesIO('\n'.join(lines).encode('utf-8')), format='ascii.csv')

    def available_columns(self, **kwargs: _t.Any) -> list[str]:
        """Query ``INFORMATION_SCHEMA.COLUMNS`` for available table columns."""
        sql = f"SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='{self.table}'"
        response = _get_with_retry(self.URL, params={'cmd': sql, 'format': 'csv'},
                                   timeout=self.timeout)
        lines = [ln.strip() for ln in response.text.splitlines()
                 if ln.strip() and not ln.startswith('#')]
        return lines[1:] if len(lines) > 1 else []


class SDSS16Catalog(SurveyCatalog):
    """Sloan Digital Sky Surveys (SDSS) Release 16 via VizieR or SkyServer."""

    name = 'sdss16'
    description = 'Sloan Digital Sky Surveys (SDSS), Release 16 (Ahumada+, 2020)'
    bibcode = '2020ApJS..249....3A'
    available_filters_doc = {
        'u': 'SDSS u-band PSF magnitude',
        'g': 'SDSS g-band PSF magnitude',
        'r': 'SDSS r-band PSF magnitude',
        'i': 'SDSS i-band PSF magnitude',
        'z': 'SDSS z-band PSF magnitude'
    }
    backends = (
        VizierBackend('V/154/sdss16'),
        SDSSSkyServerBackend()
    )
    vizier_columns = ('+_r', 'objID', 'RA_ICRS', 'DE_ICRS', 'MJD',
                      'mode', 'class', 'clean', 'flags')
    ra_column = 'RA_ICRS'
    dec_column = 'DE_ICRS'
    mag_column = '{band}pmag'
    err_mag_column = 'e_{band}pmag'
    epoch_columns = ('MJD',)
    epoch_format = 'mjd'
    id_columns = ('objID',)
    id_prepend = 'SDSS'

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR or SDSS DR16 SkyServer SQL API."""
        if backend.name == 'skyserver':
            cols = ['p.objID', 'p.ra', 'p.dec', 'p.mjd', 'p.mode',
                    'p.type AS class', 'p.clean', 'p.flags']
            for band in self.filters:
                cols.extend([f'p.psfMag_{band}', f'p.psfMagErr_{band}'])
            for col in self._extra_columns:
                col_ref = col if '.' in col else f'p.{col}'
                if col_ref not in cols:
                    cols.append(col_ref)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Rename SkyServer columns, assign units, and mask -9999 sentinels."""
        if backend.name != 'skyserver':
            return table
        mapping = {'ra': 'RA_ICRS', 'dec': 'DE_ICRS', 'mjd': 'MJD'}
        for band in self.filters:
            mapping[f'psfMag_{band}'] = f'{band}pmag'
            mapping[f'psfMagErr_{band}'] = f'e_{band}pmag'
        rename_columns(table, mapping)
        for coord_col in ('RA_ICRS', 'DE_ICRS'):
            table[coord_col].unit = _u.deg  # type: ignore[union-attr]
        for band in self.filters:
            for mag_col in (f'{band}pmag', f'e_{band}pmag'):
                if mag_col in table.colnames:
                    table[mag_col].unit = _u.mag  # type: ignore[union-attr]
                    mask_sentinel(table, mag_col)
        return sort_by_separation(table, self._center, 'RA_ICRS', 'DE_ICRS')


class Tycho2Catalog(SurveyCatalog):
    """The Tycho-2 Catalogue (Hog+, 2000) via VizieR or ESA Gaia TAP."""

    name = 'tycho2'
    description = 'The Tycho-2 Catalogue (Hog+ 2000)'
    bibcode = '2000A&A...355L..27H'
    available_filters_doc = {
        'BT': 'Tycho-2 BT magnitude',
        'VT': 'Tycho-2 VT magnitude'
    }
    backends = (
        VizierBackend('I/259/tyc2'),
        ESAGaiaTAPBackend('public.tycho2')
    )
    vizier_columns = ('+_r', '**')
    ra_column = 'RAmdeg'
    dec_column = 'DEmdeg'
    pm_ra_column = 'pmRA'
    pm_dec_column = 'pmDE'
    epoch_value = 2000.0
    epoch_format = 'jyear'
    id_columns = ('TYC1', 'TYC2', 'TYC3')
    id_prepend = 'TYC'
    id_separator = '-'

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR or ESA Gaia Archive ``public.tycho2``."""
        if backend.name == 'esa':
            cols = ['tyc1', 'tyc2', 'tyc3', 'ra', 'dec', 'ra_mdeg',
                    'de_mdeg', 'pm_ra', 'pm_de']
            for band in self.filters:
                b = band.lower()
                cols.extend([f'{b}_mag', f'e_{b}_mag'])
            cols = _append_unique_columns(cols, self._extra_columns)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Fill missing mean coordinates and normalize ESA Tycho-2 columns."""
        if backend.name != 'esa':
            return table
        for mean_col, fallback_col in (('ra_mdeg', 'ra'), ('de_mdeg', 'dec')):
            vals = _masked_to_float(table[mean_col])
            missing = ~np.isfinite(vals)
            if np.any(missing):
                vals[missing] = _masked_to_float(table[fallback_col])[missing]
            table[mean_col] = vals * _u.deg
        requested_extra = set(self._extra_columns)
        drop_cols = [c for c in ('ra', 'dec') if c not in requested_extra]
        if drop_cols:
            table.remove_columns(drop_cols)
        for idx_col in ('tyc1', 'tyc2', 'tyc3'):
            table[idx_col.upper()] = _masked_to_int(table[idx_col], dtype=np.int32)
            if idx_col not in requested_extra:
                table.remove_column(idx_col)
        mapping = {'ra_mdeg': 'RAmdeg', 'de_mdeg': 'DEmdeg',
                   'pm_ra': 'pmRA', 'pm_de': 'pmDE'}
        for band in self.filters:
            b = band.lower()
            mapping[f'{b}_mag'] = f'{band}mag'
            mapping[f'e_{b}_mag'] = f'e_{band}mag'
        rename_columns(table, mapping)
        return sort_by_separation(table, self._center, 'RAmdeg', 'DEmdeg')


class HipparcosCatalog(SurveyCatalog):
    """Hipparcos, the New Reduction (van Leeuwen, 2007) via VizieR or ESA TAP."""

    name = 'hip'
    description = 'Hipparcos, the New Reduction (van Leeuwen, 2007)'
    bibcode = '2007A&A...474..653V'
    available_filters_doc = {
        'Hp': 'Hipparcos magnitude'
    }
    backends = (
        VizierBackend('I/311/hip2'),
        ESAGaiaTAPBackend('public.hipparcos_newreduction')
    )
    vizier_columns = ('+_r', 'HIP', 'RArad', 'DErad', 'pmRA', 'pmDE',
                      'Plx', 'e_Plx', 'Sn', 'F2')
    ra_column = 'RArad'
    dec_column = 'DErad'
    pm_ra_column = 'pmRA'
    pm_dec_column = 'pmDE'
    epoch_value = 1991.25
    epoch_format = 'jyear'
    id_columns = ('HIP',)
    id_prepend = 'HIP'

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR or ESA Gaia Archive ``public.hipparcos_newreduction``."""
        if backend.name == 'esa':
            cols = ['hip', 'ra_rad', 'de_rad', 'pm_ra', 'pm_de',
                    'plx', 'e_plx', 'sn', 'f2']
            if 'Hp' in self.filters:
                cols.extend(['hp_mag', 'e_hp_mag'])
            cols = _append_unique_columns(cols, self._extra_columns)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Normalize ESA Hipparcos-2 column names and sort by separation."""
        if backend.name != 'esa':
            return table
        mapping = {'hip': 'HIP', 'ra_rad': 'RArad', 'de_rad': 'DErad',
                   'pm_ra': 'pmRA', 'pm_de': 'pmDE', 'plx': 'Plx',
                   'e_plx': 'e_Plx', 'sn': 'Sn', 'f2': 'F2',
                   'hp_mag': 'Hpmag', 'e_hp_mag': 'e_Hpmag'}
        rename_columns(table, mapping)
        return sort_by_separation(table, self._center, 'RArad', 'DErad')


class TwoMASSCatalog(SurveyCatalog):
    """2MASS All-Sky Catalog of Point Sources via VizieR or NASA/IPAC IRSA TAP."""

    name = 'twomass'
    description = '2MASS All-Sky Catalog of Point Sources (Cutri+ 2003)'
    bibcode = '2003yCat.2246....0C'
    available_filters_doc = {
        'J': '2MASS J magnitude (1.2um)',
        'H': '2MASS H magnitude (1.6um)',
        'K': '2MASS Ks magnitude (2.2um)'
    }
    backends = (
        VizierBackend('II/246/out'),
        IRSATAPBackend('fp_psc')
    )
    vizier_columns = ('+_r', '**')
    column_aliases = {'2MASS': '_2MASS'}
    ra_column = 'RAJ2000'
    dec_column = 'DEJ2000'
    epoch_columns = ('JD',)
    epoch_format = 'jd'
    id_columns = ('_2MASS',)
    id_prepend = '2MASS'

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR or NASA/IPAC IRSA ``fp_psc``."""
        if backend.name == 'irsa':
            cols = ['designation', 'ra', 'dec', 'jdate']
            for band in self.filters:
                b = band.lower()
                cols.extend([f'{b}_m', f'{b}_msigcom'])
            cols = _append_unique_columns(cols, self._extra_columns)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Normalize IRSA 2MASS column names and sort by separation."""
        if backend.name != 'irsa':
            return table
        mapping = {'designation': '_2MASS', 'ra': 'RAJ2000', 'dec': 'DEJ2000', 'jdate': 'JD'}
        for band in self.filters:
            b = band.lower()
            mapping[f'{b}_m'] = f'{band}mag'
            mapping[f'{b}_msigcom'] = f'e_{band}mag'
        rename_columns(table, mapping)
        return sort_by_separation(table, self._center, 'RAJ2000', 'DEJ2000')


class WISECatalog(SurveyCatalog):
    """WISE All-Sky Data Release (Cutri+, 2012) via VizieR or IRSA TAP."""

    name = 'wise'
    description = 'WISE All-Sky Data Release (Cutri+ 2012)'
    bibcode = '2012yCat.2311....0C'
    backends = (
        VizierBackend('II/311/wise'),
        IRSATAPBackend('allsky_4band_p3as_psd')
    )
    available_filters_doc = {
        'W1': 'WISE/W1 magnitude (3.35um) Red values correspond to upper limits (S/N<2)',
        'W2': 'WISE/W2 magnitude (4.6um) Red values correspond to upper limits (S/N<2)',
        'W3': 'WISE/W3 magnitude (11.6um) Red values correspond to upper limits (S/N<2)',
        'W4': 'WISE/W4 magnitude (22.1um) Red values correspond to upper limits (S/N<2)',
        'J': '2MASS J magnitude (1.25um) Red values correspond to upper limits (S/N<2)',
        'H': '2MASS H magnitude (1.65um) Red values correspond to upper limits (S/N<2)',
        'K': '2MASS Ks magnitude (2.17um) Red values correspond to upper limits (S/N<2)'
    }
    vizier_columns = ('+_r', '**')
    ra_column = 'RAJ2000'
    dec_column = 'DEJ2000'
    id_columns = ('WISE',)
    id_prepend = 'WISE'

    _IRSA_BAND_MAP: dict[str, tuple[str, str]] = {
        'W1': ('w1mpro', 'w1sigmpro'), 'W2': ('w2mpro', 'w2sigmpro'),
        'W3': ('w3mpro', 'w3sigmpro'), 'W4': ('w4mpro', 'w4sigmpro'),
        'J': ('j_m_2mass', 'j_msig_2mass'), 'H': ('h_m_2mass', 'h_msig_2mass'),
        'K': ('k_m_2mass', 'k_msig_2mass')
    }

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR or NASA/IPAC IRSA WISE/AllWISE TAP."""
        if backend.name == 'irsa':
            cols = ['designation', 'ra', 'dec']
            if self.pm_ra_column and self.pm_dec_column:
                cols.extend(['pmra', 'pmdec'])
            for band in self.filters:
                cols.extend(self._IRSA_BAND_MAP[band])
            cols = _append_unique_columns(cols, self._extra_columns)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Normalize IRSA WISE/AllWISE columns and sort by separation."""
        if backend.name != 'irsa':
            return table
        id_col = self.id_columns[0]
        mapping = {'designation': id_col, 'ra': 'RAJ2000', 'dec': 'DEJ2000'}
        if self.pm_ra_column and self.pm_dec_column:
            mapping['pmra'] = 'pmRA'
            mapping['pmdec'] = 'pmDE'
        for band in self.filters:
            mag_src, err_src = self._IRSA_BAND_MAP[band]
            mapping[mag_src] = f'{band}mag'
            mapping[err_src] = f'e_{band}mag'
        rename_columns(table, mapping)
        return sort_by_separation(table, self._center, 'RAJ2000', 'DEJ2000')


class AllWISECatalog(WISECatalog):
    """The AllWISE Data Release via VizieR or NASA/IPAC IRSA TAP."""

    name = 'allwise'
    description = 'The AllWISE data Release (updated version, 16-Feb-2021)'
    bibcode = '2014yCat.2328....0C'
    backends = (
        VizierBackend('II/328/allwise'),
        IRSATAPBackend('allwise_p3as_psd')
    )
    pm_ra_column = 'pmRA'
    pm_dec_column = 'pmDE'
    id_columns = ('AllWISE',)
    id_prepend = 'AllWISE'


class DENISCatalog(SurveyCatalog):
    """The DENIS database (DENIS Consortium, 2005) via VizieR."""

    name = 'denis'
    description = 'The DENIS database (DENIS Consortium, 2005)'
    bibcode = '2005yCat.2263....0D'
    available_filters_doc = {
        'I': 'DENIS I-band PSF magnitude (0.82um)',
        'J': 'DENIS J-band PSF magnitude (1.25um)',
        'K': 'DENIS K-band PSF magnitude (2.15um)'
    }
    backends = (VizierBackend('B/denis/denis'),)
    vizier_columns = ('+_r', 'DENIS', 'RAJ2000', 'DEJ2000', 'ObsJD',
                      'Iflg', 'Jflg', 'Kflg', 'q_Imag', 'q_Jmag', 'q_Kmag')
    ra_column = 'RAJ2000'
    dec_column = 'DEJ2000'
    epoch_columns = ('ObsJD',)
    epoch_format = 'jd'
    id_columns = ('DENIS',)
    id_prepend = 'DENIS'


class VSXCatalog(SurveyCatalog):
    """AAVSO International Variable Star Index VSX via VizieR."""

    name = 'vsx'
    description = 'AAVSO International Variable Star Index VSX (Watson+, 2006-)'
    bibcode = '2015yCat....102027W'
    available_filters_doc = {}
    backends = (VizierBackend('B/vsx'),)
    vizier_columns = ('+_r', '**')
    ra_column = 'RAJ2000'
    dec_column = 'DEJ2000'
    mag_column = None
    err_mag_column = None
    id_columns = ('OID',)
    id_prepend = 'VSX'


allwise = AllWISECatalog
apass9 = APASS9Catalog
apass10 = APASS10Catalog
denis = DENISCatalog
gsc242 = GSC242Catalog
hip = HipparcosCatalog
ps1 = PS1Catalog
sdss16 = SDSS16Catalog
skymapper = SkyMapperCatalog
twomass = TwoMASSCatalog
tycho2 = Tycho2Catalog
ucac4 = UCAC4Catalog
ucac5 = UCAC5Catalog
vsx = VSXCatalog
wise = WISECatalog
