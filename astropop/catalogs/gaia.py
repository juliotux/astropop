# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Query and match objects in Gaia DR3 catalogs via VizieR or ESA Gaia TAP."""

from __future__ import annotations

import typing as _t

import numpy as np
import numpy.typing as _npt
from astropy import units as _u
from astropy.coordinates import Angle, SkyCoord
from astropy.table import Table as _Table
from astropy.time import Time

from ..math import QFloat
from ..py_utils import string_fix
from ._online_tools import (_append_unique_columns, _column_quantity,
                            _masked_to_bool, _masked_to_float, _masked_to_int)
from ._sources_catalog import _OnlineSourcesCatalog, SourcesCatalog
from .backends import (CatalogBackend, ESAGaiaTAPBackend, VizierBackend,
                       rename_columns, sort_by_separation)
from .surveys import SurveyCatalog

__all__ = [
    'GaiaDR3Catalog', 'gaiadr3',
    'GaiaSyntPhotCatalog', 'gaia_syntphot'
]


class GaiaDR3Catalog(_OnlineSourcesCatalog):
    """Sources catalog from Gaia DR3 via VizieR or ESA Gaia Archive TAP [1]_, [2]_, [3]_.

    Parameters
    ----------
    center
        The center of the search field.
        If ``center`` is a string, it can be an object name or a string
        containing the object coordinates. If it is a tuple, it must be
        ``(ra, dec)`` coordinates, in sexagesimal or decimal degrees format.
    radius
        Required cone-search radius; `None` is not supported. Numeric values
        are degrees. Strings must include angular units understood by
        `~astropy.coordinates.Angle`; angular Quantities are also accepted.
    band
        Filters to query photometric information. Options are ``'G'``,
        ``'BP'``, ``'RP'``, a sequence of those, ``'all'`` (default), or
        `None` to disable photometry.
    max_g_mag
        Optional faint limit on Gaia G-band magnitude (``Gmag < max_g_mag``).
    backend
        Query backend selector: ``'auto'`` (default; VizieR with automatic
        fallback to ESA Gaia Archive TAP), ``'vizier'``, ``'esa'``, or
        ``'alternative'``.
    find_mirror
        If `True`, ask Astroquery to select the fastest available VizieR
        mirror when supported (``astroquery>=0.4.12``). Default is `False`.
    extra_columns
        Optional extra remote column names to request alongside the default
        Gaia DR3 columns.

    References
    ----------
    .. [1] Gaia Collaboration, Prusti, T., de Bruijne, J. H. J., et al. (2016),
       "The Gaia mission", Astronomy & Astrophysics, 595, A1,
       :doi:`10.1051/0004-6361/201629272`, :bibcode:`2016A&A...595A...1G`.
    .. [2] Gaia Collaboration, Vallenari, A., Brown, A. G. A., et al. (2023),
       "Gaia Data Release 3. Summary of the content and survey properties",
       Astronomy & Astrophysics, 674, A1, :doi:`10.1051/0004-6361/202243940`,
       :bibcode:`2023A&A...674A...1G`.
    .. [3] Gaia Collaboration (2022), "VizieR Online Data Catalog: Gaia DR3
       Part 1. Main source", :bibcode:`2022yCat.1355....0G`.
    """

    name = 'gaiadr3'
    description = 'Gaia Data Release 3 (Gaia Collaboration, 2022)'
    bibcode = '2023A&A...674A...1G'
    available_filters_doc = {
        'G': 'Gaia G-band mean magnitude',
        'BP': 'Gaia integrated BP-band mean magnitude',
        'RP': 'Gaia integrated RP-band mean magnitude'
    }
    backends = (
        VizierBackend('I/355/gaiadr3'),
        ESAGaiaTAPBackend('gaiadr3.gaia_source')
    )

    _ref_epoch: float = 2016.0
    _base_pre_columns: tuple[str, ...] = (
        '+_r', 'DR3Name', 'Source', 'RA_ICRS', 'DE_ICRS', 'pmRA', 'pmDE'
    )
    _mag_columns: dict[str, tuple[str, str]] = {
        'G': ('Gmag', 'e_Gmag'),
        'BP': ('BPmag', 'e_BPmag'),
        'RP': ('RPmag', 'e_RPmag')
    }
    _base_post_columns: tuple[str, ...] = (
        'Plx', 'e_Plx', 'RV', 'e_RV', 'VarFlag', 'NSS', 'Gal', 'QSO', 'Dup'
    )
    _vizier_columns: tuple[str, ...] = (
        *_base_pre_columns,
        'Gmag', 'e_Gmag', 'BPmag', 'e_BPmag', 'RPmag', 'e_RPmag',
        *_base_post_columns
    )

    def _requested_vizier_columns(self) -> list[str]:
        """Return VizieR columns restricted to requested photometric bands."""
        mag_cols: list[str] = []
        for band in self.filters:
            mag_cols.extend(self._mag_columns[band])
        return _append_unique_columns(
            [*self._base_pre_columns, *mag_cols, *self._base_post_columns],
            self._extra_columns
        )

    def __init__(self, center: SkyCoord | str | bytes | _t.Sequence[float | str] | _npt.NDArray,
                 radius: float | str | bytes | Angle | _u.Quantity,
                 band: str | _t.Sequence[str] | None='all',
                 max_g_mag: float | None=None, *, backend: str='auto',
                 find_mirror: bool=False,
                 extra_columns: _t.Sequence[str] | str | None=None) -> None:
        """Query Gaia DR3 for the requested field and populate this catalog."""
        if max_g_mag is not None and isinstance(max_g_mag, (bool, np.bool_)):
            raise TypeError('max_g_mag must be a real number or None.')
        self._max_g_mag = max_g_mag
        super().__init__(
            center, radius, band=band, backend=backend,
            find_mirror=find_mirror, extra_columns=extra_columns
        )

    @property
    def max_g_mag(self) -> float | None:
        """Return the faint Gaia G-band magnitude cut applied to the query."""
        return self._max_g_mag

    @property
    def reference_epoch(self) -> float:
        """Return the Gaia DR3 astrometric reference epoch in Julian years."""
        return self._ref_epoch

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR ``I/355/gaiadr3`` or ESA TAP ``gaiadr3.gaia_source``."""
        if backend.name == 'vizier':
            col_filters = ({'Gmag': f'<{self._max_g_mag}'}
                           if self._max_g_mag is not None else None)
            cols = self._requested_vizier_columns()
            return backend.query_region(
                self._center, self._radius, columns=cols,
                column_filters=col_filters, find_mirror=self._find_mirror
            )
        cols = ['source_id', 'designation', 'ra', 'dec', 'pmra', 'pmdec',
                'parallax', 'parallax_error', 'radial_velocity',
                'radial_velocity_error', 'phot_variable_flag',
                'non_single_star', 'in_galaxy_candidates',
                'in_qso_candidates', 'duplicated_source']
        for band in self.filters:
            b = band.lower()
            cols.extend([f'phot_{b}_mean_mag', f'phot_{b}_mean_flux_over_error'])
        cols = _append_unique_columns(cols, self._extra_columns)
        where = (f'phot_g_mean_mag < {float(self._max_g_mag)}'
                 if self._max_g_mag is not None else None)
        return backend.query_region(self._center, self._radius,
                                    columns=cols, where=where)

    def _normalize_esa_table(self, table: _Table) -> _Table:
        """Normalize ESA Gaia TAP rows to the shared Gaia DR3 schema."""
        mapping = {
            'source_id': 'Source', 'designation': 'DR3Name',
            'ra': 'RA_ICRS', 'dec': 'DE_ICRS',
            'pmra': 'pmRA', 'pmdec': 'pmDE',
            'parallax': 'Plx', 'parallax_error': 'e_Plx',
            'radial_velocity': 'RV', 'radial_velocity_error': 'e_RV',
            'phot_variable_flag': 'VarFlag', 'non_single_star': 'NSS',
            'in_galaxy_candidates': 'Gal', 'in_qso_candidates': 'QSO',
            'duplicated_source': 'Dup'
        }
        for band in self.filters:
            mapping[f'phot_{band.lower()}_mean_mag'] = f'{band}mag'
        rename_columns(table, mapping)

        mag_coeff = 2.5 / np.log(10.0)
        for band in self.filters:
            snr_col = f'phot_{band.lower()}_mean_flux_over_error'
            if snr_col in table.colnames:
                snr = _masked_to_float(table[snr_col])
                err = np.full(len(table), np.nan, dtype=float)
                valid = snr > 0
                err[valid] = mag_coeff / snr[valid]
                table[f'e_{band}mag'] = err * _u.mag
                table.remove_column(snr_col)
        return sort_by_separation(table, self._center, 'RA_ICRS', 'DE_ICRS')

    def source_id(self) -> _npt.NDArray[np.int64]:
        """Return 64-bit Gaia DR3 numeric source IDs in source order."""
        query = self._require_query()
        return _masked_to_int(query['Source'], dtype=np.int64)

    def parallax(self) -> QFloat:
        """Return measured parallaxes and standard errors in milliarcseconds.

        Values follow catalog source order; no distance inference is performed.
        """
        query = self._require_query()
        return QFloat(_masked_to_float(query['Plx']),
                      _masked_to_float(query['e_Plx']),
                      unit='mas')

    def radial_velocity(self) -> QFloat:
        """Return radial velocities and errors in km/s, in source order."""
        query = self._require_query()
        return QFloat(_masked_to_float(query['RV'], dtype='f4'),
                      _masked_to_float(query['e_RV'], dtype='f4'),
                      unit='km/s')

    def phot_variable_flag(self) -> _npt.NDArray[np.bool_]:
        """Return True for stored values other than 'CONSTANT'.

        Unavailable/unclassified strings also satisfy this comparison. Inspect
        the original ``VarFlag`` query column before interpreting True as
        variability.
        """
        query = self._require_query()
        return np.array([string_fix(val) != 'CONSTANT'
                         for val in query['VarFlag']], dtype=bool)

    def non_single_star(self) -> _npt.NDArray[np.int16]:
        """Return the stored DR3 non-single-star (``NSS``) bitmask."""
        query = self._require_query()
        return _masked_to_int(query['NSS'], dtype=np.int16)

    def in_galaxy_candidates(self) -> _npt.NDArray[np.bool_]:
        """Return the DR3 galaxy-candidate flag (``Gal``) in source order."""
        query = self._require_query()
        return _masked_to_bool(query['Gal'])

    def in_qso_candidates(self) -> _npt.NDArray[np.bool_]:
        """Return the DR3 QSO-candidate indicator (``QSO``) in source order."""
        query = self._require_query()
        return _masked_to_bool(query['QSO'])

    def duplicated_source(self) -> _npt.NDArray[np.bool_]:
        """Return the DR3 duplicated-source flag (``Dup``) in source order."""
        query = self._require_query()
        return _masked_to_bool(query['Dup'])

    @staticmethod
    def _filter_magnitudes(query: _Table, band: str) -> QFloat:
        """Extract QFloat magnitudes and errors for a Gaia passband."""
        mag_col = f'{band}mag'
        err_col = f'e_{band}mag'
        unit = query[mag_col].unit  # type: ignore[union-attr]
        if unit is None or isinstance(unit, _u.UnrecognizedUnit):
            unit = _u.mag
        mag = _masked_to_float(query[mag_col])
        mag_err = (_masked_to_float(query[err_col])
                   if err_col in query.colnames else None)
        return QFloat(mag, uncertainty=mag_err, unit=unit)

    def _parse_table(self, table: _Table, backend: CatalogBackend) -> None:
        """Normalize backend results and initialize ``SourcesCatalog``."""
        if backend.name == 'esa':
            table = self._normalize_esa_table(table)
        self._query = table

        ra = _column_quantity(self._query['RA_ICRS'], _u.deg)
        dec = _column_quantity(self._query['DE_ICRS'], _u.deg)
        pmra = _column_quantity(self._query['pmRA'], _u.mas / _u.yr)
        pmdec = _column_quantity(self._query['pmDE'], _u.mas / _u.yr)
        sk = SkyCoord(ra, dec, frame='icrs',
                      obstime=Time(self._ref_epoch, format='jyear'),
                      pm_ra_cosdec=pmra, pm_dec=pmdec)

        ids = [string_fix(val) for val in self._query['DR3Name']]
        mag = {band: self._filter_magnitudes(self._query, band)
               for band in self.filters}
        SourcesCatalog.__init__(self, sk, ids=ids, mag=mag)


class GaiaSyntPhotCatalog(SurveyCatalog):
    """Gaia DR3 Synthetic Photometry Catalogue via VizieR or ESA Gaia TAP."""

    name = 'gaia_syntphot'
    description = 'Gaia DR3 Synthetic Photometry Catalogue (Gaia Collaboration, 2023)'
    bibcode = '2023A&A...674A..33G'
    available_filters_doc = {
        'U': 'Synthetic Johnson-Kron-Cousins U magnitude',
        'B': 'Synthetic Johnson-Kron-Cousins B magnitude',
        'V': 'Synthetic Johnson-Kron-Cousins V magnitude',
        'R': 'Synthetic Johnson-Kron-Cousins R magnitude',
        'I': 'Synthetic Johnson-Kron-Cousins I magnitude',
        'u': 'Synthetic SDSS u magnitude',
        'g': 'Synthetic SDSS g magnitude',
        'r': 'Synthetic SDSS r magnitude',
        'i': 'Synthetic SDSS i magnitude',
        'z': 'Synthetic SDSS z magnitude',
        'y': 'Synthetic PS1 y magnitude'
    }
    backends = (
        VizierBackend('I/360/syntphot'),
        ESAGaiaTAPBackend(
            'gaiadr3.synthetic_photometry_gspc',
            ra_col='g.ra', dec_col='g.dec',
            from_clause=('gaiadr3.gaia_source AS g '
                         'JOIN gaiadr3.synthetic_photometry_gspc AS s USING(source_id)'),
            extra_schema_columns=('ra', 'dec')
        )
    )
    vizier_columns = ('+_r', 'Source', 'RA_ICRS', 'DE_ICRS', 'E(BP/RP)corr')
    ra_column = 'RA_ICRS'
    dec_column = 'DE_ICRS'
    err_mag_column = None
    epoch_value = 2016.0
    epoch_format = 'jyear'
    id_columns = ('Source',)
    id_prepend = 'Gaia DR3'

    _ESA_BAND_MAP: dict[str, str] = {
        'U': 'u_jkc_mag', 'B': 'b_jkc_mag', 'V': 'v_jkc_mag', 'R': 'r_jkc_mag',
        'I': 'i_jkc_mag', 'u': 'u_sdss_mag', 'g': 'g_sdss_mag', 'r': 'r_sdss_mag',
        'i': 'i_sdss_mag', 'z': 'z_sdss_mag', 'y': 'y_ps1_mag'
    }

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query VizieR ``I/360/syntphot`` or ESA Gaia Archive TAP join."""
        if backend.name == 'esa':
            cols = ['g.source_id', 'g.ra', 'g.dec', 's.c_star']
            for band in self.filters:
                cols.append(f's.{self._ESA_BAND_MAP[band]}')
            for col in self._extra_columns:
                col_ref = col if '.' in col else f's.{col}'
                if col_ref not in cols:
                    cols.append(col_ref)
            return backend.query_region(self._center, self._radius, columns=cols)
        return super()._query_backend(backend)

    def _normalize_backend_table(self, table: _Table, backend: CatalogBackend) -> _Table:
        """Normalize ESA synthetic photometry column names."""
        if backend.name != 'esa':
            return table
        mapping = {'source_id': 'Source', 'ra': 'RA_ICRS',
                   'dec': 'DE_ICRS', 'c_star': 'E(BP/RP)corr'}
        for band in self.filters:
            mapping[self._ESA_BAND_MAP[band]] = f'{band}mag'
        rename_columns(table, mapping)
        return sort_by_separation(table, self._center, 'RA_ICRS', 'DE_ICRS')


gaiadr3 = GaiaDR3Catalog
gaia_syntphot = GaiaSyntPhotCatalog
