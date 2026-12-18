# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Query and match objects in the Gaia DR3 catalog via VizieR."""

from __future__ import annotations

import typing as _t
import numpy.typing as _npt
from astropy import units as _u
from astropy.coordinates import Angle, SkyCoord
from astropy.table import Table as _Table

import numpy as np
from astropy.time import Time
from astroquery.vizier import Vizier

from ._archive_backends import (available_columns_with_fallback, query_gaiadr3_esa,
                                query_with_vizier_fallback, validate_backend)
from ._online_tools import (_append_unique_columns, _ClassOrInstanceMethod, _column_quantity,
                            _create_astroquery_client, _masked_to_bool, _masked_to_float,
                            _masked_to_int, _normalize_extra_columns)
from ._sources_catalog import EmptyCatalogError, _OnlineSourcesCatalog, SourcesCatalog
from ..math import QFloat
from ..py_utils import string_fix


__all__ = ['GaiaDR3SourcesCatalog', 'gaiadr3']


class GaiaDR3SourcesCatalog(_OnlineSourcesCatalog):
    """Sources catalog from the Gaia DR3 catalog via VizieR [1]_, [2]_, [3]_.

    This class queries the VizieR Gaia DR3 main catalog table
    (``I/355/gaiadr3``) directly through ``astroquery.vizier.Vizier``,
    keeping Gaia DR3 separate from the generic YAML VizieR catalog definitions
    so Gaia-specific astrometric, variability and multiplicity indicators can
    be exposed directly. It does not expose every supplementary Gaia Archive
    table.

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
        Filters to query photometric information. If `None`, photometric
        information is disabled. If ``'all'`` (default), all available
        filters are queried. If a list, all listed filters are queried.
    max_g_mag
        Maximum G-band magnitude to query (applied server-side via VizieR
        ``Gmag < max_g_mag``). If `None`, no magnitude filtering is performed.
        Default is `None`.
    find_mirror
        If `True`, ask Astroquery to select the fastest available VizieR mirror
        (and SIMBAD mirror when resolving object-name centers). Requires
        ``astroquery>=0.4.12``; older versions emit a warning and use the
        default servers. Default is `False`.
    backend
        Query backend selector: ``'auto'`` (default), ``'vizier'``, or
        ``'alternative'``. With ``'auto'``, queries try VizieR first and
        automatically fall back to the ESA Gaia Archive TAP service if VizieR
        fails or returns no rows. ``'vizier'`` disables the ESA fallback, and
        ``'alternative'`` queries the ESA Gaia Archive directly.
    extra_columns
        Optional column name or sequence of extra column names to include
        in the query table beyond the catalog's default columns and requested
        ``band`` magnitudes. Columns are retained on ``query_table``.

    Raises
    ------
    ValueError
        If a ``band`` not available in the filters is passed or
        ``extra_columns`` contains non-string/empty entries.

    References
    ----------
    .. [1] Gaia Collaboration, Prusti, T., de Bruijne, J. H. J., et al. (2016),
       "The Gaia mission", Astronomy & Astrophysics, 595, A1,
       :doi:`10.1051/0004-6361/201629272`, :bibcode:`2016A&A...595A...1G`.
    .. [2] Gaia Collaboration, Vallenari, A., Brown, A. G. A., et al. (2023),
       "Gaia Data Release 3. Summary of the content and survey properties",
       Astronomy & Astrophysics, 674, A1, :doi:`10.1051/0004-6361/202243940`,
       :bibcode:`2023A&A...674A...1G`.
    .. [3] Ochsenbein, F., Bauer, P., & Marcout, J. (2000), "The VizieR
       database of astronomical catalogues", Astronomy and Astrophysics
       Supplement Series, 143, 23-32, :doi:`10.1051/aas:2000169`,
       :bibcode:`2000A&AS..143...23O`.
    """

    _table: str = 'I/355/gaiadr3'
    _ref_epoch: float = 2016.0
    _available_filters: list[str] = ['G', 'BP', 'RP']
    _base_pre_columns: list[str] = ['+_r', 'DR3Name', 'Source', 'RA_ICRS', 'DE_ICRS', 'pmRA', 'pmDE']
    _mag_columns: dict[str, tuple[str, str]] = {
        'G': ('Gmag', 'e_Gmag'), 'BP': ('BPmag', 'e_BPmag'), 'RP': ('RPmag', 'e_RPmag')
    }
    _base_post_columns: list[str] = ['Plx', 'e_Plx', 'RV', 'e_RV', 'VarFlag', 'NSS', 'Gal', 'QSO', 'Dup']
    _columns: list[str] = [
        *_base_pre_columns, 'Gmag', 'e_Gmag', 'BPmag', 'e_BPmag', 'RPmag', 'e_RPmag', *_base_post_columns
    ]

    def __init__(self, center: SkyCoord | str | bytes | _t.Sequence[float | str] | _npt.NDArray,
                 radius: float | str | bytes | Angle | _u.Quantity,
                 band: str | _t.Sequence[str] | None='all', max_g_mag: float | None=None, *,
                 find_mirror: bool=False, backend: _t.Literal['auto', 'vizier', 'alternative']='auto',
                 extra_columns: _t.Sequence[str] | str | None=None) -> None:
        """Configure the Gaia query and retrieve the requested field."""
        self._max_g_mag = max_g_mag
        self._backend = validate_backend(backend, 'gaiadr3')
        self._extra_columns = _normalize_extra_columns(extra_columns)
        super().__init__(center, radius=radius, band=band,
                         find_mirror=find_mirror)

    @property
    def extra_columns(self) -> list[str]:
        """Return requested extra query column names."""
        return list(self._extra_columns)

    @_ClassOrInstanceMethod
    def available_columns(cls, backend: _t.Literal['auto', 'vizier', 'alternative'] | None=None, *,
                          find_mirror: bool=False) -> list[str]:
        """List available Gaia DR3 column names on VizieR or ESA Gaia TAP."""
        if isinstance(cls, GaiaDR3SourcesCatalog):
            resolved_backend = cls._backend if backend is None else backend
            resolved_mirror = find_mirror or cls._find_mirror
        else:
            resolved_backend = 'auto' if backend is None else backend
            resolved_mirror = find_mirror
        return available_columns_with_fallback(
            'gaiadr3', GaiaDR3SourcesCatalog._table, resolved_backend, find_mirror=resolved_mirror
        )

    def _requested_columns(self) -> list[str]:
        """Return VizieR columns restricted to requested photometric bands."""
        mag_cols: list[str] = []
        for band in self.filters:
            mag_cols.extend(self._mag_columns[band])
        return _append_unique_columns(
            [*self._base_pre_columns, *mag_cols, *self._base_post_columns], self._extra_columns
        )

    def _setup_catalog(self) -> None:
        """Configure the VizieR Gaia DR3 client without a row limit."""
        if self._backend == 'alternative':
            self._v = None
            return
        column_filters = ({'Gmag': f'<{self._max_g_mag}'} if self._max_g_mag is not None else {})
        self._v = _create_astroquery_client(
            Vizier, catalog=self._table, columns=self._requested_columns(),
            column_filters=column_filters, find_mirror=self._find_mirror
        )
        self._v.ROW_LIMIT = -1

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

    def _query_backend_table(self) -> _Table:
        """Fetch raw Gaia DR3 rows from VizieR or ESA Gaia Archive TAP."""
        return query_with_vizier_fallback(
            'gaiadr3', self._backend, self._v, self._center, self._radius,
            lambda: query_gaiadr3_esa(
                self._center, self._radius, self.filters,
                max_g_mag=self._max_g_mag, extra_columns=self._extra_columns
            ),
            empty_error='No online catalog result found.'
        )

    def _do_query(self) -> None:
        """Query Gaia DR3 and populate coordinates, IDs and photometry."""
        table = self._query_backend_table()
        if table is None:
            raise RuntimeError('No online catalog result found.')
        if len(table) == 0:
            raise EmptyCatalogError(
                "No sources found in 'gaiadr3' for the requested region."
            )
        self._query = table

        ra = _column_quantity(self._query['RA_ICRS'], _u.deg)
        dec = _column_quantity(self._query['DE_ICRS'], _u.deg)
        pmra = _column_quantity(self._query['pmRA'], _u.mas / _u.yr)
        pmdec = _column_quantity(self._query['pmDE'], _u.mas / _u.yr)
        sk = SkyCoord(ra, dec, frame='icrs',
                      obstime=Time(self._ref_epoch, format='jyear'),
                      pm_ra_cosdec=pmra, pm_dec=pmdec)
        ids = np.array([string_fix(i) for i in self._query['DR3Name']])

        mag = {f: self._filter_magnitudes(self._query, f) for f in self.filters}
        SourcesCatalog.__init__(self, sk, ids=ids, mag=mag)


gaiadr3 = GaiaDR3SourcesCatalog
