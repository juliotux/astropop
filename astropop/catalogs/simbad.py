# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Query and match objects in Simbad database."""

from __future__ import annotations

import typing as _t
import numpy.typing as _npt
from astropy import units as _u
from astropy.coordinates import Angle, SkyCoord
from astropy.table import Table as _Table
from astroquery.simbad.core import SimbadClass as _SimbadClass

import numpy as np
import warnings
from astroquery.simbad import Simbad

from ._sources_catalog import EmptyCatalogError, _OnlineSourcesCatalog, SourcesCatalog
from ._online_tools import (_ClassOrInstanceMethod, _column_quantity, _create_astroquery_client,
                            _normalize_extra_columns, _timeout_retry, astroquery_query,
                            astroquery_skycoord)
from ..py_utils import string_fix


__all__ = ['simbad_query_id', 'SimbadSourcesCatalog', 'simbad']

_DEFAULT_NAME_ORDER: tuple[str, ...] = (
    'MAIN_ID', 'NAME', 'HD', 'HR', 'HIP', 'TYC', 'AAVSO'
)


def _normalize_tap_result(query: _Table, filters: _t.Sequence[str]) -> _Table:
    """Pivot TAP flux rows into one legacy-shaped row per source.

    Keep filter names case-sensitive and preserve masked photometry as NaN.
    Coordinates from TAP remain in degrees.
    """
    source_rows: dict[object, int] = {}
    first_indices: list[int] = []
    for idx, source in enumerate(query['main_id']):  # type: ignore[arg-type]
        if source not in source_rows:
            source_rows[source] = len(first_indices)
            first_indices.append(idx)

    result: _Table = query[first_indices].copy()  # type: ignore[assignment,union-attr]
    for key in ('main_id', 'ra', 'dec', 'pmra', 'pmdec', 'coo_bibcode'):
        result.rename_column(key, key.upper())

    if not filters:
        return result

    n_sources = len(result)
    values = {band: np.full(n_sources, np.nan) for band in filters}
    errors = {band: np.full(n_sources, np.nan) for band in filters}
    bibcodes = {band: [''] * n_sources for band in filters}
    seen_band = {band: [False] * n_sources for band in filters}

    filter_set = set(filters)
    for row in query:  # type: ignore[assignment]
        band: str = row['flux.filter']  # type: ignore[index]
        if band not in filter_set:
            continue
        row_idx = source_rows[row['main_id']]  # type: ignore[index]
        if seen_band[band][row_idx]:
            continue
        seen_band[band][row_idx] = True
        if not np.ma.is_masked(row['flux']):  # type: ignore[index]
            values[band][row_idx] = row['flux']  # type: ignore[index]
        if not np.ma.is_masked(row['flux_err']):  # type: ignore[index]
            errors[band][row_idx] = row['flux_err']  # type: ignore[index]
        if not np.ma.is_masked(row['flux.bibcode']):  # type: ignore[index]
            bibcodes[band][row_idx] = string_fix(row['flux.bibcode'])  # type: ignore[index]

    for band in filters:
        result[f'FLUX_{band}'] = values[band]
        result[f'FLUX_ERROR_{band}'] = errors[band]
        result[f'FLUX_BIBCODE_{band}'] = bibcodes[band]
    return result


def _strip_spaces(name: str | bytes) -> str:
    """Strip SIMBAD ``NAME `` / leading ``*`` prefixes and collapse spaces."""
    cleaned = ' '.join(string_fix(name).split())
    return cleaned.removeprefix('NAME ').lstrip('* ').strip()


def _simbad_query_id(ra: float, dec: float, limit_angle: float | str | bytes | Angle | _u.Quantity,
                     name_order: _t.Sequence[str] | None=None, *, find_mirror: bool=False,
                     simbad: _SimbadClass | None=None) -> str:
    """Query name ids for a star in Simbad. See simbad_query_id.

    Parameters
    ----------
    ra, dec
        RA and DEC decimal degrees coordinates to query.
    limit_angle
        Maximum radius for search. If a string value is passed, it must be
        readable by astropy.coordinates.Angle. If a float value is passed,
        it will be interpreted as a decimal degree radius.
    name_order
        Order of priority of name prefixes to query. None will use the default
        order of ['MAIN_ID', 'NAME', 'HD', 'HR', 'HIP', 'TYC', 'AAVSO'].
        Default: None
    find_mirror
        If `True`, ask Astroquery to select the fastest available SIMBAD mirror
        when creating a client. Ignored when ``simbad`` is provided. Default is
        `False`.
    simbad
        Pre-configured Astroquery SIMBAD client to reuse across queries. If
        `None`, a new client is created.

    Returns
    -------
    result
        The ID of each object queried. If a single object is queried,
        a string is returned. If a list of objects is queried, a list
        of strings is returned.
    """
    resolved_order = (list(_DEFAULT_NAME_ORDER) if name_order is None
                      else [str(x) for x in np.atleast_1d(name_order)])

    s = (simbad if simbad is not None
         else _create_astroquery_client(Simbad, find_mirror=find_mirror))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        q = _timeout_retry(s.query_region,
                           SkyCoord(ra, dec, unit=(_u.degree, _u.degree)),
                           radius=limit_angle)

    if q is not None and len(q):
        coords = SkyCoord(q['ra'], q['dec'], unit='deg')
        center = SkyCoord(ra, dec, unit='deg')
        q = q[np.argsort(coords.separation(center))]
        name = string_fix(q['main_id'][0])
        ids: list[str] | None = None
        for i in resolved_order:
            if i == 'MAIN_ID' or name.startswith(i + ' '):
                return _strip_spaces(name)
            if ids is None:
                identifiers = _timeout_retry(s.query_objectids, name)
                if identifiers is None or len(identifiers) == 0:
                    ids = []
                else:
                    ids = [string_fix(val) for val in identifiers['id']]
            for k in ids:
                if k.startswith(i + ' '):
                    return _strip_spaces(k)
    # If nothing is found, return empty string
    return ''


def simbad_query_id(ra: _npt.ArrayLike, dec: _npt.ArrayLike,
                    limit_angle: float | str | bytes | Angle | _u.Quantity,
                    name_order: _t.Sequence[str] | None=None, *,
                    find_mirror: bool=False) -> str | list[str]:
    """Query name ids for a star in Simbad.

    Parameters
    ----------
    ra, dec
        RA and DEC decimal degrees coordinates to query. If more than one
        object is queried, ra and dec must be lists of the same length.
    limit_angle
        Maximum radius for search.
    name_order
        Order of priority of name prefixes to query. None will use the default
        order of ['MAIN_ID', 'NAME', 'HD', 'HR', 'HIP', 'TYC', 'AAVSO'].
        Default: None
    find_mirror
        If `True`, ask Astroquery to select the fastest available SIMBAD mirror
        before querying identifiers. Requires ``astroquery>=0.4.12``; older
        versions emit a warning and use the default server. Default is `False`.

    Returns
    -------
    result
        The ID of each object queried. If a single object is queried,
        a string is returned. If a list of objects is queried, a list
        of strings is returned.
    """
    s = _create_astroquery_client(Simbad, find_mirror=find_mirror)
    if np.ndim(ra) == 0 and np.ndim(dec) == 0:
        return _simbad_query_id(float(np.asarray(ra).item()),
                                float(np.asarray(dec).item()), limit_angle,
                                name_order=name_order,
                                find_mirror=find_mirror, simbad=s)

    ra_arr = np.asarray(ra, dtype=float)
    dec_arr = np.asarray(dec, dtype=float)
    if ra_arr.ndim != 1 or dec_arr.ndim != 1 or len(ra_arr) != len(dec_arr):
        raise ValueError('ra and dec must be 1-D sequences of equal length.')
    if len(ra_arr) == 0:
        return []
    return [
        _simbad_query_id(float(r), float(d), limit_angle,
                         name_order=name_order,
                         find_mirror=find_mirror, simbad=s)
        for r, d in zip(ra_arr, dec_arr)
    ]


class SimbadSourcesCatalog(_OnlineSourcesCatalog):
    """Sources catalog from the SIMBAD astronomical database [1]_.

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
        Filters to query photometric information. If `None` (default),
        photometric information is disabled. If ``'all'``, all available
        filters are queried. If a list, all listed filters are queried.
    find_mirror
        If `True`, ask Astroquery to select the fastest available SIMBAD
        mirror. Requires ``astroquery>=0.4.12``; older versions emit a warning
        and use the default server. Default is `False`.
    extra_columns
        Optional VOTable field name or sequence of field names to request via
        ``Simbad.add_votable_fields`` beyond the default coordinate,
        proper-motion and bibcode columns. Fields are retained on
        ``query_table``.

    Raises
    ------
    ValueError
        If a ``band`` not available in the filters is passed or
        ``extra_columns`` contains non-string/empty entries.

    References
    ----------
    .. [1] Wenger, M., Ochsenbein, F., Egret, D., et al. (2000), "The SIMBAD
       astronomical database. The CDS reference database for astronomical
       objects", Astronomy and Astrophysics Supplement Series, 143, 9-22,
       :doi:`10.1051/aas:2000332`, :bibcode:`2000A&AS..143....9W`.
    """

    _available_filters = ['B', 'V', 'R', 'I', 'J', 'H', 'K',
                          'u', 'g', 'r', 'i', 'z']
    _s: _SimbadClass | None = None

    def __init__(self, center: SkyCoord | str | bytes | _t.Sequence[float | str] | _npt.NDArray,
                 radius: float | str | bytes | Angle | _u.Quantity,
                 band: str | _t.Sequence[str] | None=None, *, find_mirror: bool=False,
                 extra_columns: _t.Sequence[str] | str | None=None) -> None:
        """Query the requested field with photometry disabled by default."""
        self._extra_columns = _normalize_extra_columns(extra_columns)
        # Just change the default behavior of band to None
        super(SimbadSourcesCatalog, self).__init__(center, radius, band, find_mirror=find_mirror)

    @property
    def extra_columns(self) -> list[str]:
        """Return requested extra SIMBAD VOTable field names."""
        return list(self._extra_columns)

    @_ClassOrInstanceMethod
    def available_columns(cls, *, find_mirror: bool=False) -> list[str]:
        """List available SIMBAD VOTable field names from Astroquery."""
        if isinstance(cls, SimbadSourcesCatalog):
            resolved_mirror = find_mirror or cls._find_mirror
            client = (
                cls._s
                if cls._s is not None and not find_mirror
                else _create_astroquery_client(Simbad, find_mirror=resolved_mirror)
            )
        else:
            client = _create_astroquery_client(Simbad, find_mirror=find_mirror)
        fields = _timeout_retry(client.list_votable_fields)
        return [str(name) for name in fields['name']]

    def _resolve_center(self, center: SkyCoord | str | bytes | _t.Sequence[float | str] | _npt.NDArray) -> SkyCoord:
        """Resolve search coordinates, reusing this catalog's SIMBAD client."""
        if isinstance(center, bytes):
            center = string_fix(center)
        if isinstance(center, str):
            try:
                return SkyCoord(center)
            except ValueError:
                self._s = _create_astroquery_client(
                    Simbad, find_mirror=self._find_mirror)
                return astroquery_skycoord(center, simbad=self._s)
        return astroquery_skycoord(center, find_mirror=self._find_mirror)

    def coordinates_bibcode(self) -> _npt.NDArray:
        """Return coordinate-reference bibcodes in source order."""
        query = self._require_query()
        return np.array(query['COO_BIBCODE'])

    def magnitudes_bibcode(self, band: str) -> _npt.NDArray:
        """Return photometry-reference bibcodes for a queried band.

        The band must be available in this catalog. Returned strings follow
        the source order; missing references may be empty strings.
        """
        self._ensure_band(band)
        query = self._require_query()
        return np.array(query[f'FLUX_BIBCODE_{band}'])

    def _setup_catalog(self) -> None:
        """Configure unlimited SIMBAD results and requested query fields."""
        if self._s is None:
            self._s = _create_astroquery_client(
                Simbad, find_mirror=self._find_mirror)
        self._s.ROW_LIMIT = -1
        self._s.add_votable_fields('pmra', 'pmdec', 'coo_bibcode')
        if self.filters:
            self._s.add_votable_fields('flux')
        if self._extra_columns:
            self._s.add_votable_fields(*self._extra_columns)

    def _do_query(self) -> None:
        """Query SIMBAD and populate identifiers, coordinates and photometry.

        Normalize TAP columns to the shared catalog schema and sort results
        by angular distance. Coordinates use ICRS at J2000 with proper motions.
        """
        raw_query = astroquery_query(self._s.query_region,  # type: ignore[union-attr]
                                     self._center,
                                     radius=self._radius)
        if raw_query is None:
            raise RuntimeError('No online catalog result found.')
        if len(raw_query) == 0:
            raise EmptyCatalogError(
                "No sources found in 'simbad' for the requested region."
            )
        query = _normalize_tap_result(raw_query, self.filters)  # type: ignore[arg-type]
        coords = SkyCoord(query['RA'], query['DEC'], unit='deg')
        order = np.argsort(coords.separation(self._center))
        query = query[order]  # type: ignore[assignment]
        self._query = query  # type: ignore[assignment]
        ids = np.array([string_fix(i) for i in query['MAIN_ID']])
        for band in self.filters:
            if self._mags_table is None:
                self._mags_table = _Table()
            m = np.array(query[f'FLUX_{band}'])
            mags_error = np.array(query[f'FLUX_ERROR_{band}'])
            self._mags_table[f'{band}'] = m
            self._mags_table[f'{band}_error'] = mags_error

        pmra = _column_quantity(query['PMRA'], _u.mas / _u.yr)
        pmdec = _column_quantity(query['PMDEC'], _u.mas / _u.yr)
        sk = SkyCoord(query['RA'], query['DEC'],
                      unit=('degree', 'degree'),
                      pm_ra_cosdec=pmra,
                      pm_dec=pmdec,
                      obstime='J2000.0', frame='icrs')

        SourcesCatalog.__init__(self, sk, ids=ids)


simbad = SimbadSourcesCatalog
