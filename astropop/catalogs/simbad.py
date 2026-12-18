# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Query and match objects in the CDS SIMBAD database."""

from __future__ import annotations

import typing as _t
import warnings

import numpy as np
import numpy.typing as _npt
from astropy import units as _u
from astropy.coordinates import Angle, SkyCoord
from astropy.table import Table as _Table
from astroquery.simbad import Simbad
from astroquery.simbad.core import SimbadClass as _SimbadClass

from ..py_utils import string_fix
from ._online_tools import (_ClassOrInstanceMethod, _column_quantity, _create_astroquery_client,
                            _timeout_retry, astroquery_query, astroquery_skycoord)
from ._sources_catalog import _OnlineSourcesCatalog, SourcesCatalog
from .backends import CatalogBackend

__all__ = ['SimbadBackend', 'SimbadCatalog', 'simbad', 'simbad_query_id']

_DEFAULT_NAME_ORDER: tuple[str, ...] = (
    'MAIN_ID', 'NAME', 'HD', 'HR', 'HIP', 'TYC', 'AAVSO'
)


class SimbadBackend(CatalogBackend):
    """Query backend for the CDS SIMBAD TAP service via Astroquery."""

    def __init__(self, *, name: str='simbad', label: str='SIMBAD') -> None:
        """Initialize the SIMBAD backend metadata."""
        self.name = name
        self.label = label

    def create_client(self, fields: _t.Sequence[str] | None=None, *,
                      find_mirror: bool=False, row_limit: int=-1) -> _t.Any:
        """Create and configure an Astroquery SIMBAD client."""
        client = _create_astroquery_client(Simbad, find_mirror=find_mirror)
        client.ROW_LIMIT = row_limit
        if fields:
            client.add_votable_fields(*fields)
        return client

    def query_region(self, center: SkyCoord, radius: Angle,
                     columns: _t.Sequence[str] | None=None, **kwargs: _t.Any) -> _Table:
        """Query SIMBAD for objects inside ``radius`` around ``center``."""
        find_mirror = bool(kwargs.get('find_mirror', False))
        client = kwargs.get('client')
        if client is None:
            client = self.create_client(fields=columns, find_mirror=find_mirror)
        raw_query = astroquery_query(client.query_region, center, radius=radius)
        if raw_query is None:
            raise RuntimeError('No online catalog result found.')
        return raw_query  # type: ignore[return-value]

    def available_columns(self, **kwargs: _t.Any) -> list[str]:
        """List available SIMBAD VOTable field names from Astroquery."""
        find_mirror = bool(kwargs.get('find_mirror', False))
        client = kwargs.get('client')
        if client is None:
            client = _create_astroquery_client(Simbad, find_mirror=find_mirror)
        fields = _timeout_retry(client.list_votable_fields)
        return [str(name) for name in fields['name']]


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
    """Query name ids for a star in Simbad. See simbad_query_id."""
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
                    ids = [string_fix(x) for x in identifiers['id']]
            for obj_id in ids:
                if obj_id.startswith(i + ' '):
                    return _strip_spaces(obj_id)
    return ''


def simbad_query_id(ra: float | _npt.ArrayLike, dec: float | _npt.ArrayLike,
                    limit_angle: float | str | bytes | Angle | _u.Quantity,
                    name_order: _t.Sequence[str] | None=None, *,
                    find_mirror: bool=False) -> str | list[str]:
    """Query name ids for a star or list of stars in Simbad.

    Parameters
    ----------
    ra, dec
        RA and DEC decimal degrees coordinates to query.
    limit_angle
        Angle limit for Simbad query. Numeric values are passed through to
        Astroquery, whereas strings or angular quantities set explicit units
        (for example ``'5 arcsec'``).
    name_order
        Order of priority of names to select.
        Default: ``['MAIN_ID', 'NAME', 'HD', 'HR', 'HIP', 'TYC', 'AAVSO']``
    find_mirror
        If `True`, ask Astroquery to select the fastest available SIMBAD
        mirror when supported (``astroquery>=0.4.12``). Default is `False`.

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


class SimbadCatalog(_OnlineSourcesCatalog):
    """Sources catalog from the CDS SIMBAD database [1]_.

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
        Filters to query photometric information. Default is `None`.
    backend
        Backend selector (``'auto'`` or ``'simbad'``).
    find_mirror
        If `True`, ask Astroquery to select the fastest available SIMBAD
        mirror when supported (``astroquery>=0.4.12``). Default is `False`.
    extra_columns
        Optional extra SIMBAD VOTable field names to include in the query
        table (for example ``'otype'`` or ``['otype', 'sp_type']``).

    References
    ----------
    .. [1] Wenger, M., Ochsenbein, F., Egret, D., et al. (2000), "The SIMBAD
       astronomical database. The CDS reference database for astronomical
       objects", Astronomy and Astrophysics Supplement Series, 143, 9-22,
       :doi:`10.1051/aas:2000332`, :bibcode:`2000A&AS..143....9W`.
    """

    name = 'simbad'
    description = 'SIMBAD Astronomical Database (Wenger+, 2000)'
    bibcode = '2000A&AS..143....9W'
    available_filters_doc = {
        'B': 'Johnson B magnitude', 'V': 'Johnson V magnitude',
        'R': 'Cousins R magnitude', 'I': 'Cousins I magnitude',
        'J': '2MASS J magnitude', 'H': '2MASS H magnitude',
        'K': '2MASS K magnitude', 'u': 'SDSS u magnitude',
        'g': 'SDSS g magnitude', 'r': 'SDSS r magnitude',
        'i': 'SDSS i magnitude', 'z': 'SDSS z magnitude'
    }
    backends = (SimbadBackend(),)

    _s: _SimbadClass | None = None

    def __init__(self, center: SkyCoord | str | bytes | _t.Sequence[float | str] | _npt.NDArray,
                 radius: float | str | bytes | Angle | _u.Quantity,
                 band: str | _t.Sequence[str] | None=None, *,
                 backend: str='auto', find_mirror: bool=False,
                 extra_columns: _t.Sequence[str] | str | None=None) -> None:
        """Query the requested field with photometry disabled by default."""
        super().__init__(
            center, radius, band=band, backend=backend,
            find_mirror=find_mirror, extra_columns=extra_columns
        )

    @_ClassOrInstanceMethod
    def available_columns(cls, *, backend: str | None=None,
                          find_mirror: bool=False) -> list[str]:
        """List available SIMBAD VOTable field names from Astroquery."""
        if isinstance(cls, SimbadCatalog):
            resolved_backend = backend or cls._backend
            resolved_mirror = find_mirror or cls._find_mirror
            candidates = type(cls)._resolve_backends(resolved_backend)
            client = (
                cls._s if cls._s is not None and not find_mirror else None
            )
            return candidates[0].available_columns(
                find_mirror=resolved_mirror, client=client
            )
        candidates = cls._resolve_backends(backend or 'auto')
        return candidates[0].available_columns(find_mirror=find_mirror)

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

    def _query_backend(self, backend: CatalogBackend) -> _Table:
        """Query the SIMBAD backend using the configured client."""
        return backend.query_region(
            self._center, self._radius, find_mirror=self._find_mirror,
            client=self._s
        )

    def _parse_table(self, table: _Table, backend: CatalogBackend) -> None:
        """Normalize SIMBAD TAP rows and initialize ``SourcesCatalog``."""
        query = _normalize_tap_result(table, self.filters)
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


simbad = SimbadCatalog
