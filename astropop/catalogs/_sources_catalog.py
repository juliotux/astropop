# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Base classes for astronomical catalogs queries."""

from __future__ import annotations

import abc
import collections.abc as _cabc
import copy
import typing as _t
import numpy.typing as _npt
from astropy import units as _u
from astropy.time import Time as _Time
from astropy.table import Column as _Column, MaskedColumn as _MaskedColumn, Table
from .._typing import QuantityInput as _QuantityInput

import numpy as np
from astropy.coordinates import SkyCoord, Angle

from ..math.physical import QFloat
from ..logger import logger
from ._online_tools import astroquery_radius, \
                           astroquery_skycoord


def _mask_skycoord(skycoord: SkyCoord, nulls: _t.Sequence[int]) -> SkyCoord:
    """Return a copy of ``skycoord`` with NaN components at ``nulls``."""
    if not nulls:
        return skycoord.copy()

    null_idx = np.asarray(nulls, dtype=int)
    data: _t.Any = skycoord.data
    frame: _t.Any = skycoord.frame
    data_kw: dict[str, _t.Any] = {}
    for comp in data.components:
        arr = getattr(data, comp).copy()
        arr[null_idx] = np.nan * arr.unit
        data_kw[comp] = arr

    if 's' in data.differentials:
        diff = data.differentials['s']
        diff_kw: dict[str, _t.Any] = {}
        for comp in diff.components:
            arr = getattr(diff, comp).copy()
            arr[null_idx] = np.nan * arr.unit
            diff_kw[comp] = arr
        data_kw['differentials'] = type(diff)(**diff_kw, copy=False)

    rep = type(data)(**data_kw, copy=False)
    frame_attrs = {k: getattr(frame, k) for k in frame.frame_attributes}
    extra = {k: getattr(skycoord, k) for k in skycoord._extra_frameattr_names}
    return SkyCoord(rep, frame=frame.name,
                    representation_type=skycoord.representation_type,
                    **frame_attrs, **extra)


def _null_query_rows(table: Table, nulls: _t.Sequence[int]) -> None:
    """Mask or zero out unmatched rows in an auxiliary query table."""
    if not nulls:
        return
    null_idx = np.asarray(nulls, dtype=int)
    for name in table.colnames:
        col = table[name]
        if isinstance(col, _MaskedColumn):
            col.mask[null_idx] = True  # type: ignore[index]
        elif isinstance(col, _u.Quantity):
            arr = col.astype(float, copy=True)
            arr[null_idx] = np.nan * col.unit  # type: ignore[operator]
            table[name] = arr
        elif isinstance(col, SkyCoord):
            table[name] = _mask_skycoord(col, nulls)
        elif isinstance(col, _Time):
            mask = np.zeros(len(col), dtype=bool)
            mask[null_idx] = True
            table[name] = _Time(np.ma.array(col.value, mask=mask),
                                format=col.format, scale=col.scale)
        else:
            kind = col.dtype.kind  # type: ignore[union-attr]
            if kind == 'f':
                col[null_idx] = np.nan
            elif kind == 'U':
                col[null_idx] = ''
            elif kind == 'S':
                col[null_idx] = b''
            elif kind in ('i', 'u'):
                col[null_idx] = 0
            elif kind == 'b':
                col[null_idx] = False
            else:
                col[null_idx] = None


class SourcesCatalog:
    """Store source identifiers, coordinates and optional magnitudes.

    Coordinate arguments are forwarded to `~astropy.coordinates.SkyCoord`.
    This class wraps SkyCoord rather than subclassing it. Auxiliary query
    columns are retained separately from the normalized coordinate/photometry
    table.

    Parameters
    ----------
    ids
        Names or ids of the objects in the catalog.
    mag
        Dictionary of photometric magnitudes for each available filter. The
        keys are the names of the filters and the values are the photometric
        magnitudes of the object in a `~astropop.math.physical.QFloat` array.
        Photometry will be only available if this argument is set.
    ra, dec : `~numpy.typing.ArrayLike`, optional
        Right ascension and declination forwarded to SkyCoord. Supply explicit
        angular units for plain numerical arrays, for example ``unit='deg'``.
    pm_ra_cosdec, pm_dec : `~astropy.units.Quantity`, optional
        Proper motion of both coordinates.
    unit : `~astropy.units.Unit` or str or tuple
        Units for supplied coordinate values.
    obstime : object, optional
        Time of observation of the values. Used to compute proper
        motion on a target observation time.
    frame : str, optional
        Celestial frame of coordinates. Default is 'ICRS'
    query_table
        Auxiliary source columns. When provided, its length must match the
        number of sources, and the constructor retains the supplied table
        rather than copying it.
    *args
        Positional coordinate arguments forwarded to
        `~astropy.coordinates.SkyCoord` initialization.
    **kwargs
        Keyword coordinate arguments forwarded to
        `~astropy.coordinates.SkyCoord`. See its documentation for accepted
        coordinate representations and time values.

    Examples
    --------
    >>> from astropop.catalogs import SourcesCatalog
    >>> from astropop.math import QFloat
    >>> positions = dict(ids=['A', 'B'], ra=[10., 11.], dec=[20., 21.], unit='deg')
    >>> astrometric = SourcesCatalog(**positions)
    >>> print(astrometric.ra_dec_list().tolist())
    [[10.0, 20.0], [11.0, 21.0]]

    >>> # Plain magnitudes have zero errors; QFloat preserves supplied errors.
    >>> plain = SourcesCatalog(**positions, mag={'g': [12., 13.], 'r': [11., 12.]})
    >>> measured = SourcesCatalog(**positions,
    ...                           mag={'g': QFloat([12., 13.], [0.1, 0.2])})
    >>> print(plain.magnitude('g').uncertainty.tolist())
    [0.0, 0.0]
    >>> print(measured.magnitude('g').uncertainty.tolist())
    [0.1, 0.2]
    """

    _base_table: Table  # Store array of ids
    _mags_table: Table | None = None  # Store magnitudes with filter colname in QFloat format
    _query: Table | None = None  # Query table

    def __init__(self, *args: _t.Any, ids: _npt.ArrayLike | None=None,
                 mag: _t.Mapping[str, _QuantityInput] | None=None,
                 query_table: Table | None=None, **kwargs: _t.Any) -> None:
        """Build coordinate and identifier columns and optional photometry.

        Coordinate arguments are forwarded to SkyCoord with copying enabled.
        Identifiers must form a 1D array. Photometry is added by band; an
        optional query table is retained as the underlying query result.
        """
        self._base_table = Table()
        # initializate coords and skycoords using default kwargs.
        coords = SkyCoord(*args, **kwargs, copy=True)  # type: ignore[call-overload]

        # IDs are stored in a numpy 1d-array
        if ids is None or np.asarray(ids).ndim != 1:
            raise ValueError('Sources ID must be a 1d array.')

        # initialize store table
        self._base_table['id'] = np.array(ids)
        self._base_table['coords'] = coords

        # Store base query table
        if query_table is not None:
            if len(query_table) != len(self._base_table):
                raise ValueError('query_table length must match the number of '
                                 'sources.')
            self._query = query_table

        if mag is None:
            # simply pass if mag is None
            return

        # magnitudes are stored in a mapping of QFloat
        if not isinstance(mag, _cabc.Mapping):
            raise TypeError('mag must be a dictionary or mapping of magnitudes')
        for i in mag.keys():
            self._add_mags(i, mag[i])

    def _add_mags(self, band: str, mag: _QuantityInput) -> None:
        """Add a mag to the magnitude dict."""
        # initialize magnitude if not initializated.
        if self._mags_table is None:
            self._mags_table = Table()

        if isinstance(mag, QFloat):
            m = mag
        else:
            unit = getattr(mag, 'unit', None)
            m = QFloat(mag, unit=unit)
        if m.unit not in (None, _u.dimensionless_unscaled) and m.unit != _u.mag:
            m = m.to(_u.mag)
        if len(m) != len(self._base_table):
            raise ValueError('Lengths of magnitudes must be the same as '
                             'the number of sources.')
        self._mags_table[f'{band}'] = m.nominal
        self._mags_table[f'{band}_error'] = m.std_dev

    def _ensure_band(self, band: str) -> Table:
        """Ensure there is a mags_table and band is in it."""
        if self._mags_table is None or self.filters is None:
            raise ValueError('This SourcesCatalog has no photometric '
                             'information.')
        if band not in self.filters:
            raise ValueError(f'{band} not available.')
        return self._mags_table

    def sources_id(self) -> _npt.NDArray:
        """Return the underlying identifier array; copy it before editing."""
        return self._base_table['id'].value  # type: ignore[union-attr,return-value]

    def skycoord(self) -> SkyCoord:
        """Get the sources coordinates in SkyCoord format."""
        return self.get_coordinates()

    def ra_dec_list(self) -> _npt.NDArray:
        """Return RA/Dec pairs in decimal degrees as a NumPy array."""
        sk = self.skycoord()
        return np.column_stack((sk.ra.degree, sk.dec.degree))  # type: ignore[union-attr]

    def ra(self) -> _npt.NDArray:
        """Get the sources right ascension in degrees."""
        return np.array(self.skycoord().ra.degree)  # type: ignore[union-attr]

    def dec(self) -> _npt.NDArray:
        """Get the sources declination in degrees."""
        return np.array(self.skycoord().dec.degree)  # type: ignore[union-attr]

    def magnitude(self, band: str) -> QFloat:
        """Get the sources magnitude in QFloat format.

        Parameters
        ----------
        band
            The band name.

        Returns
        -------
        mag
            The sources magnitude in QFloat format.

        Examples
        --------
        >>> from astropop.catalogs import SourcesCatalog
        >>> from astropop.math import QFloat
        >>> catalog = SourcesCatalog(ids=['A'], ra=[10.], dec=[20.], unit='deg',
        ...                          mag={'g': QFloat([12.], [0.1])})
        >>> magnitude = catalog.magnitude('g')
        >>> print(magnitude.nominal.tolist(), magnitude.uncertainty.tolist())
        [12.0] [0.1]
        """
        mags_table = self._ensure_band(band)
        return QFloat(mags_table[f'{band}'],  # type: ignore[arg-type]
                      mags_table[f'{band}_error'],  # type: ignore[arg-type]
                      'mag')

    def mag_list(self, band: str) -> _npt.NDArray:
        """Return a NumPy array of magnitude/error pairs for one band.

        Parameters
        ----------
        band
            The band name.

        Returns
        -------
        mag_list
            Array with one row per source and magnitude/error columns.
        """
        mags = self.magnitude(band)
        return np.column_stack((mags.nominal, mags.std_dev))

    def copy(self) -> SourcesCatalog:
        """Return a shallow copy sharing the underlying catalog tables."""
        return copy.copy(self)

    def get_coordinates(self, obstime: _Time | None=None) -> SkyCoord:
        """Return coordinates, attempting space motion to the supplied epoch.

        When Astropy raises ValueError, including for missing velocity data,
        return a copy of the original coordinates without changing their epoch.
        A returned SkyCoord therefore does not guarantee motion was applied.

        Examples
        --------
        >>> from astropy import units as u
        >>> from astropy.time import Time
        >>> from astropop.catalogs import SourcesCatalog
        >>> moving = SourcesCatalog(
        ...     ids=['A'], ra=[10.] * u.deg, dec=[20.] * u.deg,
        ...     pm_ra_cosdec=[1000.] * u.mas / u.yr, pm_dec=[0.] * u.mas / u.yr,
        ...     distance=[100.] * u.pc, radial_velocity=[0.] * u.km / u.s,
        ...     obstime=Time('J2000'))

        >>> # Propagate to the observing epoch before comparing sky positions.
        >>> later = moving.get_coordinates(Time('J2010'))
        >>> print(f'{moving.skycoord().separation(later).arcsec[0]:.1f} arcsec')
        10.0 arcsec
        """
        sk = self._base_table['coords']
        if obstime is None:
            return copy.copy(sk)  # type: ignore[return-value]
        try:
            return sk.apply_space_motion(new_obstime=obstime)  # type: ignore[union-attr]
        except ValueError:
            return copy.copy(sk)  # type: ignore[return-value]

    def match_objects(self, ra: _npt.ArrayLike, dec: _npt.ArrayLike,
                      limit_angle: float | str | bytes | Angle | _u.Quantity,
                      obstime: _Time | None=None) -> SourcesCatalog:
        """Find catalog objects matching the given coordinates.

        The matching is performed by getting the nearest catalog object from
        the ra, dec coordinate within the limit angle. No additional matching
        criteria is used.

        Parameters
        ----------
        ra, dec
            RA and Dec coordinates of the objects to be matched to this
            catalog. All coordinates in decimal degree format.
        limit_angle
            Maximum matching separation as a unit-bearing string, Angle or
            angular Quantity. For example, ``'1 arcsec'`` or
            ``1 * units.arcsec``. A bare float has no angular unit and raises
            ``astropy.units.UnitTypeError``.
        obstime
            Observation time. If passed, it will be used to apply the proper
            motion to the coordinates, if available.
            Default: None

        Returns
        -------
        matched
            New catalog with one row per input position, in input order.
            Each position independently selects its nearest source, so
            duplicates are possible. Unmatched rows have an empty ID, NaN
            coordinates and photometry, and zero-valued auxiliary query
            fields according to each field's dtype. The input catalog is
            unchanged. Use ``matched.sources_id() != ''`` to select matches.

        Notes
        -----
        ``obstime`` affects the search coordinates when proper motion is
        available. Matching does not enforce one-to-one assignments or
        replace catalog coordinates with the supplied positions.

        Examples
        --------
        >>> from astropop.catalogs import SourcesCatalog
        >>> reference = SourcesCatalog(ids=['A'], ra=[10.], dec=[20.], unit='deg')
        >>> matched = reference.match_objects([10., 180.], [20., -40.], '1 arcsec')

        >>> # Keep input order; an empty identifier marks the unmatched position.
        >>> print(matched.sources_id().tolist())
        ['A', '']
        """
        # Match catalog to the objects using standard SkyCoord algorithm.
        obj_sk = SkyCoord(np.atleast_1d(ra), np.atleast_1d(dec),
                          unit=['deg', 'deg'])
        cat_sk = self.get_coordinates(obstime)
        indx, dist, _ = obj_sk.match_to_catalog_sky(cat_sk)
        ncat: SourcesCatalog = self.__getitem__(indx)  # type: ignore[assignment]

        # Keep propagated coordinates, frame, radial_velocity and obstime.
        matched_sk = cat_sk[indx]
        limit = Angle(limit_angle)
        nulls = [i for i, d in enumerate(dist) if d > limit]
        ncat._base_table['coords'] = _mask_skycoord(matched_sk, nulls)  # type: ignore[arg-type]
        if nulls:
            ncat._base_table['id'][nulls] = ''  # type: ignore[index]
            if ncat._mags_table is not None:
                for colname in ncat._mags_table.colnames:
                    ncat._mags_table[colname][nulls] = np.nan  # type: ignore[index]
            if ncat._query is not None:
                _null_query_rows(ncat._query, nulls)
        return ncat

    def __getitem__(self, item: str | int | np.integer | slice | _npt.ArrayLike) -> SourcesCatalog | _Column:
        """Get items from the catalog.

        A new catalog with only the selected sources is returned.
        If item is a string, a deep-copied column from the query table is
        returned.
        """
        if isinstance(item, str):
            if self._query is None:
                raise KeyError('Empty query.')
            return copy.deepcopy(self._query[item])  # type: ignore[return-value]

        if isinstance(item, (bool, np.bool_)):
            raise TypeError('Boolean scalars cannot index a SourcesCatalog.')

        if not isinstance(item, (int, np.integer, list, np.ndarray, slice)):
            raise KeyError(f"{item}")

        if isinstance(item, (int, np.integer)):
            item = [int(item)]

        nc = type(self).__new__(type(self))
        for attr, val in self.__dict__.items():
            if attr not in ('_base_table', '_mags_table', '_query'):
                setattr(nc, attr, copy.copy(val))
        nc._base_table = Table(self._base_table[item], copy=True)
        if self._mags_table is not None:
            nc._mags_table = Table(self._mags_table[item], copy=True)
        if self._query is not None:
            nc._query = type(self._query)(self._query[item], copy=True)
        return nc

    def __len__(self) -> int:
        """Return the number of sources in the base catalog table."""
        return len(self._base_table)

    def table(self) -> Table:
        """This catalog in a `~astropy.table.Table` instance."""
        t = Table()
        t['id'] = self._base_table['id']
        sk = self.skycoord()
        t['ra'] = sk.ra
        t['dec'] = sk.dec

        # only include pm informations if present
        try:
            t['pm_ra_cosdec'] = sk.pm_ra_cosdec
            t['pm_dec'] = sk.pm_dec
        except TypeError:
            pass

        if self._mags_table is not None:
            for i in self._mags_table.keys():
                t[i] = self._mags_table[i]
        return t

    @property
    def query_table(self) -> Table | None:
        """The query table."""
        if self._query is not None:
            return type(self._query)(self._query, copy=True)

    @property
    def query_colnames(self) -> list[str] | None:
        """Get column names from query"""
        if self._query is not None:
            return copy.copy(self._query.colnames)

    @property
    def filters(self) -> list[str] | None:
        """Get the list of all active available filters in the query."""
        if self._mags_table is not None:
            return [i for i in self._mags_table.keys() if '_error' not in i]


class EmptyCatalogError(RuntimeError):
    """Raised when an online catalog query succeeds but returns zero sources."""


class _OnlineSourcesCatalog(SourcesCatalog, abc.ABC):
    """Base class for source catalogs populated from online queries.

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
        filters are queried. If a sequence, all listed filters are queried.
    find_mirror
        If `True`, ask Astroquery to select the fastest available mirror for
        services that support mirror discovery (for example SIMBAD and
        VizieR). Default is `False`.

    Raises
    ------
    ValueError
        If a ``band`` not available in the catalog filters is passed.

    Notes
    -----
    Subclasses must set ``_available_filters`` (when photometry is supported)
    and implement ``_setup_catalog`` and ``_do_query``.
    """

    _query = None
    _available_filters = None
    _find_mirror: bool = False

    def __init__(self, center: SkyCoord | str | bytes | _t.Sequence[float | str] | _npt.NDArray,
                 radius: float | str | bytes | Angle | _u.Quantity,
                 band: str | _t.Sequence[str] | None='all', *,
                 find_mirror: bool=False) -> None:
        """Resolve search parameters, configure service, and query."""
        self._find_mirror = bool(find_mirror)
        self._center = self._resolve_center(center)
        self._radius = astroquery_radius(radius)
        self._filters = self._setup_filters(band)

        # setup the catalog if needed
        self._setup_catalog()

        # perform the query
        logger.info('Quering region centered at %s with radius %s',
                    self._center, self._radius)
        self._do_query()

    def _resolve_center(self, center: SkyCoord | str | bytes | _t.Sequence[float | str] | _npt.NDArray) -> SkyCoord:
        """Resolve search coordinates, reusing mirror preferences."""
        return astroquery_skycoord(center, find_mirror=self._find_mirror)

    def _setup_filters(self, band: str | _t.Sequence[str] | None) -> list[str]:
        """Setup and check available filters."""
        if band is None:
            return []
        if isinstance(band, str) and band == 'all':
            # [] for None available filters
            return copy.copy(self._available_filters) or []
        if self._available_filters is None:
            raise ValueError('No filters available for this catalog.')
        bands = np.atleast_1d(band)
        for i in bands:
            if i not in self._available_filters:
                raise ValueError(f'Filter {i} not available for this catalog')
        return list(bands)

    @abc.abstractmethod
    def _setup_catalog(self) -> None:
        """If a catalog setup is needed."""

    @abc.abstractmethod
    def _do_query(self) -> None:
        """Query the catalog. Must end with the catalog initialization."""

    @property
    def available_filters(self) -> list[str] | None:
        """List available filters for the catalog."""
        return copy.copy(self._available_filters)

    @property
    def center(self) -> SkyCoord:
        """Get the `~astropy.coordinates.SkyCoord` of the query center."""
        return SkyCoord(self._center)

    @property
    def radius(self) -> Angle:
        """Get the `~astropy.coordinates.Angle` of the search angle limit."""
        return Angle(self._radius)

    def _require_query(self) -> Table:
        """Return the populated query table or raise if not queried yet."""
        if self._query is None:
            raise RuntimeError('Catalog query has not been populated.')
        return self._query

    @property
    def filters(self) -> list[str]:
        """Get the list of all active available filters in the query."""
        return list(self._filters)
