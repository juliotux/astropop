# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Module to handle online catalog queries."""

from __future__ import annotations

import inspect
import time
import typing as _t
import warnings
import numpy.typing as _npt
import requests
from astropy import units as _u
from astropy.table import Table as _Table
from astroquery.simbad.core import SimbadClass as _SimbadClass

import numpy as np
from astroquery.simbad import Simbad
from astroquery.exceptions import TableParseError, TimeoutError as AstroqueryTimeoutError
from astropy.coordinates import SkyCoord, Angle, CartesianRepresentation
from astropy.units import UnitTypeError
from ..astrometry.coords_utils import guess_coordinates
from ..py_utils import check_number, string_fix


_R = _t.TypeVar('_R')

MAX_PARALLEL_QUERY = 30
MAX_RETRIES_TIMEOUT = 10


def _timeout_retry(
    func: _t.Callable[..., _R],
    *args: _t.Any,
    max_retries: int=MAX_RETRIES_TIMEOUT,
    backoff: float=0.05,
    **kwargs: _t.Any,
) -> _R:
    """Retry a callable on transient timeout or connection errors with backoff."""
    if max_retries < 0:
        raise ValueError('max_retries must be non-negative.')
    retry_exceptions = (
        TimeoutError,
        AstroqueryTimeoutError,
        requests.exceptions.Timeout,
        requests.exceptions.ConnectionError,
    )
    for attempt in range(max_retries + 1):
        try:
            return func(*args, **kwargs)
        except retry_exceptions as exc:
            if attempt >= max_retries:
                raise TimeoutError(
                    f'TimeOut obtained in {max_retries} retries, aborting.'
                ) from exc
            if backoff > 0:
                time.sleep(min(backoff * (2 ** attempt), 2.0))


def _fix_query_table(table: _Table) -> _Table:
    """Fix bytes and objects columns to strings."""
    for i in table.columns:
        tdtype = table[i].dtype.char
        if tdtype in ('S', 'O'):
            row = [string_fix(r) for r in table[i]]
            table[i] = np.array(row, dtype=str)
    return table


def get_center_radius(
    ra: _npt.ArrayLike,
    dec: _npt.ArrayLike,
) -> tuple[float, float, float]:
    """Get the spherical center and enclosing angular radius of sky coordinates.

    Parameters
    ----------
    ra, dec
        Right ascension and declination coordinates in decimal degrees.

    Returns
    -------
    center_ra
        Mean spherical right ascension in degrees in ``[0, 360)``.
    center_dec
        Mean spherical declination in degrees.
    radius
        Maximum angular separation from the center to any coordinate in degrees.
    """
    ra_arr = np.asarray(ra, dtype=float).ravel()
    dec_arr = np.asarray(dec, dtype=float).ravel()
    if ra_arr.size == 0 or ra_arr.shape != dec_arr.shape:
        raise ValueError('ra and dec must be non-empty arrays with equal size.')

    coords = SkyCoord(ra_arr % 360.0, dec_arr, unit='deg')
    mean_vec = np.mean(coords.cartesian.xyz.value, axis=1)
    if np.linalg.norm(mean_vec) > 1e-12:
        center = SkyCoord(CartesianRepresentation(*mean_vec)).spherical
        center_ra = float(center.lon.deg % 360.0)
        center_dec = float(center.lat.deg)
        center_coord = SkyCoord(center_ra, center_dec, unit='deg')
    else:
        center_ra = float(ra_arr[0] % 360.0)
        center_dec = float(dec_arr[0])
        center_coord = SkyCoord(center_ra, center_dec, unit='deg')

    radius = float(np.max(center_coord.separation(coords).deg))
    return center_ra, center_dec, radius


def _supports_find_mirror(client_factory: _t.Callable[..., _t.Any]) -> bool:
    """Return True if an Astroquery client factory accepts ``find_mirror``."""
    try:
        if isinstance(client_factory, type) or inspect.isroutine(client_factory):
            signature = inspect.signature(client_factory)
        else:
            call_signature = inspect.signature(client_factory)
            if 'find_mirror' in call_signature.parameters:
                return True
            # Astroquery singletons (Simbad, Vizier) inherit BaseQuery.__call__
            # with (*args, **kwargs) and forward to self.__class__(*args, **kwargs).
            signature = inspect.signature(type(client_factory))
    except (TypeError, ValueError):
        return False

    params = signature.parameters
    return (
        'find_mirror' in params
        or any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())
    )


def _create_astroquery_client(
    client_factory: _t.Callable[..., _R],
    *args: _t.Any,
    find_mirror: bool=False,
    **kwargs: _t.Any,
) -> _R:
    """Instantiate an Astroquery client, enabling ``find_mirror`` when supported."""
    if not find_mirror:
        return client_factory(*args, **kwargs)

    if not _supports_find_mirror(client_factory):
        name = getattr(client_factory, '__name__', type(client_factory).__name__)
        warnings.warn(
            f'{name} does not support find_mirror (requires astroquery>=0.4.12); '
            'using the default server.',
            UserWarning,
            stacklevel=3,
        )
        return client_factory(*args, **kwargs)

    return client_factory(*args, find_mirror=True, **kwargs)


def astroquery_skycoord(
    center: SkyCoord | str | bytes | _t.Sequence[float | str] | _npt.NDArray,
    simbad: _SimbadClass | None=None,
    *,
    find_mirror: bool=False,
) -> SkyCoord:
    """Translate center coordinates to SkyCoord object.

    Parameters
    ----------
    center
        Target sky position as a coordinate object, coordinate string,
        two-element ``(ra, dec)`` sequence, or astronomical object name resolved
        with SIMBAD.
    simbad
        Pre-configured Astroquery SIMBAD client used when ``center`` requires
        remote name resolution. If `None`, a new client is created.
    find_mirror
        If `True`, ask Astroquery to select the fastest available SIMBAD mirror
        when creating a client for name resolution. Ignored when ``simbad`` is
        provided explicitly. Default is `False`.

    Notes
    -----
    - The supported formats are:
        - `str` or `bytes`: can be an object name or
          `~astropy.coordinates.SkyCoord` compatible RA/DEC string.
        - `list`, `tuple` or `~numpy.ndarray`: pair (RA, DEC) coordinates.
          Must be `~astropy.coordinates.SkyCoord` compatible.
        - `~astropy.coordinates.SkyCoord` object itself.
    """
    if isinstance(center, bytes):
        center = string_fix(center)
    if isinstance(center, str):
        try:
            return SkyCoord(center)
        except (ValueError):
            if simbad is None:
                simbad = _create_astroquery_client(Simbad, find_mirror=find_mirror)
            t = _timeout_retry(simbad.query_object, center)
            if t is None or len(t) == 0:
                raise ValueError(f'Coordinates {center} could not be'
                                 ' resolved.')
            # The TAP interface (Astroquery >= 0.4.8) returns degrees
            # under lowercase names; the legacy interface used sexagesimal.
            if 'ra' in t.colnames and 'dec' in t.colnames:
                return SkyCoord(t['ra'][0], t['dec'][0], unit='deg')
            return guess_coordinates(t['RA'][0], t['DEC'][0], skycoord=True)
    if isinstance(center, (tuple, list, np.ndarray)):
        coords_arr = np.asarray(center)
        if coords_arr.ndim == 1 and len(coords_arr) == 2:
            return guess_coordinates(center[0], center[1], skycoord=True)
    if isinstance(center, SkyCoord):
        return center

    raise ValueError(f'Center coordinates {center} not understood.')


def astroquery_radius(radius: float | str | bytes | Angle | _u.Quantity) -> Angle:
    """Convert several types of values to angle radius.

    Notes
    -----
    - Current supported types are:
      - Real scalar numbers (float, int, NumPy numeric scalars) are interpreted
        as decimal degrees.
      - `str` or `bytes` that can be converted to `astropy.coordinates.Angle`.
      - `~astropy.coordinates.Angle` or angular `~astropy.units.Quantity`.
    """
    if isinstance(radius, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError(f'{radius.__class__} not supported for radius.')
    if isinstance(radius, bytes):
        radius = string_fix(radius)
    if check_number(radius):
        return Angle(float(radius), unit='deg')
    try:
        return Angle(radius)
    except UnitTypeError as exc:
        raise TypeError(f'{radius.__class__} not supported.') from exc


def astroquery_query(
    querier: _t.Callable[..., _R],
    *args: _t.Any,
    **kwargs: _t.Any,
) -> _R:
    """Query an region using astroquery."""
    query = _timeout_retry(querier, *args, **kwargs)
    if query is None:
        raise RuntimeError("No online catalog result found.")
    return query
