# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Module to handle online catalog queries."""

from __future__ import annotations

import inspect
import io
import time
import types
import typing as _t
import warnings
from xml.etree.ElementTree import ParseError as _XmlParseError
import numpy.typing as _npt
import requests
from astropy import units as _u
from astropy.io import votable as _votable
from astropy.table import Table as _Table
from astroquery.simbad.core import SimbadClass as _SimbadClass
from pyvo.dal.exceptions import DALQueryError, DALServiceError

import numpy as np
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier
from astroquery.exceptions import RemoteServiceError, TableParseError, TimeoutError as AstroqueryTimeoutError
from astropy.coordinates import Angle, CartesianRepresentation, SkyCoord
from astropy.units import UnitTypeError
from ..astrometry.coords_utils import guess_coordinates
from ..logger import logger
from ..py_utils import check_number, string_fix


_R = _t.TypeVar('_R')

MAX_RETRIES_TIMEOUT = 10


def _timeout_retry(func: _t.Callable[..., _R], *args: _t.Any,
                   max_retries: int=MAX_RETRIES_TIMEOUT, backoff: float=0.05,
                   **kwargs: _t.Any) -> _R:
    """Retry a callable on transient timeout or connection errors."""
    if max_retries < 0:
        raise ValueError('max_retries must be non-negative.')
    retry_exceptions = (TimeoutError, AstroqueryTimeoutError, requests.exceptions.Timeout,
                        requests.exceptions.ConnectionError)
    attempt = 0
    while True:
        try:
            return func(*args, **kwargs)
        except retry_exceptions as exc:
            if attempt >= max_retries:
                raise TimeoutError(
                    f'TimeOut obtained in {max_retries} retries, aborting.'
                ) from exc
            if backoff > 0:
                time.sleep(min(backoff * (2 ** attempt), 2.0))
            attempt += 1


def _fix_query_table(table: _Table) -> _Table:
    """Fix bytes and objects columns to strings."""
    for i in table.columns:
        tdtype = table[i].dtype.char  # type: ignore[union-attr]
        if tdtype in ('S', 'O'):
            row = [string_fix(r) for r in table[i]]
            table[i] = np.array(row, dtype=str)
    return table


def _masked_to_float(col: _t.Any, dtype: _npt.DTypeLike=float) -> _npt.NDArray:
    """Convert an optional masked column to a float array with NaN."""
    arr = np.asarray(col, dtype=dtype)
    mask = getattr(col, 'mask', None)
    if mask is not None and mask is not np.ma.nomask and np.any(mask):
        arr = np.array(arr, dtype=dtype, copy=True)
        arr[np.asarray(mask, dtype=bool)] = np.nan
    return arr


def _masked_to_int(col: _t.Any, dtype: _npt.DTypeLike=np.int16, fill_value: int=0) -> _npt.NDArray:
    """Convert an optional masked table column to a NumPy integer array."""
    if hasattr(col, 'filled'):
        return np.asarray(col.filled(fill_value), dtype=dtype)
    return np.asarray(col, dtype=dtype)


def _masked_to_bool(col: _t.Any) -> _npt.NDArray[np.bool_]:
    """Convert an optional masked table column to a NumPy boolean array."""
    if hasattr(col, 'filled'):
        return np.asarray(col.filled(0), dtype=bool)
    return np.asarray(col, dtype=bool)


def _column_quantity(col: _t.Any, default_unit: _u.UnitBase) -> _u.Quantity:
    """Convert a column to a Quantity, replacing unrecognized units."""
    unit = getattr(col, 'unit', None)
    if unit is None or isinstance(unit, _u.UnrecognizedUnit):
        unit = default_unit
    return _masked_to_float(col) * unit


def get_center_radius(ra: _npt.ArrayLike, dec: _npt.ArrayLike) -> tuple[float, float, float]:
    """Get the spherical center and enclosing radius of sky coordinates.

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
        Maximum angular separation from the center to any coordinate.
    """
    ra_arr = np.asarray(ra, dtype=float).ravel()
    dec_arr = np.asarray(dec, dtype=float).ravel()
    if ra_arr.size == 0 or ra_arr.shape != dec_arr.shape:
        raise ValueError('ra and dec must be non-empty arrays with equal size.')

    coords = SkyCoord(ra_arr % 360.0, dec_arr, unit='deg')
    mean_vec = np.mean(coords.cartesian.xyz.value, axis=1)  # type: ignore[union-attr]
    if np.linalg.norm(mean_vec) > 1e-12:
        center = SkyCoord(CartesianRepresentation(*mean_vec)).spherical
        center_ra = float(center.lon.deg % 360.0)  # type: ignore[attr-defined]
        center_dec = float(center.lat.deg)  # type: ignore[attr-defined]
        center_coord = SkyCoord(center_ra, center_dec, unit='deg')
    else:
        center_ra = float(ra_arr[0] % 360.0)
        center_dec = float(dec_arr[0])
        center_coord = SkyCoord(center_ra, center_dec, unit='deg')

    radius = float(np.max(center_coord.separation(coords).deg))  # type: ignore[arg-type]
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
            # Astroquery singletons inherit BaseQuery.__call__ with
            # (*args, **kwargs) and forward to self.__class__(*args, **kwargs).
            signature = inspect.signature(type(client_factory))
    except (TypeError, ValueError):
        return False

    params = signature.parameters
    return ('find_mirror' in params
            or any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()))


_VIZIER_FALLBACK_MIRRORS: tuple[str, ...] = (
    'vizier.cds.unistra.fr', 'vizier.cfa.harvard.edu',
    'vizier.idia.ac.za', 'vizier.nao.ac.jp'
)


class _ClassOrInstanceMethod:
    """Bind a method to an instance when accessed on one, or to its class."""

    def __init__(self, func: _t.Callable[..., _t.Any]) -> None:
        self._func = func
        self.__doc__ = func.__doc__
        self.__name__ = func.__name__

    def __get__(self, instance: _t.Any, owner: type[_t.Any] | None=None) -> _t.Callable[..., _t.Any]:
        target = instance if instance is not None else owner
        return types.MethodType(self._func, target)


def _normalize_extra_columns(extra_columns: _t.Sequence[str] | str | None) -> list[str]:
    """Normalize optional extra query column names into a unique list."""
    if extra_columns is None:
        return []
    if isinstance(extra_columns, (bytes, bytearray)):
        raise ValueError('extra_columns entries must be non-empty strings.')
    items: _t.Iterable[_t.Any] = (extra_columns,) if isinstance(extra_columns, str) else extra_columns

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError('extra_columns entries must be non-empty strings.')
        col = item.strip()
        if col not in seen:
            seen.add(col)
            cleaned.append(col)
    return cleaned


def _append_unique_columns(base: _t.Sequence[str], extra: _t.Sequence[str] | None) -> list[str]:
    """Append extra columns while preserving order and uniqueness."""
    return list(dict.fromkeys([*base, *(extra or ())]))


def _patch_safe_remove_cache_file(client: _R) -> _R:
    """Wrap ``client.remove_cache_file`` to ignore missing-cache errors."""
    # Temporary workaround: astroquery 0.4.11/0.4.12 checks
    # ``if request_file.exists:`` (missing ``()``), raising FileNotFoundError.
    remove_fn = getattr(client, 'remove_cache_file', None)
    if callable(remove_fn) and not getattr(remove_fn, '_astropop_safe', False):
        def _safe_remove_cache_file(request_file: _t.Any) -> None:
            try:
                remove_fn(request_file)
            except FileNotFoundError:
                return

        _safe_remove_cache_file._astropop_safe = True  # type: ignore
        setattr(client, 'remove_cache_file', _safe_remove_cache_file)
    return client


def _create_astroquery_client(client_factory: _t.Callable[..., _R], *args: _t.Any,
                              find_mirror: bool=False, **kwargs: _t.Any) -> _R:
    """Instantiate an Astroquery client with optional ``find_mirror``."""
    if not find_mirror:
        return _patch_safe_remove_cache_file(client_factory(*args, **kwargs))

    if not _supports_find_mirror(client_factory):
        name = getattr(client_factory, '__name__', type(client_factory).__name__)
        warnings.warn(
            f'{name} does not support find_mirror (requires astroquery>=0.4.12); '
            'using the default server.',
            UserWarning, stacklevel=3
        )
        return _patch_safe_remove_cache_file(client_factory(*args, **kwargs))

    return _patch_safe_remove_cache_file(client_factory(*args, find_mirror=True, **kwargs))


def astroquery_skycoord(center: SkyCoord | str | bytes | _t.Sequence[float | str] | _npt.NDArray,
                      simbad: _SimbadClass | None=None, *, find_mirror: bool=False) -> SkyCoord:
    """Translate center coordinates to SkyCoord object.

    Parameters
    ----------
    center
        Target sky position as a coordinate object, coordinate string,
        two-element ``(ra, dec)`` pair, or astronomical object name resolved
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
            simbad_errors = (TimeoutError, AstroqueryTimeoutError, requests.exceptions.RequestException,
                             RemoteServiceError, DALServiceError, DALQueryError)
            try:
                t = _timeout_retry(simbad.query_object, center, max_retries=1)
            except simbad_errors as exc:
                logger.warning('SIMBAD name resolution failed for %r (%s); falling back to Sesame.', center, exc)
                from .sesame import SesameNameResolver

                try:
                    return SesameNameResolver().resolve(center)
                except (requests.exceptions.RequestException, TimeoutError, _XmlParseError):
                    raise exc
            if t is None or len(t) == 0:
                raise ValueError(f'Coordinates {center} could not be'
                                 ' resolved.')
            return SkyCoord(t['ra'][0], t['dec'][0], unit='deg')
    if isinstance(center, (tuple, list, np.ndarray)):
        coords_arr = np.asarray(center)
        if coords_arr.ndim == 1 and len(coords_arr) == 2:
            return guess_coordinates(center[0], center[1], skycoord=True)  # type: ignore[return-value]
    if isinstance(center, SkyCoord):
        return center

    raise ValueError(f'Center coordinates {center} not understood.')


def _coord_deg(center: SkyCoord) -> tuple[float, float]:
    """Return ICRS right ascension and declination in degrees."""
    return float(center.ra.deg), float(center.dec.deg)  # type: ignore[union-attr,arg-type]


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


def _votable_error_message(response: _t.Any) -> str:
    """Return any error message embedded in an XML VOTable response."""
    content = getattr(response, 'content', b'') or b''
    if not isinstance(content, (bytes, bytearray)) or not content.lstrip().startswith(b'<'):
        return ''
    try:
        vo_tree = _votable.parse(io.BytesIO(content), verify='ignore')
    except Exception:
        return ''

    infos = list(vo_tree.infos)
    for resource in vo_tree.resources:
        infos.extend(resource.infos)

    for info in infos:
        is_error = (
            info.name == 'Error'
            or (
                info.name == 'QUERY_STATUS'
                and str(info.value).strip().upper() == 'ERROR'
            )
        )
        if is_error:
            msg = f"{info.value or ''} {info.content or ''}".strip()
            return msg or 'VizieR reported an error in VOTable response.'
    return ''


def _query_vizier_once(client: _t.Any, center: SkyCoord, radius: Angle, *,
                       max_retries: int=0) -> _t.Any:
    """Execute one VizieR cone search and surface VOTable INFO errors."""
    if (callable(getattr(client, 'query_region_async', None))
            and callable(getattr(client, '_parse_result', None))):
        response = _timeout_retry(client.query_region_async, center, radius=radius, max_retries=max_retries)
        if hasattr(response, 'raise_for_status'):
            response.raise_for_status()
        result = client._parse_result(response)
        if result is None or len(result) == 0:
            err_msg = _votable_error_message(response)
            if err_msg:
                raise RemoteServiceError(err_msg)
        return result

    return _timeout_retry(client.query_region, center, radius=radius, max_retries=max_retries)


def _vizier_execute_with_failover(client: _t.Any, runner: _t.Callable[[int], _R]) -> _R:
    """Execute a VizieR request callable with mirror failover."""
    _patch_safe_remove_cache_file(client)
    transient_errors = (TimeoutError, AstroqueryTimeoutError, requests.exceptions.RequestException,
                        TableParseError, RemoteServiceError)
    has_mirror_attr = hasattr(client, 'VIZIER_SERVER')
    max_retries = 0 if has_mirror_attr else 1

    def _run_attempt(server: str | None) -> tuple[_R | None, Exception | None]:
        if server is not None:
            client.VIZIER_SERVER = server
        try:
            return runner(max_retries), None
        except transient_errors as exc:
            return None, exc

    result, last_exc = _run_attempt(None)
    if result is not None:
        return result

    if not has_mirror_attr:
        if last_exc is not None:
            raise last_exc
        return result  # type: ignore[return-value]

    current_server = getattr(client, 'VIZIER_SERVER', None)
    tried = {current_server} if current_server else set()
    for server in _VIZIER_FALLBACK_MIRRORS:
        if server in tried:
            continue
        tried.add(server)
        logger.warning('VizieR query failed on mirror %r; temporarily falling back to %r.', current_server, server)
        current_server = server
        result, last_exc = _run_attempt(server)
        if result is not None:
            return result

    if last_exc is not None:
        raise last_exc
    return result  # type: ignore[return-value]


def _vizier_query_region(client: _t.Any, center: SkyCoord, radius: Angle) -> _t.Any:
    """Query VizieR ``query_region`` with retry and mirror fallback.

    Temporary workaround for unstable VizieR mirrors returning HTTP errors,
    timeouts, invalid HTML pages (``None`` or ``TableParseError``), or empty
    VOTables carrying ``<INFO name="Error">`` / ``QUERY_STATUS=ERROR``.
    """
    return _vizier_execute_with_failover(
        client, lambda max_retries: _query_vizier_once(client, center, radius, max_retries=max_retries)
    )


def _vizier_available_columns(table: str, *, find_mirror: bool=False) -> list[str]:
    """Retrieve available column names from a VizieR VOTable schema."""
    client = _create_astroquery_client(Vizier, catalog=table, columns=['**'], find_mirror=find_mirror)
    client.ROW_LIMIT = 0
    center = SkyCoord(0.0, 0.0, unit='deg')
    radius = Angle('1 arcsec')

    def _parse_fields(response: _t.Any) -> list[str]:
        if hasattr(response, 'raise_for_status'):
            response.raise_for_status()
        err_msg = _votable_error_message(response)
        if err_msg:
            raise RemoteServiceError(err_msg)
        content = getattr(response, 'content', b'') or b''
        if not isinstance(content, (bytes, bytearray)) or not content.lstrip().startswith(b'<'):
            return []
        vo_tree = _votable.parse(io.BytesIO(content), verify='ignore')
        tables = list(vo_tree.iter_tables())
        if not tables:
            return []
        return [str(field.name) for field in tables[0].fields]

    def _fetch_schema(max_retries: int) -> list[str]:
        response: _t.Any = _timeout_retry(
            client.query_region_async, center, radius=radius,
            max_retries=max_retries
        )
        cols = _parse_fields(response)
        if cols:
            return cols
        # Some VizieR mirrors omit <TABLE> when ROW_LIMIT=0 matches 0 rows.
        client.ROW_LIMIT = 1
        try:
            fallback_resp: _t.Any = _timeout_retry(
                client.query_region_async, center, radius=Angle('1 deg'),
                max_retries=max_retries
            )
            return _parse_fields(fallback_resp)
        finally:
            client.ROW_LIMIT = 0

    return _vizier_execute_with_failover(client, _fetch_schema)


def astroquery_query(querier: _t.Callable[..., _R], *args: _t.Any, **kwargs: _t.Any) -> _R:
    """Query an region using astroquery."""
    query = _timeout_retry(querier, *args, **kwargs)
    if query is None:
        raise RuntimeError('No online catalog result found.')
    return query
