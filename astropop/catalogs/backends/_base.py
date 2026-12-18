# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Abstract base class and shared helpers for remote catalog backends."""

from __future__ import annotations

import abc
import io
import typing as _t

import numpy as np
import requests
from astropy import units as _u
from astropy.coordinates import Angle, SkyCoord
from astropy.io import votable
from astropy.table import Table
from astroquery.exceptions import (RemoteServiceError, TableParseError,
                                   TimeoutError as AstroqueryTimeoutError)

from ...logger import logger
from .._online_tools import _masked_to_float, _timeout_retry

__all__ = [
    'CatalogBackend', 'rename_columns', 'sort_by_separation',
    'mask_sentinel', 'convert_deg_yr_to_mas_yr'
]

_DEFAULT_TIMEOUT = 30.0
_DEFAULT_MAXREC = 100000

_BACKEND_FALLBACK_ERRORS = (
    TimeoutError, AstroqueryTimeoutError, requests.exceptions.RequestException,
    TableParseError, RemoteServiceError
)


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


def rename_columns(table: Table, mapping: _t.Mapping[str, str], *,
                   case_insensitive: bool=False) -> None:
    """Rename matching source columns in place."""
    if case_insensitive:
        lower_cols = {c.lower(): c for c in table.colnames}
        resolved = {lower_cols[src.lower()]: dst for src, dst in mapping.items()
                    if src.lower() in lower_cols}
    else:
        resolved = dict(mapping)
    for src, dst in resolved.items():
        if src in table.colnames and src != dst and dst not in table.colnames:
            table.rename_column(src, dst)


def sort_by_separation(table: Table, center: SkyCoord, ra_col: str, dec_col: str) -> Table:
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


def mask_sentinel(table: Table, colname: str, sentinel: float=-999.0) -> None:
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


def convert_deg_yr_to_mas_yr(table: Table, cols: _t.Sequence[str]) -> None:
    """Convert proper-motion columns from deg/yr to mas/yr in place."""
    for col in cols:
        if col in table.colnames:
            table[col] = (_masked_to_float(table[col]) * 3600000.0) * (_u.mas / _u.yr)


class CatalogBackend(abc.ABC):
    """Abstract base class for remote astronomical catalog backends.

    Backends encapsulate protocol and archive access (VizieR, IVOA TAP,
    ConeSearch, MAST, SkyServer, SIMBAD) and return raw tables without
    imposing catalog-specific column schemas.
    """

    name: str
    label: str

    @abc.abstractmethod
    def query_region(self, center: SkyCoord, radius: Angle,
                     columns: _t.Sequence[str] | None=None, **kwargs: _t.Any) -> Table:
        """Query a cone region and return the raw backend table."""

    @abc.abstractmethod
    def available_columns(self, **kwargs: _t.Any) -> list[str]:
        """Return remote column names exposed by this backend."""

    def __repr__(self) -> str:
        """Return a concise backend representation."""
        return f'{type(self).__name__}(name={self.name!r})'
