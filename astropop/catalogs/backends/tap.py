# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""IVOA TAP synchronous ADQL backends (generic, ESA Gaia, GAVO, IRSA)."""

from __future__ import annotations

import typing as _t

from astropy.coordinates import Angle, SkyCoord
from astropy.table import Table

from .._online_tools import _append_unique_columns, _coord_deg
from ._base import (CatalogBackend, _DEFAULT_MAXREC, _DEFAULT_TIMEOUT,
                    _get_with_retry, _parse_votable_response)

__all__ = [
    'TAPBackend', 'ESAGaiaTAPBackend', 'GAVOTAPBackend', 'IRSATAPBackend'
]


def _query_tap_votable(url: str, query: str, *, maxrec: int=_DEFAULT_MAXREC,
                       timeout: float=_DEFAULT_TIMEOUT) -> Table:
    """Execute a synchronous ADQL query and parse the VOTable response."""
    response = _get_with_retry(
        url,
        params={'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'votable',
                'MAXREC': maxrec, 'QUERY': query},
        timeout=timeout
    )
    return _parse_votable_response(response.content)


class TAPBackend(CatalogBackend):
    """Generic IVOA TAP synchronous ADQL backend.

    Parameters
    ----------
    url
        Synchronous TAP endpoint URL (ending in ``/sync``).
    table
        TAP table name used for queries and ``tap_schema.columns`` lookups.
    ra_col, dec_col
        Right ascension and declination column expressions in degrees.
    from_clause
        Optional SQL ``FROM`` clause overriding ``table`` (for example joins).
    schema_table
        Table name to query in ``tap_schema.columns``. Defaults to ``table``.
    extra_schema_columns
        Additional column names to prepend to ``available_columns()`` (for
        example columns joined from another table).
    name
        Short backend identifier. Default is ``'tap'``.
    label
        Human-readable backend label. Default is ``'IVOA TAP'``.
    maxrec
        Maximum records requested per TAP query.
    timeout
        HTTP timeout in seconds.
    """

    def __init__(self, url: str, table: str, *, ra_col: str='ra', dec_col: str='dec',
                 from_clause: str | None=None, schema_table: str | None=None,
                 extra_schema_columns: _t.Sequence[str]=(), name: str='tap',
                 label: str='IVOA TAP', maxrec: int=_DEFAULT_MAXREC,
                 timeout: float=_DEFAULT_TIMEOUT) -> None:
        """Configure the TAP service endpoint, table, and spatial columns."""
        self.url = url
        self.table = table
        self.ra_col = ra_col
        self.dec_col = dec_col
        self.from_clause = from_clause or table
        self.schema_table = schema_table or table
        self.extra_schema_columns = tuple(extra_schema_columns)
        self.name = name
        self.label = label
        self.maxrec = maxrec
        self.timeout = timeout

    def build_query(self, center: SkyCoord, radius: Angle,
                    columns: _t.Sequence[str] | None=None, *,
                    where: str | None=None, limit: int | None=None) -> str:
        """Construct the ADQL cone-search query string."""
        ra_deg, dec_deg = _coord_deg(center)
        select_cols = ', '.join(columns) if columns else '*'
        top = f'TOP {int(limit)} ' if limit is not None else ''
        spatial = (
            f"1=CONTAINS(POINT('ICRS', {self.ra_col}, {self.dec_col}), "
            f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius.deg:.8f}))"
        )
        where_clause = f'{spatial} AND {where}' if where else spatial
        return f'SELECT {top}{select_cols} FROM {self.from_clause} WHERE {where_clause}'

    def query_region(self, center: SkyCoord, radius: Angle,
                     columns: _t.Sequence[str] | None=None, **kwargs: _t.Any) -> Table:
        """Execute an ADQL cone search against the configured TAP service."""
        query = self.build_query(
            center, radius, columns=columns,
            where=kwargs.get('where'), limit=kwargs.get('limit')
        )
        return _query_tap_votable(self.url, query, maxrec=self.maxrec, timeout=self.timeout)

    def available_columns(self, **kwargs: _t.Any) -> list[str]:
        """Query ``tap_schema.columns`` for available table columns."""
        query = f"SELECT column_name FROM tap_schema.columns WHERE table_name = '{self.schema_table}'"
        table = _query_tap_votable(self.url, query, maxrec=self.maxrec, timeout=self.timeout)
        cols = [str(name) for name in table['column_name']]
        if self.extra_schema_columns:
            return _append_unique_columns(list(self.extra_schema_columns), cols)
        return cols


class ESAGaiaTAPBackend(TAPBackend):
    """TAP backend targeting the ESA Gaia Archive TAP service."""

    URL = 'https://gea.esac.esa.int/tap-server/tap/sync'

    def __init__(self, table: str, **kwargs: _t.Any) -> None:
        """Bind a table on the ESA Gaia Archive TAP server."""
        kwargs.setdefault('name', 'esa')
        kwargs.setdefault('label', 'ESA Gaia Archive TAP')
        super().__init__(self.URL, table, **kwargs)


class GAVOTAPBackend(TAPBackend):
    """TAP backend targeting the GAVO Heidelberg Data Center TAP service."""

    URL = 'https://dc.g-vo.org/tap/sync'

    def __init__(self, table: str, **kwargs: _t.Any) -> None:
        """Bind a table on the GAVO Data Center TAP server."""
        kwargs.setdefault('name', 'gavo')
        kwargs.setdefault('label', 'GAVO Data Center TAP')
        super().__init__(self.URL, table, **kwargs)


class IRSATAPBackend(TAPBackend):
    """TAP backend targeting the NASA/IPAC IRSA TAP service."""

    URL = 'https://irsa.ipac.caltech.edu/TAP/sync'

    def __init__(self, table: str, **kwargs: _t.Any) -> None:
        """Bind a table on the NASA/IPAC IRSA TAP server."""
        kwargs.setdefault('name', 'irsa')
        kwargs.setdefault('label', 'NASA/IPAC IRSA TAP')
        super().__init__(self.URL, table, **kwargs)
