# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""CDS/VizieR remote query backend."""

from __future__ import annotations

import typing as _t

from astropy.coordinates import Angle, SkyCoord
from astropy.table import Table
from astroquery.vizier import Vizier

from .._online_tools import (_create_astroquery_client, _vizier_available_columns,
                            _vizier_query_region)
from ._base import CatalogBackend

__all__ = ['VizierBackend']


class VizierBackend(CatalogBackend):
    """Query backend for CDS/VizieR catalogs via Astroquery with mirror failover.

    Parameters
    ----------
    table
        VizieR table identifier (for example ``'I/355/gaiadr3'`` or
        ``'II/349/ps1'``).
    name
        Short backend identifier. Default is ``'vizier'``.
    label
        Human-readable backend label. Default is ``'VizieR'``.
    """

    def __init__(self, table: str, *, name: str='vizier', label: str='VizieR') -> None:
        """Store the target VizieR table identifier."""
        self.table = table
        self.name = name
        self.label = label

    def create_client(self, columns: _t.Sequence[str] | None=None, *,
                      column_filters: _t.Mapping[str, str] | None=None,
                      find_mirror: bool=False, row_limit: int=-1,
                      timeout: float | None=None) -> _t.Any:
        """Instantiate a configured Astroquery Vizier client."""
        client = _create_astroquery_client(
            Vizier, catalog=self.table,
            columns=list(columns) if columns else ['+_r', '**'],
            column_filters=dict(column_filters) if column_filters else {},
            find_mirror=find_mirror
        )
        client.ROW_LIMIT = row_limit
        if timeout is not None:
            client.TIMEOUT = timeout
        return client

    def query_region(self, center: SkyCoord, radius: Angle,
                     columns: _t.Sequence[str] | None=None, **kwargs: _t.Any) -> Table:
        """Query the configured VizieR table with automatic mirror failover."""
        column_filters = kwargs.get('column_filters')
        find_mirror = bool(kwargs.get('find_mirror', False))
        row_limit = int(kwargs.get('row_limit', -1))
        timeout = kwargs.get('timeout')
        client = kwargs.get('client')
        if client is None:
            client = self.create_client(
                columns=columns, column_filters=column_filters,
                find_mirror=find_mirror, row_limit=row_limit, timeout=timeout
            )
        result = _vizier_query_region(client, center, radius)
        if result is None:
            raise RuntimeError('An error occured during online query.')
        if len(result) == 0:
            return Table()
        return result[0]

    def available_columns(self, **kwargs: _t.Any) -> list[str]:
        """Retrieve available column names from the VizieR VOTable schema."""
        find_mirror = bool(kwargs.get('find_mirror', False))
        return _vizier_available_columns(self.table, find_mirror=find_mirror)
