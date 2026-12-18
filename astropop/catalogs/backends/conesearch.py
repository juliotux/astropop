# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""IVOA Simple Cone Search remote query backends."""

from __future__ import annotations

import io
import typing as _t

from astropy.coordinates import Angle, SkyCoord
from astropy.io import votable
from astropy.table import Table

from .._online_tools import _coord_deg
from ._base import CatalogBackend, _DEFAULT_TIMEOUT, _get_with_retry, _parse_votable_response

__all__ = ['ConeSearchBackend']


class ConeSearchBackend(CatalogBackend):
    """Generic IVOA Simple Cone Search backend returning VOTable rows.

    Parameters
    ----------
    url
        ConeSearch endpoint URL.
    extra_params
        Fixed query parameters sent alongside ``RA``, ``DEC``, and ``SR``.
    name
        Short backend identifier. Default is ``'conesearch'``.
    label
        Human-readable backend label. Default is ``'IVOA ConeSearch'``.
    timeout
        HTTP timeout in seconds.
    """

    def __init__(self, url: str, *, extra_params: _t.Mapping[str, str] | None=None,
                 name: str='conesearch', label: str='IVOA ConeSearch',
                 timeout: float=_DEFAULT_TIMEOUT) -> None:
        """Configure the ConeSearch URL and fixed query parameters."""
        self.url = url
        self.extra_params = dict(extra_params or {})
        self.name = name
        self.label = label
        self.timeout = timeout

    def query_region(self, center: SkyCoord, radius: Angle,
                     columns: _t.Sequence[str] | None=None, **kwargs: _t.Any) -> Table:
        """Execute an IVOA ConeSearch query and return the VOTable."""
        ra_deg, dec_deg = _coord_deg(center)
        params = dict(self.extra_params)
        params.update({'RA': f'{ra_deg:.8f}', 'DEC': f'{dec_deg:.8f}',
                       'SR': f'{radius.deg:.8f}'})
        response = _get_with_retry(self.url, params=params, timeout=self.timeout)
        return _parse_votable_response(response.content)

    def available_columns(self, **kwargs: _t.Any) -> list[str]:
        """Request a zero-radius ConeSearch VOTable header for field names."""
        params = dict(self.extra_params)
        params.update({'RA': '0.0', 'DEC': '0.0', 'SR': '0.0'})
        response = _get_with_retry(self.url, params=params, timeout=self.timeout)
        vo_tree = votable.parse(io.BytesIO(response.content), verify='ignore')
        return [str(field.name) for field in vo_tree.get_first_table().fields]
