# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Resolve astronomical object names via the CDS/VizieR Sesame service."""

from __future__ import annotations

import typing as _t
import urllib.parse
import xml.etree.ElementTree as _ET

import requests
from astropy.coordinates import SkyCoord

from ._online_tools import _timeout_retry
from ..logger import logger
from ..py_utils import string_fix

__all__ = ['SesameNameResolver']


class SesameNameResolver:
    """Resolve astronomical object names using CDS/VizieR Sesame mirrors [1]_.

    Parameters
    ----------
    mirrors
        Sequence of base Sesame CGI URLs tried in order when a mirror fails.
        If `None`, uses ``DEFAULT_MIRRORS``.
    databases
        Sesame database priority codes (``'S'`` for SIMBAD, ``'N'`` for NED,
        ``'V'`` for VizieR). Default is ``'SNV'``.
    timeout
        Per-mirror HTTP request timeout in seconds. Default is ``10.0``.

    Raises
    ------
    ValueError
        If ``mirrors`` or ``databases`` is empty, or ``timeout`` is not positive.

    References
    ----------
    .. [1] Genova, F., Egret, D., Bienaymé, O., et al. (2000), "The CDS
       information hub. On-line services and links at the Centre de données
       astronomiques de Strasbourg", Astronomy and Astrophysics Supplement
       Series, 143, 1-7, :doi:`10.1051/aas:2000333`,
       :bibcode:`2000A&AS..143....1G`.
    """

    DEFAULT_MIRRORS: tuple[str, ...] = (
        'https://vizier.cfa.harvard.edu/viz-bin/nph-sesame',
        'https://vizier.idia.ac.za/viz-bin/nph-sesame',
        'https://vizier.cds.unistra.fr/viz-bin/nph-sesame',
        'https://vizier.nao.ac.jp/viz-bin/nph-sesame',
    )

    def __init__(
        self,
        mirrors: _t.Sequence[str] | None=None,
        databases: str='SNV',
        timeout: float=10.0,
    ) -> None:
        """Configure the ordered Sesame mirrors, database order, and timeout."""
        resolved_mirrors = (
            self.DEFAULT_MIRRORS if mirrors is None
            else tuple(m.rstrip('/') for m in mirrors if m.strip())
        )
        if not resolved_mirrors:
            raise ValueError('At least one Sesame mirror URL is required.')
        if not isinstance(databases, str) or not databases.strip():
            raise ValueError('databases must be a non-empty string.')
        if timeout <= 0:
            raise ValueError('timeout must be a positive number.')

        self._mirrors = resolved_mirrors
        self._databases = databases.strip()
        self._timeout = float(timeout)

    @property
    def mirrors(self) -> tuple[str, ...]:
        """Ordered Sesame endpoint base URLs."""
        return self._mirrors

    @property
    def databases(self) -> str:
        """Configured Sesame resolver database code string."""
        return self._databases

    @property
    def timeout(self) -> float:
        """Per-request timeout in seconds."""
        return self._timeout

    def _query_xml(self, name: str) -> _ET.Element:
        """Fetch and parse a Sesame XML response across configured mirrors."""
        encoded = urllib.parse.quote(name)
        last_exc: Exception = RuntimeError('No Sesame mirrors configured.')
        for base_url in self._mirrors:
            url = f'{base_url}/-oxp/{self._databases}?{encoded}'
            try:
                response = _timeout_retry(
                    requests.get,
                    url,
                    timeout=self._timeout,
                    max_retries=0,
                )
                response.raise_for_status()
                return _ET.fromstring(response.content)
            except (
                requests.exceptions.RequestException,
                TimeoutError,
                _ET.ParseError,
            ) as exc:
                logger.warning(
                    'Sesame lookup failed at %r (%s); trying next mirror.',
                    base_url,
                    exc,
                )
                last_exc = exc
        raise last_exc

    def resolve(self, name: str | bytes) -> SkyCoord:
        """Resolve an astronomical object name to ICRS ``SkyCoord``.

        Parameters
        ----------
        name
            Target identifier to resolve (for example ``'M67'`` or ``'Sirius'``).

        Returns
        -------
        ~astropy.coordinates.SkyCoord
            Resolved ICRS coordinates in decimal degrees.

        Raises
        ------
        ValueError
            If ``name`` is empty or Sesame returns no coordinates for it.
        """
        if isinstance(name, bytes):
            name = string_fix(name)
        object_name = name.strip() if isinstance(name, str) else ''
        if not object_name:
            raise ValueError('Object name must be a non-empty string.')

        root = self._query_xml(object_name)
        ra = root.findtext('.//Resolver/jradeg')
        dec = root.findtext('.//Resolver/jdedeg')
        if ra is not None and dec is not None:
            return SkyCoord(float(ra), float(dec), unit='deg')
        raise ValueError(f'Coordinates {object_name} could not be resolved.')

    def __call__(self, name: str | bytes) -> SkyCoord:
        """Resolve an astronomical object name to ICRS ``SkyCoord``."""
        return self.resolve(name)
