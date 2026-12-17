# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Resolve astronomical object names via the CDS/VizieR Sesame service."""

from __future__ import annotations

import typing as _t
import urllib.parse
import xml.parsers.expat as _expat
from xml.etree.ElementTree import ParseError as _XmlParseError

import requests
from astropy.coordinates import SkyCoord

from ._online_tools import _timeout_retry
from ..logger import logger
from ..py_utils import string_fix

__all__ = ['SesameNameResolver']


def _parse_sesame_coords(content: bytes) -> tuple[str | None, str | None]:
    """Extract ``(jradeg, jdedeg)`` from Sesame XML without entity expansion."""
    in_resolver = False
    current_tag: str | None = None
    buf: list[str] = []
    ra: str | None = None
    dec: str | None = None

    def _reject_entity(*_args: _t.Any, **_kwargs: _t.Any) -> _t.NoReturn:
        raise _XmlParseError('XML entity declarations are not permitted.')

    def _start_element(name: str, _attrs: dict[str, str]) -> None:
        nonlocal in_resolver, current_tag, buf
        if name == 'Resolver':
            in_resolver = True
        elif in_resolver and name in ('jradeg', 'jdedeg'):
            current_tag = name
            buf = []

    def _end_element(name: str) -> None:
        nonlocal in_resolver, current_tag, ra, dec
        if name == 'Resolver':
            in_resolver = False
        if name == current_tag:
            text = ''.join(buf).strip()
            if current_tag == 'jradeg' and ra is None and text:
                ra = text
            elif current_tag == 'jdedeg' and dec is None and text:
                dec = text
            current_tag = None

    def _char_data(data: str) -> None:
        if current_tag is not None:
            buf.append(data)

    parser = _expat.ParserCreate()
    parser.EntityDeclHandler = _reject_entity
    parser.UnparsedEntityDeclHandler = _reject_entity
    parser.ExternalEntityRefHandler = _reject_entity
    parser.StartElementHandler = _start_element
    parser.EndElementHandler = _end_element
    parser.CharacterDataHandler = _char_data
    try:
        parser.Parse(content, True)
    except _expat.ExpatError as exc:
        raise _XmlParseError(str(exc)) from exc
    return ra, dec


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
        If ``mirrors`` or ``databases`` is empty, or ``timeout`` is not
        positive.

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
        'https://vizier.nao.ac.jp/viz-bin/nph-sesame'
    )

    def __init__(self, mirrors: _t.Sequence[str] | None=None, databases: str='SNV',
                 timeout: float=10.0) -> None:
        """Configure Sesame mirrors, database order, and timeout."""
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

    def _query_coords(self, name: str) -> tuple[str | None, str | None]:
        """Fetch and parse Sesame XML coordinates across configured mirrors."""
        encoded = urllib.parse.quote(name)
        last_exc: Exception = RuntimeError('No Sesame mirrors configured.')
        for base_url in self._mirrors:
            url = f'{base_url}/-oxp/{self._databases}?{encoded}'
            try:
                response = _timeout_retry(requests.get, url, timeout=self._timeout, max_retries=0)
                response.raise_for_status()
                return _parse_sesame_coords(response.content)
            except (requests.exceptions.RequestException, TimeoutError, _XmlParseError) as exc:
                logger.warning('Sesame lookup failed at %r (%s); trying next mirror.', base_url, exc)
                last_exc = exc
        raise last_exc

    def resolve(self, name: str | bytes) -> SkyCoord:
        """Resolve an astronomical object name to ICRS ``SkyCoord``.

        Parameters
        ----------
        name
            Target identifier to resolve (for example ``'M67'`` or
            ``'Sirius'``).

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

        ra, dec = self._query_coords(object_name)
        if ra is not None and dec is not None:
            return SkyCoord(float(ra), float(dec), unit='deg')
        raise ValueError(f'Coordinates {object_name} could not be resolved.')

    def __call__(self, name: str | bytes) -> SkyCoord:
        """Resolve an astronomical object name to ICRS ``SkyCoord``."""
        return self.resolve(name)
