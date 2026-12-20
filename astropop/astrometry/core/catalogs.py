"""Shared ``astropop.catalogs`` querying and magnitude-extraction helpers.

Used across Astrometry.net on-the-fly indexing, log-polar catalog calibration,
``TemplateWCSSolver``, and joint position+magnitude catalog matching.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy.coordinates import SkyCoord
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ...catalogs import SourcesCatalog

__all__ = ['extract_nominal_magnitudes', 'query_astropop_catalog']


def extract_nominal_magnitudes(sources: SourcesCatalog, band: str | None = None) -> NDArray[np.float64] | None:
    """Extract nominal magnitudes from an ``astropop`` ``SourcesCatalog``.

    Parameters
    ----------
    sources
        Catalog instance providing ``filters`` and ``magnitude(band)``.
    band
        Photometric filter to extract. Defaults to ``"G"`` when available,
        otherwise the first filter present on ``sources``.

    Returns
    -------
    ndarray of float64 or None
        One-dimensional nominal magnitude array, or ``None`` if ``sources``
        carries no photometric filters.
    """
    chosen = band
    if chosen is None:
        filters = getattr(sources, 'filters', None) or ()
        if not filters:
            return None
        chosen = 'G' if 'G' in filters else str(filters[0])

    # Astropop returns `QFloat` with `.nominal`; support plain arrays too.
    qmag = sources.magnitude(chosen)
    nominal = getattr(qmag, 'nominal', qmag)
    return np.atleast_1d(np.asarray(nominal, dtype=np.float64))


def query_astropop_catalog(center: (SkyCoord | str | bytes | tuple[float | str, float | str] | NDArray[np.float64]),
                           radius_deg: float, *, catalog: str | Callable[..., SourcesCatalog] | SourcesCatalog = 'gaiadr3',
                           band: str | list[str] | None = None, max_mag: float | None = None,
                           **catalog_kwargs: Any) -> SourcesCatalog:
    """Query a star catalog via ``astropop.catalogs`` or pass through pre-fetched data.

    Parameters
    ----------
    center
        Cone search center accepted by ``astropop.catalogs``.
    radius_deg
        Cone search radius in degrees.
    catalog
        Pre-fetched ``SourcesCatalog``, custom factory callable, ``"gaiadr3"``,
        ``"simbad"``, or another registered catalog name.
    band
        Photometric band(s) requested from the online catalog.
    max_mag
        Faint magnitude cutoff forwarded to Gaia DR3 as ``max_g_mag``.
    **catalog_kwargs
        Additional keyword arguments forwarded to the catalog query backend.

    Returns
    -------
    astropop.catalogs.SourcesCatalog
        Populated catalog object ready for coordinate and photometry lookup.

    Raises
    ------
    TypeError
        If ``catalog`` is neither a name string, callable, nor ``SourcesCatalog``.
    ValueError
        If an unknown VizieR/catalog name is supplied.
    """
    # Allow callers to reuse already-queried SourcesCatalog objects seamlessly.
    if (not isinstance(catalog, str) and not callable(catalog) and hasattr(catalog, 'skycoord')):
        return catalog

    if callable(catalog):
        return catalog(center, radius_deg, **catalog_kwargs)

    if not isinstance(catalog, str):
        raise TypeError('catalog must be a name, callable, or SourcesCatalog, '
                        f'got {type(catalog)!r}.')

    from ...catalogs import get_catalog

    name = catalog.strip().lower()
    if name in ('gaia', 'gaiadr3'):
        name = 'gaiadr3'
        band = 'G' if band is None else band
        catalog_kwargs['max_g_mag'] = max_mag
    try:
        factory = get_catalog(name)
    except KeyError as exc:
        raise ValueError(f'Unknown astropop catalog {name!r}.') from exc
    return factory(center, radius_deg, band=band, **catalog_kwargs)
