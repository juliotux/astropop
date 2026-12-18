# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Catalog container, reusable query backends, and built-in online catalogs."""

from __future__ import annotations

from inspect import cleandoc as _cleandoc

from ._sources_catalog import EmptyCatalogError, SourcesCatalog, _OnlineSourcesCatalog
from .backends import (CatalogBackend, ConeSearchBackend, ESAGaiaTAPBackend,
                       GAVOTAPBackend, IRSATAPBackend, TAPBackend, VizierBackend)
from .gaia import GaiaDR3Catalog, GaiaSyntPhotCatalog, gaia_syntphot, gaiadr3
from .sesame import SesameNameResolver
from .simbad import SimbadBackend, SimbadCatalog, simbad_query_id
from .surveys import (AllWISECatalog, APASS9Catalog, APASS10Catalog, DENISCatalog,
                      GSC242Catalog, HipparcosCatalog, MASTPS1Backend, PS1Catalog,
                      SDSS16Catalog, SDSSSkyServerBackend, SkyMapperCatalog,
                      SurveyCatalog, TwoMASSCatalog, Tycho2Catalog, UCAC4Catalog,
                      UCAC5Catalog, VSXCatalog, WISECatalog, allwise, apass9,
                      apass10, denis, gsc242, hip, ps1, sdss16, skymapper, twomass,
                      tycho2, ucac4, ucac5, vsx, wise)

CATALOGS: dict[str, type[_OnlineSourcesCatalog]] = {
    'allwise': AllWISECatalog,
    'apass9': APASS9Catalog,
    'apass10': APASS10Catalog,
    'denis': DENISCatalog,
    'gaia_syntphot': GaiaSyntPhotCatalog,
    'gaiadr3': GaiaDR3Catalog,
    'gsc242': GSC242Catalog,
    'hip': HipparcosCatalog,
    'ps1': PS1Catalog,
    'sdss16': SDSS16Catalog,
    'simbad': SimbadCatalog,
    'skymapper': SkyMapperCatalog,
    'twomass': TwoMASSCatalog,
    'tycho2': Tycho2Catalog,
    'ucac4': UCAC4Catalog,
    'ucac5': UCAC5Catalog,
    'vsx': VSXCatalog,
    'wise': WISECatalog
}


def get_catalog(name: str) -> type[_OnlineSourcesCatalog]:
    """Return a built-in online catalog class by short name.

    Parameters
    ----------
    name
        Short catalog name (for example ``'gaiadr3'``, ``'ucac4'``, or
        ``'ps1'``).

    Returns
    -------
    catalog_class
        Matching catalog class from ``CATALOGS``.

    Raises
    ------
    KeyError
        If ``name`` is not a registered catalog.
    """
    if name not in CATALOGS:
        available = ', '.join(sorted(CATALOGS))
        raise KeyError(f'Unknown catalog {name!r}. Available catalogs: {available}.')
    return CATALOGS[name]


def list_catalogs() -> str:
    """Describe all built-in online catalog classes and their backends.

    Returns
    -------
    catalogs
        ReStructuredText summary containing catalog names, bibliographic
        references, backends, and descriptions. No online query is made.

    Examples
    --------
    >>> from astropop.catalogs import list_catalogs

    >>> # Inspect built-in catalog definitions offline.
    >>> descriptions = list_catalogs()
    >>> print('ucac4' in descriptions, 'gaiadr3' in descriptions)
    True True
    """
    lines = ['Available catalogs in astropop:\n']
    for name in sorted(CATALOGS):
        cls = CATALOGS[name]
        backends = ', '.join(cls.available_backends())
        lines.append(f'    ``{name}``: :bibcode:`{cls.bibcode}`')
        lines.append(f'         {cls.description} [backends: {backends}]')
    return '\n'.join(lines) + '\n'


list_catalogs.__doc__ = (
    _cleandoc(list_catalogs.__doc__ or '') + '\n\nNotes\n-----\n' + list_catalogs()
)

__all__ = [
    'SourcesCatalog', 'EmptyCatalogError', 'SesameNameResolver',
    'CatalogBackend', 'VizierBackend', 'TAPBackend', 'ESAGaiaTAPBackend',
    'GAVOTAPBackend', 'IRSATAPBackend', 'ConeSearchBackend',
    'SimbadBackend', 'MASTPS1Backend', 'SDSSSkyServerBackend',
    'SurveyCatalog', 'CATALOGS', 'get_catalog', 'list_catalogs',
    'SimbadCatalog', 'simbad_query_id',
    'GaiaDR3Catalog', 'gaiadr3', 'GaiaSyntPhotCatalog', 'gaia_syntphot',
    'AllWISECatalog', 'allwise', 'APASS9Catalog', 'apass9',
    'APASS10Catalog', 'apass10',
    'DENISCatalog', 'denis', 'GSC242Catalog', 'gsc242',
    'HipparcosCatalog', 'hip', 'PS1Catalog', 'ps1',
    'SDSS16Catalog', 'sdss16', 'SkyMapperCatalog', 'skymapper',
    'TwoMASSCatalog', 'twomass', 'Tycho2Catalog', 'tycho2',
    'UCAC4Catalog', 'ucac4', 'UCAC5Catalog', 'ucac5',
    'VSXCatalog', 'vsx', 'WISECatalog', 'wise'
]
