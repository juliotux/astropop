.. include:: ../../references.txt

Catalog Backends
================

Remote catalog access in ``astropop.catalogs`` is separated into two layers:

* **Backends** (:mod:`astropop.catalogs.backends`) handle service protocols
  (VizieR mirror failover, synchronous IVOA TAP/ADQL, IVOA ConeSearch) and
  return raw Astropy ``Table`` results without imposing catalog-specific
  semantics.
* **Catalog classes** (see :doc:`surveys`, :doc:`gaia`, :doc:`simbad`) declare
  an ordered ``backends`` tuple, request minimal backend-specific columns, and
  decide how to normalize raw tables into a |SourcesCatalog|.

Shared backends
---------------

Backends shared across multiple catalogs live in
``astropop.catalogs.backends``:

* :class:`~astropop.catalogs.backends.VizierBackend`: Queries CDS/VizieR tables
  via Astroquery with automatic failover across VizieR mirrors
  (``vizier.cds.unistra.fr``, ``vizier.cfa.harvard.edu``,
  ``vizier.idia.ac.za``, ``vizier.nao.ac.jp``).
* :class:`~astropop.catalogs.backends.TAPBackend`: Generic synchronous IVOA TAP
  ADQL backend with ``tap_schema.columns`` schema inspection. Pre-configured
  subclasses bind major archive endpoints:
  :class:`~astropop.catalogs.backends.ESAGaiaTAPBackend`,
  :class:`~astropop.catalogs.backends.GAVOTAPBackend`, and
  :class:`~astropop.catalogs.backends.IRSATAPBackend`.
* :class:`~astropop.catalogs.backends.ConeSearchBackend`: Generic IVOA Simple
  Cone Search backend returning VOTable rows and zero-radius field schemas.

Single-catalog backends (such as
:class:`~astropop.catalogs.simbad.SimbadBackend`,
:class:`~astropop.catalogs.surveys.MASTPS1Backend`, and
:class:`~astropop.catalogs.surveys.SDSSSkyServerBackend`) live alongside the
catalog class that uses them.

Inspecting and selecting backends
---------------------------------

Inspect the backends configured on any catalog class without making network
requests::

    >>> from astropop.catalogs import UCAC4Catalog, PS1Catalog, DENISCatalog

    >>> print(UCAC4Catalog.available_backends())
    ('vizier', 'gavo')
    >>> print(PS1Catalog.available_backends())
    ('vizier', 'mast')
    >>> print(DENISCatalog.available_backends())
    ('vizier',)

Pass ``backend='auto'`` (default) to try backends in order with automatic
failover, ``backend='alternative'`` to target the first non-VizieR backend, or
an explicit backend name such as ``backend='gavo'``, ``backend='esa'``,
``backend='irsa'``, ``backend='mast'``, ``backend='skyserver'``, or
``backend='vizier'``. After a query completes, inspect ``cat.used_backend`` to
see which backend fulfilled the request.

Reference/API
-------------

.. automodapi:: astropop.catalogs.backends
    :no-inheritance-diagram:

.. currentmodule:: None
