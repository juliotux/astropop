.. include:: ../../references.txt

.. |SesameNameResolver| replace:: `~astropop.catalogs.sesame.SesameNameResolver`

Object Name Resolution
======================

Astronomical catalog queries often start from an object identifier such as
``'M67'``, ``'Sirius'``, or ``'NGC 188'`` rather than numerical coordinates.
``astropop.catalogs`` supports forward name resolution (identifier to ICRS
|SkyCoord|) through |SesameNameResolver| and automatic coordinate resolution
inside the online catalog adapters, as well as reverse identifier lookup from
coordinates via :func:`~astropop.catalogs.simbad.simbad_query_id` (see
:doc:`simbad`).

See :doc:`../../tutorials/astrometry_catalogs/name_resolution` for a
step-by-step workflow tutorial, and :doc:`selection` for general guidance on
online queries and mirror failover.

How online catalogs resolve ``center``
--------------------------------------

When you pass a string ``center`` to
:class:`~astropop.catalogs.simbad.SimbadSourcesCatalog`,
:class:`~astropop.catalogs.gaia.GaiaDR3SourcesCatalog`, or
:class:`~astropop.catalogs.vizier.VizierSourcesCatalog`:

1. Astropop first tries ``SkyCoord(center)`` offline. Sexagesimal coordinate
   strings such as ``'06h45m09s -16d42m58s'`` are parsed locally with no
   network request.
2. If ``SkyCoord(center)`` raises ``ValueError``, Astropop queries SIMBAD
   (respecting ``find_mirror`` when enabled).
3. If the SIMBAD query raises a network, timeout, or Astroquery service error,
   Astropop logs a warning and automatically falls back to
   |SesameNameResolver| across its CDS/VizieR Sesame mirrors.

To avoid repeating remote lookups across multiple catalog queries of the same
target, resolve the name once to a |SkyCoord| and pass that coordinate object
to subsequent catalog calls.

``SesameNameResolver``
----------------------

|SesameNameResolver| queries the CDS/VizieR Sesame XML service (``-oxp``) across a
sequence of mirror base URLs [1]_. Each mirror is tried in order until one
returns a valid HTTP response and XML payload; ``RequestException``,
``TimeoutError``, and XML ``ParseError`` trigger failover to the next mirror.

Configuration and defaults
^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``mirrors``: Sequence of base Sesame CGI URLs. Defaults to
  ``SesameNameResolver.DEFAULT_MIRRORS`` (Harvard CfA, IDIA South Africa, CDS
  Strasbourg, and NAOJ).
* ``databases``: Priority order of Sesame databases: ``'S'`` (SIMBAD),
  ``'N'`` (NED), and ``'V'`` (VizieR). Defaults to ``'SNV'``.
* ``timeout``: Per-mirror HTTP timeout in seconds. Defaults to ``10.0``.

Constructing a resolver with invalid arguments raises ``ValueError``
immediately without making network requests::

    >>> from astropop.catalogs.sesame import SesameNameResolver

    >>> resolver = SesameNameResolver()
    >>> print(resolver.databases, resolver.timeout)
    SNV 10.0
    >>> print(len(resolver.mirrors))
    4

    >>> custom = SesameNameResolver(
    ...     mirrors=['https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/'],
    ...     databases='SN',
    ...     timeout=5.0,
    ... )
    >>> print(custom.mirrors)
    ('https://vizier.cfa.harvard.edu/viz-bin/nph-sesame',)

Resolving names
^^^^^^^^^^^^^^^

Call :meth:`~astropop.catalogs.sesame.SesameNameResolver.resolve` (or invoke the
resolver instance directly, since ``__call__`` delegates to ``resolve``) to
obtain an ICRS |SkyCoord| in decimal degrees. Empty or whitespace-only names
raise ``ValueError`` locally; live resolution requires network access:

.. code-block:: pycon

    >>> resolver = SesameNameResolver()  # doctest: +SKIP
    >>> coord = resolver.resolve('M67')  # doctest: +SKIP
    >>> print(f'{coord.ra.deg:.4f}, {coord.dec.deg:.4f}')  # doctest: +SKIP

    >>> # Instances are also callable.
    >>> sirius = resolver('Sirius')  # doctest: +SKIP

If all mirrors respond cleanly but none returns ``<jradeg>`` and ``<jdedeg>``
inside a ``<Resolver>`` element for the target, ``resolve`` raises
``ValueError``. If every mirror fails due to network, timeout, or XML parsing
errors, the last mirror exception is raised.

For security, the Sesame XML parser uses ``xml.parsers.expat`` with entity
declarations and external entity references disabled.

Reference/API
-------------

.. automodapi:: astropop.catalogs.sesame
    :no-inheritance-diagram:

References
----------

.. [1] Genova, F., Egret, D., Bienaymé, O., et al. (2000), "The CDS
   information hub. On-line services and links at the Centre de données
   astronomiques de Strasbourg", Astronomy and Astrophysics Supplement Series,
   143, 1-7, :doi:`10.1051/aas:2000333`, :bibcode:`2000A&AS..143....1G`.
