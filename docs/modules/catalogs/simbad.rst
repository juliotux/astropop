.. include:: ../../references.txt

.. |simbad| replace:: `~astropop.catalogs.simbad.simbad`
.. |simbad_query_id| replace:: `~astropop.catalogs.simbad.simbad_query_id`
.. |SimbadSourcesCatalog| replace:: `~astropop.catalogs.simbad.SimbadSourcesCatalog`

Simbad Database
===============

SIMBAD is the CDS database of identified astronomical objects. It connects
names from different catalogs with coordinates, photometry and bibliographic
references. Its measurements are compiled from several sources, so a returned
position or magnitude is not automatically on a uniform survey/calibration
system. Check the reference and measurement quality for the intended use.
The database design is described by `Wenger et al. (2000), A&AS 143, 9
<https://arxiv.org/abs/astro-ph/0002110>`_ [1]_.

The examples below make live queries and are not executed by documentation
builds. Use :doc:`selection` for query reuse and failure handling,
and :doc:`index` for the common local data/accessor contracts.

|SourcesCatalog| from Simbad
-----------------------------

Construct |SimbadSourcesCatalog| with a field ``center``, search ``radius``
and optional photometric ``band`` selection. Construction performs the query
and stores its result; subsequent accessor calls operate on that catalog.
The center can be a SkyCoord, a coordinate pair or a name resolved by the
query utilities. Supply a radius with angular units to make the intended
search region explicit. The ``simbad`` callable is an alias for the same class:

.. code-block:: pycon

    >>> from astropop.catalogs import simbad  # doctest: +SKIP

    >>> simbad_sources = simbad.simbad(center='Sirius', radius='1 arcmin',
    ...                                band=['g'])  # doctest: +SKIP

    >>> print('Sources:', len(simbad_sources))  # doctest: +SKIP
    >>> print(simbad_sources.table()[:5])  # doctest: +SKIP

.. code-block:: pycon

    >>> simbad_sources = simbad.SimbadSourcesCatalog(center='Sirius',
    ...                                              radius='1 arcmin',
    ...                                              band=['B', 'V'])  # doctest: +SKIP

    >>> print('Sources:', len(simbad_sources))  # doctest: +SKIP
    >>> print(simbad_sources.table()[:5])  # doctest: +SKIP

Omitting ``band`` leaves photometry disabled (``band=None``). Supply a band
name/list to request those filters, or ``band='all'`` for all configured filters.
Filter spelling is case sensitive: ``'B'`` and ``'g'`` are different selections.
The instance's ``available_filters`` property lists supported names, while
``filters`` lists photometry included in this result. Available filters do not
imply that every source has a finite measurement in each band:

.. code-block:: pycon

    >>> print('Available bands:', simbad_sources.available_filters)  # doctest: +SKIP
    >>> print('Queried bands:', simbad_sources.filters)  # doctest: +SKIP
    >>> print('V magnitudes:', simbad_sources.magnitude('V').nominal)  # doctest: +SKIP

Pass ``extra_columns`` (a VOTable field name or sequence of names) to add
extra SIMBAD fields to ``query_table``, and call
``SimbadSourcesCatalog.available_columns()`` (or ``simbad_sources.available_columns()``)
to list available SIMBAD VOTable field options.

Use ``coordinates_bibcode()`` to obtain coordinate-reference bibcodes and
``magnitudes_bibcode(band)`` for the selected band's photometric references.
Both return arrays aligned with the catalog's source order. Read those papers
before treating a literature magnitude as a calibration standard:

.. code-block:: pycon

    >>> print('Coordinate references:', simbad_sources.coordinates_bibcode())  # doctest: +SKIP
    >>> print('V references:', simbad_sources.magnitudes_bibcode('V'))  # doctest: +SKIP

The ``query_table`` property returns the table retained by the adapter.
For TAP responses, Astropop normalizes the column names and photometric rows
before retaining it; this is not the complete original service response.
The normalized table and ``table()`` serve different purposes: ``table()``
contains the common identifiers, coordinates and photometry; ``query_table``
includes the retained reference columns. Neither accessor performs a new query.

Pass ``find_mirror=True`` (requires ``astroquery>=0.4.12``; older versions warn
and keep the default server) to ask Astroquery to select the fastest responding
SIMBAD mirror for name resolution and region queries. Default is ``False``:

.. code-block:: pycon

    >>> simbad_sources = simbad.SimbadSourcesCatalog(
    ...     center='Sirius', radius='1 arcmin', find_mirror=True)  # doctest: +SKIP

Identifying Sources in Simbad
-----------------------------

The module-level |simbad_query_id| function searches near supplied decimal-degree
RA/Dec positions and returns a preferred identifier. It accepts a scalar position
or arrays of positions. This is a remote identifier lookup, rather than a method
that searches an already loaded SimbadSourcesCatalog:

.. code-block:: pycon

    >>> from astropop.catalogs.simbad import simbad_query_id  # doctest: +SKIP

    >>> print(simbad_query_id(101.287155, -16.716115833333333, limit_angle='1 arcsec'))  # doctest: +SKIP

    >>> names = simbad_query_id(ra=[101.287155, 101.28876708333333],
    ...                         dec=[-16.716115833333333, -16.716867777777775],
    ...                         limit_angle='1 arcsec')  # doctest: +SKIP

    >>> print('Matched identifiers:', names)  # doctest: +SKIP

Supply ``limit_angle`` as the angular search radius. An empty string is returned
when no acceptable name is found, including when requested identifier prefixes
are unavailable. It does not establish that the sky position contains no source.

The default priority begins with SIMBAD's main identifier. Set ``name_order``
to choose identifier prefixes explicitly: this example tries HD, then HR, then
TYC, returning the first available match in that order:

.. code-block:: pycon

    >>> # Choose the first available identifier following this catalog-prefix order.
    >>> name = simbad_query_id(101.287155, -16.716115833333333, limit_angle='1 arcsec',
    ...                        name_order=['HD', 'HR', 'TYC'], find_mirror=True)  # doctest: +SKIP

    >>> print('Preferred identifier:', name)  # doctest: +SKIP

.. warning::

    For sequence inputs, each position triggers a separate region query
    followed by an identifier lookup when needed; this is not a single
    batched service request. For a large source list, query the field once and
    use local matching instead.




Reference/API
-------------

.. automodapi:: astropop.catalogs.simbad
    :skip: simbad
    :no-inheritance-diagram:
    :inherited-members:

.. currentmodule:: None

.. py:data:: astropop.catalogs.simbad.simbad

    Alias of :class:`~astropop.catalogs.simbad.SimbadSourcesCatalog`; accepts the same
    constructor arguments and returns the same catalog type.


References
----------

.. [1] Wenger, M., Ochsenbein, F., Egret, D., et al. (2000), "The SIMBAD
   astronomical database. The CDS reference database for astronomical objects",
   Astronomy and Astrophysics Supplement Series, 143, 9-22,
   :doi:`10.1051/aas:2000332`, :bibcode:`2000A&AS..143....9W`.


.. currentmodule:: None
