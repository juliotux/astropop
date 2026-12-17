Resolve astronomical object names and identifiers
=================================================

Use name resolution to convert catalog identifiers (such as ``'M67'`` or
``'Sirius'``) into ICRS ``SkyCoord`` positions before querying surveys, or to
look up canonical SIMBAD identifiers from measured sky coordinates.

The configuration and validation examples below run offline during
documentation builds. Live resolution examples require network access and are
skipped during offline builds. See :doc:`../../modules/catalogs/name_resolution`
for the full API reference.

Configure and validate ``SesameNameResolver``
---------------------------------------------

``SesameNameResolver`` queries the CDS/VizieR Sesame service across multiple
mirrors in order. Inspect its default mirrors, database priority (``'S'`` for
SIMBAD, ``'N'`` for NED, ``'V'`` for VizieR), and timeout before making live
requests::

    >>> from astropop.catalogs.sesame import SesameNameResolver

    >>> resolver = SesameNameResolver()
    >>> print('Databases:', resolver.databases)
    Databases: SNV
    >>> print('Timeout (s):', resolver.timeout)
    Timeout (s): 10.0

    >>> # Empty or whitespace-only names fail locally with ValueError.
    >>> try:
    ...     resolver.resolve('   ')
    ... except ValueError as exc:
    ...     print(exc)
    Object name must be a non-empty string.

You can restrict the database order or supply a custom mirror priority list::

    >>> simbad_ned = SesameNameResolver(databases='SN', timeout=5.0)
    >>> print(simbad_ned.databases, simbad_ned.timeout)
    SN 5.0

Resolve names to ``SkyCoord``
-----------------------------

Pass any identifier recognized by SIMBAD, NED, or VizieR to ``resolve()`` (or
call the resolver instance directly). Save the returned ``SkyCoord`` and pass
it to subsequent catalog queries so the name is only resolved once:

.. code-block:: pycon

    >>> from astropop.catalogs import gaia, vizier  # doctest: +SKIP
    >>> from astropop.catalogs.sesame import SesameNameResolver  # doctest: +SKIP

    >>> resolver = SesameNameResolver()  # doctest: +SKIP
    >>> m67 = resolver.resolve('M67')  # doctest: +SKIP
    >>> print(m67)  # doctest: +SKIP

    >>> # Reuse the resolved SkyCoord across multiple surveys.
    >>> gaia_cat = gaia.gaiadr3(m67, radius='5 arcmin', band=['G'])  # doctest: +SKIP
    >>> apass_cat = vizier.apass9(m67, radius='5 arcmin', band=['B', 'V'])  # doctest: +SKIP

Pass names directly to catalog queries
--------------------------------------

You can also pass an object name directly as ``center`` to ``simbad``,
``gaiadr3``, or any ``vizier`` catalog. Astropop parses coordinate strings
locally when possible, otherwise queries SIMBAD and automatically falls back to
``SesameNameResolver`` if SIMBAD is unreachable:

.. code-block:: pycon

    >>> from astropop.catalogs import vizier  # doctest: +SKIP

    >>> cat = vizier.ucac4('Sirius', radius='2 arcmin', band=['B', 'V'])  # doctest: +SKIP
    >>> print(len(cat))  # doctest: +SKIP

Reverse lookup: coordinates to SIMBAD ID
----------------------------------------

To identify the nearest cataloged object at known ``(ra, dec)`` coordinates,
use :func:`~astropop.catalogs.simbad.simbad_query_id`. Supply ``limit_angle``
with explicit angular units and optionally set ``name_order`` to prefer
specific catalog prefixes (such as ``['HD', 'HIP', 'MAIN_ID']``):

.. code-block:: pycon

    >>> from astropop.catalogs.simbad import simbad_query_id  # doctest: +SKIP

    >>> obj_id = simbad_query_id(101.28715, -16.7161158, '5 arcsec',
    ...                          name_order=['NAME', 'HD', 'MAIN_ID'])  # doctest: +SKIP
    >>> print(obj_id)  # doctest: +SKIP

Handling unresolved targets and network errors
----------------------------------------------

``SesameNameResolver.resolve`` distinguishes two failure modes:

* ``ValueError`` means the input was empty or the service responded normally
  without coordinates for that identifier.
* ``requests.exceptions.RequestException``, ``TimeoutError``, or
  ``xml.etree.ElementTree.ParseError`` means all configured mirrors failed due
  to connectivity, timeout, or invalid XML responses.
