.. include:: ../../references.txt

.. |GaiaDR3Catalog| replace:: `~astropop.catalogs.gaia.GaiaDR3Catalog`
.. |gaiadr3| replace:: `~astropop.catalogs.gaia.gaiadr3`

Gaia Catalog
============

Gaia measures stellar positions, motions and brightnesses and provides
additional astrophysical measurements and classifications [1]_. This adapter queries
Gaia Data Release 3 (DR3) via CDS VizieR (table ``I/355/gaiadr3``) [3]_,
normalizing a selected set of its columns into a |SourcesCatalog| while
retaining the query table and exposing Gaia-specific accessors. It is kept
separate from :mod:`astropop.catalogs.surveys` so release-specific Gaia fields
(parallaxes, radial velocities and variability/binary indicators)
remain first-class methods, and it does not expose every supplementary Gaia
Archive table. The module also provides
:class:`~astropop.catalogs.gaia.GaiaSyntPhotCatalog` (alias ``gaia_syntphot``)
for Gaia DR3 synthetic photometry. The release content, selection and
limitations are described by `Gaia Collaboration et al. (2023), A&A 674, A1
<https://arxiv.org/abs/2208.00211>`_ [2]_.

|GaiaDR3Catalog| queries VizieR table ``I/355/gaiadr3`` by default and
automatically falls back to the official ESA Gaia Archive TAP service
(``gaiadr3.gaia_source``) when ``backend='auto'`` (default) and VizieR fails
or returns no tables. Pass ``backend='vizier'`` to restrict queries to VizieR,
or ``backend='esa'`` (or ``'alternative'``) to query the ESA Gaia Archive directly. Pass
``extra_columns`` to add extra DR3 columns to ``query_table``, and call
``available_columns()`` on |GaiaDR3Catalog| (or an instance) to list
remote column names. Supply a center, radius and optional bands; the
|gaiadr3| callable is an alias for the same class. Pass ``find_mirror=True`` (requires ``astroquery>=0.4.12``) to
select the fastest responding VizieR and SIMBAD mirrors automatically; it
defaults to ``False``.
Name centers such as Sirius can involve name resolution as well as the catalog
request. These live-query recipes are not executed by documentation builds;
the returned rows depend on the service:

.. code-block:: pycon

    >>> from astropop.catalogs import gaia  # doctest: +SKIP

    >>> gaia_sources = gaia.gaiadr3('Sirius', radius='20 arcsec')  # doctest: +SKIP

    >>> print('Sources:', len(gaia_sources))  # doctest: +SKIP
    >>> print(gaia_sources.table()[:5])  # doctest: +SKIP

.. code-block:: pycon

    >>> from astropop.catalogs.gaia import GaiaDR3Catalog  # doctest: +SKIP

    >>> gaia_sources = GaiaDR3Catalog('Sirius', radius='20 arcsec')  # doctest: +SKIP

    >>> print('Sources:', len(gaia_sources))  # doctest: +SKIP
    >>> print(gaia_sources.table()[:5])  # doctest: +SKIP

Only DR3 is configured by this adapter. Results are requested with
``ROW_LIMIT = -1`` sorted by angular separation from the search center. All
|SourcesCatalog| methods are available, including local access and positional
matching. Preserve the release, query region and epoch (J2016.0) with saved
data; see :doc:`index` for motion-aware snapshots and :doc:`selection` for
service selection and reuse.

Select ``'G'``, ``'BP'`` or ``'RP'`` by name/list, use ``band='all'`` (default)
for all three, or ``band=None`` to disable normalized photometry. Available
bands do not guarantee finite measurements in every row; masked VizieR entries
are normalized to ``NaN``. The adapter reads the published VizieR magnitudes
(``Gmag``, ``BPmag``, ``RPmag``) together with their errors (``e_Gmag``,
``e_BPmag``, ``e_RPmag``), which include Gaia DR3 passband zero-point
uncertainties. Inspect missing values and quality columns before weighting
photometric standards.

Limiting Magnitude and Number of Sources
----------------------------------------

Use ``max_g_mag`` to restrict the query server-side to ``Gmag < max_g_mag``;
``None`` (default) applies no G-magnitude cut. This is a selection by brightness,
not a fixed limit on row count, and the cut is applied regardless of which
photometric bands are requested. For example, keep sources brighter than G=10
in a sixty-arcsecond region around Sirius:

.. code-block:: pycon

    >>> # Apply the G-band limit in the query to reduce the returned source list.
    >>> gaia_sources = gaia.gaiadr3('Sirius', radius='60 arcsec', max_g_mag=10)  # doctest: +SKIP

    >>> print('Sources:', len(gaia_sources))  # doctest: +SKIP
    >>> print(gaia_sources.table()[:5])  # doctest: +SKIP

Additional Catalog Properties
-----------------------------

Call ``parallax()`` and ``radial_velocity()`` on |GaiaDR3Catalog| to
retrieve |QFloat| arrays with uncertainties, in milliarcseconds and km/s,
respectively. The arrays follow source order; unavailable measurements are
``NaN``. ``parallax()`` returns the measured parallax, not a distance estimate.

.. automethod:: astropop.catalogs.gaia.GaiaDR3Catalog.parallax
    :noindex:

.. code-block:: pycon

    >>> parallax = gaia_sources.parallax()  # doctest: +SKIP

    >>> print('Parallax:', parallax.nominal, parallax.unit)  # doctest: +SKIP
    >>> print('Parallax errors:', parallax.uncertainty)  # doctest: +SKIP

.. automethod:: astropop.catalogs.gaia.GaiaDR3Catalog.radial_velocity
    :noindex:

.. code-block:: pycon

    >>> velocity = gaia_sources.radial_velocity()  # doctest: +SKIP

    >>> print('Radial velocity:', velocity.nominal, velocity.unit)  # doctest: +SKIP
    >>> print('Velocity errors:', velocity.uncertainty)  # doctest: +SKIP

Additional DR3 identifiers and classification flags are exposed by dedicated
methods:

.. automethod:: astropop.catalogs.gaia.GaiaDR3Catalog.source_id
    :noindex:

The indicator methods below expose release-specific flags. They are not a
uniform set of independent quality tests; interpret them with the original query
fields and the DR3 documentation:

.. automethod:: astropop.catalogs.gaia.GaiaDR3Catalog.phot_variable_flag
    :noindex:

.. code-block:: pycon

    >>> print('Variability indicator:', gaia_sources.phot_variable_flag())  # doctest: +SKIP
    >>> print('Original values:', gaia_sources.query_table['VarFlag'])  # doctest: +SKIP

.. automethod:: astropop.catalogs.gaia.GaiaDR3Catalog.non_single_star
    :noindex:

.. code-block:: pycon

    >>> print('Non-single-star field:', gaia_sources.non_single_star())  # doctest: +SKIP

.. automethod:: astropop.catalogs.gaia.GaiaDR3Catalog.in_galaxy_candidates
    :noindex:

.. code-block:: pycon

    >>> print('Galaxy-candidate field:', gaia_sources.in_galaxy_candidates())  # doctest: +SKIP

.. automethod:: astropop.catalogs.gaia.GaiaDR3Catalog.in_qso_candidates
    :noindex:

.. automethod:: astropop.catalogs.gaia.GaiaDR3Catalog.duplicated_source
    :noindex:

``phot_variable_flag()`` returns True whenever the stored ``VarFlag`` string is
not ``'CONSTANT'``. This includes unclassified/unavailable values (such as
``'NOT_AVAILABLE'``), so True does not establish detected variability.
``non_single_star()`` returns the integer ``NSS`` bitmask without Boolean
conversion. Inspect the original query columns and DR3 release meaning before
using any of these methods to reject or select calibration stars.

Reference/API
-------------

.. automodapi:: astropop.catalogs.gaia
    :skip: gaiadr3, gaia_syntphot
    :no-inheritance-diagram:
    :inherited-members:

.. currentmodule:: None

.. py:data:: astropop.catalogs.gaia.gaiadr3

    Alias of :class:`~astropop.catalogs.gaia.GaiaDR3Catalog`; accepts the same
    constructor arguments and returns the same catalog type.

.. py:data:: astropop.catalogs.gaia.gaia_syntphot

    Alias of :class:`~astropop.catalogs.gaia.GaiaSyntPhotCatalog`; accepts the
    same constructor arguments and returns the same catalog type.


References
----------

.. [1] Gaia Collaboration, Prusti, T., de Bruijne, J. H. J., et al. (2016),
   "The Gaia mission", Astronomy & Astrophysics, 595, A1,
   :doi:`10.1051/0004-6361/201629272`, :bibcode:`2016A&A...595A...1G`.
.. [2] Gaia Collaboration, Vallenari, A., Brown, A. G. A., et al. (2023),
   "Gaia Data Release 3. Summary of the content and survey properties",
   Astronomy & Astrophysics, 674, A1, :doi:`10.1051/0004-6361/202243940`,
   :bibcode:`2023A&A...674A...1G`.
.. [3] Ochsenbein, F., Bauer, P., & Marcout, J. (2000), "The VizieR
   database of astronomical catalogues", Astronomy and Astrophysics
   Supplement Series, 143, 23-32, :doi:`10.1051/aas:2000169`,
   :bibcode:`2000A&AS..143...23O`.


.. currentmodule:: None
