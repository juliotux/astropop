.. include:: ../../references.txt

.. |vizier| replace:: `~astropop.catalogs.vizier`
.. |VizierSourcesCatalog| replace:: `~astropop.catalogs.vizier.VizierSourcesCatalog`

Vizier Catalogs
===============

The VizieR adapters map configured survey columns from the CDS VizieR
catalog service [1]_ to the shared
|SourcesCatalog| interface. Use the packaged configuration name to query a
region, then inspect the returned identifiers, coordinates and bands. This
recipe makes a live query; its result count depends on the service:

.. code-block:: pycon

    >>> from astropop.catalogs import vizier  # doctest: +SKIP

    >>> catalog = vizier.ucac4('M1', radius='2 arcmin', band=['B', 'V'])  # doctest: +SKIP

    >>> print('Sources:', len(catalog))  # doctest: +SKIP
    >>> print('Bands:', catalog.filters)  # doctest: +SKIP
    >>> print(catalog.table()[:5])  # doctest: +SKIP

Constructors accept ``center``, ``radius``, ``band``, ``find_mirror``,
``backend``, and ``extra_columns``. ``band='all'`` selects all configured
filters; ``band=None`` disables normalized photometry; a list selects named
filters. Pass ``extra_columns`` (a column name or sequence of names) to include
extra fields on ``query_table`` across both VizieR and alternative backends;
call ``available_columns()`` on a catalog class (for example
``vizier.ps1.available_columns()``) or instance to inspect remote column names.
Pass ``find_mirror=True`` (requires ``astroquery>=0.4.12``; older versions warn and
keep the default server) to ask Astroquery to select the fastest responding
VizieR mirror, and the fastest SIMBAD mirror when resolving object-name centers.
``find_mirror`` defaults to ``False``.

Use ``backend`` (``'auto'``, ``'vizier'``, or ``'alternative'``) to control
archive routing. With the default ``backend='auto'``, catalogs that have a
configured official non-VizieR archive backend automatically fall back to that
archive when VizieR fails or returns no tables:

* ``vizier.apass9`` -> ESA Gaia Archive TAP (``external.apassdr9``)
* ``vizier.tycho2`` -> ESA Gaia Archive TAP (``public.tycho2``)
* ``vizier.hip`` -> ESA Gaia Archive TAP (``public.hipparcos_newreduction``)
* ``vizier.twomass`` -> NASA/IPAC IRSA TAP (``fp_psc``)
* ``vizier.wise`` -> NASA/IPAC IRSA TAP (``allsky_4band_p3as_psd``)
* ``vizier.allwise`` -> NASA/IPAC IRSA TAP (``allwise_p3as_psd``)
* ``vizier.gsc242`` -> STScI GSSS GSC 2.4.2 IVOA ConeSearch
* ``vizier.skymapper`` -> ANU/NCI SkyMapper DR4 TAP (``dr4.master``)
* ``vizier.ps1`` -> STScI MAST Pan-STARRS DR1 API (``panstarrs/dr1/mean``)
* ``vizier.gaia_syntphot`` -> ESA Gaia Archive TAP (``gaiadr3.synthetic_photometry_gspc``)

Pass ``backend='vizier'`` to disable fallback, or ``backend='alternative'`` to
query the primary archive directly (which raises ``ValueError`` for catalogs
without a configured alternative backend). Column requests for VizieR are
assembled from the configuration, including its available magnitude columns, so
selecting fewer bands does not guarantee a smaller remote response. Use
:doc:`selection` for service selection, query provenance and failure handling.

Inspect packaged descriptions without a query:

.. code-block:: pycon

    >>> print(vizier.list_vizier_catalogs())  # doctest: +SKIP

    >>> # Read the packaged catalog description without querying the service.
    >>> print(vizier.ucac4.help())  # doctest: +SKIP

The help below is generated from the same bundled YAML files. It describes the
installed configuration, not a live verification of the remote schema.

Currently available catalogs are:

- ``vizier.allwise``

  .. catalog-help:: allwise

- ``vizier.apass9``

  .. catalog-help:: apass9

- ``vizier.denis``

  .. catalog-help:: denis

- ``vizier.gaia_syntphot``

  .. catalog-help:: gaia_syntphot

- ``vizier.gsc242``

  .. catalog-help:: gsc242

- ``vizier.hip``

  .. catalog-help:: hip

- ``vizier.ps1``

  .. catalog-help:: ps1

- ``vizier.sdss16``

  .. catalog-help:: sdss16

- ``vizier.skymapper``

  .. catalog-help:: skymapper

- ``vizier.twomass``

  .. catalog-help:: twomass

- ``vizier.tycho2``

  .. catalog-help:: tycho2

- ``vizier.ucac4``

  .. catalog-help:: ucac4

- ``vizier.ucac5``

  .. catalog-help:: ucac5

- ``vizier.vsx``

  .. catalog-help:: vsx

- ``vizier.wise``

  .. catalog-help:: wise


Configure a New Catalog
-----------------------

Save the following schema as ``ucac4_custom.yml``. It maps the VizieR table
identifier, requested columns, coordinates, magnitudes, epoch and source IDs:

.. code-block:: yaml

    ---
    # VizieR table identifier
    table: 'I/322A/out'
    # small description for the catalog
    description: "UCAC4 Catalogue (Zacharias+, 2012)"
    # bibcode string reference
    bibcode: "2012yCat.1322....0Z"
    # list of columns to be downloaded in the query. Use '**' for all columns.
    # Photometric columns for the requested bands are appended
    # automatically from the magnitudes mapping below.
    columns: ['+_r', 'UCAC4', 'RAJ2000', 'DEJ2000', 'pmRA', 'pmDE', 'EpRA']

    # dictionary of available photometric bands and their descriptions
    available_filters: {
      'J': '2MASS J magnitude (1.2um)',
      'H': '2MASS H magnitude (1.6um)',
      'K': '2MASS Ks magnitude (2.2um)',
      'B': 'B magnitude from APASS',
      'V': 'V magnitude from APASS',
      'g': 'g magnitude from APASS',
      'r': 'r magnitude from APASS',
      'i': 'i magnitude from APASS'
    }

    # coordinates configuration
    coordinates:
      ra_column: 'RAJ2000'  # RA column name
      dec_column: 'DEJ2000'  # DEC column name
      pm_ra_column: 'pmRA'  # proper motion RA column name (optional)
      pm_dec_column: 'pmDE'  # proper motion DEC column name (optional)
      frame: 'icrs'  # coordinate frame, default is 'icrs'

    # photometric configuration. Use {band} where the band name should be
    magnitudes:
      mag_column: '{band}mag'  # magnitude column name
      err_mag_column: 'e_{band}mag'  # magnitude error column name

    # epoch configuration. You can choose either column or value
    # but not both
    epoch:
      column: 'EpRA'  # epoch of coordinates column name
      # value: 2000.0  # alternative fixed Julian year
      format: 'jyear'  # explicit Astropy Time format

    # identifier configuration
    ids:
      prepend: 'UCAC4'  # prepend string to the identifier
      column: 'UCAC4'  # identifier column name.
      # multiple columns can be used, as a list. In this case, set also a separator
      # column: ['UCAC4', 'UCAC4_2']
      # separator: '-'  # separator between columns

Instantiate the configured adapter with that file before the field arguments.
This also makes a live query:

.. code-block:: pycon

    >>> from astropop.catalogs.vizier import VizierSourcesCatalog  # doctest: +SKIP

    >>> custom = VizierSourcesCatalog('ucac4_custom.yml', (83.633, 22.0145),
    ...                               radius='2 arcmin', band=['B', 'V'])  # doctest: +SKIP

    >>> print('Configuration:', custom.name)  # doctest: +SKIP
    >>> print('Sources:', len(custom))  # doctest: +SKIP
    >>> print(custom.table()[:5])  # doctest: +SKIP

Coordinate columns must carry angular units in the response. Proper motion is
used only when both configured motion columns are present in the schema;
``pm_ra_column`` represents RA motion multiplied by cos(Dec). Preserve the
catalog's coordinate frame and reference epoch rather than inferring them from
an image date or the spelling of a column name.

Schema variants
^^^^^^^^^^^^^^^

* ``column_aliases`` maps original response column names to local names.
  For example, ``column_aliases: {'2MASS': '_2MASS'}`` requests the original
  name and renames it for extraction when the alias is not already present.
  Use the local alias in ``columns``, ``ids`` and other extraction fields.
* ``epoch.column`` may be one name or a list of alternatives. The reader uses
  the **first column present**; it does not average epochs or choose a fallback
  per row. If none is present, no epoch is attached. Check missing values before
  propagating positions.
* ``epoch.value`` supplies a fixed epoch instead of a column. Specify
  ``epoch.format`` explicitly: for example ``value: 2000.0`` with
  ``format: jyear``, or a numeric MJD column with ``format: mjd``. String Julian
  years such as ``J2000.0`` require ``jyear_str``. Use either ``value`` or
  ``column``; if both are supplied, ``value`` takes precedence.
* For an astrometry-only configuration, omit ``available_filters`` and
  ``magnitudes``. Query with ``band=None`` (``'all'`` also selects no filters).
  Asking for a named band in that configuration raises ``ValueError``.
* For photometric configurations, provide both ``mag_column`` and
  ``err_mag_column`` templates. A configured error column absent from the
  response yields zero stored errors; zero does not establish an exact
  measurement. Inspect the original response before using such values as weights.
* ``ids.column`` accepts a name or a list of names joined with ``separator``
  (default ``'-'``). ``prepend`` adds a prefix separated by a space. ``ids: null``
  produces empty IDs, which cannot serve as the usual nonempty-ID matching
  success indicator; choose a real identifier for matching workflows.

The adapter retains the first returned table and exposes it as ``query_table``.
An empty table list raises ``RuntimeError``. This differs from a returned table
with zero rows; inspect its length before indexing. The schema does not apply
survey-specific quality cuts. Test a custom configuration against a small field
and inspect column names, units, missing values and quality flags before reuse.




Reference/API
-------------

.. automodapi:: astropop.catalogs.vizier
    :skip: list_vizier_catalogs
    :no-inheritance-diagram:
    :inherited-members:

.. currentmodule:: astropop.catalogs.vizier

.. py:function:: list_vizier_catalogs()

    Return a formatted string listing preconfigured catalog names, descriptions,
    and reference bibcodes from the packaged YAML files. Print the returned
    string to inspect the installed choices. No online query is performed.


References
----------

.. [1] Ochsenbein, F., Bauer, P., & Marcout, J. (2000), "The VizieR database of
   astronomical catalogues", Astronomy and Astrophysics Supplement Series, 143,
   23-32, :doi:`10.1051/aas:2000169`, :bibcode:`2000A&AS..143...23O`.


.. currentmodule:: None
