.. include:: ../../references.txt

.. |SurveyCatalog| replace:: `~astropop.catalogs.surveys.SurveyCatalog`

Survey Catalogs
===============

Built-in astronomical surveys are implemented directly as Python classes under
:mod:`astropop.catalogs.surveys` (and re-exported from :mod:`astropop.catalogs`
along with lowercase aliases such as ``ucac4``, ``ps1``, ``apass9``, and
``twomass``). Each catalog declares its own metadata, filter definitions,
ordered ``backends`` tuple, and result-table normalization.

Querying a survey catalog
-------------------------

Construct any catalog class with a field ``center``, search ``radius``, and
optional photometric ``band`` selection. These live-query examples are not
executed by documentation builds:

.. code-block:: pycon

    >>> from astropop.catalogs import UCAC4Catalog, ps1  # doctest: +SKIP

    >>> catalog = UCAC4Catalog('M67', radius='2 arcmin', band=['B', 'V'])  # doctest: +SKIP
    >>> print(catalog.used_backend, len(catalog))  # doctest: +SKIP

    >>> # Select a specific backend or request extra remote columns.
    >>> ps1_cat = ps1((132.846, 11.814), radius='2 arcmin', band=['g', 'r'],
    ...               backend='mast', extra_columns=['gMeanKronMag'])  # doctest: +SKIP

Pass ``extra_columns`` (a column name or sequence of names) to include extra
remote columns in ``query_table``. Call ``available_columns()`` on a catalog
class (for example ``ps1.available_columns(backend='mast')``) or instance to
inspect remote column names.

Multi-backend failover
----------------------

By default (``backend='auto'``), each multi-backend catalog queries VizieR
first (with mirror failover) and automatically falls back to its native archive
backend when VizieR fails or returns no rows:

* ``apass9``, ``tycho2``, ``hip`` -> ESA Gaia Archive TAP (``backend='esa'``)
* ``apass10`` -> GAVO Data Center TAP (``backend='gavo'``, primary) with GAVO
  ConeSearch fallback (``backend='gavo_scs'``)
* ``ucac4``, ``ucac5`` -> GAVO Data Center TAP (``backend='gavo'``)
* ``twomass``, ``wise``, ``allwise`` -> NASA/IPAC IRSA TAP (``backend='irsa'``)
* ``gsc242`` -> STScI GSSS GSC 2.4.2 ConeSearch (``backend='stsci'``)
* ``skymapper`` -> ANU/NCI SkyMapper DR4 TAP (``backend='skymapper'``)
* ``ps1`` -> STScI MAST Pan-STARRS DR1 API (``backend='mast'``)
* ``sdss16`` -> SDSS DR16 SkyServer SQL API (``backend='skyserver'``)

``denis`` and ``vsx`` query VizieR only (with automatic VizieR mirror
failover). See :doc:`backends` for backend architecture details and
:doc:`selection` for provenance and failure handling.

Built-in survey catalog help
----------------------------

Inspect all registered catalogs locally with
:func:`~astropop.catalogs.list_catalogs` or call ``help()`` on any catalog
class::

    >>> from astropop.catalogs import get_catalog, list_catalogs

    >>> print('ucac4' in list_catalogs(), get_catalog('ps1').available_backends())
    True ('vizier', 'mast')

Each summary below is rendered directly from the catalog class without querying
a remote server:

- ``allwise``

  .. catalog-help:: allwise

- ``apass10``

  .. catalog-help:: apass10

- ``apass9``

  .. catalog-help:: apass9

- ``denis``

  .. catalog-help:: denis

- ``gaia_syntphot``

  .. catalog-help:: gaia_syntphot

- ``gsc242``

  .. catalog-help:: gsc242

- ``hip``

  .. catalog-help:: hip

- ``ps1``

  .. catalog-help:: ps1

- ``sdss16``

  .. catalog-help:: sdss16

- ``skymapper``

  .. catalog-help:: skymapper

- ``twomass``

  .. catalog-help:: twomass

- ``tycho2``

  .. catalog-help:: tycho2

- ``ucac4``

  .. catalog-help:: ucac4

- ``ucac5``

  .. catalog-help:: ucac5

- ``vsx``

  .. catalog-help:: vsx

- ``wise``

  .. catalog-help:: wise

Defining a custom catalog class
-------------------------------

Subclass |SurveyCatalog| (or ``_OnlineSourcesCatalog``) to bind any VizieR,
TAP, or ConeSearch table directly in Python:

.. code-block:: python

    from astropop.catalogs import SurveyCatalog, TAPBackend, VizierBackend

    class CustomSurveyCatalog(SurveyCatalog):
        name = 'custom_survey'
        description = 'Example custom survey catalog'
        available_filters_doc = {'V': 'Johnson V magnitude'}
        backends = (
            VizierBackend('II/336/apass9'),
            TAPBackend('https://gea.esac.esa.int/tap-server/tap/sync',
                       'external.apassdr9', ra_col='raj2000', dec_col='dej2000',
                       name='esa'),
        )
        ra_column = 'RAJ2000'
        dec_column = 'DEJ2000'

Override ``_query_backend`` and ``_normalize_backend_table`` (or
``_parse_table``) to customize backend column selection and table parsing.

Reference/API
-------------

.. automodapi:: astropop.catalogs.surveys
    :skip: allwise, apass9, apass10, denis, gsc242, hip, ps1, sdss16, skymapper, twomass, tycho2, ucac4, ucac5, vsx, wise
    :no-inheritance-diagram:

.. currentmodule:: None
