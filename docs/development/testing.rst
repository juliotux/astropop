Development and validation
==========================

Install an editable checkout with the ``test`` and ``docs`` extras as described
in :doc:`../getting_started/installation`. Run tests from the repository root so the checkout,
not another installed copy, provides the source under test.

Offline tests and live catalogs
-------------------------------

Ordinary tests must not depend on live astronomical services:

.. code-block:: console

    $ python -m pytest tests docs --remote-data=none

``tests/test_catalogs_online.py`` tests functionality with mocked responses,
even if ``--remote-data=any`` is supplied. The separate
``tests/test_catalogs_online_conformance.py`` performs only small live schema
checks of required columns, units and value types, with numeric search centers
and at most five rows per cone search. Recorded responses are stored under
``tests/data/catalog_responses``. Missing recordings must be fixed explicitly;
they are not permission to access the network during an offline run.

For intentional live conformance, run the dedicated tox environment:

.. code-block:: console

    $ tox -e py314-catalogs-online

Live tests depend on service availability and current schemas. Do not treat a
recorded-response pass as evidence that a remote service is working. To refresh
recordings, follow ``tests/data/catalog_responses/README.md`` and review the
changed response files before committing them.

Focused tests and numerical changes
-----------------------------------

Select existing modules or individual test classes while developing, for example:

.. code-block:: console

    $ python -m pytest tests/test_image_imarith.py tests/test_image_imcombine.py

Check units, dtype, flags, absent versus zero uncertainty, in-place semantics,
input nonmutation, and all-rejected pixels when those contracts are affected.
Restore global configuration changes after each test. Test temporary storage
with a dedicated temporary directory. To inspect interpreter-exit behavior,
use a child process rather than executing all registered exit handlers inside
pytest, which would also affect coverage collection.

Documentation checks
--------------------

Runnable reStructuredText examples are part of pytest collection. Package
docstring examples use ``--doctest-modules`` explicitly because ordinary test
paths cover ``tests`` and ``docs``. These examples use small local inputs; they
do not query catalogs or invoke Astrometry.net. Run both sets and build the
HTML documentation:

.. code-block:: console

    $ python -m pytest docs --remote-data=none

    $ python -m pytest --doctest-modules astropop --remote-data=none

    $ python -m sphinx -b html -E -a -n -W --keep-going docs docs/_build/html

    $ python docs/development/check_docs.py --html docs/_build/html

    $ python docs/development/check_docs.py --notebooks

The ``-a -n`` options check references while rewriting every page, including
unchanged guides. Notebook checks validate generated companions, rather than
maintaining a second copy of the tutorial code. Sphinx builds may also retrieve
external reference inventories. Distinguish unreachable services
from local rendering or reference errors, and inspect the complete build log.
Notebook examples should not introduce implicit live catalog requests during
builds. Generated API pages and build output are ignored by Git.

Real-data figures can download observing archives through Astropy's cache and
reduce them during a Sphinx build. Stored WCS headers and catalog snapshots
avoid solver runs and live catalog queries; the build as a whole is therefore
not fully offline on a machine without the observing archives cached.

``tox -e build_docs`` runs these checks on Python 3.14, including offline
prompted examples, package docstrings, generated-notebook schema/syntax checks
and canonical HTML pages.
CI uses the same tox environment. Read the Docs selects Python 3.14 and fails
on Sphinx warnings. The tox job also executes the ten offline notebook
companions sequentially and independently. External solver and online-query
recipes are not executed by builds. See :doc:`documentation` for example classification
and hosted preview review.


:doc:`benchmarking` describes reproducible timing and memory measurements.
