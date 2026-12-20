Astrometric calibration
=======================

A star on the detector has a pixel position. Identifying it in a sky catalog
requires a world coordinate system (WCS) that describes the pointing, angular
scale, orientation and optical distortion of the exposure. A solver estimates
that mapping. A matcher finds the corresponding stars, either in two lists of
pixels or in two catalogs with celestial coordinates.

Choose a starting point
-----------------------

.. list-table::
    :header-rows: 1
    :widths: 32 28 40

    * - Available information
      - Start with
      - What to check
    * - A FITS file and a local installation of Astrometry.net
      - :doc:`astrometry_net`
      - The installed indexes cover the angular size of the field.
    * - Centroids and a sky index, possibly without pointing information
      - :doc:`quadhash_solver`
      - Several independent stars support the same plate.
    * - A nearby exposure with a reliable WCS
      - :doc:`template`
      - The two fields still overlap at approximately the same orientation.
    * - A pointing estimate and a set of overlapping exposures
      - :doc:`logpolar_solver`
      - The overlap graph connects the exposures to sky references.
    * - Two lists of centroids and no sky coordinates
      - :doc:`transforms`
      - Check residuals in pixels before resampling.
    * - Sky positions and instrumental magnitudes
      - :doc:`catalog_matching` or :doc:`identification`
      - Compare the epochs, filters and measurement errors.

For a first complete reduction, follow
:doc:`../../tutorials/astrometry_catalogs/solve_and_identify`. It uses local
reference stars and requires neither downloads nor an external solver.

Prepare the observations
------------------------

Pass a two-column array of ``(x, y)`` centroids with the first pixel centered
at ``(0, 0)``. Image shapes follow NumPy order ``(height, width)``. A row
at ``(x, y)`` therefore describes pixel ``image[y, x]`` for integer
coordinates. Use origin zero with Astropy's low-level WCS functions.
The FITS header stores ``CRPIX`` in the one-based FITS convention.

Reject saturated stars, cosmic rays and blended detections with biased
centroids. Keep the row order of positions, fluxes and errors synchronized.
Sort by decreasing flux when passing positions alone to a matcher that
limits the number of control points. This example starts with two arrays
from a source detector and applies the same ranking to both axes.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import find_transform

    >>> x = np.array([22., 150., 73., 15., 86., 136.])
    >>> y = np.array([97., 52., 12., 33., 83., 121.])
    >>> flux = np.array([700, 400, 850, 900, 320, 600])
    >>> order = np.argsort(-flux)
    >>> xy = np.column_stack((x[order], y[order]))

    >>> # A later exposure drifts right and toward smaller row numbers.
    >>> later = xy + [3.5, -2.]
    >>> match = find_transform(xy, later, method='fft', transform_type='translation')
    >>> print(match.n_matched, np.round(match.transform.translation, 2).tolist())
    6 [3.5, -2.0]

Use sky positions in degrees at the observation epoch. For moving stars
use ``propagate_proper_motion`` with the original sky coordinates and the
exposure time, or pass ``obstime`` to the catalog adapter. A
``PreparedCatalog`` stores positions at one epoch. Its ``epoch`` field
labels those positions and does not propagate them.

Read and check a solution
-------------------------

``QuadHashSolver`` and ``TemplateWCSSolver`` return an ``AstrometrySolution``.
Use ``matched_field_idx`` and ``matched_ref_idx`` to recover paired rows.
``rms_px`` measures the fit in pixels. ``LogPolarSolver`` returns a
``LogPolarSolution`` with one ``LogPolarFrameSolution`` per exposure in
``frames``. Inspect each frame's ``wcs``, the number of external matches and
the residuals in arcseconds. Check ``calibrated``, ``validated`` and
``rejection_reason`` separately. A low fitting residual in a sparse field can
still describe an incorrect identification. Reserve stars across the detector
for :doc:`validation` before trusting a sky solution.

``AstrometryNetWrapper`` runs the external command and returns an
``AstrometricSolution`` with a FITS header and correspondence table. Existing
callers of the command wrapper should import ``AstrometryNetWrapper``.
The four ``solve_astrometry_*`` convenience functions still use that command.

Inspect a run
-------------

``HAS_C_EXT`` reports whether the compiled kernels loaded. For a timing
breakdown, wrap a single operation in a ``PerformanceProfile`` and call
``report()`` after the context exits. For example, reuse the centroids from
the first example to count translation searches.

.. code-block:: pycon

    >>> from astropop.astrometry import PerformanceProfile

    >>> with PerformanceProfile() as profile:
    ...     result = find_transform(xy, later, method='fft', transform_type='translation')
    >>> report = profile.report()
    >>> print(report['phases']['fft.translation']['calls'])
    1

``wall_s`` includes time spent in nested calls. ``exclusive_wall_s`` removes
that time within a phase. With ``psutil`` installed, ``sampled_peak_rss_mib``
reports the largest sampled process size in MiB. Short allocations can fall
between samples. Create a fresh profile for each measurement.

Algorithms
----------

.. toctree::
    :maxdepth: 1
    :caption: Solving a field

    astrometry_net
    indexes
    quadhash_solver
    verification
    template
    logpolar_solver
    overlaps
    validation

.. toctree::
    :maxdepth: 1
    :caption: Matching centroids

    transforms
    quadhash
    logpolar
    pair_histogram

.. toctree::
    :maxdepth: 1
    :caption: Plate models

    tan
    sip
    tpv
    plate_errors

.. toctree::
    :maxdepth: 1
    :caption: Source identification and calibration

    catalog_matching
    identification
    magnitude_density
    match_calibration
    photometric_calibration
    relative_photometry

Reference/API
-------------

To implement a new single-frame solver, subclass ``BaseAstrometrySolver``
and implement ``solve_field`` for a new field and ``check_wcs`` for an
existing plate. A centroid matcher instead implements ``BaseMatcher.match``
and returns a ``RegistrationResult`` with a forward transform, paired
indices and residuals in pixels.

``AstrometryNetIndex`` is another name for ``CatalogIndex``. The latter
documents the index interface.

.. automodapi:: astropop.astrometry
    :no-inheritance-diagram:
    :skip: AstrometryNetIndex

.. currentmodule:: None
