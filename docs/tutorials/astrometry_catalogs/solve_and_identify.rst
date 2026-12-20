Solve a field and identify the stars
====================================

Suppose a source detector has measured centroids and fluxes on a CCD exposure
with no WCS. You have a local reference catalog covering the field. This
exercise fits a sky solution, checks it on stars excluded from the fit and
attaches catalog identifiers and calibrated magnitudes to the detections.
The resulting Astropy table is ready to write to an ECSV file.

Make a repeatable observation
-----------------------------

The following block simulates the two inputs so you can work offline. For
observations, use your detector's ``x`` and ``y`` columns in pixels, the
background-subtracted flux in counts and a catalog in the same passband.
Use positions at the observation epoch. The simulated stars are nonvariable,
the detector has no optical distortion and the count exposure is one second.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropy.table import Table
    >>> from astropop.astrometry import QuadHashSolver, TemplateWCSSolver
    >>> from astropop.catalogs import SourcesCatalog
    >>> from astropop.math import QFloat

    >>> shape = (1024, 1024)
    >>> rng = np.random.default_rng(52)
    >>> xy = rng.uniform(50, 974, (45, 2))

    >>> # This plate is used only to generate the local sky catalog.
    >>> truth = TemplateWCSSolver.wcs_from_hint((120., -30.), shape, 1.)
    >>> ra, dec = truth.all_pix2world(xy, 0).T
    >>> mag = np.linspace(11, 16, len(xy))
    >>> catalog = SourcesCatalog(
    ...     ids=[f'S{i}' for i in range(len(xy))], ra=ra, dec=dec, unit='deg',
    ...     mag={'G': QFloat(mag, np.full(len(xy), .02), 'mag')})

    >>> # Perturb both centroid axes. Keep fluxes exact to isolate the WCS error.
    >>> measured = xy + rng.normal(0, .08, xy.shape)
    >>> flux = 10**((24 - mag)/2.5)

Solve without the check stars
-----------------------------

Use the first 35 detections for fitting. In this controlled exercise the
input rows correspond, so the same split removes their counterparts from
the check catalog. For real data, reserve a separate set of reference
stars and keep their detections out of all fitting and tuning.

.. code-block:: pycon

    >>> from astropop.astrometry.quadhash import build_index

    >>> train, check = slice(None, 35), slice(35, None)
    >>> # Index limits are angular separations in arcminutes.
    >>> index = build_index(ra[train], dec[train], 1., 15.)
    >>> solver = QuadHashSolver([index])
    >>> fit = solver.solve_field(measured[train], shape, sip_order=None)
    >>> print(f'{fit.n_matched} ties, {fit.rms_px:.3f} px RMS')
    35 ties, 0.108 px RMS

The plate was fitted using geometric patterns. Its pixel residual measures
agreement with those same stars. Test how accurately it predicts the other
ten sky positions before using it for identification.

.. code-block:: pycon

    >>> from astropop.astrometry.logpolar import PreparedCatalog, validate_wcs

    >>> reference = PreparedCatalog(ra[check], dec[check])
    >>> quality = validate_wcs(fit.wcs, measured[check], shape, reference)
    >>> print(quality.passed, quality.n_matches, f'{quality.rms_arcsec:.3f} arcsec')
    True 10 0.096 arcsec

If this check fails on your data, inspect ``quality.reason``. Look for a
wrong plate scale, reversed axes or poor coverage before increasing the
polynomial order. A coherent pattern near the corners can motivate a
:ref:`distortion fit <astrometry-sip>`.

.. plot::
    :include-source: false
    :alt: Fitted and reserved stars across the detector and their separate sky residuals against detector radius.
    :caption: The ten reserved stars sample the field independently. The residuals here reflect centroid noise and show no strong radial trend.

    import numpy as np
    import matplotlib.pyplot as plt
    from astropop.astrometry import QuadHashSolver, TemplateWCSSolver
    from astropop.astrometry.quadhash import build_index

    rng = np.random.default_rng(52)
    xy = rng.uniform(50, 974, (45, 2))
    shape = (1024, 1024)
    truth = TemplateWCSSolver.wcs_from_hint((120., -30.), shape, 1.)
    ra, dec = truth.all_pix2world(xy, 0).T
    measured = xy + rng.normal(0, .08, xy.shape)
    index = build_index(ra[:35], dec[:35], 1., 15.)
    fit = QuadHashSolver([index]).solve_field(measured[:35], shape, sip_order=None)
    residual = fit.wcs.pixel_to_world(*measured.T).separation(truth.pixel_to_world(*xy.T))
    radius = np.linalg.norm(measured - 511.5, axis=1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.7), layout='constrained')
    for rows, name, marker in [(slice(35), 'Fit', 'o'), (slice(35, None), 'Check', '^')]:
        a.scatter(*measured[rows].T, label=name, marker=marker)
        b.scatter(radius[rows], residual.arcsec[rows], label=name, marker=marker)
    a.set(aspect='equal', xlabel='x (px)', ylabel='y (px)', xlim=(0, 1024), ylim=(0, 1024))
    b.set(xlabel='Radius (px)', ylabel='Separation (arcsec)', ylim=(0, None))
    b.legend()

Identify and calibrate
----------------------

Project the detections with the fitted WCS. Here the count uncertainty is
the square root of the count. For actual apertures include the sky and read
noise in the uncertainty. The magnitude matcher estimates an initial offset
and compares candidates within one arcsecond.

.. code-block:: pycon

    >>> from astropop.astrometry.core import match_sources_catalog
    >>> from astropop.astrometry.photometry import fit_zero_point, instrumental_magnitude

    >>> lon, lat = fit.wcs.all_pix2world(measured, 0).T
    >>> inst, err, usable = instrumental_magnitude(flux, np.sqrt(flux))
    >>> matched, details = match_sources_catalog(
    ...     catalog, lon, lat, '1 arcsec', mag=inst, mag_err=err,
    ...     band='G', return_details=True)
    >>> print(details.n_matched, round(float(details.zp_offset), 2))
    45 24.0

Use only matched standards with usable magnitudes to fit the zero point.
The check stars receive the calibration as independent targets. Their
identities used magnitude information, so a study of photometric accuracy
would also need independently identified standards.

.. code-block:: pycon

    >>> standards = usable & details.matched_mask
    >>> standards[check] = False
    >>> g = matched.magnitude('G')
    >>> zp = fit_zero_point(inst[standards], g.nominal[standards],
    ...                     err[standards], g.std_dev[standards])
    >>> calibrated = zp.apply(inst[check], err[check])

    >>> # Keep sky coordinates, identifiers and errors together in one table.
    >>> targets = Table({'id': matched.sources_id()[check], 'ra_deg': lon[check],
    ...                  'dec_deg': lat[check], 'G': calibrated.magnitude,
    ...                  'G_error': calibrated.error})
    >>> print(len(targets), targets['id'][0], f"{targets['G'][0]:.2f}")
    10 S35 14.98

To save the result, run ``targets.write('targets.ecsv')``. Keep the WCS
with the original detector pixels. Assigning ``fit.wcs`` to the image's
``wcs`` attribute preserves the sampling used to determine the centroids.
