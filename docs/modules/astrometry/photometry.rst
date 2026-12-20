Photometric calibration of matched stars
========================================

Use matched standards to set the magnitude scale of an exposure.
When only some fields contain standards, stars in the overlaps can
also constrain the relative offsets between exposures.

.. contents:: On this page
    :local:
    :depth: 1

.. _astrometry-photometric-calibration:

Calibrating magnitudes with field stars
---------------------------------------

After identification, ``fit_zero_point`` estimates a constant magnitude
offset. ``fit_photometry`` can include known color, detector position or
airmass terms. For a design row :math:`X_i` with a constant and centered
predictors, the model and weights are [1]_

.. math::

    M_i-m_i=X_i\beta+\epsilon_i,\qquad
    w_i^{-1}=\sigma_{M_i}^2+\sigma_{m_i}^2+s^2.

``weighted`` fits all selected rows. ``robust`` iteratively excludes
inconsistent standards. With ``fit_scatter=True`` a restricted likelihood
estimates nonnegative extra variance :math:`s^2`. The intercept is the zero
point at the predictor pivot. A common systematic floor does not decrease with
the number of standards.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry.photometry import fit_zero_point

    >>> m = np.array([-12., -11., -10., -9., -8., -7.])
    >>> err = np.full(len(m), .03)
    >>> fit = fit_zero_point(m, m + 24., err, err, method='weighted')
    >>> # Apply the calibration to a target outside the standard list.
    >>> print(fit.apply([-9.5], [.05]).magnitude.round(2).tolist())
    [14.5]

``instrumental_magnitude`` computes :math:`-2.5\log_{10}(F/t)` and returns a
valid-row mask. For faint or negative measurements
``PhotometricCalibration.apply_flux`` returns ``CalibratedFluxes``. Inspect
``magnitude_valid`` before using the magnitude of a faint target. For targets
already expressed in magnitudes, ``apply`` returns ``CalibratedMagnitudes``
with propagated errors and an ``extrapolated`` mask for targets beyond the
predictor range of the standards. ``calibration_covariance`` returns the
common covariance between calibrated targets. ``calibrate_catalog_field``
returns a ``FieldCalibration``. Inspect ``identification`` for the chosen
matches and ``calibration.inlier_mask`` for the observed rows retained as
standards. Reserve independent stars when assessing accuracy because magnitude
selection can artificially narrow the residuals of the fitted standards.

.. plot::
    :include-source: false
    :alt: Magnitude offsets with error bars and one rejected outlier above the fitted zero point.
    :caption: The robust fit isolates a discrepant standard. Inspect its image and identification before deciding why it disagrees.

    import matplotlib.pyplot as plt
    import numpy as np

    from astropop.astrometry.photometry import fit_zero_point

    m = np.arange(12.)/2 - 13
    delta = 24 + np.random.default_rng(8).normal(0, .025, len(m))
    delta[6] += .5
    err = np.full_like(m, .025)
    fit = fit_zero_point(m, m + delta, err, err)
    fig, ax = plt.subplots(figsize=(6, 3), layout='constrained')
    for keep, label in [(fit.inlier_mask, 'Used'), (~fit.inlier_mask, 'Rejected')]:
        ax.errorbar(m[keep], delta[keep], np.hypot(err, err)[keep], fmt='o', label=label)
    ax.axhline(fit.zero_point, color='0.35', ls='--', label='Zero point')
    ax.set(xlabel='Instrumental magnitude', ylabel='Reference − instrumental (mag)')
    ax.legend(fontsize=8)

.. _astrometry-relative-photometry:

Photometric offsets from overlapping exposures
----------------------------------------------

A change in transparency shifts the instrumental magnitudes of the whole
field. With ``solve_photometry=True``, ``LogPolarSolver`` uses the stars
shared between exposures to estimate this shift. A catalog magnitude
anchors the absolute scale. The principle is the same as in overlapping
survey calibrations [2]_. Here each frame has one additive offset.

Let :math:`m_{fi}` be the instrumental magnitude of star :math:`i` in
frame :math:`f`, and :math:`Z_f` its frame offset. A known standard with
magnitude :math:`M_i` gives the first equation. A repeated measurement
in frame :math:`g` gives the second.

.. math::

    Z_f = M_i-m_{fi},\qquad Z_f-Z_g=m_{gi}-m_{fi}.

The solver rejects discrepant differences within each set of ties and
weights the retained equations by inverse variance. Without any catalog
magnitudes in a connected group, the equations constrain only differences.
The solver then fixes the first frame's offset in that group to zero.
Frames with no usable photometric constraints have a NaN offset.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import LogPolarSolver, TemplateWCSSolver
    >>> from astropop.astrometry.logpolar import LogPolarFrameInput, PreparedCatalog

    >>> shape = (512, 512)
    >>> xy = np.random.default_rng(8).uniform(25, 480, (20, 2))
    >>> w = TemplateWCSSolver.wcs_from_hint((10., 22.), shape, .8)
    >>> mag = np.linspace(12., 16., len(xy))
    >>> ref = PreparedCatalog(*w.all_pix2world(xy, 0).T, magnitudes=mag)

    >>> # The second exposure measures the same stars 0.3 mag fainter.
    >>> first = LogPolarFrameInput(xy, shape, initial_wcs=w, mags=mag-24.)
    >>> second = LogPolarFrameInput(xy+[4, -3], shape, mags=mag-23.7)
    >>> rows = np.arange(len(xy))
    >>> pairs = {1: np.column_stack((rows, rows))}

    >>> # Only the first exposure has direct catalog constraints.
    >>> solver = LogPolarSolver(reference=ref, distort_order=1, solve_photometry=True)
    >>> fit = solver.solve_overlaps([first, second], pairs=pairs, anchor_only=True)
    >>> print(fit.zp_offsets.round(2).tolist())
    [24.0, 23.7]

Add the offset to each instrumental magnitude. The second exposure needs
a smaller correction because its measured magnitudes are larger. Supply
``mag_err`` for individual errors and exclude variable stars or saturated
detections. For a color term or a full uncertainty model, use
:ref:`astrometry-photometric-calibration`.

.. plot::
    :include-source: false
    :alt: Two sets of measured magnitudes differ by 0.3 mag before correction and agree after the frame offsets are added.
    :caption: A common change in transparency appears as a shift between exposures. Subtracting the fitted frame difference removes it while leaving measurement noise.

    import matplotlib.pyplot as plt
    import numpy as np
    from astropop.astrometry import LogPolarSolver, TemplateWCSSolver
    from astropop.astrometry.logpolar import LogPolarFrameInput, PreparedCatalog

    rng = np.random.default_rng(8)
    shape = (512, 512)
    xy = rng.uniform(25, 480, (40, 2))
    w = TemplateWCSSolver.wcs_from_hint((10., 22.), shape, .8)
    mag = np.linspace(12., 16., len(xy))
    ref = PreparedCatalog(*w.all_pix2world(xy, 0).T, magnitudes=mag)
    m1, m2 = mag - np.array([[24.], [23.7]]) + rng.normal(0, .02, (2, len(xy)))
    frames = [LogPolarFrameInput(xy, shape, initial_wcs=w, mags=m1),
              LogPolarFrameInput(xy+[4, -3], shape, mags=m2)]
    rows = np.arange(len(xy))
    solver = LogPolarSolver(reference=ref, distort_order=1)
    fit = solver.solve_overlaps(frames, pairs={1: np.column_stack((rows, rows))})
    z1, z2 = fit.zp_offsets
    fig, ax = plt.subplots(figsize=(6.5, 3.2), layout='constrained')
    ax.axhline(0, color='0.5', ls=':')
    ax.scatter(mag, m2-m1, label='Measured', s=20)
    ax.scatter(mag, (m2+z2)-(m1+z1), label='Corrected', s=20)
    ax.set(xlabel='Catalog magnitude', ylabel='Second − first (mag)')
    ax.legend(loc='center right')

References
----------

.. [1] Hogg, Bovy & Lang (2010), `Fitting a model to data <https://arxiv.org/abs/1008.4686>`_.
.. [2] Padmanabhan et al. (2008), An improved photometric calibration of the Sloan Digital Sky Survey imaging data, :doi:`10.1086/524677`.

Reference/API
-------------

.. automodapi:: astropop.astrometry.photometry
    :no-inheritance-diagram:
    :headings: ^~

.. currentmodule:: None
