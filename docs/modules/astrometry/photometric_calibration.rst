Calibrating magnitudes with field stars
=======================================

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
    >>> from astropop.astrometry import fit_zero_point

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

    from astropop.astrometry import fit_zero_point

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

.. [1] Hogg, Bovy & Lang (2010), `Fitting a model to data <https://arxiv.org/abs/1008.4686>`_.
