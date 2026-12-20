Joint LogPolar calibration
==========================

``LogPolarSolver`` starts with a rough WCS or a pointing and scale for each
frame. It projects a ``PreparedCatalog`` into each initial plate and can
recover large rotation and scale errors using :doc:`logpolar`. Supply catalog
coordinates at the observation epoch. ``crossid_radius_arcsec`` sets the
angular tolerance for tying detections together.

Consider plate functions :math:`P_f`, detector points :math:`x_{fi}` and
external tangent-plane coordinates :math:`u_j`. The bundle fit combines
external references and repeated observations [1]_,

.. math::

    \chi^2 = w_e\sum_{fi,j} w_{fi,j}\|P_f(x_{fi})-u_j\|^2
          + w_i\sum_{fi,gk} w_{fi,gk}\|P_f(x_{fi})-P_g(x_{gk})\|^2.

``external_weight`` sets :math:`w_e` and ``internal_weight`` sets :math:`w_i`.
The individual weights incorporate positional errors.
``distortion_mode='independent'`` fits separate polynomials. ``shared`` fits
one high-order detector correction with separate linear plates. Use shared
distortion only when the optics and detector geometry are stable.
``output_wcs='sip'`` exports pixel polynomials and ``tpv`` exports
tangent-plane coefficients.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import LogPolarSolver, PreparedCatalog, TemplateWCSSolver

    >>> shape = (1024, 1024)
    >>> xy = np.random.default_rng(52).uniform(50, 974, (45, 2))
    >>> hint = TemplateWCSSolver.wcs_from_hint((120., -30.), shape, 1.)
    >>> sky = PreparedCatalog(*hint.all_pix2world(xy, 0).T)

    >>> # A linear model suffices for this synthetic field.
    >>> solver = LogPolarSolver(reference=sky, distort_order=1)
    >>> fit = solver.solve_field(xy, shape, initial_wcs=hint)
    >>> print(fit.calibrated, fit.validated)
    True False

The fit used every detection. Supply independent ``validation_xy`` and
``validation_reference`` to measure predictive accuracy. Compare
``internal_rms_arcsec`` with ``external_rms_arcsec``. Small internal scatter
alone cannot reveal a common absolute pointing error. With instrumental
magnitudes, ``solve_photometry`` also estimates :doc:`relative_photometry`.
Use :doc:`photometric_calibration` for absolute standards.

.. plot::
    :include-source: false
    :alt: An external catalog connects to one exposure and overlapping stars connect it to another.
    :caption: The two sums use different data. Catalog ties anchor the sky coordinates and overlap ties constrain the relative pointing.

    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(7, 3.2), layout='constrained')
    rng = np.random.default_rng(5)
    stars = rng.uniform([0, 0], [14, 6], (80, 2))
    ax.scatter(*stars.T, s=16, color='.65')
    for start, color in [(0, 'C0'), (5, 'C1')]:
        ax.add_patch(plt.Rectangle((start, 0), 9, 6, fill=False, edgecolor=color, lw=2))
    shared = stars[(stars[:, 0]>5) & (stars[:, 0]<9)]
    ax.scatter(*shared.T, label='Repeat detections', color='C2')
    ax.scatter(*stars[stars[:, 0]<4].T, marker='x', color='C0', label='Catalog ties')
    ax.legend(ncol=2, loc='lower center', bbox_to_anchor=(.5, 1))
    ax.set(aspect='equal', xlabel='Tangent-plane east (arcmin)', ylabel='North (arcmin)')

.. [1] Bertin (2006), Automatic Astrometric and Photometric Calibration with SCAMP, :bibcode:`2006ASPC..351..112B`.
