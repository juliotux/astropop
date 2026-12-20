LogPolar matching and joint calibration
=======================================

Use :class:`~astropop.astrometry.LogPolarSolver` to refine approximate
plates for a set of exposures. The matcher measures rotation and scale
from pairs of stars. The solver then uses repeated detections and catalog
positions to tie the exposures to a common sky frame.

.. contents:: On this page
    :local:
    :depth: 1

.. _astrometry-logpolar:

LogPolar rotation and scale
---------------------------

``LogPolarMatcher`` uses separations between stars to remove the unknown
translation. A pair with vector :math:`v=p_j-p_i` contributes to a histogram
at :math:`(\log\|v\|,\arg v\bmod\pi)`. Reversing the order of a pair leaves
this bin unchanged. A rotation :math:`\phi` and scale :math:`s` shift every
pair by

.. math::

    \Delta\log r=\log s,\qquad \Delta\theta=\phi\bmod\pi.

This converts two unknowns into a correlation peak [1]_. The angle wraps
periodically. The radial axis is padded to keep short and long separations
distinct. The second stage tests the half-turn ambiguity on the original
points with a :ref:`translation search <astrometry-pair-histogram>`, then refits unique matches.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry.logpolar import LogPolarMatcher

    >>> stars = np.random.default_rng(52).uniform(50, 974, (45, 2))
    >>> # Rotate one quarter turn and shift the origin.
    >>> moved = stars @ [[0, 1], [-1, 0]] + [1024, 0]
    >>> fit = LogPolarMatcher().match(stars, moved)
    >>> print(fit.n_matched)
    45

Sort by brightness before limiting ``max_pair_stars``. With :math:`n`
points there are :math:`n(n-1)/2` pair vectors. Repetitive patterns may
produce several peaks. Increase ``top_peaks`` to test more hypotheses or
narrow ``scale_bounds`` if the scale is known.

.. plot::
    :include-source: false
    :alt: Vectors in detector space and their shared shift in log radius and angle.
    :caption: Scaling by 1.25 and rotating by 20 degrees displaces every pair by the same amount in descriptor space.

    import matplotlib.pyplot as plt
    import numpy as np

    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.3), layout='constrained')
    r = np.array([20, 32, 53, 70])
    theta = np.array([12, 75, 36, 115])
    for offset, s, color in [(0, 1, 'C0'), (20, 1.25, 'C1')]:
        a = np.deg2rad(theta + offset)
        left.quiver(np.zeros(4), np.zeros(4), s*r*np.cos(a), s*r*np.sin(a),
                    angles='xy', scale_units='xy', scale=1, color=color)
        right.scatter(np.log(s*r), theta + offset, color=color)
    for x, y in zip(np.log(r), theta):
        right.plot([x, x+np.log(1.25)], [y, y+20], ':', color='0.5')
    left.set(xlim=(-75, 70), ylim=(-5, 85), aspect='equal', xlabel='Δx (px)', ylabel='Δy (px)')
    right.set(xlabel='ln(separation / pixel)', ylabel='Angle (deg)')

.. _astrometry-logpolar-solver:

Joint LogPolar calibration
--------------------------

``LogPolarSolver`` starts with a rough WCS or a pointing and scale for each
frame. It projects a ``PreparedCatalog`` into each initial plate and can
recover large rotation and scale errors using the matcher. Supply catalog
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
    >>> from astropop.astrometry import LogPolarSolver, TemplateWCSSolver
    >>> from astropop.astrometry.logpolar import PreparedCatalog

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
magnitudes, ``solve_photometry`` also estimates
:ref:`relative offsets <astrometry-relative-photometry>`.
Use :ref:`field standards <astrometry-photometric-calibration>` to set the
absolute magnitude scale.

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

.. _astrometry-overlaps:

Transferring an anchor plate
----------------------------

Use ``LogPolarSolver.solve_overlaps`` when one exposure already has a
trusted WCS. The ``anchor`` is its zero-based frame index. Pass a sequence
of ``LogPolarFrameInput`` records and give the anchor its ``initial_wcs``.
Each other frame must have ties to the anchor. For sparse fields pass
``pairs`` explicitly. Each row contains the new frame's detection index
followed by the corresponding anchor index.

For links :math:`(i,j)` the initial plate solves
:math:`P_f(x_i)\simeq W_a(x_j)`. Projecting these sky predictions back
onto the anchor gives a direct check on a proposed link,

.. math::

    r_{ij}=\| W_a^{-1}(P_f(x_i))-x_j\|.

The initial fit rejects inconsistent parity, scale and excessive residuals.
The joint fit then refines the linked plates [1]_.
``anchor_only=True`` limits external ties to the anchor. Set it to
``False`` to let other frames contribute their own catalog constraints.
All exposures still need sufficient geometrical support.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import LogPolarSolver, TemplateWCSSolver
    >>> from astropop.astrometry.logpolar import LogPolarFrameInput, PreparedCatalog

    >>> xy = np.random.default_rng(8).uniform(25, 480, (20, 2))
    >>> shape = (512, 512)
    >>> wcs = TemplateWCSSolver.wcs_from_hint((10., 22.), shape, .8)

    >>> # Link corresponding rows only where identities are already known.
    >>> frames = [LogPolarFrameInput(xy, shape, initial_wcs=wcs),
    ...           LogPolarFrameInput(xy + [4, -3], shape)]
    >>> pairs = {1: np.column_stack((np.arange(20), np.arange(20)))}

    >>> # Simulate a sky catalog for the anchor and transfer its solution.
    >>> ref = PreparedCatalog(*wcs.all_pix2world(xy, 0).T)
    >>> solver = LogPolarSolver(reference=ref, distort_order=1)
    >>> plate = solver.solve_overlaps(frames, pairs=pairs).frames[1]
    >>> print(plate.seed_frame, plate.n_internal, plate.n_external)
    0 20 0

Frame 1 inherits its pointing from frame 0 through 20 common detections.
It has no direct ties to the catalog.

Never use the linked stars as an independent check. Errors in the anchor
can propagate to every frame that depends on it.

.. plot::
    :include-source: false
    :alt: Links between corresponding star detections on two exposures, with one unmatched detection.
    :caption: Only shared stars constrain a transfer. An unmatched detection remains available for later identification.

    import matplotlib.pyplot as plt
    import numpy as np

    from matplotlib.patches import ConnectionPatch

    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3), layout='constrained')
    p = np.array([[8, 12], [32, 55], [28, 23], [17, 44]])
    for ax, pts, name in [(a, p, 'Anchor'), (b, p+[4, -3], 'Next exposure')]:
        ax.scatter(*pts.T, s=50)
        ax.set(xlim=(0, 60), ylim=(0, 60), aspect='equal', title=name, xlabel='x (px)')
    a.set_ylabel('y (px)')
    b.scatter(49, 30, marker='+', color='C1', s=100)
    for x in p:
        fig.add_artist(ConnectionPatch(x, x+[4, -3], 'data', 'data', axesA=a, axesB=b,
                                       color='C0', alpha=.45, ls='--'))

References
----------

.. [1] Bertin (2006), Automatic Astrometric and Photometric Calibration with SCAMP, :bibcode:`2006ASPC..351..112B`.

Reference/API
-------------

.. automodapi:: astropop.astrometry.logpolar
    :no-inheritance-diagram:
    :headings: ^~
    :skip: LogPolarSolver

.. currentmodule:: None
