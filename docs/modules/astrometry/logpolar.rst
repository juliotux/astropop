LogPolar rotation and scale
===========================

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
points with :doc:`pair_histogram`, then refits unique matches.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import LogPolarMatcher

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

.. [1] Bertin (2006), Automatic Astrometric and Photometric Calibration with SCAMP, :bibcode:`2006ASPC..351..112B`.
