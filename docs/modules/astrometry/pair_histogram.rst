Translation from source histograms
==================================

``PairHistogramMatcher`` bins the two lists on a common grid. Every
detection adds one count. A bright star leaving the detector therefore
removes a single contribution. Smoothing reduces the effect of a point
landing on opposite sides of a bin boundary.

For source and destination count maps :math:`S,D`, compute the correlation

.. math::

    C = \mathcal F^{-1}\!\left[\mathcal F(D)
            \overline{\mathcal F(S)}\right].

Padding both axes prevents the opposite edges from wrapping onto one another.
A parabola through the peak and the adjacent bins estimates a fractional
lag. The matcher shifts the original points, selects unique nearby pairs
and refits the requested transformation [1]_.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import PairHistogramMatcher
    >>> p = np.random.default_rng(52).uniform(50, 974, (45, 2))
    >>> # Keep the camera angle and pixel scale fixed.
    >>> matcher = PairHistogramMatcher(transform_type='translation')
    >>> result = matcher.match(p, p + [2, -4])
    >>> print(np.round(result.transform.translation, 2).tolist())
    [2.0, -4.0]

Increase ``bin_size`` to reduce FFT storage. The raster is automatically
coarsened for large spans. Inspect ``residuals_px`` for accidental matches
when the effective bin width approaches the average star separation.

.. plot::
    :include-source: false
    :alt: Shifted star positions beside the count of pair differences in each displacement bin.
    :caption: The correct displacement repeats for each common star. Unrelated pairs contribute isolated votes.

    import matplotlib.pyplot as plt
    import numpy as np

    from scipy.signal import correlate

    p = np.array([[6, 7], [11, 23], [14, 9], [20, 20], [24, 12]])
    q = p + [3, -2]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7, 3.3), layout='constrained')
    left.scatter(*p.T, label='Source')
    left.scatter(*q.T, marker='+', s=80, label='Destination')
    left.set(xlabel='x (px)', ylabel='y (px)', aspect='equal')
    left.legend(fontsize=8)
    def counts(points):
        return np.histogram2d(*points.T, bins=32, range=((0, 32), (0, 32)))[0].T
    c = correlate(counts(q), counts(p), mode='full')
    right.imshow(c, origin='lower', extent=(-31.5, 31.5, -31.5, 31.5), cmap='magma')
    right.annotate('(3, −2)', xy=(3, -2), xytext=(8, 12), color='white',
                   arrowprops={'arrowstyle': '->', 'color': 'white'})
    right.set(xlabel='x lag (px)', ylabel='y lag (px)', xlim=(-20, 20), ylim=(-20, 20))

.. [1] Bertin (2006), Automatic Astrometric and Photometric Calibration with SCAMP, :bibcode:`2006ASPC..351..112B`.
