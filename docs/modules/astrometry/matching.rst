Centroid matching and template solving
======================================

Given two lists of detector positions,
:func:`~astropop.astrometry.matchers.find_transform` finds common stars
and maps coordinates between the lists. If you also have a reference WCS
and sky positions, use
:class:`~astropop.astrometry.TemplateWCSSolver` to determine the new plate.

.. contents:: On this page
    :local:
    :depth: 1

.. _astrometry-transforms:

From point pairs to a transform
-------------------------------

The lists need no common identifiers. The mapping runs from the first
list to the second. ``method='auto'`` tries quads, triangles and finally a
translation peak. Choose ``quadhash`` for distinctive local patterns,
``logpolar`` for a rotated field with many stars or ``fft`` when most
of the displacement is a common offset.

After pairing, the model minimizes the squared distances
:math:`\sum_i\|M p_i+t-q_i\|^2` [1]_. For ``translation``,
:math:`M=I` and :math:`t` is the mean displacement. For ``similarity``,
:math:`M=sR` combines one scale with an orthogonal matrix. An ``affine``
fit allows independent scale and shear. For known corresponding rows
call :func:`~astropop.astrometry.core.fit_similarity` or
:func:`~astropop.astrometry.core.fit_affine` directly.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry.core import fit_similarity

    >>> p = np.array([[2., 3.], [12., 1.], [8., 10.]])
    >>> # These three pairs already share an ordering.
    >>> model = fit_similarity(p, p + [4, -1])
    >>> print(model.apply([[6., 8.]]).round(2).tolist())
    [[10.0, 7.0]]

``Transform2D.apply`` predicts where each centroid falls in the destination
list. Compare those predictions with the measured positions using
``PointMatchResult.residuals_px``. To resample images, see
:doc:`../image/register`.

.. plot::
    :include-source: false
    :alt: Three copies of the same four stars transformed by an offset, a similarity and an affine model.
    :caption: Shear changes the angles between pairs of stars. A similarity preserves those angles.

    import matplotlib.pyplot as plt
    import numpy as np

    p = np.array([[0, 0], [1, 0], [1, .7], [0, .7], [0, 0]])
    fig, axes = plt.subplots(1, 3, figsize=(8, 3), layout='constrained')
    for ax, name, mat in zip(axes, ['Translation', 'Similarity', 'Affine'],
                             [np.eye(2), [[.8, -.4], [.4, .8]], [[1, .5], [0, .75]]]):
        ax.plot(*p.T, ':o', color='0.65')
        ax.plot(*(p @ np.transpose(mat) + [.28, .2]).T, '-o')
        ax.set(xlim=(-.15, 1.8), ylim=(-.1, 1.3), title=name, aspect='equal')

.. _astrometry-pair-histogram:

Translation from source histograms
----------------------------------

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
and refits the requested transformation [2]_.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry.matchers import PairHistogramMatcher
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

.. _astrometry-template:

Solving with a template WCS
---------------------------

Use ``TemplateWCSSolver`` when a previous exposure supplies a plausible
plate. It projects each reference position :math:`s_j` through the inverse
template, :math:`q_j=W_0^{-1}(s_j)`. Only positions near the detector enter
the histogram search. The initial translation puts the two
patterns close enough for a similarity fit [2]_.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import TemplateWCSSolver

    >>> shape = (1024, 1024)
    >>> first = TemplateWCSSolver.wcs_from_hint((120., -30.), shape, 1.)
    >>> points = np.random.default_rng(52).uniform(50, 974, (45, 2))
    >>> ra, dec = first.all_pix2world(points, 0).T

    >>> # A later exposure has the same orientation and an offset pointing.
    >>> solver = TemplateWCSSolver(ref_ra_deg=ra, ref_dec_deg=dec)
    >>> solution = solver.solve_field(points + [5, -8], shape, initial_wcs=first,
    ...                               sip_order=None)
    >>> print(solution.n_matched)
    45

The solver fits a new :ref:`TAN plate <astrometry-tan>` to the paired centroids and checks it
against projected stars. For degree :math:`d` it requires at least
:math:`(d+1)(d+2)/2+4` matches before fitting SIP. ``margin_frac`` sets
the search margin as a fraction of each detector dimension. A large rotation
can spread the translation peak over many bins. Use :ref:`astrometry-logpolar-solver`
when that happens.

.. plot::
    :include-source: false
    :alt: An offset plate predicts all stars displaced by the same vector while the corrected plate brings them onto the centroids.
    :caption: A common vector field suggests a pointing error. Rotation would produce offsets that depend on distance from the pivot.

    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6, 3), layout='constrained')
    xy = np.random.default_rng(24).uniform([10, 20], [190, 95], (15, 2))
    ax.scatter(*xy.T, facecolors='none', edgecolors='C0', label='Template')
    ax.scatter(*(xy+[5, -8]).T, marker='+', color='C1', label='Measured')
    ax.quiver(*xy.T, np.full(15, 5), np.full(15, -8), angles='xy', scale_units='xy', scale=1)
    ax.set(aspect='equal', xlabel='x (px)', ylabel='y (px)', ylim=(0, 120))
    ax.legend(ncol=2, fontsize=8)

References
----------

.. [1] Umeyama (1991), Least-squares estimation of transformation parameters between two point patterns, :doi:`10.1109/34.88573`.
.. [2] Bertin (2006), Automatic Astrometric and Photometric Calibration with SCAMP, :bibcode:`2006ASPC..351..112B`.

Reference/API
-------------

.. automodapi:: astropop.astrometry.matchers
    :no-inheritance-diagram:
    :headings: ^~
    :skip: TemplateWCSSolver

.. currentmodule:: None
