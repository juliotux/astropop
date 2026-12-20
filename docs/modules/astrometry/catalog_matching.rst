Catalog matching and source identification
==========================================

A nearby catalog entry can be a chance alignment, especially in a
crowded field. Choose a position and magnitude cost to rank plausible
pairs, or estimate counterpart probabilities when some sources may
be absent from the reference catalog.

.. contents:: On this page
    :local:
    :depth: 1

.. _astrometry-catalog-matching:

Matching by position and magnitude
----------------------------------

In a crowded field the nearest catalog entry can be a much fainter
neighbor. ``match_catalog_position_magnitude`` compares candidates inside
an angular gate using positions in degrees and magnitudes in compatible
bands. A magnitude residual adds information about identity [1]_.

For separation :math:`r` in arcseconds, position scale :math:`\sigma_p`,
instrumental magnitude :math:`m`, reference magnitude :math:`M` and
zero point :math:`Z`, the implemented cost is

.. math::

    c=\frac{r^2}{\sigma_p^2}
       +\frac{(m+Z-M)^2}
       {\sigma_m^2+\sigma_M^2+\sigma_{\rm floor}^2}.

``mag_sigma`` supplies the floor. ``max_mag_diff`` removes pairs with
larger absolute magnitude residuals. A missing magnitude adds
``missing_mag_penalty`` when photometry is in use. Supply ``zp_offset``
if known. Otherwise the routine can estimate it from positional neighbors
with outlier rejection. Inspect ``zp_scatter`` before relying on that fit.

.. code-block:: pycon

    >>> from astropop.astrometry.core import match_catalog_position_magnitude

    >>> # The closer neighbor is six magnitudes too faint.
    >>> ra = [10. + .1/3600, 10. + .4/3600]
    >>> match = match_catalog_position_magnitude(
    ...     [10.], [0.], ra, [0., 0.], obs_mag=[-12.],
    ...     ref_mag=[18., 12.], zp_offset=24., limit_angle_arcsec=1.)
    >>> print(match.ref_indices.tolist(), match.sep_arcsec.round(2).tolist())
    [1] [0.4]

``one_to_one=True`` solves a minimum-cost assignment on each connected
group of candidates. ``False`` allows different observations to reuse a
reference. Mask rows with ``matched_mask`` before indexing. An unmatched
row has index ``-1``, which NumPy would interpret as the last catalog row.

:func:`~astropop.astrometry.core.match_sources_catalog` accepts a
``SourcesCatalog``, propagates proper
motion for ``obstime`` and selects the requested ``band``. A numeric
``limit_angle`` is in arcseconds. With ``return_details=True`` it returns
a catalog in observation order and the numerical ``CatalogMatchResult``.
If the closest candidate could be unrelated, use the
:ref:`likelihood ratio <astrometry-identification>` to allow for a missing
counterpart.

.. plot::
    :include-source: false
    :alt: Two candidate stars at different angular separations and magnitude differences against contours of match cost.
    :caption: A slightly more distant star with compatible brightness can have a much smaller joint cost.

    import matplotlib.pyplot as plt
    import numpy as np

    r, dm = np.meshgrid(np.linspace(0, 1), np.linspace(-1.3, 1.3, 100))
    fig, ax = plt.subplots(figsize=(6, 3.6), layout='constrained')
    cs = ax.contour(r, dm, (r/.3)**2 + (dm/.3)**2, levels=[1, 3, 6, 10, 16], colors='0.6')
    ax.clabel(cs)
    for x, y, label in [(.1, 1., 'Nearest'), (.4, .05, 'Lowest cost')]:
        ax.scatter(x, y, s=60)
        ax.annotate(label, (x, y), xytext=(8, 0), textcoords='offset points')
    ax.set(xlabel='Separation (arcsec)', ylabel='Magnitude residual (mag)')

.. _astrometry-identification:

Allowing for missing counterparts
---------------------------------

``identify_catalog_sources`` asks whether a detection has a convincing
counterpart at all. Supply both magnitude errors, per-coordinate positional
errors and a compatible passband. The ``identify_sources_catalog`` adapter
accepts a ``QFloat`` and handles catalog epochs. Rows without usable
measurements remain unmatched.

For candidate :math:`j`, use a positional Gaussian per unit area
:math:`g_p` and magnitude density :math:`g_m`. With background density
:math:`\rho`, field magnitude distribution :math:`b` and prior counterpart
probability :math:`Q`, likelihood-ratio matching [2]_ gives

.. math::

    L_j=\frac{g_p(r_j)g_m(\Delta m_j)}{\rho b(M_j)},\qquad
    P_j=\frac{Q L_j}{1-Q+Q\sum_k L_k}.

The remaining probability belongs to the no-counterpart case. Astropop
also tests competition in the reverse direction before the disjoint
assignment. This second test is a selection rule. The two scores are
conditional on the chosen noise and field models.

.. code-block:: pycon

    >>> from astropop.astrometry.identification import identify_catalog_sources

    >>> # Only the first observation has a nearby catalog star.
    >>> ids = identify_catalog_sources(
    ...     [10., 11.], [0., 0.], [10.], [0.],
    ...     obs_mag=[-12., -11.], ref_mag=[12.], zero_point=24.,
    ...     obs_mag_err=[.03, .03], ref_mag_err=[.02],
    ...     background_density_arcsec2=.001)
    >>> print(ids.ref_indices.tolist())
    [0, -1]

If the zero point is unknown, isolated pairs provide a robust initial fit. An
inlier is evaluated with its own contribution removed. On the returned
``SourceIdentification``, inspect ``status``, ``candidate_count`` and
``no_match_probability`` to separate ambiguity from a missing candidate. Use
a :ref:`local magnitude distribution <astrometry-magnitude-density>` to
model a nonuniform field population. Then :ref:`check the probabilities
<astrometry-match-calibration>` against measured identification rates.

.. plot::
    :include-source: false
    :alt: Probabilities for a target, competitor and missing counterpart as the competitor becomes stronger.
    :caption: With fixed evidence for one candidate, a second plausible source divides the available probability.

    import matplotlib.pyplot as plt
    import numpy as np

    x = np.logspace(-2, 3)
    fig, ax = plt.subplots(figsize=(6, 3.2), layout='constrained')
    for odds, label in [(30, 'Candidate A'), (x, 'Candidate B'), (1, 'No counterpart')]:
        ax.semilogx(x, odds/(31+x), label=label)
    ax.legend(fontsize=8)
    ax.set(xlabel='Odds for B relative to no counterpart', ylabel='Probability')

.. _astrometry-magnitude-density:

Estimating field-star magnitude density
---------------------------------------

A chance alignment with a star of magnitude 18 is more likely in a field
full of faint stars than in a shallow survey. The likelihood ratio uses the
distribution of unrelated sources to account for this difference [1]_. Use ``local_magnitude_pdf`` to estimate that
distribution from an independent control sample with the same selection
limits, sky coverage and filter.

For each reference position, the function counts nearby control stars in
a circle of radius ``radius_arcsec``. Let :math:`n_b` be the local count
in bin :math:`b`, :math:`N` the local total and :math:`\Delta m_b` the bin
width. If there are :math:`K` bins, global counts :math:`G_b` and smoothing
parameter :math:`s`, the estimate is

.. math::

    p_b=\frac{G_b+s}{\sum_j G_j+Ks},\qquad
    b(m)=\frac{n_b+Ks\,p_b}{(N+Ks)\,\Delta m_b}.

Empty neighborhoods use the smoothed global distribution. Large samples
give more weight to local counts. The result is a density per magnitude.
A wider bin can contain more stars yet have a smaller density.

.. code-block:: pycon

    >>> from astropop.astrometry.association import local_magnitude_pdf

    >>> # The third control star lies outside the local search circle.
    >>> density = local_magnitude_pdf(
    ...     [0., 0.], [0., 0.], [12.5, 14.], edges=[12., 13., 15.],
    ...     control_ra=[0., 0., 2.], control_dec=[0., 0., 0.],
    ...     control_mag=[12.5, 12.5, 14.], radius_arcsec=120.)
    >>> print(density.tolist())
    [0.875, 0.0625]

The two bins span one and two magnitudes, so the integral is
:math:`0.875+2(0.0625)=1`. Pass the densities in reference row order as
``background_mag_pdf`` to ``identify_catalog_sources``. Supply the surface
density of stars separately in ``background_density_arcsec2``. Choose edges
that cover the usable magnitudes in both samples.

.. plot::
    :include-source: false
    :alt: A local magnitude histogram and the distribution obtained far from the controls.
    :caption: The two nearby bright stars raise the local density in the first bin. The faint bin retains a positive probability.

    import matplotlib.pyplot as plt
    from astropop.astrometry.association import local_magnitude_pdf

    edges = [12., 13., 15.]
    fig, ax = plt.subplots(figsize=(6, 3.2), layout='constrained')
    for ra, label in [(0., 'Two nearby stars'), (5., 'No nearby stars')]:
        density = local_magnitude_pdf(
            [ra, ra], [0., 0.], [12.5, 14.], edges=edges,
            control_ra=[0., 0., 2.], control_dec=[0., 0., 0.],
            control_mag=[12.5, 12.5, 14.])
        ax.stairs(density, edges, label=label, linewidth=2)
    ax.set(xlabel='Magnitude', ylabel='Probability density (1/mag)', ylim=(0, 1))
    ax.legend()

.. _astrometry-match-calibration:

Calibrating identification probabilities
----------------------------------------

Suppose a matcher assigns a probability of 0.9 to a group of detections.
Among a large independent sample with known identities, roughly nine out of
ten such matches should be correct. If the observed fraction is smaller,
the model may underestimate crowding or measurement errors.

``MatchCalibration.fit`` learns a monotone map from scores to observed
success rates using the pooling step of isotonic regression [3]_. Divide
the unit interval into ``bins`` equal parts. Each occupied bin stores
the mean input score and the fraction correct. When consecutive bins have
rates :math:`r_1>r_2`, merge their :math:`n_1,n_2` observations into a
single block with rate

.. math::

    r_{12}=\frac{n_1r_1+n_2r_2}{n_1+n_2}.

Pooling continues until rates never decrease. ``predict`` linearly
interpolates between block means and uses the closest endpoint outside
their range. Probabilities must be in the interval from zero to one.

.. code-block:: pycon

    >>> from astropop.astrometry.association import MatchCalibration

    >>> # Two middle bins have success rates 1 and 0, in that order.
    >>> score = [.1, .35, .65, .9]
    >>> correct = [0, 1, 0, 1]
    >>> curve = MatchCalibration.fit(score, correct, bins=4)
    >>> print(curve.rates.tolist())
    [0.0, 0.5, 1.0]

    >>> # Evaluate scores on a different sample after fitting the curve.
    >>> print(curve.predict([.3, .5, .7]).round(2).tolist())
    [0.25, 0.5, 0.75]

Four labels illustrate the pooling rule. For science data, collect enough
verified matches to populate the score range and measure reliability on
another sample of similar depth and crowding. The curve changes the
reported confidence. It cannot recover candidates excluded by the
original search radius.

.. plot::
    :include-source: false
    :alt: Success rates in adjacent score bins decrease and the calibrated curve pools those bins.
    :caption: Two neighboring bins with equally many labels contribute one point at their average success rate.

    import matplotlib.pyplot as plt
    import numpy as np
    from astropop.astrometry.association import MatchCalibration

    x = np.arange(.1, 1., .2)
    hits = np.array([1, 5, 3, 7, 9])
    labels = (np.arange(10) < hits[:, None]).ravel().astype(int)
    model = MatchCalibration.fit(np.repeat(x, 10), labels, bins=5)
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(5.2, 3.5), layout='constrained')
    ax.plot([0, 1], [0, 1], ':', color='0.5', label='Perfect calibration')
    ax.scatter(x, hits/10, label='Measured rate')
    ax.plot(grid, model.predict(grid), color='C1', label='Calibrated rate')
    ax.scatter(model.scores, model.rates, facecolors='none', edgecolors='C1', s=90)
    ax.set(xlabel='Input probability', ylabel='Fraction correct', xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)

References
----------

.. [1] Wilson & Naylor (2018), `Improving catalogue matching with photometry <https://arxiv.org/abs/1710.04896>`_.
.. [2] Sutherland & Saunders (1992), On the likelihood ratio for source identification, :doi:`10.1093/mnras/259.3.413`.
.. [3] Zadrozny & Elkan (2002), Transforming classifier scores into accurate multiclass probability estimates, :doi:`10.1145/775047.775151`.

Reference/API
-------------

.. automodapi:: astropop.astrometry.identification
    :no-inheritance-diagram:
    :headings: ^~

.. automodapi:: astropop.astrometry.association
    :no-inheritance-diagram:
    :headings: ^~

.. currentmodule:: None
