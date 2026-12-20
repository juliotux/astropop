Calibrating identification probabilities
========================================

Suppose a matcher assigns a probability of 0.9 to a group of detections.
Among a large independent sample with known identities, roughly nine out of
ten such matches should be correct. If the observed fraction is smaller,
the model may underestimate crowding or measurement errors.

``MatchCalibration.fit`` learns a monotone map from scores to observed
success rates using the pooling step of isotonic regression [1]_. Divide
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

    >>> from astropop.astrometry import MatchCalibration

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
    from astropop.astrometry import MatchCalibration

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

.. [1] Zadrozny & Elkan (2002), Transforming classifier scores into accurate multiclass probability estimates, :doi:`10.1145/775047.775151`.
