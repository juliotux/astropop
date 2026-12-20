Sequential plate verification
=============================

``BayesianVerifier.score`` compares projected references and detections in the
same pixel system. Order detections from bright to faint. A uniform background
with :math:`N` references in :math:`A` square pixels competes with an
isotropic Gaussian of width :math:`\sigma` pixels and a distractor fraction
:math:`f`. For an unclaimed nearest neighbor inside the search gate, the
implementation adds the natural logarithm of

.. math::

    B_i = f + \frac{(1-f) A}{2\pi\sigma^2 N}
                \exp[-r_i^2/(2\sigma^2)].

A missing or previously claimed neighbor contributes :math:`\ln f`. The
reported ``log_odds`` is the largest cumulative sum over prefixes [1]_. The
``VerificationResult`` contains the matched indices and counts for the full
pass. Many spurious faint detections can therefore lower the final sum without
erasing the peak.

.. code-block:: pycon

    >>> from astropop.astrometry import BayesianVerifier
    >>> xy = [[12, 25], [35, 41], [57, 65], [76, 85]]
    >>> # A second detection near the first star cannot claim it again.
    >>> score = BayesianVerifier().score(xy, xy + [[12.2, 25.1]], 10000)
    >>> print(score.n_matched, score.n_conflict)
    4 1

A high score depends on the assumed source density and centroid precision.
Check a separate set of stars with :doc:`validation`.

.. plot::
    :include-source: false
    :alt: Cumulative log evidence rises for four coincident sources and falls for unmatched detections.
    :caption: The strongest prefix occurs before faint distractors accumulate.

    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6, 3), layout='constrained')
    r = np.array([.2, .6, .3, .4, np.inf, np.inf, np.inf, np.inf])
    score = np.cumsum(np.log(.25 + .75*1e4/(2*np.pi*1.5**2*4)*np.exp(-.5*(r/1.5)**2)))
    ax.plot(np.arange(1, 9), score, 'o-')
    ax.axhline(score.max(), color='C1', ls='--', label='Peak score')
    ax.set(xlabel='Detections processed', ylabel='Cumulative log evidence')
    ax.legend()

.. [1] Lang et al. (2010), Astrometry.net, :doi:`10.1088/0004-6256/139/5/1782`.
