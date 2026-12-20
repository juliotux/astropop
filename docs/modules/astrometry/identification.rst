Allowing for missing counterparts
=================================

``identify_catalog_sources`` asks whether a detection has a convincing
counterpart at all. Supply both magnitude errors, per-coordinate positional
errors and a compatible passband. The ``identify_sources_catalog`` adapter
accepts a ``QFloat`` and handles catalog epochs. Rows without usable
measurements remain unmatched.

For candidate :math:`j`, use a positional Gaussian per unit area
:math:`g_p` and magnitude density :math:`g_m`. With background density
:math:`\rho`, field magnitude distribution :math:`b` and prior counterpart
probability :math:`Q`, likelihood-ratio matching [1]_ gives

.. math::

    L_j=\frac{g_p(r_j)g_m(\Delta m_j)}{\rho b(M_j)},\qquad
    P_j=\frac{Q L_j}{1-Q+Q\sum_k L_k}.

The remaining probability belongs to the no-counterpart case. Astropop
also tests competition in the reverse direction before the disjoint
assignment. This second test is a selection rule. The two scores are
conditional on the chosen noise and field models.

.. code-block:: pycon

    >>> from astropop.astrometry import identify_catalog_sources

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
:doc:`magnitude_density` to model a nonuniform field population and
:doc:`match_calibration` to compare predicted probabilities with actual
identification rates.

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

.. [1] Sutherland & Saunders (1992), On the likelihood ratio for source identification, :doi:`10.1093/mnras/259.3.413`.
