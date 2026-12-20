Solving with a template WCS
===========================

Use ``TemplateWCSSolver`` when a previous exposure supplies a plausible
plate. It projects each reference position :math:`s_j` through the inverse
template, :math:`q_j=W_0^{-1}(s_j)`. Only positions near the detector enter
the :doc:`pair_histogram` search. The initial translation puts the two
patterns close enough for a similarity fit [1]_.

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

The solver fits a new :doc:`tan` plate to the paired centroids and checks it
against projected stars. For degree :math:`d` it requires at least
:math:`(d+1)(d+2)/2+4` matches before fitting SIP. ``margin_frac`` sets
the search margin as a fraction of each detector dimension. A large rotation
can spread the translation peak over many bins. Use :doc:`logpolar_solver`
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

.. [1] Bertin (2006), Automatic Astrometric and Photometric Calibration with SCAMP, :bibcode:`2006ASPC..351..112B`.
