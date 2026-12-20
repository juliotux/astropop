Estimating field-star magnitude density
=======================================

A chance alignment with a star of magnitude 18 is more likely in a field
full of faint stars than in a shallow survey. The likelihood ratio in
:doc:`identification` uses the distribution of unrelated sources to account
for this difference [1]_. Use ``local_magnitude_pdf`` to estimate that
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

    >>> from astropop.astrometry import local_magnitude_pdf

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
    from astropop.astrometry import local_magnitude_pdf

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

.. [1] Wilson & Naylor (2018), `Improving catalogue matching with photometry <https://arxiv.org/abs/1710.04896>`_.
