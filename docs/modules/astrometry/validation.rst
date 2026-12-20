Checking an independent sky solution
====================================

Reserve detections and references before fitting. ``validate_wcs`` projects
the check detections, finds unique neighbors inside ``radius_arcsec`` and
returns a ``SkyValidation``. Inspect ``passed``, ``reason``, ``coverage``
and ``rms_arcsec``. A small group on one line constrains a much smaller
part of a plate than a dispersed group.

For local surface density :math:`\rho_i` in stars per square arcsecond,
an unrelated position has probability :math:`1-e^{-\pi r^2\rho_i}` of a
neighbor within :math:`r` arcseconds in a Poisson field. Sum these
probabilities to obtain :math:`\mu`. For :math:`k>\mu` coincidences the
implementation uses a Chernoff bound [1]_ expressed in decimal orders,

.. math::

    S=\frac{k\ln(k/\mu)-k+\mu}{\ln 10}.

The score is zero for :math:`k\le\mu`. Its interpretation assumes
independent trials. Reusing fit stars or trying many hypotheses on the check
set invalidates that interpretation. The check also rejects a singular or
folded projection at the center and corners.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import PreparedCatalog, TemplateWCSSolver, validate_wcs
    >>> shape = (512, 512)
    >>> w = TemplateWCSSolver.wcs_from_hint((10., 22.), shape, .8)

    >>> # Sample widely separated positions on the known plate.
    >>> check = np.random.default_rng(8).uniform(25, 480, (20, 2))
    >>> sky = PreparedCatalog(*w.all_pix2world(check, 0).T)
    >>> print(validate_wcs(w, check, shape, sky).n_matches)
    20

.. plot::
    :include-source: false
    :alt: Chance of an unrelated neighbor versus search radius for three stellar densities.
    :caption: Doubling the radius quadruples the area searched. A generous radius makes chance associations common in crowded regions.

    import matplotlib.pyplot as plt
    import numpy as np

    r = np.linspace(0, 4, 160)
    fig, ax = plt.subplots(figsize=(6, 3), layout='constrained')
    for rho in [.001, .01, .1]:
        ax.plot(r, -np.expm1(-np.pi*r*r*rho), label=f'{rho:g} stars/arcsec²')
    ax.legend()
    ax.set(xlabel='Radius (arcsec)', ylabel='Chance of a neighbor', ylim=(0, 1))

.. [1] Chernoff (1952), A measure of asymptotic efficiency for tests of a hypothesis based on the sum of observations, :doi:`10.1214/aoms/1177729330`.
