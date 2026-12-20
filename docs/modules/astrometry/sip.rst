SIP distortion and refinement
=============================

Simple Imaging Polynomial (SIP) [1]_ describes detector distortion before
the linear CD matrix. With detector offsets :math:`u,v` from the reference
pixel, the forward model corrects them to :math:`u+A(u,v), v+B(u,v)`.
For degree :math:`d` the first correction is

.. math::

    A(u,v)=\sum_{2\le i+j\le d} A_{ij} u^i v^j.

``fit_sip_distortion`` absorbs constant and linear changes into the plate.
It estimates the nonlinear terms from matched positions and fits inverse
AP and BP coefficients on a grid. Pass the real ``image_shape`` so the
grid spans the full chip. For an existing plate, ``tweak_wcs`` alternates
source matching and refitting.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import TemplateWCSSolver, fit_sip_distortion, radec_to_xyz
    >>> shape = (512, 512)
    >>> w = TemplateWCSSolver.wcs_from_hint((10., 22.), shape, .8)
    >>> xy = np.random.default_rng(8).uniform(25, 480, (40, 2))

    >>> # The measured x positions include a small quadratic displacement.
    >>> xyz = radec_to_xyz(*w.all_pix2world(xy, 0).T)
    >>> measured = xy.copy()
    >>> measured[:, 0] += 1.e-5 * (xy[:, 0] - 255.5)**2
    >>> corrected = fit_sip_distortion(w, measured, xyz, order=2, image_shape=shape)
    >>> print(corrected.sip.a_order)
    2

A higher degree needs standards near the boundaries as well as in the
center. Compare residuals on independent stars and inspect corner vectors.
Write distortion terms with ``corrected.to_header(relax=True)``.

.. plot::
    :include-source: false
    :alt: A field of quadratic correction vectors with short arrows near the origin and long arrows at the corners.
    :caption: An illustrative second-degree SIP field. Arrows are enlarged for visibility and colors show the true correction length.

    import matplotlib.pyplot as plt
    import numpy as np

    x, y = np.meshgrid(np.linspace(-500, 500, 11), np.linspace(-500, 500, 11))
    dx, dy = 2e-6*(x*x-y*y), 4e-6*x*y
    fig, ax = plt.subplots(figsize=(5.5, 4), layout='constrained')
    q = ax.quiver(x, y, dx, dy, np.hypot(dx, dy), angles='xy', scale_units='xy', scale=.012)
    fig.colorbar(q, ax=ax, label='Correction (px)')
    ax.set(aspect='equal', xlabel='u (px)', ylabel='v (px)', xlim=(-600, 600), ylim=(-600, 600))

.. [1] Shupe et al. (2005), The SIP Convention, :bibcode:`2005ASPC..347..491S`.
