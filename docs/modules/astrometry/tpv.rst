TPV distortion and conversion
=============================

TPV applies polynomial corrections to intermediate tangent coordinates
in **degrees** [1]_. SIP applies them to detector offsets in **pixels**.
Writing :math:`M` for CD and :math:`p` for the pixel offset, equivalent
solutions must satisfy

.. math::

    T(Mp)\simeq M[p+(A(p),B(p))^T].

``sip_to_tpv`` samples 25 positions per axis and fits polynomial terms
through degree four. The second TPV axis reverses the monomial ordering.
Radial terms such as :math:`r^3` are absent from the polynomial export.
``tpv_to_sip`` samples the TPV mapping and fits a new TAN and SIP model.
For high-order input specify an approximation order and inspect the error
between sample points.

.. code-block:: pycon

    >>> from astropop.astrometry import TemplateWCSSolver, sip_to_tpv, tpv_to_sip
    >>> shape = (512, 512)
    >>> w = TemplateWCSSolver.wcs_from_hint((10., 22.), shape, .8)

    >>> # Compare the round trip near a corner, away from the tangent point.
    >>> pv = sip_to_tpv(w, shape, order=2)
    >>> restored = tpv_to_sip(pv, shape, order=2)
    >>> sky = w.all_pix2world([[14., 10.]], 0)
    >>> print(restored.all_world2pix(sky, 0).round(2).tolist())
    [[14.0, 10.0]]

.. plot::
    :include-source: false
    :alt: Polynomial displacement with one curve in pixels and its equivalent in angular units.
    :caption: An axis-aligned detector at 0.5 arcsec per pixel. The same quadratic displacement has different coefficients in TPV and SIP.

    import matplotlib.pyplot as plt
    import numpy as np

    u = np.linspace(-500, 500, 120)
    fig, ax = plt.subplots(figsize=(6.5, 3), layout='constrained')
    ax.plot(u, 4e-6*u**2)
    ax.set(xlabel='Detector offset (px)', ylabel='SIP shift (px)')
    ax.secondary_yaxis('right', functions=(lambda x: x*.5, lambda x: 2*x)).set_ylabel('Sky shift (arcsec)')

.. [1] FITS Registry, `TPV World Coordinate System convention <https://fits.gsfc.nasa.gov/registry/tpvwcs/tpv.html>`_.
