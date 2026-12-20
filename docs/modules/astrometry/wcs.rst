WCS fitting, distortion and validation
======================================

Start with a tangent plane (TAN) fitted to matched stars. Plot the
residuals across the detector before adding distortion terms. A systematic
pattern can justify a SIP or TPV model. Check the final mapping on stars
that did not contribute to the fit.

.. contents:: On this page
    :local:
    :depth: 1

.. _astrometry-tan:

Tangent-plane fitting
---------------------

Right ascension and declination cannot be treated as a flat detector grid.
For a source direction :math:`s` and a tangent point :math:`c`,
choose orthonormal west and north vectors :math:`w,n` perpendicular
to :math:`c`. The gnomonic or TAN projection [1]_ is

.. math::

    (\xi,\eta)=\frac{(s\cdot w,s\cdot n)}{s\cdot c}.

The ratio gives standard coordinates in radians near the origin. A direction
on the tangent horizon makes the denominator zero. Use a local tangent
point near the center of the field. ``radec_to_xyz`` and ``xyz_to_radec``
convert between degree coordinates and Cartesian unit vectors.
``tangent_basis`` provides the local axes and ``gnomonic_project`` and
``gnomonic_deproject`` map directions between the sphere and the plane.

The first output of ``project_radec`` increases toward **west**. A star
just east of the tangent point has a negative first coordinate. The helper
takes degrees and returns arcseconds by default. Choose ``unit='rad'``,
``'deg'`` or ``'arcmin'`` for radians, degrees or arcminutes.

.. code-block:: pycon

    >>> from astropop.astrometry.core import project_radec

    >>> # At the equator, increasing RA by 0.01 degree moves 36 arcsec east.
    >>> offset = project_radec([.01], [0.], 0., 0.)
    >>> print(offset.round(2).tolist())
    [[-36.0, 0.0]]

The FITS plate fit reverses the horizontal component to obtain east and
north intermediate coordinates. The CD matrix also includes the camera
orientation. The sign of a detector displacement therefore depends on
the fitted plate.

``fit_tan_wcs`` starts with *identified pairs*. It fits the linear CD
matrix in degrees per pixel, updates the tangent point and repeats the
projection. ``allow_shear=False`` constrains the linear part to a uniform
scale and orthogonal axes. Supply ``crpix0`` in zero-based pixels.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry.core import compute_wcs_residuals, fit_tan_wcs, radec_to_xyz
    >>> xy = np.array([[0., 0.], [100., 0.], [0., 100.], [100., 100.]])
    >>> xyz = radec_to_xyz([.01, 359.99, .01, 359.99], [-.01, -.01, .01, .01])

    >>> # Centering on the unit sphere handles the RA boundary.
    >>> wcs = fit_tan_wcs(xy, xyz, crpix0=(50., 50.))
    >>> pixels, arcsec, residuals = compute_wcs_residuals(wcs, xy, xyz)
    >>> print(f'{pixels:.3f} px')
    0.000 px

``compute_wcs_residuals`` measures both the inverse projection in pixels
and forward great-circle separation in arcseconds. A trend with field
radius may indicate missing distortion terms.

.. plot::
    :include-source: false
    :alt: Difference between angular distance and its gnomonic radius grows away from the tangent point.
    :caption: The TAN radius is the tangent of the angular separation. Even a perfect camera needs a spherical projection.

    import matplotlib.pyplot as plt
    import numpy as np

    theta = np.linspace(0, 4)
    r = np.deg2rad(theta)
    fig, ax = plt.subplots(figsize=(6, 3), layout='constrained')
    ax.plot(theta, 3600*np.rad2deg(np.tan(r)-r))
    ax.set(xlabel='Distance from tangent point (deg)', ylabel='Excess radius (arcsec)')

.. _astrometry-sip:

SIP distortion and refinement
-----------------------------

Simple Imaging Polynomial (SIP) [2]_ describes detector distortion before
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
    >>> from astropop.astrometry import TemplateWCSSolver
    >>> from astropop.astrometry.core import fit_sip_distortion, radec_to_xyz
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

.. _astrometry-tpv:

TPV distortion and conversion
-----------------------------

TPV applies polynomial corrections to intermediate tangent coordinates
in **degrees** [3]_. SIP applies them to detector offsets in **pixels**.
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

    >>> from astropop.astrometry import TemplateWCSSolver
    >>> from astropop.astrometry.core import sip_to_tpv, tpv_to_sip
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

.. _astrometry-plate-errors:

Plate order and propagated errors
---------------------------------

With ``auto_order=True``, ``LogPolarSolver`` compares candidate orders on
the same external reference ties. A two-dimensional polynomial of total
degree :math:`d` has :math:`p=(d+1)(d+2)/2` terms per axis. The order
selection requires at least :math:`2p` usable stars per tested frame and
a full-rank design. The score adds a :math:`2p\log(2n)` parameter penalty
for :math:`n` two-coordinate observations to an error-weighted fit with a
variance floor. More terms can fit centroid noise, especially at the edge.

Set ``estimate_uncertainty=True`` for conditional coefficient covariances.
For weighted design :math:`A`, local derivative :math:`J` with respect
to coefficients, and centroid derivative :math:`D`, linear propagation gives
[4]_

.. math::

    C_\beta=(A^T A)^{-1},\qquad
    C_\mathrm{sky}=J C_\beta J^T + D C_\mathrm{pix} D^T.

The solver takes the relevant block from the linked fit. A rank failure
or a design beyond the covariance size limits leaves
``parameter_covariance`` unavailable. The error model conditions on the
chosen correspondences and polynomial degree.

.. code-block:: pycon

    >>> import numpy as np
    >>> # A one-axis centroid uncertainty of 0.12 pixels at 0.45 arcsec/pixel.
    >>> print(round(.12 * .45, 3))
    0.054

On a fitted frame, ``pixel_to_world_with_errors(x, y, x_err, y_err)`` returns
RA and Dec in degrees plus the local east/north covariance in square
arcseconds. Take the square root of the diagonal to obtain standard errors.

.. autoclass:: astropop.astrometry.logpolar.uncertainty.PlateErrors

.. plot::
    :include-source: false
    :alt: Predicted linear-fit error across a detector for centrally concentrated and distributed standards.
    :caption: A one-dimensional slice illustrates how extrapolation increases uncertainty away from the standards.

    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6.5, 3), layout='constrained')
    x = np.linspace(-1, 1, 150)
    for span, name in [(.3, 'Central standards'), (1, 'Distributed standards')]:
        ref = np.linspace(-span, span, 10)
        sigma = .1*np.sqrt(1/len(ref) + x**2/np.sum(ref**2))
        ax.plot(x, sigma, label=name)
    ax.set(xlabel='Normalized detector position', ylabel='Plate error (arcsec)')
    ax.legend()

.. _astrometry-validation:

Checking an independent sky solution
------------------------------------

Reserve detections and references before fitting. ``validate_wcs`` projects
the check detections, finds unique neighbors inside ``radius_arcsec`` and
returns a ``SkyValidation``. Inspect ``passed``, ``reason``, ``coverage``
and ``rms_arcsec``. A small group on one line constrains a much smaller
part of a plate than a dispersed group.

For local surface density :math:`\rho_i` in stars per square arcsecond,
an unrelated position has probability :math:`1-e^{-\pi r^2\rho_i}` of a
neighbor within :math:`r` arcseconds in a Poisson field. Sum these
probabilities to obtain :math:`\mu`. For :math:`k>\mu` coincidences the
implementation uses a Chernoff bound [5]_ expressed in decimal orders,

.. math::

    S=\frac{k\ln(k/\mu)-k+\mu}{\ln 10}.

The score is zero for :math:`k\le\mu`. Its interpretation assumes
independent trials. Reusing fit stars or trying many hypotheses on the check
set invalidates that interpretation. The check also rejects a singular or
folded projection at the center and corners.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import TemplateWCSSolver
    >>> from astropop.astrometry.logpolar import PreparedCatalog, validate_wcs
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

References
----------

.. [1] Calabretta & Greisen (2002), Representations of celestial coordinates in FITS, :doi:`10.1051/0004-6361:20021327`.
.. [2] Shupe et al. (2005), The SIP Convention, :bibcode:`2005ASPC..347..491S`.
.. [3] FITS Registry, `TPV World Coordinate System convention <https://fits.gsfc.nasa.gov/registry/tpvwcs/tpv.html>`_.
.. [4] Hogg, Bovy & Lang (2010), `Fitting a model to data <https://arxiv.org/abs/1008.4686>`_.
.. [5] Chernoff (1952), A measure of asymptotic efficiency for tests of a hypothesis based on the sum of observations, :doi:`10.1214/aoms/1177729330`.

Reference/API
-------------

.. automodapi:: astropop.astrometry.core
    :no-inheritance-diagram:
    :headings: ^~

.. currentmodule:: None
