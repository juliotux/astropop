Tangent-plane fitting
=====================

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

    >>> from astropop.astrometry import project_radec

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
    >>> from astropop.astrometry import fit_tan_wcs, radec_to_xyz, compute_wcs_residuals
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

.. [1] Calabretta & Greisen (2002), Representations of celestial coordinates in FITS, :doi:`10.1051/0004-6361:20021327`.
