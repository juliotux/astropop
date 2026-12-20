Plate order and propagated errors
=================================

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
[1]_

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

.. [1] Hogg, Bovy & Lang (2010), `Fitting a model to data <https://arxiv.org/abs/1008.4686>`_.
