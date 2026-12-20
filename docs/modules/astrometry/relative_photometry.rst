Photometric offsets from overlapping exposures
==============================================

A change in transparency shifts the instrumental magnitudes of the whole
field. With ``solve_photometry=True``, ``LogPolarSolver`` uses the stars
shared between exposures to estimate this shift. A catalog magnitude
anchors the absolute scale. The principle is the same as in overlapping
survey calibrations [1]_. Here each frame has one additive offset.

Let :math:`m_{fi}` be the instrumental magnitude of star :math:`i` in
frame :math:`f`, and :math:`Z_f` its frame offset. A known standard with
magnitude :math:`M_i` gives the first equation. A repeated measurement
in frame :math:`g` gives the second.

.. math::

    Z_f = M_i-m_{fi},\qquad Z_f-Z_g=m_{gi}-m_{fi}.

The solver rejects discrepant differences within each set of ties and
weights the retained equations by inverse variance. Without any catalog
magnitudes in a connected group, the equations constrain only differences.
The solver then fixes the first frame's offset in that group to zero.
Frames with no usable photometric constraints have a NaN offset.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import LogPolarFrameInput, LogPolarSolver
    >>> from astropop.astrometry import PreparedCatalog, TemplateWCSSolver

    >>> shape = (512, 512)
    >>> xy = np.random.default_rng(8).uniform(25, 480, (20, 2))
    >>> w = TemplateWCSSolver.wcs_from_hint((10., 22.), shape, .8)
    >>> mag = np.linspace(12., 16., len(xy))
    >>> ref = PreparedCatalog(*w.all_pix2world(xy, 0).T, magnitudes=mag)

    >>> # The second exposure measures the same stars 0.3 mag fainter.
    >>> first = LogPolarFrameInput(xy, shape, initial_wcs=w, mags=mag-24.)
    >>> second = LogPolarFrameInput(xy+[4, -3], shape, mags=mag-23.7)
    >>> rows = np.arange(len(xy))
    >>> pairs = {1: np.column_stack((rows, rows))}

    >>> # Only the first exposure has direct catalog constraints.
    >>> solver = LogPolarSolver(reference=ref, distort_order=1, solve_photometry=True)
    >>> fit = solver.solve_overlaps([first, second], pairs=pairs, anchor_only=True)
    >>> print(fit.zp_offsets.round(2).tolist())
    [24.0, 23.7]

Add the offset to each instrumental magnitude. The second exposure needs
a smaller correction because its measured magnitudes are larger. Supply
``mag_err`` for individual errors and exclude variable stars or saturated
detections. For a color term or a full uncertainty model, use
:doc:`photometric_calibration`.

.. plot::
    :include-source: false
    :alt: Two sets of measured magnitudes differ by 0.3 mag before correction and agree after the frame offsets are added.
    :caption: A common change in transparency appears as a shift between exposures. Subtracting the fitted frame difference removes it while leaving measurement noise.

    import matplotlib.pyplot as plt
    import numpy as np
    from astropop.astrometry import LogPolarFrameInput, LogPolarSolver
    from astropop.astrometry import PreparedCatalog, TemplateWCSSolver

    rng = np.random.default_rng(8)
    shape = (512, 512)
    xy = rng.uniform(25, 480, (40, 2))
    w = TemplateWCSSolver.wcs_from_hint((10., 22.), shape, .8)
    mag = np.linspace(12., 16., len(xy))
    ref = PreparedCatalog(*w.all_pix2world(xy, 0).T, magnitudes=mag)
    m1, m2 = mag - np.array([[24.], [23.7]]) + rng.normal(0, .02, (2, len(xy)))
    frames = [LogPolarFrameInput(xy, shape, initial_wcs=w, mags=m1),
              LogPolarFrameInput(xy+[4, -3], shape, mags=m2)]
    rows = np.arange(len(xy))
    solver = LogPolarSolver(reference=ref, distort_order=1)
    fit = solver.solve_overlaps(frames, pairs={1: np.column_stack((rows, rows))})
    z1, z2 = fit.zp_offsets
    fig, ax = plt.subplots(figsize=(6.5, 3.2), layout='constrained')
    ax.axhline(0, color='0.5', ls=':')
    ax.scatter(mag, m2-m1, label='Measured', s=20)
    ax.scatter(mag, (m2+z2)-(m1+z1), label='Corrected', s=20)
    ax.set(xlabel='Catalog magnitude', ylabel='Second − first (mag)')
    ax.legend(loc='center right')

.. [1] Padmanabhan et al. (2008), An improved photometric calibration of the Sloan Digital Sky Survey imaging data, :doi:`10.1086/524677`.
