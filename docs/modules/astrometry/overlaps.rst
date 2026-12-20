Transferring an anchor plate
============================

Use ``LogPolarSolver.solve_overlaps`` when one exposure already has a
trusted WCS. The ``anchor`` is its zero-based frame index. Pass a sequence
of ``LogPolarFrameInput`` records and give the anchor its ``initial_wcs``.
Each other frame must have ties to the anchor. For sparse fields pass
``pairs`` explicitly. Each row contains the new frame's detection index
followed by the corresponding anchor index.

For links :math:`(i,j)` the initial plate solves
:math:`P_f(x_i)\simeq W_a(x_j)`. Projecting these sky predictions back
onto the anchor gives a direct check on a proposed link,

.. math::

    r_{ij}=\| W_a^{-1}(P_f(x_i))-x_j\|.

The initial fit rejects inconsistent parity, scale and excessive residuals.
The :doc:`logpolar_solver` then refines the linked plates [1]_.
``anchor_only=True`` limits external ties to the anchor. Set it to
``False`` to let other frames contribute their own catalog constraints.
All exposures still need sufficient geometrical support.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import LogPolarFrameInput, LogPolarSolver
    >>> from astropop.astrometry import PreparedCatalog, TemplateWCSSolver
    >>> xy = np.random.default_rng(8).uniform(25, 480, (20, 2))
    >>> shape = (512, 512)
    >>> wcs = TemplateWCSSolver.wcs_from_hint((10., 22.), shape, .8)

    >>> # Link corresponding rows only where identities are already known.
    >>> frames = [LogPolarFrameInput(xy, shape, initial_wcs=wcs),
    ...           LogPolarFrameInput(xy + [4, -3], shape)]
    >>> pairs = {1: np.column_stack((np.arange(20), np.arange(20)))}

    >>> # Simulate a sky catalog for the anchor and transfer its solution.
    >>> ref = PreparedCatalog(*wcs.all_pix2world(xy, 0).T)
    >>> solver = LogPolarSolver(reference=ref, distort_order=1)
    >>> plate = solver.solve_overlaps(frames, pairs=pairs).frames[1]
    >>> print(plate.seed_frame, plate.n_internal, plate.n_external)
    0 20 0

Frame 1 inherits its pointing from frame 0 through 20 common detections.
It has no direct ties to the catalog.

Never use the linked stars as an independent check. Errors in the anchor
can propagate to every frame that depends on it.

.. plot::
    :include-source: false
    :alt: Links between corresponding star detections on two exposures, with one unmatched detection.
    :caption: Only shared stars constrain a transfer. An unmatched detection remains available for later identification.

    import matplotlib.pyplot as plt
    import numpy as np

    from matplotlib.patches import ConnectionPatch

    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3), layout='constrained')
    p = np.array([[8, 12], [32, 55], [28, 23], [17, 44]])
    for ax, pts, name in [(a, p, 'Anchor'), (b, p+[4, -3], 'Next exposure')]:
        ax.scatter(*pts.T, s=50)
        ax.set(xlim=(0, 60), ylim=(0, 60), aspect='equal', title=name, xlabel='x (px)')
    a.set_ylabel('y (px)')
    b.scatter(49, 30, marker='+', color='C1', s=100)
    for x in p:
        fig.add_artist(ConnectionPatch(x, x+[4, -3], 'data', 'data', axesA=a, axesB=b,
                                       color='C0', alpha=.45, ls='--'))

.. [1] Bertin (2006), Automatic Astrometric and Photometric Calibration with SCAMP, :bibcode:`2006ASPC..351..112B`.
