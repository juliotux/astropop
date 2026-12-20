QuadHash pattern matching
=========================

``QuadHashMatcher`` looks for the same group of stars in two unordered
centroid lists. The longest separation defines a backbone from A to B. For a
star at complex position :math:`z=x+iy` the normalized position is

.. math::

    u+iv = (1+i)\frac{z-z_A}{z_B-z_A}.

A and B now lie at (0, 0) and (1, 1). Translation cancels in the differences.
A common rotation and scale cancel in the quotient. Two interior points give
a four-dimensional code. The ordering and backbone direction are chosen so
:math:`u_C\le u_D` and :math:`u_C+u_D\le1` [1]_. With ``dimquads=3``,
one interior point gives a less distinctive two-dimensional triangle code.

.. code-block:: pycon

    >>> from astropop.astrometry import compute_quad_code
    >>> # A four-pixel horizontal backbone maps to the unit diagonal.
    >>> code, swapped = compute_quad_code([0, 0], [4, 0], [[1, 0], [2, 1]])
    >>> print(code.tolist())
    [0.25, 0.25, 0.25, 0.75]

``extract_quads`` builds patterns from the leading detections. ``code_tol``
controls the search radius in normalized code space. ``pixel_tol`` controls
the subsequent test against other centroids in the destination image. Use
``allow_reflection=True`` when the optical path can reverse parity. If you
already have a table of codes, ``flip_quad_codes`` reflects each code and
restores canonical ordering. Its second return value marks the rows where A
and B exchanged places.

For a well populated field set ``min_matches`` above the pattern size so
unrelated fields cannot pass on a seed alone.

.. plot::
    :include-source: false
    :alt: Two labeled versions of a four-star pattern with the backbone highlighted.
    :caption: The detector positions change under a similarity transform. Their normalized coordinates coincide.

    import matplotlib.pyplot as plt
    import numpy as np

    from astropop.astrometry import compute_quad_code

    p = np.array([[1, 2], [7, 4], [3, 3], [4, 5]])
    uv, swapped = compute_quad_code(*p[:2], p[2:], canonicalize=False)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout='constrained')
    for ax, pts, label in zip(axes, [p, np.vstack(([0, 0], [1, 1], uv.reshape(2, 2)))],
                              ['Detector (pixels)', 'Normalized code']):
        ax.plot(*pts[:2].T, '--', color='0.5')
        ax.scatter(*pts.T, s=60, c=['C1', 'C1', 'C0', 'C0'])
        for point, name in zip(pts, 'ABCD'):
            ax.annotate(name, point, xytext=(6, 4), textcoords='offset points')
        ax.set_aspect('equal')
        ax.margins(.18)
        ax.set_title(label)

.. [1] Lang et al. (2010), Astrometry.net, :doi:`10.1088/0004-6256/139/5/1782`.
