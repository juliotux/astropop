From point pairs to a transform
===============================

Use ``find_transform`` or ``register_sources`` when the positions in two
pixel lists have no common identifiers. The mapping runs from the first list
to the second. ``method='auto'`` tries quads, triangles and finally a
translation peak. Choose ``quadhash`` for distinctive local patterns,
``logpolar`` for a rotated field with many stars or ``fft`` when most
of the displacement is a common offset.

After pairing, the model minimizes the squared distances
:math:`\sum_i\|M p_i+t-q_i\|^2` [1]_. For ``translation``,
:math:`M=I` and :math:`t` is the mean displacement. For ``similarity``,
:math:`M=sR` combines one scale with an orthogonal matrix. An ``affine``
fit allows independent scale and shear. For known corresponding rows
call ``fit_similarity`` or ``fit_affine`` directly.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import fit_similarity
    >>> p = np.array([[2., 3.], [12., 1.], [8., 10.]])
    >>> # These three pairs already share an ordering.
    >>> model = fit_similarity(p, p + [4, -1])
    >>> print(model.apply([[6., 8.]]).round(2).tolist())
    [[10.0, 7.0]]

``Transform2D.apply`` acts on positions. The independent array utility
``astropop.astrometry.register_image`` takes the forward transformation and
samples through its inverse. Use ``return_footprint=True`` to distinguish
uncovered output pixels. See :doc:`../image/register` for the existing
``FrameData`` registration interface.

.. plot::
    :include-source: false
    :alt: Three copies of the same four stars transformed by an offset, a similarity and an affine model.
    :caption: Shear changes the angles between pairs of stars. A similarity preserves those angles.

    import matplotlib.pyplot as plt
    import numpy as np

    p = np.array([[0, 0], [1, 0], [1, .7], [0, .7], [0, 0]])
    fig, axes = plt.subplots(1, 3, figsize=(8, 3), layout='constrained')
    for ax, name, mat in zip(axes, ['Translation', 'Similarity', 'Affine'],
                             [np.eye(2), [[.8, -.4], [.4, .8]], [[1, .5], [0, .75]]]):
        ax.plot(*p.T, ':o', color='0.65')
        ax.plot(*(p @ np.transpose(mat) + [.28, .2]).T, '-o')
        ax.set(xlim=(-.15, 1.8), ylim=(-.1, 1.3), title=name, aspect='equal')

.. [1] Umeyama (1991), Least-squares estimation of transformation parameters between two point patterns, :doi:`10.1109/34.88573`.
