Solving a field with QuadHash
=============================

``QuadHashSolver`` compares detector patterns to :doc:`indexes` [1]_.
A nearby :doc:`quadhash` code proposes a correspondence. For angular
backbone length :math:`\alpha` radians and pixel length :math:`d`,
the candidate scale in arcsec per pixel is approximately

.. math::

    s = \frac{180\times3600}{\pi}\frac{\alpha}{d}.

A supplied ``scale_hint_arcsec`` interval can reject implausible candidates
before a trial :doc:`tan` fit. ``parity='both'`` tries the normal and
reflected code searches. Use ``normal`` or ``flipped`` to restrict that
search only when the handedness is known. The :doc:`verification` step
tests predictions for the rest of the field. Accepted plates are refined
using the matched stars and, optionally, :doc:`sip`.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import QuadHashSolver, TemplateWCSSolver, build_index

    >>> # Simulate catalog positions for a 1 arcsec per pixel detector.
    >>> shape = (1024, 1024)
    >>> xy = np.random.default_rng(52).uniform(50, 974, (35, 2))
    >>> plate = TemplateWCSSolver.wcs_from_hint((120., -30.), shape, 1.)
    >>> ra, dec = plate.all_pix2world(xy, 0).T
    >>> index = build_index(ra, dec, 1., 15.)

    >>> # Only centroids and detector dimensions go into the blind search.
    >>> result = QuadHashSolver([index]).solve_field(xy, shape, sip_order=None)
    >>> print(result.n_matched, round(float(result.pixel_scale_arcsec), 2))
    35 1.0

For precomputed files use ``from_paths`` or ``from_directory``. With a
known pointing, ``from_catalog`` can build a regional index. Send fluxes
with the centroids to prioritize bright detections. Limit the search with
``depths`` and ``timeout_s``. If it fails, check the index footprint and
scale bounds before loosening the acceptance threshold. To test an existing
plate directly, call ``check_wcs``.

.. plot::
    :include-source: false
    :alt: Trial scales versus angular separations with points outside the allowed range shaded grey.
    :caption: A narrow scale hint discards candidate pairs before a full projection. The dots illustrate three candidate backbone lengths.

    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6.5, 3), layout='constrained')
    d = np.linspace(50, 950)
    ax.fill_between(d, .9*d/60, 1.1*d/60, alpha=.22, label='0.9 to 1.1 arcsec/pixel')
    ax.plot(d, d/60, color='C0')
    ax.scatter([300, 300, 300], [2, 5, 10], c=['0.5', 'C1', '0.5'], s=55)
    ax.set(xlabel='Detector backbone (pixels)', ylabel='Sky backbone (arcmin)')
    ax.legend()

.. [1] Lang et al. (2010), Astrometry.net, :doi:`10.1088/0004-6256/139/5/1782`.
