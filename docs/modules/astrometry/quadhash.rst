QuadHash field solving
======================

Use :class:`~astropop.astrometry.QuadHashSolver` when you have detector
centroids and a sky index. The index can cover a single target or a large
area of sky. Even without a pointing estimate, the solver can propose a
plate from a few stars and test it against the remaining detections.

.. contents:: On this page
    :local:
    :depth: 1

.. _astrometry-quadhash:

QuadHash pattern matching
-------------------------

:class:`~astropop.astrometry.matchers.QuadHashMatcher` looks for the same group of stars in two unordered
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

    >>> from astropop.astrometry.quadhash import compute_quad_code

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

    from astropop.astrometry.quadhash import compute_quad_code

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

.. _astrometry-indexes:

Building and reusing sky indexes
--------------------------------

A ``CatalogIndex`` stores sky unit vectors, groups of row numbers and
normalized pattern codes. ``AstrometryNetIndex`` is an alias for the same
class. An angular search with radius :math:`r` radians
uses the chord :math:`2\sin(r/2)` on the unit sphere. This keeps stars near
the right ascension boundary close together. The code tree and the sky tree
answer different questions. The former proposes patterns and the latter
retrieves nearby sky references for verification [1]_.

Choose angular backbone limits in **arcminutes**. For a plate scale
:math:`s` arcsec per pixel and a separation :math:`d` pixels, a useful
small-field estimate is :math:`ds/60` arcmin.

.. code-block:: pycon

    >>> from astropop.astrometry.quadhash import build_index

    >>> # The stars straddle RA zero. Declinations are in degrees.
    >>> ra = [359.95, 0.05, 0., 0.02, 359.99]
    >>> index = build_index(ra, [0, 0, .01, -.02, .03], 1., 8.)
    >>> print(index.n_stars)
    5

Use ``build_index_from_sources`` for a ``SourcesCatalog``, or
``build_catalog_quads`` for a cone around a known pointing. Pass a catalog
object for offline use. A registered name such as ``gaiadr3`` invokes
``query_astropop_catalog``. ``iter_catalog_quad_steps`` yields progressively
deeper bright-star subsets. Keep the original catalog for interpreting
matched row indices.

``read_index_metadata`` returns an ``IndexMetadata`` record without loading
the full arrays. Read ``healpix`` and ``nside`` for sky coverage and
``scale_l_rad`` and ``scale_u_rad`` for the angular limits in radians.
``CatalogIndex.from_fits`` reads the star and code tables. For repeated work,
use ``IndexStore(max_bytes=...)`` and a context-managed
``store.acquire(path)``. The limit counts cached payloads and trees. Python
overhead, temporary work arrays and mapped pages also consume memory. Leave
the original files unchanged while leased. Use disk caching only in a
directory under your control.

.. plot::
    :include-source: false
    :alt: Three angular scale bands crossing a range of useful detector separations.
    :caption: At 0.5 arcsec per pixel, 600 pixels span 5 arcmin. Overlapping bands cover patterns near a boundary.

    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(7, 2.8), layout='constrained')
    for i, (low, high) in enumerate([(1, 3), (2, 6), (5, 10)]):
        ax.barh(i, high-low, left=low, height=.48)
    ax.axvline(5, ls='--', color='0.2')
    ax.set(yticks=range(3), yticklabels=['Small', 'Medium', 'Large'],
           xlabel='Backbone length (arcmin)')
    ax.secondary_xaxis('top', functions=(lambda x: x*120, lambda x: x/120)).set_xlabel('Separation (pixels)')

Index leases
^^^^^^^^^^^^

.. py:class:: astropop.astrometry.quadhash.store.IndexLease

    The context manager returned by ``IndexStore.acquire`` holds an index
    in memory until the context exits. Use ``with store.acquire(path) as index``
    to access the catalog. Call ``close()`` if managing the lease manually.

.. _astrometry-quadhash-solver:

Solving a field with QuadHash
-----------------------------

``QuadHashSolver`` compares detector patterns to :ref:`sky indexes <astrometry-indexes>` [1]_.
A nearby quad code proposes a correspondence. For angular
backbone length :math:`\alpha` radians and pixel length :math:`d`,
the candidate scale in arcsec per pixel is approximately

.. math::

    s = \frac{180\times3600}{\pi}\frac{\alpha}{d}.

A supplied ``scale_hint_arcsec`` interval can reject implausible candidates
before a trial :ref:`TAN fit <astrometry-tan>`. ``parity='both'`` tries the normal and
reflected code searches. Use ``normal`` or ``flipped`` to restrict that
search only when the handedness is known. The :ref:`verification step <astrometry-verification>`
tests predictions for the rest of the field. Accepted plates are refined
using the matched stars and, optionally, :ref:`SIP distortion <astrometry-sip>`.

.. code-block:: pycon

    >>> import numpy as np
    >>> from astropop.astrometry import QuadHashSolver, TemplateWCSSolver
    >>> from astropop.astrometry.quadhash import build_index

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

.. _astrometry-verification:

Sequential plate verification
-----------------------------

``BayesianVerifier.score`` compares projected references and detections in the
same pixel system. Order detections from bright to faint. A uniform background
with :math:`N` references in :math:`A` square pixels competes with an
isotropic Gaussian of width :math:`\sigma` pixels and a distractor fraction
:math:`f`. For an unclaimed nearest neighbor inside the search gate, the
implementation adds the natural logarithm of

.. math::

    B_i = f + \frac{(1-f) A}{2\pi\sigma^2 N}
                \exp[-r_i^2/(2\sigma^2)].

A missing or previously claimed neighbor contributes :math:`\ln f`. The
reported ``log_odds`` is the largest cumulative sum over prefixes [1]_. The
``VerificationResult`` contains the matched indices and counts for the full
pass. Many spurious faint detections can therefore lower the final sum without
erasing the peak.

.. code-block:: pycon

    >>> from astropop.astrometry.quadhash import BayesianVerifier
    >>> xy = [[12, 25], [35, 41], [57, 65], [76, 85]]
    >>> # A second detection near the first star cannot claim it again.
    >>> score = BayesianVerifier().score(xy, xy + [[12.2, 25.1]], 10000)
    >>> print(score.n_matched, score.n_conflict)
    4 1

A high score depends on the assumed source density and centroid precision.
Check a separate set of stars with :ref:`astrometry-validation`.

.. plot::
    :include-source: false
    :alt: Cumulative log evidence rises for four coincident sources and falls for unmatched detections.
    :caption: The strongest prefix occurs before faint distractors accumulate.

    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6, 3), layout='constrained')
    r = np.array([.2, .6, .3, .4, np.inf, np.inf, np.inf, np.inf])
    score = np.cumsum(np.log(.25 + .75*1e4/(2*np.pi*1.5**2*4)*np.exp(-.5*(r/1.5)**2)))
    ax.plot(np.arange(1, 9), score, 'o-')
    ax.axhline(score.max(), color='C1', ls='--', label='Peak score')
    ax.set(xlabel='Detections processed', ylabel='Cumulative log evidence')
    ax.legend()

References
----------

.. [1] Lang et al. (2010), Astrometry.net, :doi:`10.1088/0004-6256/139/5/1782`.

Reference/API
-------------

.. automodapi:: astropop.astrometry.quadhash
    :no-inheritance-diagram:
    :headings: ^~
    :skip: QuadHashSolver
    :skip: AstrometryNetIndex

.. currentmodule:: None
