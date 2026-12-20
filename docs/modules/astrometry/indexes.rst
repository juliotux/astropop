Building and reusing sky indexes
================================

A ``CatalogIndex`` stores sky unit vectors, groups of row numbers and
normalized pattern codes. An angular search with radius :math:`r` radians
uses the chord :math:`2\sin(r/2)` on the unit sphere. This keeps stars near
the right ascension boundary close together. The code tree and the sky tree
answer different questions. The former proposes patterns and the latter
retrieves nearby sky references for verification [1]_.

Choose angular backbone limits in **arcminutes**. For a plate scale
:math:`s` arcsec per pixel and a separation :math:`d` pixels, a useful
small-field estimate is :math:`ds/60` arcmin.

.. code-block:: pycon

    >>> from astropop.astrometry import build_index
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

.. [1] Lang et al. (2010), Astrometry.net, :doi:`10.1088/0004-6256/139/5/1782`.

Index leases
------------

.. py:class:: astropop.astrometry.quadhash.store.IndexLease

    The context manager returned by ``IndexStore.acquire`` holds an index
    in memory until the context exits. Use ``with store.acquire(path) as index``
    to access the catalog. Call ``close()`` if managing the lease manually.
