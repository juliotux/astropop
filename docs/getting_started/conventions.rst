Pixel and coordinate conventions
================================

Arrays and source positions
---------------------------

NumPy images have shape ``(n_rows, n_columns)`` and are indexed ``data[y, x]``.
Rows correspond to y; columns correspond to x. Astropop source detections,
aperture positions, and Astropy high-level WCS pixel coordinates use ``(x, y)``
ordering. These interfaces start both axes at zero at the center of the first
pixel; the FITS-oriented helpers described below are exceptions. The first
pixel's boundaries are at ``-0.5`` and ``+0.5``; an integer array index selects
that pixel's value, not a geometric corner::

    >>> import numpy as np

    >>> image = np.zeros((3, 5))
    >>> x, y = 4, 2

    >>> # NumPy indexes rows first; astronomical positions are usually written (x, y).
    >>> image[y, x] = 1

    >>> print('image.shape:', image.shape)
    image.shape: (3, 5)
    >>> print('image[2, 4]:', image[2, 4])
    image[2, 4]: 1.0

``np.indices`` returns ``(y_grid, x_grid)``. Astropop's
:func:`~astropop.math.array.iraf_indices` helper instead returns
``(x_grid, y_grid)``, despite using the same zero-based centers.
Python slices remain stop-exclusive, so ``data[1:3, 2:5]`` selects two rows and
three columns.

Pixel centers and boundaries
----------------------------

**Integer coordinates identify pixel centers, not corners.** In Astropop's
detection, aperture-photometry and registration interfaces, ``data[0, 0]`` is
centered at ``(x, y) = (0, 0)``. It spans ``-0.5`` to ``+0.5`` on both axes.
The next column is centered at ``(1, 0)`` and spans x from ``0.5`` to ``1.5``.
Centroids can have fractional coordinates within or between those pixels.

FITS shifts the numbering by one: the first pixel center is ``(1, 1)`` and its
boundaries are ``0.5`` and ``1.5``. Both conventions place integer coordinates
at centers. Convert between them by adding or subtracting **one**, with no
half-pixel correction.

.. plot::
    :include-source: false
    :alt: Two views of the same two-by-two pixel array. Dots mark integer pixel centers, open squares mark half-integer corners, and an orange outline marks the first pixel. The NumPy view starts at center zero and the FITS view at center one.
    :caption: Centers and corners are different positions. The orange pixel is data[0, 0] in both panels. Changing from NumPy to FITS coordinates adds one to every coordinate; it does not move the center onto a corner. Array-index labels remain unchanged.

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    pixels = np.array([[10, 20], [30, 40]])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout='constrained')
    for ax, offset, title in zip(axes, [0, 1],
                                 ['NumPy / Astropop coordinates', 'FITS coordinates']):
        # extent describes outer edges; integer coordinates remain at centers.
        edges = np.arange(3) + offset - 0.5
        ax.imshow(pixels, origin='lower', interpolation='nearest', cmap='Blues',
                  vmin=0, vmax=100, extent=(edges[0], edges[-1], edges[0], edges[-1]))
        for row, column in np.ndindex(pixels.shape):
            x, y = column + offset, row + offset
            ax.plot(x, y, 'o', color='#174a7e', ms=6)
            ax.text(x, y + 0.17, f'center ({x}, {y})', ha='center', fontsize=10)
            ax.text(x, y - 0.23, f'data[{row}, {column}]', ha='center', fontsize=9)

        # Corner markers sit at half-integers, including the shared boundaries.
        xx, yy = np.meshgrid(edges, edges)
        ax.scatter(xx, yy, marker='s', s=35, facecolors='white',
                    edgecolors='#8c3979', zorder=4, clip_on=False)
        for edge in edges:
            ax.axvline(edge, color='#8c3979', lw=0.8)
            ax.axhline(edge, color='#8c3979', lw=0.8)
        ax.add_patch(Rectangle((edges[0], edges[0]), 1, 1,
                                fill=False, ec='#d66b00', lw=3, zorder=3))
        ax.set(title=title, xlabel='x (column coordinate)', ylabel='y (row coordinate)',
               xticks=np.arange(offset - 0.5, offset + 2, 0.5),
               yticks=np.arange(offset - 0.5, offset + 2, 0.5))

    handles = [Line2D([], [], marker='o', color='#174a7e', ls='', label='Pixel center'),
               Line2D([], [], marker='s', mfc='white', mec='#8c3979', ls='',
                       label='Pixel corner')]
    fig.legend(handles=handles, loc='outside lower center', ncol=2)

.. list-table:: Coordinate order and origin at interface boundaries
    :header-rows: 1
    :widths: 46 24 30

    * - Interface
      - Order
      - First pixel center
    * - NumPy indexing and image shape
      - ``(row, column)`` / ``[y, x]``
      - ``(0, 0)``
    * - Detection and aperture positions
      - ``(x, y)``
      - ``(0, 0)``
    * - WCS ``pixel_to_world`` / ``world_to_pixel``
      - ``(x, y)``
      - ``(0, 0)``
    * - WCS ``array_index_to_world`` / ``world_to_array_index``
      - ``(row, column)``
      - ``(0, 0)``
    * - FITS ``CRPIX``, ``wcs_from_coords``, Astrometry.net source lists
      - ``(x, y)``
      - ``(1, 1)``
    * - Registration window
      - ``(row_slice, column_slice)``
      - Zero-based, stop-exclusive bounds

Display orientation
-------------------

Matplotlib's ``imshow`` uses the **same integer-center convention** when
``extent`` is omitted. ``imshow(data, origin='lower')`` displays
``data[row, column]`` centered at ``(column, row)``. Plot a detected centroid
with ``ax.plot(x, y, ...)`` directly on that image; do not add or subtract
``0.5`` to align it with the pixels.

The standard default is an upper origin, displaying row zero at the top
(the ``image.origin`` Matplotlib setting can change that default).
Use ``origin='lower'`` to display increasing y upward. This changes
only the display; it does not flip or reorder image data. Astropy's FITS
reader does not automatically flip an image vertically. Do not insert an extra
array flip merely because a file is FITS.

An array alone has no inherent top or bottom. With the lower origin used in
these guides, positive ``dy`` is upward on the plot; with an upper origin it
is downward. Neither direction necessarily means north on the sky: that
orientation comes from the WCS.

.. plot::
    :include-source: false
    :alt: The same two-row, three-column array shown with lower and upper origins. Each pixel carries its unchanged data[row, column] label, a dot at its center, and its value. The highlighted first pixel is below with lower origin and above with upper origin.
    :caption: Only the displayed vertical direction changes. The orange dot stays at coordinate (0, 0), the center of data[0, 0], in both panels. Tick labels show y increasing upward with the lower origin and downward with the upper origin. Boundaries remain half-integers.

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle

    pixels = np.array([[10, 20, 30], [40, 50, 60]])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
    for ax, origin in zip(axes, ['lower', 'upper']):
        # Use the default extent: Matplotlib locates centers at integer indices.
        ax.imshow(pixels, origin=origin, interpolation='nearest',
                  cmap='Blues', vmin=0, vmax=120)
        for row, column in np.ndindex(pixels.shape):
            ax.plot(column, row, 'o', ms=5,
                    color='#d66b00' if (row, column) == (0, 0) else '#174a7e')
            ax.text(column, row + 0.2, f'data[{row}, {column}]', ha='center', fontsize=9)
            ax.text(column, row - 0.23, f'value = {pixels[row, column]}', ha='center', fontsize=9)
        ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, ec='#d66b00', lw=3))
        ax.set(title=f"origin='{origin}'", xlabel='x (column coordinate)',
               ylabel='y (row coordinate)', xticks=range(3), yticks=range(2))
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which='minor', color='white', lw=1.5)
        ax.tick_params(which='minor', length=0)

For an image with ``n_rows`` rows and ``n_columns`` columns, the default
lower-origin extent is
``(-0.5, n_columns - 0.5, -0.5, n_rows - 0.5)``. The order is
``(left, right, bottom, top)``; these numbers describe the **outer edges**, not
the first and last pixel centers. With the upper origin, the default bottom
and top values are reversed.

**A custom extent changes the plotted coordinate mapping.** For example,
``imshow(data, origin='lower', extent=(0, 3, 0, 2))`` for a two-row,
three-column array puts its first center at ``(0.5, 0.5)``. Its edges now
start at zero. An overlay of zero-based detections would need conversion to
that display coordinate system. Prefer the default extent when overlaying
Astropop source positions. See Matplotlib's
`imshow origin and extent guide
<https://matplotlib.org/stable/users/explain/artists/imshow_extent.html>`_
for other axis limits and extent choices.

WCS origins
-----------

Astropy's high-level ``pixel_to_world`` and ``world_to_pixel`` interfaces use
zero-based ``(x, y)`` pixel centers. The FITS-style ``all_pix2world`` and
``all_world2pix`` methods require an explicit origin: ``0`` means zero-based
coordinates, while ``1`` means FITS one-based coordinates [1]_. FITS header
``CRPIX`` values use the one-based WCS convention [2]_::

    >>> from astropy.wcs import WCS

    >>> wcs = WCS(naxis=2)
    >>> wcs.wcs.crpix = [1, 1]
    >>> wcs.wcs.crval = [0, 0]
    >>> wcs.wcs.cdelt = [1, 1]

    >>> # The origin argument selects whether the first pixel center is 0 or 1.
    >>> zero_based = wcs.all_pix2world([[0, 0]], 0)
    >>> fits_based = wcs.all_pix2world([[1, 1]], 1)

    >>> print('zero_based:', np.round(zero_based, 6))
    zero_based: [[0. 0.]]
    >>> print('fits_based:', np.round(fits_based, 6))
    fits_based: [[0. 0.]]

Photutils aperture positions also use zero-based ``(x, y)`` centers. Convert
one-based external source lists explicitly; do not infer their origin from
a column's name alone.

Astropy's array-index methods deliberately reverse the order: call
``array_index_to_world(row, column)``. ``world_to_pixel`` returns floating-point
``(x, y)`` positions, whereas ``world_to_array_index`` returns rounded integer
``(row, column)`` indices suitable for array access. Returned indices can lie
outside the image; check bounds before indexing.

Astropop helpers taking FITS coordinates
----------------------------------------

:func:`~astropop.astrometry.manual_wcs.wcs_from_coords` copies its ``x, y``
arguments directly into one-based FITS ``CRPIX``. For the nonsquare image above,
the zero-based pixel ``(4, 2)`` must therefore be supplied as ``(5, 3)``::

    >>> from astropop.astrometry.manual_wcs import wcs_from_coords

    >>> approximate = wcs_from_coords(5, 3, 120., -30., 0.34, north='top')

    >>> print('Reference pixel (FITS):', approximate.wcs.crpix.astype(int))
    Reference pixel (FITS): [5 3]

    >>> # High-level WCS methods use zero-based pixels, unlike FITS CRPIX.
    >>> sky = approximate.pixel_to_world(4, 2)

    >>> print(f'Reference sky position: {sky.ra.deg:.3f}, {sky.dec.deg:.3f} deg')
    Reference sky position: 120.000, -30.000 deg

The same sky position can be accessed through either WCS interface::

    >>> via_array = approximate.array_index_to_world(2, 4)
    >>> row, column = approximate.world_to_array_index(via_array)

    >>> print('Array index (row, column):', int(row), int(column))
    Array index (row, column): 2 4
    >>> print(f'Pixel/array sky separation: {sky.separation(via_array).arcsec:.3f} arcsec')
    Pixel/array sky separation: 0.000 arcsec

The named ``north`` directions correspond to angles measured counterclockwise
from positive x: ``'right'`` is 0 degrees, ``'top'`` is 90, ``'left'`` is 180,
and ``'bottom'`` is 270. These describe an image displayed with ``origin='lower'``
before any requested axis flip. This helper supplies an approximate geometric
WCS, not a fitted distortion calibration.

:func:`~astropop.astrometry.astrometrynet.solve_astrometry_xy` also expects
one-based ``x, y`` in the source list passed to astrometry.net. Add one to
Astropop detection positions when using that wrapper; pass the image width as
``image.shape[1]`` and height as ``image.shape[0]``. See
:doc:`../tutorials/astrometry_catalogs/astrometry_net` for the external-solver recipe.

Registration windows and cropping
---------------------------------

Registration windows use ``(row_slice, column_slice)`` ordering. Estimated
transforms must be expressed in full-image coordinates before applying them
to a full image or catalog; the registration implementation handles the window
origin. See :doc:`../modules/image/register` for the transform and shift sign
conventions. A crop changes the coordinate origin, so crop coordinates and WCS
together rather than applying a full-image WCS to unadjusted cutout positions.

.. plot::
    :include-source: false
    :alt: A full three-row, five-column image beside its two-row, three-column crop, with dots at pixel centers and grid lines at boundaries. An orange outline selects the crop and matching orange dots identify its first pixel before and after cropping.
    :caption: Cropping changes the coordinate origin, not the center convention. The orange dot moves from full-image (2, 1) to crop (0, 0). Subtract (2, 1) from source positions and slice the WCS consistently. Grid lines still lie at half-integer boundaries.

    import matplotlib.pyplot as plt
    import numpy as np

    from matplotlib.patches import Rectangle

    image = np.arange(15).reshape(3, 5)
    crop = image[1:3, 2:5]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout='constrained')
    panels = [(image, 'Full image: data[y, x]'),
              (crop, 'Local crop: data[1:3, 2:5]')]
    for ax, (pixels, title) in zip(axes, panels):
        rows, cols = pixels.shape
        ax.imshow(pixels, origin='lower', interpolation='nearest', cmap='Blues', vmin=0, vmax=25)
        for y, x in np.ndindex(pixels.shape):
            ax.plot(x, y, 'o', color='#174a7e', ms=4)
            ax.text(x, y + 0.2, f'({x}, {y})', ha='center', fontsize=10)
        ax.set(xticks=np.arange(cols), yticks=np.arange(rows),
               xlabel='Column x', ylabel='Row y', title=title)
        ax.set_xticks(np.arange(cols + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(rows + 1) - 0.5, minor=True)
        ax.grid(which='minor', color='white', linewidth=1.5)
        ax.tick_params(which='minor', length=0)

    # Dark underlay plus a thick orange outline stays visible over the pale
    # blue pixels and the white grid lines.
    for ax, corner, first in [(axes[0], (1.5, 0.5), (2, 1)),
                               (axes[1], (-0.5, -0.5), (0, 0))]:
        ax.add_patch(Rectangle(corner, 3, 2, fill=False, ec='black', lw=6))
        ax.add_patch(Rectangle(corner, 3, 2, fill=False, ec='#ff7f0e', lw=3.5))
        ax.plot(*first, 'o', color='#d66b00', ms=8)
    axes[1].set_xlabel('Column x\nFull-image (2, 1) becomes crop (0, 0)',
                       fontsize=9)


References
----------

.. [1] Pence, W. D., Chiappetti, L., Page, C. G., Shaw, R. A., & Stobie, E.
   (2010), "Definition of the Flexible Image Transport System (FITS), version
   3.0", Astronomy & Astrophysics, 524, A42,
   :doi:`10.1051/0004-6361/201015362`, :bibcode:`2010A&A...524A..42P`.
.. [2] Greisen, E. W., & Calabretta, M. R. (2002), "Representations of world
   coordinates in FITS", Astronomy & Astrophysics, 395, 1061-1075,
   :doi:`10.1051/0004-6361:20021326`, :bibcode:`2002A&A...395.1061G`.
