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

Matplotlib's ``imshow`` defaults to an upper origin, displaying row zero at
the top. Use ``origin='lower'`` to display increasing y upward. This changes
only the display; it does not flip or reorder image data. Astropy's FITS
reader does not automatically flip an image vertically. Do not insert an extra
array flip merely because a file is FITS.

An array alone has no inherent top or bottom. With the lower origin used in
these guides, positive ``dy`` is upward on the plot; with an upper origin it
is downward. Neither direction necessarily means north on the sky: that
orientation comes from the WCS.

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

:func:`~astropop.astrometry.wcs_from_coords` copies its ``x, y``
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

:func:`~astropop.astrometry.solve_astrometry_xy` also expects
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
    :alt: A three-row, five-column image labeled with zero-based and one-based pixel centers, followed by its two-row, three-column crop with a new local origin.
    :caption: The orange rectangle selects rows 1 to 2 and columns 2 to 4 in NumPy indexing. The crop starts at full-image (x, y) = (2, 1), so subtract that offset from source positions when moving into the crop.

    import matplotlib.pyplot as plt
    import numpy as np

    from matplotlib.patches import Rectangle

    image = np.arange(15).reshape(3, 5)
    crop = image[1:3, 2:5]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout='constrained')
    panels = [(image, 0, 'NumPy centers: data[y, x]'),
              (image, 1, 'FITS centers: CRPIX convention'),
              (crop, 0, 'Crop: data[1:3, 2:5]')]
    for ax, (pixels, origin, title) in zip(axes, panels):
        rows, cols = pixels.shape
        ax.imshow(pixels, origin='lower', cmap='Blues', vmin=0, vmax=20,
                  extent=(origin - 0.5, cols + origin - 0.5,
                          origin - 0.5, rows + origin - 0.5))
        for y, x in np.ndindex(pixels.shape):
            ax.text(x + origin, y + origin, f'({x + origin}, {y + origin})',
                    ha='center', va='center', fontsize=9)
        ax.set(xticks=np.arange(cols) + origin, yticks=np.arange(rows) + origin,
               xlabel='Column x', ylabel='Row y', title=title)
        ax.set_xticks(np.arange(cols + 1) + origin - 0.5, minor=True)
        ax.set_yticks(np.arange(rows + 1) + origin - 0.5, minor=True)
        ax.grid(which='minor', color='white', linewidth=1.5)
        ax.tick_params(which='minor', length=0)

    # Dark underlay plus a thick orange outline stays visible over the pale
    # blue pixels and the white grid lines.
    for ax, corner in ((axes[0], (1.5, 0.5)), (axes[1], (2.5, 1.5))):
        ax.add_patch(Rectangle(corner, 3, 2, fill=False, ec='black', lw=6))
        ax.add_patch(Rectangle(corner, 3, 2, fill=False, ec='#ff7f0e', lw=3.5))
    axes[2].set_xlabel('Column x\nFull-image (2, 1) becomes crop (0, 0)',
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
