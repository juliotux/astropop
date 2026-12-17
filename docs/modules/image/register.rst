.. include:: ../../references.txt

Register images and measure transforms
======================================

The :mod:`astropop.image.register` module estimates the relative motion between
images and resamples them onto a reference image's pixel grid. It provides
cross-correlation for translations and asterism matching for stellar fields
with translation, rotation and scale. Registration operates on pixel coordinates;
it does not use a WCS to find the alignment.

List interfaces: ``compute_shift_list`` and ``register_framedata_list``
-----------------------------------------------------------------------

Use :func:`~astropop.image.register.register_framedata_list` with a non-empty
list of :class:`~astropop.framedata.FrameData` objects of the same two-dimensional
shape. The first frame is the reference by default. Set ``ref_image`` to another
non-negative list index to choose a different reference.

This complete example creates a moving image displaced by minus four in x
and plus three in y from the reference (left and up with ``origin='lower'``):


>>> import numpy as np
>>> from astropop.framedata import FrameData
>>> from astropop.image.register import (compute_shift_list,
...                                     register_framedata_list)

>>> y, x = np.indices((96, 128))
>>> reference = np.zeros((96, 128))

>>> # Resolved Gaussian stars on a zero background isolate the shift convention.
>>> stars = [(48, 36, 900), (65, 50, 1500), (80, 32, 700), (44, 65, 500)]
>>> for sx, sy, peak in stars:
...     reference += peak * np.exp(-((x - sx)**2 + (y - sy)**2) / (2 * 2.0**2))

>>> # Array shifts are (dy, dx); registration reports positions as (dx, dy).
>>> moving = np.roll(reference, (3, -4), axis=(0, 1))
>>> frames = [FrameData(reference), FrameData(moving)]
>>> shifts = compute_shift_list(frames)

>>> print('Measured shifts (dx, dy):', np.round(shifts, 2).tolist())
Measured shifts (dx, dy): [[0.0, 0.0], [-4.0, 3.0]]

>>> aligned = register_framedata_list(frames, cval=0)

>>> print(f'Largest image difference: {np.max(np.abs(aligned[0].data - aligned[1].data)):.3f}')
Largest image difference: 0.000
>>> print('Registered shape:', aligned[1].shape)
Registered shape: (96, 128)

.. plot::
    :include-source: false
    :alt: Four Gaussian stars in a reference exposure, displaced by minus four pixels in x and plus three in y, restored by registration, and shown as an aligned-minus-reference residual map.
    :caption: A noiseless synthetic stellar field isolates an integer translation. Cyan outlines the transform-estimation window. All three stellar images share an asinh stretch and ADU scale; the residual uses its own symmetric linear scale. This exact example explains the coordinate convention, rather than establishing registration accuracy for noisy observations.

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.visualization import simple_norm
    from matplotlib.patches import Rectangle
    from astropop.framedata import FrameData
    from astropop.image.register import register_framedata_list

    y, x = np.indices((96, 128))
    reference = np.zeros((96, 128))
    stars = [(48, 36, 900), (65, 50, 1500), (80, 32, 700), (44, 65, 500)]
    for sx, sy, peak in stars:
        reference += peak * np.exp(-((x - sx)**2 + (y - sy)**2) / (2 * 2.0**2))

    # np.roll uses (dy, dx); all stars are well clear of the wrapped boundaries.
    moving = np.roll(reference, (3, -4), axis=(0, 1))
    window = (slice(20, 75), slice(30, 90))
    aligned = register_framedata_list(
        [FrameData(reference, unit='adu'), FrameData(moving, unit='adu')],
        window=window, cval=0)
    residual = aligned[1].data - reference
    norm = simple_norm(reference, 'asinh', vmin=0, vmax=1500)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')

    for ax, pixels, title in zip(axes.flat, [reference, moving, aligned[1].data],
                                 ['Reference', 'Moving: dx = −4, dy = +3', 'Registered']):
        shown = ax.imshow(pixels, origin='lower', norm=norm, cmap='gray')
        ax.add_patch(Rectangle((29.5, 19.5), 60, 55, fill=False, ec='cyan'))
        ax.set_title(title)
        fig.colorbar(shown, ax=ax, label='Signal (ADU)', shrink=0.8)

    # Show the residual separately so stretching cannot conceal a mismatch.
    shown = axes[1, 1].imshow(residual, origin='lower', cmap='RdBu_r', vmin=-1, vmax=1)
    fig.colorbar(shown, ax=axes[1, 1], label='Aligned − reference (ADU)', shrink=0.8)
    axes[1, 1].set_title(f'Aligned − reference; max |difference| = {np.max(np.abs(residual)):.3f}')
    for ax in axes.flat:
        ax.set(xlabel='x (pixel)', ylabel='y (pixel)')

The returned list preserves input order, including the reference frame.
``inplace=False`` (the default) creates new frames and leaves the originals
unchanged. Use ``inplace=True`` to modify the input frames.
:func:`~astropop.image.register.compute_shift_list` only measures shifts; it
does not resample or modify the frames. Calling it before registration is
optional: registration computes its own transforms.

For long observing sequences with large cumulative drift where later frames
share little or no overlap with ``ref_image``, pass ``progressive=True`` to
:func:`~astropop.image.register.compute_shift_list`. In progressive mode,
Astropop computes consecutive pairwise shifts outward from ``ref_image`` and
accumulates them to report each frame's shift relative to ``ref_image``. When
``skip_failure=True``, a failed frame receives ``[nan, nan]`` and subsequent
frames register against the last valid frame. Using ``progressive=True`` with
``algorithm='cross-correlation'`` emits a ``UserWarning`` because
cross-correlation generally has lower per-step precision and cumulative summing
can propagate large errors; prefer ``algorithm='asterism-matching'`` (or a
higher ``upsample_factor``) for long progressive series.

The ``CrossCorrelationRegister`` and ``AsterismRegister`` classes
-----------------------------------------------------------------

``algorithm='cross-correlation'`` is the default. It estimates translation
only using `scikit-image phase cross-correlation
<https://scikit-image.org/docs/stable/api/skimage.registration.html#skimage.registration.phase_cross_correlation>`_
[1]_. On ``scikit-image >= 0.19``, Astropop forces ``normalization=None``
(unnormalized FFT cross-correlation rather than phase-normalized correlation),
which is usually better suited to noisy astronomical images. Increase
``upsample_factor`` for subpixel sampling of the correlation peak; for example,
10 gives a sampling interval of one tenth of a pixel (though finer sampling
does not by itself guarantee higher accuracy). Fourier sampling assumptions and
ambiguity for periodic images still apply:


.. code-block:: pycon

    >>> aligned = register_framedata_list(
    ...     frames, algorithm='cross-correlation', upsample_factor=10)  # doctest: +SKIP

``algorithm='asterism-matching'`` detects sources, sorts them by brightness,
and matches stellar triangles using ``astroalign``. It can accommodate rotation
and scale changes as well as translation. Use it when the images contain enough
common, well-separated stars. The triangle-matching approach is described by
Beroiz, Cabral and Sanchez (2020) [2]_. Astropop detects its control points before
calling Astroalign:


.. code-block:: pycon

    >>> aligned = register_framedata_list(
    ...     frames, algorithm='asterism-matching', max_control_points=50,
    ...     detection_threshold=5, detection_function='segfind')  # doctest: +SKIP

``max_control_points`` limits the number of bright sources used in matching.
``detection_threshold`` sets the detection threshold relative to the estimated
background noise. The supported detectors are ``'segfind'`` (the default),
``'starfind'``, and ``'daofind'``. Additional keyword arguments go to the chosen
detector. Asterism matching requires usable background estimates and enough
matching sources; very small or crowded regions can fail these requirements.

Registration window
-------------------

Pass ``window=(row_slice, column_slice)`` to estimate registration using only
one rectangular region of each image. This is useful when another part of the
image contains artifacts or objects that should not determine the alignment.
The window follows NumPy indexing: rows (y) first, then columns (x), with the
stop index excluded. Negative and omitted bounds work as in NumPy, including
clipping bounds to the image extent. Each slice must have a step of one (or
omit the step), and the selected region must be non-empty.

Using the frames from the example above:


>>> # Window slices are (rows, columns), and only limit transform estimation.
>>> window = (slice(20, 75), slice(30, 90))
>>> shifts = compute_shift_list(frames, window=window)

>>> print('Measured shifts (dx, dy):', np.round(shifts, 2).tolist())
Measured shifts (dx, dy): [[0.0, 0.0], [-4.0, 3.0]]

>>> aligned = register_framedata_list(frames, window=window, cval=0)

>>> print(f'Largest windowed image difference: {np.max(np.abs(aligned[1].data - reference)):.3f}')
Largest windowed image difference: 0.000

The same window is selected in every image. Choose a region large enough to
contain common features despite the expected motion. Both algorithms support
windows, and asterism source detection and background estimation also use only
the selected pixels. Cross-correlation requires real-space input when a window
is used; combining a window with ``space='fourier'`` raises ``ValueError``.

The window controls transform estimation, not the output extent. Registration
applies the resulting transform to the full moving image. Transforms are
converted back to full-image coordinates, including when asterism matching
finds a rotation. By default, ``window=None`` uses the entire image.

Shift and coordinate conventions
--------------------------------

Shifts are returned as ``[dx, dy]`` in pixels: x means columns and y means rows.
This order differs from the ``(rows, columns)`` order used for windows and NumPy
indexing. Positive x points toward increasing column indices; positive y points
toward increasing row indices.
With ``origin='lower'`` this is rightward and upward on the plot; an upper
origin reverses only the displayed vertical direction.

The returned transform maps a reference-image coordinate to the corresponding
coordinate in the moving image. It is the sampling map used to construct the
aligned output. Thus a moving image displaced by ``(-4, +3)`` has a reported
translation of ``[-4, 3]``. Aligning its features requires the opposite
displacement, ``(+4, -3)``: right and down with ``origin='lower'``.

For a transform containing rotation or scale, the translation is one component
of the full transform about the image origin, not the displacement of every
star. ``compute_shift_list`` returns only that translation component. Use
``compute_transform`` to obtain the full transform. The executed
:doc:`../../tutorials/diagnostics/registration_diagnostics` example includes rotation/scale,
coordinate correction with ``transform.inverse`` and a valid-footprint check.

Methods: ``compute_transform``, ``register_image`` and ``register_framedata``
-----------------------------------------------------------------------------

Create :class:`~astropop.image.register.CrossCorrelationRegister` or
:class:`~astropop.image.register.AsterismRegister` to work with one pair of
images. Algorithm options and ``window`` belong in the constructor:


>>> from astropop.image.register import CrossCorrelationRegister

>>> register = CrossCorrelationRegister(window=window, upsample_factor=10)

>>> # The transform maps reference positions to the moving image.
>>> transform = register.compute_transform(reference, moving)

>>> print('Transform translation:', np.round(transform.translation, 2).tolist())
Transform translation: [-4.0, 3.0]

>>> image, mask, transform = register.register_image(
...     reference, moving, cval=0)

>>> print(f'Largest registered difference: {np.max(np.abs(image - reference)):.3f}')
Largest registered difference: 0.000

>>> result = register.register_framedata(frames[0], frames[1], cval=0)

>>> print('FrameData result shape:', result.shape)
FrameData result shape: (96, 128)

``compute_transform`` returns a scikit-image transform without changing the
arrays. ``register_image`` returns the aligned NumPy array, a boolean mask
(``True`` marks invalid pixels), and the transform. ``register_framedata``
returns a ``FrameData`` and supports ``inplace=True`` for the moving frame.

Output pixels, masks, and metadata
----------------------------------

Output images keep their original dimensions unless ``clip_output=True`` is
passed to ``register_framedata_list``. Pixels sampled from outside the moving
image are filled with ``cval`` and masked. ``cval`` can be a number, ``'median'``
(the default), or ``'mean'``. The statistics are computed over the full moving
image, even when registration uses a window.

``clip_output=True`` trims all output frames using the measured translations.
This cropping does not account for rotation or scale, so it is not a guarantee
of a fully valid common footprint for asterism matching. Check output masks
when selecting pixels for further analysis.

Both algorithms currently ignore input masks when estimating the transform.
A window excludes pixels outside its rectangle, but masked pixels inside it
can still influence the estimate. When an image is resampled, its moving-image
mask is resampled with nearest-neighbor interpolation and includes out-of-bounds
pixels. The identical-image shortcut returns the unchanged image with an empty
registration mask.

Image data are resampled with cubic interpolation. Frame uncertainties, when
present, are resampled with linear interpolation and filled with NaN outside
the input. This interpolates uncertainty values; it is not a propagation of
resampling-induced covariance. Registered frames mark invalid output pixels
with ``PixelMaskFlags.MASKED`` and ``PixelMaskFlags.OUT_OF_BOUNDS``. An existing
WCS is removed because registration does not update it.

The following metadata keys record each frame's transform. They are written
as FITS ``HIERARCH`` keywords:

.. list-table:: Registration metadata
    :header-rows: 1
    :widths: 45 55

    * - Key
      - Value
    * - ``astropop registration``
      - Algorithm name, or ``'failed'``.
    * - ``astropop registration_shift_x``
      - x translation in pixels.
    * - ``astropop registration_shift_y``
      - y translation in pixels.
    * - ``astropop registration_rot``
      - Rotation in degrees.

Handling registration failures
------------------------------

By default, an estimation or registration error is raised immediately. For
list processing, ``skip_failure=True`` logs failures and preserves the list
length and order:

* ``compute_shift_list`` returns ``[nan, nan]`` for a failed moving frame.
* ``register_framedata_list`` fills a failed frame with ``cval``, masks all its
  pixels, sets ``astropop registration`` to ``'failed'``, and sets the shift and
  rotation metadata to ``None``. Failed frames are retained in the output.

Invalid algorithm choices, incompatible frame lists, and invalid constructor
options still raise errors before per-frame processing. Check the returned
shifts, masks, or metadata before using a batch in later reductions.




Input and result diagnostics
----------------------------

.. list-table:: Symptoms, checks and recovery
    :header-rows: 1
    :widths: 24 40 36

    * - Symptom
      - Minimal diagnostic
      - Recovery and contract
    * - Central registration succeeds but edge stars drift
      - Compare coordinate residuals at several field radii and inspect bright
        sources entering/leaving the window.
      - A translation cannot remove distortion. See :doc:`../../tutorials/diagnostics/registration_diagnostics`
        before interpreting a small correlation shift as full-field accuracy.
    * - Registration raises or has invalid shifts
      - Check overlap, source contrast, masks, window bounds and failure metadata.
      - Exclude failed estimates from products/plots or rerun with an appropriate
        algorithm and well-populated window.

References
----------

.. [1] Guizar-Sicairos, M., Thurman, S. T., & Fienup, J. R. (2008), "Efficient
   subpixel image registration algorithms", Optics Letters, 33(2), 156,
   :doi:`10.1364/OL.33.000156`, :bibcode:`2008OptL...33..156G`.
.. [2] Beroiz, M., Cabral, J. B., & Sanchez, B. (2020), "Astroalign: A Python
   module for astronomical image registration", Astronomy and Computing, 32,
   100384, :doi:`10.1016/j.ascom.2020.100384`, :bibcode:`2020A&C....3200384B`.

Reference/API
-------------

.. automodapi:: astropop.image.register
    :no-inheritance-diagram:


.. currentmodule:: None
