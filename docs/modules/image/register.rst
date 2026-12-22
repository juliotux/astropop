.. include:: ../../references.txt

Register images and measure transforms
======================================

The :mod:`astropop.image.register` module estimates the relative motion between
images and resamples them onto a reference image's pixel grid. Choose
``algorithm`` to find corresponding features. For stellar methods,
``transform`` then controls how their positions map between detectors.
All five methods work without a WCS or an external catalog.

.. list-table:: Choosing a registration method
    :header-rows: 1
    :widths: 26 37 37

    * - ``algorithm``
      - When it helps
      - What can go wrong
    * - ``'cross-correlation'``
      - Align translated images of extended emission or faint structure
        without detecting individual stars.
      - Ignores masks. A bright object leaving the field can move the
        correlation peak. Rotation and scale changes blur the peak.
    * - ``'source-matching'``
      - Track small drifts at fixed orientation and scale. Each detected
        star contributes equally, even when one is much brighter.
      - Needs at least three common stars. Rotation or a change of scale
        can spread the offsets over several peaks.
    * - ``'small-offset'``
      - A tracking estimate limits the plausible translation. Restricting
        the search can exclude a second beam in polarimetric images.
      - Rejects shifts outside the search area when no alternative has
        enough support. An incorrect prior can select the wrong beam.
    * - ``'asterism-matching'``
      - Use QuadHash to recover rotation and scale from distinctive
        patterns, even when the brightest stars change rank.
      - Searching many patterns costs time. With few stars, unrelated
        patterns can agree by chance.
    * - ``'delaunay'``
      - Match local triangles in rich fields with rotation and scale
        changes. Nearby stars limit the number of patterns to compare.
      - Needs at least four consistent stars. Changing blends, repeated
        patterns or very different detection depths can spoil the mesh.

List interfaces: ``compute_shift_list`` and ``register_framedata_list``
-----------------------------------------------------------------------

Use :func:`~astropop.image.register.register_framedata_list` with a non-empty
list of :class:`~astropop.framedata.FrameData` objects of the same two-dimensional
shape. The first frame is the reference by default. Set ``ref_image`` to another
list index to choose a different reference. For example, ``-1`` selects
the last exposure.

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

Use direct matching (the default) when every exposure overlaps the
reference. For a drifting field, see :ref:`registration-sequences` below
for ways to use overlap between neighbors.

Cross-correlation of image pixels
----------------------------------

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

Detecting stars for the stellar matchers
---------------------------------------------

All four stellar matchers estimate the background
and noise separately in each exposure. With the default
``detection_threshold=5``, the detector looks for sources five times the
background RMS above the sky. ``max_control_points`` caps the number of
brightest finite detections retained in each image (default 50). A star
can change its rank or disappear between frames. Positions determine which
stars correspond. To guard against accidental matches in crowded fields,
these methods require at least 30% of the smaller set of control points
to agree. For example, with 50 detections in each image, at least 15
must match. Sparse fields still need at least three stars for translation
or triangle matching and four for a quad.

Choose ``detection_function='segfind'`` (default) for segmentation,
``'daofind'`` for stellar peaks with a supplied ``fwhm`` in pixels, or
``'starfind'`` to estimate the FWHM first. A custom detector receives the
image, threshold, background and RMS noise as positional arguments. It
must return ``x``, ``y`` and ``flux`` columns. Extra keywords go to the
detector.

Small shifts from stellar centroids
------------------------------------

Choose ``algorithm='source-matching'`` for tracking drift. For instance, a
bright star crossing the detector edge can dominate a correlation of image
intensities. In :class:`~astropop.image.register.SourceMatchingRegister`
each selected centroid adds one count to a position histogram. The
:ref:`histogram correlation <astrometry-pair-histogram>` gives an initial
translation using the same principle as the translation stage of the
log-polar matcher [2]_. With camera angle and scale fixed, the search
can skip the rotation and scale stages.

The matcher then pairs nearby stars one-to-one. From each pair it subtracts
the reference position from the moving position. It averages the offsets
within one pixel of the component-wise median. At least three such pairs
are required. The original fractional centroids determine the final shift.

>>> from astropop.image.register import SourceMatchingRegister

>>> # Use the same four stars as in the first example.
>>> tracker = SourceMatchingRegister()
>>> drift = tracker.compute_transform(reference, moving)
>>> print(drift.translation.round(2).tolist())
[-4.0, 3.0]

>>> # Measure offsets for a list without resampling the exposures.
>>> shifts = compute_shift_list(frames, algorithm='source-matching')
>>> print(np.round(shifts, 2).tolist())
[[0.0, 0.0], [-4.0, 3.0]]

Small offsets around a tracking estimate
-----------------------------------------

Use :class:`~astropop.image.register.SmallOffsetRegister` when you have an
estimate of the shift, even if that estimate is zero. Give the predicted
``initial_offset=(dx, dy)`` in reference-to-moving order. The
``search_radius`` limits how far the shift can depart from that prediction
(default 8 pixels). The smaller ``match_radius`` sets how close individual
centroids must be after applying the shift (default 1 pixel).

>>> # The telescope log predicts a shift of three columns left and two rows up.
>>> offsets = compute_shift_list(frames, algorithm='small-offset',
...                              initial_offset=(-3, 2), search_radius=2,
...                              match_radius=0.5, max_control_points=4)
>>> print(np.round(offsets[1], 2).tolist())
[-4.0, 3.0]

The matcher keeps the brightest ``max_control_points`` detections per frame.
Each candidate pair defines a disk of possible shifts centered on the
difference of its two positions. Testing disk centers and boundary crossings
finds the largest number of pairs that can agree on a shift. At each trial
the assignment is one-to-one, so two reference stars cannot claim the same
detection. For equal counts, the fit favors smaller summed squared
separations, then a smaller departure from the prediction. Unmatched
detections do not enter the fit. Keep the star count and search radius
modest in crowded fields to limit the number of overlapping disks.

For a dual-beam exposure, choose a search area that includes plausible
tracking errors and excludes shifts by either sign of the beam separation.
A bright ordinary beam in one exposure can resemble the extraordinary
beam in the next. Check the two beams separately, especially when their
brightness order changes. A lack of common detections can lead to rejection
even if the prediction is accurate.

With ``progressive=True``, the prediction applies to each link. When walking
backward from a middle reference, a steady drift reverses sign. Use a
zero-centered bound that covers both directions or process the two halves
with opposite predictions. The bound applies to the pairwise estimate
before any joint refinement. A supplied SIP moves the search into corrected
pixel coordinates.

Rotation and scale from asterisms
---------------------------------

Choose ``algorithm='asterism-matching'`` when the direction or length of
the separation between stars changes. :class:`~astropop.image.register.AsterismRegister`
uses :class:`~astropop.astrometry.matchers.QuadHashMatcher` to compare
patterns of four stars [3]_. With three to five control points in the
smaller list it uses triangles. The matcher checks how many other stars
agree with each candidate within one pixel and by default fits a similarity
without reflection. The allowed scale range is 0.5 to 2.
A final fit rejects large residuals when enough matched stars remain.

>>> # Apply the full transform to the moving frame.
>>> aligned = register_framedata_list(
...     frames, algorithm='asterism-matching', max_control_points=50,
...     detection_threshold=5, detection_function='segfind')
>>> print(aligned[1].meta['astropop registration'])
asterism-matching

Use several well-separated stars across the field. With only a few stars
the available patterns can be ambiguous. For an example with a known
rotation and scale, see :doc:`../../tutorials/diagnostics/registration_diagnostics`.

Local triangles with Delaunay matching
---------------------------------------

:class:`~astropop.image.register.DelaunayRegister` connects neighboring
centroids in a Delaunay triangulation. Following Pál & Bakos [4]_, it
also considers triangles formed within each star's immediate neighborhood.
This gives a star several ways to vote for its counterpart if a missing
neighbor changes the triangulation.

Dividing the two shorter sides by the longest removes scale. Ordering the
vertices by their opposite sides gives a consistent way to compare the
direction around each triangle. The matcher pairs similar triangles with
the same orientation, then tests pairs of high-vote stars against the
whole field. Like QuadHash, it searches scales from 0.5 to 2 and assumes
the images have the same handedness.

Build a small series of exposures with independent sky noise. The stars
move together, so a single offset should explain each frame.

>>> gy, gx = np.indices((128, 160))
>>> rng = np.random.default_rng(103)
>>> field = rng.uniform([14, 14], [145, 113], (30, 2))

>>> def exposure(dx, dy):
...     pixels = rng.normal(100, 1, gx.shape)
...     for i, (a, b) in enumerate(field):
...         # Move the centroid before sampling the star on the detector.
...         r2 = (gx - a - dx)**2 + (gy - b - dy)**2
...         pixels += (200 + 30*i) * np.exp(-r2 / 4)
...     return FrameData(pixels)

>>> sequence = [exposure(*d) for d in [(0, 0), (4, -3), (-4, 5), (2, 6)]]

>>> # Round only for display. The centroids retain subpixel precision.
>>> offsets = compute_shift_list(sequence, algorithm='delaunay')
>>> print(np.rint(offsets).astype(int).tolist())
[[0, 0], [4, -3], [-4, 5], [2, 6]]

Choosing the geometry of a stellar fit
--------------------------------------

The ``'small-offset'`` matcher fits translation only. For the other stellar
matchers, start with the simplest model that explains offsets across the
detector. Changing ``transform`` affects the fit *after* finding
candidate pairs. For example, a polynomial cannot rescue a failed
translation search in a strongly rotated field.

* ``'translation'`` fits one offset for all stars. This is the default
  for ``'source-matching'``.
* ``'euclidean'`` adds rotation while keeping the pixel scale fixed.
  Use it when the detector rotates and the optics are stable.
* ``'similarity'`` also allows uniform magnification. This is the default
  for ``'asterism-matching'`` and ``'delaunay'``.
* ``'affine'`` allows independent scale changes and shear. Try it when
  the residual displacement increases linearly along one axis.
* ``'polynomial'`` fits two surfaces for the x and y displacements.
  Try it when the residuals curve across the field. Use widely
  distributed control stars and start with ``order=2``.

For an affine or polynomial fit, the two pattern matchers allow four
pixels of initial mismatch to accommodate deviations from a similarity.
The fit rejects large residuals. A polynomial of total degree :math:`d`
has :math:`(d+1)(d+2)/2` terms per axis, evaluated about the detector
center with each axis scaled by half its length. The fit requires at
least one extra star beyond the number of terms, hence 7, 11 or 16
stars for orders 2, 3 or 4, respectively. The 30% agreement rule also
applies. A narrow window can leave the corners poorly constrained.

>>> # Compare a fitted point with its predicted position in exposure 1.
>>> local = SourceMatchingRegister(transform='polynomial', order=2)
>>> mapping = local.compute_transform(sequence[0].data, sequence[1].data)
>>> print(np.rint(mapping([[80., 64.]])).astype(int).tolist())
[[84, 61]]

Check residuals on independent stars near the corners as well as the
center. If the extra terms only improve the stars used in the fit, keep
the simpler model. The numerical inverse assumes mild, smooth distortion
and can fail when extrapolating a high-order fit.

Using a detector calibration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When all exposures share a known distortion, pass an Astropy ``Sip``
object or a ``WCS`` containing SIP [5]_ as ``distortion``. Astropop uses
the SIP pixel correction only. The calibration must correspond to the
actual detector origin, binning and orientation of every input frame.

For a correction :math:`D` and motion :math:`T` in corrected pixels,
the sampling map is :math:`D^{-1}(T(D(x)))`. Thus the output keeps the
reference image's distortion. The inverse is evaluated iteratively using
the forward coefficients, so the optional inverse SIP terms are unnecessary.

>>> from astropy.wcs import Sip

>>> # Illustrate a small radial correction around the FITS reference pixel.
>>> a = np.zeros((4, 4))
>>> a[3, 0] = a[1, 2] = -1e-7
>>> calibration = Sip(a, a.T.copy(), None, None, [80.5, 64.5])

>>> # For observations, replace calibration with the measured detector SIP.
>>> corrected = register_framedata_list(sequence, algorithm='source-matching',
...                                     distortion=calibration)
>>> print(corrected[-1].shape)
(128, 160)

.. _registration-sequences:

Progressive matching and joint refinement
------------------------------------------

Both list functions accept ``progressive=True``. Choose a reference near
the middle of a long drift to shorten the chains. Astropop walks outward
in each direction, matching each exposure to the last successful one.
For example, starting at frame 1, the map to frame 3 is
:math:`T_{2\to3}(T_{1\to2}(x))`. This preserves rotation, scale and
spatially varying displacements. Each original image is sampled only once.

>>> # The offsets are now relative to exposure 1, including exposure 0.
>>> offsets = compute_shift_list(sequence, algorithm='source-matching',
...                              ref_image=1, progressive=True)
>>> print(np.rint(offsets).astype(int).tolist())
[[-4, 3], [0, 0], [-8, 8], [-2, 9]]

Each link can introduce error. Progressive cross-correlation emits a
warning because a small bias at each step can become a large drift.
Increasing ``upsample_factor`` improves peak sampling. A good chain can
locate a frame entirely outside the reference footprint, in which case
its registered image contains only masked fill pixels.

For stellar matches, ``bundle_adjustment=True`` refines the direct or
progressive solution using repeated observations of the same stars.
Astropop projects detections into a common plane and connects mutual
nearest neighbors within 1.5 pixels, including stars absent from the
reference. A weighted least-squares fit then solves for a position per
star and a transform per exposure, holding the reference fixed [6]_.
Large residuals receive less weight. This costs an additional solve and
relies on reliable initial matches. Use it when a star appears in several
overlapping images and pairwise errors accumulate.

>>> aligned_series = register_framedata_list(
...     sequence, algorithm='source-matching', ref_image=1,
...     progressive=True, bundle_adjustment=True)
>>> print(len(aligned_series))
4

Use ``bundle_adjustment='shared'`` to estimate one detector correction
from a dithered sequence when no SIP calibration is available. It fits
polynomial terms of degree 2 through ``order`` in common, with separate
translations or similarities for each exposure. Sample different parts
of the detector in both axes. Pure drift along one line can leave some
coefficients undetermined.

>>> # Fit the common distortion using the two-dimensional dither pattern.
>>> offsets = compute_shift_list(sequence, algorithm='source-matching',
...                              bundle_adjustment='shared', order=2)
>>> print(np.rint(offsets).astype(int).tolist())
[[0, 0], [4, -3], [-4, 5], [2, 6]]

The default ``bundle_adjustment=False`` keeps the pairwise estimates.
Neither joint mode supports ``'euclidean'`` or cross-correlation. Use ``True``
for joint fitting with a known SIP. If the joint fit fails, the
default is to raise an error. With ``skip_failure=True`` Astropop logs
the failure and retains the successful pairwise estimates.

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
contain common features despite the expected motion. All five methods support
windows. Source detection and background estimation use only the selected
pixels. Cross-correlation requires real-space input when a window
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
``compute_transform`` to obtain the full transform. For a polynomial,
SIP or shared distortion map, the shift is the displacement at the detector
center and the angle describes the local direction of the x axis there.
The :doc:`../../tutorials/diagnostics/registration_diagnostics` example covers
rotation, scale, coordinate correction with ``transform.inverse`` and a valid-footprint check.

Methods: ``compute_transform``, ``register_image`` and ``register_framedata``
-----------------------------------------------------------------------------

Create :class:`~astropop.image.register.CrossCorrelationRegister`,
:class:`~astropop.image.register.SourceMatchingRegister`,
:class:`~astropop.image.register.SmallOffsetRegister`,
:class:`~astropop.image.register.DelaunayRegister` or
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

``compute_transform`` leaves both arrays unchanged. Linear models return
a scikit-image transform. Nonlinear models return a callable map with
the same ``mapping(xy)`` and ``mapping.inverse(xy)`` conventions for
arrays of shape ``(N, 2)``. A single matrix cannot represent these maps.

``register_image`` returns the aligned NumPy array, a boolean mask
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
Rotation, scale and distortion can still leave invalid regions inside
the cropped image. Check output masks when selecting pixels for further
analysis.

Cross-correlation ignores masks during estimation. All stellar matchers
pass the image masks to background estimation and the built-in detectors.
Custom detectors receive only their configured arguments.
Registration resamples the moving-image mask with nearest-neighbor
interpolation and marks out-of-bounds pixels. The identical-image shortcut returns the unchanged image with an empty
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

.. _registration-benchmark:

Measured performance and accuracy
---------------------------------

The following benchmark compares the three original methods on noisy
1024 × 1024 images of the Gaia DR3 field around Barnard's star. It uses the
catalog and photometric model described in the
:doc:`astrometry benchmark <../astrometry/algorithms_benchmark>`, with
independent noise in each exposure. Cross-correlation is measured at
upsampling factors 1, 10 and 100. The source methods use their default
``segfind`` detector, five-sigma threshold and 50 control points.

Each method receives the same five pairs per scenario. Every pair has a
separate seeded noise realization. Both a full image and a centered
512 × 512 estimation window are measured. All transforms apply to the
full image. The benchmark measures two operations with one untimed warm-up.

* ``compute_transform`` includes source detection and background estimation
  for the source methods. It includes correlation and subpixel refinement
  for the pixel method.
* ``register_image`` includes transform estimation, full-image cubic
  resampling, mask transformation and fill-value calculation. It does not
  include constructing or updating a ``FrameData`` object.

The plotted times are medians across the five pairs. Image creation, catalog
access and geometric scoring are outside the timers. This run used Linux,
an Intel Core i7-9750H, Python 3.14, NumPy 2.5.4, Astropy 8.0.2,
Photutils 3.1.1, one BLAS/OpenMP thread, and the native QuadHash extension.
The timings describe this field and machine.

.. plot::
    :include-source: false
    :alt: Full-frame and central-window times for transform estimation and complete image registration.
    :caption: Translation scenario. A window reduces estimation work. Registering the full image still requires interpolation and mask propagation.

    import csv
    import numpy as np
    import matplotlib.pyplot as plt

    with open('registration_benchmark.csv') as stream:
        rows = list(csv.DictReader(stream))

    methods = ['Correlation 1', 'Correlation 10', 'Correlation 100', 'Source matching', 'QuadHash']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout='constrained')
    y = np.arange(len(methods))
    for ax, key, title in zip(axes, ['Estimate_ms', 'Register_ms'],
                              ['Estimate transform', 'Register image and mask']):
        for region, offset in [('Full', -.18), ('512 square', .18)]:
            selected = [next(r for r in rows if r['Case'] == 'translation'
                             and r['Method'] == m and r['Region'] == region) for m in methods]
            ax.barh(y + offset, [float(r[key]) for r in selected], height=.34, label=region)
        ax.set(xlabel='Median wall time (ms)', title=title)
        ax.grid(axis='x', alpha=.2)
    axes[0].set_yticks(y, methods)
    axes[0].invert_yaxis()
    axes[1].legend()

The translation case took 339 ms for full-image correlation at upsampling
100, 509 ms for source matching, and 413 ms for QuadHash. A central window
reduced those complete registration times to 218, 263 and 323 ms. Estimation
alone improved more, since the interpolation still covers the full image.
The source methods pay for detecting stars in both exposures on every call.

In the rotation/scale case, full-image QuadHash had a 0.014-pixel 95th
percentile error. Translation-only source matching rejected all five pairs.
Correlation returned a result for each pair, with roughly 27-pixel field
errors at upsampling 100. These outcomes follow the fitted motion models.

The sky gradient did not move the correlation peak in this bright-star
field. That result does not establish gradient tolerance for fainter fields
or other background structures.

What the simulations test
^^^^^^^^^^^^^^^^^^^^^^^^^

The five scenarios isolate different assumptions.

* ``translation`` shifts the ideal star positions by (+7.25, −4.5) pixels.
* ``sky-gradient`` adds a background that rises from 100 to 600 electrons
  per pixel along the moving image's x axis, with the same translation.
* ``rotation-scale`` rotates by 1.5 degrees around the detector center,
  increases the scale by 1%, then applies the same translation.
* ``distorted-drift`` applies the small translation before a fixed radial
  cubic distortion in each exposure. Its displacement reaches 5 arcsec,
  or 14.75 pixels, at the ideal corner positions.
* ``bright-exit`` moves by (+65, +65) ideal pixels with the same distortion.
  Only the brightest star is relocated to ideal pixel (970, 970) initially,
  so it leaves the detector between exposures. Its flux is unchanged.

Stars are rendered directly at the resulting positions using Moffat stamps
with four-pixel FWHM, independent Poisson noise and four electrons RMS read
noise. The simulation has no saturation, cosmic rays, defective pixels or
polarimetric splitting. The synthetic distortion represents an amplitude
reported for SPARC4, as discussed in the astrometry benchmark. It is not a
calibration of any particular camera.

The returned transform maps reference coordinates into the moving image.
We compare that prediction with the known motion on a 33 × 33 grid, keeping
only points inside both detector footprints. ``Center_px`` is the error
at the ideal optical center, ``P95_px`` the 95th percentile grid error,
and ``Max_px`` the largest grid error. The saved values are medians across
the pairs for which a finite transform was returned. ``Returned`` counts
these pairs, regardless of their error. A returned transform can be wrong.
An exception contributes to the failure count and the CSV's ``Errors``
column. A method that rejects every pair has undefined timings and errors.

.. plot::
    :include-source: false
    :alt: Center and full-field registration errors for rotation, distortion, and the departure of a dominant star.
    :caption: Filled markers show center error and open markers show 95th percentile field error. A cross at the right edge marks an estimator that rejected all five pairs. Values below 0.001 pixel are placed at that plotting limit. Both regions are scored across the same full-image overlap.

    import csv
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, NullFormatter

    with open('registration_benchmark.csv') as stream:
        rows = list(csv.DictReader(stream))

    methods = ['Correlation 1', 'Correlation 10', 'Correlation 100', 'Source matching', 'QuadHash']
    cases = [('rotation-scale', 'Rotation and scale'), ('distorted-drift', 'Distorted small drift'),
             ('bright-exit', 'Bright star leaves')]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True, layout='constrained')
    for ax, (case, title) in zip(axes, cases):
        for region, offset, color in [('Full', -.16, 'C0'), ('512 square', .16, 'C1')]:
            for i, method in enumerate(methods):
                row = next(r for r in rows if r['Case'] == case and r['Method'] == method and r['Region'] == region)
                if row['Returned'].split('/')[0] == '0':
                    ax.plot(.96, i + offset, marker='x', color=color, transform=ax.get_yaxis_transform())
                    continue
                for key, face in [('Center_px', color), ('P95_px', 'none')]:
                    ax.plot(max(.001, float(row[key])), i + offset, marker='o',
                            markerfacecolor=face, markeredgecolor=color, linestyle='none')
        ax.set(xscale='log', xlabel='Geometric error (pixel)', title=title)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis='x', alpha=.2)
    axes[0].set_xlim(.003, 60)
    axes[1].set_xlim(.01, 1)
    axes[2].set_xlim(.01, 1000)
    axes[0].set_yticks(np.arange(len(methods)), methods)
    axes[0].invert_yaxis()
    handles = [Line2D([], [], color=c, marker='o', linestyle='none', label=r)
               for r, c in [('Full', 'C0'), ('512 square', 'C1')]]
    fig.legend(handles=handles, loc='outside upper center', ncol=2)

When the dominant star left the detector, full-image correlation at
upsampling 100 returned a center error of 557.50 pixels. The central-window
error was 0.35 pixels for correlation, 0.16 for source matching and 0.18 for
QuadHash. Their respective full-field 95th-percentile errors remained 2.42,
2.61 and 2.67 pixels.

A window can prioritize accurate alignment near the center when the
brightest star samples a different local displacement or disappears.
The remaining edge residuals are expected when detector-fixed distortion
makes the relative mapping nonlinear. Increasing correlation upsampling
refines the peak position, but cannot supply the missing rotation, scale
or spatial distortion model. Choose the model from the residuals across
the region relevant to the measurement.

Reproduce the comparison
^^^^^^^^^^^^^^^^^^^^^^^^

Download both scripts to the same directory. The shared script handles
Gaia access and the field configuration. No external solver or indexes are
needed for registration. The catalog CSV is reused on
later runs. Building the documentation uses only the saved results.

* :download:`benchmark_registration.py <../../../benchmark/benchmark_registration.py>`
* :download:`benchmark_astrometry.py <../../../benchmark/benchmark_astrometry.py>`
* :download:`All measured configurations and failures <registration_benchmark.csv>`

.. code-block:: console

    $ export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    $ python benchmark_registration.py --catalog barnard.csv --repeats 5 --output registration.csv

References
----------

.. [1] Guizar-Sicairos, M., Thurman, S. T., & Fienup, J. R. (2008), "Efficient
   subpixel image registration algorithms", Optics Letters, 33(2), 156,
   :doi:`10.1364/OL.33.000156`, :bibcode:`2008OptL...33..156G`.
.. [2] Bertin (2006), Automatic Astrometric and Photometric Calibration
   with SCAMP, :bibcode:`2006ASPC..351..112B`.
.. [3] Lang et al. (2010), Astrometry.net, :doi:`10.1088/0004-6256/139/5/1782`.

.. [4] Pál & Bakos (2006), `Astrometry in Wide-field Surveys
   <https://arxiv.org/abs/astro-ph/0609658>`_.
.. [5] Shupe et al. (2005), The SIP Convention, :bibcode:`2005ASPC..347..491S`.
.. [6] Saunders (2024), `Astrometric Calibration in the LSST Pipeline
   <https://dmtn-266.lsst.io/DMTN-266.pdf>`_, Rubin Observatory, DMTN-266.

Reference/API
-------------

.. automodapi:: astropop.image.register
    :no-inheritance-diagram:


.. currentmodule:: None
