.. include:: ../../references.txt

CCD image processing
====================

:mod:`astropop.image.processing` supplies ``subtract_bias``, ``subtract_dark``,
``flat_correct`` and ``gain_correct`` for calibration arithmetic, ``trim_image``
for cropping, and ``cosmics_lacosmic`` for cosmic-ray cleaning. Each function
accepts image inputs through FrameData conversion and returns a FrameData.
The arithmetic functions accept ``inplace=True`` to update the science frame;
their examples below use the default independent result.

This module applies supplied calibrations; it does not select observations or
estimate masters. For that complete process, see
:doc:`../../tutorials/ccd_reduction/science_reduction`. The sections below explain the numerical
steps, options and returned image information.

The additive bias/dark and multiplicative flat model is described in Astropy's
`CCD calibration overview
<https://www.astropy.org/ccd-reduction-and-photometry-guide/v/dev/notebooks/01-05-Calibration-overview.html>`_.
The functions below implement individual arithmetic steps in that model;
the application must supply compatible masters, exposure information and a
detector-appropriate uncertainty model.

Bias, dark, and flat correction
-------------------------------

The ``subtract_bias`` function
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``subtract_bias(image, master_bias)`` computes :math:`C=I-B`, where :math:`I`
is the science image and :math:`B` the supplied master bias. Pixel geometry and
units must be compatible. Enabled standard uncertainties propagate using the
independent-input rule :math:`\sigma_C^2=\sigma_I^2+\sigma_B^2`.

Subtract a uniform 100 ADU bias from a 1200 ADU image::

    >>> import numpy as np
    >>> from astropop.framedata import FrameData
    >>> from astropop.image.processing import subtract_bias, subtract_dark, flat_correct

    >>> science = FrameData(np.full((4, 4), 1200.), unit='adu', uncertainty=5.)
    >>> bias = FrameData(np.full((4, 4), 100.), unit='adu', uncertainty=1.)
    >>> dark = FrameData(np.full((4, 4), 10.), unit='adu', uncertainty=0.5)
    >>> corrected = subtract_bias(science, bias)

    >>> print(f'Bias-subtracted pixel: {corrected.data[0, 0]:.0f} {corrected.unit}')
    Bias-subtracted pixel: 1100 adu

The ``subtract_dark`` function
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``subtract_dark`` scales a supplied bias-corrected master dark by
``image_exposure / dark_exposure`` and subtracts it:

.. math::

    C = I - \frac{t_I}{t_D}D.

Exposure values are explicit arguments, not inferred from headers. Supply a
nonzero dark exposure and use the same time unit for both arguments. A ten-ADU
dark measured in ten seconds removes twenty ADU from a twenty-second image::

    >>> # Scale the 10-second dark to the science exposure's 20 seconds.
    >>> corrected = subtract_dark(corrected, dark, dark_exposure=10, image_exposure=20)

    >>> print('corrected.data:', np.round(corrected.data, 6))
    corrected.data: [[1080. 1080. 1080. 1080.]
     [1080. 1080. 1080. 1080.]
     [1080. 1080. 1080. 1080.]
     [1080. 1080. 1080. 1080.]]

Master construction and exposure-group selection are demonstrated in
:doc:`../../tutorials/ccd_reduction/dark_correction`. The scaling assumes a dark signal
proportional to exposure time; the function does not fit a temperature or
nonlinearity model.

The ``flat_correct`` function
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``flat_correct`` divides by a master flat. With ``min_value`` it first replaces
smaller flat values by that lower bound; this is a clamp, not a mask. With
``norm_value`` it divides the flat by that explicitly supplied normalization
value. Neither option estimates a normalization automatically. With a supplied
normalization :math:`n`, the calculation is :math:`C=I/(F/n)` after any lower
bound has been applied to :math:`F`. The master flat is copied before these
changes::

    >>> flat = FrameData(np.full((4, 4), 2.))
    >>> calibrated = flat_correct(corrected, flat, norm_value=2.)

    >>> print('calibrated.data:', np.round(calibrated.data, 6))
    calibrated.data: [[1080. 1080. 1080. 1080.]
     [1080. 1080. 1080. 1080.]
     [1080. 1080. 1080. 1080.]
     [1080. 1080. 1080. 1080.]]
    >>> print('str(calibrated.unit):', str(calibrated.unit))
    str(calibrated.unit): adu

Choose a dimensionless normalized flat to preserve the science unit. A flat
with a physical unit changes the output unit according to division.

.. plot::
    :include-source: false
    :alt: Raw stellar field, the same field after bias and dark subtraction, the normalized flat with a sensitivity gradient and dust shadow, and the final corrected field.
    :caption: A synthetic field corrected with subtract_bias, subtract_dark and flat_correct. The ideal bias and bias-corrected dark are known here; the dark is scaled from 10 to 20 seconds. The flat is dimensionless and normalized by its median. The three ADU panels share display limits; bright cores exceed the displayed range but are not saturated in the data.

    import matplotlib.pyplot as plt
    import numpy as np
    from astropop.framedata import FrameData
    from astropop.image.processing import subtract_bias, subtract_dark, flat_correct

    y, x = np.indices((96, 96))
    signal = 100 + 400 * np.exp(-((x - 40)**2 + (y - 53)**2) / (2 * 3**2))
    signal += 250 * np.exp(-((x - 72)**2 + (y - 22)**2) / (2 * 3**2))
    bias = FrameData(100 + 0.4 * x + 3 * np.sin(y / 7), unit='adu')
    dark = FrameData(5 + 0.03 * y, unit='adu')
    response = (0.7 + 0.6 * x / 95) * (1 - 0.18 * np.exp(
        -((x - 28)**2 + (y - 28)**2) / (2 * 10**2)))
    response /= np.median(response)
    flat = FrameData(response)
    rng = np.random.default_rng(42)

    # Simulate a science exposure twice as long as the dark master.
    raw = FrameData(bias.data + 2 * dark.data + response * signal
                    + rng.normal(0, 2, x.shape), unit='adu')
    subtracted = subtract_dark(subtract_bias(raw, bias), dark,
                               dark_exposure=10, image_exposure=20)
    corrected = flat_correct(subtracted, flat)
    panels = [(raw.data, 'Raw: offset + dark + response', 'ADU', 80, 300),
              (subtracted.data, 'Bias and scaled dark subtracted', 'ADU', 80, 300),
              (flat.data, 'Normalized flat response', 'Dimensionless', 0.65, 1.35),
              (corrected.data, 'After flat correction', 'ADU', 80, 300)]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout='constrained')
    for ax, (pixels, title, unit, low, high) in zip(axes.flat, panels):
        image = ax.imshow(pixels, origin='lower', cmap='viridis', vmin=low, vmax=high)
        fig.colorbar(image, ax=ax, label=unit, shrink=0.8,
                     extend='max' if unit == 'ADU' else 'neither')
        ax.set(title=title, xlabel='x (pixel)', ylabel='y (pixel)')

The residual gradient and dust shadow after subtraction are multiplicative
response effects, so they remain until division by the flat. The final sky is
approximately uniform, with the supplied random noise still present. These
ideal calibration inputs demonstrate the operations, not the accuracy of
masters estimated from a finite observing run. Follow
:doc:`../../tutorials/ccd_reduction/master_bias` and :doc:`../../tutorials/ccd_reduction/master_flat` to build
masters from exposures.

Gain and uncertainty handling
-----------------------------

``gain_correct(image, gain)`` multiplies the image by the supplied gain. A
quantity such as ``2 * u.electron / u.adu`` converts ADU to electrons; a bare
number only changes numerical values. An uncertain gain can be supplied as a
``QFloat``. These arithmetic corrections propagate independent input errors
through :func:`~astropop.image.imarith.imarith`; they do not add a detector noise
model when uncertainties are missing.

For a bias-subtracted single exposure in ADU, a simple detector model is
``variance_adu = max(signal_adu, 0) / gain_e_per_adu + (read_noise_e / gain_e_per_adu)**2``.
This assumes independent Poisson photoelectrons and Gaussian read noise, treats
gain as exact, and excludes master-frame uncertainty. Supply that uncertainty
explicitly before converting the image to electrons::

    >>> from astropy import units as u
    >>> from astropop.image.processing import gain_correct

    >>> gain_e_per_adu, read_noise_e = 2., 4.
    >>> signal_adu = np.array([[1000.]])

    >>> # Express both Poisson noise and read noise in ADU before adding variances.
    >>> sigma_adu = np.sqrt(np.maximum(signal_adu, 0) / gain_e_per_adu
    ...                     + (read_noise_e / gain_e_per_adu)**2)
    >>> measured_signal = FrameData(signal_adu, unit='adu', uncertainty=sigma_adu)
    >>> electrons = gain_correct(measured_signal, gain_e_per_adu * u.electron / u.adu)

    >>> print(f'Signal: {electrons.data[0, 0]:.0f} {electrons.unit}')
    Signal: 2000 electron
    >>> print(f'Standard uncertainty: {electrons.uncertainty[0, 0]:.2f} {electrons.unit}')
    Standard uncertainty: 44.90 electron

Clipping negative signal to zero in this variance estimate does not change the
image pixels. Include sky photoelectrons in the Poisson term even if a later
step subtracts the sky. Add the appropriate calibration variances for actual
observations; gain conversion itself only multiplies existing values/errors.

Bias, dark, flat, and gain corrections preserve the first image's header and
add correction provenance, but currently use ``merge_flags='no_merge'`` and
delegate to ``imarith``. Consequently:

- Their results have zero flags when flag storage is enabled, and input masks
  do not exclude pixels from the calculations. Retain or merge quality flags
  explicitly (or call ``imarith`` with the desired flag strategy) when input
  flags must be preserved.
- Any attached ``wcs`` is cleared by these four routines (even when
  ``inplace=True``), unlike ``trim_image`` (which slices WCS) and
  ``cosmics_lacosmic`` (which preserves it).

Configure optional-array settings before loading frames; see
:ref:`optional-frame-arrays`.

Low flat response and quality maps
----------------------------------

A zero response cannot be inverted scientifically. Clamping a normalized flat
can keep intermediate divisions finite, but the affected pixels still need a
quality policy. This illustrative threshold of 0.1 rejects both the low-response
and zero-response pixels and explicitly restores the merged flags::

    >>> from astropop.framedata import PixelMaskFlags as F

    >>> exposure = FrameData([[100., 100., 100.]], unit='adu')
    >>> response = FrameData([[1., 0.02, 0.]])
    >>> response.add_flags(F.MASKED | F.BAD, where=response.data < 0.1)

    >>> # Retain the reason bits explicitly across the calibration helper.
    >>> quality = np.bitwise_or(exposure.flags, response.flags)
    >>> divided = flat_correct(exposure, response, min_value=0.1)

    >>> # A denominator floor avoids extreme values; the saved flags still exclude defects.
    >>> divided.flags = quality

    >>> print('Finite intermediate values:', divided.data.tolist())
    Finite intermediate values: [[100.0, 1000.0, 1000.0]]
    >>> print('Excluded pixels:', divided.mask.tolist())
    Excluded pixels: [[False, True, True]]
    >>> print('Original response:', response.data.tolist())
    Original response: [[1.0, 0.02, 0.0]]

Do not use the finite values at excluded pixels as repaired measurements.
Choose response limits using the actual detector; inspect nonfinite responses
too. See :doc:`../../tutorials/diagnostics/quality_propagation` for defects in both science and masters,
and full reason-bit persistence. ``min_value`` alone does not mark a mask or
update the uncertainty model for clamped flat values.

Cropping an image
------------------

``trim_image`` uses ``x_slice`` for columns and ``y_slice`` for rows, following
Python's zero-based, stop-exclusive slicing. It crops data, uncertainties, and
flags together and slices an existing WCS::

    >>> from astropop.image.processing import trim_image

    >>> trimmed = trim_image(calibrated, x_slice=slice(1, 3), y_slice=slice(0, 3))

    >>> trimmed.shape
    (3, 2)

Cosmic-ray cleaning with ``cosmics_lacosmic``
---------------------------------------------

``cosmics_lacosmic(frame, inplace=False, **lacosmic_kwargs)`` detects sharp
cosmic-ray events and replaces their pixels using Astroscrappy's implementation
of L.A.Cosmic [1]_. The Laplacian emphasizes edges on the pixel scale; a noise
estimate distinguishes significant events, while a fine-structure comparison
helps distinguish cosmic rays from resolved stellar cores. This is a spatial
single-exposure method, unlike rejecting outliers across aligned exposures
with :doc:`imcombine`.

Inputs, detector model and tuning
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The wrapper passes the pixel array to
`astroscrappy.detect_cosmics
<https://astroscrappy.readthedocs.io/en/latest/api/astroscrappy.detect_cosmics.html>`_.
It does not infer detector parameters from FITS headers or FrameData units.
For pixels in ADU, pass ``gain`` in electrons/ADU and ``readnoise`` in electrons;
for electrons, use ``gain=1``. Keep the sky contribution in the noise model.

.. list-table:: Common Astroscrappy options forwarded by the wrapper
    :header-rows: 1
    :widths: 24 76

    * - Option
      - Purpose
    * - ``sigclip``, ``sigfrac``
      - Detection threshold and the relative threshold for neighboring pixels.
        Lower thresholds admit more detections, including false positives.
    * - ``objlim``
      - Contrast against fine structure. Increase it if stellar cores are
        incorrectly detected.
    * - ``satlevel``
      - Saturation threshold in electrons, used to protect saturated sources.
    * - ``niter``
      - Number of detection/cleaning iterations.
    * - ``fsmode``
      - ``'median'`` builds fine structure with median filters;
        ``'convolve'`` uses a PSF kernel configured with ``psfmodel``,
        ``psffwhm`` or ``psfk``.
    * - ``cleantype``
      - ``'median'`` uses an unmasked median, ``'medmask'`` a masked median,
        ``'meanmask'`` a masked mean, and ``'idw'`` inverse-distance interpolation.

Pass ``inmask=frame.mask`` explicitly to protect existing bad pixels: FrameData's
mask is not forwarded automatically. Likewise, a stored uncertainty is not
forwarded automatically as a variance model; supply ``invar`` explicitly when
appropriate, in squared input-count units. A background-subtracted or
flat-corrected image needs a noise model consistent with those operations;
changing a threshold is not a substitute for supplying detector information.

Returned pixels, flags and uncertainties
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The returned FrameData contains the cleaned pixel array. At detected positions,
it adds ``PixelMaskFlags.COSMIC_RAY | PixelMaskFlags.INTERPOLATED`` when flag
storage is enabled. It does **not** add ``MASKED`` or recompute uncertainties.
The ``satlevel`` option does not populate FrameData's ``SATURATED`` bit.
``inplace=False`` keeps the input frame; ``inplace=True`` updates it. A Boolean
selection of the detected pixels is available through
``cleaned.mask_flags(PixelMaskFlags.COSMIC_RAY)``.

This small example makes the replacement and its two status bits visible::

    >>> from astropop.image.processing import cosmics_lacosmic

    >>> pixels = np.full((32, 32), 100.)
    >>> pixels[16, 16] = 10000.
    >>> event = FrameData(pixels, unit='adu', uncertainty=4.)
    >>> cleaned = cosmics_lacosmic(event, gain=1., readnoise=4., niter=1)

    >>> print(f'Cleaned pixel: {cleaned.data[16, 16]:.1f} ADU')
    Cleaned pixel: 100.0 ADU
    >>> print('Cosmic-ray flag:', cleaned.mask_flags(F.COSMIC_RAY)[16, 16])
    Cosmic-ray flag: True
    >>> print('Interpolation flag:', cleaned.mask_flags(F.INTERPOLATED)[16, 16])
    Interpolation flag: True
    >>> print('Excluded from later combination:', cleaned.mask[16, 16])
    Excluded from later combination: False

Choose explicitly whether to use an interpolated value or set ``MASKED`` to
exclude it from a later operation. Merely setting ``COSMIC_RAY`` records the
reason; it does not exclude the replacement. See :doc:`../framedata/flags`
for the distinction between a reason bit and an exclusion mask.

Effect on stellar aperture photometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A hit inside a stellar aperture adds counts and makes the measured magnitude
too bright. A hit inside its sky annulus can instead raise the estimated sky
and reduce the measured stellar flux, depending on the sky estimator's
outlier rejection. Cleaning estimates a replacement from surrounding pixels;
it cannot recover an independent observation of a stellar core hidden by a hit.

The example below injects one event inside a resolved star's aperture and
another on blank sky. It holds the aperture centers, radii and sky estimator
fixed when comparing the untouched, contaminated and cleaned arrays. Two
unaffected stars provide controls. The simulated image has Poisson and read
noise; the original noisy image is known only because this is a simulation.

.. plot::
    :include-source: false
    :alt: A simulated stellar aperture before a cosmic ray, after contamination and after L.A.Cosmic cleaning, with detected-pixel map, a row profile and aperture-flux biases for the affected star and two controls.
    :caption: The same noisy realization is used before and after adding sharp events, so the contamination and cleaning effects can be measured directly. Cleaning approximates the missing stellar signal from neighboring pixels; it is not an independent measurement of those pixels. Flux bias is measured against the untouched noisy image, not a noiseless or fitted star model.

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.visualization import simple_norm
    from matplotlib.patches import Circle
    from astropop.framedata import FrameData, PixelMaskFlags as F
    from astropop.image.processing import cosmics_lacosmic
    from astropop.photometry import aperture_photometry

    rng = np.random.default_rng(2026)
    yy, xx = np.indices((96, 96))
    positions = np.array([[48., 48.], [23., 67.], [73., 23.]])
    expected = np.full((96, 96), 100.)
    for (x, y), peak in zip(positions, [1600., 700., 500.]):
        expected += peak * np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * 2.2**2))

    # One electron per ADU makes the Poisson and read-noise scales explicit.
    untouched = rng.poisson(expected).astype(float) + rng.normal(0, 4, expected.shape)
    damaged = untouched.copy()
    damaged[49, 51] += 20000  # A sharp event inside the first star's aperture.
    damaged[49, 52] += 6000
    damaged[16, 16] += 14000  # An isolated event on the sky.
    frame = FrameData(damaged, unit='adu', uncertainty=np.sqrt(expected + 4**2))
    cleaned = cosmics_lacosmic(frame, gain=1., readnoise=4., sigclip=4.5,
                               objlim=5., satlevel=60000., niter=4)
    detected = cleaned.mask_flags(F.COSMIC_RAY)

    # Hold radii, centers and sky estimator fixed across all three images.
    fluxes = []
    for pixels in (untouched, damaged, cleaned.data):
        photometry = aperture_photometry(
            pixels, positions[:, 0], positions[:, 1], r=6., r_ann=(10., 15.),
            gain=1., bkg_error=np.sqrt(100 + 4**2), bkg_method='median')
        fluxes.append(np.asarray(photometry['flux']))
    fluxes = np.asarray(fluxes)
    bias = 100 * (fluxes[1:] / fluxes[0] - 1)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    norm = simple_norm(untouched[35:62, 35:62], 'asinh', vmin=70, vmax=2200)
    for ax, pixels, title in zip(axes[0], [untouched, damaged, cleaned.data],
                                 ['Before the hit', 'Contaminated', 'L.A.Cosmic cleaned']):
        shown = ax.imshow(pixels, origin='lower', cmap='gray', norm=norm)
        ax.set(xlim=(35.5, 61.5), ylim=(35.5, 61.5), title=title,
               xlabel='x (pixel)', ylabel='y (pixel)')
        ax.add_patch(Circle(positions[0], 6, fill=False, ec='cyan', lw=1.5))
    fig.colorbar(shown, ax=list(axes[0]), label='Signal (ADU)', shrink=0.75,
                 extend='max')

    # Flag locations and the stellar aperture show what was actually replaced.
    axes[1, 0].imshow(detected, origin='lower', cmap='Blues', vmin=0, vmax=1)
    for (x, y), label in zip(positions, ['Hit star', 'Control A', 'Control B']):
        axes[1, 0].add_patch(Circle((x, y), 6, fill=False, ec='C1'))
        axes[1, 0].annotate(label, (x, y), xytext=(7, 8),
                            textcoords='offset points', fontsize=8)
    axes[1, 0].set(title=f'Detected cosmic-ray pixels: {detected.sum()}',
                   xlabel='x (pixel)', ylabel='y (pixel)')

    for pixels, label, style in zip([damaged, untouched, cleaned.data],
                                    ['Contaminated', 'Before hit', 'Cleaned'],
                                    ['C3-', 'k-', 'C0--']):
        axes[1, 1].plot(np.arange(39, 60), pixels[49, 39:60], style, label=label)
    axes[1, 1].set(title='Row through the event (y = 49)',
                   xlabel='x (pixel)', ylabel='Signal (ADU)')
    axes[1, 1].legend(fontsize='small')

    # Unaffected control stars should retain their aperture fluxes.
    for delta, changes, label, color in zip([-0.18, 0.18], bias,
                                           ['Contaminated', 'Cleaned'], ['C3', 'C0']):
        bars = axes[1, 2].bar(np.arange(3) + delta, changes, width=0.36,
                              label=label, color=color)
        labels = [f'{value:.2f}%' if abs(value) >= 0.005 else '0%' for value in changes]
        axes[1, 2].bar_label(bars, labels=labels, padding=3, fontsize=8)
    axes[1, 2].axhline(0, color='0.3', lw=0.8)
    axes[1, 2].set(xticks=np.arange(3), xticklabels=['Hit star', 'Control A', 'Control B'],
                   ylabel='Aperture-flux bias (%)', title='Effect on stellar photometry')
    axes[1, 2].margins(y=0.2)
    axes[1, 2].legend(fontsize='small')


Inspect both the detection mask and stellar-flux changes when tuning the
cleaning. Undersampled stars, saturated cores and blends can be mistaken for
cosmic rays; false detections remove real source signal. The original stored
uncertainty remains attached to a replaced pixel and does not include
interpolation error or covariance. Aperture-photometry errors calculated from
the cleaned pixels also do not automatically account for that reconstruction.
Keep the flags, inspect affected apertures and compare uncontaminated exposures
when assessing a real measurement.

Every routine defaults to returning a separate frame. ``inplace=True`` updates
the supplied FrameData; conversion of other supported input types still
creates a FrameData. Record calibration choices outside the library when
reproducibility requires more than the stored correction keywords.

Overscan subtraction and detector nonlinearity correction are outside these
convenience routines. Apply the instrument's calibrated correction and propagate
its uncertainties at the appropriate stage. Use the same overscan, trimming,
readout and linearity conventions for masters and science; do not interpret
bias subtraction as a replacement for those detector-specific steps.


References
----------

.. [1] van Dokkum, P. G. (2001), "Cosmic-Ray Rejection by Laplacian Edge
   Detection", Publications of the Astronomical Society of the Pacific,
   113(789), 1420-1427, :doi:`10.1086/323894`, :bibcode:`2001PASP..113.1420V`.


Reference/API
-------------

.. automodapi:: astropop.image.processing
    :no-inheritance-diagram:


.. currentmodule:: None
