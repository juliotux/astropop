Construct and apply a master dark
=================================

Build a bias-subtracted master from equal-duration dark exposures, scale it to
a science exposure and save the corrected image. This example combines
FrameData, image combination and the processing functions. The simple
``subtract_dark`` interface is described in :doc:`../../modules/image/processing`.

Prepare small example inputs::

    >>> import numpy as np
    >>> from astropop.framedata import FrameData
    >>> from astropop.image.processing import subtract_bias, subtract_dark

    >>> science = FrameData(np.full((4, 4), 1200.), unit='adu')
    >>> bias = FrameData(np.full((4, 4), 100.), unit='adu')

Select, subtract and combine dark exposures
-------------------------------------------

Construct the dark from exposures with a common duration before scaling it.
For this small example the master bias is already available and all raw darks
were taken for ten seconds at the science detector's settings::

    >>> from astropop.image import imcombine

    >>> raw_darks = [FrameData(np.full((4, 4), value), unit='adu',
    ...                        meta={'EXPTIME': 10.}) for value in (109., 110., 111.)]
    >>> dark_times = np.array([frame.meta['EXPTIME'] for frame in raw_darks])
    >>> if not np.all(np.isfinite(dark_times) & (dark_times > 0)) or not np.all(dark_times == dark_times[0]):
    ...     raise ValueError('Select dark frames with one finite positive exposure duration.')

    >>> # Remove bias before combining, so exposure scaling affects only the dark signal.
    >>> master_dark = imcombine([subtract_bias(frame, bias) for frame in raw_darks],
    ...                         method='median')
    >>> master_dark.meta['EXPTIME'] = float(dark_times[0])
    >>> dark_subtracted = subtract_dark(subtract_bias(science, bias), master_dark,
    ...                                 dark_exposure=master_dark.meta['EXPTIME'],
    ...                                 image_exposure=20.)

    >>> print(f'Master dark: {master_dark.data[0, 0]:.1f} ADU in {dark_times[0]:.0f} s')
    Master dark: 10.0 ADU in 10 s
    >>> print(f'Science after scaled subtraction: {dark_subtracted.data[0, 0]:.1f} ADU')
    Science after scaled subtraction: 1080.0 ADU

.. plot::
    :include-source: false
    :alt: A synthetic star field before dark subtraction, the scaled dark-current map, the corrected field, and a row profile comparing correct scaling with an unscaled subtraction. The localized dark feature disappears with correct scaling while the star remains.
    :caption: A spatial example using the same 10-second dark and 20-second science durations. The first and third panels share an intensity scale. The dark map has its own scale to expose detector structure. Along row 32, subtracting an unscaled dark leaves half the dark signal; correct scaling recovers the injected sky and star. These noiseless inputs isolate the subtraction effect rather than model detector noise.

    import matplotlib.pyplot as plt
    import numpy as np
    from astropop.framedata import FrameData
    from astropop.image import imcombine
    from astropop.image.processing import subtract_bias, subtract_dark

    y, x = np.indices((64, 64))
    expected = 80 + 300 * np.exp(-((x - 23)**2 + (y - 32)**2) / (2 * 2.**2))

    # Dark current is fixed to the detector; its ADU contribution grows with time.
    # Place a localized high-current feature away from the stellar profile.
    dark_rate = 0.5 + 0.006 * x
    dark_rate += 15 * np.exp(-((x - 44)**2 + (y - 32)**2) / (2 * 0.7**2))
    bias = FrameData(np.full(x.shape, 100.), unit='adu')
    science = FrameData(expected + bias.data + 20 * dark_rate, unit='adu')
    raw_darks = [FrameData(bias.data + 10 * dark_rate + offset, unit='adu')
                 for offset in (-1., 0., 1.)]
    master_dark = imcombine([subtract_bias(frame, bias) for frame in raw_darks],
                            method='median')

    # Both science and master dark must have their bias removed before scaling.
    science_minus_bias = subtract_bias(science, bias)
    corrected = subtract_dark(science_minus_bias, master_dark,
                               dark_exposure=10., image_exposure=20.)
    # Deliberately use the wrong science duration to demonstrate missing scaling.
    unscaled = subtract_dark(science_minus_bias, master_dark,
                              dark_exposure=10., image_exposure=10.)
    scaled_dark = master_dark.data * (20. / 10.)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout='constrained')
    for ax, values, title in [(axes[0, 0], science_minus_bias.data, 'Science − bias (20 s)'),
                               (axes[1, 0], corrected.data, 'After scaled dark subtraction')]:
        shown = ax.imshow(values, origin='lower', cmap='gray', vmin=70, vmax=400)
        ax.axhline(32, color='#e69f00', lw=1, ls='--')
        ax.set(title=title, xlabel='Column x (pixel)', ylabel='Row y (pixel)')
        fig.colorbar(shown, ax=ax, label='Signal (ADU)', shrink=0.85)

    shown = axes[0, 1].imshow(scaled_dark, origin='lower', cmap='magma', vmin=0)
    axes[0, 1].set(title='Bias-free master dark × 2', xlabel='Column x (pixel)',
                   ylabel='Row y (pixel)')
    fig.colorbar(shown, ax=axes[0, 1], label='Dark contribution in 20 s (ADU)', shrink=0.85)

    # A profile shows the residual dark signal without relying on display stretch.
    ax = axes[1, 1]
    ax.plot(science_minus_bias.data[32], color='0.6', label='Before dark subtraction')
    ax.plot(unscaled.data[32], color='#d55e00', label='Wrong: subtract 10 s dark as-is')
    ax.plot(corrected.data[32], color='#0072b2', lw=2, label='Correct: scale dark by 2')
    ax.plot(expected[32], 'k:', lw=2, label='Injected sky + star')
    ax.set(title='Profile through star and dark feature: row 32',
           xlabel='Column x (pixel)', ylabel='Signal (ADU)')
    ax.legend(fontsize='x-small')

The star is centered at ``(23, 32)`` and the high-dark-current feature at
``(44, 32)``. A median combine preserves that repeatable detector feature in
the master; it is not an isolated transient to reject. Subtracting the scaled
master removes its expected signal, but in real observations it does not undo
shot noise or make a defective pixel reliable. Keep a detector-quality mask
for unusable pixels; see :doc:`../diagnostics/quality_propagation`.

Scaling assumes dark signal is proportional to exposure time at the selected
temperature and detector settings. A dark that still contains bias would scale
that bias too. Do not scale a nonlinear dark signal or combine different dark
durations without an explicit normalization policy. Reusing one bias also
correlates corrected inputs; the independent-error arithmetic does not track
that shared covariance.

Save the corrected science frame
--------------------------------

Keep the corrected image's unit, uncertainty and mask with the FITS product.
The temporary directory below stands in for a separate reduction-output folder::

    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from astropop.framedata import read_framedata

    >>> with TemporaryDirectory() as directory:
    ...     filename = Path(directory) / 'dark_corrected.fits'
    ...     dark_subtracted.write(filename)
    ...     saved = read_framedata(filename)
    ...     print(f'Saved pixel: {saved.data[0, 0]:.1f} {saved.unit}')
    Saved pixel: 1080.0 adu

The single exposure time in the master is a property of this selected group,
not a value inferred by ``subtract_dark``. On real observations, select matching
detector settings and temperature before constructing the master.
