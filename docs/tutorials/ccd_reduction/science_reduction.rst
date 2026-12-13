Calibrate, register and combine science exposures
=================================================

Use the master calibrations on each exposure before estimating pointing shifts.
Save individual calibrated frames as well as the stack: the stack is useful for
deep photometry, while individual frames retain time variability.

.. tutorial-notebook:: science_reduction

.. tutorial-data::

Use the raw science exposures and the bias/flat masters from the preceding
stages, or their reference equivalents. Save corrected exposures and the
registered stack in ``reduced``.
See :doc:`../../getting_started/examples` for archive layout, configuration, and rerun policy.
Run from the extracted bundle root when following the HTML examples::

    >>> from pathlib import Path

.. code-block:: pycon

    >>> data = Path('data')  # doctest: +SKIP

.. doctest::
    :hide:

    >>> from tempfile import TemporaryDirectory
    >>> from tutorial_data import generate_dataset

    >>> _temporary = TemporaryDirectory()
    >>> data = Path(_temporary.name).resolve() / 'data'
    >>> generate_dataset(data, include_extras=False)

Calibrate individual exposures
-------------------------------

Apply the :ref:`calibration compatibility rules <calibration-selection>` to
science and masters, including the selected filter, binning, readout and trim
origin. The code below checks geometry, units and exposure duration, but cannot
infer missing detector settings.

Use your master calibrations when both are present, or the supplied reference
pair for a standalone run. These data have a gain of one electron per ADU, so
signal and read-noise variance can be combined numerically in the same scale::

    >>> import numpy as np
    >>> from astropy.table import Table
    >>> from astropop.framedata import read_framedata
    >>> from astropop.image import imcombine
    >>> from astropop.image.processing import subtract_bias, flat_correct
    >>> from astropop.image.register import register_framedata_list

    >>> output = data.parent / 'reduced'
    >>> own_masters = all((output / name).exists() for name in ['master_bias.fits', 'master_flat.fits'])
    >>> inputs = output if own_masters else data / 'reference'
    >>> master_bias = read_framedata(inputs / 'master_bias.fits')
    >>> master_flat = read_framedata(inputs / 'master_flat.fits')
    >>> science_files = sorted((data / 'raw').glob('science_*.fits'))
    >>> output.mkdir(exist_ok=True)
    >>> calibrated = []
    >>> exposure_times = []
    >>> for index, path in enumerate(science_files):
    ...     frame = read_framedata(path)
    ...     if frame.shape != master_bias.shape or frame.shape != master_flat.shape:
    ...         raise ValueError('Science and masters must have the same pixel geometry.')
    ...     if frame.unit != master_bias.unit or master_flat.unit.physical_type != 'dimensionless':
    ...         raise ValueError('Use a bias in science units and a dimensionless flat.')
    ...     exposure_time = frame.meta['EXPTIME']
    ...     if not np.isfinite(exposure_time) or exposure_time <= 0:
    ...         raise ValueError('Science exposure durations must be finite and positive.')
    ...     exposure_times.append(exposure_time)
    ...
    ...     # Clip negative estimates before adding Poisson variance at gain = 1 electron/ADU.
    ...     signal = np.maximum(frame.data - master_bias.data, 0)
    ...     frame.uncertainty = np.sqrt(signal + frame.meta['RDNOISE']**2)
    ...
    ...     # Save science and calibration reason bits before calling the correction helpers.
    ...     quality = frame.flags | master_bias.flags | master_flat.flags
    ...     bias_subtracted = subtract_bias(frame, master_bias)
    ...     corrected = flat_correct(bias_subtracted, master_flat)
    ...
    ...     # Restore the union of reason bits after calibration.
    ...     corrected.flags = quality
    ...     corrected.write(output / f'calibrated_{index:02d}.fits', overwrite=True)
    ...     calibrated.append(corrected)

    >>> if not calibrated or not np.all(np.array(exposure_times) == exposure_times[0]):
    ...     raise ValueError('Select a nonempty science group with a common exposure duration.')

    >>> print(f'Calibrated exposures: {len(calibrated)}; units: {calibrated[0].unit}')
    Calibrated exposures: 6; units: adu

For another gain, convert both terms to a consistent unit first. This estimate
omits the uncertainty of the bias-subtracted signal inside the Poisson term;
calibration then propagates the supplied image and master-frame uncertainties.
The flag restoration combines defects from science, bias and flat by bitwise
OR; see :doc:`../diagnostics/quality_propagation` for reason-bit persistence and interpretation.
These simulated exposures need no dark
subtraction or overscan correction.

Inspect the last exposure's median signal and median pixel uncertainty after
each operation. Subtraction changes the nominal level by about the bias level,
but combines rather than subtracts uncertainties::

    >>> print(f"{'stage':>15} {'median (ADU)':>12} {'error (ADU)':>11}")
              stage median (ADU) error (ADU)
    >>> for label, stage in [('Raw', frame), ('Bias subtracted', bias_subtracted),
    ...                       ('Flat corrected', corrected)]:
    ...     print(f'{label:>15} {np.median(stage.data):12.2f} {np.median(stage.uncertainty):11.2f}')
                Raw       326.41       15.49
    Bias subtracted       223.84       15.54
     Flat corrected       223.91       15.54

These are summaries of whole arrays, not a propagated uncertainty of the
median statistic. The profiles below show spatial differences that those
single numbers conceal:

.. plot:: _ext/workflow_figures.py plot_calibration_stages
    :include-source: false
    :alt: Column-median signal and standard-uncertainty profiles for the last science exposure before calibration, after bias subtraction, and after flat correction.
    :caption: Inspect each correction before registration or stacking. Bias subtraction removes an additive offset; flat division changes both signal and propagated uncertainty according to local response. These are medians over rows, so stars and injected edge events need separate image inspection.

Register using the central field
--------------------------------

The edge contains injected bright events. Estimate translations from a central
window, then apply those transforms to the full images. Frame zero defines the
output coordinates::

    >>> aligned = register_framedata_list(calibrated, ref_image=0, upsample_factor=20,
    ...                                   window=(slice(32, 224), slice(32, 224)))

    >>> # These metadata shifts map reference positions to each moving frame.
    >>> shifts = Table({'frame': np.arange(len(aligned)),
    ...                 'dx': [f.meta['astropop registration_shift_x'] for f in aligned],
    ...                 'dy': [f.meta['astropop registration_shift_y'] for f in aligned]})

    >>> print(f"{'frame':>5} {'dx (px)':>7} {'dy (px)':>7}")
    frame dx (px) dy (px)
    >>> for row in shifts:
    ...     print(f"{int(row['frame']):5d} {row['dx']:7.2f} {row['dy']:7.2f}")
        0    0.00    0.00
        1    0.40   -0.25
        2    0.80   -0.50
        3    1.20   -0.75
        4    1.60   -1.00
        5    2.00   -1.25

    >>> shifts.write(output / 'shifts.ecsv', overwrite=True)
    >>> combined = imcombine(aligned, method='mean', sigma_clip=4,
    ...                      sigma_dev_func='mad_std', dtype='float32')

    >>> # A mean retains the count scale of one exposure, unlike a summed stack.
    >>> combined.meta['EXPTIME'] = float(exposure_times[0])
    >>> combined.write(output / 'combined.fits', overwrite=True)

    >>> print(f'Stack: {combined.shape}, {combined.dtype}, {combined.unit}; exposure scale: {combined.meta["EXPTIME"]:.0f} s')
    Stack: (256, 256), float32, adu; exposure scale: 30 s

Reported shifts map reference coordinates to moving-image coordinates; subtract
them to correct a source position. The registration routine already applies the
inverse transform when aligning pixels. A central window does not correct
optical distortion. Inspect stars across the field as in
:doc:`../diagnostics/registration_diagnostics`.

Follow one star through the sequence
-------------------------------------

The animation below uses these same six calibrated exposures and their
registered counterparts. Both panels keep the same detector-coordinate limits
and intensity scale. The cyan cross marks the measured frame-zero position;
the orange circle marks the current measured centroid. On the left, an orange
arrow joins the initial position to the drifting star. On the right, the
registered star stays near the reference cross, with small residuals from
measurement noise and interpolation.

.. registration-animation::
    :alt: Animated closeups of the same star across six exposures before and after registration. An orange vector shows drift from the cyan reference cross in the left panel; the registered star remains close to that cross in the right panel.

    Drift before registration and alignment afterward. The arrow shows the
    measured centroid displacement from exposure zero, in pixels, without
    magnification. The GIF loops through the actual exposures; its timing does
    not represent the observing cadence. With origin='lower', the positive-x,
    negative-y drift moves the star rightward and downward. Centroids are
    remeasured in both panels rather than assumed from the known simulation.

.. tip:: **Memory and speed when registering and stacking large runs**

    Keeping both ``calibrated`` and ``aligned`` retains two sets of frame
    arrays, in addition to any processing workspace. When you already saved
    the calibrated exposures to disk and no longer need the unaligned copies
    in memory, pass ``inplace=True`` to
    ``register_framedata_list`` so images are updated in place. Choosing a
    compact ``window`` around well-exposed stars reduces the pixels used for
    shift estimation and excludes edge artifacts from that estimate. Before
    combining a large stack, write the aligned exposures to disk, release the
    list, and pass the file paths to
    ``imcombine(..., dtype='float32', memory_limit=..., use_disk_cache=True)``.
    See :ref:`imcombine-memory-planning` for details.

.. plot:: _ext/workflow_figures.py plot_science
    :include-source: false
    :alt: Raw exposure, bias/flat-corrected exposure and registered stack using a common intensity stretch.
    :caption: The same field before and after calibration and combination. Inspect background structure, stellar shapes and edge behavior, not only the appearance of the brightest star.

Interpret the stack and its errors
-----------------------------------

``sigma_clip=4`` uses one rejection pass with a median center and ``'mad_std'``
deviation here. Inspect its effect before applying the threshold to another
sequence. Mean and median combination estimate uncertainty from accepted-sample
scatter rather than propagating individual input errors. Interpolation also
correlates neighboring pixels, and shared master-frame errors do not average
away independently. See :doc:`../../modules/image/imcombine` for the estimators.

The mean remains on a single 30-second exposure's count scale, not a 180-second
sum. The EXPTIME saved above records that convention for subsequent instrumental
magnitudes; it is not a claim about the effective noise-equivalent exposure.
Continue with :doc:`../photometry/photometry` for the stack or :doc:`../photometry/light_curve` for a separate
time series.

.. doctest::
    :hide:

    >>> _temporary.cleanup()
