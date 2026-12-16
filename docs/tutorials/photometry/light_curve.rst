Measure a differential light curve
==================================

Measure the same stars on individual calibrated exposures. Stacking would erase
the variation we want to follow. This independent twelve-exposure sequence has
one variable target, three comparison stars and small pointing shifts.

.. tutorial-notebook:: light_curve

.. tutorial-data::

Use the separate exposures in ``data/time_series/raw`` and the bias/flat
masters. This stage writes individual measurements and a differential light curve.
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
    >>> generate_dataset(data, include_extras=True)

Calibrate the time series and identify stars
--------------------------------------------

Use the master bias and flat from the earlier stages or their reference pair.
The finder table provides rounded initial positions and source roles, not exact
injected centroids. Refine those positions using detections on the first frame::

    >>> import numpy as np
    >>> from astropy import units as u
    >>> from astropy.table import Table
    >>> from astropy.time import Time
    >>> from astropop.framedata import read_framedata
    >>> from astropop.image.processing import subtract_bias, flat_correct
    >>> from astropop.image.register import register_framedata_list
    >>> from astropop.photometry import background, daofind, aperture_photometry

    >>> output = data.parent / 'reduced'
    >>> own_masters = all((output / name).exists() for name in ['master_bias.fits', 'master_flat.fits'])
    >>> inputs = output if own_masters else data / 'reference'
    >>> bias = read_framedata(inputs / 'master_bias.fits')
    >>> flat = read_framedata(inputs / 'master_flat.fits')
    >>> finder = Table.read(data / 'time_series' / 'finder.ecsv')
    >>> frames = []
    >>> for path in sorted((data / 'time_series' / 'raw').glob('science_*.fits')):
    ...     frame = read_framedata(path)
    ...
    ...     # At gain = 1, combine clipped signal and squared read noise in ADU variance.
    ...     frame.uncertainty = np.sqrt(np.maximum(frame.data - bias.data, 0)
    ...                                 + frame.meta['RDNOISE']**2)
    ...     frames.append(flat_correct(subtract_bias(frame, bias), flat))

    >>> sky0, rms0 = background(frames[0].data, box_size=32, global_bkg=False)
    >>> detected = daofind(frames[0].data, threshold=5, background=sky0, noise=rms0, fwhm=4.24)
    >>> distance2 = ((detected['x'][:, None] - finder['x'])**2
    ...              + (detected['y'][:, None] - finder['y'])**2)

    >>> # Each finder-list source selects its nearest first-frame detection.
    >>> nearest = np.argmin(distance2, axis=0)
    >>> x0, y0 = detected['x'][nearest], detected['y'][nearest]

    >>> print('Source roles:', finder['role'].tolist())
    Source roles: ['target', 'comparison', 'comparison', 'comparison']

.. plot:: _ext/workflow_figures.py plot_light_curve_field
    :include-source: false
    :alt: First calibrated time-series exposure showing the variable target S01 circled in cyan and the three comparison stars circled in orange, each labeled with its identifier and role.
    :caption: Target and comparison stars identified on the first calibrated frame. Confirm that every star is isolated and well inside the field across the entire observing sequence.

These isolated stars have unique nearest detections. Inspect associations and
use a distance limit for crowded or uncertain finder coordinates. The target
is S01; it must not contribute to the comparison ensemble. The simulated
masters have no defects; real masks require the policy in
:doc:`../diagnostics/quality_propagation`.

.. tip:: **Scaling to long time series**

    This tutorial retains all ``frames`` and ``registered`` images in memory for
    clarity. On hundreds of exposures, that quickly exhausts RAM—especially since
    ``register_framedata_list`` creates aligned image copies by default. For
    production time series:

    * Call ``compute_shift_list`` (or use a registration class's
      ``compute_transform`` method directly against the reference image) so you
      avoid resampling pixels you do not measure.
    * Iterate over exposures one at a time (for example, via
      ``FitsFileGroup.framedata()`` or file paths), measure photometry
      immediately, append only the scalar fluxes/errors/times/flags, and let
      each frame be freed.
    * If you do not store ``FrameData`` uncertainties across the pipeline, set
      ``FRAMEDATA_DISABLE_UNCERTAINTY = True`` before loading frames
      (``aperture_photometry`` still computes flux errors from ``bkg_error`` and
      ``gain``).

Follow coordinates without interpolating the measured pixels
-------------------------------------------------------------

Obtain transforms with the registration API, but measure the original calibrated
frames. For translations, add the reported reference-to-moving shifts to the
reference aperture positions. This avoids resampling the photometry pixels::

    >>> registered = register_framedata_list(frames, ref_image=0, upsample_factor=20,
    ...                                        window=(slice(32, 224), slice(32, 224)))
    >>> fluxes, errors, times, flags = [], [], [], []
    >>> for frame, shifted in zip(frames, registered):
    ...     dx = shifted.meta['astropop registration_shift_x']
    ...     dy = shifted.meta['astropop registration_shift_y']
    ...     sky, rms = background(frame.data, box_size=32, global_bkg=False)
    ...
    ...     # Measure original calibrated pixels; add reference-to-moving shifts to positions.
    ...     measured = aperture_photometry(frame.data, x0 + dx, y0 + dy, r=6.,
    ...                                    r_ann=(9., 13.), bkg_error=rms, gain=1.,
    ...                                    mask=frame.mask, pixel_flags=frame.flags)
    ...     fluxes.append(measured['flux'])
    ...     errors.append(measured['flux_error'])
    ...     flags.append(measured['flags'])
    ...
    ...     # Use the exposure midpoint in UTC; this is not a barycentric time correction.
    ...     start = Time(frame.meta['DATE-OBS'], format='isot', scale='utc')
    ...     times.append((start + frame.meta['EXPTIME'] / 2 * u.s).jd)

    >>> fluxes, errors, flags = np.array(fluxes), np.array(errors), np.array(flags)

    >>> # Keep exposures with a valid target and the same complete comparison ensemble.
    >>> usable = ((flags == 0).all(axis=1) & np.isfinite(fluxes).all(axis=1)
    ...           & np.isfinite(errors).all(axis=1) & (fluxes > 0).all(axis=1)
    ...           & (errors > 0).all(axis=1))
    >>> if not np.any(usable):
    ...     raise ValueError('No exposure has valid target and comparison measurements.')

    >>> print(f'Usable exposures: {usable.sum()} / {len(frames)}')
    Usable exposures: 12 / 12

This coordinate rule is specific to translations. Use the complete transform
for rotation/scale, and inspect registration failures before measuring. The
metadata specify exposure-start UTC here; adding half the exposure gives
mid-exposure JD in UTC. This is not a barycentric time correction. For timing
work requiring BJD in TDB, the correction also needs the observatory location
and target sky position; changing a column name or time scale alone does not
apply the light-travel correction.

Note that the per-pixel ``frame.uncertainty`` attached during calibration is
carried on each ``FrameData`` for frame-level diagnostics, but
``aperture_photometry`` does **not** read ``frame.uncertainty``: it computes
its own pixel errors from ``bkg_error=rms`` and ``frame.data / gain`` prior to
annulus subtraction (using ``gain=1.`` for this dataset's 1 electron/ADU
camera, and carrying the pre-annulus sky-variance double-counting caveat
described in :doc:`photometry` and :doc:`../../modules/photometry/index`).
For another detector gain, convert the calibrated pixels and background RMS to
electrons first and pass ``gain=1.``. Fixed apertures are suitable here because
the simulated PSF width is constant; on real observations, inspect widths and
centering across the sequence, especially near bad pixels or when seeing
changes.

Normalize a comparison ensemble
--------------------------------

Normalize each comparison star by its own median flux, then average those
relative curves. Divide the target's relative flux by that ensemble and
propagate independent per-exposure measurement errors through the division.
(Normalizing ``target`` by its median before dividing out ``ensemble`` keeps
``target_relative`` on the same plot scale as ``ensemble``; on observations
where transparency trends correlate strongly with target brightness, divide
``flux[:, 0] / ensemble`` first and normalize the resulting ratio afterward.)::

    >>> flux, error = fluxes[usable], errors[usable]

    >>> # Column zero is the target; normalize each comparison by its own median.
    >>> comparison_levels = np.median(flux[:, 1:], axis=0)
    >>> comparisons = flux[:, 1:] / comparison_levels
    >>> comparison_count = comparisons.shape[1]
    >>> ensemble = comparisons.mean(axis=1)

    >>> # Combine independent errors, treating the normalization medians as fixed.
    >>> ensemble_error = np.sqrt(((error[:, 1:] / comparison_levels)**2).sum(axis=1)) / comparison_count

    >>> # Normalize the target separately before removing the ensemble's common variation.
    >>> target = flux[:, 0] / np.median(flux[:, 0])
    >>> differential = target / ensemble
    >>> differential_error = differential * np.sqrt((error[:, 0] / flux[:, 0])**2
    ...                                              + (ensemble_error / ensemble)**2)
    >>> curve = Table({'jd_utc': np.array(times)[usable], 'target_relative': target,
    ...                'ensemble': ensemble, 'relative_flux': differential,
    ...                'flux_error': differential_error})
    >>> curve['elapsed_min'] = (curve['jd_utc'] - curve['jd_utc'][0]) * 24 * 60
    >>> output.mkdir(exist_ok=True)
    >>> curve.write(output / 'light_curve.ecsv', overwrite=True)

    >>> # Preserve every measurement and its flags, including rejected exposures.
    >>> individual = Table({'jd_utc': np.repeat(times, len(finder)),
    ...                     'id': np.tile(finder['id'], len(frames)),
    ...                     'flux': fluxes.ravel(), 'flux_error': errors.ravel(),
    ...                     'flags': flags.ravel()})
    >>> individual.write(output / 'time_series_photometry.ecsv', overwrite=True)

    >>> print(f"{'t(min)':>6} {'target':>6} {'ens.':>6} {'diff.':>6} {'err':>5}")
    t(min) target   ens.  diff.   err
    >>> for row in curve:
    ...     print(f"{row['elapsed_min']:6.1f} {row['target_relative']:6.3f} {row['ensemble']:6.3f} {row['relative_flux']:6.3f} {row['flux_error']:5.3f}")
       0.0  1.031  1.036  0.995 0.015
       1.0  1.122  1.034  1.085 0.016
       2.0  1.153  1.014  1.137 0.016
       3.0  1.186  0.993  1.195 0.017
       4.0  1.105  0.986  1.121 0.016
       5.0  1.041  0.965  1.079 0.017
       6.0  0.944  0.944  1.000 0.017
       7.0  0.864  0.946  0.913 0.016
       8.0  0.869  0.978  0.888 0.016
       9.0  0.865  0.996  0.869 0.015
      10.0  0.898  1.023  0.878 0.015
      11.0  0.969  1.019  0.951 0.015

    >>> truth = Table.read(data / 'time_series' / 'truth.ecsv')

    >>> # Use simulation truth only to inspect recovery, not to calibrate the curve.
    >>> difference = differential - truth['relative_flux'][usable]

    >>> print(f'Largest simulation difference: {100 * np.max(np.abs(difference)):.1f}%')
    Largest simulation difference: 4.5%

.. plot:: _ext/workflow_figures.py plot_light_curve
    :include-source: false
    :alt: Target and comparison ensemble flux versus time, followed by a differential light curve with measurement errors and injected variability.
    :caption: The comparison ensemble follows shared throughput changes. Dividing by it recovers the target's variability. Injected truth is used only for this final simulation comparison.

The point near three minutes is high relative to the injected curve; inspect
its individual measurement and comparison stars before interpreting such a
point as an additional event. Finite photon/background noise and uncertain
normalization prevent exact recovery of the injected amplitude.

The per-source table retains measurements and flags even for exposures rejected
from the differential curve. The strict selection here requires all three
comparison stars and the target to be usable in the same exposure. A missing,
flagged or invalid comparison rejects that exposure. Keeping the same ensemble
avoids introducing offsets by silently changing its membership. In this finder
table the target is the first row and the comparisons are the remaining rows;
preserve that ordering when adapting the example.

Inspect the individual comparison stars
---------------------------------------

A stable ensemble average can hide a discrepant comparison star. First plot
each comparison divided by its own median, then divide it by the mean of the
**other** comparison stars. Excluding the star under inspection from its
reference avoids suppressing its deviations through self-inclusion. This
diagnostic requires at least two comparison stars; it uses the same fixed
membership and accepted exposures as the target curve.

.. plot:: _ext/workflow_figures.py plot_comparison_curves
    :include-source: false
    :alt: Each comparison star's normalized flux follows the shared throughput trend; a second panel divides each star by the ensemble of the other comparisons to reveal relative deviations.
    :caption: The shared workflow helper uses the current notebook measurements for both panels. Individual ratios reveal differences that averaging could hide. The panels show measured curves, without using injected target variability as a calibration input.

Shared throughput changes should appear together in the upper panel. In the
lower panel, investigate a discrepant measurement or persistent trend by
inspecting its aperture, sky annulus, masks and centering. Deviations include
measurement noise; they do not by themselves prove a star is variable. A bad
comparison also affects the reference of the remaining stars. Try physically
justified subsets and remeasure the target before interpreting a small signal.

The formal errors above treat the median normalization levels as fixed and omit
shared-master errors and correlations between comparison stars. They are not a
complete time-series noise model. Inspect individual comparison curves and
repeat the analysis with different reference subsets before interpreting a small
signal. This short sequence illustrates relative photometry; it does not fit a
period or calibrate absolute magnitudes. Continue with
:doc:`photometric_calibration` for an instrumental-to-standard zero point, or see
:doc:`../real_data/real_data_toi1853` for a real-data SPARC4 channel 1 light-curve workflow.

.. doctest::
    :hide:

    >>> _temporary.cleanup()
