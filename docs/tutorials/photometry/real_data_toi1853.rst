Real-data light curve: TOI 1853 (SPARC4 channel 1)
==================================================

Reduce and measure a real 93-minute *g*-band photometric time series of
**TOI 1853** taken at Observatório do Pico dos Dias (OPD/LNA) with channel 1 of
SPARC4 on the 1.6 m Perkin-Elmer telescope. The archive
(``sparc4-minidata-lc-channel1``, about 58 MiB) is hosted on
`astropop-data <https://sparc4-dev.github.io/astropop-data/>`_.

.. note:: **Pre-computed outputs and downloadable notebook**

    The figures and tables shown here were pre-computed from the full reduction
    and stored under ``docs/_static/real_data/`` so the documentation builds
    offline. You can :download:`download the full-reduction notebook <../real_data_notebooks/real_data_toi1853.ipynb>`
    to re-execute the reduction locally (which fetches the 58 MiB archive
    through Astropy's cache), and download the pre-computed
    :download:`differential light curve table (ECSV) <../../_static/real_data/toi1853_light_curve.ecsv>`
    and :download:`per-star aperture photometry table (ECSV) <../../_static/real_data/toi1853_stars_photometry.ecsv>`.

This dataset highlights three practical time-series habits:

* **Streaming without resampling:** measure shifted positions directly on each
  calibrated exposure rather than shifting the science images.
* **Heliocentric/barycentric timing:** convert exposure midpoints from ``JD_UTC``
  to ``BJD_TDB`` using observatory and target coordinates.
* **Comparison-star vetting:** check every comparison candidate against its
  peers—here, the second brightest star in the field is a known Delta Scuti
  pulsator (``ASASSN-V J140530.18+165743.8`` [2]_) with a ~16% amplitude that
  corrupts the differential curve if kept in the ensemble.

Instrument summary and header quirks
------------------------------------

From the dataset headers and manifest:

* **Instrument & passband:** ``INSTRUME = 'SPARC4'``, ``CHANNEL = 1`` (SDSS *g*
  dichroic passband; header ``FILTER = 'CLEAR'``), ``INSTMODE = 'PHOT'``,
  ``1024 × 1024`` pixels, unbinned (``HBIN = VBIN = 1``, pixel scale
  ``0.335 "/px``, field of view ``~5.7' × 5.7'``).
* **Amplifier & noise:** ``EMMODE = 'Conventional'``, ``PREAMP = 'Gain 2'``,
  ``GAIN = 3.35 e-/ADU``, ``RDNOISE = 8.87 e-``. Although ``EMGAIN = 2``
  appears in the header, the detector was read in conventional mode, so
  ``GAIN = 3.35`` applies directly.
* **Observatory coordinates:** ``OBSLONG = -45.5825``, ``OBSLAT = -22.534``,
  ``OBSALT = 1864.0`` m (OPD/LNA).
* **Target header quirks:** ``DEC = '16:59:32.'`` has a trailing decimal point,
  and the nominal telescope pointing places **TOI-1853**
  (``Gaia DR3 1233227944114002688``, *G* = 11.94 mag) near the left detector
  edge (``x ≈ 128, y ≈ 546``) so comparison stars fit inside the 5.7' field.
* **Sequence:** 5 bias (``ZERO``) frames, 5 dome flats (``FLAT``, 50 s), and
  32 object exposures (``OBJECT``, 20 s) spanning ``2024-06-18T21:20:07.9`` to
  ``22:53:18.0`` UTC (93.2 minutes; airmass ``1.541`` down to ``1.320``).

Download, index and build master calibrations
---------------------------------------------

Fetch the channel-1 ZIP archive, extract it into a working folder, index the
FITS files with :class:`~astropop.file_collection.FitsFileGroup`, and combine
the bias and flat-field masters:

.. code-block:: pycon

    >>> from pathlib import Path  # doctest: +SKIP
    >>> from zipfile import ZipFile  # doctest: +SKIP
    >>> from astropy.utils.data import download_file  # doctest: +SKIP
    >>> from astropop.file_collection import FitsFileGroup  # doctest: +SKIP

    >>> url = 'https://sparc4-dev.github.io/astropop-data/downloads/sparc4-minidata-lc-channel1.zip'  # doctest: +SKIP
    >>> archive = download_file(url, cache=True)  # doctest: +SKIP

    >>> workdir = Path('toi1853_data')  # doctest: +SKIP
    >>> with ZipFile(archive) as zf:
    ...     zf.extractall(workdir)  # doctest: +SKIP

    >>> root = workdir / 'raw_images' / 'sparc4-minidata-lc-channel1' / 'sparc4acs1' / '20240618'  # doctest: +SKIP
    >>> group = FitsFileGroup(location=str(root), ext=0)  # doctest: +SKIP

    >>> bias_files = sorted(group.filtered({'OBSTYPE': 'ZERO'}).files)  # doctest: +SKIP
    >>> flat_files = sorted(group.filtered({'OBSTYPE': 'FLAT'}).files)  # doctest: +SKIP
    >>> sci_files = sorted(group.filtered({'OBSTYPE': 'OBJECT'}).files)  # doctest: +SKIP
    >>> print(f'Found: {len(bias_files)} bias, {len(flat_files)} flat, {len(sci_files)} science')  # doctest: +SKIP

    >>> import numpy as np  # doctest: +SKIP
    >>> from astropy import units as u  # doctest: +SKIP
    >>> from astropop.framedata import read_framedata  # doctest: +SKIP
    >>> from astropop.image import imarith, imcombine  # doctest: +SKIP
    >>> from astropop.image.processing import subtract_bias, flat_correct  # doctest: +SKIP

    >>> master_bias = imcombine([read_framedata(f, unit='adu') for f in bias_files],
    ...                         method='median', dtype='float32')  # doctest: +SKIP
    >>> print(f'Master bias: shape={master_bias.shape}, '
    ...       f'median={np.median(master_bias.data):.1f} ADU, '
    ...       f'std={np.std(master_bias.data):.2f} ADU')  # doctest: +SKIP

    >>> norm_flats, flat_levels = [], []  # doctest: +SKIP
    >>> for f in flat_files:
    ...     corr = subtract_bias(read_framedata(f, unit='adu'), master_bias)
    ...     lvl = float(np.median(corr.data))
    ...     flat_levels.append(lvl)
    ...     norm_flats.append(imarith(corr, lvl * u.adu, '/'))  # doctest: +SKIP
    >>> master_flat = imcombine(norm_flats, method='median', dtype='float32')  # doctest: +SKIP
    >>> print('Flat medians (ADU):', [round(x, 1) for x in flat_levels])  # doctest: +SKIP
    >>> print(f'Master flat: median={np.median(master_flat.data):.4f}, '
    ...       f'p5={np.percentile(master_flat.data, 5):.4f}, '
    ...       f'p95={np.percentile(master_flat.data, 95):.4f}')  # doctest: +SKIP

Verified output on this dataset:

.. code-block:: text

    Found: 5 bias, 5 flat, 32 science
    Master bias: shape=(1024, 1024), median=515.0 ADU, std=3.47 ADU
    Flat medians (ADU): [31711.0, 31701.0, 31687.0, 31681.0, 31672.0]
    Master flat: median=1.0003, p5=0.9450, p95=1.0434

.. tip:: **Memory planning on full-cadence time series**

    The full 4-channel SPARC4 TOI 1853 dataset (``sparc4-minidata-lc``, 168
    exposures in this subsample or hundreds of frames in a full transit run)
    benefits from keeping only the two master frames in memory, streaming one
    science exposure at a time, and enabling ``use_disk_cache=True`` when
    combining large calibration stacks. See :ref:`imcombine-memory-planning`.

Identify TOI 1853 and candidate comparison stars
------------------------------------------------

Calibrate the first science frame, convert from ADU to **electrons** using
``GAIN = 3.35 e-/ADU`` before calling
:func:`~astropop.photometry.aperture_photometry`, estimate a 2-D sky background,
measure initial seeing (:func:`~astropop.photometry.median_fwhm`), and keep the five brightest stars
(``S0`` through ``S4``):

.. code-block:: pycon

    >>> from astropop.photometry import background, daofind, aperture_photometry, median_fwhm  # doctest: +SKIP

    >>> ref_frame = flat_correct(subtract_bias(read_framedata(sci_files[0], unit='adu'),
    ...                                        master_bias), master_flat)  # doctest: +SKIP
    >>> gain = float(ref_frame.meta['GAIN'])  # doctest: +SKIP
    >>> ref_e = ref_frame.data * gain  # doctest: +SKIP

    >>> sky0, rms0 = background(ref_e, box_size=64, filter_size=3, global_bkg=False)  # doctest: +SKIP
    >>> sources = daofind(ref_e, threshold=5, background=sky0, noise=rms0, fwhm=6.5)  # doctest: +SKIP
    >>> fwhm0 = float(median_fwhm(ref_e - sky0, sources['x'], sources['y'], box_size=25))  # doctest: +SKIP

    >>> r_ap, r_ann = 11.0, (17.0, 25.0)  # doctest: +SKIP
    >>> init_meas = aperture_photometry(ref_e, sources['x'], sources['y'],
    ...                                 r=r_ap, r_ann=r_ann, gain=1.0, bkg_error=rms0)  # doctest: +SKIP
    >>> top5 = np.argsort(init_meas['flux'])[::-1][:5]  # doctest: +SKIP
    >>> x0 = np.asarray(init_meas['x'][top5])  # doctest: +SKIP
    >>> y0 = np.asarray(init_meas['y'][top5])  # doctest: +SKIP

    >>> star_names = ['S0 (TOI-1853)', 'S1 (ASASSN-V/DSCT)', 'S2', 'S3', 'S4']  # doctest: +SKIP
    >>> print(f'Reference frame 0: sky={np.median(sky0):.1f} e-, rms={np.median(rms0):.2f} e-, '
    ...       f'FWHM={fwhm0:.2f} px, detected={len(sources)}')  # doctest: +SKIP
    >>> print(f"{'star':<21} {'x':>7} {'y':>7} {'flux (e-)':>11} {'err (e-)':>9} {'flags':>5}")  # doctest: +SKIP
    >>> for name, idx in zip(star_names, top5):
    ...     row = init_meas[idx]
    ...     print(f"{name:<21} {row['x']:7.2f} {row['y']:7.2f} "
    ...           f"{row['flux']:11.0f} {row['flux_error']:9.0f} {row['flags']:5d}")  # doctest: +SKIP

Verified output:

.. code-block:: text

    Reference frame 0: sky=2529.4 e-, rms=105.57 e-, FWHM=6.58 px, detected=6
    star                        x       y   flux (e-)  err (e-) flags
    S0 (TOI-1853)          127.68  545.90     2816481      2770     0
    S1 (ASASSN-V/DSCT)     980.66  203.64     1155035      2597     0
    S2                     938.66  190.89      616568      2464     0
    S3                     762.83  694.65      519460      2392     0
    S4                     413.79  837.65      435627      2313     0

.. figure:: ../../_static/real_data/toi1853_field_aperture.png
    :alt: Calibrated SPARC4 channel 1 reference image of the TOI 1853 field with the five brightest stars labeled alongside a zoomed-in cutout of TOI 1853 showing its 11-pixel aperture and 17 to 25 pixel sky annulus.
    :align: center

    Left: Calibrated SPARC4 channel 1 reference exposure (1024 × 1024 px). S0 is TOI 1853 near the left edge; S1 (ASASSN-V J140530.18+165743.8, a Delta Scuti variable) and S2–S4 are the brightest field candidates. Right: Zoomed view of TOI 1853 with the circular measurement aperture (r = 11 px, cyan) and local sky annulus (17–25 px, orange).

Track pointing drift and stream aperture photometry
---------------------------------------------------

Measure all 32 calibrated exposures in a single streaming loop without keeping
all images in RAM or interpolating the science pixels:

1. Use :class:`~astropop.image.register.CrossCorrelationRegister` on the **full**
   ``1024 × 1024`` frame. Cropping a narrow central box would exclude ``S0``
   (at ``x ≈ 128``) and ``S1``/``S2`` (at ``x ≈ 939–981``), weakening the
   phase-correlation anchor.
2. Add the positive reference-to-moving shift ``tform.translation = (dx, dy)``
   directly to ``(x0, y0)``, and refine each star's centroid locally inside the
   aperture with ``recenter_method='com', recenter_limit=5.0``.
3. Convert mid-exposure timestamps from ``JD_UTC`` to ``BJD_TDB`` using the
   header's OPD site coordinates and TOI-1853's ICRS position.

.. code-block:: pycon

    >>> from astropy.coordinates import EarthLocation, SkyCoord  # doctest: +SKIP
    >>> from astropy.time import Time  # doctest: +SKIP
    >>> from astropop.image.register import CrossCorrelationRegister  # doctest: +SKIP

    >>> reg = CrossCorrelationRegister(upsample_factor=10)  # doctest: +SKIP
    >>> site = EarthLocation.from_geodetic(
    ...     lon=float(ref_frame.meta['OBSLONG']) * u.deg,
    ...     lat=float(ref_frame.meta['OBSLAT']) * u.deg,
    ...     height=float(ref_frame.meta['OBSALT']) * u.m)  # doctest: +SKIP
    >>> target_coord = SkyCoord(211.45934, 16.99237, unit='deg', frame='icrs')  # doctest: +SKIP

    >>> dx_list, dy_list, fwhm_list, sky_list, airmass_list = [], [], [], [], []  # doctest: +SKIP
    >>> jd_utc, bjd_tdb, fluxes, errors, flags = [], [], [], [], []  # doctest: +SKIP

    >>> for i, f in enumerate(sci_files):
    ...     raw = read_framedata(f, unit='adu')
    ...     corr = flat_correct(subtract_bias(raw, master_bias), master_flat)
    ...     if i == 0:
    ...         dx, dy = 0.0, 0.0
    ...     else:
    ...         tform = reg.compute_transform(ref_frame.data, corr.data)
    ...         # Positive translation maps reference centers onto the current frame.
    ...         dx, dy = float(tform.translation[0]), float(tform.translation[1])
    ...     dx_list.append(dx)
    ...     dy_list.append(dy)
    ...
    ...     img_e = corr.data * gain
    ...     sky, rms = background(img_e, box_size=64, filter_size=3, global_bkg=False)
    ...     sky_list.append(float(np.median(sky)))
    ...     fwhm_list.append(float(median_fwhm(img_e - sky, x0 + dx, y0 + dy, box_size=25)))
    ...     airmass_list.append(float(raw.meta['AIRMASS']))
    ...
    ...     # Mid-exposure time at OPD, converted to BJD_TDB via light travel time.
    ...     t_mid = Time(raw.meta['DATE-OBS'], format='isot', scale='utc', location=site) + (
    ...         float(raw.meta['EXPTIME']) / 2 * u.s)
    ...     jd_utc.append(t_mid.jd)
    ...     bjd_tdb.append((t_mid.tdb + t_mid.light_travel_time(target_coord)).jd)
    ...
    ...     meas = aperture_photometry(img_e, x0 + dx, y0 + dy,
    ...                                r=r_ap, r_ann=r_ann, gain=1.0, bkg_error=rms,
    ...                                recenter_method='com', recenter_limit=5.0)
    ...     fluxes.append(meas['flux'])
    ...     errors.append(meas['flux_error'])
    ...     flags.append(meas['flags'])  # doctest: +SKIP

    >>> fluxes = np.asarray(fluxes)  # doctest: +SKIP
    >>> errors = np.asarray(errors)  # doctest: +SKIP
    >>> flags = np.asarray(flags)  # doctest: +SKIP
    >>> bjd_tdb = np.asarray(bjd_tdb)  # doctest: +SKIP
    >>> jd_utc = np.asarray(jd_utc)  # doctest: +SKIP
    >>> elapsed_min = (bjd_tdb - bjd_tdb[0]) * 1440.0  # doctest: +SKIP

    >>> print(f'BJD_TDB span: {bjd_tdb[0]:.5f} to {bjd_tdb[-1]:.5f} '
    ...       f'({elapsed_min[-1]:.1f} min; BJD - JD = {1440 * (bjd_tdb[0] - jd_utc[0]):+.2f} min)')  # doctest: +SKIP
    >>> print(f'Max |shift|: dx={np.max(np.abs(dx_list)):.2f} px, dy={np.max(np.abs(dy_list)):.2f} px')  # doctest: +SKIP
    >>> print(f'FWHM range: {min(fwhm_list):.2f} to {max(fwhm_list):.2f} px '
    ...       f'(median {np.median(fwhm_list):.2f} px); flagged measurements={(flags != 0).sum()}')  # doctest: +SKIP

Verified output:

.. code-block:: text

    BJD_TDB span: 2460480.39213 to 2460480.45682 (93.2 min; BJD - JD = +4.37 min)
    Max |shift|: dx=8.80 px, dy=4.60 px
    FWHM range: 4.30 to 7.18 px (median 5.20 px); flagged measurements=0

.. figure:: ../../_static/real_data/toi1853_observing_conditions.png
    :alt: Three-panel time-series diagnostic showing pointing drift in x and y, seeing FWHM and sky background evolution, and raw normalized fluxes of all five stars including an airmass trend and late cloud drop.
    :align: center

    Observing diagnostics over the 93-minute sequence: smooth telescope drift tracked without pixel resampling (top), improving seeing and falling sky brightness (middle), and raw stellar fluxes rising as airmass decreases before an ~18% transparency drop from thin clouds near the end (bottom).

Vet comparison stars and build the differential light curve
------------------------------------------------------------

Before forming the ensemble, test each comparison candidate (``S1`` through
``S4``) against the sum of the **other** candidates. Excluding a star from its
own reference exposes intrinsic variability immediately: ``S1`` stands out at
``std = 50.6 ppt`` (~15.7% peak-to-peak), while dragging ``S2``–``S4`` up to
~26–29 ppt when included in their references. Once ``S1`` is removed, ``S2``,
``S3``, and ``S4`` agree with one another at the ~7–10 ppt level.

After removing ``S1``, divide TOI-1853's flux by the summed flux of the vetted
comparison ensemble (``S2 + S3 + S4``), propagate photon/sky errors, and
measure ``S1`` separately against the four steady stars (``S0 + S2 + S3 + S4``):

.. code-block:: pycon

    >>> from astropy.table import Table  # doctest: +SKIP

    >>> valid = ((flags == 0).all(axis=1) & np.isfinite(fluxes).all(axis=1)
    ...          & (fluxes > 0).all(axis=1) & np.isfinite(errors).all(axis=1))  # doctest: +SKIP
    >>> f_ok, e_ok, t_bjd = fluxes[valid], errors[valid], bjd_tdb[valid]  # doctest: +SKIP

    >>> cand_idx = [1, 2, 3, 4]  # doctest: +SKIP
    >>> for idx in cand_idx:
    ...     others = [j for j in cand_idx if j != idx]
    ...     ratio = f_ok[:, idx] / f_ok[:, others].sum(axis=1)
    ...     ratio /= np.median(ratio)
    ...     print(f'Leave-one-out {star_names[idx]:<21}: '
    ...           f'std={1e3 * np.std(ratio):5.2f} ppt, ptp={1e3 * np.ptp(ratio):6.1f} ppt')  # doctest: +SKIP

    >>> # Compare TOI-1853 with all 4 candidates vs the vetted steady ensemble (S2, S3, S4).
    >>> toi_unvetted = f_ok[:, 0] / f_ok[:, cand_idx].sum(axis=1)  # doctest: +SKIP
    >>> toi_unvetted /= np.median(toi_unvetted)  # doctest: +SKIP

    >>> vetted_idx = [2, 3, 4]  # doctest: +SKIP
    >>> comp_sum = f_ok[:, vetted_idx].sum(axis=1)  # doctest: +SKIP
    >>> comp_err = np.sqrt((e_ok[:, vetted_idx]**2).sum(axis=1))  # doctest: +SKIP
    >>> toi_raw_ratio = f_ok[:, 0] / comp_sum  # doctest: +SKIP
    >>> toi_scale = np.median(toi_raw_ratio)  # doctest: +SKIP
    >>> toi_rel = toi_raw_ratio / toi_scale  # doctest: +SKIP
    >>> toi_err = toi_rel * np.hypot(e_ok[:, 0] / f_ok[:, 0], comp_err / comp_sum)  # doctest: +SKIP

    >>> # Also extract the differential curve of variable S1 against S0 + S2 + S3 + S4.
    >>> steady_idx = [0, 2, 3, 4]  # doctest: +SKIP
    >>> dsct_comp = f_ok[:, steady_idx].sum(axis=1)  # doctest: +SKIP
    >>> dsct_comp_err = np.sqrt((e_ok[:, steady_idx]**2).sum(axis=1))  # doctest: +SKIP
    >>> dsct_raw = f_ok[:, 1] / dsct_comp  # doctest: +SKIP
    >>> dsct_rel = dsct_raw / np.median(dsct_raw)  # doctest: +SKIP
    >>> dsct_err = dsct_rel * np.hypot(e_ok[:, 1] / f_ok[:, 1], dsct_comp_err / dsct_comp)  # doctest: +SKIP

    >>> print(f'TOI-1853 RMS (unvetted, incl. S1): {1e3 * np.std(toi_unvetted):.2f} ppt')  # doctest: +SKIP
    >>> print(f'TOI-1853 RMS (vetted S2+S3+S4):    {1e3 * np.std(toi_rel):.2f} ppt '
    ...       f'(median formal error {1e3 * np.median(toi_err):.2f} ppt)')  # doctest: +SKIP
    >>> print(f'S1 (ASASSN-V J140530.18+165743.8):   std={1e3 * np.std(dsct_rel):.2f} ppt, '
    ...       f'ptp={1e3 * np.ptp(dsct_rel):.1f} ppt')  # doctest: +SKIP

    >>> curve = Table({
    ...     'bjd_tdb': t_bjd,
    ...     'jd_utc': jd_utc[valid],
    ...     'elapsed_min': elapsed_min[valid],
    ...     'toi1853_rel_flux': toi_rel,
    ...     'toi1853_rel_err': toi_err,
    ...     'dsct_rel_flux': dsct_rel,
    ...     'dsct_rel_err': dsct_err,
    ... })  # doctest: +SKIP
    >>> curve.write('toi1853_light_curve.ecsv', overwrite=True)  # doctest: +SKIP

    >>> print(f"{'BJD_TDB':>14} {'t(min)':>7} {'TOI-1853':>10} {'err':>8} {'S1 (DSCT)':>10} {'err':>8}")  # doctest: +SKIP
    >>> for row in curve[::4]:
    ...     print(f"{row['bjd_tdb']:14.6f} {row['elapsed_min']:7.1f} "
    ...           f"{row['toi1853_rel_flux']:10.5f} {row['toi1853_rel_err']:8.5f} "
    ...           f"{row['dsct_rel_flux']:10.5f} {row['dsct_rel_err']:8.5f}")  # doctest: +SKIP

Verified output:

.. code-block:: text

    Leave-one-out S1 (ASASSN-V/DSCT)   : std=50.61 ppt, ptp= 156.8 ppt
    Leave-one-out S2                   : std=28.81 ppt, ptp=  96.6 ppt
    Leave-one-out S3                   : std=25.96 ppt, ptp=  96.8 ppt
    Leave-one-out S4                   : std=26.42 ppt, ptp=  85.7 ppt
    TOI-1853 RMS (unvetted, incl. S1): 22.54 ppt
    TOI-1853 RMS (vetted S2+S3+S4):    3.92 ppt (median formal error 2.19 ppt)
    S1 (ASASSN-V J140530.18+165743.8):   std=51.31 ppt, ptp=156.6 ppt
           BJD_TDB  t(min)   TOI-1853      err  S1 (DSCT)      err
    2460480.392128     0.0    0.99404  0.00279    1.04699  0.00264
    2460480.400463    12.0    0.99576  0.00236    0.97067  0.00221
    2460480.408820    24.0    1.00490  0.00233    0.93300  0.00210
    2460480.417181    36.1    1.00598  0.00225    0.93195  0.00204
    2460480.425515    48.1    1.00383  0.00225    0.98948  0.00210
    2460480.433877    60.1    0.99682  0.00210    1.04637  0.00200
    2460480.442211    72.1    1.00002  0.00213    1.07361  0.00205
    2460480.450572    84.2    0.99685  0.00207    1.03388  0.00196

.. figure:: ../../_static/real_data/toi1853_comparison_vetting.png
    :alt: Two-panel comparison-star vetting plot showing leave-one-out normalized ratios before and after removing the variable star S1.
    :align: center

    Leave-one-out comparison vetting. Top: including S1 reveals a ~16% modulation and biases the remaining candidates' ratios. Bottom: keeping only S2, S3, and S4 leaves flat differential baselines at the 0.7–1.0% level.

.. figure:: ../../_static/real_data/toi1853_light_curves.png
    :alt: Two-panel final differential light curves versus BJD_TDB showing TOI 1853 before and after vetting comparison stars, and the full Delta Scuti pulsation cycle of ASASSN-V J140530.18+165743.8.
    :align: center

    Final differential light curves on a BJD_TDB timeline. Top: removing S1 eliminates the ~2.3% (22.5 ppt RMS) correlated wave on TOI 1853, leaving a 3.92 ppt baseline even through the late 18% cloud drop. Bottom: S1 (ASASSN-V J140530.18+165743.8) measured against S0 + S2 + S3 + S4 cleanly resolves more than one 86.6-minute pulsation cycle.

Notice two practical astrophysical points from this 32-frame subset:

* **Why the residual RMS (3.9 ppt) exceeds the formal error (2.2 ppt):**
  the difference comes from atmospheric scintillation, changing seeing
  (``FWHM`` shifts from 7.2 down to 4.3 px inside a fixed 11 px aperture), and
  first-order color extinction between ``TOI-1853`` (*BP - RP* = 1.10) and the
  comparison ensemble (*BP - RP* ≈ 1.0). Because the super-Neptune transit of
  TOI-1853 b has a depth of only ~1.7 ppt [1]_, detecting the transit itself
  requires the full unbinned SPARC4 cadence across all four channels and
  detrending against airmass/FWHM.
* **Comparison vetting protects bright targets:** blindly including the
  brightest neighbor (``S1``) injects an artificial ~2.3% RMS modulation into
  TOI 1853's light curve—over 13 times larger than the planet signal itself.

References
----------

.. [1] Naponiello, L., Mancini, L., Sozzetti, A. et al. (2023), *A
       super-massive Neptune-sized planet*. Nature, 622, 255–260.
       :doi:`10.1038/s41586-023-06499-2`, :bibcode:`2023Natur.622..255N`.

.. [2] Watson, C. L., Henden, A. A. & Price, A. (2006), *The International
       Variable Star Index (VSX)*. Society for Astronomical Sciences Annual
       Symposium, 25, 47. :bibcode:`2006SASS...25...47W`.
