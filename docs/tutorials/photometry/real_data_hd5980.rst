Real-data photometry: HD 5980 (OPD B&C + Ixon)
==============================================

Reduce and measure real *V*-band observations of **HD 5980** taken at
Observatório do Pico dos Dias (OPD/LNA) with the Boller & Chivens 60 cm
telescope and an Andor Ixon SN4335 camera. The raw dataset (about 4.2 MiB)
is hosted on `astropop-data <https://sparc4-dev.github.io/astropop-data/>`_.

.. note:: **Network download required**

    Building the plots downloads the archive through Astropy's cache and
    runs the reduction and measurement steps shown here, once per dataset.
    Subsequent builds reuse the cached archive. Running the recipe yourself
    uses the same cache.

    The WCS solver and online catalog queries remain manual; these parts
    are not run by the documentation build or offline doctests.

Instrument summary and header quirks
------------------------------------

Real FITS headers frequently contain formatting quirks or stale fields. From
the dataset's ``README.md``:

* **Detector:** Ixon SN4335, 2×2 binning (``512 × 512`` ``uint16`` images),
  pixel scale ``0.64 "/px``.
* **Noise & gain:** ``GAIN = 1.5 e-/ADU``, ``RDNOISE = 6.3 e-`` (stored as
  strings in the FITS header).
* **Filter & exposure:** *V* band, 30 s science frames. ``EXPTIME`` is stored
  as a comma-decimal string (e.g. ``'30,00000'``), so it must be normalized
  before converting to ``float``.
* **Stale coordinates:** ``BIAS`` and ``FLAT`` frames carry unrelated ``RA`` /
  ``DEC`` values; only the science headers point to HD 5980
  (``00:59:26``, ``-72:09:53``).

Download and index the dataset
------------------------------

Fetch the ZIP archive, extract it into a working directory, and index all FITS
headers with :class:`~astropop.file_collection.FitsFileGroup`::

    from pathlib import Path
    from zipfile import ZipFile
    from astropy.utils.data import download_file
    from astropop.file_collection import FitsFileGroup

    url = 'https://sparc4-dev.github.io/astropop-data/downloads/opd_ixon_bc_hd5980.zip'
    archive = download_file(url, cache=True)

    workdir = Path('hd5980_data')
    with ZipFile(archive) as zf:
        zf.extractall(workdir)

    root = workdir / 'raw_images' / 'opd_ixon_bc_hd5980'
    group = FitsFileGroup(location=str(root), ext=0)

    bias_files = group.filtered({'OBSTYPE': 'BIAS'}).files
    flat_files = group.filtered({'OBSTYPE': 'FLAT', 'FILTER': 'V'}).files
    sci_files = group.filtered({'OBSTYPE': 'SCIENCE', 'FILTER': 'V'}).files
    print(f'Found: {len(bias_files)} bias, {len(flat_files)} flat, {len(sci_files)} science')

Verified output on this dataset:

.. code-block:: text

    Found: 5 bias, 5 flat, 5 science

Build master calibrations and reduce science frames
---------------------------------------------------

Combine the bias frames, normalize each flat after bias subtraction, calibrate
all five science exposures, register them on a central window, and build a
median stack. Note that ``EXPTIME`` is parsed by replacing ``','`` with ``'.'``::

    import numpy as np
    from astropy import units as u
    from astropop.framedata import read_framedata
    from astropop.image import imarith, imcombine
    from astropop.image.processing import subtract_bias, flat_correct
    from astropop.image.register import register_framedata_list

    master_bias = imcombine([read_framedata(f, unit='adu') for f in bias_files],
                            method='median', dtype='float32')
    print(f'Master bias: shape={master_bias.shape}, '
          f'median={np.median(master_bias.data):.1f} ADU, '
          f'std={np.std(master_bias.data):.1f} ADU')

    norm_flats, flat_levels = [], []
    for f in flat_files:
        corr = subtract_bias(read_framedata(f, unit='adu'), master_bias)
        lvl = float(np.median(corr.data))
        flat_levels.append(lvl)
        norm_flats.append(imarith(corr, lvl * u.adu, '/'))
    master_flat = imcombine(norm_flats, method='median', dtype='float32')
    print('Flat medians (ADU):', [round(x, 1) for x in flat_levels])
    print(f'Master flat: median={np.median(master_flat.data):.3f}, '
          f'p5={np.percentile(master_flat.data, 5):.3f}, '
          f'p95={np.percentile(master_flat.data, 95):.3f}')

    calibrated = []
    for f in sci_files:
        raw = read_framedata(f, unit='adu')
        exptime = float(str(raw.meta['EXPTIME']).replace(',', '.'))
        corr = flat_correct(subtract_bias(raw, master_bias), master_flat)
        corr.meta['EXPTIME'] = exptime
        calibrated.append(corr)

    aligned = register_framedata_list(calibrated, ref_image=0, upsample_factor=10,
                                      window=(slice(64, 448), slice(64, 448)))
    for i, fr in enumerate(aligned):
        dx = fr.meta['astropop registration_shift_x']
        dy = fr.meta['astropop registration_shift_y']
        print(f'Shift frame {i}: dx={dx:+.2f}, dy={dy:+.2f} px')

    combined = imcombine(aligned, method='median', dtype='float32')
    print(f'Combined: shape={combined.shape}, median={np.median(combined.data):.1f} ADU')

Verified output:

.. code-block:: text

    Master bias: shape=(512, 512), median=400.0 ADU, std=2.8 ADU
    Flat medians (ADU): [20259.0, 20221.0, 20193.0, 20173.0, 20152.0]
    Master flat: median=1.000, p5=0.983, p95=1.016
    Shift frame 0: dx=+0.00, dy=+0.00 px
    Shift frame 1: dx=-0.40, dy=-0.40 px
    Shift frame 2: dx=-0.20, dy=+0.00 px
    Shift frame 3: dx=+0.10, dy=+0.70 px
    Shift frame 4: dx=+0.00, dy=+0.90 px
    Combined: shape=(512, 512), median=77.5 ADU

.. plot::
    :include-source: false
    :alt: Combined V-band CCD image of the HD 5980 field displayed with an asinh stretch and a colorbar in ADU.
    :caption: Registered median-combined V-band image of HD 5980 (five 30 s exposures, 512 × 512 px).

    import matplotlib.pyplot as plt
    from astropy.visualization import simple_norm
    from workflow_figures import load_real_data

    # Replay the documented reduction; Astropy caches the archive download.
    values = load_real_data('hd5980')
    pixels = values['combined_adu']
    fig, ax = plt.subplots(figsize=(5.6, 4.6), layout='constrained')
    shown = ax.imshow(pixels, origin='lower', cmap='gray',
                      norm=simple_norm(pixels, 'asinh', percent=99.5))
    fig.colorbar(shown, ax=ax, label='Signal (ADU)')
    ax.set(title='HD 5980: registered median stack',
           xlabel='x (pixel)', ylabel='y (pixel)')

.. tip:: **Scaling to full observing nights**

    This subset holds only 15 small ``512 × 512`` frames. For a full night of
    observations, pass FITS paths directly to ``imcombine(..., dtype='float32',
    use_disk_cache=True)`` and pass ``inplace=True`` to
    ``register_framedata_list`` once calibrated exposures are saved to disk.
    See :ref:`imcombine-memory-planning`.

Estimate sky, detect stars and measure in electrons
---------------------------------------------------

Convert the combined image from ADU to **electrons** using ``gain = 1.5 e-/ADU``
*before* calling :func:`~astropop.photometry.aperture_photometry`, then pass
``gain=1.0``. Because ``aperture_photometry`` divides the input array by
``gain`` without multiplying returned fluxes back up, converting first ensures
both fluxes and Poisson errors are on the true electron scale::

    from astropop.photometry import background, daofind, aperture_photometry

    gain = 1.5  # e-/ADU (from instrument README)
    combined_e = combined.data * gain

    sky_e, rms_e = background(combined_e, box_size=64, filter_size=3, global_bkg=False)
    sources = daofind(combined_e, threshold=10, background=sky_e, noise=rms_e, fwhm=3.5)

    measured = aperture_photometry(combined_e, sources['x'], sources['y'],
                                   r=6.0, r_ann=(10.0, 15.0),
                                   gain=1.0, bkg_error=rms_e,
                                   mask=combined.mask, pixel_flags=combined.flags)

    order = np.argsort(measured['flux'])[::-1]
    print(f'Sky median={np.median(sky_e):.1f} e-, rms median={np.median(rms_e):.2f} e-, '
          f'detected={len(sources)}, unflagged={(measured["flags"] == 0).sum()}')
    print(f"{'rank':>4} {'x':>7} {'y':>7} {'flux (e-)':>12} {'err (e-)':>9} {'err%':>5} {'flags':>5}")
    for rank, idx in enumerate(order[:10], 1):
        r = measured[idx]
        print(f"{rank:4d} {r['x']:7.2f} {r['y']:7.2f} {r['flux']:12.0f} "
              f"{r['flux_error']:9.0f} {100 * r['flux_error'] / r['flux']:5.2f} {r['flags']:5d}")

Verified output (top 10 brightest detections):

.. code-block:: text

    Sky median=111.3 e-, rms median=12.19 e-, detected=166, unflagged=154
    rank       x       y    flux (e-)  err (e-)  err% flags
       1  224.41  238.59       562709       772  0.14     0
       2  309.15  277.61       272188       543  0.20     0
       3  272.64   74.56       237250       573  0.24     0
       4  287.09   86.08       169426       532  0.31     0
       5  277.83   46.93        98786       438  0.44     0
       6  293.63   41.49        73000       411  0.56     0
       7  344.09  133.97        65916       383  0.58     0
       8  289.07   62.69        65675       407  0.62     0
       9  286.56   21.84        59085       388  0.66     0
      10  153.36  267.71        58340       295  0.51     0

.. plot::
    :include-source: false
    :alt: Two-panel plot of the estimated HD 5980 sky background map in electrons and the background-subtracted image with all 166 detected stars circled and the top five brightest labeled.
    :caption: Estimated sky background (left) and sky-subtracted image with the 166 ``daofind`` detections circled and the five brightest ranked sources labeled (right).

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.visualization import simple_norm
    from matplotlib.patches import Circle
    from workflow_figures import load_real_data

    values = load_real_data('hd5980')
    sky = values['sky_e']
    subtracted = values['combined_adu'] * values['gain'] - sky
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout='constrained')
    shown = axes[0].imshow(sky, origin='lower', cmap='viridis')
    fig.colorbar(shown, ax=axes[0], label='Sky (electron)', shrink=0.85)
    axes[0].set_title('Estimated sky background')
    axes[1].imshow(subtracted, origin='lower', cmap='gray',
                   norm=simple_norm(subtracted, 'asinh', percent=99.5))

    # Mark every detection, but label only the five brightest measured stars.
    for x, y in zip(values['x'], values['y']):
        axes[1].add_patch(Circle((x, y), 6, fill=False, color='cyan', lw=0.6))
    for rank, index in enumerate(np.argsort(values['flux_e'])[::-1][:5], 1):
        axes[1].annotate(str(rank), (values['x'][index], values['y'][index]),
                         xytext=(7, 7), textcoords='offset points',
                         color='yellow', fontsize=9)
    axes[1].set_title(f"Sky-subtracted image: {len(values['x'])} detections")
    for ax in axes:
        ax.set(xlabel='x (pixel)', ylabel='y (pixel)')

.. plot::
    :include-source: false
    :alt: Brightest-star cutout with its source aperture and sky annulus, beside the measured pixel intensity versus distance from its centroid. The radial profile marks the same six-pixel aperture and ten-to-fifteen-pixel sky annulus.
    :caption: The brightest detection (rank 1) in detector space and radius space. Cyan marks r = 6 px; orange marks r_ann = (10, 15) px. Gray points are individual pixels, the black curve is the median in one-pixel radial bins, and the dashed line is the measured annulus sky. This observed profile helps inspect wings and neighbors; it is neither a fitted PSF model nor cumulative aperture flux.

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.visualization import simple_norm
    from matplotlib.patches import Circle
    from workflow_figures import load_real_data

    values = load_real_data('hd5980')
    index = np.argmax(values['flux_e'])
    x, y = values['x'][index], values['y'][index]
    x0, y0 = int(round(x)) - 24, int(round(y)) - 24
    cutout = values['combined_adu'][y0:y0 + 49, x0:x0 + 49]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    ax = axes[0]
    shown = ax.imshow(cutout, origin='lower', cmap='gray',
                      extent=(x0 - 0.5, x0 + 48.5, y0 - 0.5, y0 + 48.5),
                      norm=simple_norm(cutout, 'asinh', percent=99.5))
    fig.colorbar(shown, ax=ax, label='Signal (ADU)')

    # Keep detector coordinates so aperture centers match the measured table.
    ax.plot(x, y, '+', color='white', ms=10)
    ax.add_patch(Circle((x, y), 6, fill=False, color='cyan', lw=1.8,
                        label='Aperture: 6 px'))
    for radius in (10, 15):
        ax.add_patch(Circle((x, y), radius, fill=False, color='orange',
                            ls='--', lw=1.5,
                            label='Sky annulus: 10–15 px' if radius == 10 else None))
    ax.set(title='HD 5980: brightest detection',
           xlabel='x (pixel)', ylabel='y (pixel)')
    ax.legend(loc='lower left', fontsize='small')

    # Use distances from the measured fractional centroid, retaining the sky level.
    yy, xx = np.indices(cutout.shape)
    radius = np.hypot(xx + x0 - x, yy + y0 - y)
    selected = (radius < 22) & np.isfinite(cutout)
    edges = np.arange(23)
    medians = [np.median(cutout[(radius >= inner) & (radius < outer)])
               for inner, outer in zip(edges[:-1], edges[1:])]
    ax = axes[1]
    ax.axvspan(0, 6, color='cyan', alpha=0.15, label='Source aperture')
    ax.axvspan(10, 15, color='orange', alpha=0.2, label='Sky annulus')
    ax.scatter(radius[selected], cutout[selected], s=6, color='0.6', alpha=0.35,
                rasterized=True, label='Individual pixels')
    ax.plot(edges[:-1] + 0.5, medians, 'k.-', label='Radial-bin median')
    ax.axhline(values['bkg_e'][index] / values['gain'], color='C3', ls='--',
                label='Measured annulus sky')
    ax.axvline(6, color='cyan', lw=1.5)
    for boundary in (10, 15):
        ax.axvline(boundary, color='orange', ls='--', lw=1)
    ax.set(xlim=(0, 22), yscale='linear', title='Observed radial intensity profile',
           xlabel='Radius from measured centroid (pixel)', ylabel='Pixel signal (ADU)')
    ax.set_ylim(0, np.max(cutout[selected]) * 1.15)
    ax.legend(fontsize='x-small')

Inspect the 12 flagged sources (near frame edges or overlapping apertures) and
verify that this crowded SMC/HD 5980 field does not place neighbor stars inside
a target's ``10–15 px`` sky annulus before publishing absolute magnitudes.
The profile retains the sky pedestal and shows stellar wings extending into
that annulus. Its dashed level is the local estimator, not an independently
known sky value; contamination can bias both the subtracted sky and aperture
flux. Use this diagnostic to revisit the radii and aperture corrections.

Solve the WCS with Astrometry.net
----------------------------------

Before matching detections to an online catalog, attach a fitted WCS to
``combined.fits``. The ``512 × 512`` field at ``0.64 "/px`` spans
``5.5 × 5.5 arcmin``, which matches the ``index-5202`` scale (``4.0–5.6 arcmin``)
from Astrometry.net's ``index-5200/LITE`` catalog. You only need the HEALPix
tile containing HD 5980 (``RA = 14.86°``, ``Dec = -72.16°``), not the entire
all-sky series. Check the tile number with Astrometry.net's ``get-healpix``
utility:

.. code-block:: text

    $ get-healpix -N 2 -- 14.8583 -72.1647
    (RA, DEC) = (14.8583, -72.1647) degrees
    Healpix=32 in the XY scheme (bighp=8, x=0, y=0)
      healpix=32 in the NESTED scheme.
    Healpix is bounded by RA=[0, 90], Dec=[-90, -41.8103] degrees.

Download only ``index-5202-32.fits`` (about 97 MiB; add ``index-5201-32.fits``
for finer ``2.8–4.0 arcmin`` quads if needed), save the combined image, and
solve with :class:`~astropop.astrometry.AstrometrySolver`:

.. code-block:: python

    import shutil
    from astropop.astrometry import AstrometrySolver

    index_dir = Path('astrometry_indexes').resolve()
    index_dir.mkdir(exist_ok=True)
    index_url = (
        'https://portal.nersc.gov/project/cosmo/temp/dstn/'
        'index-5200/LITE/index-5202-32.fits'
    )
    cached_index = Path(download_file(index_url, cache=True))
    index_path = index_dir / 'index-5202-32.fits'
    if not index_path.exists():
        shutil.copy2(cached_index, index_path)

    combined_path = workdir / 'hd5980_combined.fits'
    combined.write(combined_path, overwrite=True)

    solver = AstrometrySolver()
    options = {
        'ra': 14.8583,
        'dec': -72.1647,
        'radius': 0.5,
        'scale-low': 0.55,
        'scale-high': 0.75,
        'scale-units': 'arcsecperpix',
        'index-dir': str(index_dir),
        'crpix-center': None,
    }
    solution = solver.solve_field(str(combined_path), options=options,
                                  stdout_loglevel='INFO')

    combined.wcs = solution.wcs
    solved_path = workdir / 'hd5980_combined_wcs.fits'
    combined.write(solved_path, overwrite=True)
    print(f'Solved WCS attached; correspondences: {len(solution.correspondences)}')

Calibrate *V*-band magnitudes with an online catalog
----------------------------------------------------

Using the WCS attached above (see also
:doc:`../astrometry_catalogs/astrometry_net` and
:doc:`../astrometry_catalogs/astrometric_calibration`), query an online *V*-band
reference survey covering the ``5.5 × 5.5 arcmin`` field around HD 5980.
``vizier.ucac4`` provides APASS ``'V'`` magnitudes and
errors; save a local snapshot for reproducibility, match sky positions, and fit
an inverse-variance-weighted zero point:

.. code-block:: python

    from datetime import datetime, timezone
    from astropy.coordinates import SkyCoord
    from astropop.catalogs import vizier

    sky = combined.wcs.pixel_to_world(measured['x'], measured['y'])

    center = SkyCoord('00:59:26 -72:09:53', unit=('hourangle', 'deg'), frame='icrs')
    catalog = vizier.ucac4(center, '5 arcmin', band=['V'], find_mirror=True)

    # Save a dated snapshot with query provenance for repeatable reductions.
    snapshot = catalog.table()
    snapshot.meta.update({
        'service': 'VizieR', 'catalog': 'UCAC4', 'band': 'V',
        'retrieved_utc': datetime.now(timezone.utc).isoformat(),
    })
    snapshot.write('hd5980_ucac4_V.ecsv', overwrite=True)

    ref_coords = catalog.get_coordinates()
    ref_v = catalog.magnitude('V')
    index, separation, _ = ref_coords.match_to_catalog_sky(sky)

    # Keep unique, unflagged, positive matches with valid catalog errors.
    unique = np.bincount(index, minlength=len(measured))[index] == 1
    flux, flux_err = measured['flux'][index], measured['flux_error'][index]
    usable = ((separation < 1.0 * u.arcsec) & unique
              & (measured['flags'][index] == 0)
              & np.isfinite(flux) & (flux > 0)
              & np.isfinite(flux_err) & (flux_err > 0)
              & np.isfinite(ref_v.nominal)
              & np.isfinite(ref_v.uncertainty) & (ref_v.uncertainty > 0))

    # Median of 30 s exposures preserves the single-exposure count scale.
    exptime = 30.0
    m_inst = -2.5 * np.log10(flux[usable] / exptime)
    m_inst_err = 2.5 / np.log(10) * flux_err[usable] / flux[usable]

    offsets = ref_v.nominal[usable] - m_inst
    offset_err = np.hypot(ref_v.uncertainty[usable], m_inst_err)
    weights = 1.0 / np.square(offset_err)
    zero_point = np.sum(weights * offsets) / np.sum(weights)
    zero_point_err = 1.0 / np.sqrt(np.sum(weights))

    print(f'Matched V standards: {usable.sum()}')
    print(f'ZP_V = {zero_point:.3f} +/- {zero_point_err:.3f} mag')
    print(f'RMS offset residual = {np.std(offsets - zero_point):.3f} mag')

    # Apply the fitted zero point to all unflagged, positive field stars.
    good = ((measured['flags'] == 0) & np.isfinite(measured['flux'])
            & (measured['flux'] > 0) & np.isfinite(measured['flux_error'])
            & (measured['flux_error'] > 0))
    m_inst_all = -2.5 * np.log10(measured['flux'][good] / exptime)
    m_inst_err_all = (2.5 / np.log(10)
                      * measured['flux_error'][good] / measured['flux'][good])
    mag_v = m_inst_all + zero_point
    mag_v_err = np.hypot(m_inst_err_all, zero_point_err)
    sky_good = sky[good]

    print(f'\nCalibrated {good.sum()} field stars (brightest 10):')
    print(f"{'ra (deg)':>10} {'dec (deg)':>10} {'V (mag)':>8} {'err':>6}")
    for idx in np.argsort(mag_v)[:10]:
        print(f'{sky_good[idx].ra.deg:10.5f} {sky_good[idx].dec.deg:10.5f} '
              f'{mag_v[idx]:8.3f} {mag_v_err[idx]:6.3f}')

Because this field is in the SMC and HD 5980 itself is a bright luminous blue
variable, exclude HD 5980, saturated stars, and blended neighbors from the
zero-point fit. See :doc:`../astrometry_catalogs/online_catalogs` and
:doc:`photometric_calibration` for mirror handling, check-star validation, and
color/extinction caveats.
