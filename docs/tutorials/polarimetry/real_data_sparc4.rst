Real-data polarimetry: Hilt 652 (SPARC4 channel 1)
====================================================

Reduce and fit real dual-beam polarimetry of the polarized standard star
**Hilt 652** from **SPARC4** channel 1 (2023-06-04). The archive (about 36 MiB)
is hosted on `astropop-data <https://sparc4-dev.github.io/astropop-data/>`_ and
includes both a 16-position **half-wave (``L2``)** sequence and a 16-position
**quarter-wave (``L4``)** sequence together with matching dome flats and zero
frames.

This guide runs each step **once** in order:

1. Download the archive and build master zero and dome-flat calibrations.
2. Detect all stars on a reference frame, classify the Savart ordinary/extraordinary
   beams, and measure **all** paired field stars.
3. Solve the WCS from the already-classified **ordinary beam** using a single
   Astrometry.net ``index-5202`` tile.
4. Calibrate total-intensity photometry (``F_o + F_e``) of **all** field stars
   against APASS9 ``'g_'`` using that WCS.
5. Track the brightest pair (Hilt 652) across the ``L2`` and ``L4`` sequences
   and fit the Stokes parameters.

.. note:: **Network download required**

    Building the plots downloads the archive through Astropy's cache and
    runs the reduction and measurement steps shown here, once per dataset.
    Subsequent builds reuse the cached archive. Running the recipe yourself
    uses the same cache.

    The WCS solver and online catalog queries remain manual; these parts
    are not run by the documentation build or offline doctests.

Dataset layout and instrument headers
-------------------------------------

Each frame is ``1024 × 1024`` (``uint16``) with the following key header cards:

* **Zero frames:** ``OBSTYPE = 'ZERO'`` (3 frames, ``000829``–``000831``).
* **Polarimetric dome flats:** ``OBSTYPE = 'FLAT'``, ``INSTMODE = 'POLAR'``
  (3 frames, ``000800``–``000802``).
* **Half-wave sequence:** ``OBSTYPE = 'OBJECT'``, ``WPSEL = 'L2'``,
  ``WPPOS = 1..16`` (16 frames, ``000471``–``000486``).
* **Quarter-wave sequence:** ``OBSTYPE = 'OBJECT'``, ``WPSEL = 'L4'``,
  ``WPPOS = 1..16`` (16 frames, ``000487``–``000502``).
* **Gain & read noise:** ``GAIN = 3.37``, ``RDNOISE = 6.66`` (and ``EMGAIN = 2``).
  Retarder angles are spaced by ``22.5°`` as ``psi = (WPPOS - 1) * 22.5``.

1. Download and build master calibrations
-----------------------------------------

Fetch the archive, index it with
:class:`~astropop.file_collection.FitsFileGroup`, and build the master zero and
normalized polarimetric dome flat::

    from pathlib import Path
    from zipfile import ZipFile
    import numpy as np
    from astropy import units as u
    from astropy.utils.data import download_file
    from astropop.file_collection import FitsFileGroup
    from astropop.framedata import read_framedata
    from astropop.image import imarith, imcombine
    from astropop.image.processing import subtract_bias, flat_correct

    url = 'https://sparc4-dev.github.io/astropop-data/downloads/sparc4-minidata-polarimetry.zip'
    archive = download_file(url, cache=True)

    workdir = Path('sparc4_data')
    with ZipFile(archive) as zf:
        zf.extractall(workdir)

    root = (workdir / 'raw_images' / 'sparc4-minidata-polarimetry'
            / 'sparc4acs1' / '20230604')
    group = FitsFileGroup(location=str(root), ext=0)

    zero_files = group.filtered({'OBSTYPE': 'ZERO'}).files
    dflat_files = group.filtered({'OBSTYPE': 'FLAT', 'INSTMODE': 'POLAR'}).files
    l2_files = sorted(group.filtered({'OBSTYPE': 'OBJECT', 'WPSEL': 'L2'}).files)
    l4_files = sorted(group.filtered({'OBSTYPE': 'OBJECT', 'WPSEL': 'L4'}).files)

    master_zero = imcombine([read_framedata(f, unit='adu') for f in zero_files],
                            method='median', dtype='float32')
    norm_flats = []
    for f in dflat_files:
        corr = subtract_bias(read_framedata(f, unit='adu'), master_zero)
        norm_flats.append(imarith(corr, float(np.median(corr.data)) * u.adu, '/'))
    master_dflat = imcombine(norm_flats, method='median', dtype='float32')

2. Detect stars, classify beams and measure all pairs once
----------------------------------------------------------

Calibrate the first ``L2`` exposure as ``ref_frame``, detect stars with
:func:`~astropop.photometry.daofind`, classify ordinary (``O``) and
extraordinary (``E``) beams via the Savart displacement
(``dx ≈ +9.6 px``, ``dy ≈ +42.0 px``), and measure both beams of **every**
classified pair in electrons. All downstream steps (WCS, photometric
calibration, and polarimetry target selection) reuse these arrays directly::

    from astropop.photometry import background, daofind, aperture_photometry
    from astropop.polarimetry import match_pairs, SLSDualBeamPolarimetry

    gain = 3.37     # e-/ADU (header value; EMGAIN=2 is noted below)
    exptime = 20.0  # seconds per exposure (from EXPTIME header)

    ref_frame = flat_correct(subtract_bias(read_framedata(l2_files[0], unit='adu'),
                                           master_zero), master_dflat)
    sky0, rms0 = background(ref_frame.data, box_size=64, filter_size=3, global_bkg=False)
    det0 = daofind(ref_frame.data, threshold=20, background=sky0, noise=rms0, fwhm=4.0)
    pairs0 = match_pairs(det0['x'], det0['y'], 9.6, 42.0, tolerance=3.0)

    xo, yo = det0['x'][pairs0['o']], det0['y'][pairs0['o']]
    xe, ye = det0['x'][pairs0['e']], det0['y'][pairs0['e']]
    flux_o_det = det0['flux'][pairs0['o']]

    # Convert ADU to electrons before calling aperture_photometry with gain=1.0.
    meas_o = aperture_photometry(ref_frame.data * gain, xo, yo,
                                 r=10.0, r_ann=(16.0, 22.0), gain=1.0,
                                 bkg_error=rms0 * gain,
                                 mask=ref_frame.mask, pixel_flags=ref_frame.flags)
    meas_e = aperture_photometry(ref_frame.data * gain, xe, ye,
                                 r=10.0, r_ann=(16.0, 22.0), gain=1.0,
                                 bkg_error=rms0 * gain,
                                 mask=ref_frame.mask, pixel_flags=ref_frame.flags)

    total_flux = np.asarray(meas_o['flux'] + meas_e['flux'])
    total_err = np.hypot(meas_o['flux_error'], meas_e['flux_error'])
    pair_good = ((meas_o['flags'] == 0) & (meas_e['flags'] == 0)
                 & np.isfinite(total_flux) & (total_flux > 0)
                 & np.isfinite(total_err) & (total_err > 0))
    best = int(np.argmax(total_flux))

    print(f'Classified pairs: {len(pairs0)}; unflagged: {pair_good.sum()}')
    print(f'Hilt 652 ref beams: O=({xo[best]:.2f}, {yo[best]:.2f}), '
          f'E=({xe[best]:.2f}, {ye[best]:.2f})')

.. plot::
    :include-source: false
    :alt: Two-panel figure showing the SPARC4 channel 1 reference frame with all 15 classified Savart pairs connected on the left, and a zoomed cutout around Hilt 652 showing the ordinary and extraordinary apertures and sky annuli on the right.
    :caption: Classified Savart-plate pairs on the reference ``L2`` frame (left) and zoomed cutout of Hilt 652 showing the 10 px apertures (solid) and 16–22 px sky annuli (dashed) for ordinary (cyan) and extraordinary (orange) beams (right).

    import matplotlib.pyplot as plt
    from astropy.visualization import simple_norm
    from matplotlib.patches import Circle
    from workflow_figures import load_real_data

    values = load_real_data('sparc4')
    pixels = values['reference_adu']
    best = int(values['best'])
    xo, yo = values['xo'], values['yo']
    xe, ye = values['xe'], values['ye']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout='constrained')
    norm = simple_norm(pixels, 'asinh', percent=99.5)
    axes[0].imshow(pixels, origin='lower', cmap='gray', norm=norm)

    # Each line joins the two measured beams of one physical field star.
    for x1, y1, x2, y2 in zip(xo, yo, xe, ye):
        axes[0].plot([x1, x2], [y1, y2], '-', color='yellow', lw=0.7)
    axes[0].scatter(xo, yo, s=25, facecolors='none', edgecolors='cyan', label='Ordinary')
    axes[0].scatter(xe, ye, s=25, facecolors='none', edgecolors='orange', label='Extraordinary')
    axes[0].set_title(f'Classified Savart pairs: {len(xo)}')
    axes[0].legend(fontsize='small')

    # Show both target beams using the same pixel coordinates and stretch.
    axes[1].imshow(pixels, origin='lower', cmap='gray', norm=norm)
    for x, y, color, label in [(xo[best], yo[best], 'cyan', 'O'),
                               (xe[best], ye[best], 'orange', 'E')]:
        for radius in (10, 16, 22):
            axes[1].add_patch(Circle((x, y), radius, fill=False, color=color,
                                     ls='-' if radius == 10 else '--'))
        axes[1].annotate(label, (x, y), xytext=(12, 8),
                         textcoords='offset points', color=color)
    axes[1].set(xlim=(min(xo[best], xe[best]) - 32, max(xo[best], xe[best]) + 32),
                ylim=(min(yo[best], ye[best]) - 30, max(yo[best], ye[best]) + 30),
                title='Hilt 652: apertures and sky annuli')
    for ax in axes:
        ax.set(xlabel='x (pixel)', ylabel='y (pixel)')

3. Solve the WCS from the ordinary beam only
--------------------------------------------

Because polarimetric frames contain two copies of every star, pass only the
already-classified **ordinary beam** (``xo``, ``yo``, ``flux_o_det``) to
:func:`~astropop.astrometry.solve_astrometry_xy`. Remember to add ``1.0`` to
convert zero-based ``daofind`` positions to **one-based** FITS pixels.

SPARC4 channel 1 covers ``~5.8 × 5.8 arcmin`` (``1024 × 1024`` at
``~0.34 "/px``), matching ``index-5202`` (``4.0–5.6 arcmin``) in
``index-5200/LITE``. Check which HEALPix tile contains Hilt 652
(``RA = 280.00°``, ``Dec = -12.40°``):

.. code-block:: text

    $ get-healpix -N 2 -- 280.0042 -12.4017
    (RA, DEC) = (280.004, -12.4017) degrees
    Healpix=28 in the XY scheme (bighp=7, x=0, y=0)
      healpix=28 in the NESTED scheme.
    Healpix is bounded by RA=[247.5, 292.5], Dec=[-41.8103, 0] degrees.

Download only ``index-5202-28.fits`` (about 97 MiB; add ``index-5201-28.fits``
for finer ``2.8–4.0 arcmin`` quads if needed) and solve:

.. code-block:: python

    import shutil
    from astropop.astrometry import solve_astrometry_xy

    index_dir = Path('astrometry_indexes').resolve()
    index_dir.mkdir(exist_ok=True)
    index_url = (
        'https://portal.nersc.gov/project/cosmo/temp/dstn/'
        'index-5200/LITE/index-5202-28.fits'
    )
    cached_index = Path(download_file(index_url, cache=True))
    index_path = index_dir / 'index-5202-28.fits'
    if not index_path.exists():
        shutil.copy2(cached_index, index_path)

    # Sort the already-classified ordinary beam brightest-first in 1-based FITS pixels.
    order = np.argsort(flux_o_det)[::-1]
    height, width = ref_frame.shape
    options = {
        'ra': 280.0042,
        'dec': -12.4017,
        'radius': 0.5,
        'scale-low': 0.28,
        'scale-high': 0.42,
        'scale-units': 'arcsecperpix',
        'index-dir': str(index_dir),
        'crpix-center': None,
    }
    solution = solve_astrometry_xy(xo[order] + 1.0, yo[order] + 1.0,
                                   flux_o_det[order],
                                   width=width, height=height,
                                   image_header=ref_frame.header,
                                   options=options, stdout_loglevel='INFO')

    ref_frame.wcs = solution.wcs
    ref_frame.write(workdir / 'hilt652_ref_wcs.fits', overwrite=True)
    print(f'Ordinary-beam stars passed: {len(xo)}; '
          f'correspondences: {len(solution.correspondences)}')

See :doc:`../astrometry_catalogs/astrometry_net` for additional solver options.

4. Calibrate total-intensity photometry of all field stars
----------------------------------------------------------

Summing ``F_o + F_e`` removes the retarder modulation. Using the arrays
already measured in Step 2 (``total_flux``, ``total_err``, ``pair_good``) and
the ordinary-beam WCS attached in Step 3, match all paired stars against
APASS9 ``'g_'`` (note the trailing underscore in ``vizier.apass9``'s Sloan
*g'* band name), fit the zero point, and calibrate every unflagged pair:

.. code-block:: python

    from datetime import datetime, timezone
    from astropy.coordinates import SkyCoord
    from astropop.catalogs import vizier

    sky = ref_frame.wcs.pixel_to_world(xo, yo)

    center = SkyCoord('18:40:01 -12:24:06', unit=('hourangle', 'deg'), frame='icrs')
    catalog = vizier.apass9(center, '5 arcmin', band=['g_'], find_mirror=True)

    snapshot = catalog.table()
    snapshot.meta.update({
        'service': 'VizieR', 'catalog': 'APASS9', 'band': 'g_',
        'retrieved_utc': datetime.now(timezone.utc).isoformat(),
    })
    snapshot.write('hilt652_apass9_g.ecsv', overwrite=True)

    ref_coords = catalog.get_coordinates()
    ref_g = catalog.magnitude('g_')
    index, separation, _ = ref_coords.match_to_catalog_sky(sky)

    unique = np.bincount(index, minlength=len(total_flux))[index] == 1
    usable = ((separation < 1.0 * u.arcsec) & unique & pair_good[index]
              & np.isfinite(ref_g.nominal)
              & np.isfinite(ref_g.uncertainty) & (ref_g.uncertainty > 0))

    m_inst_match = -2.5 * np.log10(total_flux[index[usable]] / exptime)
    m_inst_err_match = (2.5 / np.log(10)
                        * total_err[index[usable]] / total_flux[index[usable]])
    offsets = ref_g.nominal[usable] - m_inst_match
    offset_err = np.hypot(ref_g.uncertainty[usable], m_inst_err_match)
    weights = 1.0 / np.square(offset_err)
    zp_g = np.sum(weights * offsets) / np.sum(weights)
    zp_g_err = 1.0 / np.sqrt(np.sum(weights))

    print(f"Matched APASS9 g' standards: {usable.sum()}")
    print(f'ZP_g = {zp_g:.3f} +/- {zp_g_err:.3f} mag')
    print(f'RMS offset residual = {np.std(offsets - zp_g):.3f} mag')

    # Apply ZP_g to all unflagged paired stars in the field.
    m_inst_all = -2.5 * np.log10(total_flux[pair_good] / exptime)
    m_inst_err_all = (2.5 / np.log(10)
                      * total_err[pair_good] / total_flux[pair_good])
    mag_g = m_inst_all + zp_g
    mag_g_err = np.hypot(m_inst_err_all, zp_g_err)
    sky_good = sky[pair_good]

    print(f'\nCalibrated {pair_good.sum()} paired field stars:')
    band_label = "g' (mag)"
    print(f"{'ra (deg)':>10} {'dec (deg)':>10} {band_label:>8} {'err':>6}")
    for idx in np.argsort(mag_g):
        print(f'{sky_good[idx].ra.deg:10.5f} {sky_good[idx].dec.deg:10.5f} '
              f'{mag_g[idx]:8.3f} {mag_g_err[idx]:6.3f}')

Remember that ``total_flux`` uses the raw header ``GAIN = 3.37``; any
``EMGAIN`` factor cancels out in differential polarimetry and relative
photometry, but shifts the absolute zero point by a constant offset. See
:doc:`../photometry/photometric_calibration` and
:doc:`../photometry/real_data_hd5980` for check-star validation and
color/extinction caveats.

5. Fit Hilt 652 half-wave (``L2``) and quarter-wave (``L4``) polarimetry
------------------------------------------------------------------------

Track the reference Hilt 652 beam positions (``xo[best]``, ``yo[best]``,
``xe[best]``, ``ye[best]``) across the remaining exposures in each sequence,
and fit with :class:`~astropop.polarimetry.SLSDualBeamPolarimetry`::

    def measure_target_sequence(files, xo0, yo0, xe0, ye0, gain=3.37):
        """Measure one classified Savart pair across a retarder sequence."""
        psi, f_o, f_e, e_o, e_e = [], [], [], [], []
        for f in files:
            fr = flat_correct(subtract_bias(read_framedata(f, unit='adu'),
                                            master_zero), master_dflat)
            # Track small guiding drifts relative to the reference pair positions.
            sky, rms = background(fr.data, box_size=64, filter_size=3, global_bkg=False)
            det = daofind(fr.data, threshold=20, background=sky, noise=rms, fwhm=4.0)
            io = int(np.argmin((det['x'] - xo0)**2 + (det['y'] - yo0)**2))
            ie = int(np.argmin((det['x'] - xe0)**2 + (det['y'] - ye0)**2))

            meas = aperture_photometry(fr.data * gain,
                                       [det['x'][io], det['x'][ie]],
                                       [det['y'][io], det['y'][ie]],
                                       r=10.0, r_ann=(16.0, 22.0), gain=1.0,
                                       bkg_error=rms * gain,
                                       mask=fr.mask, pixel_flags=fr.flags)
            psi.append((int(fr.meta['WPPOS']) - 1) * 22.5)
            f_o.append(float(meas['flux'][0]))
            f_e.append(float(meas['flux'][1]))
            e_o.append(float(meas['flux_error'][0]))
            e_e.append(float(meas['flux_error'][1]))
        return map(np.array, (psi, f_o, f_e, e_o, e_e))

    # Half-wave (L2): solve simultaneously for k, q and u.
    psi2, fo2, fe2, eo2, ee2 = measure_target_sequence(
        l2_files, xo[best], yo[best], xe[best], ye[best], gain=gain)
    res2 = SLSDualBeamPolarimetry('halfwave', compute_k=True, zero=0.0).compute(
        psi2, fo2, fe2, eo2, ee2)
    r2 = res2.zi.nominal - res2.model(psi2 * u.deg).nominal

    print(f'L2: k={res2.k:.4f}, q={res2.q.nominal:+.5f}+/-{res2.q.uncertainty:.5f}, '
          f'u={res2.u.nominal:+.5f}+/-{res2.u.uncertainty:.5f}, '
          f'P={100 * res2.p.nominal:.3f}+/-{100 * res2.p.uncertainty:.3f}%, '
          f'theta={res2.theta.nominal:.2f}+/-{res2.theta.uncertainty:.2f} deg, '
          f'RMS resid={np.sqrt(np.mean(r2**2)):.5f}')

    # Quarter-wave (L4): fit k iteratively with compute_k=True.
    psi4, fo4, fe4, eo4, ee4 = measure_target_sequence(
        l4_files, xo[best], yo[best], xe[best], ye[best], gain=gain)
    res4 = SLSDualBeamPolarimetry('quarterwave', compute_k=True, zero=0.0).compute(
        psi4, fo4, fe4, eo4, ee4)
    r4 = res4.zi.nominal - res4.model(psi4 * u.deg).nominal

    print(f'L4: k={res4.k:.4f}, q={res4.q.nominal:+.5f}+/-{res4.q.uncertainty:.5f}, '
          f'u={res4.u.nominal:+.5f}+/-{res4.u.uncertainty:.5f}, '
          f'v={res4.v.nominal:+.5f}+/-{res4.v.uncertainty:.5f}, '
          f'P={100 * res4.p.nominal:.3f}+/-{100 * res4.p.uncertainty:.3f}%, '
          f'theta={res4.theta.nominal:.2f}+/-{res4.theta.uncertainty:.2f} deg, '
          f'RMS resid={np.sqrt(np.mean(r4**2)):.5f}')

Verified ``L2`` beam photometry (``15`` classified pairs on frame 0;
``O = (471.25, 543.61)``, ``E = (461.70, 501.78)``) and Stokes fits:

.. code-block:: text

    WPPOS   psi   F_o (e-)   F_e (e-)    Z_raw
        1   0.0    1315031    1538512  -0.0783
        2  22.5    1396914    1453424  -0.0198
        3  45.0    1426622    1425544  +0.0004
        4  67.5    1344304    1511246  -0.0585
        5  90.0    1314232    1536619  -0.0780
        6 112.5    1395662    1450231  -0.0192
        7 135.0    1419199    1421023  -0.0006
        8 157.5    1346695    1510159  -0.0572
        9 180.0    1323221    1545554  -0.0775
       10 202.5    1407172    1462686  -0.0193
       11 225.0    1436757    1434110  +0.0009
       12 247.5    1357972    1524583  -0.0578
       13 270.0    1327319    1545882  -0.0761
       14 292.5    1403790    1461171  -0.0200
       15 315.0    1436731    1432782  +0.0014
       16 337.5    1356017    1523078  -0.0580

    L2: k=0.9255, q=-0.03905+/-0.00025, u=+0.01917+/-0.00025,
        P=4.350+/-0.025%, theta=76.93+/-0.16 deg (instrumental), RMS resid=0.00065
    L4: k=0.9803, q=-0.02836+/-0.00042, u=+0.03564+/-0.00073, v=+0.00009+/-0.00037,
        P=4.554+/-0.063%, theta=64.25+/-0.40 deg (instrumental), RMS resid=0.00094

.. plot::
    :include-source: false
    :alt: Hilt 652 half-wave modulation curve and residuals across 16 retarder angles from 0 to 337.5 degrees.
    :caption: Half-wave (``L2``) normalized beam modulation and SLS fit for Hilt 652. The 90°-period curve fits tightly with an RMS residual of ``0.00065``.

    import numpy as np
    from astropy import units as u
    from astropop.polarimetry import SLSDualBeamPolarimetry
    from workflow_figures import draw_polarimetry, load_real_data

    # Use the freshly measured beam fluxes and the tutorial's SLS settings.
    values = load_real_data('sparc4')
    psi = values['psi2']
    result = SLSDualBeamPolarimetry('halfwave', compute_k=True, zero=0.0).compute(
        psi, values['fo2'], values['fe2'], values['eo2'], values['ee2'])
    residual = result.zi.nominal - result.model(psi * u.deg).nominal
    fig = draw_polarimetry(psi, result)
    fig.axes[0].set_title(
        f'Hilt 652: halfwave fit (k={result.k:.4f}, '
        f'RMS={np.sqrt(np.mean(residual**2)):.5f})')

.. plot::
    :include-source: false
    :alt: Hilt 652 quarter-wave modulation curve and residuals across 16 retarder angles with iterative beam-normalization fitting.
    :caption: Quarter-wave (``L4``) modulation fit using iterative ``k`` estimation (``compute_k=True`` -> ``k = 0.9803``). The RMS residual drops to ``0.00094``, recovering ``P = 4.554 ± 0.063%`` and ``v = +0.00009 ± 0.00037`` (consistent with zero circular polarization for Hilt 652).

    import numpy as np
    from astropy import units as u
    from astropop.polarimetry import SLSDualBeamPolarimetry
    from workflow_figures import draw_polarimetry, load_real_data

    # Use the freshly measured beam fluxes and the tutorial's SLS settings.
    values = load_real_data('sparc4')
    psi = values['psi4']
    result = SLSDualBeamPolarimetry('quarterwave', compute_k=True, zero=0.0).compute(
        psi, values['fo4'], values['fe4'], values['eo4'], values['ee4'])
    residual = result.zi.nominal - result.model(psi * u.deg).nominal
    fig = draw_polarimetry(psi, result)
    fig.axes[0].set_title(
        f'Hilt 652: quarterwave fit (k={result.k:.4f}, '
        f'RMS={np.sqrt(np.mean(residual**2)):.5f})')

.. note:: **Uncertainties and background variance**

    As noted in :doc:`halfwave`, ``aperture_photometry`` evaluates
    ``calc_total_error`` on sky-containing pixels before annulus subtraction,
    and ``SLSDualBeamPolarimetry`` scales parameter covariance by the residual
    variance (``absolute_sigma=False``). For strict absolute error budgets on
    real observations, subtract the sky model before photometry and calibrate
    with ``EMGAIN`` / effective gain verified against the detector mode.
