Real-data polarimetry: Hilt 781 (SPARC4 channel 1)
====================================================

Reduce and fit real dual-beam polarimetry of the polarized standard star
**Hilt 781** from **SPARC4** channel 1 (2023-06-04). The archive (about 36 MiB)
is hosted on `astropop-data <https://sparc4-dev.github.io/astropop-data/>`_ and
includes both a 16-position **half-wave (``L2``)** sequence and a 16-position
**quarter-wave (``L4``)** sequence together with matching dome flats and zero
frames.

This guide runs each step **once** in order:

1. Download the archive and build master zero and dome-flat calibrations.
2. Detect all stars on a reference frame, classify the Savart ordinary/extraordinary
   beams, and measure **all** paired field stars.
3. Solve the WCS from the already-classified **ordinary beam** using a single
   Astrometry.net ``index-5201`` tile.
4. Calibrate total-intensity photometry (``F_o + F_e``) of **all** field stars
   against APASS9 ``'g_'`` using that WCS.
5. Track the brightest pair (Hilt 781) across the ``L2`` and ``L4`` sequences
   and fit the Stokes parameters.

.. note:: **Network download required**

    Building the plots downloads the archive through Astropy's cache and
    runs the reduction and measurement steps shown here, once per dataset.
    Subsequent builds reuse the cached archive. Running the recipe yourself
    uses the same cache.

    The WCS solver and online catalog queries remain manual; these parts
    are not run by the documentation build or offline doctests. The new sky
    and zero-point diagnostics reuse a recorded WCS and a local catalog snapshot.

The archive labels the object **Hilt 652**, but its pointing and the fitted
ordinary-beam astrometry identify **Hilt 781 (BD−12 5133)**. The brightest pair
lands at ICRS ``18:40:01.68, -12:24:07.0``, within 0.3 arcsec of Hilt 781's
published position [1]_. Preserve the raw header as provenance; do not use its
``OBJECT`` name to identify a photometric or polarimetric standard.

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
    print(f'Hilt 781 ref beams: O=({xo[best]:.2f}, {yo[best]:.2f}), '
          f'E=({xe[best]:.2f}, {ye[best]:.2f})')

.. plot::
    :include-source: false
    :alt: Two-panel figure showing the SPARC4 channel 1 reference frame with all 15 classified Savart pairs connected on the left, and a zoomed cutout around Hilt 781 showing the ordinary and extraordinary apertures and sky annuli on the right.
    :caption: Classified Savart-plate pairs on the reference ``L2`` frame (left) and zoomed cutout of Hilt 781 showing the 10 px apertures (solid) and 16–22 px sky annuli (dashed) for ordinary (cyan) and extraordinary (orange) beams (right).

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
                title='Hilt 781: apertures and sky annuli')
    for ax in axes:
        ax.set(xlabel='x (pixel)', ylabel='y (pixel)')


Inspect the two beam profiles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the same aperture and annulus in detector space and radius space for each
beam. The profiles below retain the local sky pedestal and use a **linear**
intensity scale. Points are measured pixels; the curve is the median in
one-pixel radial bins, rather than a fitted PSF or enclosed-flux curve.
Comparing the two beams helps reveal different wings, neighbors or sky levels
that can bias ``F_o / F_e``. Similar-looking profiles alone do not establish
that the apertures contain the same fraction of each beam's total light.

.. plot::
    :include-source: false
    :alt: Ordinary and extraordinary beam cutouts for Hilt 781, each beside a linear radial intensity profile with its ten-pixel aperture and sixteen-to-twenty-two-pixel sky annulus marked.
    :caption: The same r = 10 px aperture and r_ann = (16, 22) px sky annulus in image and radial coordinates, shown separately for the ordinary and extraordinary beams. Dashed horizontal lines show the measured annulus background, not independently known sky levels.

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.visualization import simple_norm
    from matplotlib.patches import Circle
    from workflow_figures import load_real_data

    values = load_real_data('sparc4')
    pixels = values['reference_adu']
    best = int(values['best'])
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout='constrained')

    for row, (beam, name, color) in enumerate([
            ('o', 'Ordinary', 'cyan'), ('e', 'Extraordinary', 'orange')]):
        x, y = values['x' + beam][best], values['y' + beam][best]
        x0, y0 = int(round(x)) - 29, int(round(y)) - 29
        cutout = pixels[y0:y0 + 59, x0:x0 + 59]
        ax = axes[row, 0]
        shown = ax.imshow(cutout, origin='lower', cmap='gray',
                          extent=(x0 - 0.5, x0 + 58.5, y0 - 0.5, y0 + 58.5),
                          norm=simple_norm(cutout, 'asinh', percent=99.5))
        fig.colorbar(shown, ax=ax, label='Signal (ADU)', shrink=0.8)

        # Keep detector coordinates to overlay the measured fractional centroid.
        ax.plot(x, y, '+', color='white')
        for radius in (10, 16, 22):
            ax.add_patch(Circle((x, y), radius, fill=False, color=color,
                                ls='-' if radius == 10 else '--', lw=1.5))
        ax.set(title=f'Hilt 781: {name.lower()} beam',
               xlabel='x (pixel)', ylabel='y (pixel)')

        yy, xx = np.indices(cutout.shape)
        radius = np.hypot(xx + x0 - x, yy + y0 - y)
        selected = radius < 28
        edges = np.arange(29)
        medians = [np.median(cutout[(radius >= a) & (radius < b)])
                   for a, b in zip(edges[:-1], edges[1:])]
        ax = axes[row, 1]
        ax.axvspan(0, 10, color=color, alpha=0.18, label='Source aperture')
        ax.axvspan(16, 22, color='C2', alpha=0.15, label='Sky annulus')
        ax.scatter(radius[selected], cutout[selected], s=5, color='0.6', alpha=0.35,
                    label='Individual pixels', rasterized=True)
        ax.plot(edges[:-1] + 0.5, medians, 'k.-', label='Radial-bin median')

        # Photometry used electrons; convert the local background back to ADU.
        ax.axhline(values['bkg_' + beam][best] / values['gain'],
                    color='C3', ls='--', label='Measured annulus sky')
        ax.axvline(10, color=color)
        for boundary in (16, 22):
            ax.axvline(boundary, color='C2', ls='--', lw=1)
        ax.set(xlim=(0, 28), ylim=(0, np.max(cutout[selected]) * 1.15),
               yscale='linear', title=f'{name} beam: radial intensity',
               xlabel='Radius from measured centroid (pixel)', ylabel='Pixel signal (ADU)')
        ax.legend(fontsize='x-small')

3. Solve the WCS from the ordinary beam only
--------------------------------------------

Because polarimetric frames contain two copies of every star, pass only the
already-classified **ordinary beam** (``xo``, ``yo``, ``flux_o_det``) to
:func:`~astropop.astrometry.solve_astrometry_xy`. Remember to add ``1.0`` to
convert zero-based ``daofind`` positions to **one-based** FITS pixels.

SPARC4 channel 1 covers ``~5.8 × 5.8 arcmin`` (``1024 × 1024`` at
``~0.34 "/px``), matching ``index-5202`` (``4.0–5.6 arcmin``) in
``index-5200/LITE``. Check which HEALPix tile contains Hilt 781
(``RA = 280.00°``, ``Dec = -12.40°``):

.. code-block:: text

    $ get-healpix -N 2 -- 280.0042 -12.4017
    (RA, DEC) = (280.004, -12.4017) degrees
    Healpix=28 in the XY scheme (bighp=7, x=0, y=0)
      healpix=28 in the NESTED scheme.
    Healpix is bounded by RA=[247.5, 292.5], Dec=[-41.8103, 0] degrees.

For these sparse paired detections, the coarse ``index-5202-28.fits`` tile
alone did not solve the field. Download the finer ``index-5201-28.fits``
(about 194 MiB, ``2.8–4.0 arcmin`` quads) instead; this is the tile used for
the 15-star solution recorded below:

.. code-block:: python

    import shutil
    from astropop.astrometry import solve_astrometry_xy

    index_dir = Path('astrometry_indexes').resolve()
    index_dir.mkdir(exist_ok=True)
    index_url = (
        'https://portal.nersc.gov/project/cosmo/temp/dstn/'
        'index-5200/LITE/index-5201-28.fits'
    )
    cached_index = Path(download_file(index_url, cache=True))
    index_path = index_dir / 'index-5201-28.fits'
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
        'tweak-order': 2,  # Match the quadratic SIP fit recorded below.
    }
    solution = solve_astrometry_xy(xo[order] + 1.0, yo[order] + 1.0,
                                   flux_o_det[order],
                                   width=width, height=height,
                                   image_header=ref_frame.header,
                                   options=options, stdout_loglevel='INFO')

    ref_frame.wcs = solution.wcs
    ref_frame.write(workdir / 'hilt781_ref_wcs.fits', overwrite=True)
    print(f'Ordinary-beam stars passed: {len(xo)}; '
          f'correspondences: {len(solution.correspondences)}')

See :doc:`../astrometry_catalogs/astrometry_net` for additional solver options.


Inspect the ordinary-beam sky projection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following WCSAxes view uses a recorded quadratic TAN-SIP fit from
Astrometry.net 0.97 to the ordinary-beam detections in this exact reference
exposure. The header is stored in the plot code, so a documentation build
neither solves astrometry nor downloads indexes. The cyan circles identify
ordinary-beam sources: the second, extraordinary image of each star does
**not** share the same pixel-to-sky mapping.

The detector panel isolates the fitted SIP displacement relative to the same
linear TAN projection. Arrows are enlarged 10 times and colored by their
actual amplitude in pixels. This is a fitted nonlinear correction, not an
independent optical-distortion measurement or a map of astrometric residuals.
Its behavior between the sparse fitted stars and near the edges needs separate
validation before using it for precision astrometry.

.. plot::
    :context: reset
    :include-source: false
    :alt: SPARC4 reference exposure with WCSAxes sky coordinates and ordinary-beam sources circled, beside a detector-grid map of the fitted SIP correction.
    :caption: Sky coordinates apply to the ordinary beam (cyan). The second panel shows the fitted nonlinear SIP displacement relative to the linear TAN model; arrow lengths are enlarged 10 times.

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.wcs import WCS
    from astropy.visualization import simple_norm
    from workflow_figures import load_real_data

    # This FITS WCS belongs to the first L2 exposure and the ordinary beam only.
    recorded_wcs = WCS({
        'WCSAXES': 2,
        'CRPIX1': 512.5,
        'CRPIX2': 512.5,
        'PC1_1': -9.35454931222e-05,
        'PC1_2': 2.27045024952e-06,
        'PC2_1': 2.58854529579e-06,
        'PC2_2': 9.38404349727e-05,
        'CDELT1': 1.0,
        'CDELT2': 1.0,
        'CUNIT1': 'deg',
        'CUNIT2': 'deg',
        'CTYPE1': 'RA---TAN-SIP',
        'CTYPE2': 'DEC--TAN-SIP',
        'CRVAL1': 280.003083599,
        'CRVAL2': -12.4048461548,
        'LONPOLE': 180.0,
        'LATPOLE': -12.4048461548,
        'MJDREF': 0.0,
        'RADESYS': 'FK5',
        'EQUINOX': 2000.0,
        'A_ORDER': 2,
        'A_0_2': 4.68950760991e-06,
        'A_1_1': 1.51867553469e-05,
        'A_2_0': 4.5652730458e-06,
        'B_ORDER': 2,
        'B_0_2': 1.3079832408e-05,
        'B_1_1': 1.36821077764e-05,
        'B_2_0': 2.78308586875e-06,
        'AP_ORDER': 2,
        'AP_0_0': -0.000371081213067,
        'AP_0_1': 7.38125908654e-05,
        'AP_0_2': -4.68819926014e-06,
        'AP_1_0': 7.01671998008e-05,
        'AP_1_1': -1.5186449534e-05,
        'AP_2_0': -4.56360528877e-06,
        'BP_ORDER': 2,
        'BP_0_0': -0.000447991992325,
        'BP_0_1': 0.000106215416341,
        'BP_0_2': -1.30781652208e-05,
        'BP_1_0': 8.26422346664e-05,
        'BP_1_1': -1.36817710647e-05,
        'BP_2_0': -2.78135928521e-06,
    })
    values = load_real_data('sparc4')
    pixels = values['reference_adu']
    fig = plt.figure(figsize=(10.6, 4.8), layout='constrained')
    ax = fig.add_subplot(1, 2, 1, projection=recorded_wcs)
    ax.imshow(pixels, origin='lower', cmap='gray',
              norm=simple_norm(pixels, 'asinh', percent=99.5))
    ax.scatter(values['xo'], values['yo'], s=45, facecolors='none',
                edgecolors='cyan', linewidths=0.8)
    ax.coords[0].set_major_formatter('hh:mm:ss')
    ax.coords[1].set_major_formatter('dd:mm')
    ax.coords[0].set_axislabel('Right ascension (FK5, J2000)')
    ax.coords[1].set_axislabel('Declination (FK5, J2000)')
    ax.coords.grid(color='cyan', alpha=0.35, ls=':')
    ax.set_title('Reference exposure: ordinary-beam WCS')

    # Removing SIP preserves the tangent point, scale and orientation.
    linear = recorded_wcs.deepcopy()
    linear.sip = None
    linear.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    yy, xx = np.mgrid[0:1023:9j, 0:1023:9j]
    lx, ly = linear.world_to_pixel(recorded_wcs.pixel_to_world(xx, yy))
    dx, dy = lx - xx, ly - yy
    amplitude = np.hypot(dx, dy)
    ax = fig.add_subplot(1, 2, 2)
    arrows = ax.quiver(xx, yy, dx, dy, amplitude, cmap='viridis',
                       angles='xy', scale_units='xy', scale=0.1, width=0.005)
    ax.quiverkey(arrows, 0.08, 0.06, 2, '2 pixels (arrows ×10)',
                  labelpos='E', coordinates='axes')
    fig.colorbar(arrows, ax=ax, label='Fitted SIP displacement (pixel)', shrink=0.8)
    ax.set(xlim=(-120, 1143), ylim=(-120, 1143), aspect='equal',
           xlabel='x (pixel)', ylabel='y (pixel)', title='Fitted nonlinear correction')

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
    snapshot.write('hilt781_apass9_g.ecsv', overwrite=True)

    ref_coords = catalog.get_coordinates()
    ref_g = catalog.magnitude('g_')
    index, separation, _ = ref_coords.match_to_catalog_sky(sky)

    # Distant catalog entries must not make an otherwise unique match ambiguous.
    close = separation < 1.0 * u.arcsec
    unique = np.bincount(index[close], minlength=len(total_flux))[index] == 1
    # Reserve the target for inspection rather than fitting its own calibration.
    usable = (close & unique & pair_good[index]
              & (index != best)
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


Inspect the total-intensity zero point
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next diagnostic uses the ordinary-beam WCS above and a
:download:`local APASS9 g' snapshot <../../_static/hilt781_apass9_g.ecsv>`
containing only positions, magnitudes and errors (94 rows in the documented
5 arcmin cone; query provenance is stored in its metadata). The plotting code
makes no catalog request. It matches those positions to the 15 classified
pairs, requires a unique match within 1 arcsec and unflagged photometry, and
reserves the target pair from the fit as in the recipe above.

On the left, each offset is ``g_catalog - m_instrumental`` using
``(F_o + F_e) / 20 s``. The weighted line and formal error band are shown
against catalog magnitude. The right panel shows calibrated-minus-catalog
residuals for the same standards. With only three selected standards and
residuals larger than their quoted errors, this is a **provisional diagnostic**,
not a validated absolute calibration. Inspect blending, aperture losses, the
effective gain and passband/color terms before accepting its zero point.
The target is excluded from the fit, but has not been validated here as an
independent photometric check star.

.. plot::
    :context: close-figs
    :include-source: false
    :alt: Three APASS9 g-band zero-point candidates for paired SPARC4 sources, their weighted fit, and calibrated-minus-catalog residuals showing disagreement beyond the formal errors.
    :caption: Provisional total-intensity calibration from the same ordinary-beam WCS and summed beam fluxes used in the recipe. Hilt 781 is excluded from the zero-point fit. The residual scatter, rather than the narrow formal error band alone, indicates the quality of this small standard sample.

    from pathlib import Path
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    import workflow_figures

    # The preceding context supplies recorded_wcs and the measured beam arrays.
    snapshot_path = (Path(workflow_figures.__file__).resolve().parents[1]
                     / '_static' / 'hilt781_apass9_g.ecsv')
    reference = Table.read(snapshot_path)
    ref_coords = SkyCoord(reference['RAJ2000'], reference['DEJ2000'], frame='icrs')
    ref_g = reference["g'mag"].filled(np.nan)
    ref_error = reference["e_g'mag"].filled(np.nan)
    sky = recorded_wcs.pixel_to_world(values['xo'], values['yo'])
    index, separation, _ = ref_coords.match_to_catalog_sky(sky)
    # Count only candidates inside the matching radius when checking uniqueness.
    close = separation < 1 * u.arcsec
    unique = np.bincount(index[close], minlength=len(sky))[index] == 1
    usable = (close & unique & values['pair_good'][index]
              & (index != int(values['best']))
              & np.isfinite(ref_g) & np.isfinite(ref_error) & (ref_error > 0))

    # Sum the two beams before taking a logarithm; both belong to the same star.
    flux = values['total_flux'][index[usable]]
    flux_error = values['total_err'][index[usable]]
    m_inst = -2.5 * np.log10(flux / values['exptime'])
    m_inst_error = 2.5 / np.log(10) * flux_error / flux
    offsets = ref_g[usable] - m_inst
    offset_error = np.hypot(ref_error[usable], m_inst_error)
    weights = 1 / offset_error**2
    zero_point = np.sum(weights * offsets) / np.sum(weights)
    formal_error = 1 / np.sqrt(np.sum(weights))
    residual = zero_point - offsets
    rms = np.sqrt(np.mean(residual**2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout='constrained')
    axes[0].errorbar(ref_g[usable], offsets, yerr=offset_error,
                     fmt='o', capsize=3, label=f'{usable.sum()} selected pairs')
    axes[0].axhline(zero_point, color='C3',
                    label=f'Weighted ZP = {zero_point:.3f} ± {formal_error:.3f} mag')
    axes[0].axhspan(zero_point - formal_error, zero_point + formal_error,
                    color='C3', alpha=0.2)
    axes[0].set(title='Total-intensity zero points',
                ylabel="g' catalog − m instrumental (mag)")
    axes[0].legend(fontsize='small')
    axes[1].errorbar(ref_g[usable], residual, yerr=offset_error, fmt='o', capsize=3)
    axes[1].axhline(0, color='C3', ls='--')
    axes[1].set(title=f'Fit residuals: RMS = {rms:.3f} mag',
                ylabel="g' calibrated − g' catalog (mag)")
    for ax in axes:
        ax.set_xlabel("Catalog g' magnitude")
        ax.grid(alpha=0.2)

5. Fit Hilt 781 half-wave (``L2``) and quarter-wave (``L4``) polarimetry
------------------------------------------------------------------------

Track the reference Hilt 781 beam positions (``xo[best]``, ``yo[best]``,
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
    :alt: Hilt 781 half-wave modulation curve and residuals across 16 retarder angles from 0 to 337.5 degrees.
    :caption: Half-wave (``L2``) normalized beam modulation and SLS fit for Hilt 781. The 90°-period curve fits tightly with an RMS residual of ``0.00065``.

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
        f'Hilt 781: halfwave fit (k={result.k:.4f}, '
        f'RMS={np.sqrt(np.mean(residual**2)):.5f})')

.. plot::
    :include-source: false
    :alt: Hilt 781 quarter-wave modulation curve and residuals across 16 retarder angles with iterative beam-normalization fitting.
    :caption: Quarter-wave (``L4``) modulation fit using iterative ``k`` estimation (``compute_k=True`` -> ``k = 0.9803``). The RMS residual drops to ``0.00094``, recovering ``P = 4.554 ± 0.063%`` and ``v = +0.00009 ± 0.00037`` (consistent with zero circular polarization for Hilt 781).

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
        f'Hilt 781: quarterwave fit (k={result.k:.4f}, '
        f'RMS={np.sqrt(np.mean(residual**2)):.5f})')

.. note:: **Uncertainties and background variance**

    As noted in :doc:`halfwave`, ``aperture_photometry`` evaluates
    ``calc_total_error`` on sky-containing pixels before annulus subtraction,
    and ``SLSDualBeamPolarimetry`` scales parameter covariance by the residual
    variance (``absolute_sigma=False``). For strict absolute error budgets on
    real observations, subtract the sky model before photometry and calibrate
    with ``EMGAIN`` / effective gain verified against the detector mode.


References
----------

.. [1] Fossati et al. (2007), *Standard stars for linear polarization*,
       ASP Conference Series 364, 503. :bibcode:`2007ASPC..364..503F`.
