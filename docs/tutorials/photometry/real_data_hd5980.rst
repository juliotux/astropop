Real-data photometry: HD 5980 (OPD B&C + Ixon)
==============================================

Reduce and measure real *V*-band observations of **HD 5980** taken at
Observatório do Pico dos Dias (OPD/LNA) with the Boller & Chivens 60 cm
telescope and an Andor Ixon SN4335 camera. The raw dataset (about 4.2 MiB)
is hosted on `astropop-data <https://sparc4-dev.github.io/astropop-data/>`_.

.. note:: **Pre-computed outputs and downloadable notebook**

    The figures and tables shown here were pre-computed from the full reduction
    and stored under ``docs/_static/real_data/`` so the documentation builds
    offline. You can :download:`download the full-reduction notebook <../real_data_notebooks/real_data_hd5980.ipynb>`
    to re-execute the reduction locally (which fetches the 4.2 MiB archive
    through Astropy's cache), and :download:`download the calibrated photometry table (ECSV) <../../_static/real_data/hd5980_photometry.ecsv>`.

    In the default notebook configuration, the external Astrometry.net solver
    and live Gaia DR3 query remain disabled (``RUN_ASTROMETRY = False``,
    ``RUN_ONLINE_CATALOG = False``), reusing the recorded WCS and local
    catalog snapshot.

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
headers with :class:`~astropop.file_collection.FitsFileGroup`:

.. code-block:: pycon

    >>> from pathlib import Path  # doctest: +SKIP
    >>> from zipfile import ZipFile  # doctest: +SKIP
    >>> from astropy.utils.data import download_file  # doctest: +SKIP
    >>> from astropop.file_collection import FitsFileGroup  # doctest: +SKIP

    >>> url = 'https://sparc4-dev.github.io/astropop-data/downloads/opd_ixon_bc_hd5980.zip'  # doctest: +SKIP
    >>> archive = download_file(url, cache=True)  # doctest: +SKIP

    >>> workdir = Path('hd5980_data')  # doctest: +SKIP
    >>> with ZipFile(archive) as zf:
    ...     zf.extractall(workdir)  # doctest: +SKIP

    >>> root = workdir / 'raw_images' / 'opd_ixon_bc_hd5980'  # doctest: +SKIP
    >>> group = FitsFileGroup(location=str(root), ext=0)  # doctest: +SKIP

    >>> bias_files = group.filtered({'OBSTYPE': 'BIAS'}).files  # doctest: +SKIP
    >>> flat_files = group.filtered({'OBSTYPE': 'FLAT', 'FILTER': 'V'}).files  # doctest: +SKIP
    >>> sci_files = group.filtered({'OBSTYPE': 'SCIENCE', 'FILTER': 'V'}).files  # doctest: +SKIP
    >>> print(f'Found: {len(bias_files)} bias, {len(flat_files)} flat, {len(sci_files)} science')  # doctest: +SKIP

Verified output on this dataset:

.. code-block:: text

    Found: 5 bias, 5 flat, 5 science

Build master calibrations and reduce science frames
---------------------------------------------------

Combine the bias frames, normalize each flat after bias subtraction, calibrate
all five science exposures, register them on a central window, and build a
median stack. Note that ``EXPTIME`` is parsed by replacing ``','`` with ``'.'``:

.. code-block:: pycon

    >>> import numpy as np  # doctest: +SKIP
    >>> from astropy import units as u  # doctest: +SKIP
    >>> from astropop.framedata import read_framedata  # doctest: +SKIP
    >>> from astropop.image import imarith, imcombine  # doctest: +SKIP
    >>> from astropop.image.processing import subtract_bias, flat_correct  # doctest: +SKIP
    >>> from astropop.image.register import register_framedata_list  # doctest: +SKIP

    >>> master_bias = imcombine([read_framedata(f, unit='adu') for f in bias_files],
    ...                         method='median', dtype='float32')  # doctest: +SKIP
    >>> print(f'Master bias: shape={master_bias.shape}, '
    ...       f'median={np.median(master_bias.data):.1f} ADU, '
    ...       f'std={np.std(master_bias.data):.1f} ADU')  # doctest: +SKIP

    >>> norm_flats, flat_levels = [], []  # doctest: +SKIP
    >>> for f in flat_files:
    ...     corr = subtract_bias(read_framedata(f, unit='adu'), master_bias)
    ...     lvl = float(np.median(corr.data))
    ...     flat_levels.append(lvl)
    ...     norm_flats.append(imarith(corr, lvl * u.adu, '/'))  # doctest: +SKIP
    >>> master_flat = imcombine(norm_flats, method='median', dtype='float32')  # doctest: +SKIP
    >>> print('Flat medians (ADU):', [round(x, 1) for x in flat_levels])  # doctest: +SKIP
    >>> print(f'Master flat: median={np.median(master_flat.data):.3f}, '
    ...       f'p5={np.percentile(master_flat.data, 5):.3f}, '
    ...       f'p95={np.percentile(master_flat.data, 95):.3f}')  # doctest: +SKIP

    >>> calibrated = []  # doctest: +SKIP
    >>> for f in sci_files:
    ...     raw = read_framedata(f, unit='adu')
    ...     exptime = float(str(raw.meta['EXPTIME']).replace(',', '.'))
    ...     corr = flat_correct(subtract_bias(raw, master_bias), master_flat)
    ...     corr.meta['EXPTIME'] = exptime
    ...     calibrated.append(corr)  # doctest: +SKIP

    >>> aligned = register_framedata_list(calibrated, ref_image=0, upsample_factor=10,
    ...                                   window=(slice(64, 448), slice(64, 448)))  # doctest: +SKIP
    >>> for i, fr in enumerate(aligned):
    ...     dx = fr.meta['astropop registration_shift_x']
    ...     dy = fr.meta['astropop registration_shift_y']
    ...     print(f'Shift frame {i}: dx={dx:+.2f}, dy={dy:+.2f} px')  # doctest: +SKIP

    >>> combined = imcombine(aligned, method='median', dtype='float32')  # doctest: +SKIP
    >>> print(f'Combined: shape={combined.shape}, median={np.median(combined.data):.1f} ADU')  # doctest: +SKIP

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

.. figure:: ../../_static/real_data/hd5980_combined.png
    :alt: Combined V-band CCD image of the HD 5980 field displayed with an asinh stretch and a colorbar in ADU.
    :align: center

    Registered median-combined V-band image of HD 5980 (five 30 s exposures, 512 × 512 px).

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
the returned fluxes use the header's electron-equivalent scale:

.. code-block:: pycon

    >>> from astropop.photometry import background, daofind, aperture_photometry  # doctest: +SKIP

    >>> gain = 1.5  # e-/ADU (from instrument README)  # doctest: +SKIP
    >>> combined_e = combined.data * gain  # doctest: +SKIP

    >>> sky_e, rms_e = background(combined_e, box_size=64, filter_size=3, global_bkg=False)  # doctest: +SKIP
    >>> sources = daofind(combined_e, threshold=3, background=sky_e, noise=rms_e, fwhm=3.5)  # doctest: +SKIP

    >>> measured = aperture_photometry(combined_e, sources['x'], sources['y'],
    ...                                r=6.0, r_ann=(10.0, 15.0),
    ...                                gain=1.0, bkg_error=rms_e,
    ...                                mask=combined.mask, pixel_flags=combined.flags)  # doctest: +SKIP

    >>> order = np.argsort(measured['flux'])[::-1]  # doctest: +SKIP
    >>> print(f'Sky median={np.median(sky_e):.1f} e-, rms median={np.median(rms_e):.2f} e-, '
    ...       f'detected={len(sources)}, unflagged={(measured["flags"] == 0).sum()}')  # doctest: +SKIP
    >>> print(f"{'rank':>4} {'x':>7} {'y':>7} {'flux (e-)':>12} {'err (e-)':>9} {'err%':>5} {'flags':>5}")  # doctest: +SKIP
    >>> for rank, idx in enumerate(order[:10], 1):
    ...     r = measured[idx]
    ...     print(f"{rank:4d} {r['x']:7.2f} {r['y']:7.2f} {r['flux']:12.0f} "
    ...           f"{r['flux_error']:9.0f} {100 * r['flux_error'] / r['flux']:5.2f} {r['flags']:5d}")  # doctest: +SKIP

Verified output (top 10 brightest detections):

.. code-block:: text

    Sky median=111.3 e-, rms median=12.19 e-, detected=443, unflagged=409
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

.. figure:: ../../_static/real_data/hd5980_sky_detections.png
    :alt: Two-panel plot of the estimated HD 5980 sky background map in electrons and the background-subtracted image with all detected field stars circled and the top five brightest labeled.
    :align: center

    Estimated sky background (left) and sky-subtracted image with all ``daofind`` detections circled and the five brightest ranked sources labeled (right).

Fit a :class:`~astropop.math.models.PSFMoffatRadial` profile to the brightest
detection. The unweighted least-squares fit uses individual pixels inside
``r = 6 px``, with the measured centroid and annulus sky held fixed. The
solid curve covers the fitted region; the dashed continuation extrapolates
the model through the sky annulus. This circular profile is a diagnostic,
not a replacement for the aperture flux or a correction for neighboring stars.

.. figure:: ../../_static/real_data/hd5980_psf_profile.png
    :alt: Brightest-star cutout beside individual pixel intensities and a fitted radial Moffat profile on a linear scale. Both panels mark the six-pixel aperture and ten-to-fifteen-pixel sky annulus.
    :align: center

    The brightest detection (rank 1) in detector and radius coordinates. Cyan marks r = 6 px; orange marks r_ann = (10, 15) px. Gray points are measured pixels. The black Moffat curve is fitted inside the aperture (solid) and extrapolated outside it (dashed). The red horizontal line is the measured annulus sky, fixed during fitting.

Inspect flagged sources near image edges or masked pixels, and check aperture
overlap and neighbors explicitly: the routine does not automatically flag
neighbor contamination. Verify that this crowded SMC/HD 5980 field does not
place neighbor stars inside a target's ``10–15 px`` sky annulus before
publishing absolute magnitudes.
The profile retains the sky pedestal and shows stellar wings extending into
that annulus. Its dashed level is the local estimator, not an independently
known sky value; contamination can bias both the subtracted sky and aperture
flux. Use this diagnostic to revisit the radii and aperture corrections.

Converting to electrons fixes the numerical scale, not the full uncertainty
model. This median stack includes resampled exposures and excludes masked
edge samples; ``aperture_photometry`` applies a single-image Poisson term
rather than a median-stack noise model. Its pre-annulus error calculation also counts sky
photons already represented in ``rms_e``. Master-calibration errors, covariance
and any detector-mode gain correction remain separate. Treat the displayed
errors as formal wrapper outputs, not validated absolute flux uncertainties.

Solve the WCS with Astrometry.net
----------------------------------

Before matching detections to an online catalog, attach a fitted WCS to
``combined.fits``. The ``512 × 512`` field at ``0.64 "/px`` spans
``5.5 × 5.5 arcmin``, which matches the ``index-5202`` scale (``4.0–5.6 arcmin``)
from Astrometry.net's ``index-5200/LITE`` catalog. You only need the HEALPix
tile containing HD 5980 (``RA = 14.86°``, ``Dec = -72.16°``), not the entire
all-sky series. Check the tile number with Astrometry.net's ``get-healpix``
utility:

.. code-block:: console

    $ get-healpix -N 2 -- 14.8583 -72.1647
    (RA, DEC) = (14.8583, -72.1647) degrees
    Healpix=32 in the XY scheme (bighp=8, x=0, y=0)
      healpix=32 in the NESTED scheme.
    Healpix is bounded by RA=[0, 90], Dec=[-90, -41.8103] degrees.

Download only ``index-5202-32.fits`` (about 97 MiB; add ``index-5201-32.fits``
for finer ``2.8–4.0 arcmin`` quads if needed), save the combined image, and
solve with :class:`~astropop.astrometry.AstrometrySolver`:

.. code-block:: pycon

    >>> import shutil  # doctest: +SKIP
    >>> from astropop.astrometry import AstrometrySolver  # doctest: +SKIP

    >>> index_dir = Path('astrometry_indexes').resolve()  # doctest: +SKIP
    >>> index_dir.mkdir(exist_ok=True)  # doctest: +SKIP
    >>> index_url = (
    ...     'https://portal.nersc.gov/project/cosmo/temp/dstn/'
    ...     'index-5200/LITE/index-5202-32.fits'
    ... )  # doctest: +SKIP
    >>> cached_index = Path(download_file(index_url, cache=True))  # doctest: +SKIP
    >>> index_path = index_dir / 'index-5202-32.fits'  # doctest: +SKIP
    >>> if not index_path.exists():
    ...     shutil.copy2(cached_index, index_path)  # doctest: +SKIP

    >>> combined_path = workdir / 'hd5980_combined.fits'  # doctest: +SKIP
    >>> combined.write(combined_path, overwrite=True)  # doctest: +SKIP

    >>> solver = AstrometrySolver()  # doctest: +SKIP
    >>> options = {
    ...     'ra': 14.8583,
    ...     'dec': -72.1647,
    ...     'radius': 0.5,
    ...     'scale-low': 0.55,
    ...     'scale-high': 0.75,
    ...     'scale-units': 'arcsecperpix',
    ...     'index-dir': str(index_dir),
    ...     'crpix-center': None,
    ...     'tweak-order': 2,  # Fit a quadratic SIP correction as in the recorded plot.
    ... }  # doctest: +SKIP
    >>> solution = solver.solve_field(str(combined_path), options=options,
    ...                               stdout_loglevel='INFO')  # doctest: +SKIP

    >>> combined.wcs = solution.wcs  # doctest: +SKIP
    >>> solved_path = workdir / 'hd5980_combined_wcs.fits'  # doctest: +SKIP
    >>> combined.write(solved_path, overwrite=True)  # doctest: +SKIP
    >>> print(f'Solved WCS attached; correspondences: {len(solution.correspondences)}')  # doctest: +SKIP

Inspect the sky projection and fitted distortion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next figure uses Astropy's WCSAxes to label the reduced image in right
ascension and declination, with **north up and east to the right**. The display
is bilinearly resampled onto a TAN sky grid; blank margins lie outside the
detector footprint. Photometry still uses the original detector pixels.
Its recorded TAN-SIP solution was fitted to this
exact registered stack with Astrometry.net 0.97, the index above, and
``tweak-order=2`` (16 matched stars). The header is embedded in the plot code;
documentation builds reuse it without running a solver or downloading indexes.
A new stack, crop, orientation or reference exposure needs its own solution.

The detector panel compares this solution with the **same tangent-plane WCS
with only its SIP correction removed**. The arrows show fitted nonlinear
pixel displacements, enlarged 100 times; their colors retain the actual pixel
amplitudes. This isolates the fitted SIP term from the sky projection. It is
not an independent measurement of the camera's optical distortion or an
astrometric residual map: a sparse quadratic fit can also absorb centroid and
registration errors, especially near the corners.

.. figure:: ../../_static/real_data/hd5980_wcs_sip.png
    :alt: HD 5980 image reprojected with north up and east right and labeled in right ascension and declination, beside detector-grid arrows showing the fitted nonlinear SIP correction in pixels.
    :align: center

    North-up, east-right sky projection of the reduced stack (left) and its fitted quadratic SIP displacement in the original detector frame (right). Arrow lengths are enlarged 100 times; colors show the actual displacement.

Calibrate *V*-band magnitudes with an online catalog
----------------------------------------------------

Using the WCS attached above (see also
:doc:`../astrometry_catalogs/astrometry_net` and
:doc:`../astrometry_catalogs/astrometric_calibration`), query an online *V*-band
reference survey covering the ``5.5 × 5.5 arcmin`` field around HD 5980.
Gaia DR3's Synthetic Photometry Catalogue (GSPC) [1]_ supplies standardized
Johnson--Kron--Cousins V magnitudes derived from BP/RP spectra, rather than
Gaia's broad G magnitudes. The denser reference sample avoids the sparse
APASS V coverage in UCAC4. The download below is explicit and cached; it is
not run during a documentation build. The recording used by the plots stores
its exact ADQL query, epoch and retrieval time.

.. code-block:: pycon

    >>> from urllib.parse import urlencode  # doctest: +SKIP
    >>> from astropy.coordinates import SkyCoord  # doctest: +SKIP
    >>> from astropy.table import Table  # doctest: +SKIP

    >>> # This bounded cone search joins positions to same-band synthetic photometry.
    >>> query = (
    ...     "SELECT TOP 1000 g.source_id, g.ra, g.dec, s.v_jkc_mag AS mag, "
    ...     "s.v_jkc_flux AS flux, s.v_jkc_flux_error AS flux_error, "
    ...     "s.v_jkc_flag AS phot_flag FROM gaiadr3.gaia_source AS g "
    ...     "JOIN gaiadr3.synthetic_photometry_gspc AS s ON g.source_id=s.source_id "
    ...     "WHERE 1=CONTAINS(POINT('ICRS',g.ra,g.dec), "
    ...     "CIRCLE('ICRS',14.8583,-72.1647,0.08333333333333333))"
    ... )  # doctest: +SKIP
    >>> url = 'https://gea.esac.esa.int/tap-server/tap/sync?' + urlencode({
    ...     'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'votable', 'QUERY': query,
    ... })  # doctest: +SKIP
    >>> snapshot = Table.read(download_file(url, cache=True), format='votable')  # doctest: +SKIP
    >>> if len(snapshot) == 1000:
    ...     raise RuntimeError('Row cap reached; do not fit a partial reference sample.')  # doctest: +SKIP
    >>> snapshot.write('hd5980_gaia_dr3_V.ecsv', overwrite=True)  # doctest: +SKIP

    >>> sky = combined.wcs.pixel_to_world(measured['x'], measured['y'])  # doctest: +SKIP
    >>> center = SkyCoord('00:59:26 -72:09:53', unit=('hourangle', 'deg'), frame='icrs')  # doctest: +SKIP
    >>> ref_coords = SkyCoord(snapshot['ra'], snapshot['dec'], unit='deg', frame='icrs')  # doctest: +SKIP
    >>> ref_v = np.asarray(np.ma.filled(snapshot['mag'], np.nan))  # doctest: +SKIP
    >>> reference_flux = np.asarray(np.ma.filled(snapshot['flux'], np.nan))  # doctest: +SKIP
    >>> reference_flux_error = np.asarray(np.ma.filled(snapshot['flux_error'], np.nan))  # doctest: +SKIP
    >>> # Convert reference flux uncertainty to magnitude uncertainty in the same band.
    >>> ref_error = 2.5 / np.log(10) * reference_flux_error / reference_flux  # doctest: +SKIP
    >>> validated = np.asarray(np.ma.filled(snapshot['phot_flag'], 0)) == 1  # doctest: +SKIP

    >>> # Reciprocal matches prevent several detections from sharing one standard.
    >>> reference_index, separation, _ = sky.match_to_catalog_sky(ref_coords)  # doctest: +SKIP
    >>> reverse_index, _, _ = ref_coords.match_to_catalog_sky(sky)  # doctest: +SKIP
    >>> matched = ((separation < 1 * u.arcsec)
    ...            & (reverse_index[reference_index] == np.arange(len(measured))))  # doctest: +SKIP
    >>> reference_v = ref_v[reference_index]  # doctest: +SKIP
    >>> reference_error = ref_error[reference_index]  # doctest: +SKIP
    >>> flux, flux_err = measured['flux'], measured['flux_error']  # doctest: +SKIP
    >>> outside_target = sky.separation(center) > 10 * u.arcsec  # doctest: +SKIP
    >>> usable = (matched & outside_target & (measured['flags'] == 0)
    ...           & np.isfinite(flux) & (flux > 0)
    ...           & np.isfinite(flux_err) & (flux_err > 0)
    ...           & np.isfinite(reference_v)
    ...           & np.isfinite(reference_error) & (reference_error > 0)
    ...           & validated[reference_index])  # doctest: +SKIP

    >>> # Median combining preserves the count scale of a single 30-second exposure.
    >>> exptime = 30.0  # doctest: +SKIP
    >>> m_inst = -2.5 * np.log10(flux[usable] / exptime)  # doctest: +SKIP
    >>> m_inst_err = 2.5 / np.log(10) * flux_err[usable] / flux[usable]  # doctest: +SKIP

    >>> offsets = reference_v[usable] - m_inst  # doctest: +SKIP
    >>> offset_err = np.hypot(reference_error[usable], m_inst_err)  # doctest: +SKIP
    >>> weights = 1.0 / np.square(offset_err)  # doctest: +SKIP
    >>> zero_point = np.sum(weights * offsets) / np.sum(weights)  # doctest: +SKIP
    >>> zero_point_err = 1.0 / np.sqrt(np.sum(weights))  # doctest: +SKIP

    >>> print(f'Matched V standards: {usable.sum()}')  # doctest: +SKIP
    >>> print(f'ZP_V = {zero_point:.3f} +/- {zero_point_err:.3f} mag')  # doctest: +SKIP
    >>> print(f'RMS offset residual = {np.std(offsets - zero_point):.3f} mag')  # doctest: +SKIP

    >>> # Apply the calibration to all valid detections, including unmatched stars.
    >>> good = ((measured['flags'] == 0) & np.isfinite(measured['flux'])
    ...         & (measured['flux'] > 0) & np.isfinite(measured['flux_error'])
    ...         & (measured['flux_error'] > 0))  # doctest: +SKIP
    >>> m_inst_all = -2.5 * np.log10(measured['flux'][good] / exptime)  # doctest: +SKIP
    >>> m_inst_err_all = (2.5 / np.log(10)
    ...                   * measured['flux_error'][good] / measured['flux'][good])  # doctest: +SKIP
    >>> mag_v = m_inst_all + zero_point  # doctest: +SKIP
    >>> mag_v_err = np.hypot(m_inst_err_all, zero_point_err)  # doctest: +SKIP
    >>> sky_good = sky[good]  # doctest: +SKIP

    >>> print(f'\nCalibrated {good.sum()} field stars (brightest 10):')  # doctest: +SKIP
    >>> print(f"{'ra (deg)':>10} {'dec (deg)':>10} {'V (mag)':>8} {'err':>6}")  # doctest: +SKIP
    >>> for idx in np.argsort(mag_v)[:10]:
    ...     print(f'{sky_good[idx].ra.deg:10.5f} {sky_good[idx].dec.deg:10.5f} '
    ...           f'{mag_v[idx]:8.3f} {mag_v_err[idx]:6.3f}')  # doctest: +SKIP

All reciprocal matches enter the diagnostic below, with no magnitude or
neighbor-distance cut. The fit uses positive, finite photometry and positive
catalog errors, excludes flagged measurements, and reserves the 10 arcsec
region around the variable target. This does not establish that the retained
stars are unblended, unsaturated or constant. Inspect the full field and
residuals before accepting the calibration. See
:doc:`../astrometry_catalogs/online_catalogs` and
:doc:`photometric_calibration` for catalog and color/extinction considerations.


Inspect the zero-point fit
~~~~~~~~~~~~~~~~~~~~~~~~~~

The plot matches the entire SNR-3 detected field to the recorded WCS and a
:download:`Gaia DR3 GSPC V snapshot <../../_static/hd5980_gaia_dr3_v.ecsv>`.
It contains 895 sources in the 5 arcmin cone. Builds load this recording
without querying Gaia. Reference positions are at J2016.0; the 1 arcsec
reciprocal matching tolerance is used for this SMC field; it does not guarantee
the identity of crowded counterparts or cover high-proper-motion foreground
stars. Those require epoch propagation and inspection. Validated-range flag 1
and finite positive flux errors are required for the fit, as in the recipe above.

The field map shows every detection, highlights all measurable V-band matches,
and marks the target. The two magnitude panels show **all** matches with a
reference magnitude and positive finite measured flux: blue points enter the
weighted fit; orange crosses are excluded by flags, unavailable/zero catalog
errors, a failed GSPC validated-range flag or the target exclusion. They remain
visible rather than disappearing from the diagnostic. Stars without a reference V magnitude appear only in the
field map, since they cannot provide ``V_catalog - m_instrumental``.

The weighted zero point and formal error band are provisional. Residuals use
the same stars as the fit, not independent check stars; their large scatter
still requires investigation of crowding, aperture corrections and standards.

.. note::

   Astropop plans to implement more robust zero-point fitting algorithms (for
   example, outlier rejection, intrinsic-scatter estimation, and optional color
   terms) to replace this simple weighted-mean estimator.

.. figure:: ../../_static/real_data/hd5980_zero_point.png
    :alt: Complete detected field with catalog-matched stars marked, all measurable V-band zero-point offsets, and calibrated-minus-catalog residuals. Fit stars and excluded matches have different symbols.
    :align: center

    Every detected star or classified pair appears in the field map. Every reciprocal match with a reference magnitude and positive finite flux appears in both magnitude panels. Blue circles enter the fit; orange crosses are excluded by quality flags, missing or zero catalog errors, or the target reservation. No magnitude, isolation or residual-clipping cut is used.

References
----------

.. [1] Gaia Collaboration, Montegriffo et al. (2023), *Gaia Data Release 3:
       The Galaxy in your preferred colours. Synthetic photometry from Gaia
       low-resolution spectra*. :doi:`10.1051/0004-6361/202243709`,
       :bibcode:`2023A&A...674A..33G`. See the `GSPC data model
       <https://gea.esac.esa.int/archive/documentation/GDR3/Gaia_archive/chap_datamodel/sec_dm_performance_verification/ssec_dm_synthetic_photometry_gspc.html>`_
       for passband fluxes, errors and validated-range flags.
