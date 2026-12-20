"""Tests verifying automatic big/little-endian array handling across Astropop C++ & Python."""

from __future__ import annotations

import numpy as np
from astropy.wcs import WCS

from astropop.astrometry import (BayesianVerifier, LogPolarFrameInput, LogPolarSolver, QuadHashMatcher, QuadHashSolver,
                                 build_index, extract_quads, match_catalog_position_magnitude, register_image)
from astropop.astrometry.core.geometry import gnomonic_deproject, radec_to_xyz, xyz_to_radec


def test_big_endian_and_strided_arrays_work_seamlessly():
    """Big-endian FITS-like arrays (>f4, >f8, >i4) and strided slices must work transparently."""
    rng = np.random.default_rng(314)
    pts_le = rng.uniform(20.0, 980.0, size=(30, 2))
    # Big-endian float32 and float64, plus non-contiguous sliced big-endian view
    pts_be_f8 = pts_le.astype('>f8')
    pts_be_f4 = pts_le.astype('>f4')
    buf = np.empty((30, 3), dtype='>f8')
    buf[:, :2] = pts_be_f8
    buf[:, 2] = 0.0
    pts_be_strided = buf[:, :2]
    assert pts_be_strided.dtype.byteorder == '>'
    assert not pts_be_strided.flags.c_contiguous

    # 1. extract_quads (C++ kernel)
    idx_le, codes_le = extract_quads(pts_le, min_diam=20.0, use_c=True)
    idx_be8, codes_be8 = extract_quads(pts_be_strided, min_diam=20.0, use_c=True)
    idx_be4, codes_be4 = extract_quads(pts_be_f4, min_diam=20.0, use_c=True)
    np.testing.assert_array_equal(idx_be8, idx_le)
    np.testing.assert_allclose(codes_be8, codes_le, atol=1e-12)
    np.testing.assert_array_equal(idx_be4, idx_le)
    np.testing.assert_allclose(codes_be4, codes_le, atol=1e-5)

    # 2. BayesianVerifier (C++ kernel)
    v = BayesianVerifier(use_c=True)
    r_le = v.score(pts_le, pts_le + 0.1, image_area=1e6)
    r_be = v.score(pts_be_strided, pts_be_f4 + np.float32(0.1), image_area=1e6)
    assert r_be.n_matched == r_le.n_matched == 30
    assert abs(r_be.log_odds - r_le.log_odds) < 1e-4

    # 3. QuadHashMatcher (C++ batch score_quad_hypotheses_c)
    th = np.radians(40.0)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    dst_be = (1.05 * (pts_le @ rot.T) + [30.0, -15.0]).astype('>f8')
    reg = QuadHashMatcher(use_c=True).match(pts_be_f8, dst_be)
    assert reg.n_matched == 30
    assert reg.rms_px < 1e-9

    # 4. register_image on big-endian >f4 FITS-style image array
    img_be = rng.normal(100.0, 5.0, size=(64, 64)).astype('>f4')
    warped, fp = register_image(img_be, reg, return_footprint=True)
    assert warped.shape == (64, 64)
    assert np.any(fp)

    # 5. build_index & QuadHashSolver & LogPolarSolver with big-endian coordinates/fluxes
    ra0, dec0 = 15.0, -40.0
    cat_xyz = gnomonic_deproject(np.radians(rng.uniform(-0.35, 0.35, size=(120, 2))), radec_to_xyz(ra0, dec0))
    ra_cat, dec_cat = xyz_to_radec(cat_xyz)
    mags_be = np.linspace(9.0, 14.0, len(ra_cat)).astype('>f4')
    idx = build_index(ra_cat.astype('>f8'), dec_cat.astype('>f8'), 3.0, 15.0, magnitudes=mags_be, use_c=True)

    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [ra0, dec0]
    w.wcs.crpix = [512.5, 512.5]
    s = 1.5 / 3600.0
    w.wcs.cd = s * np.array([[-1.0, 0.0], [0.0, 1.0]])
    px, py = w.all_world2pix(ra_cat, dec_cat, 0)
    in_fov = (px > 20) & (px < 1004) & (py > 20) & (py < 1004)
    xy_be = np.column_stack([px[in_fov], py[in_fov]]).astype('>f8')
    flux_be = (10.0**(-0.4 * (mags_be[in_fov] - 24.0))).astype('>f4')

    sol = QuadHashSolver([idx], use_c=True).solve_field(xy_be, (1024, 1024), fluxes=flux_be,
                                                        scale_hint_arcsec=(1.0, 2.2))
    assert sol.n_matched >= 20

    sc = LogPolarSolver(ref_ra_deg=ra_cat.astype('>f8'), ref_dec_deg=dec_cat.astype('>f8'),
                        distort_order=2).solve_field([
                            LogPolarFrameInput(xy=xy_be, image_shape=(1024, 1024), initial_wcs=w, mags=mags_be[in_fov])
                        ])
    assert sc.frames[0].n_external >= 20

    # 6. match_catalog_position_magnitude with big-endian arrays
    cm = match_catalog_position_magnitude(ra_cat[:20].astype('>f8'), dec_cat[:20].astype('>f8'), ra_cat.astype('>f8'),
                                          dec_cat.astype('>f8'), obs_mag=mags_be[:20], ref_mag=mags_be)
    assert cm.n_matched == 20
