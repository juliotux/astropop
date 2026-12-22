"""Unit tests for astropop.astrometry.core.wcs (TAN WCS and SIP polynomial fitting)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.wcs import WCS

from astropop.astrometry.core.geometry import radec_to_xyz
from astropop.astrometry.core.wcs import (compute_wcs_residuals, fit_sip_distortion, fit_tan_wcs, sip_to_tpv,
                                          tpv_to_sip, tweak_wcs)
from astropop.astrometry.core.wcs.utils import linear_matrix


@pytest.mark.parametrize('order', [3, 4])
def test_default_tpv_order_preserves_distortion(order):
    """WCSLIB stores TPV outside get_pv(); infer from the FITS header (review 2)."""
    from astropy.wcs import Sip

    w = _make_true_wcs(120, -30, 1, 15, -1)
    a = np.zeros((order + 1, order + 1))
    b = a.copy()
    a[order, 0] = 4e-8 if order == 3 else 1e-10
    b[0, order] = -a[order, 0] / 2
    w.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    w.sip = Sip(a, b, None, None, w.wcs.crpix)
    tpv = sip_to_tpv(w, (1024, 1024))
    restored = tpv_to_sip(WCS(tpv.to_header()), (1024, 1024))
    assert restored.sip.a_order == order
    px = np.random.default_rng(52).uniform(20, 1000, (80, 2))
    sky = radec_to_xyz(*w.all_pix2world(px[:, 0], px[:, 1], 0))
    assert compute_wcs_residuals(restored, px, sky)[0] < 0.005


def test_weighted_similarity_wcs_ignores_uncertain_outlier():
    """Review 10: weights apply to similarity as well as affine TAN fits."""
    w = _make_true_wcs(120, -30, 1, 0, -1)
    px = np.random.default_rng(52).uniform(50, 974, (60, 2))
    sky = radec_to_xyz(*w.all_pix2world(px[:, 0], px[:, 1], 0))
    noisy = px.copy()
    noisy[-1] += [100, 100]
    weights = np.ones(len(px))
    weights[-1] = 1e-12
    fitted = fit_tan_wcs(noisy, sky, crpix0=(511.5, 511.5), allow_shear=False, weights=weights)
    assert compute_wcs_residuals(fitted, px[:-1], sky[:-1])[0] < 1e-6


def test_pc_matrix_and_true_angular_residuals():
    """Review 3 and angular diagnostics: a rotated anisotropic PC is meaningful."""
    w = _make_true_wcs(120, -30, 1, 35, -1)
    w.wcs.cd[:, 1] *= 2
    pcw = WCS(w.to_header())
    np.testing.assert_allclose(linear_matrix(pcw), w.wcs.cd)
    px = np.array([[100.0, 200.0], [700.0, 800.0]])
    shifted = px + [0, 1]
    sky = radec_to_xyz(*w.all_pix2world(shifted[:, 0], shifted[:, 1], 0))
    rms_px, rms_arcsec, _ = compute_wcs_residuals(pcw, px, sky)
    assert rms_px == pytest.approx(1, abs=1e-7)
    assert rms_arcsec == pytest.approx(2, rel=1e-4)


def test_tpv_export_rejects_silent_order_truncation():
    with pytest.raises(ValueError, match='orders 1 through 4'):
        sip_to_tpv(_make_true_wcs(120, -30, 1, 0, -1), order=5)


def _make_true_wcs(crval_ra: float, crval_dec: float, scale_arcsec: float, rot_deg: float, parity: int) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [crval_ra, crval_dec]
    w.wcs.crpix = [512.5, 512.5]  # 1-based FITS center of 1024x1024
    s = scale_arcsec / 3600.0
    th = np.radians(rot_deg)
    cd = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    if parity < 0:
        cd[:, 0] *= -1.0
    w.wcs.cd = cd
    return w


@pytest.mark.parametrize('crval_ra,crval_dec,parity', [(180.0, 10.0, -1), (14.98, -72.16, -1), (310.0, -89.2, 1)])
def test_fit_tan_wcs_recovery(crval_ra, crval_dec, parity):
    w_true = _make_true_wcs(crval_ra, crval_dec, scale_arcsec=1.2, rot_deg=28.5, parity=parity)
    rng = np.random.default_rng(77)
    px = rng.uniform(50, 974, size=(40, 2))
    ra, dec = w_true.pixel_to_world_values(px[:, 0], px[:, 1])
    xyz = radec_to_xyz(ra, dec)

    w_fit = fit_tan_wcs(px, xyz, crpix0=(511.5, 511.5), n_iter=4)
    rms_px, rms_arcsec, _ = compute_wcs_residuals(w_fit, px, xyz)
    assert rms_px < 1e-6
    assert rms_arcsec < 1e-6
    np.testing.assert_allclose(w_fit.wcs.crval, [crval_ra, crval_dec], atol=1e-4)
    assert np.sign(np.linalg.det(w_fit.wcs.cd)) == parity


def test_fit_sip_distortion_removes_optical_barrel():
    w_base = _make_true_wcs(100.0, -25.0, scale_arcsec=1.5, rot_deg=-15.0, parity=-1)
    rng = np.random.default_rng(303)
    px_true = rng.uniform(40, 984, size=(80, 2))
    ra, dec = w_base.pixel_to_world_values(px_true[:, 0], px_true[:, 1])
    xyz = radec_to_xyz(ra, dec)

    # Inject realistic radial + asymmetric optical distortion (~6 px at corners)
    u = px_true[:, 0] - 511.5
    v = px_true[:, 1] - 511.5
    r2 = u**2 + v**2
    du = 2.5e-8 * u * r2 + 1.2e-5 * u**2 - 8e-6 * u * v
    dv = 2.5e-8 * v * r2 - 1.0e-5 * v**2 + 6e-6 * u * v
    px_dist = px_true - np.column_stack([du, dv])

    w_lin = fit_tan_wcs(px_dist, xyz, crpix0=(511.5, 511.5), n_iter=4)
    rms_lin, _, _ = compute_wcs_residuals(w_lin, px_dist, xyz)
    assert rms_lin > 0.3  # linear TAN leaves clear optical distortion

    w_sip = fit_sip_distortion(w_lin, px_dist, xyz, order=3, inv_order=3, image_shape=(1024, 1024))
    assert w_sip.sip is not None
    rms_sip, _, _ = compute_wcs_residuals(w_sip, px_dist, xyz)
    assert rms_sip < 0.05
    # Verify header roundtrip works cleanly via to_header()
    hdr = w_sip.to_header(relax=True)
    w_reload = WCS(hdr)
    rms_reload, _, _ = compute_wcs_residuals(w_reload, px_dist, xyz)
    np.testing.assert_allclose(rms_reload, rms_sip, atol=1e-6)


@pytest.mark.parametrize('order', [2, 3])
def test_sip_tpv_bidirectional_conversion(order):
    w_base = _make_true_wcs(210.0, -68.0, scale_arcsec=1.3, rot_deg=35.0, parity=-1)
    rng = np.random.default_rng(404 + order)
    px_true = rng.uniform(30, 994, size=(90, 2))
    ra, dec = w_base.pixel_to_world_values(px_true[:, 0], px_true[:, 1])
    xyz = radec_to_xyz(ra, dec)

    u = px_true[:, 0] - 511.5
    v = px_true[:, 1] - 511.5
    r2 = u**2 + v**2
    px_dist = px_true - np.column_stack([2.0e-8 * u * r2 + 1.5e-5 * u**2, 2.0e-8 * v * r2 - 1.2e-5 * v * u])

    w_lin = fit_tan_wcs(px_dist, xyz, crpix0=(511.5, 511.5), n_iter=4)
    w_sip = fit_sip_distortion(w_lin, px_dist, xyz, order=order, inv_order=order + 1, image_shape=(1024, 1024))
    w_tpv = sip_to_tpv(w_sip, image_shape=(1024, 1024), order=order)
    # WCSLIB maps CTYPE='RA---TPV' to internal 'RA---TAN' in .wcs.ctype; check exported FITS header
    assert w_tpv.to_header()['CTYPE1'] == 'RA---TPV'

    # Compare pixel->world across the entire 1024x1024 footprint
    gx, gy = np.meshgrid(np.linspace(10, 1014, 15), np.linspace(10, 1014, 15))
    gx_f, gy_f = gx.ravel(), gy.ravel()
    ra_s, dec_s = w_sip.all_pix2world(gx_f, gy_f, 0)
    ra_t, dec_t = w_tpv.all_pix2world(gx_f, gy_f, 0)
    sep_arcsec = (np.degrees(
        np.arccos(np.clip(np.sum(radec_to_xyz(ra_s, dec_s) * radec_to_xyz(ra_t, dec_t), axis=1), -1.0, 1.0))) * 3600.0)
    assert float(np.max(sep_arcsec)) < 0.01

    # Roundtrip TPV -> SIP (< 0.025 arcsec = < 0.02 px across 1024x1024 corners)
    w_back = tpv_to_sip(w_tpv, image_shape=(1024, 1024), order=order)
    ra_b, dec_b = w_back.all_pix2world(gx_f, gy_f, 0)
    sep_back = (np.degrees(
        np.arccos(np.clip(np.sum(radec_to_xyz(ra_s, dec_s) * radec_to_xyz(ra_b, dec_b), axis=1), -1.0, 1.0))) * 3600.0)
    assert float(np.max(sep_back)) < 0.025


def test_sigma_clip_weights_and_tweak_wcs():
    w_base = _make_true_wcs(50.0, 20.0, scale_arcsec=1.5, rot_deg=-22.0, parity=-1)
    rng = np.random.default_rng(505)
    px_true = rng.uniform(25, 999, size=(70, 2))
    ra, dec = w_base.pixel_to_world_values(px_true[:, 0], px_true[:, 1])
    xyz = radec_to_xyz(ra, dec)

    u = px_true[:, 0] - 511.5
    v = px_true[:, 1] - 511.5
    r2 = u**2 + v**2
    px_meas = px_true - np.column_stack([2.5e-8 * u * r2, 2.5e-8 * v * r2])
    # Inject 6 gross outlier detections (10-15 px errors) on unweighted stars
    weights = np.ones(len(px_meas))
    weights[:6] = 0.05
    px_meas[:6] += rng.uniform(10.0, 15.0, size=(6, 2))

    # Fit linear TAN from central subset only, then expand via tweak_wcs to capture distorted corners
    central = (u**2 + v**2) < 300.0**2
    w_init = fit_tan_wcs(px_meas[central & (np.arange(len(px_meas)) >= 6)],
                         xyz[central & (np.arange(len(px_meas)) >= 6)], crpix0=(511.5, 511.5))
    w_tw, f_idx, r_idx = tweak_wcs(w_init, px_meas, xyz, image_shape=(1024, 1024), sip_order=3,
                                   match_radii_px=(12.0, 5.0, 2.5), sigma_clip=3.0, weights=weights)
    assert len(f_idx) >= 60
    rms_px, _, _ = compute_wcs_residuals(w_tw, px_meas[f_idx], xyz[r_idx])
    assert rms_px < 0.08


def test_radial_tpv_conversion_warns_about_approximation():
    from astropy.io import fits

    header = fits.Header({
        'CTYPE1': 'RA---TPV',
        'CTYPE2': 'DEC--TPV',
        'CRVAL1': 120.0,
        'CRVAL2': -30.0,
        'CRPIX1': 512.5,
        'CRPIX2': 512.5,
        'CD1_1': -1 / 3600.0,
        'CD2_2': 1 / 3600.0,
        'PV1_1': 1.0,
        'PV2_1': 1.0,
        'PV1_3': 0.0001})
    with pytest.warns(UserWarning, match='Radial TPV'):
        result = tpv_to_sip(WCS(header), (1024, 1024), order=4)
    assert result.sip.a_order == 4


def test_default_tpv_export_uses_both_sip_axis_orders():
    from astropy.wcs import Sip

    wcs = _make_true_wcs(120, -30, 1, 0, -1)
    a = np.zeros((3, 3))
    b = np.zeros((4, 4))
    b[0, 3] = 4e-8
    wcs.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    wcs.sip = Sip(a, b, None, None, wcs.wcs.crpix)
    tpv = sip_to_tpv(wcs, (1024, 1024))
    restored = tpv_to_sip(tpv, (1024, 1024))
    assert restored.sip.a_order == 3
    points = np.random.default_rng(55).uniform(30, 994, (80, 2))
    xyz = radec_to_xyz(*wcs.all_pix2world(points[:, 0], points[:, 1], 0))
    assert compute_wcs_residuals(restored, points, xyz)[0] < 0.001


def test_fit_constraints_and_auto_grid():
    w = _make_true_wcs(120, -30, 1, 0, -1)
    px = np.random.default_rng(15).uniform(50, 970, (30, 2))
    sky = radec_to_xyz(*w.all_pix2world(px, 0).T)
    for fit in (fit_tan_wcs, lambda xy, xyz: fit_sip_distortion(w, xy, xyz)):
        with pytest.raises(ValueError, match='match'):
            fit(px, sky[:-1])
        with pytest.raises(ValueError, match='noncollinear|rank deficient'):
            fit(np.column_stack((px[:, 0], px[:, 0])), sky)
    with pytest.raises(ValueError, match='n_iter'):
        fit_tan_wcs(px, sky, n_iter=0)
    with pytest.raises(ValueError, match='nonzero'):
        fit_tan_wcs(px, sky * 0)
    with pytest.raises(ValueError, match='more than'):
        fit_sip_distortion(w, px[:6], sky[:6])
    # Two points constrain a similarity, even without a full affine fit.
    pair = fit_tan_wcs(px[:2], sky[:2])
    assert compute_wcs_residuals(pair, px[:2], sky[:2])[0] < .001
    model = fit_sip_distortion(w, px, sky)
    assert model.sip.ap is not None
    tpv = sip_to_tpv(model)
    restored = tpv_to_sip(tpv, (1024, 1024))
    assert restored.sip.a_order == 2
    assert compute_wcs_residuals(restored, px, sky)[0] < 1e-5
    with pytest.raises(ValueError, match='integer'):
        tpv_to_sip(tpv, (1024, 1024), order=1)
    header = tpv.to_header()
    header['PV1_18'] = 1e-6
    with pytest.raises(ValueError, match='explicit'):
        tpv_to_sip(WCS(header), (1024, 1024))
    unchanged, f, r = tweak_wcs(w, px[:3], sky, (1024, 1024))
    assert unchanged is w and not len(f) and not len(r)


def test_clipping_preserves_minimum_constraints():
    from astropop.astrometry.core.wcs.tan import _update_tan_inliers

    for n in (4, 6):
        # Every residual is far beyond the tight cut. Keep the previous
        # solution if clipping would leave too few stars for a refit.
        sky = np.tile([1., 0., 0.], (n, 1))
        keep = np.ones(n, bool)
        actual = _update_tan_inliers(np.ones((n, 2)), sky, sky[0], np.eye(2), keep, .01)
        np.testing.assert_array_equal(actual, keep)


def test_linear_wcs_validation():
    from astropop.astrometry.core.wcs.utils import make_tan_wcs

    with pytest.raises(ValueError, match='two-dimensional'):
        linear_matrix(WCS(naxis=3))
    singular = WCS(naxis=2)
    singular.wcs.cd = np.ones((2, 2))
    with pytest.raises(ValueError, match='singular'):
        linear_matrix(singular)
    with pytest.raises(ValueError, match='crval'):
        make_tan_wcs((0, 0), [10], np.eye(2))
