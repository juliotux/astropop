"""Unit and integration tests for log-polar matcher and multi-frame LogPolarSolver."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS

from astropop.astrometry.core.geometry import gnomonic_deproject, propagate_proper_motion, radec_to_xyz, xyz_to_radec
from astropop.astrometry.logpolar import LogPolarFrameInput, LogPolarSolver
from astropop.astrometry.matchers import find_transform


@pytest.mark.parametrize('rot_deg,scale,reflect', [(137.5, 0.78, False), (264.0, 1.32, False), (48.0, 1.12, True)])
def test_logpolar_matcher_arbitrary_rotation_scale_and_parity(rot_deg, scale, reflect):
    rng = np.random.default_rng(42 + int(rot_deg))
    src_true = rng.uniform(50, 950, size=(75, 2))
    th = np.radians(rot_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    if reflect:
        rot = rot @ np.diag([1.0, -1.0])
    dst_true = (scale * (src_true @ rot.T) + np.array([185.0, -240.0]) + rng.normal(0.0, 0.25, size=(75, 2)))

    # Add 25% random outlier stars on both catalogs
    src = np.vstack([src_true, rng.uniform(0, 1000, size=(25, 2))])
    dst = np.vstack([dst_true, rng.uniform(0, 1000, size=(25, 2))])

    res = find_transform(src, dst, method='logpolar', allow_reflection=reflect, pixel_tol=3.0)
    assert res.method == 'logpolar'
    assert res.n_matched >= 68
    assert res.rms_px < 0.7
    assert res.transform.parity == (-1 if reflect else 1)
    np.testing.assert_allclose(res.transform.scale, scale, rtol=0.01)


@pytest.mark.parametrize('output_wcs', ['sip', 'tpv'])
def test_logpolar_solver_single_frame_coarse_offset_and_distortion(output_wcs):
    rng = np.random.default_rng(808)
    ra0, dec0 = 15.0, -72.0
    cat_xyz = gnomonic_deproject(np.radians(rng.uniform(-0.35, 0.35, size=(120, 2))), radec_to_xyz(ra0, dec0))
    ra_cat, dec_cat = xyz_to_radec(cat_xyz)

    # True detector WCS: 1024x1024, 1.2"/px, rot=73 deg, parity=-1, cubic barrel distortion
    w_true = WCS(naxis=2)
    w_true.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w_true.wcs.crval = [ra0, dec0]
    w_true.wcs.crpix = [512.5, 512.5]
    s = 1.2 / 3600.0
    th = np.radians(73.0)
    cd = s * np.array([[-np.cos(th), -np.sin(th)], [-np.sin(th), np.cos(th)]])
    w_true.wcs.cd = cd

    px, py = w_true.world_to_pixel_values(ra_cat, dec_cat)
    in_fov = (np.isfinite(px) & np.isfinite(py) & (px > 10) & (px < 1014) & (py > 10) & (py < 1014))
    xy = np.column_stack([px[in_fov], py[in_fov]])
    u_c, v_c = xy[:, 0] - 511.5, xy[:, 1] - 511.5
    r2 = u_c**2 + v_c**2
    xy[:, 0] -= 2.2e-8 * u_c * r2
    xy[:, 1] -= 2.2e-8 * v_c * r2
    xy += rng.normal(0.0, 0.1, size=xy.shape)

    # Initial header is badly off: ~15 arcmin pointing offset, 0 deg rot, 1.05"/px scale error
    frm = LogPolarFrameInput(xy=xy, image_shape=(1024, 1024),
                             center_hint_deg=(ra0 + 0.15 / np.cos(np.radians(dec0)), dec0 - 0.15),
                             pixel_scale_hint_arcsec=1.05, frame_id='frame_0')

    solver = LogPolarSolver(ref_ra_deg=ra_cat, ref_dec_deg=dec_cat, distort_order=3, distortion_mode='independent',
                            output_wcs=output_wcs, match_coarse=True, crossid_radius_arcsec=3.0)
    sol = solver.solve_field([frm])
    assert sol.external_rms_arcsec < 0.25
    assert sol.frames[0].n_external >= 25
    assert sol.output_wcs == output_wcs
    if output_wcs == 'tpv':
        assert sol.wcs_list[0].to_header()['CTYPE1'] == 'RA---TPV'
    else:
        assert sol.wcs_list[0].sip is not None


@pytest.mark.parametrize('distortion_mode,output_wcs', [('independent', 'sip'), ('shared', 'sip'), ('shared', 'tpv')])
def test_logpolar_solver_4frame_dithered_mosaic(distortion_mode, output_wcs):
    rng = np.random.default_rng(2026)
    ra0, dec0 = 180.0, -35.0
    # Dense intrinsic star field (220 stars over 0.7 x 0.7 deg), but external ref catalog
    # only includes ~25% of stars + astrometric overlaps link all 4 frames tightly!
    cat_xyz = gnomonic_deproject(np.radians(rng.uniform(-0.35, 0.35, size=(220, 2))), radec_to_xyz(ra0, dec0))
    ra_all, dec_all = xyz_to_radec(cat_xyz)
    mags_all = np.linspace(10.0, 16.0, len(ra_all))

    # Sparse external reference subset (~55 stars across mosaic -> ~15 per frame)
    ext_mask = np.zeros(len(ra_all), dtype=bool)
    ext_mask[::4] = True
    ra_ref = ra_all[ext_mask]
    dec_ref = dec_all[ext_mask]
    mags_ref = mags_all[ext_mask]

    dither_offsets_arcmin = [(-4.0, -4.0), (4.0, -4.0), (-4.0, 4.0), (4.0, 4.0)]
    rot_angles = [12.0, 12.6, 11.4, 12.2]
    true_zps = np.array([0.0, 0.35, -0.22, 0.51])

    frames: list[LogPolarFrameInput] = []
    for k, ((dx_am, dy_am), rot_deg, zp_k) in enumerate(zip(dither_offsets_arcmin, rot_angles, true_zps, strict=True)):
        c_k = gnomonic_deproject(np.radians([dx_am / 60.0, dy_am / 60.0]), radec_to_xyz(ra0, dec0))
        ra_k, dec_k = xyz_to_radec(c_k)

        w_k = WCS(naxis=2)
        w_k.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        w_k.wcs.crval = [float(ra_k), float(dec_k)]
        w_k.wcs.crpix = [512.5, 512.5]
        s = 1.2 / 3600.0
        th = np.radians(rot_deg)
        w_k.wcs.cd = s * np.array([[-np.cos(th), -np.sin(th)], [-np.sin(th), np.cos(th)]])

        px, py = w_k.world_to_pixel_values(ra_all, dec_all)
        in_fov = (np.isfinite(px) & np.isfinite(py) & (px > 12) & (px < 1012) & (py > 12) & (py < 1012))
        xy = np.column_stack([px[in_fov], py[in_fov]])
        # Shared cubic pincushion/barrel optical distortion (~5.5 px at corners)
        u_c, v_c = xy[:, 0] - 511.5, xy[:, 1] - 511.5
        r2 = u_c**2 + v_c**2
        xy[:, 0] -= 2.0e-8 * u_c * r2
        xy[:, 1] -= 2.0e-8 * v_c * r2
        xy += rng.normal(0.0, 0.04, size=xy.shape)

        inst_mags = (mags_all[in_fov] - zp_k + rng.normal(0.0, 0.005, size=np.count_nonzero(in_fov)))
        # Deliberate ~25" initial pointing error + ~0.5 deg rotation error
        w_init = WCS(naxis=2)
        w_init.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        w_init.wcs.crval = [float(ra_k) + 0.007, float(dec_k) - 0.006]
        w_init.wcs.crpix = [512.5, 512.5]
        th_bad = np.radians(rot_deg + 0.6)
        w_init.wcs.cd = s * np.array([[-np.cos(th_bad), -np.sin(th_bad)], [-np.sin(th_bad), np.cos(th_bad)]])

        frames.append(
            LogPolarFrameInput(xy=xy, image_shape=(1024, 1024), initial_wcs=w_init, mags=inst_mags,
                               frame_id=f'dither_{k}'))

    solver = LogPolarSolver(ref_ra_deg=ra_ref, ref_dec_deg=dec_ref, ref_mags=mags_ref, distort_order=3,
                            distortion_mode=distortion_mode, output_wcs=output_wcs, match_coarse=True,
                            crossid_radius_arcsec=4.0, n_iter=4)
    sol = solver.solve_field(frames)
    assert len(sol.wcs_list) == 4
    assert sol.n_internal_pairs >= 50
    assert sol.internal_rms_arcsec < 0.11
    assert sol.external_rms_arcsec < 0.15
    np.testing.assert_allclose(sol.zp_offsets, true_zps, atol=0.02)


def test_logpolar_solver_from_astropop_catalog():
    from astropop.catalogs import SourcesCatalog
    from astropop.math import QFloat

    rng = np.random.default_rng(313)
    ra0, dec0 = 14.9833, -72.1647
    cat_xyz = gnomonic_deproject(np.radians(rng.uniform(-0.3, 0.3, size=(100, 2))), radec_to_xyz(ra0, dec0))
    ra_c, dec_c = xyz_to_radec(cat_xyz)
    sk = SkyCoord(ra=ra_c * u.deg, dec=dec_c * u.deg, pm_ra_cosdec=np.full(100, 80.0) * (u.mas / u.yr),
                  pm_dec=np.full(100, -40.0) * (u.mas / u.yr), obstime=Time('J2016.0'))
    mags = np.linspace(10.0, 15.0, 100)
    sources = SourcesCatalog(sk, ids=np.array([f'S{i}' for i in range(100)]),
                             mag={'G': QFloat(mags, np.full(100, 0.01), unit='mag')})

    obs_time = Time('J2026.0')
    c_2026 = propagate_proper_motion(sk, obs_time)
    w_true = WCS(naxis=2)
    w_true.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w_true.wcs.crval = [ra0, dec0]
    w_true.wcs.crpix = [512.5, 512.5]
    w_true.wcs.cd = (1.2 / 3600.0) * np.array([[-1.0, 0.0], [0.0, 1.0]])
    px, py = w_true.world_to_pixel_values(c_2026.ra.deg, c_2026.dec.deg)
    in_fov = (np.isfinite(px) & np.isfinite(py) & (px > 10) & (px < 1014) & (py > 10) & (py < 1014))

    frm = LogPolarFrameInput(xy=np.column_stack([px[in_fov], py[in_fov]]), image_shape=(1024, 1024),
                             center_hint_deg=(ra0 + 0.02, dec0 - 0.02), pixel_scale_hint_arcsec=1.2,
                             mags=mags[in_fov] - 0.4)
    solver = LogPolarSolver(catalog=sources, distort_order=2, match_coarse=True)
    sol = solver.solve_field([frm], center=(ra0, dec0), radius_deg=0.4, obstime=obs_time)
    assert sol.external_rms_arcsec < 0.05
    np.testing.assert_allclose(sol.zp_offsets[0], 0.4, atol=0.01)

    # Also test unified single-frame solve_field + check_wcs on LogPolarSolver.
    xy_single = np.column_stack([px[in_fov], py[in_fov]])
    flux_single = 10.0**(-0.4 * (mags[in_fov] - 0.4))
    single_sol = solver.solve_field(xy_single, (1024, 1024), center=(ra0 + 0.01, dec0 - 0.01),
                                    scale_hint_arcsec=(0.9, 1.5), fluxes=flux_single, obstime=obs_time)
    assert single_sol.frames[0].calibrated
    assert single_sol.external_rms_arcsec < 0.05
    np.testing.assert_allclose(single_sol.zp_offsets[0], 0.4, atol=0.01)

    chk = solver.check_wcs(xy_single, (1024, 1024), single_sol.wcs_list[0], obstime=obs_time)
    assert chk.frames[0].calibrated
    assert chk.external_rms_arcsec < 0.05

    bad_wcs = WCS(naxis=2)
    bad_wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    bad_wcs.wcs.crval = [ra0 + 3.0, dec0 - 3.0]
    bad_wcs.wcs.crpix = [512.5, 512.5]
    bad_wcs.wcs.cd = w_true.wcs.cd
    with pytest.raises(RuntimeError):
        solver.check_wcs(xy_single, (1024, 1024), bad_wcs, center=(ra0, dec0), radius_deg=0.4, obstime=obs_time)


def test_unconstrained_plate_errors():
    from astropop.astrometry.logpolar.uncertainty import plate_errors, select_order

    center = np.array([1., 0., 0.])
    assert select_order([], 3) == 1
    for n in (3, 10):
        row = (0, np.ones((n, 6)), np.zeros((n, 2)), np.ones(n))
        assert select_order([row], 2) == 1
    for shared in (None, (np.zeros((1, 2)), np.eye(2)[None], np.zeros(3), np.zeros(3))):
        for count in (0, 1, 400):
            assert plate_errors([None] * count, np.ones(count, bool), 1, center, [], [], 1., 1., shared) == {}
    # Too few constraints, a missing column and degenerate columns.
    for design in (np.eye(2, 3), np.diag([1., 1., 0.]), np.ones((4, 3))):
        row = (0, design, np.zeros((len(design), 2)), np.ones(len(design)))
        assert plate_errors([None], np.ones(1, bool), 1, center, [row], [], 1., 1.) == {}


def test_weakly_anchored_components():
    from astropop.astrometry.logpolar.bundle import mad_clip_weights, solve_independent_step

    weights = np.ones(6)
    np.testing.assert_array_equal(mad_clip_weights(np.ones(6), weights, .1), weights)
    # Links constrain relative offsets but a single common anchor cannot
    # determine the absolute scale and orientation.
    tie = (0, 1, np.eye(3), np.eye(3), np.ones(3))
    anchor = (0, np.eye(3)[:1], np.ones((1, 2)), np.ones(1))
    result = solve_independent_step(2, 3, [anchor], [tie], 1., 1.)
    assert np.isnan(result).all()


def test_shared_plate_missing_constraints():
    from astropop.astrometry.core.polynomial import monomial_exponents
    from astropop.astrometry.logpolar.bundle import solve_shared_step
    from astropop.astrometry.logpolar.uncertainty import plate_errors

    # Three noncollinear points constrain an affine pose, but leave
    # quadratic distortion unidentifiable.
    xy = np.array([[0., 0.], [1., 0.], [0., 1.]])
    high = np.column_stack((xy**2, xy[:, 0] * xy[:, 1]))
    ext = [(0, xy, xy, high, xy, np.ones(3)), (0, xy[:0], xy[:0], high[:0], xy[:0], np.empty(0))]
    links = [(0, 0, xy[:0], xy[:0], high[:0], high[:0], np.empty(0))]
    t, cd, cf, cg = solve_shared_step(1, monomial_exponents(2), ext, links, 1., 1.)
    assert np.isnan(t).all() and np.isnan(cd).all()
    shared = (np.zeros((1, 2)), np.eye(2)[None], cf, cg)
    assert not plate_errors([None], np.ones(1, bool), 2, np.array([1., 0., 0.]), ext, links, 1., 1., shared)
