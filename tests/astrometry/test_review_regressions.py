"""Behavioral regressions for the solver review's cross-module findings."""

import numpy as np
import pytest
from astropy.wcs import WCS, Sip

from astropop.astrometry import LogPolarSolver, QuadHashSolver, TemplateWCSSolver
from astropop.astrometry.core import radec_to_xyz
from astropop.astrometry.logpolar import LogPolarFrameInput
from astropop.astrometry.quadhash import build_index
from astropop.astrometry.core.wcs import compute_wcs_residuals
from astropop.astrometry.core.wcs.verification import score_wcs
from astropop.astrometry.logpolar.photometry import solve_relative_photometry


@pytest.fixture
def field():
    xy = np.random.default_rng(52).uniform(50, 974, (60, 2))
    wcs = TemplateWCSSolver.wcs_from_hint((120.0, -30.0), (1024, 1024), 1.0)
    ra, dec = wcs.all_pix2world(xy[:, 0], xy[:, 1], 0)
    return xy, wcs, ra, dec


@pytest.mark.parametrize('mode', ['independent', 'shared'])
@pytest.mark.parametrize('coarse', [False, True])
def test_logpolar_accepts_pc_cdelt_header_roundtrip(field, mode, coarse):
    """Review 3: initial headers support both standard FITS encodings."""
    xy, wcs, ra, dec = field
    # A rotated, anisotropic matrix exercises off-diagonal PC terms too.
    theta = np.radians(35)
    wcs.wcs.cd = (np.array([[-np.cos(theta), np.sin(theta)], [np.sin(theta), np.cos(theta)]]) @ np.diag([1.0, 1.3]) /
                  3600.0)
    ra, dec = wcs.all_pix2world(xy[:, 0], xy[:, 1], 0)
    pcw = WCS(wcs.to_header())
    assert not pcw.wcs.has_cd()
    sol = LogPolarSolver(ref_ra_deg=ra, ref_dec_deg=dec, match_coarse=coarse,
                         distortion_mode=mode).solve_field([LogPolarFrameInput(xy, (1024, 1024), initial_wcs=pcw)])
    assert sol.frames[0].calibrated
    assert sol.frames[0].n_external == len(xy)
    assert sol.external_rms_arcsec < 0.001


@pytest.mark.parametrize('use_c', [False, True])
def test_perfect_distorted_template_and_reference_rows(field, use_c):
    """Reviews 4, 7, 13: retain distortion and original catalog row provenance."""
    xy, wcs, _, _ = field
    a = np.zeros((4, 4))
    b = a.copy()
    a[3, 0] = b[0, 3] = 4e-7
    wcs.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    wcs.sip = Sip(a, b, None, None, wcs.wcs.crpix)
    ra, dec = wcs.all_pix2world(xy[:, 0], xy[:, 1], 0)
    ra, dec = np.r_[np.nan, ra], np.r_[np.nan, dec]
    solver = TemplateWCSSolver(ref_ra_deg=ra, ref_dec_deg=dec, use_c=use_c)
    sol = solver.solve_field(xy, (1024, 1024), initial_wcs=wcs, sip_order=3)
    assert sol.n_matched == len(xy)
    assert sol.rms_px < 0.01
    np.testing.assert_array_equal(sol.matched_ref_idx, sol.matched_field_idx + 1)
    xyz = radec_to_xyz(ra[sol.matched_ref_idx], dec[sol.matched_ref_idx])
    assert compute_wcs_residuals(sol.wcs, xy[sol.matched_field_idx], xyz)[0] == pytest.approx(sol.rms_px)
    ver, _ = score_wcs(sol.wcs, xy, radec_to_xyz(ra[1:], dec[1:]), (1024, 1024), solver.verifier)
    assert ver.log_odds == pytest.approx(sol.log_odds)


@pytest.mark.parametrize('mode', ['independent', 'shared'])
def test_unanchored_frame_preserves_good_frame_and_marks_failure(field, mode):
    """Review 5: no fabricated zero-coefficient WCS for an unanchored component."""
    xy, wcs, ra, dec = field
    w2 = wcs.deepcopy()
    w2.wcs.crval = [125.0, -30.0]
    frames = [LogPolarFrameInput(xy, (1024, 1024), initial_wcs=w) for w in (wcs, w2)]
    sol = LogPolarSolver(ref_ra_deg=ra, ref_dec_deg=dec, match_coarse=False, distort_order=1, n_iter=2,
                         distortion_mode=mode).solve_field(frames)
    assert sol.frames[0].calibrated
    assert sol.frames[0].n_external == 60
    assert sol.frames[0].external_rms_arcsec < 0.001
    assert not sol.frames[1].calibrated
    assert sol.frames[1].failure_reason
    assert sol.frames[1].n_external == 0
    assert np.isnan(sol.frames[1].external_rms_arcsec)
    np.testing.assert_array_equal(sol.wcs_list[1].wcs.crval, w2.wcs.crval)
    np.testing.assert_array_equal(sol.wcs_list[1].wcs.cd, w2.wcs.cd)


@pytest.mark.parametrize('mode', ['independent', 'shared'])
def test_collinear_frame_is_marked_rank_deficient(field, mode):
    xy, wcs, _, _ = field
    xy = np.column_stack([np.arange(20) * 30.0, np.arange(20) * 30.0])
    ra, dec = wcs.all_pix2world(xy[:, 0], xy[:, 1], 0)
    sol = LogPolarSolver(ref_ra_deg=ra, ref_dec_deg=dec, match_coarse=False,
                         distortion_mode=mode).solve_field([LogPolarFrameInput(xy, (1024, 1024), initial_wcs=wcs)])
    assert not sol.frames[0].calibrated
    assert sol.n_external_matches == 0


@pytest.mark.parametrize('use_c', [False, True])
def test_timeout_even_when_every_hash_query_misses(field, monkeypatch, use_c):
    """Review 12: a fake clock makes the no-hit timeout path deterministic."""
    from astropop.astrometry.core import deadline as clock

    xy, _, ra, dec = field
    idx = build_index(ra, dec, 1, 15, use_c=False)
    elapsed = [0.0]
    monkeypatch.setattr(clock.time, 'monotonic', lambda: elapsed[0])

    def empty_hits(codes, radius):
        elapsed[0] = 2.0
        return [[] for _ in codes]

    monkeypatch.setattr(idx, 'query_codes', empty_hits)
    solver = QuadHashSolver([idx], use_c=use_c)
    with pytest.raises(TimeoutError):
        solver.solve_field(xy, (1024, 1024), depths=[25], timeout_s=1.0)


def test_blind_refinement_reverts_degraded_model_and_consistent_score(field, monkeypatch):
    """Review 13: degraded tweak results cannot inherit the earlier score."""
    from astropop.astrometry.quadhash import solver as module

    xy, wcs, ra, dec = field
    idx = build_index(ra, dec, 1, 15, use_c=False)
    solver = QuadHashSolver([idx], use_c=False)
    baseline = solver.solve_field(xy, (1024, 1024), sip_order=None)
    bad = wcs.deepcopy()
    bad.wcs.crval = [125.0, -30.0]

    def degraded(*args, **kwargs):
        return bad, np.arange(60, dtype=np.int32), np.arange(60, dtype=np.int32)

    monkeypatch.setattr(module, 'tweak_wcs', degraded)
    sol = solver.solve_field(xy, (1024, 1024), sip_order=None)
    assert sol.rms_px < 0.001
    np.testing.assert_allclose(sol.wcs.wcs.crval, baseline.wcs.wcs.crval, atol=1e-7)
    ver, ids = score_wcs(sol.wcs, xy, idx.stars_xyz, (1024, 1024), solver.verifier)
    assert sol.log_odds == pytest.approx(ver.log_odds)
    np.testing.assert_array_equal(sol.matched_ref_idx, ids[ver.matched_ref_idx])
    np.testing.assert_array_equal(sol.matched_field_idx, ver.matched_field_idx)


def test_logpolar_final_ties_are_unique(field):
    """Review 15: diagnostic and photometric ties use the fitting policy."""
    xy, wcs, ra, dec = field
    doubled = np.vstack([xy, xy[:3] + 0.1])
    sol = LogPolarSolver(ref_ra_deg=ra, ref_dec_deg=dec, match_coarse=False,
                         distort_order=1).solve_field([LogPolarFrameInput(doubled, (1024, 1024), initial_wcs=wcs)])
    assert sol.n_external_matches == 60
    assert len(np.unique(sol.frames[0].matched_ref_idx)) == 60


def test_partial_photometry_components_and_outlier_rejection(field):
    """Review 16: solve available subsets, fix each gauge, reject variable stars."""
    xy, _, _, _ = field
    frames = [
        LogPolarFrameInput(xy, (1024, 1024), mags=m)
        for m in (np.full(60, 10.0), None, np.full(60, 12.0), np.full(60, 14.0))
    ]
    frames[0].mags[-1] = 40.0  # A variable/interloper must not bias the offset.
    ids = np.arange(60, dtype=np.int32)
    empty = np.empty(0, dtype=np.int32)
    offsets = solve_relative_photometry(frames, [ids, empty, empty, empty], [ids, empty, empty, empty],
                                        [(2, 3, ids, ids)], np.full(60, 15.0))
    np.testing.assert_allclose(offsets[[0, 2, 3]], [5.0, 0.0, -2.0], atol=1e-10)
    assert np.isnan(offsets[1])


def test_weakly_linked_rank_deficient_frame_does_not_poison_anchor(field):
    xy, wcs, ra, dec = field
    frames = [
        LogPolarFrameInput(xy, (1024, 1024), initial_wcs=wcs),
        LogPolarFrameInput(xy[:2], (1024, 1024), initial_wcs=wcs)]
    sol = LogPolarSolver(ref_ra_deg=ra, ref_dec_deg=dec, match_coarse=False, distort_order=1).solve_field(frames)
    assert sol.frames[0].calibrated
    assert sol.frames[0].n_external == 60
    assert not sol.frames[1].calibrated


def test_overlap_pruning_preserves_all_real_pairs():
    from astropop.astrometry.core.matching import overlapping_pairs
    from astropop.astrometry.logpolar.bundle import mutual_pairs

    rng = np.random.default_rng(5)
    sets = [rng.normal(size=(20, 3)) * 0.001 + offset for offset in (0.0, 0.002, 1.0, 4.0)]
    sets.append(np.empty((0, 3)))
    candidates = set(overlapping_pairs(sets, 0.001))
    assert (0, 3) not in candidates
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            matches, _ = mutual_pairs(sets[i], sets[j], 0.001)
            if len(matches):
                assert (i, j) in candidates


def test_template_final_refit_reverts_to_verified_model(field, monkeypatch):
    xy, wcs, ra, dec = field
    solver = TemplateWCSSolver(ref_ra_deg=ra, ref_dec_deg=dec, use_c=False)
    fit = solver._fit_model
    calls = []

    def degraded_second_fit(*args, **kwargs):
        calls.append(True)
        model = fit(*args, **kwargs)
        if len(calls) == 2:
            model.wcs.crval = [125.0, -30.0]
        return model

    monkeypatch.setattr(solver, '_fit_model', degraded_second_fit)
    sol = solver.solve_field(xy, (1024, 1024), initial_wcs=wcs, sip_order=None)
    assert sol.rms_px < 1e-6
    ver, _ = score_wcs(sol.wcs, xy, radec_to_xyz(ra, dec), (1024, 1024), solver.verifier)
    assert sol.log_odds == pytest.approx(ver.log_odds)


def test_blind_refinement_is_inside_timeout_budget(field, monkeypatch):
    from astropop.astrometry.core import deadline as clock
    from astropop.astrometry.quadhash import solver as module

    xy, wcs, ra, dec = field
    idx = build_index(ra, dec, 1, 15, use_c=False)
    elapsed = [0.0]
    monkeypatch.setattr(clock.time, 'monotonic', lambda: elapsed[0])

    def delayed_tweak(*args, **kwargs):
        elapsed[0] = 2.0
        return wcs, np.arange(60, dtype=np.int32), np.arange(60, dtype=np.int32)

    monkeypatch.setattr(module, 'tweak_wcs', delayed_tweak)
    with pytest.raises(TimeoutError):
        QuadHashSolver([idx], use_c=False).solve_field(xy, (1024, 1024), timeout_s=1.0)


def test_photometry_downweights_uncertain_magnitudes(field):
    xy, _, _, _ = field
    frame = LogPolarFrameInput(xy[:3], (1024, 1024), mags=[10.0, 10.0, 5.0], mag_err=[0.01, 0.01, 100.0])
    ids = np.arange(3, dtype=np.int32)
    offsets = solve_relative_photometry([frame], [ids], [ids], [], np.full(3, 15.0), ref_mag_err=np.full(3, 0.01))
    assert offsets[0] == pytest.approx(5.0, abs=1e-6)


def test_rank_deficient_relative_cluster_keeps_catalog_anchored_frame():
    from astropop.astrometry.logpolar.bundle import solve_independent_step

    xy = np.random.default_rng(88).uniform(-1, 1, (20, 2))
    design = np.column_stack([np.ones(20), xy])
    external = [(0, design, xy, np.ones(20))]
    internal = [(1, 2, design, design, np.ones(20)), (0, 1, design[:1], design[:1], np.ones(1))]
    cx, cy = solve_independent_step(3, 3, external, internal, 1.0, 1.0)
    np.testing.assert_allclose(cx[0], [0.0, 1.0, 0.0], atol=1e-10)
    np.testing.assert_allclose(cy[0], [0.0, 0.0, 1.0], atol=1e-10)
    assert np.all(np.isnan(cx[1:]))
    assert np.all(np.isnan(cy[1:]))
