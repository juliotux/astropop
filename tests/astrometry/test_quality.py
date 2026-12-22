"""Scientific checks with disjoint fit and check detections at the RA wrap."""

import numpy as np
import pytest

from astropop.astrometry import LogPolarSolver, TemplateWCSSolver
from astropop.astrometry.association import MatchCalibration, local_magnitude_pdf
from astropop.astrometry.identification import identify_catalog_sources
from astropop.astrometry.logpolar import LogPolarFrameInput, LogPolarMatcher, PreparedCatalog, validate_wcs

SHAPE = (1024, 1024)


@pytest.fixture
def field():
    xy = np.random.default_rng(715).uniform(20, 990, (110, 2))
    w = TemplateWCSSolver.wcs_from_hint((359.99, -30), SHAPE, 0.5)
    sky = w.all_pix2world(xy, 0)
    return xy, w, PreparedCatalog(*sky.T)


def test_immutable_reference(field):
    xy, w, ref = field
    ra = np.array([5.0, 5.001, 10])
    cat = PreparedCatalog(ra, [0] * 3, magnitudes=[11, 10, np.nan], epoch=2016.0)
    ra[:] = 0
    assert cat.ra[0] == 5 and cat.epoch == 2016.0
    assert cat.magnitude_order.tolist() == [1, 0, 2]
    assert cat.density(5, 0)[0] == pytest.approx(2 / (np.pi * 30**2))
    with pytest.raises(ValueError):
        cat.xyz.setflags(write=True)
    with pytest.raises(ValueError):
        LogPolarSolver(reference=ref, ref_mags=xy[:, 0])
    with pytest.raises(ValueError):
        PreparedCatalog([0], [91])
    assert LogPolarSolver(reference=ref)._ref_tree is ref._tree


def test_cache_and_parity(field):
    xy, w, ref = field
    matcher = LogPolarMatcher(allow_reflection=True, adaptive_search=True)
    matcher._reference = ref
    dst = xy * [-1, 1] + [990, 5]
    assert matcher.match(xy, dst).rms_px < 1e-6
    used = ref.cache_size
    assert used > 0
    matcher.match(xy, dst)
    assert used == ref.cache_size
    matcher.match(xy, dst + 1)
    assert used < ref.cache_size
    ref.clear_cache()
    assert not ref.cache_size
    matcher._reference = PreparedCatalog(ref.ra, ref.dec, cache_bytes=1)
    xy[:2, 1] = 50
    assert matcher.match(xy, xy * [-1, 1]).rms_px < 1e-6
    assert matcher._reference.cache_size == 0


def test_validation(field):
    xy, w, ref = field
    s = LogPolarSolver(reference=ref, match_coarse=False)
    sol = s.solve_field(xy[:80], SHAPE, initial_wcs=w)
    assert sol.calibrated and not sol.validated and np.isnan(sol.validation_score)
    assert sol.rejection_reason == 'no_holdout' and sol.frames[0].training_check.passed
    with pytest.raises(ValueError, match='covariance'):
        sol.pixel_to_world_with_errors(1, 2)
    with pytest.raises(ValueError, match='overlaps'):
        s.solve_field(xy[:80], SHAPE, initial_wcs=w, validation_xy=xy[79:])
    checked = s.solve_field(xy[:80], SHAPE, initial_wcs=w, validation_xy=xy[80:])
    assert (checked.validated and checked.validation_score > 3 and checked.rejection_reason is None)
    np.testing.assert_array_equal(sol.frames[0].wcs.all_pix2world(xy, 0), checked.frames[0].wcs.all_pix2world(xy, 0))
    assert validate_wcs(w, xy + 2000, SHAPE, ref).reason == 'insufficient_matches'
    assert validate_wcs(w, xy[:0], SHAPE, ref).reason == 'insufficient_matches'
    assert validate_wcs(w, np.repeat(xy[:1], 10, axis=0), SHAPE, ref).n_matches == 1
    assert validate_wcs(w, xy + 2, SHAPE, ref).reason == 'large_residual'
    line = np.column_stack([np.arange(10) * 90, np.ones(10)])
    assert (validate_wcs(w, line, SHAPE, PreparedCatalog(*w.all_pix2world(line, 0).T)).reason == 'poor_coverage')
    assert (validate_wcs(w, xy, SHAPE, ref, min_score=1e6).reason == 'chance_coincidences')


@pytest.mark.parametrize('output', ['sip', 'tpv'])
@pytest.mark.parametrize('mode', ['independent', 'shared'])
def test_uncertainty(field, output, mode):
    xy, w, ref = field

    def run(cat):
        return LogPolarSolver(reference=cat, distortion_mode=mode, match_coarse=False, output_wcs=output,
                              estimate_uncertainty=True).solve_field(xy, SHAPE, initial_wcs=w)

    sol = run(ref)
    ra, dec, c = sol.pixel_to_world_with_errors([511, 0], 511)
    assert np.linalg.eigvalsh(c).min() > 0 and c[1].trace() > c[0].trace()
    _, _, d = sol.pixel_to_world_with_errors(511, 511, 0.1, 0.2)
    np.testing.assert_allclose(d - c[0], np.diag([0.05**2, 0.1**2]), atol=1e-7)
    big = run(PreparedCatalog(ref.ra, ref.dec, pos_err_arcsec=np.full(len(xy), 0.2)))
    assert (big.pixel_to_world_with_errors(511, 511)[2].trace() > d.trace() * 0.001 + c[0].trace())
    with pytest.raises(ValueError):
        sol.pixel_to_world_with_errors(1, 2, -1, 0)


@pytest.mark.parametrize('degree', [1, 2])
def test_auto_order(field, degree):
    xy, w, ref = field
    sky = xy + (degree - 1) * ((xy - 512) / 420)**2
    s = LogPolarSolver(reference=PreparedCatalog(*w.all_pix2world(sky, 0).T), match_coarse=False, auto_order=True,
                       distort_order=3)
    sol = s.solve_field(xy[:80], SHAPE, initial_wcs=w, validation_xy=xy[80:])
    assert sol.validated and sol.distort_order == degree and s.distort_order == 3


@pytest.mark.parametrize('mode', ['independent', 'shared'])
def test_overlap(field, mode):
    xy, w, ref = field
    s = LogPolarSolver(reference=PreparedCatalog(ref.ra[:60], ref.dec[:60]), validation_reference=ref,
                       distortion_mode=mode, estimate_uncertainty=True, auto_order=True)
    frames = [
        LogPolarFrameInput(xy[:80], SHAPE, initial_wcs=w, validation_xy=xy[80:]),
        LogPolarFrameInput(xy[60:64] - 12, SHAPE, validation_xy=xy[80:] - 12)]
    pairs = np.c_[np.arange(4), np.arange(60, 64)]
    sol = s.solve_overlaps(frames, pairs={1: pairs})
    f = sol.frames[1]
    assert (sol.validated and f.n_external == 0 and f.n_internal == 4 and f.seed_frame == 0)
    assert f.parameter_covariance is not None and sol.distort_order == 1
    assert frames[1].initial_wcs is None and frames[1].fit_external
    with pytest.raises(ValueError, match='repeated'):
        s.solve_overlaps(frames, pairs={1: pairs[[0, 0, 2]]})
    with pytest.raises(ValueError, match='Anchor'):
        s.solve_overlaps(frames, anchor=1)
    frames[1].xy = xy[:80] - 12
    assert s.solve_overlaps(frames, anchor_only=False).frames[1].n_external == 60


def test_background_calibration():
    p = local_magnitude_pdf([0, 0, 0], [0] * 3, [0.5, 2, np.nan], control_ra=[0, 0, 2], control_dec=[0] * 3,
                            control_mag=[0.5, 0.5, 2], edges=[0, 1, 3])
    assert p[0] > p[1] and p[0] + 2 * p[1] == pytest.approx(1) and np.isnan(p[2])
    model = MatchCalibration.fit([0, 0.3, 0.6, 1], [0, 1, 0, 1])
    np.testing.assert_allclose(model.predict([0, 0.45, 1, np.nan]), [0, 0.5, 1, np.nan])
    with pytest.raises(ValueError):
        MatchCalibration.fit([1], [2])


def test_mixture():

    def run(**options):
        return identify_catalog_sources([1, 2], [0, 0], [1, 2], [0, 0], obs_mag=[11, 11], ref_mag=[10, 10],
                                        obs_mag_err=[0.02] * 2, ref_mag_err=[0.02] * 2, zero_point=0,
                                        background_density_arcsec2=0.001, background_mag_width=6, **options).ref_indices.tolist()

    assert run() == [-1, -1]
    assert run(variability_fraction=[1, 0]) == [0, -1]
    assert run(ref_color=[1, 0], color_term=1, ref_systematic_error=0.02) == [0, -1]
    with pytest.raises(ValueError):
        run(variability_fraction=-1)
    with pytest.raises(ValueError):
        run(color_term=1)


@pytest.mark.parametrize('options, message', [
    ({'edges': [10, 10]}, 'increasing'), ({'radius_arcsec': 648001}, 'radius'),
    ({'control_mag': []}, 'equal-length'), ({'control_mag': [20]}, 'cover'),
    ({'control_mag': [np.nan]}, 'finite background')])
def test_invalid_background_controls(options, message):
    args = dict(control_ra=[0], control_dec=[0], control_mag=[11], edges=[10, 12])
    with pytest.raises(ValueError, match=message):
        local_magnitude_pdf([0], [0], [11], **(args | options))


def test_calibration_rejects_invalid_probability():
    calibration = MatchCalibration.fit([0.1, 0.9], [False, True])
    with pytest.raises(ValueError, match='probability'):
        calibration.predict([1.01])


@pytest.mark.parametrize('kwargs, reason', [
    ({'ref_ra_deg': [0]}, 'both'), ({'ref_ra_deg': [0], 'ref_dec_deg': [0], 'catalog': 'x'}, 'either'),
    ({'distortion_mode': 'bad'}, 'distortion_mode'), ({'output_wcs': 'bad'}, 'output_wcs'),
    ({'distort_order': 0}, 'distort_order'), ({'distort_order': 5, 'output_wcs': 'tpv'}, 'through 4'),
    ({'ref_ra_deg': [[0]], 'ref_dec_deg': [0]}, '1D'), ({'ref_ra_deg': [0], 'ref_dec_deg': [91]}, 'declination'),
    ({'ref_ra_deg': [0], 'ref_dec_deg': [0], 'ref_mag_err': [-1]}, 'negative')])
def test_invalid_solver_configuration(kwargs, reason):
    with pytest.raises(ValueError, match=reason):
        LogPolarSolver(**kwargs)


def test_catalog_validation_and_eviction(field):
    xy, w, ref = field
    for name in ('reference', 'validation_reference'):
        with pytest.raises(TypeError, match='PreparedCatalog'):
            LogPolarSolver(**{name: xy})
    with pytest.raises(TypeError, match='PreparedCatalog'):
        validate_wcs(w, xy, SHAPE, xy)
    with pytest.raises(ValueError, match='radius'):
        validate_wcs(w, xy, SHAPE, ref, radius_arcsec=70000)
    with pytest.raises(ValueError, match='radius'):
        ref.density(0., 0., radius_arcsec=0)
    with pytest.raises(ValueError, match='nonempty'):
        PreparedCatalog([], [])
    with pytest.raises(ValueError, match='Negative'):
        PreparedCatalog([0], [0], mag_err=[-1])
    # Two 8-byte products cannot reside in the same 8-byte cache.
    catalog = PreparedCatalog([0], [0], cache_bytes=8)
    catalog._reuse(('a',), lambda: np.ones(1))
    catalog._reuse(('b',), lambda: np.zeros(1))
    assert catalog.cache_size == 8
    assert catalog._reuse(('a',), lambda: np.full(1, 2))[0] == 2


def test_bad_projections(field, monkeypatch):
    from astropy.wcs import Sip

    xy, w, ref = field
    solution = LogPolarSolver(reference=ref, estimate_uncertainty=True).solve_field(xy, SHAPE, initial_wcs=w)
    # Even perfect matches cannot validate a plate that folds at a corner.
    a = np.zeros((3, 3))
    a[2, 0] = .001
    w.sip = Sip(a, np.zeros_like(a), None, None, w.wcs.crpix)
    folded = PreparedCatalog(*w.all_pix2world(xy, 0).T)
    assert validate_wcs(w, xy, SHAPE, folded).reason == 'unstable_geometry'

    def invalid(self, pts, origin):
        return np.full_like(pts, np.nan)

    monkeypatch.setattr(type(w), 'all_pix2world', invalid)
    assert validate_wcs(w, xy, SHAPE, ref).reason == 'nonfinite_projection'
    with pytest.raises(ValueError, match='projection'):
        solution.pixel_to_world_with_errors(1., 2.)


def test_checked_frame_variants(field):
    xy, w, ref = field
    errors = np.full(len(xy), .1)
    solver = LogPolarSolver(ref_ra_deg=ref.ra, ref_dec_deg=ref.dec, ref_pos_err_arcsec=errors)
    frame = LogPolarFrameInput(xy, SHAPE, initial_wcs=w, pos_err_px=errors, mag_err=errors)
    assert solver.solve_field(frame).calibrated
    assert solver.check_wcs([frame]).calibrated
    bare = LogPolarFrameInput(xy, SHAPE)
    assert solver.check_wcs(bare, wcs=w).calibrated
    for data in (bare, [bare], xy):
        with pytest.raises(ValueError, match='check_wcs'):
            solver.check_wcs(data)
    with pytest.raises(ValueError, match='initial_wcs'):
        solver.solve_field(bare)
    with pytest.raises(ValueError, match='image_shape'):
        solver.solve_field(xy)
    with pytest.raises(ValueError, match='at least one'):
        solver.solve_field([])
    with pytest.raises(ValueError, match='once'):
        solver.solve_field([frame, frame], validation_xy=xy)
    with pytest.raises(RuntimeError, match='No reference'):
        LogPolarSolver().solve_field(frame)
    with pytest.raises(ValueError, match='negative'):
        solver.solve_field(xy, SHAPE, initial_wcs=w, mag_err=-errors)


@pytest.mark.parametrize('band', ['V', ['V']])
def test_regional_limiting_magnitude(field, band):
    from astropop.catalogs import SourcesCatalog

    xy, w, ref = field
    catalog = SourcesCatalog(ra=ref.ra, dec=ref.dec, unit='deg', ids=np.arange(len(xy)).astype(str),
                             mag={'V': np.linspace(10, 20, len(xy))})
    sol = LogPolarSolver(catalog=catalog, band=band).solve_field(xy, SHAPE, initial_wcs=w, max_mag=15)
    assert sol.n_external_matches == len(xy) // 2


def test_disjoint_frames_and_opposite_hemispheres(field, monkeypatch):
    xy, w, ref = field
    frames = [LogPolarFrameInput(stars, SHAPE, initial_wcs=w) for stars in (xy[:55], xy[55:])]
    solver = LogPolarSolver(reference=ref, match_coarse=False)
    solution = solver.solve_field(frames)
    assert solution.n_internal_pairs == 0 and solution.n_external_matches == len(xy)
    opposite = TemplateWCSSolver.wcs_from_hint((179.99, 30), SHAPE, .5)
    frames[1].initial_wcs = opposite
    with pytest.raises(ValueError, match='hemisphere'):
        solver._infer_catalog_cone(frames)
    frames[0].fit_external = False
    with pytest.raises(ValueError, match='hemisphere'):
        solver.solve_field(frames)
    monkeypatch.setattr(w, 'all_pix2world', lambda x, y, origin: (x * np.nan, y * np.nan))
    with pytest.raises(RuntimeError, match='search cone'):
        solver._infer_catalog_cone(frames[:1])


def test_reject_unsupported_anchor(field, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    xy, w, ref = field
    frames = [LogPolarFrameInput(xy, SHAPE, initial_wcs=w), LogPolarFrameInput(xy + 2, SHAPE)]
    solver = LogPolarSolver(reference=ref, allow_reflection=False)
    ids = np.arange(len(xy))
    links = np.column_stack((ids, ids))
    with pytest.raises(ValueError, match='positive'):
        LogPolarSolver(internal_weight=0).solve_overlaps(frames)
    with pytest.raises(ValueError, match='valid anchor'):
        solver.solve_overlaps(frames[:1])
    with pytest.raises(ValueError, match='Unexpected'):
        solver.solve_overlaps(frames, pairs={0: links})
    with pytest.raises(ValueError, match='integer'):
        solver.solve_overlaps(frames, pairs={1: links.astype(float)})
    with pytest.raises(ValueError, match='external fitting'):
        solver.solve_overlaps([replace(frames[0], fit_external=False), frames[1]], pairs={1: links})
    for pos, reason in [(xy * [1, 0], 'Collinear'), (xy * [-1, 1], 'parity'), (xy * [1, 1.1], 'disagree')]:
        with pytest.raises(ValueError, match=reason):
            solver.solve_overlaps([frames[0], replace(frames[1], xy=pos)], pairs={1: links})
    poor = SimpleNamespace(matched_src_idx=ids, matched_dst_idx=ids, rms_px=2.)
    monkeypatch.setattr(LogPolarMatcher, 'match', lambda *args: poor)
    with pytest.raises(ValueError, match='Unreliable'):
        solver.solve_overlaps(frames)

    # A large pointing error leaves the anchor without reference stars.
    distant = PreparedCatalog(ref.ra + 10, ref.dec)
    with pytest.raises(RuntimeError, match='external anchor'):
        LogPolarSolver(reference=distant).solve_overlaps(frames, pairs={1: links})
    with pytest.raises(RuntimeError, match='Insufficient overlap'):
        solver.solve_overlaps([frames[0], replace(frames[1], xy=xy[:3])], pairs={1: links[:3]})


def test_no_valid_orientation_or_coarse_seed(field):
    xy, w, ref = field
    matcher = LogPolarMatcher()
    with pytest.raises(ValueError, match='Not enough'):
        matcher.match(xy[:3], xy)
    with pytest.raises(RuntimeError, match='histogram'):
        matcher.match(xy * 0, xy)
    # A displaced pointing has no local catalog stars.
    failed = LogPolarSolver(reference=PreparedCatalog(ref.ra + 10, ref.dec)).solve_field(xy, SHAPE, initial_wcs=w)
    assert not failed.calibrated and failed.frames[0].rejection_reason
    good = LogPolarSolver(reference=ref).solve_field(xy[:80], SHAPE, initial_wcs=w, validation_xy=xy[80:])
    assert good.frames[0].rejection_reason is None


def test_adaptive_peak_verification(field):
    from astropop.astrometry.core.profiling import PerformanceProfile

    xy, _, _ = field
    with PerformanceProfile() as profile:
        result = LogPolarMatcher(adaptive_search=True, top_peaks=1).match(xy, xy + 3.)
    assert result.n_matched == len(xy)
    assert profile.report()['counters']['logpolar.adaptive_stops'] == 1


def test_coarse_shift_outside_scale_bounds(field):
    xy, w, ref = field
    stages = []
    solver = LogPolarSolver(reference=ref, scale_bounds=(1.5, 2.), diagnostics=stages.append)
    solver.solve_field(xy + 50, SHAPE, initial_wcs=w)
    # The translation fits well but has unit scale. Keep the seed at this
    # stage, independently of any later refinement of the WCS.
    trial = next(event for event in stages if event['stage'] == 'translation')
    assert trial['count'] > stages[0]['count']
    coarse = next(event for event in stages if event['stage'] in ('coarse', 'no_consensus'))
    np.testing.assert_allclose(coarse['matrix'], stages[0]['matrix'])
    np.testing.assert_allclose(coarse['center'], stages[0]['center'])
