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
