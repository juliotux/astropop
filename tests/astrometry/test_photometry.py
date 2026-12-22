"""Statistical validation for independent field-standard photometry."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from astropop.astrometry.photometry import fit_photometry, fit_zero_point, instrumental_magnitude


def field(seed=31, n=100, scatter=0.02):
    rng = np.random.default_rng(seed)
    truth = rng.uniform(-9, -4, n)
    ie = rng.uniform(0.005, 0.035, n)
    re = rng.uniform(0.005, 0.025, n)
    inst = truth + rng.normal(size=n) * ie
    ref = truth + 23 + rng.normal(size=n) * np.hypot(re, scatter)
    return inst, ref, ie, re


def test_weighted_fit_recovers_known_heteroscedastic_solution():
    inst, ref, ie, re = field(scatter=0)
    result = fit_zero_point(inst, ref, ie, re, method='weighted', fit_scatter=False, bootstrap_samples=0)
    w = 1 / (ie**2 + re**2)
    assert_allclose(result.zero_point, w @ (ref - inst) / w.sum())
    assert_allclose(result.zero_point_error, 1 / np.sqrt(w.sum()))
    assert result.n_standards == len(inst)
    assert result.intrinsic_scatter == 0


def test_robust_rejection_excess_scatter_and_missing_rows():
    inst, ref, ie, re = field(n=150, scatter=0.05)
    ref[:12] += np.linspace(0.7, 1.5, 12)
    ref[-1] = np.nan
    result = fit_zero_point(inst, ref, ie, re, bootstrap_samples=0)
    assert not result.inlier_mask[:12].any()
    assert not result.inlier_mask[-1]
    assert np.isnan(result.residuals[-1])
    assert abs(result.zero_point - 23) < 3 * result.zero_point_error
    assert 0.035 < result.intrinsic_scatter < 0.07
    assert 0.8 < result.reduced_chi2 < 1.3
    # A target's predictive scatter must not be divided by sqrt(Nstandards).
    target = result.apply([0.0], [0.01])
    assert target.error[0] > 0.035
    assert result.zero_point_error < 0.01


def test_linear_color_and_field_terms_with_covariance():
    rng = np.random.default_rng(42)
    n = 200
    x = rng.uniform(-1, 1, (n, 3))
    slope = np.array([0.2, 0.04, -0.08])
    inst = rng.uniform(-10, -5, n)
    ref = inst + 24 + x @ slope + rng.normal(0, 0.01, n)
    result = fit_photometry(inst, ref, np.full(n, 0.008), np.full(n, 0.006), predictors=x,
                            predictor_names=['color', 'x', 'y'], fit_scatter=False, bootstrap_samples=0)
    assert_allclose(result.coefficients[1:], slope, atol=0.004)
    assert_allclose(result.zero_point, 24 + result.pivot @ slope, atol=0.003)
    target = result.apply([-6.0], [0.03], predictors=[[0.0, 0.1, -0.2]],
                          predictor_cov=np.array([np.diag([0.04, 0.01, 0.01])]))
    assert abs(target.magnitude[0] - (18 + 0.1 * 0.04 + 0.2 * 0.08)) < 0.004
    assert target.error[0] > 0.04
    with pytest.warns(UserWarning, match='extrapolate'):
        result.apply([0.0], [0.01], predictors=[[3.0, 0.0, 0.0]])


def test_measurement_color_covariance_can_reduce_error():
    x = np.linspace(-1, 1, 30)
    result = fit_photometry(x * 0, 22 + 0.5 * x, np.full(30, 0.01), np.full(30, 0.01), predictors=x, fit_scatter=False,
                            bootstrap_samples=0)
    prediction = result.apply([0.0], [0.1], predictors=[0.0], predictor_cov=[[[0.04]]],
                              magnitude_predictor_cov=[[-0.01]])
    assert_allclose(prediction.measurement_predictor_covariance, [-0.01], atol=1e-12)
    assert_allclose(prediction.error**2, 0.01 + 0.01 - 0.01 + result.covariance[0, 0])
    with pytest.raises(ValueError, match='positive semidefinite'):
        result.apply([0.0], [0.1], predictors=[0.0], predictor_cov=[[[0.04]]], magnitude_predictor_cov=[[0.1]])


def test_shared_floor_does_not_average_away():
    data = field(n=400, scatter=0)
    result = fit_zero_point(*data, systematic_error=0.03, bootstrap_samples=0)
    assert result.zero_point_error < 0.003
    targets = result.apply(np.zeros(100), np.full(100, 0.01))
    cov = result.calibration_covariance(n_targets=100)
    assert_allclose(cov[0, 1], result.zero_point_error**2 + 0.03**2)
    assert np.sqrt(cov.sum() / 100**2) >= 0.03
    assert np.all(targets.error >= 0.03)


def test_bootstrap_refits_selection_and_never_reduces_covariance():
    data = field(n=45)
    analytic = fit_zero_point(*data, bootstrap_samples=0)
    first = fit_zero_point(*data, bootstrap_samples=30, random_state=5)
    second = fit_zero_point(*data, bootstrap_samples=30, random_state=5)
    assert first.n_bootstrap == 30
    assert_allclose(first.covariance, second.covariance)
    assert first.zero_point_error >= analytic.zero_point_error - 1e-12
    assert first.bootstrap_covariance.shape == (1, 1)


def test_flux_space_keeps_negative_measurements_and_exposure_convention():
    n = 30
    result = fit_zero_point(np.zeros(n), np.full(n, 25.0), np.full(n, 0.01), np.full(n, 0.01), fit_scatter=False,
                            bootstrap_samples=0)
    pred = result.apply_flux([1000.0, -20.0, 0.0, 2.0], [10.0, 10.0, 10.0, 10.0], exposure_time=10)
    assert_allclose(pred.flux, np.array([1000.0, -20.0, 0.0, 2.0]) * 1e-11)
    assert pred.flux[1] < 0
    assert (pred.error > 0).all()
    assert pred.magnitude_valid.tolist() == [True, False, False, False]
    assert_allclose(pred.magnitude[0], 20.0)
    mag, err, usable = instrumental_magnitude([1000.0, -1.0, 0.0, 4.0, np.nan], [10.0] * 5, exposure_time=10)
    assert usable.tolist() == [True, False, False, False, False]
    assert_allclose(mag[0], -5.0)
    assert_allclose(err[0], 2.5 / np.log(10) * 0.01)


def test_uncertainty_coverage_for_held_out_targets():
    # Independent simulations, not residuals on stars that determined the fit.
    rng = np.random.default_rng(193)
    zp_pulls, target_pulls = [], []
    for _ in range(160):
        n = 45
        ie = rng.uniform(0.008, 0.04, n)
        re = rng.uniform(0.008, 0.03, n)
        inst = rng.normal(0, ie)
        ref = 23 + rng.normal(0, np.hypot(re, 0.04))
        result = fit_zero_point(inst, ref, ie, re, method='weighted', bootstrap_samples=0)
        zp_pulls.append((result.zero_point - 23) / result.zero_point_error)
        # Model scatter applies to a new, independently measured target too.
        target = rng.normal(0, np.hypot(0.03, 0.04))
        calibrated = result.apply([target], [0.03])
        target_pulls.append((calibrated.magnitude[0] - 23) / calibrated.error[0])
    assert 0.75 < np.std(zp_pulls) < 1.25
    assert 0.75 < np.std(target_pulls) < 1.25
    assert abs(np.mean(zp_pulls)) < 0.2
    assert np.mean(np.abs(target_pulls) < 1.96) >= 0.90


@pytest.mark.parametrize('kwargs', [
    dict(predictors=np.ones(20)),
    dict(predictors=np.column_stack([np.arange(20)] * 2)),
    dict(bootstrap_samples=3),
    dict(method='bogus'),
    dict(sample_mask=np.ones(20)),
    dict(min_stars=True)])
def test_invalid_or_unidentifiable_models_fail(kwargs):
    with pytest.raises((ValueError, TypeError)):
        fit_photometry(np.zeros(20), np.ones(20), np.full(20, 0.01), np.full(20, 0.01), **kwargs)


def test_insufficient_standards_and_masked_values():
    with pytest.raises(ValueError, match='at least'):
        fit_zero_point([1, 2], [23, 24], [0.01] * 2, [0.01] * 2)
    inst = np.ma.array(np.zeros(20), mask=np.arange(20) < 5)
    result = fit_zero_point(inst, np.full(20, 23.0), np.full(20, 0.01), np.full(20, 0.01), bootstrap_samples=0)
    assert result.n_standards == 15
    assert not result.inlier_mask[:5].any()


@pytest.mark.parametrize('scale', [1.0, 1e-4])
def test_restricted_scatter_equal_error_solution_across_precisions(scale):
    residual = np.linspace(-0.05, 0.05, 30) * scale
    error = np.full(30, 0.004 * scale)
    result = fit_zero_point(np.zeros(30), 23 + residual, error, error, method='weighted', bootstrap_samples=0)
    expected = np.sqrt(np.var(residual, ddof=1) - 2 * error[0]**2)
    assert_allclose(result.intrinsic_scatter, expected, rtol=1e-5)
    assert_allclose(result.zero_point_error, np.std(residual, ddof=1) / np.sqrt(30), rtol=1e-5)


def test_robust_bootstrap_uncertainty_coverage_with_contamination():
    rng = np.random.default_rng(202)
    zp_pulls, target_pulls = [], []
    for _ in range(40):
        n = 65
        ie = rng.uniform(0.01, 0.03, n)
        re = rng.uniform(0.01, 0.02, n)
        inst = rng.normal(0, ie)
        ref = 23 + rng.normal(0, np.hypot(re, 0.04))
        ref[:4] += [-1, 0.9, 1.2, -0.8]
        result = fit_zero_point(inst, ref, ie, re, bootstrap_samples=24, random_state=rng)
        zp_pulls.append((result.zero_point - 23) / result.zero_point_error)
        observed = rng.normal(0, np.hypot(0.02, 0.04), 25)
        predicted = result.apply(observed, np.full(25, 0.02))
        target_pulls.extend((predicted.magnitude - 23) / predicted.error)
    assert 0.65 < np.std(zp_pulls) < 1.35
    assert 0.8 < np.std(target_pulls) < 1.2
    assert np.mean(np.abs(target_pulls) < 1.96) > 0.90


def test_unknown_quality_flags_are_not_used_as_standards():
    quality = np.ma.array(np.ones(20, dtype=bool), mask=np.arange(20) < 5)
    result = fit_zero_point(np.zeros(20), np.full(20, 23.0), np.full(20, 0.01), np.full(20, 0.01), sample_mask=quality,
                            bootstrap_samples=0)
    assert result.n_standards == 15
    assert not result.inlier_mask[:5].any()


def test_bad_calibration_inputs():
    inst, ref, ie, re = field(n=8)
    fit = fit_zero_point(inst, ref, ie, re, bootstrap_samples=0, systematic_error=.5)
    with pytest.raises(ValueError, match='one-dimensional'):
        fit_photometry(inst[:, None], ref, ie, re)
    with pytest.raises(ValueError, match='shape'):
        fit_photometry(inst, ref[:-1], ie, re)
    with pytest.raises(ValueError, match='nonnegative'):
        fit_zero_point(inst, ref, -ie, re)
    with pytest.raises(ValueError, match='predictor terms'):
        fit_zero_point(inst, ref, ie, re, predictors=inst)
    with pytest.raises(ValueError, match='unique'):
        fit_photometry(inst, ref, ie, re, predictors=inst, predictor_names=[])
    with pytest.raises(ValueError, match='shape'):
        fit.apply(inst, ie, predictors=ref[:-1])
    with pytest.raises(ValueError, match='columns'):
        fit.apply(inst, ie, predictors=ref)
    for method in (fit.apply, fit.apply_flux, instrumental_magnitude):
        with pytest.raises(ValueError, match='one-dimensional'):
            method(inst[:, None], ie)
    with pytest.warns(UserWarning, match='Large calibration errors'):
        fit.apply_flux([100.], [1.])


def test_invalid_predictor_covariance():
    inst, ref, ie, re = field(n=8)
    predictors = np.column_stack((ie, re))
    fit = fit_photometry(inst, ref, ie, re, predictors=predictors, method='weighted', bootstrap_samples=0)
    options = dict(predictors=predictors[:1])
    for cov, reason in [([1], 'finite'), ([[[1, 1], [0, 1]]], 'symmetric'), ([[[1, 2], [2, 1]]], 'semidefinite')]:
        with pytest.raises(ValueError, match=reason):
            fit.apply([1], [.1], predictor_cov=cov, **options)
    with pytest.raises(ValueError, match='magnitude_predictor_cov'):
        fit.apply([1], [.1], magnitude_predictor_cov=[[1]], **options)


def test_insufficient_bootstrap_and_rejection():
    # Only one star constrains the slope. Resampling often loses it.
    inst = np.arange(8.)
    err = np.full(8, .01)
    with pytest.raises(RuntimeError, match='bootstrap'):
        fit_photometry(inst, inst + 10, err, err, predictors=inst == 0, method='weighted',
                       fit_scatter=False, bootstrap_samples=20)
    with pytest.raises(ValueError, match='survive'):
        fit_zero_point(inst, 2 * inst, err, err, sigma_clip=.01)
    with pytest.raises(RuntimeError, match='max_iter'):
        fit_zero_point(inst, 2 * inst, err, err, max_iter=1, fit_scatter=False)


@pytest.mark.parametrize('optimizer', ['least_squares', 'minimize_scalar'])
def test_unconverged_calibration(monkeypatch, optimizer):
    from scipy.optimize import OptimizeResult
    from astropop.astrometry.photometry import calibration

    monkeypatch.setattr(calibration, optimizer, lambda *a, **kw: OptimizeResult(success=False))
    with pytest.raises(RuntimeError, match='did not converge'):
        fit_zero_point(*field(n=8), bootstrap_samples=0)
