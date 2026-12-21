"""Field-standard photometric calibration with an explicit error budget.

The calibration model fits a linear offset and optional color terms.
Measurements are magnitudes in a single compatible passband. Convert between
AB and Vega before fitting.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares, minimize_scalar

from ..core.validation import float_array, integer, positive_scalar

__all__ = [
    'PhotometricCalibration', 'CalibratedMagnitudes', 'CalibratedFluxes', 'instrumental_magnitude', 'fit_photometry',
    'fit_zero_point']

_MAG_FACTOR = 2.5 / np.log(10.0)


def _vector(value: ArrayLike, n: int, name: str) -> np.ndarray:
    result = np.atleast_1d(float_array(value))
    if result.shape != (n,):
        raise ValueError(f'{name} must have shape ({n},).')
    return result


def _errors(value: ArrayLike, n: int, name: str) -> np.ndarray:
    result = _vector(value, n, name)
    if np.any(result[np.isfinite(result)] < 0) or np.any(np.isinf(result)):
        raise ValueError(f'{name} must contain nonnegative errors or NaN.')
    return result


def _predictors(value: ArrayLike, n: int, k: int | None = None) -> np.ndarray:
    if value is None:
        result = np.empty((n, 0))
    else:
        result = float_array(value)
        if result.ndim == 1:
            result = result[:, None]
        if result.ndim != 2 or len(result) != n:
            raise ValueError('predictors must have shape (N, K).')
    if k is not None and result.shape[1] != k:
        raise ValueError(f'This calibration requires {k} predictor columns.')
    return result


def _predictor_variance(value: ArrayLike, n: int, k: int | None, name: str = 'predictor_cov') -> np.ndarray:
    if value is None:
        return np.zeros((n, k, k))
    result = float_array(value)
    if result.shape != (n, k, k) or not np.all(np.isfinite(result)):
        raise ValueError(f'{name} must be a finite (N, K, K) covariance array.')
    if not np.allclose(result, result.swapaxes(1, 2), rtol=1e-10, atol=1e-14):
        raise ValueError(f'{name} must be symmetric.')
    if k and np.any(np.linalg.eigvalsh(result) < -1e-12):
        raise ValueError(f'{name} must be positive semidefinite.')
    return result


def instrumental_magnitude(flux: ArrayLike, flux_err: ArrayLike, *, exposure_time: float = 1.0,
                           min_snr: float = 5.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return instrumental Pogson magnitudes, errors and a usable-row mask.

    ``m = -2.5 log10(flux / exposure_time)``. The delta-method error is valid
    only for positive, sufficiently high-S/N fluxes. Rejected rows return NaN;
    negative/faint target fluxes should be retained in flux space with
    :meth:`PhotometricCalibration.apply_flux`. Exposure time is treated as exact.
    """
    f = np.atleast_1d(float_array(flux))
    if f.ndim != 1:
        raise ValueError('flux must be one-dimensional.')
    err = _errors(flux_err, len(f), 'flux_err')
    time = positive_scalar(exposure_time, 'exposure_time')
    snr = positive_scalar(min_snr, 'min_snr')
    valid = np.isfinite(f) & np.isfinite(err) & (f > 0) & (err > 0)
    valid &= np.divide(f, err, out=np.zeros_like(f), where=err > 0) >= snr
    mag = np.full(len(f), np.nan)
    mag_err = mag.copy()
    mag[valid] = -2.5 * np.log10(f[valid] / time)
    mag_err[valid] = _MAG_FACTOR * err[valid] / f[valid]
    return mag, mag_err, valid


@dataclass
class CalibratedMagnitudes:
    """Calibrated values and independent-target uncertainty components (mag).

    ``error`` includes the quadrature components plus the signed variance
    ``measurement_predictor_covariance`` (mag²). ``calibration_error`` is correlated
    between targets through the fitted coefficients; ``systematic_error`` is a
    common absolute scale uncertainty. ``scatter_error`` is predictive scatter,
    not the error of the fitted mean. ``extrapolated`` flags predictors outside
    the retained standards' range. Invalid measurements remain NaN.
    """

    magnitude: np.ndarray
    error: np.ndarray
    measurement_error: np.ndarray
    calibration_error: np.ndarray
    predictor_error: np.ndarray
    scatter_error: np.ndarray
    systematic_error: np.ndarray
    measurement_predictor_covariance: np.ndarray
    extrapolated: np.ndarray


@dataclass
class CalibratedFluxes:
    """Linear flux in units where zero magnitude is unit flux; negatives survive."""

    flux: np.ndarray
    error: np.ndarray
    magnitude: np.ndarray
    magnitude_error: np.ndarray
    magnitude_valid: np.ndarray


@dataclass
class PhotometricCalibration:
    """Additive zero point and optional linear predictor terms.

    ``m_ref = m_inst + coefficients[0] + (predictors-pivot) @ coefficients[1:]``.
    Covariance refers to this pivoted parameterization. It is conditional on the
    retained rows and estimated scatter, with an optional conservative bootstrap
    augmentation. All masks/diagnostics retain the input standard-star order.
    """

    coefficients: np.ndarray
    covariance: np.ndarray
    pivot: np.ndarray
    predictor_names: tuple[str, ...]
    predictor_min: np.ndarray
    predictor_max: np.ndarray
    inlier_mask: np.ndarray
    residuals: np.ndarray
    standardized_residuals: np.ndarray
    intrinsic_scatter: float
    chi2: float
    dof: int
    systematic_error: float
    method: str
    bootstrap_covariance: np.ndarray | None
    n_bootstrap: int

    @property
    def zero_point(self) -> float:
        """Magnitude offset at the predictor pivot."""
        return float(self.coefficients[0])

    @property
    def zero_point_error(self) -> float:
        """Statistical error of the fitted mean offset (excludes shared floor)."""
        return float(np.sqrt(self.covariance[0, 0]))

    @property
    def n_standards(self) -> int:
        return int(self.inlier_mask.sum())

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / self.dof

    def _design(self, predictors: ArrayLike | None, n: int) -> tuple[np.ndarray, np.ndarray]:
        values = _predictors(predictors, n, len(self.pivot))
        extrapolated = np.any((values < self.predictor_min) | (values > self.predictor_max), axis=1)
        return np.column_stack([np.ones(n), values - self.pivot]), extrapolated

    def apply(self, magnitude: ArrayLike, magnitude_err: ArrayLike, *, predictors: ArrayLike | None = None,
              predictor_cov: ArrayLike | None = None, magnitude_predictor_cov: ArrayLike | None = None,
              include_scatter: bool = True) -> CalibratedMagnitudes:
        """Calibrate independent targets with propagated statistical/systematic errors.

        Predictor errors may be correlated within each row; supply
        ``magnitude_predictor_cov`` (N,K) for Cov(target magnitude, predictors).
        Calibration-standard measurements reused as targets are *not* independent:
        use held-out standards or leave-one-out fits for validation.
        """
        mag = np.atleast_1d(float_array(magnitude))
        if mag.ndim != 1:
            raise ValueError('magnitude must be one-dimensional.')
        n = len(mag)
        err = _errors(magnitude_err, n, 'magnitude_err')
        design, extrapolated = self._design(predictors, n)
        pcov = _predictor_variance(predictor_cov, n, len(self.pivot))
        cross = (np.zeros(
            (n, len(self.pivot))) if magnitude_predictor_cov is None else float_array(magnitude_predictor_cov))
        if cross.shape != (n, len(self.pivot)) or not np.all(np.isfinite(cross)):
            raise ValueError('magnitude_predictor_cov must be finite (N,K).')
        # Validate the joint measurement covariance, not just its diagonal.
        joint = np.zeros((n, len(self.pivot) + 1, len(self.pivot) + 1))
        joint[:, 0, 0] = np.nan_to_num(err)**2
        joint[:, 1:, 1:] = pcov
        joint[:, 0, 1:] = joint[:, 1:, 0] = cross
        if np.any(np.linalg.eigvalsh(joint) < -1e-12):
            raise ValueError('Magnitude/predictor covariance is not positive semidefinite.')
        slopes = self.coefficients[1:]
        pred_var = np.einsum('i,nij,j->n', slopes, pcov, slopes)
        cross_var = 2 * cross @ slopes
        cal_var = np.einsum('ni,ij,nj->n', design, self.covariance, design)
        scatter = np.full(n, self.intrinsic_scatter if include_scatter else 0.0)
        systematic = np.full(n, self.systematic_error)
        total = err**2 + pred_var + cross_var + cal_var + scatter**2 + systematic**2
        calibrated = mag + design @ self.coefficients
        invalid = (~np.isfinite(mag) | ~np.isfinite(err) | ~np.all(np.isfinite(design), axis=1))
        calibrated[invalid] = np.nan
        total[invalid] = np.nan
        if np.any(extrapolated & ~invalid):
            warnings.warn("Photometric predictors extrapolate beyond the standards' range.", UserWarning, stacklevel=2)
        return CalibratedMagnitudes(calibrated, np.sqrt(np.maximum(total, 0.0)), err, np.sqrt(np.maximum(cal_var, 0.0)),
                                    np.sqrt(np.maximum(pred_var, 0.0)), scatter, systematic, cross_var, extrapolated)

    def calibration_covariance(self, predictors: ArrayLike | None = None, *,
                               n_targets: int | None = None) -> np.ndarray:
        """Full shared covariance D Cov(beta) D.T + systematic_floor**2.

        Excludes independent measurement/predictor noise and intrinsic scatter.
        For a pure zero-point model, specify ``n_targets`` (defaults to one).
        """
        n = (len(predictors) if predictors is not None else
             (1 if n_targets is None else integer(n_targets, 'n_targets')))
        design, _ = self._design(predictors, n)
        return design @ self.covariance @ design.T + self.systematic_error**2

    def apply_flux(self, flux: ArrayLike, flux_err: ArrayLike, *, exposure_time: float = 1.0,
                   predictors: ArrayLike | None = None, predictor_cov: ArrayLike | None = None,
                   include_scatter: bool = True, min_snr: float = 5.0) -> CalibratedFluxes:
        """Calibrate linear target fluxes, retaining low/negative-SNR measurements.

        Returns relative zero-magnitude flux, its error, and a magnitude only
        when the *total* S/N passes the threshold. Uses first-order propagation
        of the fitted magnitude correction; large correction errors are flagged.
        """
        f = np.atleast_1d(float_array(flux))
        if f.ndim != 1:
            raise ValueError('flux must be one-dimensional.')
        err = _errors(flux_err, len(f), 'flux_err')
        time = positive_scalar(exposure_time, 'exposure_time')
        correction = self.apply(np.zeros(len(f)), np.zeros(len(f)), predictors=predictors, predictor_cov=predictor_cov,
                                include_scatter=include_scatter)
        factor = 10.0**(-0.4 * correction.magnitude) / time
        calibrated = f * factor
        propagated = np.sqrt((err * factor)**2 + (calibrated * correction.error / _MAG_FACTOR)**2)
        if np.any(correction.error > 0.2):
            warnings.warn('Large calibration errors: flux delta-method propagation may be inaccurate.', UserWarning,
                          stacklevel=2)
        mag, mag_err, valid = instrumental_magnitude(calibrated, propagated, min_snr=min_snr)
        return CalibratedFluxes(calibrated, propagated, mag, mag_err, valid)


def _solve(design: np.ndarray, delta: np.ndarray, base_variance: np.ndarray,
           fit_scatter: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Profile restricted Gaussian likelihood over nonnegative extra variance."""
    n, p = design.shape

    def at_variance(extra: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        variance = base_variance + extra
        weighted = design / np.sqrt(variance)[:, None]
        u, singular, vt = np.linalg.svd(weighted, full_matrices=False)
        if len(singular) < p or singular[-1] <= singular[0] * 1e-10:
            raise ValueError('Photometric design is rank deficient or ill-conditioned.')
        coefficient = vt.T @ ((u.T @ (delta / np.sqrt(variance))) / singular)
        residual = delta - design @ coefficient
        covariance_factor = vt.T / singular
        covariance = covariance_factor @ covariance_factor.T
        # Restricted likelihood accounts for p parameters estimated from N rows.
        objective = 0.5 * (np.log(variance).sum() + 2 * np.log(singular).sum() + np.sum(residual**2 / variance))
        return objective, coefficient, covariance, variance

    extra = 0.0
    if fit_scatter:
        # Optimize a dimensionless variance: an absolute tolerance in mag²
        # otherwise suppresses real scatter in very precise measurements.
        variance_scale = max(float(np.var(delta)), float(np.max(base_variance)))
        fitted = minimize_scalar(lambda value: at_variance(value * variance_scale)[0], bounds=(0.0, 10.0),
                                 method='bounded', options={'xatol': 1e-10})
        if not fitted.success:
            raise RuntimeError('Intrinsic-scatter fit did not converge.')
        extra = (float(fitted.x) * variance_scale if fitted.fun < at_variance(0.0)[0] else 0.0)
    _, coefficient, covariance, variance = at_variance(extra)
    return coefficient, covariance, variance, np.sqrt(extra)


def _predictor_names(predictor_names: Sequence[str] | None, k: int) -> tuple[str, ...]:
    names = (tuple(f'x{i}' for i in range(k)) if predictor_names is None else tuple(predictor_names))
    if (len(names) != k or len(set(names)) != k or not all(isinstance(x, str) for x in names)):
        raise ValueError('predictor_names must contain K unique string labels.')
    return names


def _standard_mask(inst: np.ndarray, ref: np.ndarray, base: np.ndarray, values: np.ndarray,
                   sample_mask: ArrayLike | None, minimum: int) -> np.ndarray:
    valid = np.isfinite(inst) & np.isfinite(ref) & np.isfinite(base) & (base > 0)
    valid &= np.all(np.isfinite(values), axis=1)
    if sample_mask is not None:
        mask = np.ma.asarray(sample_mask)
        if mask.dtype != np.bool_ or mask.shape != (len(inst),):
            raise ValueError('sample_mask must be a boolean (N,) array.')
        valid &= np.asarray(mask.filled(False))
    if valid.sum() < minimum:
        raise ValueError(f'Need at least {minimum} usable photometric standards.')
    return valid


def _bootstrap_covariance(rows: np.ndarray, fit_rows: Callable[[np.ndarray], tuple], bootstrap: int,
                          random_state: int | None) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(random_state)
    draws = []
    for _ in range(bootstrap):
        sample = rng.choice(rows, size=len(rows), replace=True)
        try:
            draws.append(fit_rows(sample)[0])
        except (ValueError, RuntimeError):
            continue
    successful = len(draws)
    if successful < max(20, bootstrap // 2):
        raise RuntimeError('Too few full-rank bootstrap fits; calibration errors are unreliable.')
    bootstrap_cov = np.atleast_2d(np.cov(np.asarray(draws).T, ddof=1))
    return bootstrap_cov, successful


def fit_photometry(instrumental_mag: ArrayLike, reference_mag: ArrayLike, instrumental_err: ArrayLike,
                   reference_err: ArrayLike, *, predictors: ArrayLike | None = None,
                   predictor_names: Sequence[str] | None = None, sample_mask: ArrayLike | None = None,
                   method: str = 'robust', fit_scatter: bool = True, sigma_clip: float = 4.5, min_stars: int = 5,
                   max_iter: int = 10, systematic_error: float = 0.0, bootstrap_samples: int = 128,
                   random_state: int | None = 0) -> PhotometricCalibration:
    """Fit field standards with a zero point and optional exact linear predictors.

    Parameters
    ----------
    instrumental_mag, reference_mag
        Paired high-S/N magnitudes, in compatible passbands. The reference minus
        instrumental difference is fitted; the instrumental coefficient is fixed
        at one. Do not fit an arbitrary slope to hide detector nonlinearity.
    instrumental_err, reference_err
        Independent one-sigma errors in magnitudes. Missing rows are excluded;
        finite errors must be nonnegative and their combined variance positive.
    predictors
        Known covariates (e.g. catalog color, airmass, normalized x/y). They are
        centered at a pivot. This fit treats predictors as exact: noisy colors
        require a latent-variable fit and are not silently absorbed in weights.
    predictor_names
        Labels for the K slopes; defaults to x0, x1, ... .
    sample_mask
        Explicit quality selection, e.g. nonvariable, unsaturated point sources.
    method
        Robust initialization + studentized clipping, or retain all valid rows.
    fit_scatter
        Estimate additive per-star excess variance with restricted likelihood.
    sigma_clip
        Rejection threshold in studentized residual units. No scatter shrinking
        below the supplied measurement noise is performed.
    min_stars
        Require this many retained standards and at least K+3.
    max_iter
        Maximum clipping iterations; nonconvergence raises.
    systematic_error
        Common catalog/passband scale error, not reduced by sqrt(N).
    bootstrap_samples
        0 disables the bootstrap; otherwise at least 20 row-resampling fits.
        Conservative PSD augmentation prevents a noisy bootstrap from reducing
        the analytic covariance. The bootstrap refits clipping and scatter.
    random_state
        Reproducible bootstrap random source.

    Returns
    -------
    PhotometricCalibration
        Coefficients, covariance, scatter, retained-row mask and diagnostics.
        Quoted errors assume independent standards and a correct passband model.
    """
    inst = np.atleast_1d(float_array(instrumental_mag))
    if inst.ndim != 1:
        raise ValueError('instrumental_mag must be one-dimensional.')
    n = len(inst)
    ref = _vector(reference_mag, n, 'reference_mag')
    ie = _errors(instrumental_err, n, 'instrumental_err')
    re = _errors(reference_err, n, 'reference_err')
    values = _predictors(predictors, n)
    k = values.shape[1]
    names = _predictor_names(predictor_names, k)
    if method not in ('robust', 'weighted'):
        raise ValueError("method must be 'robust' or 'weighted'.")
    clip = positive_scalar(sigma_clip, 'sigma_clip')
    floor = positive_scalar(systematic_error, 'systematic_error', allow_zero=True)
    minimum = max(integer(min_stars, 'min_stars', minimum=3), k + 3)
    iterations = integer(max_iter, 'max_iter', minimum=1)
    bootstrap = integer(bootstrap_samples, 'bootstrap_samples')
    if 0 < bootstrap < 20:
        raise ValueError('bootstrap_samples must be zero or at least 20.')
    base = ie**2 + re**2
    valid = _standard_mask(inst, ref, base, values, sample_mask, minimum)
    pivot = np.median(values[valid], axis=0)
    scale = np.std(values[valid], axis=0)
    if np.any(scale <= 1e-12):
        raise ValueError('Predictors must vary: a constant term is degenerate with the zero point.')
    design = np.column_stack([np.ones(n), (values - pivot) / scale])
    delta = ref - inst

    def fit_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        x, y, variance = design[rows], delta[rows], base[rows]
        keep = np.ones(len(rows), dtype=bool)
        if method == 'robust':
            initial = np.zeros(k + 1)
            initial[0] = np.median(y)
            initial_fit = least_squares(lambda b: (y - x @ b) / np.sqrt(variance), initial, loss='soft_l1', f_scale=1.0,
                                        max_nfev=1000)
            if not initial_fit.success:
                raise RuntimeError('Robust photometric initialization did not converge.')
            res = y - x @ initial_fit.x
            robust_scale = 1.4826 * np.median(np.abs(res - np.median(res)))
            keep = np.abs(res - np.median(res)) <= clip * np.maximum(np.sqrt(variance), robust_scale)
        for _ in range(iterations):
            if keep.sum() < minimum:
                raise ValueError(f'Fewer than {minimum} standards survive photometric rejection.')
            coefficient, covariance, fitted_var, scatter = _solve(x[keep], y[keep], variance[keep], fit_scatter)
            if method == 'weighted':
                break
            residual = y - x @ coefficient
            leverage = np.einsum('ni,ij,nj->n', x, covariance, x) / (variance + scatter**2)
            standardized = np.abs(residual) / np.sqrt((variance + scatter**2) * np.maximum(1 - leverage, 0.05))
            new_keep = keep & (standardized <= clip)
            if np.array_equal(keep, new_keep):
                break
            keep = new_keep
        else:
            raise RuntimeError('Photometric rejection failed to converge within max_iter.')
        return coefficient, covariance, scatter, keep

    rows = np.flatnonzero(valid)
    coefficient, covariance, scatter, retained = fit_rows(rows)
    bootstrap_cov = None
    successful = 0
    if bootstrap:
        bootstrap_cov, successful = _bootstrap_covariance(rows, fit_rows, bootstrap, random_state)
        eigenvalues, eigenvectors = np.linalg.eigh(bootstrap_cov - covariance)
        covariance += (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T
    transform = np.diag(np.r_[1.0, 1 / scale])
    coefficient = transform @ coefficient
    covariance = transform @ covariance @ transform
    if bootstrap_cov is not None:
        bootstrap_cov = transform @ bootstrap_cov @ transform
    inliers = np.zeros(n, dtype=bool)
    inliers[rows[retained]] = True
    residuals = delta - (np.column_stack([np.ones(n), values - pivot]) @ coefficient)
    standardized = residuals / np.sqrt(base + scatter**2)
    residuals[~valid] = np.nan
    standardized[~valid] = np.nan
    chi2 = float(np.sum(standardized[inliers]**2))
    return PhotometricCalibration(coefficient, covariance, pivot, names, values[inliers].min(axis=0),
                                  values[inliers].max(axis=0), inliers, residuals, standardized, float(scatter), chi2,
                                  int(inliers.sum() - k - 1), floor, method, bootstrap_cov, successful)


def fit_zero_point(instrumental_mag: ArrayLike, reference_mag: ArrayLike, instrumental_err: ArrayLike,
                   reference_err: ArrayLike, **kwargs: Any) -> PhotometricCalibration:
    """Fit a constant photometric offset; see :func:`fit_photometry` for options."""
    if 'predictors' in kwargs or 'predictor_names' in kwargs:
        raise ValueError('Use fit_photometry for predictor terms.')
    return fit_photometry(instrumental_mag, reference_mag, instrumental_err, reference_err, **kwargs)
