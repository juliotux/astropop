# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Coordinate mappings and robust fits for stellar registration."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from astropy.wcs import Sip
from numpy.typing import NDArray
from skimage.transform import AffineTransform, SimilarityTransform

from ...astrometry.core.geometry import fit_transform
from ...astrometry.core.least_squares import checked_lstsq
from ...astrometry.core.polynomial import design_matrix, monomial_exponents
from ...astrometry.core.statistics import radial_clip_scale

Family = Literal['auto', 'translation', 'euclidean', 'similarity', 'affine', 'polynomial']
Mapping = Callable[[NDArray], NDArray]


class PixelMap:
    """Invertible pixel map with local shift and angle at detector center.

    Call the map on an array of (x, y) pairs. Registration maps take
    reference positions to moving-image positions. The attributes
    ``translation`` and ``rotation`` describe the displacement in pixels
    and the local angle in radians at the center.

    Parameters
    ----------
    forward
        Map input coordinates to their corresponding output positions.
    inverse
        Recover input coordinates from the output positions.
    center
        Zero-based (x, y) position at which to report shift and angle.
    """

    def __init__(self, forward: Mapping, inverse: Mapping, center: NDArray) -> None:
        self.forward = forward
        self._inverse = inverse
        self.center = center
        self.steps: tuple[Transform, ...] = ()
        origin, along_x = forward(np.array([center, center + [1e-3, 0]]))
        self.translation = origin - center
        self.rotation = float(np.arctan2(*(along_x - origin)[::-1]))
        if not np.isfinite(self.translation).all() or not np.isfinite(self.rotation):
            raise ValueError('Nonfinite registration map.')

    def inverse(self, xy: NDArray) -> NDArray:
        """Return the input positions corresponding to the supplied points."""
        return self._inverse(np.atleast_2d(xy))

    def __call__(self, xy: NDArray) -> NDArray:
        return self.forward(np.atleast_2d(xy))


Transform = AffineTransform | SimilarityTransform | PixelMap


def compose(first: Transform, second: Transform) -> Transform:
    """Follow reference-to-anchor with anchor-to-moving, in that order."""
    if isinstance(first, PixelMap):
        center = first.center
        steps = (first.steps or (first,)) + (second,)
    elif isinstance(second, PixelMap):
        center = second.center
        steps = (first, second)
    else:
        return AffineTransform(matrix=second.params @ first.params)

    # Iterate instead of nesting calls to handle long nonlinear sequences.
    def forward(xy: NDArray) -> NDArray:
        for step in steps:
            xy = step(xy)
        return xy

    def inverse(xy: NDArray) -> NDArray:
        for step in reversed(steps):
            xy = step.inverse(xy)
        return xy

    result = PixelMap(forward, inverse, center)
    result.steps = steps
    return result


def _invert(mapping: Mapping, target: NDArray, linear: AffineTransform) -> NDArray:
    """Iterate small nonlinear corrections around the linear inverse."""
    inverse = AffineTransform(matrix=np.linalg.inv(linear.params))
    xy = inverse(target)
    for _ in range(20):
        delta = target - mapping(xy)
        if np.max(np.abs(delta), initial=0) < 1e-6:
            return xy
        xy += delta @ inverse.params[:2, :2].T
    raise RuntimeError('Nonlinear registration inverse did not converge.')


def sip_map(sip: Sip, center: NDArray) -> PixelMap:
    """Convert zero-based detector pixels to corrected pixel coordinates."""
    def correct(xy: NDArray) -> NDArray:
        # Astropy's SIP offsets are relative to the FITS reference pixel.
        return sip.pix2foc(np.ascontiguousarray(xy, dtype=float), 0) + sip.crpix

    # AP/BP are optional approximate inverses. Use the forward solution even
    # when the calibration has no inverse coefficients.
    return PixelMap(correct, lambda xy: _invert(correct, xy, AffineTransform()), center)


def calibrated(model: Transform, correction: PixelMap) -> PixelMap:
    """Return to detector pixels after fitting in the corrected plane."""
    def forward(xy: NDArray) -> NDArray:
        return correction.inverse(model(correction(xy)))

    def inverse(xy: NDArray) -> NDArray:
        return correction.inverse(model.inverse(correction(xy)))

    return PixelMap(forward, inverse, correction.center)


def polynomial_map(coeff: NDArray, center: NDArray, order: int) -> PixelMap:
    """Evaluate normalized polynomial offsets without a full Vandermonde."""
    scale = center + 0.5
    powers = monomial_exponents(order)
    matrix = np.eye(3)
    matrix[:2, :2] += coeff[1:3].T / scale
    matrix[:2, 2] = coeff[0] - (coeff[1:3].T / scale) @ center
    linear = AffineTransform(matrix=matrix)
    if np.linalg.det(matrix) <= 0:
        raise ValueError('Singular or reflected polynomial registration.')

    def forward(xy: NDArray) -> NDArray:
        u, v = ((xy - center) / scale).T
        result = xy + coeff[0]
        for (p, q), weights in zip(powers[1:], coeff[1:]):
            term = u**p * v**q
            result[:, 0] += weights[0] * term
            result[:, 1] += weights[1] * term
        return result

    return PixelMap(forward, lambda xy: _invert(forward, xy, linear), center)


def fit_model(src: NDArray, dst: NDArray, family: Family, center: NDArray, order: int) -> Transform:
    """Fit one motion model to previously associated centroids."""
    if family == 'polynomial':
        uv = (src - center) / (center + 0.5)
        design = design_matrix(uv[:, 0], uv[:, 1], monomial_exponents(order))
        return polynomial_map(checked_lstsq(design, dst - src), center, order)
    if family == 'euclidean':
        model = fit_transform(src, dst, 'similarity')
        rotation = model.matrix[:2, :2] / model.scale
        offset = dst.mean(axis=0) - rotation @ src.mean(axis=0)
        return SimilarityTransform(rotation=np.arctan2(*rotation[:, 0][::-1]), translation=offset)
    matrix = fit_transform(src, dst, family).matrix
    if family == 'similarity':
        return SimilarityTransform(matrix=matrix)
    return AffineTransform(matrix=matrix)


def robust_fit(src: NDArray, dst: NDArray, family: Family, center: NDArray, order: int,
               minimum: int) -> tuple[Transform, NDArray]:
    """Clip radial residuals, requiring support after each rejection."""
    inliers = np.ones(len(src), dtype=bool)
    if family == 'polynomial':
        minimum = max(minimum, len(monomial_exponents(order)) + 1)
    if family == 'translation':
        offsets = dst - src
        inliers = np.linalg.norm(offsets - np.median(offsets, axis=0), axis=1) < 1
    iteration = 0
    while True:
        if inliers.sum() < minimum:
            raise RuntimeError(f'Need at least {minimum} consistent source offsets for {family}.')
        model = fit_model(src[inliers], dst[inliers], family, center, order)
        if family == 'translation' or iteration == 4:
            return model, inliers
        residuals = np.linalg.norm(model(src[inliers]) - dst[inliers], axis=1)
        keep = residuals <= 3 * radial_clip_scale(residuals, floor=0.05)
        if keep.all():
            return model, inliers
        inliers[inliers] = keep
        iteration += 1


def _validation_error(src: NDArray, dst: NDArray, family: Family, center: NDArray, order: int) -> float:
    """Score displacements on spatially interleaved held-out stars."""
    folds = np.empty(len(src), dtype=int)
    folds[np.lexsort((src[:, 1], src[:, 0]))] = np.arange(len(src)) % min(5, len(src))
    errors = np.empty(len(src))
    for i in np.unique(folds):
        test = folds == i
        # A single misidentified star in the training fold can distort a
        # polynomial across the detector. Use the same clipping as the fit.
        if family == 'translation':
            model = fit_model(src[~test], dst[~test], family, center, order)
        else:
            model, _ = robust_fit(src[~test], dst[~test], family, center, order, 3)
        errors[test] = np.linalg.norm(model(src[test]) - dst[test], axis=1)
    # Limit the influence of individual mismatches shared by all fits.
    return float(np.percentile(errors, 75))


def select_model(src: NDArray, dst: NDArray, center: NDArray, order: int) -> tuple[Family, int]:
    """Prefer simpler models unless validation improves by at least 10%."""
    candidates: list[tuple[Family, int, int]] = [
        ('translation', 0, 3), ('euclidean', 0, 4), ('similarity', 0, 5), ('affine', 0, 6)]
    for degree in range(2, order + 1):
        candidates.append(('polynomial', degree, 2 * len(monomial_exponents(degree))))
    best: tuple[Family, int] = ('translation', 0)
    score = np.inf
    for family, degree, required in candidates:
        if len(src) < required:
            break
        try:
            error = _validation_error(src, dst, family, center, degree)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        if error < 0.9 * score - 1e-6:
            best = (family, degree)
            score = error
    return best
