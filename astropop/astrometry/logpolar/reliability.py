"""Independent positional validation and descriptive in-sample checks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.wcs import WCS
from numpy.typing import ArrayLike

from ..core.geometry import arcsec_to_chord, radec_to_xyz
from ..core.kdtree import RadiusKDTree
from ..core.matching import unique_nearest
from ..core.validation import image_shape as check_shape
from ..core.validation import integer, points, positive_scalar
from .reference import PreparedCatalog, local_density


@dataclass(frozen=True)
class SkyValidation:
    """Sky check. Score is a chance-coincidence diagnostic in decimal orders."""

    passed: bool
    reason: str | None
    score: float
    n_matches: int
    expected: float
    rms_arcsec: float
    coverage: float


def _assess(wcs: WCS, xy: np.ndarray, shape: tuple[int, int], tree: RadiusKDTree, *, radius: float = 2.0,
            max_rms: float = 0.8, min_matches: int = 5, min_score: float = 3.0) -> SkyValidation:
    world = wcs.all_pix2world(xy, 0)
    valid = np.isfinite(world).all(axis=1)
    xyz = radec_to_xyz(*world[valid].T)
    rows, _, residual = unique_nearest(xyz, tree, arcsec_to_chord(radius))
    k = len(rows)
    sep = np.rad2deg(2 * np.arcsin(np.clip(residual / 2, 0, 1))) * 3600
    rms = float(np.sqrt(np.mean(sep**2))) if k else np.inf
    coverage = 0.0
    if k >= 3:
        normalized = xy[valid][rows] / np.asarray(shape[::-1])
        coverage = float(np.linalg.svd(normalized - normalized.mean(axis=0), compute_uv=False)[-1] / np.sqrt(k))
    # Local Poisson chance of a neighbour. A Chernoff bound on independent
    # Bernoulli coincidences avoids factorial overflow.
    density = (local_density(tree, xyz, max(30.0, 10 * radius)) if len(xyz) else np.empty(0))
    expected = float((-np.expm1(-np.pi * radius**2 * density)).sum())
    score = (float((k * np.log(k / max(expected, 1e-100)) - k + expected) / np.log(10)) if k > expected else 0.0)
    reason = None
    if not valid.all():
        reason = 'nonfinite_projection'
    elif k < min_matches:
        reason = 'insufficient_matches'
    elif rms > max_rms:
        reason = 'large_residual'
    elif coverage < 0.025:
        reason = 'poor_coverage'
    elif score < min_score:
        reason = 'chance_coincidences'
    else:
        # Reject local folding or a collapsed plate, regardless of parity.
        h, w = shape
        grid = np.array([[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0], [w / 2, h / 2]])

        def cart(p: int) -> np.ndarray:
            return radec_to_xyz(*wcs.all_pix2world(p, 0).T)

        v = cart(grid)
        areas = np.sum(v * np.cross(cart(grid + [1, 0]) - v, cart(grid + [0, 1]) - v), axis=1)
        if (not np.isfinite(areas).all() or np.any(areas * areas[-1] <= 0) or np.ptp(areas) > 0.5 * abs(areas[-1])):
            reason = 'unstable_geometry'
    return SkyValidation(reason is None, reason, score, k, expected, rms, coverage)


def validate_wcs(wcs: WCS, validation_xy: ArrayLike, image_shape: tuple[int, int], reference: PreparedCatalog, *,
                 radius_arcsec: float = 2.0, max_rms_arcsec: float = 0.8, min_matches: int = 5, min_score: float = 3.0) -> SkyValidation:
    """Check a celestial WCS on independent zero-based positions and a PreparedCatalog.

    The caller owns the train/check split. The score assumes independent
    positions and a locally uniform Poisson background. It is not a posterior.
    """
    check_shape(image_shape)
    if not isinstance(reference, PreparedCatalog):
        raise TypeError('reference must be a PreparedCatalog')
    radius = positive_scalar(radius_arcsec, 'radius_arcsec')
    if radius > 64800:
        raise ValueError('Density radius exceeds 180 degrees')
    return _assess(wcs, points(validation_xy), image_shape, reference._tree, radius=radius,
                   max_rms=positive_scalar(max_rms_arcsec, 'max_rms_arcsec'),
                   min_matches=integer(min_matches, 'min_matches',
                                       minimum=3), min_score=positive_scalar(min_score, 'min_score', allow_zero=True))
