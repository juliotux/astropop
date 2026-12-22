# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Quality measurements for a single registration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, KDTree, QhullError

from .transforms import Transform


@dataclass(frozen=True)
class RegistrationResult:
    """A reference-to-moving map and the evidence for that solution.

    Attributes
    ----------
    transform
        Sampling map in full detector pixels.
    family, order
        Fitted motion and polynomial degree, if applicable.
    matched_sources
        Reference and moving arrays of matched (x, y) detector positions,
        including any pairs rejected by clipping. Absent for a pixel-only
        estimate.
    inliers
        Boolean selection of the pairs used for the final solution.
    coverage
        Fraction of the reference detector inside the inlier convex hull.
    ambiguity
        Relative strength of a competing displacement. Larger values
        indicate stronger competition. This is not a probability.
    detection_threshold
        Successful stellar detection threshold in background RMS units.
    """

    transform: Transform
    family: str = 'translation'
    order: int | None = None
    matched_sources: tuple[NDArray, NDArray] | None = None
    inliers: NDArray | None = None
    coverage: float | None = None
    ambiguity: float | None = None
    detection_threshold: float | None = None

    @property
    def n_matches(self) -> int:
        """Number of associated detections before clipping."""
        return 0 if self.inliers is None else len(self.inliers)

    @property
    def n_inliers(self) -> int:
        """Number of retained detections."""
        return 0 if self.inliers is None else int(np.count_nonzero(self.inliers))

    @property
    def residuals(self) -> NDArray | None:
        """Moving positions minus predictions for all pairs, in pixels."""
        if self.matched_sources is None:
            return None
        src, dst = self.matched_sources
        return dst - self.transform(src)

    @property
    def rms(self) -> float | None:
        """Root mean square radial inlier residual in pixels."""
        residuals = self.residuals
        if residuals is None:
            return None
        return float(np.sqrt(np.mean(np.sum(residuals[self.inliers]**2, axis=1))))

    @property
    def shift_error(self) -> NDArray | None:
        """Per-axis standard error for independent translation residuals.

        This scatter estimate excludes calibration and identification
        errors. It is unavailable for a pixel-only or non-translation fit.
        """
        if self.family != 'translation' or self.n_inliers < 2:
            return None
        residuals = self.residuals
        if residuals is None:
            return None
        return residuals[self.inliers].std(axis=0, ddof=1) / np.sqrt(self.n_inliers)


def _competition(predicted: NDArray, moving: NDArray, count: int, radius: float) -> float:
    """Count alternative translations supported by distinct detections."""
    from ...astrometry.logpolar.bundle import mutual_pairs

    offsets = (moving[:, None] - predicted).reshape(-1, 2)
    offsets = offsets[np.linalg.norm(offsets, axis=1) > 2 * radius]
    if not len(offsets):
        return 0.
    # Verify the densest alternative with one-to-one matches so crowded
    # neighbors cannot each cast multiple votes for a second solution.
    support = KDTree(offsets).query_ball_point(offsets, radius, return_length=True)
    other = offsets[np.argmax(support)]
    left, _ = mutual_pairs(predicted + other, moving, radius)
    return len(left) / count


def stellar_result(model: Transform, src: NDArray, dst: NDArray, keep: NDArray, shape: tuple[int, ...],
                   family: str, order: int | None, threshold: float, ambiguity: float | None) -> RegistrationResult:
    """Measure the area constrained by stars in full detector coordinates."""
    try:
        area = ConvexHull(src[keep]).volume
    except QhullError:
        area = 0.
    coverage = float(area / np.prod(shape))
    return RegistrationResult(model, family, order, (src, dst), keep, coverage, ambiguity, threshold)
