# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Find the best supported translation near a tracking prediction."""

from __future__ import annotations

import typing as _t

import numpy as np
from astropy.wcs import Sip, WCS
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree
from skimage.transform import AffineTransform

from ..._typing import Window as _Window
from ...astrometry.core.validation import positive_scalar, vector
from .sources import _SourceRegister


def _intersections(xy: NDArray, other: NDArray, radius: float, other_radius: float) -> NDArray:
    """Intersect corresponding circles, ignoring nested and disjoint disks."""
    delta = other - xy
    distance = np.linalg.norm(delta, axis=1)
    keep = (distance > 0) & (distance >= abs(radius - other_radius)) & (distance <= radius + other_radius)
    d = distance[keep, None]
    unit = delta[keep] / d
    along = (d**2 + radius**2 - other_radius**2) / (2*d)
    foot = xy[keep] + along * unit
    normal = np.sqrt(np.maximum(0, radius**2 - along**2)) * unit[:, ::-1] * [-1, 1]
    return np.vstack((foot + normal, foot - normal))


def _candidates(offsets: NDArray, limit: float, radius: float) -> NDArray:
    """Enumerate witnesses for every possible maximum-overlap region."""
    # Each potential pair accepts a disk in translation space. A nonempty
    # intersection contains a disk center or a crossing of two boundaries,
    # including the boundary of the search disk around the initial offset.
    centers = np.unique(offsets, axis=0)
    i, j = KDTree(centers).query_pairs(2*radius, output_type='ndarray').T
    crossings = _intersections(centers[i], centers[j], radius, radius)
    boundary = _intersections(centers, np.zeros_like(centers), radius, limit)
    trials = np.vstack(([0., 0.], centers, crossings, boundary))
    tol = 64 * np.finfo(float).eps * max(1., limit, radius)
    return trials[np.linalg.norm(trials, axis=1) <= limit + tol]


def _assignment(left: NDArray, right: NDArray, cost: NDArray) -> NDArray:
    """Maximize the number of distinct pairs, then minimize squared error."""
    rows, a = np.unique(left, return_inverse=True)
    cols, b = np.unique(right, return_inverse=True)
    if len(rows) == len(cols) == len(left):
        return np.arange(len(left))
    # Valid costs are at most one. One missing edge must cost more than
    # all valid edges combined. Discard these placeholders after solving.
    size = (len(rows), len(cols))
    matrix = np.full(size, min(size) + 1., dtype=float)
    matrix[a, b] = cost
    indices = np.full(size, -1, dtype=int)
    indices[a, b] = np.arange(len(left))
    selected = indices[linear_sum_assignment(matrix)]
    return selected[selected >= 0]


def _refine(matched: NDArray, trial: NDArray, limit: float, radius: float) -> NDArray:
    """Move toward the mean without dropping a pair or leaving the search."""
    # Squared error differs from distance to the mean by a constant and
    # scale factor. The closest feasible point is the mean, its projection
    # onto one circle, or a crossing already included among the trials.
    mean = matched.mean(axis=0)
    centers = np.vstack((matched, [0., 0.]))
    radii = np.full(len(centers), radius)
    radii[-1] = limit
    delta = mean - centers
    distances = np.linalg.norm(delta, axis=1)
    outside = distances > radii
    if not outside.any():
        return mean
    for i in np.flatnonzero(outside):
        projected = centers[i] + delta[i] * (radii[i] / distances[i])
        if np.all(np.linalg.norm(centers - projected, axis=1) <= radii + 1e-12):
            return projected
    return trial


def _best_offset(left: NDArray, right: NDArray, offsets: NDArray, limit: float, radius: float,
                 minimum: int) -> NDArray:
    """Score candidate translations and refine each viable assignment."""
    tree = KDTree(offsets)
    trials = _candidates(offsets, limit, radius)
    # Count edges cheaply before resolving conflicts. Interior candidates
    # often establish the full consensus before testing any intersections.
    # Admit exact boundary matches even after floating-point roundoff.
    cutoff = radius + 64 * np.finfo(float).eps * max(1., limit, radius)
    support = tree.query_ball_point(trials, cutoff, return_length=True)
    best = (minimum - 1, -np.inf, -np.inf)
    result = None
    for i in np.argsort(-support, kind='stable'):
        if support[i] < best[0] or support[i] < minimum:
            break
        trial = trials[i]
        edges = np.asarray(tree.query_ball_point(trial, cutoff))
        delta = offsets[edges] - trial
        costs = np.sum(delta**2, axis=1) / cutoff**2
        selected = edges[_assignment(left[edges], right[edges], costs)]
        if len(selected) < minimum:
            continue

        matched = offsets[selected]
        trial = _refine(matched, trial, limit, radius)
        score = (len(selected), -float(np.sum((matched - trial)**2)), -float(trial @ trial))
        if score > best:
            best, result = score, trial
    if result is None:
        raise RuntimeError(f'Need at least {minimum} distinct pairs within the small-offset search.')
    return result


class SmallOffsetRegister(_SourceRegister):
    """Find a translation close to an expected offset using bright stars.

    Maximize the number of one-to-one matches within a circular tolerance.
    Prefer lower squared residuals for equal counts, then the prediction
    with the smallest correction. Unmatched stars do not enter the fit.

    Parameters
    ----------
    max_control_points
        Number of brightest detections retained per image (default 50).
    detection_threshold
        Threshold above background in RMS units (default 5).
    detection_function
        Use ``'segfind'`` for segmentation, ``'daofind'`` for a supplied FWHM,
        ``'starfind'`` for estimated FWHM or a custom centroid detector.
    window
        Optional row and column slices used for detection.
    initial_offset
        Predicted (dx, dy) from reference to moving image, in pixels.
        Defaults to zero. In progressive mode this applies to each link.
    search_radius
        Largest allowed correction to the prediction in pixels (default 8).
    match_radius
        Maximum centroid separation after translation in pixels (default 1).
    distortion
        Optional common SIP or WCS with SIP. Offsets and radii then refer
        to corrected pixels.
    **detection_kwargs
        Other keywords passed to the detector.

    Examples
    --------
    >>> from astropop.image.register import SmallOffsetRegister
    >>> tracker = SmallOffsetRegister(initial_offset=(2, -1), search_radius=3)
    """

    _name = 'small-offset'
    _default_family = 'translation'

    def __init__(self, max_control_points: int = 50, detection_threshold: float = 5,
                 detection_function: (_t.Literal['segfind', 'daofind', 'starfind'] |
                                      _t.Callable[..., _t.Any]) = 'segfind',
                 window: _Window = None, *, initial_offset: ArrayLike = (0, 0), search_radius: float = 8,
                 match_radius: float = 1, distortion: WCS | Sip | None = None, **detection_kwargs: _t.Any) -> None:
        super().__init__(max_control_points, detection_threshold, detection_function, window,
                         distortion=distortion, **detection_kwargs)
        if self._family != 'translation':
            raise ValueError('Small-offset matching only supports translation.')
        self._initial = vector(initial_offset, 2, 'initial_offset')
        self._limit = positive_scalar(search_radius, 'search_radius')
        self._radius = positive_scalar(match_radius, 'match_radius')

    def _pairs(self, reference: NDArray, moving: NDArray, minimum: int) -> tuple[NDArray, NDArray]:
        """Discard pairs that cannot match anywhere in the search disk."""
        candidates = KDTree(reference + self._initial).sparse_distance_matrix(
            KDTree(moving), self._limit + self._radius, output_type='coo_matrix')
        if candidates.nnz < minimum:
            raise RuntimeError(f'Need at least {minimum} candidate pairs within the small-offset search.')
        return candidates.row, candidates.col

    def _match(self, reference: NDArray, moving: NDArray, center: NDArray) -> AffineTransform:
        """Solve directly so generic clipping cannot change the chosen pairs."""
        minimum = max(3, int(np.ceil(0.3 * min(len(reference), len(moving)))))
        left, right = self._pairs(reference, moving, minimum)
        offsets = moving[right] - reference[left] - self._initial
        shift = _best_offset(left, right, offsets, self._limit, self._radius, minimum)
        return AffineTransform(translation=self._initial + shift)
