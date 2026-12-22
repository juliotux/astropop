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
from .sources import _Fit, _SourceRegister, _Threshold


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
                 minimum: int) -> tuple[NDArray, NDArray]:
    """Score candidate translations and refine each viable assignment."""
    # If every possible edge is unique and feasible at the mean, this
    # assignment already attains both maximum count and minimum error.
    if len(np.unique(left)) == len(np.unique(right)) == len(left):
        mean = offsets.mean(axis=0)
        if np.linalg.norm(mean) <= limit and np.all(np.linalg.norm(offsets - mean, axis=1) <= radius):
            return mean, np.arange(len(left))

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
            best, result = score, (trial, selected)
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
        A sequence retries failed fits in the given order.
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
    beam_offset
        Optional detector (dx, dy) from ordinary to extraordinary beam.
        Require complete pairs, ranked by summed flux. In this mode
        ``max_control_points`` counts physical stars.
    beam_tolerance
        Allowed beam separation error and maximum disagreement between
        the two measured shifts in pixels (default 1).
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

    def __init__(self, max_control_points: int = 50, detection_threshold: _Threshold = 5,
                 detection_function: (_t.Literal['segfind', 'daofind', 'starfind'] |
                                      _t.Callable[..., _t.Any]) = 'segfind',
                 window: _Window = None, *, initial_offset: ArrayLike = (0, 0), search_radius: float = 8,
                 match_radius: float = 1, beam_offset: ArrayLike | None = None, beam_tolerance: float = 1,
                 distortion: WCS | Sip | None = None, **detection_kwargs: _t.Any) -> None:
        super().__init__(max_control_points, detection_threshold, detection_function, window,
                         distortion=distortion, **detection_kwargs)
        if self._family != 'translation':
            raise ValueError('Small-offset matching only supports translation.')
        self._initial = vector(initial_offset, 2, 'initial_offset')
        self._limit = positive_scalar(search_radius, 'search_radius')
        self._radius = positive_scalar(match_radius, 'match_radius')
        self._beam = None if beam_offset is None else vector(beam_offset, 2, 'beam_offset')
        self._tolerance = positive_scalar(beam_tolerance, 'beam_tolerance')
        if self._beam is not None and np.linalg.norm(self._beam) <= 2 * self._tolerance:
            raise ValueError('Beam separation must exceed twice beam_tolerance.')

    def _rank(self, xy: NDArray, flux: NDArray) -> NDArray:
        if self._beam is None:
            return super()._rank(xy, flux)
        from ...polarimetry import match_pairs

        # match_pairs subtracts its vector. Reject reused detections,
        # including ambiguous chains of three equally spaced peaks.
        if not len(xy):
            raise RuntimeError('No beam detections.')
        pairs = match_pairs(*xy.T, *-self._beam, tolerance=self._tolerance)
        indices = np.column_stack((pairs['o'], pairs['e']))
        counts = np.bincount(indices.ravel(), minlength=len(xy))
        indices = indices[(counts[indices] == 1).all(axis=1)]
        if len(indices) < 2:
            raise RuntimeError('Need at least two unambiguous beam pairs.')
        order = np.argsort(-flux[indices].sum(axis=1), kind='stable')
        return xy[indices[order[:self._max_cntl_pts]].ravel()]

    def _pairs(self, reference: NDArray, moving: NDArray, minimum: int) -> tuple[NDArray, NDArray]:
        """Discard pairs that cannot match anywhere in the search disk."""
        candidates = KDTree(reference + self._initial).sparse_distance_matrix(
            KDTree(moving), self._limit + self._radius, output_type='coo_matrix')
        if candidates.nnz < minimum:
            raise RuntimeError(f'Need at least {minimum} candidate pairs within the small-offset search.')
        return candidates.row, candidates.col

    def _match(self, reference: NDArray, moving: NDArray, center: NDArray) -> _Fit:
        """Solve directly so generic clipping cannot change the chosen pairs."""
        minimum = max(3, int(np.ceil(0.3 * min(len(reference), len(moving)))))
        paired = self._beam is not None
        if paired:
            # Associate whole physical stars. Retain both beam positions
            # for the final residuals and the independent displacement test.
            src = reference.reshape(-1, 2, 2).mean(axis=1)
            dst = moving.reshape(-1, 2, 2).mean(axis=1)
            minimum = (minimum + 1) // 2
        else:
            src, dst = reference, moving
        left, right = self._pairs(src, dst, minimum)
        offsets = dst[right] - src[left] - self._initial
        shift, selected = _best_offset(left, right, offsets, self._limit, self._radius, minimum)
        left, right = left[selected], right[selected]
        if paired:
            left = (2 * left[:, None] + np.arange(2)).ravel()
            right = (2 * right[:, None] + np.arange(2)).ravel()
            return self._check_beams(reference, moving, left, right, shift, minimum)
        return _Fit(AffineTransform(translation=self._initial + shift), left, right, np.ones(len(left), dtype=bool))

    def _check_beams(self, reference: NDArray, moving: NDArray, left: NDArray, right: NDArray,
                     shift: NDArray, minimum: int) -> _Fit:
        """Reject a physical pair together if either beam is inconsistent."""
        delta = (moving[right] - reference[left] - self._initial).reshape(-1, 2, 2)
        keep = np.ones(len(delta), dtype=bool)
        while True:
            residuals = np.linalg.norm(delta - shift, axis=2)
            accepted = keep & (residuals <= self._radius + 1e-12).all(axis=1)
            if accepted.sum() < minimum:
                raise RuntimeError('Insufficient consistent beam pairs.')
            if np.array_equal(accepted, keep):
                break
            keep = accepted
            # The previous shift remains feasible for every retained lobe.
            shift = _refine(delta[keep].reshape(-1, 2), shift, self._limit, self._radius)
        ordinary, extra = delta[keep].mean(axis=0)
        if np.linalg.norm(ordinary - extra) > self._tolerance:
            raise RuntimeError('Inconsistent ordinary and extraordinary beam shifts.')
        return _Fit(AffineTransform(translation=self._initial + shift), left, right, np.repeat(keep, 2))
