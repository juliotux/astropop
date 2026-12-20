"""Independent control data for magnitude-aware catalog association."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .core.geometry import arcsec_to_chord, radec_to_xyz
from .core.kdtree import RadiusKDTree
from .core.validation import float_array, integer, positive_scalar

__all__ = ['MatchCalibration', 'local_magnitude_pdf']


def local_magnitude_pdf(ra: ArrayLike, dec: ArrayLike, mag: ArrayLike, *, control_ra: ArrayLike, control_dec: ArrayLike,
                        control_mag: ArrayLike, edges: ArrayLike, radius_arcsec: float = 120.0, smoothing: float = 0.5) -> np.ndarray:
    """Evaluate a local histogram density at each reference, in inverse magnitudes.

    Supply independent control positions in degrees and magnitudes in the same
    band and system with the same depth. Positive pseudo-counts shrink sparse
    cells toward the global control distribution. Invalid queries return NaN.
    """
    bins = float_array(edges)
    if (bins.ndim != 1 or len(bins) < 2 or not np.isfinite(bins).all() or np.any(np.diff(bins) <= 0)):
        raise ValueError('edges must be increasing and finite')
    radius = positive_scalar(radius_arcsec, 'radius_arcsec')
    if radius > 648000:
        raise ValueError('Invalid angular radius')
    smoothing = positive_scalar(smoothing, 'smoothing')

    def rows(a: ArrayLike, b: ArrayLike, m: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a, b, m = map(float_array, (a, b, m))
        if a.ndim != 1 or b.shape != a.shape or m.shape != a.shape:
            raise ValueError('Expected equal-length vectors')
        valid = np.isfinite(a) & (np.abs(b) <= 90) & np.isfinite(m)
        if np.any(valid & ((m < bins[0]) | (m > bins[-1]))):
            raise ValueError('edges must cover all usable magnitudes')
        return (valid, radec_to_xyz(a[valid], b[valid]), np.searchsorted(bins[1:-1], m[valid], side='right'))

    valid, xyz, j = rows(ra, dec, mag)
    _, control, k = rows(control_ra, control_dec, control_mag)
    if not len(k):
        raise ValueError('Need finite background controls')
    tree = RadiusKDTree(control)
    prior = np.bincount(k, minlength=len(bins) - 1) + smoothing
    prior *= smoothing * len(prior) / prior.sum()
    values = np.full(len(valid), np.nan)
    width = np.diff(bins)
    chord = arcsec_to_chord(radius)
    for i, q, b in zip(np.flatnonzero(valid), xyz, j, strict=True):
        nearby = tree.query_ball_point(q, r=chord)
        values[i] = (np.count_nonzero(k[nearby] == b) + prior[b]) / ((len(nearby) + prior.sum()) * width[b])
    return values


@dataclass(frozen=True)
class MatchCalibration:
    """Binned monotone reliability curve learned from independent known IDs."""

    scores: np.ndarray
    rates: np.ndarray

    @classmethod
    def fit(cls, probabilities: ArrayLike, correct: ArrayLike, *, bins: int = 20) -> MatchCalibration:
        """Pool adjacent bins with decreasing observed purity. Supply 0/1 labels."""
        x, y = map(float_array, (probabilities, correct))
        n = integer(bins, 'bins', minimum=2)
        if (x.ndim != 1 or x.shape != y.shape or not len(x) or not np.all((x >= 0) & (x <= 1))
                or not np.isin(y, [0, 1]).all()):
            raise ValueError('Supply finite paired probabilities and binary labels')
        labels = np.minimum((x * n).astype(int), n - 1)
        blocks = []
        for b in np.unique(labels):
            mask = labels == b
            blocks.append(np.array([x[mask].sum(), y[mask].sum(), mask.sum()]))
            while len(blocks) > 1:
                left, right = blocks[-2:]
                if left[1] * right[2] <= right[1] * left[2]:
                    break
                blocks[-2:] = [left + right]
        sums, hits, counts = np.array(blocks).T
        return cls(sums / counts, hits / counts)

    def predict(self, probabilities: ArrayLike) -> np.ndarray:
        """Interpolate observed purity. Outside the learned range use endpoint rates."""
        x = float_array(probabilities)
        if np.any((x < 0) | (x > 1)):
            raise ValueError('Invalid probability')
        return np.where(np.isnan(x), np.nan, np.interp(x, self.scores, self.rates))
