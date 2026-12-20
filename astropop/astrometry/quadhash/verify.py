"""Bayesian log-odds hypothesis verification following Lang et al. (2010)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.backend import verify_matches_dispatch
from ..core.kdtree import RadiusKDTree
from ..core.validation import points, positive_scalar

__all__ = ['BayesianVerifier', 'VerificationResult']


@dataclass
class VerificationResult:
    """Result container from scoring a candidate star alignment or trial WCS.

    Attributes
    ----------
    log_odds : float
        Maximum cumulative Bayesian log-odds over all bright-to-faint prefixes.
    n_matched : int
        Number of 1-to-1 matched field-to-reference pairs.
    n_distractors : int
        Field stars with no reference star within the match radius gate.
    n_conflict : int
        Field stars whose nearest reference star was already claimed by a
        brighter field star.
    n_field : int
        Total number of evaluated field stars.
    matched_field_idx : ndarray of int32, shape (K,)
        Matched indices into the caller's field point array.
    matched_ref_idx : ndarray of int32, shape (K,)
        Matched indices into the projected reference point array.
    residuals_px : ndarray of float64, shape (K,)
        Euclidean separation in pixels for each accepted pair.
    """

    log_odds: float
    n_matched: int
    n_distractors: int
    n_conflict: int
    n_field: int
    matched_field_idx: NDArray[np.int32]
    matched_ref_idx: NDArray[np.int32]
    residuals_px: NDArray[np.float64]


class BayesianVerifier:
    """Evaluate Astrometry.net sequential Bayesian log-odds on matched stars.

    Parameters
    ----------
    pixel_error
        Expected 1-sigma astrometric positional uncertainty in pixels (``> 0``).
    distractor_frac
        Prior probability that a detected field star is an uncatalogued
        distractor (strictly between ``0`` and ``1``).
    max_match_sigma
        Radius multiplier defining the candidate match gate
        ``tol = max_match_sigma * pixel_error``.
    log_odds_threshold
        Decision threshold stored for downstream solver early stopping.
    use_c
        Dispatch verification to ``_core.verify_matches_c`` when available.

    Attributes
    ----------
    pixel_error : float
        Validated 1-sigma astrometric uncertainty in pixels.
    distractor_frac : float
        Prior distractor probability in ``(0, 1)``.
    max_match_sigma : float
        Validated match-radius multiplier.
    log_odds_threshold : float
        Configured early-exit threshold.
    use_c : bool
        Whether the C++17/OpenMP backend is enabled.
    """

    def __init__(self, pixel_error: float = 1.5, distractor_frac: float = 0.25, max_match_sigma: float = 3.0,
                 log_odds_threshold: float = 20.0, use_c: bool = True) -> None:
        self.pixel_error = positive_scalar(pixel_error, 'pixel_error')
        self.distractor_frac = float(distractor_frac)
        if not 0 < self.distractor_frac < 1:
            raise ValueError('distractor_frac must be strictly between zero and one.')
        self.max_match_sigma = positive_scalar(max_match_sigma, 'max_match_sigma')
        self.log_odds_threshold = float(log_odds_threshold)
        if not np.isfinite(self.log_odds_threshold):
            raise ValueError('log_odds_threshold must be finite.')
        self.use_c = bool(use_c)

    def score(self, ref_xy: ArrayLike, field_xy: ArrayLike, image_area: float,
              n_ref_in_field: int | None = None) -> VerificationResult:
        """Compute peak cumulative Bayesian log-odds in bright-to-faint order.

        Parameters
        ----------
        ref_xy
            Projected catalog star pixel positions.
        field_xy
            Detected field star positions ordered bright-to-faint.
        image_area
            Effective field footprint area in square pixels (``> 0``).
        n_ref_in_field
            Catalog count expected inside ``image_area``; defaults to ``len(ref_xy)``.

        Returns
        -------
        VerificationResult
            Peak cumulative log-odds score, distractor/conflict counts, and matches.

        Raises
        ------
        ValueError
            If arrays contain non-finite entries, wrong column counts, or
            invalid scalar inputs.
        """
        ref = points(ref_xy, 'ref_xy')
        fld = points(field_xy, 'field_xy')
        area = positive_scalar(image_area, 'image_area')

        if n_ref_in_field is not None and (int(n_ref_in_field) != n_ref_in_field or n_ref_in_field < 1):
            raise ValueError('n_ref_in_field must be a positive integer.')

        if ref.shape[0] == 0 or fld.shape[0] == 0:
            n_fld = int(fld.shape[0])
            return VerificationResult(log_odds=-np.inf, n_matched=0, n_distractors=n_fld, n_conflict=0, n_field=n_fld,
                                      matched_field_idx=np.empty(0, dtype=np.int32),
                                      matched_ref_idx=np.empty(0, dtype=np.int32),
                                      residuals_px=np.empty(0, dtype=np.float64))

        tol = self.max_match_sigma * self.pixel_error
        n_ref = max(int(n_ref_in_field if n_ref_in_field is not None else ref.shape[0]), 1)

        return verify_matches_dispatch(
            ref, fld, tol=tol, area=area, pixel_error=self.pixel_error, distractor_frac=self.distractor_frac,
            n_ref=n_ref, use_c=self.use_c, c_pack=lambda best_lo, n_dist, n_conf, f_idx, r_idx, res, n_f:
            (VerificationResult(log_odds=float(best_lo), n_matched=len(f_idx), n_distractors=int(
                n_dist), n_conflict=int(n_conf), n_field=int(n_f), matched_field_idx=np.asarray(f_idx, dtype=np.int32),
                                matched_ref_idx=np.asarray(r_idx, dtype=np.int32), residuals_px=np.asarray(
                                    res, dtype=np.float64))), py_fallback=self._score_python)

    def _score_python(self, ref: NDArray[np.float64], fld: NDArray[np.float64], tol: float, area: float,
                      n_ref: int) -> VerificationResult:
        """Pure-Python/SciPy fallback matching ``_core.verify_matches_c``."""
        # Find the nearest projected reference star within `tol` for each
        # field detection, processed from brightest to faintest star.
        dists, indices = RadiusKDTree(ref).query(fld, k=1, distance_upper_bound=tol)

        # Precompute Gaussian likelihood normalization factors for a matched
        # foreground star against the uniform background density (n_ref / area).
        inv_2sig2 = 0.5 / (self.pixel_error * self.pixel_error)
        fg_pref = ((1.0 - self.distractor_frac) * area / (2.0 * np.pi * (self.pixel_error**2) * n_ref))
        log_dist = float(np.log(self.distractor_frac))

        used = np.zeros(ref.shape[0], dtype=bool)
        matched_f: list[int] = []
        matched_r: list[int] = []
        residuals: list[float] = []
        n_dist = 0
        n_conf = 0
        cur_lo = 0.0
        best_lo = -np.inf

        for i in range(fld.shape[0]):
            d = float(dists[i])
            j = int(indices[i])
            if np.isfinite(d) and j < ref.shape[0]:
                # Score brightest field detections first; once a reference star is
                # claimed, subsequent colliding detections count as conflicts.
                if used[j]:
                    n_conf += 1
                    cur_lo += log_dist
                else:
                    # Claim reference star j and add log Bayes factor update.
                    used[j] = True
                    matched_f.append(i)
                    matched_r.append(j)
                    residuals.append(d)
                    bayes_factor = self.distractor_frac + fg_pref * np.exp(-(d * d) * inv_2sig2)
                    cur_lo += float(np.log(bayes_factor))
            else:
                # No reference star within match radius: penalize as distractor.
                n_dist += 1
                cur_lo += log_dist

            # Retain peak cumulative log-odds over prefixes so uncatalogued faint
            # detections do not erase a high-confidence bright solution.
            if cur_lo > best_lo:
                best_lo = cur_lo

        return VerificationResult(log_odds=float(best_lo), n_matched=len(matched_f), n_distractors=n_dist,
                                  n_conflict=n_conf, n_field=int(fld.shape[0]),
                                  matched_field_idx=np.asarray(matched_f, dtype=np.int32),
                                  matched_ref_idx=np.asarray(matched_r, dtype=np.int32),
                                  residuals_px=np.asarray(residuals, dtype=np.float64))
