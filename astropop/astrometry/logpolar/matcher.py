"""Two-stage log-polar + shift FFT coarse pattern matcher."""

from __future__ import annotations

from hashlib import blake2b
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter, maximum_filter

from ..core.fft import fft_translation
from ..core.fft import quadratic_peak as _quadratic_subpixel_peak
from ..core.geometry import Transform2D, fit_similarity, validate_transform_type
from ..core.kdtree import RadiusKDTree
from ..core.matching import unique_nearest
from ..core.profiling import counter, measured
from ..core.types import BaseMatcher, PointMatchResult
from ..core.validation import integer, points, positive_scalar
from ..core.validation import scale_bounds as validate_scale_bounds
from .reference import PreparedCatalog

__all__ = ['LogPolarMatcher']


class LogPolarMatcher(BaseMatcher):
    """Two-stage log-polar pattern matcher using log-polar FFT and shift FFT.

    Recovers arbitrary rotation (0 to 360 deg), uniform scale within
    ``scale_bounds``, 2D translation, and optional mirror parity from
    unlabeled ``(N, 2)`` point clouds before fitting a refined geometric model.

    Parameters
    ----------
    dense_search
        Remove the mean of each angular ring and refine translation matches.
    max_pair_stars
        Maximum leading points used to form pairwise log-polar descriptors.
    n_r_bins
        Number of logarithmic radial bins before FFT padding.
    n_theta_bins
        Number of orientation bins spanning ``[0, pi)``.
    smooth_sigma
        Foreground Gaussian smoothing sigma (in bins) for DoG filtering.
    top_peaks
        Maximum log-polar correlation peaks evaluated in Stage 2.
    pixel_tol
        Spatial matching threshold in destination pixels during similarity
        verification.
    min_matches
        Minimum matched star pairs required to accept a solution.
    scale_bounds
        Allowed ``(min_scale, max_scale)`` relative scale factor.
    allow_reflection
        Whether mirrored parity is tested alongside direct rotations.
    transform_type
        ``translation`` fits an offset, ``similarity`` also fits a rotation
        and uniform scale, and ``affine`` allows shear.
        Final geometric model fitted to the consensus pairs.

    Attributes
    ----------
    max_pair_stars : int
        Cap on stars used to construct ``O(N^2)`` pairwise baselines.
    n_r_bins : int
        Radial log-distance histogram resolution.
    n_theta_bins : int
        Orientation angle histogram resolution over ``[0, pi)``.
    smooth_sigma : float
        Base Gaussian kernel width in bins.
    top_peaks : int
        Number of Stage-1 scale/rotation hypotheses tested in Stage 2.
    pixel_tol : float
        Tight similarity inlier radius in pixels.
    min_matches : int
        Minimum accepted match count.
    scale_bounds : tuple[float, float]
        Allowed relative pixel-scale bounds.
    allow_reflection : bool
        Flag permitting improper (mirrored) transforms.
    transform_type : str
        Validated final transform family.
    dense_search : bool
        Suppress radial background and tighten translation consensus iteratively.
    adaptive_search : bool
        Rank candidate orientations using coarser translation grids. A
        confident early stop always requires a full-resolution consensus.
    last_contrast : float
        Signal-to-noise contrast of the winning Stage-1 log-polar peak after the
        most recent successful :meth:`match` call.
    """

    def __init__(self, *, max_pair_stars: int = 90, n_r_bins: int = 256, n_theta_bins: int = 180,
                 smooth_sigma: float = 1.5, top_peaks: int = 12, pixel_tol: float = 3.0, min_matches: int = 4,
                 scale_bounds: tuple[float, float] = (0.5, 2.0), allow_reflection: bool = False,
                 transform_type: str = 'similarity', dense_search: bool = False, adaptive_search: bool = False) -> None:
        self.max_pair_stars = integer(max_pair_stars, 'max_pair_stars', minimum=3)
        self.n_r_bins = integer(n_r_bins, 'n_r_bins', minimum=8)
        self.n_theta_bins = integer(n_theta_bins, 'n_theta_bins', minimum=8)
        self.smooth_sigma = float(smooth_sigma)
        self.top_peaks = integer(top_peaks, 'top_peaks', minimum=1)
        self.pixel_tol = positive_scalar(pixel_tol, 'pixel_tol')
        self.min_matches = integer(min_matches, 'min_matches', minimum=3)
        self.scale_bounds = validate_scale_bounds(scale_bounds)
        self.allow_reflection = bool(allow_reflection)
        self.transform_type = validate_transform_type(transform_type)
        self.last_contrast: float = 0.0
        self.dense_search = bool(dense_search)
        self.adaptive_search = bool(adaptive_search)
        self._reference: PreparedCatalog | None = None

    @staticmethod
    @measured('logpolar.descriptors')
    def _pairwise_log_polar(pts: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute undirected pairwise ``(ln r, theta mod pi)`` descriptors."""
        ii, jj = np.triu_indices(len(pts), k=1)
        dx = pts[jj, 0] - pts[ii, 0]
        dy = pts[jj, 1] - pts[ii, 1]
        r = np.hypot(dx, dy)

        # Drop very short baselines whose angles become unstable under centroid noise.
        span = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 10.0)
        keep = r > max(4.0, 0.015 * span)
        r = r[keep]
        theta = np.arctan2(dy[keep], dx[keep]) % np.pi
        return np.log(r), theta

    @measured('logpolar.histogram')
    def _build_log_polar_dog_hist(self, log_r: NDArray[np.float64], theta: NDArray[np.float64], log_r_min: float,
                                  d_log_r: float, d_theta: float) -> NDArray[np.float64]:
        """Rasterize pair descriptors and apply a Difference-of-Gaussians filter."""
        n_r = self.n_r_bins
        n_t = self.n_theta_bins
        ri = np.clip(np.floor((log_r - log_r_min) / d_log_r).astype(int), 0, n_r - 1)
        ti = np.floor((theta % np.pi) / d_theta).astype(int) % n_t
        grid = np.bincount(ri * n_t + ti, minlength=n_r * n_t).reshape(n_r, n_t).astype(np.float64)

        # Suppress smooth density trends via DoG while wrapping periodically in theta.
        sig = max(self.smooth_sigma, 1.0)
        bg_sig = max(4.0 * sig, 6.0)
        narrow = gaussian_filter(grid, sigma=sig, mode=('constant', 'wrap'))
        broad = gaussian_filter(grid, sigma=bg_sig, mode=('constant', 'wrap'))
        filtered = narrow - broad
        if self.dense_search:
            # Different footprints create strong radial structure even for
            # unrelated fields. Remove the angle-independent (m=0) mode.
            filtered -= filtered.mean(axis=1, keepdims=True)
        return filtered

    @measured('logpolar.peaks')
    def _extract_correlation_peaks(self, corr: NDArray[np.float64], reflect: bool, d_log_r: float,
                                   d_theta: float) -> list[tuple[float, float, bool, float]]:
        """Extract sub-bin ``(scale, theta, reflect, contrast)`` FFT peaks."""
        pr, n_t = corr.shape
        mean_c = float(np.mean(corr))
        std_c = max(float(np.std(corr)), 1e-12)
        local_max = corr == maximum_filter(corr, size=(3, 3), mode=('constant', 'wrap'))
        ys, xs = np.nonzero(local_max)
        top_order = np.argsort(-corr[ys, xs])[:max(self.top_peaks * 3, 12)]

        out: list[tuple[float, float, bool, float]] = []
        min_scale, max_scale = self.scale_bounds
        for idx_k in top_order:
            ir = int(ys[idx_k])
            it = int(xs[idx_k])
            lag_r = float(ir if ir < pr // 2 else ir - pr)
            if 0 < ir < pr - 1:
                lag_r += _quadratic_subpixel_peak(corr[ir - 1, it], corr[ir, it], corr[ir + 1, it])

            scale = float(np.exp(lag_r * d_log_r))
            if scale < min_scale or scale > max_scale:
                continue

            row = corr[ir]
            lag_t = float(it) + _quadratic_subpixel_peak(row[(it - 1) % n_t], row[it], row[(it + 1) % n_t])
            theta_rad = float((lag_t % n_t) * d_theta)
            contrast = float((corr[ir, it] - mean_c) / std_c)
            out.append((scale, theta_rad, reflect, contrast))
        return out

    @measured('logpolar.stage1')
    def _stage1_log_polar_peaks(self, src: NDArray[np.float64],
                                dst: NDArray[np.float64]) -> list[tuple[float, float, bool, float]]:
        """Correlate ``(ln r, theta)`` histograms to propose scale/angle peaks."""
        ls, ts = self._pairwise_log_polar(src)
        cache = self._reference
        fingerprint = None
        if cache is None:
            ld, td = self._pairwise_log_polar(dst)
        else:
            fingerprint = blake2b(np.ascontiguousarray(dst), digest_size=24).digest()
            ld, td = cache._reuse(('pairs', fingerprint), lambda: self._pairwise_log_polar(dst))
        if len(ls) == 0 or len(ld) == 0:
            return []

        log_r_min = min(float(ls.min()), float(ld.min())) - 0.05
        log_r_max = max(float(ls.max()), float(ld.max())) + 0.05
        span = max(log_r_max - log_r_min, 0.5)
        n_r = self.n_r_bins
        n_t = self.n_theta_bins
        d_log_r = span / n_r
        d_theta = np.pi / n_t
        # Zero-pad radial axis to 2 * n_r so positive and negative scale shifts
        # do not alias linearly across the FFT boundary.
        pr = 2 * n_r

        def spectrum() -> np.ndarray:
            hist = self._build_log_polar_dog_hist(ld, td, log_r_min, d_log_r, d_theta)
            return cast(np.ndarray, rfft2(hist, s=(pr, n_t)))

        if cache is None:
            f_dst = spectrum()
        else:
            grid = (log_r_min, d_log_r, n_r, n_t, self.smooth_sigma, self.dense_search)
            f_dst = cache._reuse(('spectrum', fingerprint, grid), spectrum)

        direct = self._build_log_polar_dog_hist(ls, ts, log_r_min, d_log_r, d_theta)

        candidates: list[tuple[float, float, bool, float]] = []
        parity_flags = (False, True) if self.allow_reflection else (False,)
        for reflect in parity_flags:
            h_src = direct
            if reflect:
                # A reflected half-open angular bin normally maps to n-1-i.
                # Exactly axial baselines and rounding at edges are exceptions.
                flipped = (np.pi - ts) % np.pi
                bins = np.floor(ts / d_theta).astype(int) % n_t
                mirrored = np.floor(flipped / d_theta).astype(int) % n_t
                if np.array_equal(mirrored, n_t - 1 - bins):
                    h_src = direct[:, ::-1]
                    counter('logpolar.reflected_reuse')
                else:
                    h_src = self._build_log_polar_dog_hist(ls, flipped, log_r_min, d_log_r, d_theta)
            f_src = cast(np.ndarray, rfft2(h_src, s=(pr, n_t)))
            corr = cast(np.ndarray, irfft2(f_dst * np.conj(f_src), s=(pr, n_t)))
            del f_src
            candidates.extend(self._extract_correlation_peaks(corr, reflect, d_log_r, d_theta))

        candidates.sort(key=lambda c: -c[3])
        return candidates[:self.top_peaks]

    @measured('logpolar.orientation')
    def _evaluate_orientation(
            self, src: NDArray[np.float64], dst: NDArray[np.float64], dst_tree: RadiusKDTree, scale: float,
            theta: float, reflect: bool,
            bin_size: float) -> tuple[Transform2D, NDArray[np.int32], NDArray[np.int32], float] | None:
        """Recover 2D shift and tight similarity consensus for one orientation."""
        c = np.cos(theta)
        s_ang = np.sin(theta)
        rot = np.array([[c, -s_ang], [s_ang, c]], dtype=np.float64)
        if reflect:
            rot = rot @ np.diag([1.0, -1.0])
        src_rot = scale * (src @ rot.T)

        tx, ty = fft_translation(src_rot, dst, bin_size, max_bins=1024, smooth_sigma=1.25, highpass=True,
                                 fast_padding=self.dense_search)
        # Use a forgiving coarse gate before fitting similarity so small residual
        # scale/angle errors from discrete histogram bins do not drop inliers.
        coarse_tol = max(3.5 * self.pixel_tol, 3.0 * bin_size)
        ms, md, _ = unique_nearest(src_rot + np.array([tx, ty], dtype=np.float64), dst_tree, coarse_tol)
        if len(ms) < self.min_matches:
            return None

        tf_sim = fit_similarity(src[ms], dst[md], allow_reflection=self.allow_reflection)
        ms, md, mr = unique_nearest(tf_sim.apply(src), dst_tree, self.pixel_tol)
        if len(ms) < self.min_matches:
            return None

        if self.dense_search:
            # Reduce contamination from the broad translation gate before
            # comparing peaks. Require a consensus at the tighter scale.
            for factor in (0.5, 0.25):
                tf_sim = fit_similarity(src[ms], dst[md], allow_reflection=self.allow_reflection)
                ms, md, mr = unique_nearest(tf_sim.apply(src), dst_tree, factor * self.pixel_tol)
                if len(ms) < self.min_matches:
                    return None
        rms = float(np.sqrt(np.mean(mr * mr)))
        return tf_sim, ms, md, rms

    def _orientation_order(self, src: np.ndarray, dst: np.ndarray, dst_tree: RadiusKDTree,
                           hypotheses: list[tuple[float, float, bool, float]],
                           bin_size: float) -> tuple[list[int], int | None, int]:
        order = list(range(len(hypotheses)))
        preferred = None
        top = 0
        if self.adaptive_search and len(order) > 1:
            # Use low-resolution translations to order the search. Always
            # re-evaluate a winner at full resolution before accepting it.
            previews = []
            for i, (scale, theta, reflect, contrast) in enumerate(hypotheses):
                counter('logpolar.previews')
                trial = self._evaluate_orientation(src, dst, dst_tree, scale, theta, reflect, 3.0 * bin_size)
                if trial is not None:
                    previews.append((-len(trial[1]), trial[3], -contrast, i))
            previews.sort()
            if previews:
                top = -previews[0][0]
                runner = -previews[1][0] if len(previews) > 1 else 0
                if top >= max(12, self.min_matches, 1.4 * runner):
                    preferred = previews[0][-1]
                    order.remove(preferred)
                    order.insert(0, preferred)
        return order, preferred, top

    def _orientation_candidates(self, src: np.ndarray, dst: np.ndarray) -> list[tuple[float, float, bool, float]]:
        if len(src) < self.min_matches or len(dst) < self.min_matches:
            raise ValueError('Not enough points for LogPolarMatcher.')

        peaks = self._stage1_log_polar_peaks(src[:min(len(src), self.max_pair_stars)],
                                             dst[:min(len(dst), self.max_pair_stars)])
        if not peaks:
            raise RuntimeError('LogPolarMatcher found no valid log-polar pair histogram peaks.')

        # Opposite orientations have the same undirected descriptor.
        return [(scale, angle, reflect, contrast) for scale, theta, reflect, contrast in peaks
                for angle in (theta, theta + np.pi)]

    @measured('logpolar.match')
    def match(self, src_xy: ArrayLike, dst_xy: ArrayLike) -> PointMatchResult:
        """Align ``src_xy`` onto ``dst_xy`` via 2-stage log-polar + shift FFT.

        Parameters
        ----------
        src_xy, dst_xy
            Source and destination ``(N, 2)`` pixel coordinate tables.

        Returns
        -------
        PointMatchResult
            Refined 2D transform and mutually unique consensus pair indices.

        Raises
        ------
        ValueError
            If either catalog contains fewer than ``min_matches`` points.
        RuntimeError
            If no log-polar peaks or Stage-2 similarity consensus are found.
        """
        src = points(src_xy, 'src_xy')
        dst = points(dst_xy, 'dst_xy')
        hypotheses = self._orientation_candidates(src, dst)
        dst_tree = RadiusKDTree(dst)
        span_d = max(float(np.ptp(dst[:, 0])), float(np.ptp(dst[:, 1])), 10.0)
        bin_size = max(self.pixel_tol * 0.75, span_d / 256.0)

        if self.dense_search:
            bin_size = max(self.pixel_tol * 0.5, span_d / 512.0)
        best_n = 0
        best_rms = np.inf
        best_contrast = 0.0
        best_tf: Transform2D | None = None
        best_s = np.empty(0, dtype=np.int32)
        best_d = np.empty(0, dtype=np.int32)
        early_stop = max(self.min_matches, int(0.8 * min(len(src), len(dst))))

        order, preferred, top = self._orientation_order(src, dst, dst_tree, hypotheses, bin_size)
        best_id = len(order)
        for i in order:
            scale, theta, reflect, contrast = hypotheses[i]
            counter('logpolar.full_orientations')
            cand = self._evaluate_orientation(src, dst, dst_tree, scale, theta, reflect, bin_size)
            if cand is None:
                continue
            tf_sim, ms, md, rms = cand
            if (-len(ms), rms, i) < (-best_n, best_rms, best_id):
                best_id, best_n, best_rms = i, len(ms), rms
                best_tf, best_s, best_d, best_contrast = tf_sim, ms, md, contrast
            if i == preferred and contrast >= 5 and len(ms) >= max(12, 0.3 * min(len(src), len(dst)),
                                                                   0.9 * top) and rms < 0.15 * self.pixel_tol:
                counter('logpolar.adaptive_stops')
                break
            if preferred is None and best_n >= early_stop and best_rms < 0.6 * self.pixel_tol:
                break

        if best_tf is None or best_n < self.min_matches:
            raise RuntimeError(f'LogPolarMatcher found only {best_n} consensus matches '
                               f'(< {self.min_matches}).')

        self.last_contrast = best_contrast
        return self._build_result(src, dst, best_s, best_d, transform_type=self.transform_type,
                                  allow_reflection=self.allow_reflection, method='logpolar')
