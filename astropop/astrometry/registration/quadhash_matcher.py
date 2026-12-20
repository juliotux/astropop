"""Geometric-quad point-source image registration matcher."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.backend import score_quad_hypotheses_dispatch
from ..core.geometry import Transform2D, fit_similarity, validate_transform_type
from ..core.kdtree import RadiusKDTree
from ..core.matching import unique_nearest
from ..core.types import BaseMatcher, RegistrationResult
from ..core.validation import integer, points, positive_scalar
from ..core.validation import scale_bounds as validate_scale_bounds
from ..quadhash.asterisms import extract_quads, flip_quads_with_indices

__all__ = ['QuadHashMatcher']


class QuadHashMatcher(BaseMatcher):
    """2D-to-2D point-source registration using geometric quad hashing.

    Parameters
    ----------
    max_control_points
        Maximum leading points from each catalog used to generate geometric
        asterisms.
    dimquads
        Vertices per asterism (triangles or quads).
    code_tol
        Euclidean search radius in geometric hash space.
    pixel_tol
        Spatial matching threshold in destination pixels for full consensus.
    min_matches
        Minimum matched pairs required; defaults to ``dimquads``.
    allow_reflection
        Whether mirrored parity is tested during matching and fitting.
    transform_type
        ``translation`` fits an offset, ``similarity`` also fits a rotation
        and uniform scale, and ``affine`` allows shear.
        Final geometric model fitted to the consensus pairs.
    scale_bounds
        Allowed ``(min_scale, max_scale)`` backbone length ratio between
        matched asterisms.
    use_c
        Whether to accelerate asterism extraction and scoring in ``_core``.

    Attributes
    ----------
    max_control_points : int
        Cap on bright/leading stars used for asterism combinatorics.
    dimquads : int
        Asterism vertex count (3 or 4).
    code_tol : float
        Geometric code-space KD-tree radius.
    pixel_tol : float
        Inlier tolerance in destination pixel units.
    min_matches : int
        Minimum accepted inlier count.
    allow_reflection : bool
        Flag permitting improper mirror hypotheses.
    transform_type : str
        Validated final transform family.
    scale_bounds : tuple[float, float]
        Allowed relative pixel-scale interval.
    use_c : bool
        Whether the compiled C++ backend is enabled.
    """

    def __init__(self, *, max_control_points: int = 35, dimquads: int = 4, code_tol: float = 0.02,
                 pixel_tol: float = 3.0, min_matches: int | None = None, allow_reflection: bool = False,
                 transform_type: str = 'similarity', scale_bounds: tuple[float, float] = (0.5, 2.0),
                 use_c: bool = True) -> None:
        if dimquads not in (3, 4):
            raise ValueError('dimquads must be 3 or 4.')
        self.max_control_points = integer(max_control_points, 'max_control_points', minimum=3)
        self.dimquads = int(dimquads)
        self.code_tol = positive_scalar(code_tol, 'code_tol')
        self.pixel_tol = positive_scalar(pixel_tol, 'pixel_tol')
        default_min = 3 if dimquads == 3 else 4
        self.min_matches = (default_min if min_matches is None else integer(min_matches, 'min_matches', minimum=3))
        self.allow_reflection = bool(allow_reflection)
        self.transform_type = validate_transform_type(transform_type)
        self.scale_bounds = validate_scale_bounds(scale_bounds)
        self.use_c = bool(use_c)

    def _score_quad_pair(self, src: NDArray[np.float64], dst_tree: RadiusKDTree, p_s: NDArray[np.float64], ab_s: float,
                         p_d: NDArray[np.float64], p_mode: str,
                         best_inliers: int) -> tuple[Transform2D, NDArray[np.int32], NDArray[np.int32], float] | None:
        """Evaluate scale bounds, vertex fit, and global consensus for one pair.

        Parameters
        ----------
        src
            Full source coordinate table.
        dst_tree
            Prebuilt destination KD-tree for global verification.
        p_s, p_d
            Matched source and destination asterism vertices.
        ab_s
            Source asterism backbone length ``||p_s[1] - p_s[0]||``.
        p_mode
            Parity hypothesis under test.
        best_inliers
            Current best match count used to skip weaker candidates early.

        Returns
        -------
        tuple or None
            ``(sim, ks, kd, rms)`` if the candidate beats ``best_inliers``,
            otherwise ``None``.
        """
        rel_scale = float(np.linalg.norm(p_d[1] - p_d[0])) / ab_s
        min_scale, max_scale = float(self.scale_bounds[0]), float(self.scale_bounds[1])
        if rel_scale < min_scale or rel_scale > max_scale:
            return None

        # Reject noisy code-space hits whose vertices fail a clean 4-star fit
        # before spending a full-catalog KD-tree query on them.
        sim = fit_similarity(p_s, p_d, allow_reflection=(p_mode == 'flipped'))
        max_vertex_err = float(np.max(np.linalg.norm(sim.apply(p_s) - p_d, axis=1)))
        if max_vertex_err > 1.5 * self.pixel_tol:
            return None

        ks, kd, residual = unique_nearest(sim.apply(src), dst_tree, self.pixel_tol)
        if len(ks) < max(best_inliers, self.min_matches):
            return None

        rms = float(np.sqrt(np.mean(residual**2)))
        return sim, ks, kd, rms

    def _score_parity_candidates(
            self, src: NDArray[np.float64], dst: NDArray[np.float64], dst_tree: RadiusKDTree, q_idx: NDArray[np.int32],
            d_quads: NDArray[np.int32], hits: list[list[int]], p_mode: str, early_stop_count: int, best_inliers: int,
            best_rms: float, best_tf: Transform2D | None, best_s_idx: NDArray[np.int32], best_d_idx: NDArray[np.int32]
    ) -> tuple[int, float, Transform2D | None, NDArray[np.int32], NDArray[np.int32]]:
        """Score matched source-to-destination quad pairs for a single parity mode."""

        def _accept(sim: Transform2D, ks: NDArray[np.int32], kd: NDArray[np.int32], rms: float) -> None:
            nonlocal best_inliers, best_rms, best_tf, best_s_idx, best_d_idx
            is_better = len(ks) > best_inliers or (len(ks) == best_inliers and rms < best_rms)
            if is_better:
                best_inliers = len(ks)
                best_rms = float(rms)
                best_tf = sim
                best_s_idx = ks
                best_d_idx = kd

        def _py_score_quads() -> None:
            for si, d_list in enumerate(hits):
                if not d_list:
                    continue
                p_s = src[q_idx[si]]
                ab_s = float(np.linalg.norm(p_s[1] - p_s[0]))
                if ab_s <= 0.0:
                    continue
                for di in d_list:
                    cand = self._score_quad_pair(src, dst_tree, p_s, ab_s, dst[d_quads[di]], p_mode, best_inliers)
                    if cand is not None:
                        _accept(*cand)
                    if (best_inliers >= early_stop_count and best_rms < 0.5 * self.pixel_tol):
                        return

        used_c, res_c = score_quad_hypotheses_dispatch(src=src, dst=dst, q_idx=q_idx, d_quads=d_quads, hits=hits,
                                                       scale_bounds=self.scale_bounds, pixel_tol=self.pixel_tol,
                                                       allow_reflection=(p_mode == 'flipped'),
                                                       min_matches=self.min_matches, use_c=self.use_c,
                                                       py_fallback=_py_score_quads)
        if used_c and res_c is not None:
            _pk, _n_u, rms, mat, ks, kd = res_c
            _accept(Transform2D(mat, kind='similarity'), ks, kd, float(rms))

        return best_inliers, best_rms, best_tf, best_s_idx, best_d_idx

    def match(self, src_xy: ArrayLike, dst_xy: ArrayLike) -> RegistrationResult:
        """Estimate geometric transform aligning ``src_xy`` onto ``dst_xy``.

        Parameters
        ----------
        src_xy, dst_xy
            Source and destination ``(N, 2)`` pixel coordinate arrays.

        Returns
        -------
        RegistrationResult
            Refined 2D transform and mutually unique consensus pair indices.

        Raises
        ------
        ValueError
            If either catalog contains fewer than ``dimquads`` points.
        RuntimeError
            If no valid asterisms exist or consensus falls below
            ``min_matches``.
        """
        src = points(src_xy, 'src_xy')
        dst = points(dst_xy, 'dst_xy')
        if len(src) < self.dimquads or len(dst) < self.dimquads:
            raise ValueError(f'Need at least {self.dimquads} points in both catalogs for '
                             f'QuadHashMatcher(dimquads={self.dimquads}).')

        s_quads, s_codes = extract_quads(src[:min(len(src), self.max_control_points)], min_diam=10.0,
                                         dimquads=self.dimquads, max_quads=20_000, use_c=self.use_c)
        d_quads, d_codes = extract_quads(dst[:min(len(dst), self.max_control_points)], min_diam=10.0,
                                         dimquads=self.dimquads, max_quads=20_000, use_c=self.use_c)
        if len(s_quads) == 0 or len(d_quads) == 0:
            raise RuntimeError('No valid quads extracted for QuadHashMatcher.')

        d_code_tree = RadiusKDTree(d_codes)
        dst_tree = RadiusKDTree(dst)
        parity_modes = ('normal', 'flipped') if self.allow_reflection else ('normal',)

        # Stop searching once 80% of the smaller catalog aligns with sub-pixel
        # accuracy to avoid exhaustive scoring on dense fields.
        early_stop_count = max(self.min_matches, int(0.8 * min(len(src), len(dst))))

        best_inliers = 0
        best_rms = np.inf
        best_tf: Transform2D | None = None
        best_s_idx = np.empty(0, dtype=np.int32)
        best_d_idx = np.empty(0, dtype=np.int32)

        for p_mode in parity_modes:
            if p_mode == 'normal':
                q_idx, q_codes = s_quads, s_codes
            else:
                q_idx, q_codes = flip_quads_with_indices(s_quads, s_codes, dimquads=self.dimquads)

            hits = d_code_tree.query_ball_point(q_codes, r=self.code_tol)
            if not any(hits):
                continue

            best_inliers, best_rms, best_tf, best_s_idx, best_d_idx = (self._score_parity_candidates(
                src, dst, dst_tree, q_idx, d_quads, hits, p_mode, early_stop_count, best_inliers, best_rms, best_tf,
                best_s_idx, best_d_idx))
            if best_inliers >= early_stop_count and best_rms < 0.5 * self.pixel_tol:
                break

        if best_tf is None or best_inliers < self.min_matches:
            raise RuntimeError(f'QuadHashMatcher found only {best_inliers} consensus matches '
                               f'(< {self.min_matches}).')

        return self._build_result(src, dst, best_s_idx, best_d_idx, transform_type=self.transform_type,
                                  allow_reflection=self.allow_reflection, method='quadhash')
