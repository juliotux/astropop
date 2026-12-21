"""Sparse astrometric bundle-adjustment solvers and WCS export for log-polar."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from astropy.wcs import WCS
from numpy.typing import NDArray
from scipy import sparse

from ..core.geometry import gnomonic_deproject
from ..core.kdtree import RadiusKDTree
from ..core.least_squares import checked_lstsq, graph_components
from ..core.matching import overlapping_pairs, unique_nearest
from ..core.profiling import measured
from ..core.statistics import radial_clip_scale
from ..core.wcs import fit_sip_distortion, fit_tan_wcs, sip_to_tpv
from ..core.wcs.utils import linear_matrix
from .types import LogPolarFrameInput

__all__ = [
    'collect_external_observations', 'collect_internal_observations', 'export_frame_wcs', 'mad_clip_weights',
    'mutual_pairs', 'norm_coords', 'solve_independent_step', 'solve_shared_step']


def norm_coords(xy: NDArray[np.float64], image_shape: tuple[int,
                                                            int]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Map 0-based pixels linearly into ``[-1, 1]^2`` centered on image midpoint.

    Normalizing detector coordinates prevents ill-conditioned Vandermonde
    columns when fitting higher-order polynomial distortion terms.

    Parameters
    ----------
    xy
        Pixel coordinates in 0-based ``(x, y)`` order.
    image_shape
        Detector dimensions ``(ny, nx)``.

    Returns
    -------
    u, v : ndarray of shape (N,)
        Dimensionless centered pixel coordinates normalized to ``[-1, 1]``.
    """
    ny = int(image_shape[0])
    nx = int(image_shape[1])
    cx = 0.5 * (nx - 1)
    cy = 0.5 * (ny - 1)
    sx = max(0.5 * nx, 1.0)
    sy = max(0.5 * ny, 1.0)
    return (xy[:, 0] - cx) / sx, (xy[:, 1] - cy) / sy


def mutual_pairs(pts_a: NDArray[np.float64], pts_b: NDArray[np.float64],
                 radius: float) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Find strict mutual 1-to-1 nearest neighbors between two point clouds.

    Parameters
    ----------
    pts_a, pts_b
        Point clouds in the same Euclidean or chord-distance metric space.
    radius
        Maximum distance separating a matched pair.

    Returns
    -------
    idx_a, idx_b : ndarray of shape (K,)
        Zero-based index arrays of mutually closest pairs within ``radius``.
    """
    if len(pts_a) == 0 or len(pts_b) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    da, nb = RadiusKDTree(pts_b).query(pts_a, distance_upper_bound=radius)
    db, na = RadiusKDTree(pts_a).query(pts_b, distance_upper_bound=radius)

    valid_a = np.isfinite(da) & (nb < len(pts_b))
    idx_a = np.flatnonzero(valid_a)
    match_b = nb[valid_a]
    mutual = (na[match_b] == idx_a) & np.isfinite(db[match_b])
    return idx_a[mutual].astype(np.int32), match_b[mutual].astype(np.int32)


def _frame_sigma_deg(frame: LogPolarFrameInput, indices: NDArray[np.int32],
                     pix_scale_deg: float) -> NDArray[np.float64]:
    """Convert per-star centroid errors in pixels to angular sigma in degrees."""
    if frame.pos_err_px is None:
        return np.full(len(indices), 0.1 * pix_scale_deg, dtype=np.float64)
    clipped_px = np.clip(np.asarray(frame.pos_err_px, dtype=np.float64)[indices], 1e-3, None)
    return clipped_px * pix_scale_deg


def mad_clip_weights(res_vec: NDArray[np.float64], weights: NDArray[np.float64], sigma_clip: float,
                     min_keep: int = 4) -> NDArray[np.float64]:
    """Zero out residual outliers beyond ``sigma_clip * robust_sigma``.

    Parameters
    ----------
    res_vec
        Scalar residual magnitudes for matched observations.
    weights
        Non-negative inverse-variance weights.
    sigma_clip
        Rejection multiplier applied to the robust radial scale.
    min_keep
        Minimum surviving matches required to apply clipping; prevents
        collapsing sparse overlaps when too few stars survive.

    Returns
    -------
    ndarray of shape (M,)
        Clipped weight vector with outliers zeroed out, or ``weights``
        unchanged when the sample size or survivor count is too small.
    """
    if len(res_vec) < 6:
        return weights
    r_std = radial_clip_scale(res_vec, 1e-8)
    keep = res_vec <= sigma_clip * r_std
    if np.count_nonzero(keep) < min_keep:
        return weights
    return np.where(keep, weights, 0.0)


@measured('logpolar.external_matches')
def collect_external_observations(frames: Sequence[LogPolarFrameInput], wcs_cur: list[WCS],
                                  frame_sky_deg: list[NDArray[np.float64]], frame_sky_xyz: list[NDArray[np.float64]],
                                  ref_tree: RadiusKDTree, ref_sky_deg: NDArray[np.float64],
                                  ref_var_deg2: NDArray[np.float64], n_ref: int, uvs: list[NDArray[np.float64]],
                                  uhs: list[tuple[NDArray[np.float64],
                                                  NDArray[np.float64]]], designs_full: list[NDArray[np.float64]],
                                  designs_hi: list[NDArray[np.float64]], chord_tol: float, apply_clip: bool,
                                  sigma_clip: float) -> tuple[list[tuple], list[tuple]]:
    """Collect 1-to-1 external reference ties and weights for every frame.

    Parameters
    ----------
    frames
        Input frame metadata and positional uncertainties.
    wcs_cur
        Current per-frame WCS estimates.
    frame_sky_deg
        Projected global tangent-plane sky coordinates (degrees) per frame.
    frame_sky_xyz
        Unit sphere sky coordinates per frame.
    ref_tree
        3D chord-distance KD-tree over the reference catalog.
    ref_sky_deg
        Reference catalog coordinates projected onto the global tangent plane.
    ref_var_deg2
        Reference astrometric variances in square degrees.
    n_ref
        Total number of reference catalog stars.
    uvs
        Pixel offsets from ``CRPIX`` per frame (for shared distortion steps).
    uhs
        Normalized ``[-1, 1]`` detector coordinates per frame.
    designs_full, designs_hi
        Full and higher-order (degree >= 2) Vandermonde design matrices.
    chord_tol
        3D unit-sphere chord matching threshold.
    apply_clip
        Whether to zero outlier weights via MAD clipping.
    sigma_clip
        Rejection threshold multiplier for MAD clipping.

    Returns
    -------
    ext_ind, ext_sh : tuple[list[tuple], list[tuple]]
        External observation records formatted for independent polynomial and
        shared Gauss-Newton bundle solves.
    """
    del n_ref
    ext_ind: list[tuple] = []
    ext_sh: list[tuple] = []

    for m in range(len(frames)):
        if not frames[m].fit_external:
            continue
        f_arr, r_arr, _ = unique_nearest(frame_sky_xyz[m], ref_tree, chord_tol)
        if not len(f_arr):
            continue

        pix_scale_deg = float(np.sqrt(abs(np.linalg.det(linear_matrix(wcs_cur[m])))))
        f_err = _frame_sigma_deg(frames[m], f_arr, pix_scale_deg)
        w_m = 1.0 / (f_err**2 + ref_var_deg2[r_arr])
        if apply_clip:
            res_deg = np.linalg.norm(frame_sky_deg[m][f_arr] - ref_sky_deg[r_arr], axis=1)
            w_m = mad_clip_weights(res_deg, w_m, sigma_clip)

        ext_ind.append((m, designs_full[m][f_arr], ref_sky_deg[r_arr], w_m))
        ext_sh.append((m, uvs[m][f_arr], uhs[m][0][f_arr], designs_hi[m][f_arr], ref_sky_deg[r_arr], w_m))
    return ext_ind, ext_sh


@measured('logpolar.internal_matches')
def collect_internal_observations(frames: Sequence[LogPolarFrameInput], wcs_cur: list[WCS],
                                  frame_sky_deg: list[NDArray[np.float64]], frame_sky_xyz: list[NDArray[np.float64]],
                                  uvs: list[NDArray[np.float64]], designs_full: list[NDArray[np.float64]],
                                  designs_hi: list[NDArray[np.float64]], chord_tol: float, apply_clip: bool,
                                  sigma_clip: float) -> tuple[list[tuple], list[tuple]]:
    """Collect mutual overlap ties and weights across overlapping frame pairs.

    Parameters
    ----------
    frames
        Input frame metadata and positional uncertainties.
    wcs_cur
        Current per-frame WCS estimates.
    frame_sky_deg, frame_sky_xyz
        Global tangent-plane (degrees) and unit-sphere sky positions per frame.
    uvs
        Pixel offsets from ``CRPIX`` per frame.
    designs_full, designs_hi
        Full and degree >= 2 polynomial design matrices per frame.
    chord_tol
        3D chord matching threshold used to detect overlaps and pair stars.
    apply_clip
        Whether to zero outlier pair weights via MAD clipping.
    sigma_clip
        Rejection threshold multiplier for MAD clipping.

    Returns
    -------
    int_ind, int_sh : tuple[list[tuple], list[tuple]]
        Internal overlap observation records formatted for independent and
        shared bundle solves.
    """
    int_ind: list[tuple] = []
    int_sh: list[tuple] = []

    for m, n in overlapping_pairs(frame_sky_xyz, chord_tol):
        im, jn = mutual_pairs(frame_sky_xyz[m], frame_sky_xyz[n], radius=chord_tol)
        if len(im) == 0:
            continue

        pm_deg = float(np.sqrt(abs(np.linalg.det(linear_matrix(wcs_cur[m])))))
        pn_deg = float(np.sqrt(abs(np.linalg.det(linear_matrix(wcs_cur[n])))))
        em = _frame_sigma_deg(frames[m], im, pm_deg)
        en = _frame_sigma_deg(frames[n], jn, pn_deg)
        w_int = 1.0 / (em**2 + en**2)
        if apply_clip:
            res_i = np.linalg.norm(frame_sky_deg[m][im] - frame_sky_deg[n][jn], axis=1)
            w_int = mad_clip_weights(res_i, w_int, sigma_clip)

        int_ind.append((m, n, designs_full[m][im], designs_full[n][jn], w_int))
        int_sh.append((m, n, uvs[m][im], uvs[n][jn], designs_hi[m][im], designs_hi[n][jn], w_int))
    return int_ind, int_sh


def _supported_frames(mat_a: sparse.csr_matrix, n_frames: int, n_terms: int) -> tuple[np.ndarray, np.ndarray]:
    # Iteratively prune frames whose own block is rank-deficient, dropping ties
    # that involve them so they neither destabilize neighbors nor leak NaNs.
    supported = np.ones(n_frames, dtype=bool)
    while True:
        if supported.all():
            excluded = np.empty(0, dtype=int)
        else:
            excluded = np.concatenate(
                [np.arange(m * n_terms, (m + 1) * n_terms) for m in range(n_frames) if not supported[m]])
        usable_rows = np.asarray(mat_a[:, excluded].getnnz(axis=1)).ravel() == 0
        removed: list[int] = []
        for m in np.flatnonzero(supported):
            block = mat_a[usable_rows, m * n_terms:(m + 1) * n_terms]
            nonzero = np.asarray(block.getnnz(axis=1)).ravel() > 0
            try:
                checked_lstsq(block[nonzero], np.zeros(np.count_nonzero(nonzero)))
            except ValueError:
                removed.append(int(m))
        if not removed:
            break
        supported[removed] = False
    return supported, usable_rows


def _fit_anchored_frames(active_component: list[int], ext_obs: list[tuple], ext_weights_scale: float,
                         outputs: np.ndarray) -> None:
    for m in active_component:
        observations = [row for row in ext_obs if row[0] == m]
        if not observations or ext_weights_scale <= 0:
            continue
        design = np.vstack([row[1] for row in observations])
        targets = np.vstack([row[2] for row in observations])
        weights_m = np.sqrt(np.concatenate([row[3] for row in observations]))
        weights_m /= max(float(weights_m.max()), 1.0)
        try:
            outputs[m] = checked_lstsq(design * weights_m[:, None], targets * weights_m[:, None])
        except ValueError:
            continue


@measured('logpolar.independent_fit')
def solve_independent_step(n_frames: int, n_terms: int, ext_obs: list[tuple], int_obs: list[tuple],
                           ext_weights_scale: float,
                           int_weights_scale: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve per-frame independent polynomial bundle adjustment by components.

    Each connected component in the frame-overlap graph must contain at least
    one externally catalog-anchored frame; rank-deficient or unanchored frames
    remain ``NaN`` rather than being regularized toward zero.

    Parameters
    ----------
    n_frames
        Number of input frames.
    n_terms
        Polynomial basis size per coordinate per frame.
    ext_obs
        External constraint blocks ``(frame_idx, design, target_sky, weight)``.
    int_obs
        Overlap constraint blocks ``(m, n, design_m, design_n, weight)``.
    ext_weights_scale, int_weights_scale
        Global relative scalars weighting external vs. internal ties.

    Returns
    -------
    cx, cy : ndarray of shape (n_frames, n_terms)
        Solved tangent-plane polynomial coefficients for ``xi`` and ``eta``,
        with ``NaN`` rows for uncalibrated frames.
    """
    rows: list[NDArray[np.int32]] = []
    cols: list[NDArray[np.int32]] = []
    vals: list[NDArray[np.float64]] = []
    rhs_x: list[NDArray[np.float64]] = []
    rhs_y: list[NDArray[np.float64]] = []
    w_list: list[NDArray[np.float64]] = []
    eq_cursor = 0

    for m, des_m, target_xy, w_m in ext_obs:
        n_eq = len(des_m)
        if n_eq == 0:
            continue
        r_idx = np.repeat(np.arange(eq_cursor, eq_cursor + n_eq, dtype=np.int32), n_terms)
        c_idx = np.tile(np.arange(m * n_terms, (m + 1) * n_terms, dtype=np.int32), n_eq)
        rows.append(r_idx)
        cols.append(c_idx)
        vals.append(des_m.ravel())
        rhs_x.append(target_xy[:, 0])
        rhs_y.append(target_xy[:, 1])
        w_list.append(ext_weights_scale * w_m)
        eq_cursor += n_eq

    for m, n, des_m, des_n, w_int in int_obs:
        n_eq = len(des_m)
        if n_eq == 0:
            continue
        r_base = np.repeat(np.arange(eq_cursor, eq_cursor + n_eq, dtype=np.int32), n_terms)
        c_m = np.tile(np.arange(m * n_terms, (m + 1) * n_terms, dtype=np.int32), n_eq)
        c_n = np.tile(np.arange(n * n_terms, (n + 1) * n_terms, dtype=np.int32), n_eq)
        rows.extend([r_base, r_base])
        cols.extend([c_m, c_n])
        vals.extend([des_m.ravel(), -des_n.ravel()])
        zeros = np.zeros(n_eq, dtype=np.float64)
        rhs_x.append(zeros)
        rhs_y.append(zeros)
        w_list.append(int_weights_scale * w_int)
        eq_cursor += n_eq

    # Unsupported frames remain NaN so downstream steps never treat zero-filled
    # polynomial rows as valid WCS calibrations.
    outputs = np.full((n_frames, n_terms, 2), np.nan)
    if eq_cursor == 0:
        return outputs[:, :, 0], outputs[:, :, 1]

    raw_w = np.concatenate(w_list)
    weights = np.sqrt(raw_w / max(np.max(raw_w), 1.0))
    mat_a = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(eq_cursor, n_frames * n_terms)).tocsr()
    mat_a = sparse.diags(weights) @ mat_a
    mat_a.eliminate_zeros()
    rhs = (np.column_stack([np.concatenate(rhs_x), np.concatenate(rhs_y)]) * weights[:, None])

    supported, usable_rows = _supported_frames(mat_a, n_frames, n_terms)

    anchors = {m for m, _d, _t, w in ext_obs if ext_weights_scale > 0 and np.any(w > 0)}
    edges = [(m, n) for m, n, _dm, _dn, w in int_obs if int_weights_scale > 0 and np.any(w > 0)]
    for component in graph_components(n_frames, edges):
        active_component = [m for m in component if supported[m]]
        if not anchors.intersection(active_component):
            continue
        columns = np.concatenate([np.arange(m * n_terms, (m + 1) * n_terms) for m in active_component])
        submatrix = mat_a[:, columns]
        relevant = (np.asarray(submatrix.getnnz(axis=1)).ravel() > 0) & usable_rows
        try:
            coefficients = checked_lstsq(submatrix[relevant], rhs[relevant])
        except ValueError:
            # A weak bridge to an underconstrained cluster can make the joint
            # system singular; fall back to solving anchored frames individually.
            _fit_anchored_frames(active_component, ext_obs, ext_weights_scale, outputs)
            continue
        outputs[active_component] = coefficients.reshape(len(active_component), n_terms, 2)

    return outputs[:, :, 0], outputs[:, :, 1]


def _accumulate_shared_external_blocks(ext_data: list[tuple], t_m: NDArray[np.float64], cd_m: NDArray[np.float64],
                                       cf: NDArray[np.float64], cg: NDArray[np.float64], n_lin_total: int, n_hi: int,
                                       n_tot: int, ext_w_scale: float, blocks_a: list[sparse.csr_matrix],
                                       blocks_b: list[NDArray[np.float64]],
                                       blocks_w: list[NDArray[np.float64]]) -> None:
    """Append external catalog Jacobian and residual blocks for shared distortion."""
    for m, uv, _uh, des_hi, tgt, w in ext_data:
        if len(uv) == 0:
            continue
        n_eq = len(uv)
        uv_c = uv + np.column_stack([des_hi @ cf, des_hi @ cg])
        res = tgt - (t_m[m] + uv_c @ cd_m[m].T)

        ax = sparse.lil_matrix((n_eq, n_tot), dtype=np.float64)
        ay = sparse.lil_matrix((n_eq, n_tot), dtype=np.float64)
        off_m = 6 * m
        ax[:, off_m + 0] = 1.0
        ax[:, off_m + 1] = uv_c[:, 0]
        ax[:, off_m + 2] = uv_c[:, 1]
        ay[:, off_m + 3] = 1.0
        ay[:, off_m + 4] = uv_c[:, 0]
        ay[:, off_m + 5] = uv_c[:, 1]

        ax[:, n_lin_total:n_lin_total + n_hi] = cd_m[m, 0, 0] * des_hi
        ax[:, n_lin_total + n_hi:] = cd_m[m, 0, 1] * des_hi
        ay[:, n_lin_total:n_lin_total + n_hi] = cd_m[m, 1, 0] * des_hi
        ay[:, n_lin_total + n_hi:] = cd_m[m, 1, 1] * des_hi

        blocks_a.extend([ax.tocsr(), ay.tocsr()])
        blocks_b.extend([res[:, 0], res[:, 1]])
        sw = np.sqrt(ext_w_scale * w)
        blocks_w.extend([sw, sw])


def _accumulate_shared_internal_blocks(int_data: list[tuple], t_m: NDArray[np.float64], cd_m: NDArray[np.float64],
                                       cf: NDArray[np.float64], cg: NDArray[np.float64], n_lin_total: int, n_hi: int,
                                       n_tot: int, int_w_scale: float, blocks_a: list[sparse.csr_matrix],
                                       blocks_b: list[NDArray[np.float64]],
                                       blocks_w: list[NDArray[np.float64]]) -> None:
    """Append internal overlap Jacobian and residual blocks for shared distortion."""
    for m, n, um, un, dm_hi, dn_hi, w in int_data:
        if len(um) == 0:
            continue
        n_eq = len(um)
        um_c = um + np.column_stack([dm_hi @ cf, dm_hi @ cg])
        un_c = un + np.column_stack([dn_hi @ cf, dn_hi @ cg])
        res_diff = (t_m[n] + un_c @ cd_m[n].T) - (t_m[m] + um_c @ cd_m[m].T)

        ax = sparse.lil_matrix((n_eq, n_tot), dtype=np.float64)
        ay = sparse.lil_matrix((n_eq, n_tot), dtype=np.float64)
        off_m = 6 * m
        off_n = 6 * n
        ax[:, off_m + 0] = 1.0
        ax[:, off_m + 1] = um_c[:, 0]
        ax[:, off_m + 2] = um_c[:, 1]
        ax[:, off_n + 0] = -1.0
        ax[:, off_n + 1] = -un_c[:, 0]
        ax[:, off_n + 2] = -un_c[:, 1]

        ay[:, off_m + 3] = 1.0
        ay[:, off_m + 4] = um_c[:, 0]
        ay[:, off_m + 5] = um_c[:, 1]
        ay[:, off_n + 3] = -1.0
        ay[:, off_n + 4] = -un_c[:, 0]
        ay[:, off_n + 5] = -un_c[:, 1]

        ax[:, n_lin_total:n_lin_total + n_hi] = (cd_m[m, 0, 0] * dm_hi - cd_m[n, 0, 0] * dn_hi)
        ax[:, n_lin_total + n_hi:] = cd_m[m, 0, 1] * dm_hi - cd_m[n, 0, 1] * dn_hi
        ay[:, n_lin_total:n_lin_total + n_hi] = (cd_m[m, 1, 0] * dm_hi - cd_m[n, 1, 0] * dn_hi)
        ay[:, n_lin_total + n_hi:] = cd_m[m, 1, 1] * dm_hi - cd_m[n, 1, 1] * dn_hi

        blocks_a.extend([ax.tocsr(), ay.tocsr()])
        blocks_b.extend([res_diff[:, 0], res_diff[:, 1]])
        sw = np.sqrt(int_w_scale * w)
        blocks_w.extend([sw, sw])


@measured('logpolar.shared_fit')
def solve_shared_step(
        n_frames: int, exps_full: list[tuple[int, int]], ext_data: list[tuple], int_data: list[tuple],
        ext_w_scale: float, int_w_scale: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Simultaneous Gauss-Newton adjustment for shared focal-plane optics.

    Fits linear pointing and affine ``CD`` matrices per frame coupled with a
    single shared set of higher-order focal-plane distortion polynomials
    ``(cf, cg)`` common to every exposure.

    Parameters
    ----------
    n_frames
        Total number of input frames.
    exps_full
        Full polynomial exponent list (first 3 entries are constant + linear).
    ext_data, int_data
        External and internal observation blocks built for shared adjustment.
    ext_w_scale, int_w_scale
        Global relative scalars weighting external vs. internal observations.

    Returns
    -------
    t_m : ndarray of shape (n_frames, 2)
        Per-frame tangent-plane translation offsets (``NaN`` if uncalibrated).
    cd_m : ndarray of shape (n_frames, 2, 2)
        Per-frame local affine matrices mapping corrected detector pixels to sky
        degrees.
    cf, cg : ndarray of shape (n_hi,)
        Shared higher-order focal-plane distortion coefficients.
    """
    n_hi = len(exps_full[3:])
    lin_ext = [(m, np.column_stack([np.ones(len(uv)), uv]), tgt, w) for m, uv, _uh, _d, tgt, w in ext_data]
    lin_int = [(m, n, np.column_stack([np.ones(len(um)), um]), np.column_stack([np.ones(len(un)), un]), w,
                ) for m, n, um, un, _dm, _dn, w in int_data]

    # Seed per-frame affine poses with an independent linear bundle before
    # linearizing around the shared optical distortion parameters.
    cx_lin, cy_lin = solve_independent_step(n_frames, 3, lin_ext, lin_int, ext_w_scale, int_w_scale)
    t_m = np.column_stack([cx_lin[:, 0], cy_lin[:, 0]])
    cd_m = np.zeros((n_frames, 2, 2), dtype=np.float64)
    cd_m[:, 0, 0] = cx_lin[:, 1]
    cd_m[:, 0, 1] = cx_lin[:, 2]
    cd_m[:, 1, 0] = cy_lin[:, 1]
    cd_m[:, 1, 1] = cy_lin[:, 2]

    supported = np.all(np.isfinite(t_m), axis=1)
    ext_data = [row for row in ext_data if supported[row[0]]]
    int_data = [row for row in int_data if supported[row[0]] and supported[row[1]]]

    cf = np.zeros(n_hi, dtype=np.float64)
    cg = np.zeros(n_hi, dtype=np.float64)
    if n_hi == 0:
        return t_m, cd_m, cf, cg

    n_lin_total = 6 * n_frames
    n_tot = n_lin_total + 2 * n_hi

    for _ in range(4):
        blocks_a: list[sparse.csr_matrix] = []
        blocks_b: list[NDArray[np.float64]] = []
        blocks_w: list[NDArray[np.float64]] = []
        _accumulate_shared_external_blocks(ext_data, t_m, cd_m, cf, cg, n_lin_total, n_hi, n_tot, ext_w_scale, blocks_a,
                                           blocks_b, blocks_w)
        _accumulate_shared_internal_blocks(int_data, t_m, cd_m, cf, cg, n_lin_total, n_hi, n_tot, int_w_scale, blocks_a,
                                           blocks_b, blocks_w)
        if not blocks_a:
            break

        mat_b = sparse.vstack(blocks_a, format='csr')
        vec_b = np.concatenate(blocks_b)
        sw_b = np.concatenate(blocks_w)
        pos_sb = sw_b[sw_b > 0.0]
        sw_scale = max(float(np.median(pos_sb)), 1.0) if len(pos_sb) > 0 else 1.0
        sw_norm = sw_b / sw_scale
        active = np.asarray(mat_b.getnnz(axis=0)).ravel() > 0

        try:
            substep = checked_lstsq(sparse.diags(sw_norm) @ mat_b[:, active], vec_b * sw_norm)[:, 0]
        except ValueError:
            # Shared distortion cannot be identified from the active ties;
            # mark the bundle uncalibrated rather than invent coefficients.
            t_m[:] = np.nan
            cd_m[:] = np.nan
            break

        step = np.zeros(n_tot)
        step[active] = substep

        for m in range(n_frames):
            off_m = 6 * m
            t_m[m, 0] += step[off_m + 0]
            t_m[m, 1] += step[off_m + 3]
            cd_m[m, 0, 0] += step[off_m + 1]
            cd_m[m, 0, 1] += step[off_m + 2]
            cd_m[m, 1, 0] += step[off_m + 4]
            cd_m[m, 1, 1] += step[off_m + 5]
        cf += step[n_lin_total:n_lin_total + n_hi]
        cg += step[n_lin_total + n_hi:]
        if float(np.max(np.abs(step[n_lin_total:]))) < 1e-6:
            break

    return t_m, cd_m, cf, cg


@measured('logpolar.export_wcs')
def export_frame_wcs(frame_shape: tuple[int, int], crpix0: tuple[float, float], m_global: NDArray[np.float64],
                     rad2deg: float, eval_global_sky_deg: Callable[[NDArray[np.float64], NDArray[np.float64]],
                                                                   tuple[NDArray[np.float64], NDArray[np.float64]]],
                     *, distort_order: int, output_wcs: str) -> WCS:
    """Convert global tangent-plane model into a local FITS WCS (SIP or TPV).

    Parameters
    ----------
    frame_shape
        Detector image shape ``(ny, nx)``.
    crpix0
        Desired 0-based ``CRPIX`` pixel center for the exported WCS.
    m_global
        Orthonormal tangent basis ``[e_east, e_north, center_xyz]`` of the
        shared bundle plane.
    rad2deg
        Degree-per-radian scale factor matching ``eval_global_sky_deg`` units.
    eval_global_sky_deg
        Evaluates ``(xi_deg, eta_deg)`` on ``(gx, gy)`` pixel arrays.
    distort_order
        Polynomial order for SIP or TPV export.
    output_wcs
        Output FITS WCS distortion representation.

    Returns
    -------
    astropy.wcs.WCS
        Re-centered per-frame WCS reproducing the bundle solution.
    """
    ny = int(frame_shape[0])
    nx = int(frame_shape[1])
    px_x, px_y = np.meshgrid(np.linspace(0.0, max(nx - 1.0, 1.0), 21), np.linspace(0.0, max(ny - 1.0, 1.0), 21))
    px_grid = np.column_stack([px_x.ravel(), px_y.ravel()])
    xi_deg, eta_deg = eval_global_sky_deg(px_grid[:, 0], px_grid[:, 1])

    # Negate xi because world_plane_project measures xi positive along e_west
    # while gnomonic_deproject expects +e_east in component 0.
    sky_grid = gnomonic_deproject(np.column_stack([-xi_deg / rad2deg, eta_deg / rad2deg]), m_global)
    xi_c, eta_c = eval_global_sky_deg(np.array([crpix0[0]]), np.array([crpix0[1]]))
    c_xyz = gnomonic_deproject(np.array([-float(xi_c[0]) / rad2deg, float(eta_c[0]) / rad2deg]), m_global)

    w_lin = fit_tan_wcs(px_grid, sky_grid, crpix0=crpix0, crval_xyz=c_xyz, n_iter=3, allow_shear=True)
    if distort_order >= 2:
        eff_wcs = fit_sip_distortion(w_lin, px_grid, sky_grid, order=distort_order, inv_order=distort_order + 1,
                                     image_shape=frame_shape)
    else:
        eff_wcs = w_lin

    if output_wcs == 'tpv':
        return sip_to_tpv(eff_wcs, image_shape=frame_shape, order=max(distort_order, 2))
    return eff_wcs
