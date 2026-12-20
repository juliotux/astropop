"""Forward/inverse FITS SIP distortion fitting and iterative WCS refinement."""

from __future__ import annotations

import numpy as np
from astropy.wcs import WCS, Sip
from numpy.typing import ArrayLike, NDArray

from ..deadline import check_deadline
from ..geometry import gnomonic_deproject, radec_to_xyz, world_plane_project, xyz_to_radec
from ..kdtree import RadiusKDTree
from ..matching import unique_nearest
from ..polynomial import design_matrix as _eval_design
from ..polynomial import monomial_exponents as _sip_monomial_exponents
from ..statistics import radial_clip_scale
from ..validation import integer, points, vector
from .tan import fit_tan_wcs
from .utils import linear_matrix, make_tan_wcs

__all__ = ['fit_sip_distortion', 'tweak_wcs']


def _solve_forward_sip_coefs(u_px: NDArray[np.float64], v_px: NDArray[np.float64], ideal_uv: NDArray[np.float64],
                             exps_full: list[tuple[int, int]], weights: NDArray[np.float64],
                             sigma_clip: float | None) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit normalized forward SIP polynomials with optional MAD sigma clipping."""
    # Scale pixel coordinates into [-1, 1] so high-order powers remain conditioned.
    scale_u = max(float(np.max(np.abs(u_px))), 1.0)
    scale_v = max(float(np.max(np.abs(v_px))), 1.0)
    design_norm = _eval_design(u_px, v_px, exps_full, scale_u=scale_u, scale_v=scale_v)

    inliers = np.all(np.isfinite(ideal_uv), axis=1)
    n_passes = 2 if sigma_clip is not None else 1
    coef_u = np.zeros(len(exps_full), dtype=np.float64)
    coef_v = np.zeros(len(exps_full), dtype=np.float64)

    for _ in range(n_passes):
        sqrt_w = np.sqrt(weights[inliers])[:, None]
        lhs = design_norm[inliers] * sqrt_w
        cu_n, _, rank, _ = np.linalg.lstsq(lhs, ideal_uv[inliers, 0:1] * sqrt_w, rcond=None)
        if rank < len(exps_full):
            raise ValueError('SIP constraints are rank deficient.')

        cv_n, _, _, _ = np.linalg.lstsq(lhs, ideal_uv[inliers, 1:2] * sqrt_w, rcond=None)
        coef_u = cu_n.ravel()
        coef_v = cv_n.ravel()

        if sigma_clip is not None:
            res = np.hypot(ideal_uv[:, 0] - design_norm @ coef_u, ideal_uv[:, 1] - design_norm @ coef_v)
            r_std = radial_clip_scale(res[inliers], 1e-6)
            new_inliers = np.all(np.isfinite(ideal_uv), axis=1) & (res <= float(sigma_clip) * r_std)
            if np.count_nonzero(new_inliers) > len(exps_full):
                inliers = new_inliers

    for k, (p, q) in enumerate(exps_full):
        denom = (scale_u**p) * (scale_v**q)
        coef_u[k] /= denom
        coef_v[k] /= denom
    return coef_u, coef_v


def _fit_inverse_sip_grid(a_mat: NDArray[np.float64], b_mat: NDArray[np.float64], exps_hi: list[tuple[int, int]],
                          u_px: NDArray[np.float64], v_px: NDArray[np.float64], crpix0: tuple[float, float],
                          image_shape: tuple[int, int] | None,
                          inv_order: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Invert forward SIP coefficients `(A, B)` to `(AP, BP)` on a 33x33 grid."""
    if image_shape is not None:
        height, width = image_shape
        u_grid = np.linspace(-crpix0[0], width - 1 - crpix0[0], 33)
        v_grid = np.linspace(-crpix0[1], height - 1 - crpix0[1], 33)
    else:
        u_grid = np.linspace(u_px.min(), u_px.max(), 33)
        v_grid = np.linspace(v_px.min(), v_px.max(), 33)

    grid_u, grid_v = np.meshgrid(u_grid, v_grid)
    u_flat = grid_u.ravel()
    v_flat = grid_v.ravel()

    f_val = np.zeros_like(u_flat)
    g_val = np.zeros_like(v_flat)
    for p, q in exps_hi:
        term = (u_flat**p) * (v_flat**q)
        f_val += a_mat[p, q] * term
        g_val += b_mat[p, q] * term

    cap_u = u_flat + f_val
    cap_v = v_flat + g_val

    exps_inv = _sip_monomial_exponents(inv_order, min_power=0)
    scale_cu = max(float(np.max(np.abs(cap_u))), 1.0)
    scale_cv = max(float(np.max(np.abs(cap_v))), 1.0)
    design_inv = _eval_design(cap_u, cap_v, exps_inv, scale_u=scale_cu, scale_v=scale_cv)

    ap_coef, _, _, _ = np.linalg.lstsq(design_inv, u_flat - cap_u, rcond=None)
    bp_coef, _, _, _ = np.linalg.lstsq(design_inv, v_flat - cap_v, rcond=None)

    ap_mat = np.zeros((inv_order + 1, inv_order + 1), dtype=np.float64)
    bp_mat = np.zeros((inv_order + 1, inv_order + 1), dtype=np.float64)
    for k, (p, q) in enumerate(exps_inv):
        scale_pq = (scale_cu**p) * (scale_cv**q)
        ap_mat[p, q] = ap_coef[k] / scale_pq
        bp_mat[p, q] = bp_coef[k] / scale_pq
    return ap_mat, bp_mat


def fit_sip_distortion(wcs: WCS, pixel_xy: ArrayLike, sky_xyz: ArrayLike, order: int = 2, inv_order: int | None = None,
                       image_shape: tuple[int, int] | None = None, weights: ArrayLike | None = None,
                       sigma_clip: float | None = None) -> WCS:
    """Fit forward ``(A, B)`` and inverse ``(AP, BP)`` FITS SIP polynomials.

    Constant and linear distortion terms solved against the base WCS are
    absorbed cleanly into ``CRVAL`` and ``CD`` so ``A/B`` remain purely
    nonlinear (degree >= 2) distortion corrections.

    Parameters
    ----------
    wcs
        Initial linear ``RA---TAN`` WCS providing ``CRPIX``, ``CRVAL``, and ``CD``.
    pixel_xy
        Zero-based star pixel coordinates.
    sky_xyz
        Matched ICRS unit sky vectors.
    order
        Forward SIP polynomial degree (``>= 2``).
    inv_order
        Inverse SIP polynomial degree (defaults to ``order + 1`` for smooth inversion).
    image_shape
        Image dimensions ``(ny, nx)`` bounding the inverse polynomial grid.
    weights
        Positive per-star weights.
    sigma_clip
        Optional MAD outlier threshold applied before finalizing ``(A, B)``.

    Returns
    -------
    astropy.wcs.WCS
        New ``RA---TAN-SIP`` / ``DEC--TAN-SIP`` WCS with ``wcs.sip`` attached.

    Raises
    ------
    ValueError
        If fewer matched stars are supplied than required by ``order``, or the
        polynomial system is rank deficient.
    """
    order = integer(order, 'SIP order', minimum=2)
    eff_inv_order = ((order + 1) if inv_order is None else integer(inv_order, 'inverse SIP order', minimum=1))

    px = points(pixel_xy, 'pixel_xy')
    sky = points(sky_xyz, 'sky_xyz', columns=3)
    if len(px) != len(sky):
        raise ValueError('pixel_xy and sky_xyz lengths must match.')

    exps_full = _sip_monomial_exponents(order, min_power=0)
    if px.shape[0] <= len(exps_full):
        raise ValueError(f'Need more than {len(exps_full)} matched stars to fit SIP order {order}, '
                         f'got {px.shape[0]}.')

    crpix0 = (float(wcs.wcs.crpix[0]) - 1.0, float(wcs.wcs.crpix[1]) - 1.0)
    crval_xyz = radec_to_xyz(wcs.wcs.crval[0], wcs.wcs.crval[1])
    cd_deg = linear_matrix(wcs)
    rad2deg = 180.0 / np.pi

    u_px = px[:, 0] - crpix0[0]
    v_px = px[:, 1] - crpix0[1]
    world_deg = world_plane_project(sky, crval_xyz, scale=rad2deg)
    ideal_uv = world_deg @ np.linalg.inv(cd_deg).T

    w_base = (np.ones(px.shape[0], dtype=np.float64)
              if weights is None else vector(weights, len(px), 'weights', positive=True))
    coef_u, coef_v = _solve_forward_sip_coefs(u_px, v_px, ideal_uv, exps_full, w_base, sigma_clip)

    # Fold constant shift into CRVAL and linear Jacobian into CD so FITS SIP
    # A/B tables contain strictly quadratic and higher distortion terms.
    shift_deg = cd_deg @ np.array([coef_u[0], coef_v[0]], dtype=np.float64)
    crval_new = gnomonic_deproject(np.array([-shift_deg[0] / rad2deg, shift_deg[1] / rad2deg], dtype=np.float64),
                                   crval_xyz)
    lin_uv = np.array([[coef_u[1], coef_u[2]], [coef_v[1], coef_v[2]]], dtype=np.float64)
    cd_new = cd_deg @ lin_uv

    lin_inv = np.linalg.inv(lin_uv)
    a_mat = np.zeros((order + 1, order + 1), dtype=np.float64)
    b_mat = np.zeros((order + 1, order + 1), dtype=np.float64)
    for k, (p, q) in enumerate(exps_full[3:], start=3):
        nl = lin_inv @ np.array([coef_u[k], coef_v[k]], dtype=np.float64)
        a_mat[p, q] = nl[0]
        b_mat[p, q] = nl[1]

    ap_mat, bp_mat = _fit_inverse_sip_grid(a_mat, b_mat, exps_full[3:], u_px, v_px, crpix0, image_shape, eff_inv_order)

    crpix_fits = [float(crpix0[0]) + 1.0, float(crpix0[1]) + 1.0]
    sip_obj = Sip(a_mat, b_mat, ap_mat, bp_mat, crpix_fits)
    return make_tan_wcs(crpix0, crval_new, cd_new, sip=sip_obj)


def _tweak_single_pass(curr_wcs: WCS, fld: NDArray[np.float64], sky: NDArray[np.float64], ra_ref: NDArray[np.float64],
                       dec_ref: NDArray[np.float64], ny: int, nx: int, crpix0: tuple[float, float], r_px: float, *,
                       sip_order: int | None, inv_order: int | None, sigma_clip: float | None,
                       w_all: NDArray[np.float64] | None) -> tuple[WCS, NDArray[np.int32], NDArray[np.int32]] | None:
    """Execute one cross-match expansion and TAN+SIP refit pass."""
    rx, ry = curr_wcs.all_world2pix(ra_ref, dec_ref, 0)
    in_box = (np.isfinite(rx) & np.isfinite(ry) & (rx >= -15.0) & (rx <= nx + 15.0) & (ry >= -15.0) & (ry <= ny + 15.0))
    if not np.any(in_box):
        return None

    ref_px = np.column_stack([rx[in_box], ry[in_box]])
    ref_global_ids = np.flatnonzero(in_box)
    f_idx, r_local, _ = unique_nearest(fld, RadiusKDTree(ref_px), float(r_px))
    if len(f_idx) < 4:
        return None

    r_idx = ref_global_ids[r_local].astype(np.int32)
    w_sub = None if w_all is None else w_all[f_idx]

    w_out = fit_tan_wcs(fld[f_idx], sky[r_idx], crpix0=crpix0, n_iter=4, allow_shear=True, weights=w_sub,
                        sigma_clip=sigma_clip)
    if sip_order is not None and sip_order >= 2:
        min_sip_pts = (sip_order + 1) * (sip_order + 2) // 2 + 4
        if len(f_idx) >= min_sip_pts:
            eff_inv = (sip_order + 1) if inv_order is None else int(inv_order)
            w_out = fit_sip_distortion(w_out, fld[f_idx], sky[r_idx], order=sip_order, inv_order=eff_inv,
                                       image_shape=(ny, nx), weights=w_sub, sigma_clip=sigma_clip)
    return w_out, f_idx, r_idx


def tweak_wcs(wcs: WCS, field_xy: ArrayLike, ref_xyz: ArrayLike, image_shape: tuple[int, int], *,
              sip_order: int | None = 2, inv_order: int | None = None, match_radii_px: tuple[float,
                                                                                             ...] = (8.0, 4.0, 2.5),
              sigma_clip: float | None = 3.0, weights: ArrayLike | None = None,
              deadline: float | None = None) -> tuple[WCS, NDArray[np.int32], NDArray[np.int32]]:
    """Expand cross-matches iteratively and refine TAN+SIP distortion.

    Analogous to Astrometry.net's ``tweak2``: tightens the cross-match radius
    across passes as distortion terms bring field corners into sub-pixel lock.

    Parameters
    ----------
    wcs
        Initial celestial WCS solution.
    field_xy
        Measured 0-based detector star centroids.
    ref_xyz
        Catalog reference ICRS unit direction vectors.
    image_shape
        Image height and width ``(ny, nx)`` in pixels.
    sip_order
        Forward SIP order to fit once enough matched stars exist; ``None`` fits
        linear TAN only.
    inv_order
        Inverse SIP polynomial degree (defaults to ``sip_order + 1``).
    match_radii_px
        Decreasing cross-match radii per refinement pass in pixels.
    sigma_clip
        MAD sigma-clipping threshold during TAN and SIP parameter fits.
    weights
        Positive weights per field star.
    deadline
        Absolute ``time.monotonic()`` wall-clock timeout.

    Returns
    -------
    refined_wcs : astropy.wcs.WCS
        Refined TAN or TAN-SIP WCS.
    matched_f : ndarray of int32
        Matched indices into ``field_xy`` from the final converging pass.
    matched_r : ndarray of int32
        Matched indices into ``ref_xyz`` from the final converging pass.
    """
    fld = np.asarray(field_xy, dtype=np.float64)
    sky = np.asarray(ref_xyz, dtype=np.float64)
    ny = int(image_shape[0])
    nx = int(image_shape[1])
    crpix0 = (float(wcs.wcs.crpix[0]) - 1.0, float(wcs.wcs.crpix[1]) - 1.0)
    w_all = None if weights is None else np.asarray(weights, dtype=np.float64)

    ra_ref, dec_ref = xyz_to_radec(sky)
    curr_wcs = wcs
    best_f = np.empty(0, dtype=np.int32)
    best_r = np.empty(0, dtype=np.int32)

    for r_px in match_radii_px:
        check_deadline(deadline)
        step = _tweak_single_pass(curr_wcs, fld, sky, ra_ref, dec_ref, ny, nx, crpix0, float(r_px), sip_order=sip_order,
                                  inv_order=inv_order, sigma_clip=sigma_clip, w_all=w_all)
        check_deadline(deadline)
        if step is not None:
            curr_wcs, best_f, best_r = step

    return curr_wcs, best_f, best_r
