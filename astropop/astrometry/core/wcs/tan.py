"""FITS ``RA---TAN`` / ``DEC--TAN`` WCS fitting and sky residual diagnostics."""

from __future__ import annotations

import numpy as np
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray

from ..geometry import (angular_separation, fit_similarity, gnomonic_deproject, radec_to_xyz, world_plane_project,
                        xyz_to_radec)
from ..statistics import radial_clip_scale
from ..validation import points, positive_scalar, vector
from .utils import make_tan_wcs

__all__ = ['compute_wcs_residuals', 'fit_tan_wcs']

# Legacy internal alias preserved for backwards compatibility.
_wcs_from_cd = make_tan_wcs


def _fit_tan_linear_step(uv_sub: NDArray[np.float64], world_sub: NDArray[np.float64], w_sub: NDArray[np.float64],
                         allow_shear: bool) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve one tangent-plane linear regression step (6-DOF affine or similarity)."""
    if allow_shear and len(uv_sub) >= 3:
        sqrt_w = np.sqrt(w_sub)[:, None]
        design = np.column_stack([np.ones(len(uv_sub), dtype=np.float64), uv_sub])
        coef, _, rank, _ = np.linalg.lstsq(design * sqrt_w, world_sub * sqrt_w, rcond=None)
        if rank < 3:
            raise ValueError('TAN fitting requires noncollinear pixel coordinates.')
        return coef[0], coef[1:3].T

    sim = fit_similarity(uv_sub, world_sub, allow_reflection=True, weights=w_sub)
    return np.array(sim.translation, dtype=np.float64), sim.matrix[:2, :2]


def _update_tan_inliers(uv: NDArray[np.float64], sky: NDArray[np.float64], crval_xyz: NDArray[np.float64],
                        cd_deg: NDArray[np.float64], inliers: NDArray[np.bool_],
                        sigma_clip: float) -> NDArray[np.bool_]:
    """Update the inlier boolean mask via MAD residual rejection in degree space."""
    pred = uv @ cd_deg.T
    w_deg = world_plane_project(sky, crval_xyz, scale=180.0 / np.pi)
    res = np.hypot(w_deg[:, 0] - pred[:, 0], w_deg[:, 1] - pred[:, 1])
    fin = np.isfinite(res)
    if np.count_nonzero(fin) < 5:
        return inliers

    r_std = radial_clip_scale(res[fin], 1e-9)
    new_inliers = fin & (res <= float(sigma_clip) * r_std)
    # Keep at least 4 stars so subsequent 6-DOF affine steps stay well-posed.
    if np.count_nonzero(new_inliers) >= 4:
        return new_inliers
    return inliers


def fit_tan_wcs(pixel_xy: ArrayLike, sky_xyz: ArrayLike, crpix0: tuple[float, float] | None = None,
                crval_xyz: NDArray[np.float64] | None = None, n_iter: int = 4, allow_shear: bool = True,
                weights: ArrayLike | None = None, sigma_clip: float | None = None) -> WCS:
    """Fit a FITS ``RA---TAN`` / ``DEC--TAN`` WCS from pixel and 3D sky pairs.

    Iteratively linearizes the gnomonic tangent projection around ``CRVAL``,
    solving for the updated tangent center and linear ``CD`` matrix so
    distortion from off-axis projection converges to zero at ``CRPIX``.

    Parameters
    ----------
    pixel_xy
        Zero-based detector star coordinates with ``N >= 2``.
    sky_xyz
        Matched ICRS unit sky direction vectors.
    crpix0
        Fixed 0-based reference pixel coordinate. Defaults to weighted centroid.
    crval_xyz
        Initial tangent center direction. Defaults to weighted unit sky centroid.
    n_iter
        Maximum number of linearization / re-centering passes.
    allow_shear
        Permit full 6-DOF affine ``CD`` matrix when ``N >= 3``; set ``False`` to
        constrain ``CD`` to an orthogonal similarity (no skew/anamorphism).
    weights
        Positive per-star weights. Defaults to uniform weights.
    sigma_clip
        MAD sigma-clipping threshold applied between iterations when ``N >= 5``.

    Returns
    -------
    astropy.wcs.WCS
        Fitted linear ``RA---TAN`` / ``DEC--TAN`` WCS.

    Raises
    ------
    ValueError
        If input arrays are mismatched, non-finite, zero-length, or collinear.
    """
    px = points(pixel_xy, 'pixel_xy', min_count=2)
    sky = points(sky_xyz, 'sky_xyz', columns=3, min_count=2)
    if px.shape[0] != sky.shape[0]:
        raise ValueError('fit_tan_wcs requires matching pixel_xy (N, 2) and '
                         'sky_xyz (N, 3) with N >= 2.')
    if int(n_iter) != n_iter or n_iter < 1:
        raise ValueError('n_iter must be a positive integer.')
    if sigma_clip is not None:
        positive_scalar(sigma_clip, 'sigma_clip')
    if np.any(np.linalg.norm(sky, axis=1) == 0):
        raise ValueError('sky_xyz must contain nonzero directions.')

    n_pts = px.shape[0]
    w_base = (np.ones(n_pts, dtype=np.float64) if weights is None else vector(weights, n_pts, 'weights', positive=True))
    inliers = np.ones(n_pts, dtype=bool)

    normalized_weights = w_base / w_base.max()
    normalized_weights /= normalized_weights.sum()
    if crpix0 is None:
        mean_px = np.sum(px * normalized_weights[:, None], axis=0)
        crpix0 = (float(mean_px[0]), float(mean_px[1]))

    if crval_xyz is None:
        tangent_pt = np.sum(sky * normalized_weights[:, None], axis=0)
    else:
        tangent_pt = np.asarray(crval_xyz, dtype=np.float64).reshape(3)
    tangent_pt = tangent_pt / np.linalg.norm(tangent_pt)

    uv = px - np.asarray(crpix0, dtype=np.float64)
    rad2deg = 180.0 / np.pi
    cd_deg = np.eye(2, dtype=np.float64)
    n_steps = max(n_iter, 1)

    for it in range(n_steps):
        world_deg = world_plane_project(sky, tangent_pt, scale=rad2deg)
        valid_proj = np.all(np.isfinite(world_deg), axis=1)
        mask = inliers & valid_proj
        min_required = 3 if allow_shear else 2
        if np.count_nonzero(mask) < min_required:
            mask = valid_proj

        offset_en, cd_deg = _fit_tan_linear_step(uv[mask], world_deg[mask], w_base[mask], allow_shear)

        # Shift CRVAL to match the fitted tangent origin at CRPIX0; deprojection
        # uses (-offset_east, offset_north) matching West-left tangent coords.
        tangent_offset = np.array([-offset_en[0] / rad2deg, offset_en[1] / rad2deg], dtype=np.float64)
        tangent_pt = gnomonic_deproject(tangent_offset, tangent_pt)

        if sigma_clip is not None and n_pts >= 5 and it < n_steps - 1:
            inliers = _update_tan_inliers(uv, sky, tangent_pt, cd_deg, inliers, float(sigma_clip))

        # Require at least two sigma-clipping passes before trusting convergence.
        if np.hypot(offset_en[0], offset_en[1]) < 1e-13 and (sigma_clip is None or it >= 2):
            break

    return make_tan_wcs(crpix0, tangent_pt, cd_deg)


def compute_wcs_residuals(wcs: WCS, pixel_xy: ArrayLike,
                          sky_xyz: ArrayLike) -> tuple[float, float, NDArray[np.float64]]:
    """Compute forward and inverse astrometric residuals for a solved WCS.

    Parameters
    ----------
    wcs
        Fitted WCS object to evaluate.
    pixel_xy
        Measured 0-based star centroids.
    sky_xyz
        Matched reference ICRS unit vectors.

    Returns
    -------
    rms_px : float
        Root-mean-square residual in detector pixels (sky -> pixel).
    rms_arcsec : float
        Root-mean-square great-circle residual in arcseconds (pixel -> sky).
    residuals_px : ndarray of float64, shape (N,)
        Per-star Euclidean pixel error.
    """
    px = np.asarray(pixel_xy, dtype=np.float64)
    ra_deg, dec_deg = xyz_to_radec(sky_xyz)
    pred_x, pred_y = wcs.all_world2pix(ra_deg, dec_deg, 0)
    res_px = np.hypot(px[:, 0] - pred_x, px[:, 1] - pred_y)
    rms_px = float(np.sqrt(np.mean(res_px**2)))

    obs_ra, obs_dec = wcs.all_pix2world(px[:, 0], px[:, 1], 0)
    observed_xyz = radec_to_xyz(obs_ra, obs_dec)
    sep_arcsec = np.degrees(angular_separation(observed_xyz, sky_xyz)) * 3600.0
    rms_arcsec = float(np.sqrt(np.mean(sep_arcsec**2)))
    return rms_px, rms_arcsec, res_px
