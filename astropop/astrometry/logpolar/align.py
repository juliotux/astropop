"""Initial WCS construction and coarse 2-stage pre-alignment helpers for log-polar."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from astropy.wcs import WCS
from numpy.typing import NDArray

from ..core.fft import fft_translation
from ..core.geometry import arcsec_to_chord, project_radec, radec_to_xyz
from ..core.kdtree import RadiusKDTree
from ..core.matching import unique_nearest
from ..core.profiling import measured
from ..core.wcs import fit_tan_wcs
from ..core.wcs.utils import linear_matrix, make_tan_wcs
from .matcher import LogPolarMatcher
from .reference import PreparedCatalog
from .types import LogPolarFrameInput

__all__ = ['build_initial_wcs', 'coarse_align_frame']


def build_initial_wcs(frame: LogPolarFrameInput) -> WCS:
    """Build or copy the starting linear ``WCS`` for one log-polar input frame.

    Parameters
    ----------
    frame
        Input frame containing either ``initial_wcs`` or both pointing hints.

    Returns
    -------
    astropy.wcs.WCS
        Initial WCS pointing at the frame center.

    Raises
    ------
    ValueError
        If neither ``initial_wcs`` nor ``(center_hint_deg, pixel_scale_hint_arcsec)``
        is provided.
    """
    if frame.initial_wcs is not None:
        return frame.initial_wcs.deepcopy()
    if frame.center_hint_deg is None or frame.pixel_scale_hint_arcsec is None:
        raise ValueError('Each LogPolarFrameInput requires either initial_wcs or '
                         '(center_hint_deg, pixel_scale_hint_arcsec).')
    ny = int(frame.image_shape[0])
    nx = int(frame.image_shape[1])
    s_deg = float(frame.pixel_scale_hint_arcsec) / 3600.0
    crpix0 = (0.5 * (nx - 1), 0.5 * (ny - 1))

    # Nominal north-up, east-left CD matrix when no full WCS header is given.
    nominal_cd = np.array([[-s_deg, 0.0], [0.0, s_deg]], dtype=np.float64)
    return make_tan_wcs(crpix0, frame.center_hint_deg, nominal_cd)


def _count_matches(wcs: WCS, xy: NDArray[np.float64], ref_tree: RadiusKDTree, n_ref: int, chord_tol: float) -> int:
    """Count unique nearest catalog hits within ``chord_tol`` under ``wcs``."""
    ra_c, dec_c = wcs.all_pix2world(xy[:, 0], xy[:, 1], 0)
    dist, idx = ref_tree.query(radec_to_xyz(ra_c, dec_c), distance_upper_bound=chord_tol)
    return len(np.unique(idx[np.isfinite(dist) & (idx < n_ref)]))


@measured('logpolar.coarse_align')
def coarse_align_frame(frame: LogPolarFrameInput, wcs0: WCS, ref_ra_deg: NDArray[np.float64],
                       ref_dec_deg: NDArray[np.float64], ref_xyz: NDArray[np.float64], ref_tree: RadiusKDTree, *,
                       crossid_radius_arcsec: float, scale_bounds: tuple[float, float], allow_reflection: bool,
                       dense_search: bool = False, adaptive_search: bool = False,
                       reference: PreparedCatalog | None = None,
                       diagnostics: Callable[[dict], None] | None = None) -> tuple[WCS, float]:
    """Coarsely align ``wcs0`` via fast shift-FFT then log-polar fallback.

    Parameters
    ----------
    frame
        Input detector source table and image geometry.
    wcs0
        Initial WCS estimate to test and potentially replace.
    ref_ra_deg, ref_dec_deg
        Reference catalog right ascension and declination in degrees.
    ref_xyz
        Unit sphere vectors corresponding to the reference catalog.
    ref_tree
        3D chord-distance KD-tree over ``ref_xyz``.
    crossid_radius_arcsec
        Final log-polar cross-identification radius in arcseconds (expanded by
        2.5x here for coarse validation).
    scale_bounds
        Allowed ``(min_scale, max_scale)`` pixel-scale factor relative to
        ``wcs0``.
    allow_reflection
        Whether coarse log-polar matching checks mirrored parity hypotheses.
    dense_search
        Compare high-resolution pair correlation with translation and initial
        hypotheses even when their positional support would allow early exit.
    diagnostics
        Receive training statistics at each stage. No withheld rows are read.

    Returns
    -------
    wcs_aligned : astropy.wcs.WCS
        Best aligned WCS (may remain ``wcs0`` if already well aligned or no
        candidate improves consensus).
    contrast : float
        Coarse matching confidence score (``0.0`` when ``wcs0`` was kept).
    """
    xy = np.asarray(frame.xy, dtype=np.float64)
    ny = int(frame.image_shape[0])
    nx = int(frame.image_shape[1])
    crpix0 = (0.5 * (nx - 1), 0.5 * (ny - 1))
    ra0 = float(wcs0.wcs.crval[0])
    dec0 = float(wcs0.wcs.crval[1])
    c0_xyz = radec_to_xyz(ra0, dec0)

    chord_tol = arcsec_to_chord(2.5 * crossid_radius_arcsec)
    n_existing = _count_matches(wcs0, xy, ref_tree, len(ref_xyz), chord_tol)

    def report(stage: str, wcs: WCS, contrast: float) -> None:
        if diagnostics is None:
            return
        world = wcs.all_pix2world(xy, 0)
        xyz = radec_to_xyz(*world.T)
        valid = np.flatnonzero(np.isfinite(xyz).all(axis=1))
        rows, _, dist = unique_nearest(xyz[valid], ref_tree, chord_tol)
        rows = valid[rows]
        cd = linear_matrix(wcs)
        coverage = np.ptp(xy[rows], axis=0) / [nx, ny] if len(rows) else np.zeros(2)
        center = wcs.all_pix2world([crpix0], 0)[0]
        offset = wcs0.all_world2pix([center], 0)[0] - crpix0
        diagnostics(
            dict(stage=stage, frame=frame.frame_id, count=len(rows), coverage=coverage.tolist(),
                 contrast=float(contrast), center=center.tolist(), offset_px=offset.tolist(),
                 crpix=wcs.wcs.crpix.tolist(), crval=wcs.wcs.crval.tolist(), matrix=cd.tolist(),
                 scale=float(np.sqrt(abs(np.linalg.det(cd))) * 3600), parity=int(np.sign(np.linalg.det(cd))),
                 angle_deg=float(np.degrees(np.arctan2(cd[1, 0], cd[0, 0]))),
                 rms_arcsec=float(np.degrees(np.sqrt(np.mean(dist**2))) * 3600) if len(rows) else None))

    report('initial', wcs0, 0)
    if not dense_search and n_existing >= max(8, int(0.35 * len(xy))):
        report('keep_initial', wcs0, 0)
        return wcs0, 0.0

    pix_scale_arcsec = float(np.sqrt(abs(np.linalg.det(linear_matrix(wcs0)))) * 3600.0)
    cone_rad = np.radians((1.25 * float(np.hypot(nx, ny)) * pix_scale_arcsec) / 3600.0)
    in_cone = (ref_xyz @ c0_xyz) >= float(np.cos(min(np.pi, cone_rad)))
    if int(np.count_nonzero(in_cone)) < 6:
        report('keep_initial', wcs0, 0)
        return wcs0, 0.0

    rx0, ry0 = wcs0.all_world2pix(ref_ra_deg[in_cone], ref_dec_deg[in_cone], 0)
    fin0 = np.isfinite(rx0) & np.isfinite(ry0)
    ref_px_wcs0 = np.column_stack([rx0[fin0], ry0[fin0]])
    ref_xyz_wcs0 = ref_xyz[in_cone][fin0]

    best_wcs = wcs0
    best_n = n_existing
    best_contrast = 0.0
    min_accept = min(len(ref_xyz_wcs0), max(8, int(0.12 * len(xy))))

    def _accept(w_cand: WCS, contrast_val: float) -> bool:
        nonlocal best_wcs, best_n, best_contrast
        cand_scale = float(np.sqrt(abs(np.linalg.det(linear_matrix(w_cand)))) * 3600.0)
        rel_s = cand_scale / max(pix_scale_arcsec, 1e-6)
        if rel_s < scale_bounds[0] or rel_s > scale_bounds[1]:
            return False
        n_cand = _count_matches(w_cand, xy, ref_tree, len(ref_xyz), chord_tol)
        if n_cand > best_n and n_cand >= min_accept:
            best_wcs = w_cand
            best_n = n_cand
            best_contrast = contrast_val
            return True
        return False

    # Candidate A: fast translation-only FFT inside wcs0's own rotated pixel frame.
    if len(ref_px_wcs0) >= 6:
        bin_s = max(4.0, float(np.hypot(nx, ny)) / 128.0)
        dx_s, dy_s = fft_translation(xy, ref_px_wcs0, bin_s, max_bins=1024, smooth_sigma=1.25, highpass=True)
        ms, md, _ = unique_nearest(xy + np.array([dx_s, dy_s]), RadiusKDTree(ref_px_wcs0), max(16.0, 3.0 * bin_s))
        if len(ms) >= 5:
            w_sh = fit_tan_wcs(xy[ms], ref_xyz_wcs0[md], crpix0=crpix0, crval_xyz=c0_xyz, n_iter=4, allow_shear=False,
                               sigma_clip=3.0)
            report('translation', w_sh, 0)
            if (_accept(w_sh, float(len(ms))) and not dense_search and best_n >= max(10, int(0.2 * len(xy)))):
                report('keep_translation', best_wcs, 0)
                return best_wcs, best_contrast

    # Candidate B: full 360-degree log-polar + shift FFT on a local tangent
    # projection when rotation, scale, or parity differs strongly from wcs0.
    ref_tan_arcsec = project_radec(ref_ra_deg[in_cone], ref_dec_deg[in_cone], ra0, dec0, unit='arcsec')
    ref_tan_px = np.column_stack([
        crpix0[0] - ref_tan_arcsec[:, 0] / pix_scale_arcsec, crpix0[1] + ref_tan_arcsec[:, 1] / pix_scale_arcsec])
    matcher = LogPolarMatcher(max_pair_stars=max(120, len(ref_tan_px)), n_r_bins=768 if dense_search else 256,
                              n_theta_bins=720 if dense_search else 240, top_peaks=2 if dense_search else 18,
                              dense_search=dense_search, adaptive_search=adaptive_search,
                              pixel_tol=max(8.0, 3.0 * crossid_radius_arcsec / max(pix_scale_arcsec, 0.05)),
                              scale_bounds=scale_bounds, allow_reflection=allow_reflection,
                              min_matches=max(6, min(min_accept, len(xy))))
    matcher._reference = reference
    try:
        res = matcher.match(xy, ref_tan_px)
    except RuntimeError:
        report('no_consensus', best_wcs, best_contrast)
        return best_wcs, best_contrast

    w_fit = fit_tan_wcs(xy[res.matched_src_idx], ref_xyz[in_cone][res.matched_dst_idx], crpix0=crpix0, crval_xyz=c0_xyz,
                        n_iter=4, allow_shear=False)
    report('logpolar', w_fit, matcher.last_contrast)
    _accept(w_fit, matcher.last_contrast)
    report('coarse', best_wcs, best_contrast)
    return best_wcs, best_contrast
