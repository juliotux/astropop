"""Log-polar matching with joint astrometric and photometric calibration."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray

from ..core.catalogs import extract_nominal_magnitudes, query_astropop_catalog
from ..core.geometry import (angular_separation, arcsec_to_chord, center_to_radec_deg, propagate_proper_motion,
                             radec_to_xyz, world_plane_project, xyz_to_radec)
from ..core.kdtree import RadiusKDTree
from ..core.matching import overlapping_pairs, unique_nearest
from ..core.polynomial import design_matrix as _eval_design
from ..core.polynomial import monomial_exponents as _sip_monomial_exponents
from ..core.profiling import measured
from ..core.validation import image_shape as validate_image_shape
from ..core.validation import points, positive_scalar, vector
from ..core.validation import scale_bounds as validate_scale_bounds
from ..core.wcs.utils import linear_matrix
from .align import build_initial_wcs, coarse_align_frame
from .bundle import (collect_external_observations, collect_internal_observations, export_frame_wcs, mutual_pairs,
                     norm_coords, solve_independent_step, solve_shared_step)
from .photometry import solve_relative_photometry
from .reference import PreparedCatalog
from .reliability import _assess
from .types import LogPolarFrameInput, LogPolarFrameSolution, LogPolarSolution
from .uncertainty import plate_errors, select_order

__all__ = ['LogPolarSolver']


class LogPolarSolver:
    """Multi-frame global log-polar astrometric and relative photometric solver.

    Parameters
    ----------
    reference
        Reuse fixed-epoch positions, uncertainties, and projection products.
        Mutually exclusive with raw catalog arrays and catalog queries.
    validation_reference
        Sky catalog for independent checks. Defaults to the fit catalog.
    adaptive_search
        Use coarse translation previews to prioritize full-resolution trials.
    auto_order
        Select a common polynomial degree up to distort_order on training ties.
    estimate_uncertainty
        Compute marginal coefficient covariances for identifiable plates.
    catalog
        Reference catalog name, pre-fetched ``SourcesCatalog``, or query
        callable queried by :meth:`solve_field` and :meth:`check_wcs` when
        explicit reference coordinate arrays are not supplied.
    band
        Photometric band name(s) queried for magnitude extraction.
    catalog_kwargs
        Extra keyword arguments forwarded to ``query_astropop_catalog``.
    ref_ra_deg, ref_dec_deg
        Fixed 1D reference catalog coordinates in ICRS degrees. When supplied,
        the spatial ``RadiusKDTree`` is built once during initialization and reused
        across calls.
    ref_pos_err_arcsec
        Per-star reference astrometric uncertainties in arcseconds
        (default assumed 0.05 arcsec).
    ref_mags
        Reference catalog magnitudes paired with ``ref_ra_deg`` when
        ``solve_photometry=True``.
    ref_mag_err
        Reference catalog magnitude uncertainties in magnitudes.
    distort_order
        Polynomial distortion degree (>= 1; capped at 4 when ``output_wcs="tpv"``).
    distortion_mode
        ``"independent"`` fits separate degree-``distort_order`` polynomials per
        exposure; ``"shared"`` couples per-exposure affine frames to a common
        higher-order optical distortion field.
    crossid_radius_arcsec
        Final sky matching radius in arcseconds for both reference ties and
        internal frame overlaps.
    n_iter
        Number of IRLS cross-identification + bundle-solve iterations.
    sigma_clip
        MAD sigma-clipping threshold applied after the initial coarse pass.
    external_weight, internal_weight
        Relative global weights scaling catalog vs. overlap constraints.
    diagnostics
        Receive a dictionary of alignment metrics for each stage and frame.
    dense_search
        Enable high-resolution angular correlation for crowded catalog fields.
        Requires coarse matching. See the solver guide for validation limits.
    match_coarse
        If ``True``, run 2-stage coarse alignment on frames whose initial WCS
        falls outside matching tolerance.
    output_wcs
        FITS distortion header convention emitted for calibrated frames.
    solve_photometry
        Whether to solve relative photometric zero-points across frames.
    allow_reflection
        Whether coarse matching allows parity flips relative to initial hints.
    scale_bounds
        Allowed ``(min_scale, max_scale)`` pixel-scale factor during coarse
        alignment.

    Attributes
    ----------
    catalog : str, SourcesCatalog, callable, or None
        Configured catalog source when using regional cone queries.
    band : str, list[str], or None
        Photometric filter name(s) forwarded to catalog queries.
    catalog_kwargs : dict or None
        Extra keyword options forwarded to catalog queries.
    distort_order : int
        Configured distortion polynomial order.
    distortion_mode : {"independent", "shared"}
        Bundle parameterization mode.
    crossid_radius_arcsec : float
        Cross-identification radius in arcseconds.
    n_iter : int
        Iteration count for annealed radius refinement.
    sigma_clip : float
        Outlier rejection threshold in MAD-sigma units.
    external_weight : float
        Scalar weight applied to external reference equations.
    internal_weight : float
        Scalar weight applied to internal frame-overlap equations.
    match_coarse : bool
        Flag enabling coarse shift/log-polar pre-alignment.
    output_wcs : {"sip", "tpv"}
        Exported WCS representation.
    solve_photometry : bool
        Flag enabling relative zero-point solving.
    allow_reflection : bool
        Flag permitting improper parity during coarse alignment.
    scale_bounds : tuple[float, float]
        Allowed coarse scale interval.
    """

    def __init__(
        self, *, reference: PreparedCatalog | None = None, validation_reference: PreparedCatalog | None = None,
        catalog: str | Callable[..., Any] | Any | None = None, band: str | list[str] | None = None,
        catalog_kwargs: dict[str, Any] | None = None, ref_ra_deg: ArrayLike | None = None,
        ref_dec_deg: ArrayLike | None = None, ref_pos_err_arcsec: ArrayLike | None = None,
        ref_mags: ArrayLike | None = None, ref_mag_err: ArrayLike | None = None, distort_order: int = 2,
        distortion_mode: str = 'independent', crossid_radius_arcsec: float = 3.0, n_iter: int = 4,
        sigma_clip: float = 3.5, external_weight: float = 1.0, internal_weight: float = 1.0, match_coarse: bool = True,
        output_wcs: str = 'sip', solve_photometry: bool = True, allow_reflection: bool = True,
        scale_bounds: tuple[float, float] = (0.5, 2.0), dense_search: bool = False, adaptive_search: bool = False,
        auto_order: bool = False, estimate_uncertainty: bool = False, diagnostics: Callable[[dict], None] | None = None) -> None:
        self._validate_distortion(distortion_mode, output_wcs, distort_order)
        if (ref_ra_deg is None) != (ref_dec_deg is None):
            raise ValueError('Supply both ref_ra_deg and ref_dec_deg.')
        if catalog is not None and ref_ra_deg is not None:
            raise ValueError('Specify either catalog or (ref_ra_deg, ref_dec_deg), not both.')

        if reference is not None:
            if not isinstance(reference, PreparedCatalog):
                raise TypeError('reference must be a PreparedCatalog')
            if any(v is not None
                   for v in (catalog, ref_ra_deg, ref_dec_deg, ref_mags, ref_mag_err, ref_pos_err_arcsec)):
                raise ValueError('Supply reference alone, without catalog or raw reference arrays')
        if validation_reference is not None and not isinstance(validation_reference, PreparedCatalog):
            raise TypeError('validation_reference must be a PreparedCatalog')
        self.reference = reference
        self.validation_reference = validation_reference
        self.catalog = catalog
        self.band = band
        self.catalog_kwargs = (dict(catalog_kwargs) if catalog_kwargs is not None else None)

        self._ref_ra_deg: NDArray[np.float64] | None = None
        self._ref_dec_deg: NDArray[np.float64] | None = None
        self._ref_xyz: NDArray[np.float64] | None = None
        self._ref_tree: RadiusKDTree | None = None
        self._ref_var_deg2: NDArray[np.float64] | None = None
        self._ref_mags: NDArray[np.float64] | None = None
        self._ref_mag_err: NDArray[np.float64] | None = None

        # Pre-validate fixed reference arrays and build their sky RadiusKDTree once so
        # repeated solve_field / check_wcs calls avoid rebuilding spatial trees.
        if reference is not None:
            self._ref_ra_deg, self._ref_dec_deg = reference.ra, reference.dec
            self._ref_xyz, self._ref_tree = reference.xyz, reference._tree
            self._ref_mags, self._ref_mag_err = reference.magnitudes, reference.mag_err
            self._ref_var_deg2 = (reference.pos_err_arcsec / 3600.0)**2
        elif ref_ra_deg is not None and ref_dec_deg is not None:
            self._set_reference_arrays(ref_ra_deg, ref_dec_deg, ref_mags, ref_mag_err, ref_pos_err_arcsec)

        self.auto_order = bool(auto_order)
        self.estimate_uncertainty = bool(estimate_uncertainty)
        self.distort_order = int(distort_order)
        self.distortion_mode = str(distortion_mode)
        self.crossid_radius_arcsec = positive_scalar(crossid_radius_arcsec, 'crossid_radius_arcsec')
        self.n_iter = int(n_iter)
        self.sigma_clip = positive_scalar(sigma_clip, 'sigma_clip')
        self.external_weight = positive_scalar(external_weight, 'external_weight', allow_zero=True)
        self.internal_weight = positive_scalar(internal_weight, 'internal_weight', allow_zero=True)
        self.diagnostics = diagnostics
        self.dense_search = bool(dense_search)
        self.adaptive_search = bool(adaptive_search)
        self.match_coarse = bool(match_coarse)
        self.output_wcs = str(output_wcs)
        self.solve_photometry = bool(solve_photometry)
        self.allow_reflection = bool(allow_reflection)
        self.scale_bounds = validate_scale_bounds(scale_bounds)

    @measured('logpolar.bundle_iteration')
    def _run_bundle_iteration(self, frames: Sequence[LogPolarFrameInput], wcs_cur: list[WCS],
                              xys: list[NDArray[np.float64]], crpixs: list[tuple[float, float]],
                              uvs: list[NDArray[np.float64]], uhs: list[tuple[NDArray[np.float64],
                                                                              NDArray[np.float64]]],
                              designs_full: list[NDArray[np.float64]], designs_hi: list[NDArray[np.float64]],
                              exps_full: list[tuple[int, int]], m_global: NDArray[np.float64], ref_tree: RadiusKDTree,
                              ref_sky_deg: NDArray[np.float64], ref_var_deg2: NDArray[np.float64], n_ref: int,
                              r_arcsec: float, apply_clip: bool,
                              errors: dict | None = None) -> tuple[list[WCS], NDArray[np.bool_]]:
        """Run one cross-identification, bundle solve, and WCS export step."""
        n_frames = len(frames)
        rad2deg = 180.0 / np.pi
        chord_tol = arcsec_to_chord(r_arcsec)

        frame_sky_deg: list[NDArray[np.float64]] = []
        frame_sky_xyz: list[NDArray[np.float64]] = []
        for m in range(n_frames):
            ra_m, dec_m = wcs_cur[m].all_pix2world(xys[m][:, 0], xys[m][:, 1], 0)
            s_xyz = radec_to_xyz(ra_m, dec_m)
            frame_sky_deg.append(world_plane_project(s_xyz, m_global, scale=rad2deg))
            frame_sky_xyz.append(s_xyz)

        ext_ind, ext_sh = collect_external_observations(frames, wcs_cur, frame_sky_deg, frame_sky_xyz, ref_tree,
                                                        ref_sky_deg, ref_var_deg2, n_ref, uvs, uhs, designs_full,
                                                        designs_hi, chord_tol, apply_clip, self.sigma_clip)
        int_ind, int_sh = collect_internal_observations(frames, wcs_cur, frame_sky_deg, frame_sky_xyz, uvs,
                                                        designs_full, designs_hi, chord_tol, apply_clip,
                                                        self.sigma_clip)

        def _export_calibrated(
            calibrated_mask: NDArray[np.bool_],
            make_eval: Callable[[int], Callable[[NDArray[np.float64], NDArray[np.float64]],
                                                tuple[NDArray[np.float64], NDArray[np.float64]]]]) -> tuple[list[WCS], NDArray[np.bool_]]:
            new_wcs = [
                export_frame_wcs(frames[m].image_shape, crpixs[m], m_global, rad2deg, make_eval(m),
                                 distort_order=self.distort_order, output_wcs=self.output_wcs)
                if calibrated_mask[m] else wcs_cur[m] for m in range(n_frames)
            ]
            return new_wcs, calibrated_mask

        if self.distortion_mode == 'independent':
            cx_sol, cy_sol = solve_independent_step(n_frames, len(exps_full), ext_ind, int_ind, self.external_weight,
                                                    self.internal_weight)
            calibrated = np.all(np.isfinite(cx_sol), axis=1) & np.all(np.isfinite(cy_sol), axis=1)

            def _make_ind_eval(m: int) -> Callable:
                c_xm = cx_sol[m]
                c_ym = cy_sol[m]
                shp = frames[m].image_shape

                def _eval_ind(gx: NDArray[np.float64], gy: NDArray[np.float64]) -> tuple[np.ndarray, np.ndarray]:
                    uh_g, vh_g = norm_coords(np.column_stack([gx, gy]), shp)
                    des_g = _eval_design(uh_g, vh_g, exps_full)
                    return des_g @ c_xm, des_g @ c_ym

                return _eval_ind

            if errors is not None:
                errors.update(
                    plate_errors(frames, calibrated, self.distort_order, m_global, ext_ind, int_ind,
                                 self.external_weight, self.internal_weight))
            return _export_calibrated(calibrated, _make_ind_eval)

        exps_hi = exps_full[3:]
        t_m, cd_m, cf_sol, cg_sol = solve_shared_step(n_frames, exps_full, ext_sh, int_sh, self.external_weight,
                                                      self.internal_weight)
        calibrated = np.all(np.isfinite(t_m), axis=1) & np.all(np.isfinite(cd_m), axis=(1, 2))

        def _make_sh_eval(m: int) -> Callable:
            tm_v = t_m[m]
            cdm_v = cd_m[m]
            cp_m = crpixs[m]
            shp = frames[m].image_shape

            def _eval_sh(gx: NDArray[np.float64], gy: NDArray[np.float64]) -> tuple[np.ndarray, np.ndarray]:
                uv_g = np.column_stack([gx - cp_m[0], gy - cp_m[1]])
                uh_g, vh_g = norm_coords(np.column_stack([gx, gy]), shp)
                des_g = (_eval_design(uh_g, vh_g, exps_hi) if exps_hi else np.empty((len(gx), 0)))
                if exps_hi:
                    uv_corr = uv_g + np.column_stack([des_g @ cf_sol, des_g @ cg_sol])
                else:
                    uv_corr = uv_g
                sky_g = tm_v + uv_corr @ cdm_v.T
                return sky_g[:, 0], sky_g[:, 1]

            return _eval_sh

        if errors is not None:
            errors.update(
                plate_errors(frames, calibrated, self.distort_order, m_global, ext_sh, int_sh, self.external_weight,
                             self.internal_weight, (t_m, cd_m, cf_sol, cg_sol)))
        return _export_calibrated(calibrated, _make_sh_eval)

    @measured('logpolar.diagnostics')
    def _compute_final_diagnostics(self, frames: Sequence[LogPolarFrameInput], final_wcs: list[WCS],
                                   xys: list[NDArray[np.float64]], contrasts: list[float], ref_tree: RadiusKDTree,
                                   ref_xyz: NDArray[np.float64], ref_mags: NDArray[np.float64] | None,
                                   calibrated: NDArray[np.bool_],
                                   ref_mag_err: NDArray[np.float64] | None = None) -> LogPolarSolution:
        """Compute one-to-one residuals, overlap statistics, and zero-points."""
        n_frames = len(frames)
        final_tol = arcsec_to_chord(self.crossid_radius_arcsec)
        final_xyz: list[NDArray[np.float64]] = []
        ext_f_indices: list[NDArray[np.int32]] = []
        ext_r_indices: list[NDArray[np.int32]] = []
        ext_res_list: list[NDArray[np.float64]] = []

        for m in range(n_frames):
            s_xyz = radec_to_xyz(*final_wcs[m].all_pix2world(xys[m][:, 0], xys[m][:, 1], 0))
            final_xyz.append(s_xyz)
            f_arr, r_arr, _ = unique_nearest(s_xyz, ref_tree, final_tol)
            if not calibrated[m] or not frames[m].fit_external:
                f_arr = np.empty(0, dtype=np.int32)
                r_arr = np.empty(0, dtype=np.int32)
            ext_f_indices.append(f_arr)
            ext_r_indices.append(r_arr)
            ext_res_list.append(np.degrees(angular_separation(s_xyz[f_arr], ref_xyz[r_arr])) * 3600.0)

        per_frame_int_sq: list[list[NDArray[np.float64]]] = [[] for _ in range(n_frames)]
        all_int_sq: list[NDArray[np.float64]] = []
        int_pairs: list[tuple[int, int, NDArray[np.int32], NDArray[np.int32]]] = []
        n_int_pairs = 0
        for m, n in overlapping_pairs(final_xyz, final_tol):
            if not (calibrated[m] and calibrated[n]):
                continue
            im, jn = mutual_pairs(final_xyz[m], final_xyz[n], radius=final_tol)
            if len(im) == 0:
                continue
            int_pairs.append((m, n, im, jn))
            n_int_pairs += len(im)
            sq = (np.degrees(angular_separation(final_xyz[m][im], final_xyz[n][jn])) * 3600.0)**2
            all_int_sq.append(sq)
            per_frame_int_sq[m].append(sq)
            per_frame_int_sq[n].append(sq)

        if self.solve_photometry:
            zp_offsets = solve_relative_photometry(frames, ext_f_indices, ext_r_indices, int_pairs, ref_mags,
                                                   ref_mag_err)
        else:
            zp_offsets = np.zeros(n_frames, dtype=np.float64)

        frame_sols: list[LogPolarFrameSolution] = []
        for m in range(n_frames):
            cd_m = linear_matrix(final_wcs[m])
            parity_s = -1 if np.linalg.det(cd_m) < 0 else 1
            cd_rot = cd_m.copy()
            # Un-flip the X column on improper CD matrices so position angle
            # matches standard proper rotation convention.
            if parity_s < 0:
                cd_rot[:, 0] *= -1.0

            ext_rms = (float(np.sqrt(np.mean(ext_res_list[m]**2))) if len(ext_res_list[m]) else np.nan)
            int_rms = (float(np.sqrt(np.mean(np.concatenate(per_frame_int_sq[m])))) if per_frame_int_sq[m] else 0.0)
            frame_sols.append(
                LogPolarFrameSolution(
                    frame_id=m if frames[m].frame_id is None else frames[m].frame_id, wcs=final_wcs[m],
                    n_external=len(ext_f_indices[m]), n_internal=int(sum(len(s) for s in per_frame_int_sq[m])),
                    external_rms_arcsec=ext_rms, internal_rms_arcsec=int_rms, matched_field_idx=ext_f_indices[m],
                    matched_ref_idx=ext_r_indices[m],
                    pixel_scale_arcsec=float(np.sqrt(abs(np.linalg.det(cd_m))) * 3600.0),
                    rotation_deg=float(np.degrees(np.arctan2(cd_rot[1, 0], cd_rot[0, 0]))), parity=parity_s,
                    zp_offset=float(zp_offsets[m]), coarse_contrast=float(contrasts[m]), calibrated=bool(calibrated[m]),
                    failure_reason=(None
                                    if calibrated[m] else 'Unanchored, insufficient, or rank-deficient constraints')))

        all_ext_flat = (np.concatenate([a for a in ext_res_list
                                        if len(a) > 0]) if any(len(a) for a in ext_res_list) else np.empty(0))
        return LogPolarSolution(
            frames=frame_sols, wcs_list=final_wcs,
            internal_rms_arcsec=(float(np.sqrt(np.mean(np.concatenate(all_int_sq)))) if all_int_sq else 0.0),
            external_rms_arcsec=(float(np.sqrt(np.mean(all_ext_flat**2))) if len(all_ext_flat) else np.nan),
            n_internal_pairs=n_int_pairs, n_external_matches=len(all_ext_flat), distortion_mode=self.distortion_mode,
            distort_order=self.distort_order, output_wcs=self.output_wcs, zp_offsets=zp_offsets)

    def _coerce_frames(
        self, frames_or_xy: Sequence[LogPolarFrameInput] | LogPolarFrameInput | ArrayLike,
        image_shape: tuple[int, int] | None, *, initial_wcs: WCS | None = None, fluxes: ArrayLike | None = None,
        mags: ArrayLike | None = None, mag_err: ArrayLike | None = None, pos_err_px: ArrayLike | None = None,
        center: Any | None = None, scale_hint_arcsec: tuple[float, float] | float | None = None
    ) -> tuple[list[LogPolarFrameInput], tuple[float, float]]:
        """Normalize single-frame or sequence inputs into ``LogPolarFrameInput`` list."""
        eff_scale_bounds = self.scale_bounds
        if isinstance(frames_or_xy, LogPolarFrameInput):
            return [frames_or_xy], eff_scale_bounds

        if (isinstance(frames_or_xy, Sequence) and not isinstance(frames_or_xy, (str, bytes, np.ndarray))
                and (len(frames_or_xy) == 0 or isinstance(frames_or_xy[0], LogPolarFrameInput))):
            if not frames_or_xy:
                raise ValueError('LogPolarSolver requires at least one LogPolarFrameInput.')
            return list(frames_or_xy), eff_scale_bounds

        if image_shape is None:
            raise ValueError('image_shape is required when passing image_xy directly.')

        frame_mags = mags
        if frame_mags is None and fluxes is not None:
            flx = np.asarray(fluxes, dtype=np.float64)
            pos = np.isfinite(flx) & (flx > 0.0)
            safe = np.where(pos, flx, 1.0)
            frame_mags = np.where(pos, -2.5 * np.log10(safe), np.nan)

        center_deg = None if center is None else center_to_radec_deg(center)
        nominal_scale: float | None = None
        if scale_hint_arcsec is not None:
            if isinstance(scale_hint_arcsec, (int, float, np.number)):
                nominal_scale = positive_scalar(scale_hint_arcsec, 'scale_hint_arcsec')
            else:
                lo_s, hi_s = validate_scale_bounds(scale_hint_arcsec, 'scale_hint_arcsec')
                nominal_scale = float(np.sqrt(lo_s * hi_s))
                if initial_wcs is None:
                    eff_scale_bounds = (float(lo_s / nominal_scale), float(hi_s / nominal_scale))

        frame = LogPolarFrameInput(xy=frames_or_xy, image_shape=image_shape, initial_wcs=initial_wcs,
                                   center_hint_deg=center_deg, pixel_scale_hint_arcsec=nominal_scale,
                                   pos_err_px=pos_err_px, mags=frame_mags, mag_err=mag_err)
        return [frame], eff_scale_bounds

    @staticmethod
    def _infer_catalog_cone(frames: Sequence[LogPolarFrameInput]) -> tuple[tuple[float, float], float]:
        """Infer an overarching sky center and radius enclosing all initial frames."""
        sky_pts: list[NDArray[np.float64]] = []
        for frm in frames:
            w0 = build_initial_wcs(frm)
            ny, nx = validate_image_shape(frm.image_shape)
            corners = np.array([[0.5 * (nx - 1), 0.5 * (ny - 1)], [0.0, 0.0], [float(nx - 1), 0.0],
                                [0.0, float(ny - 1)], [float(nx - 1), float(ny - 1)]])
            ra_c, dec_c = w0.all_pix2world(corners[:, 0], corners[:, 1], 0)
            ok = np.isfinite(ra_c) & np.isfinite(dec_c)
            if np.any(ok):
                sky_pts.append(radec_to_xyz(ra_c[ok], dec_c[ok]))

        if not sky_pts:
            raise RuntimeError('Could not infer catalog search cone from frame headers; pass center '
                               'and radius_deg explicitly.')
        all_xyz = np.vstack(sky_pts)
        mean_vec = all_xyz.mean(axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm < 1e-10:
            raise ValueError('Frames require a common tangent hemisphere.')
        mean_vec /= norm
        ra0, dec0 = xyz_to_radec(mean_vec)
        max_sep_deg = float(np.degrees(np.max(angular_separation(all_xyz, mean_vec))))
        return (float(ra0), float(dec0)), max(0.15, 1.25 * max_sep_deg)

    def _resolve_reference(
        self, frames: Sequence[LogPolarFrameInput], *, center: Any | None = None, radius_deg: float | None = None,
        max_mag: float | None = None, obstime: Time | str | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], RadiusKDTree, NDArray[np.float64],
               NDArray[np.float64] | None, NDArray[np.float64] | None]:
        """Return validated reference coordinates, sky tree, variances, and mags."""
        if (self._ref_ra_deg is not None and self._ref_dec_deg is not None and self._ref_xyz is not None
                and self._ref_tree is not None and self._ref_var_deg2 is not None):
            return (self._ref_ra_deg, self._ref_dec_deg, self._ref_xyz, self._ref_tree, self._ref_var_deg2,
                    self._ref_mags, self._ref_mag_err)

        if self.catalog is None:
            raise RuntimeError('No reference catalog or (ref_ra_deg, ref_dec_deg) arrays '
                               'configured in LogPolarSolver.')

        inf_center, inf_radius = (self._infer_catalog_cone(frames) if center is None or radius_deg is None else
                                  (None, None))
        q_center = inf_center if center is None else center
        q_radius = float(inf_radius if radius_deg is None else radius_deg)

        sources = query_astropop_catalog(q_center, q_radius, catalog=self.catalog, band=self.band, max_mag=max_mag,
                                         **(self.catalog_kwargs or {}))
        coords = propagate_proper_motion(sources.skycoord(), obstime)
        ra = np.atleast_1d(np.asarray(coords.ra.deg, dtype=np.float64))
        dec = np.atleast_1d(np.asarray(coords.dec.deg, dtype=np.float64))

        if isinstance(self.band, (list, tuple)) and self.band:
            mag_band: str | None = self.band[0]
        elif isinstance(self.band, str):
            mag_band = self.band
        else:
            mag_band = None

        ref_mags = extract_nominal_magnitudes(sources, mag_band)
        valid = np.isfinite(ra) & np.isfinite(dec)
        if max_mag is not None and ref_mags is not None:
            valid &= np.isfinite(ref_mags) & (ref_mags <= float(max_mag))
        ra_v = ra[valid]
        dec_v = dec[valid]
        mags_v = None if ref_mags is None else ref_mags[valid]
        ref_xyz = radec_to_xyz(ra_v, dec_v)
        ref_var_deg2 = np.full(len(ra_v), (0.05 / 3600.0)**2, dtype=np.float64)
        return (ra_v, dec_v, ref_xyz, RadiusKDTree(ref_xyz), ref_var_deg2, mags_v, None)

    @staticmethod
    def _validate_distortion(distortion_mode: str, output_wcs: str, distort_order: int) -> None:
        if distortion_mode not in ('independent', 'shared'):
            raise ValueError("distortion_mode must be 'independent' or 'shared'.")
        if output_wcs not in ('sip', 'tpv'):
            raise ValueError("output_wcs must be 'sip' or 'tpv'.")
        if int(distort_order) != distort_order or distort_order < 1:
            raise ValueError('distort_order must be >= 1.')
        if output_wcs == 'tpv' and distort_order > 4:
            raise ValueError('TPV export supports distortion orders through 4.')

    def _set_reference_arrays(self, ref_ra_deg: ArrayLike, ref_dec_deg: ArrayLike, ref_mags: ArrayLike | None,
                              ref_mag_err: ArrayLike | None, ref_pos_err_arcsec: ArrayLike | None) -> None:
        ra_ref = np.asarray(ref_ra_deg, dtype=np.float64)
        if ra_ref.ndim != 1:
            raise ValueError('Reference coordinates must be matching 1D arrays.')
        ra_ref = vector(ra_ref, len(ra_ref), 'ref_ra_deg')
        dec_ref = vector(ref_dec_deg, len(ra_ref), 'ref_dec_deg')
        if np.any(np.abs(dec_ref) > 90):
            raise ValueError('Reference declination must be within [-90, 90].')

        self._ref_ra_deg = ra_ref
        self._ref_dec_deg = dec_ref
        self._ref_xyz = radec_to_xyz(ra_ref, dec_ref)
        self._ref_tree = RadiusKDTree(self._ref_xyz)
        self._ref_mags = (None if ref_mags is None else vector(ref_mags, len(ra_ref), 'ref_mags', finite=False))
        self._ref_mag_err = (None if ref_mag_err is None else vector(ref_mag_err, len(ra_ref), 'ref_mag_err',
                                                                     finite=False))
        if self._ref_mag_err is not None and np.any(self._ref_mag_err[np.isfinite(self._ref_mag_err)] < 0):
            raise ValueError('ref_mag_err cannot contain negative uncertainties.')
        if ref_pos_err_arcsec is not None:
            ref_sigma_deg = (vector(ref_pos_err_arcsec, len(ra_ref), 'ref_pos_err_arcsec', positive=True) / 3600.0)
            self._ref_var_deg2 = ref_sigma_deg**2
        else:
            self._ref_var_deg2 = np.full(len(ra_ref), (0.05 / 3600.0)**2, dtype=np.float64)

    @staticmethod
    def _validate_frame(frame: LogPolarFrameInput) -> None:
        xy = points(frame.xy, 'frame.xy')
        validate_image_shape(frame.image_shape)
        if frame.validation_xy is not None:
            held = points(frame.validation_xy, 'validation_xy')
            if set(map(tuple, xy)).intersection(map(tuple, held)):
                raise ValueError('validation_xy overlaps training detections')
        if frame.pos_err_px is not None:
            vector(frame.pos_err_px, len(xy), 'pos_err_px', positive=True)
        if frame.mags is not None:
            vector(frame.mags, len(xy), 'mags', finite=False)
        if frame.mag_err is not None:
            err = vector(frame.mag_err, len(xy), 'mag_err', finite=False)
            if np.any(err[np.isfinite(err)] < 0):
                raise ValueError('mag_err cannot contain negative uncertainties.')

    def _assess_solution(self, frames: Sequence[LogPolarFrameInput], solution: LogPolarSolution,
                         errors: dict, ref_tree: RadiusKDTree) -> None:
        for index, (frm, result) in enumerate(zip(frames, solution.frames, strict=True)):
            result._errors = errors.get(index)
            if not result.calibrated:
                continue
            result.training_check = _assess(result.wcs, np.asarray(frm.xy), frm.image_shape, ref_tree)
            if frm.validation_xy is not None:
                tree = ref_tree if self.validation_reference is None else self.validation_reference._tree
                result.validation = _assess(result.wcs, np.asarray(frm.validation_xy), frm.image_shape, tree)

        if self.diagnostics is not None:
            for frm, result in zip(frames, solution.frames, strict=True):
                self.diagnostics(
                    dict(stage='refined', frame=frm.frame_id, count=result.n_external,
                         rms_arcsec=result.external_rms_arcsec, calibrated=bool(result.calibrated)))

    @measured('logpolar.bundle')
    def _solve_bundle(self, frames: Sequence[LogPolarFrameInput], ra_ref: NDArray[np.float64],
                      dec_ref: NDArray[np.float64], ref_xyz: NDArray[np.float64], ref_tree: RadiusKDTree,
                      ref_var_deg2: NDArray[np.float64], ref_mags_arr: NDArray[np.float64] | None,
                      ref_mag_err_arr: NDArray[np.float64] | None, *, match_coarse: bool,
                      scale_bounds: tuple[float, float]) -> LogPolarSolution:
        """Execute optional coarse alignment, global IRLS bundle solve, and summary."""
        for frame in frames:
            self._validate_frame(frame)

        wcs_cur: list[WCS] = []
        contrasts: list[float] = []
        for frm in frames:
            w0 = build_initial_wcs(frm)
            if match_coarse and frm.fit_external:
                w0, contrast = coarse_align_frame(frm, w0, ra_ref, dec_ref, ref_xyz, ref_tree,
                                                  crossid_radius_arcsec=self.crossid_radius_arcsec,
                                                  scale_bounds=scale_bounds, allow_reflection=self.allow_reflection,
                                                  dense_search=self.dense_search, diagnostics=self.diagnostics,
                                                  adaptive_search=self.adaptive_search, reference=self.reference)
            else:
                contrast = 0.0
            wcs_cur.append(w0)
            contrasts.append(contrast)

        ctr_xyzs = np.array([radec_to_xyz(w.wcs.crval[0], w.wcs.crval[1]) for w in wcs_cur], dtype=np.float64)

        # Center the common projection plane on catalog-anchored frames so an
        # unrelated pointing outlier cannot drag the tangent point off-field.
        anchored: list[int] = []
        initial_tol = arcsec_to_chord(2.5 * self.crossid_radius_arcsec)
        for m, frame in enumerate(frames):
            xy = np.asarray(frame.xy, dtype=float)
            sky = radec_to_xyz(*wcs_cur[m].all_pix2world(xy[:, 0], xy[:, 1], 0))
            matched, _, _ = unique_nearest(sky, ref_tree, initial_tol)
            if frame.fit_external and len(matched) >= 3:
                anchored.append(m)

        m_global = (ctr_xyzs[anchored].mean(axis=0) if anchored else ctr_xyzs.mean(axis=0))
        if np.linalg.norm(m_global) < 1e-10:
            raise ValueError('Frames require a common tangent hemisphere.')
        m_global /= np.linalg.norm(m_global)
        ref_sky_deg = world_plane_project(ref_xyz, m_global, scale=180.0 / np.pi)

        exps_full = _sip_monomial_exponents(self.distort_order, min_power=0)
        xys = [np.asarray(f.xy, dtype=np.float64) for f in frames]
        crpixs = [(0.5 * (int(f.image_shape[1]) - 1), 0.5 * (int(f.image_shape[0]) - 1)) for f in frames]
        uvs = [xys[m] - np.asarray(crpixs[m]) for m in range(len(frames))]
        uhs = [norm_coords(xys[m], frames[m].image_shape) for m in range(len(frames))]
        designs_full = [_eval_design(uhs[m][0], uhs[m][1], exps_full) for m in range(len(frames))]
        worker = self
        if self.auto_order and self.distort_order > 1:
            xyz = [radec_to_xyz(*w.all_pix2world(xy, 0).T) for w, xy in zip(wcs_cur, xys, strict=True)]
            planes = [world_plane_project(v, m_global, scale=180 / np.pi) for v in xyz]
            obs, _ = collect_external_observations(frames, wcs_cur, planes, xyz, ref_tree, ref_sky_deg, ref_var_deg2,
                                                   len(ra_ref), uvs, uhs, designs_full,
                                                   [d[:, 3:] for d in designs_full], initial_tol, True, self.sigma_clip)
            worker = copy(self)
            worker.distort_order = select_order(obs, self.distort_order)
            exps_full = _sip_monomial_exponents(worker.distort_order, min_power=0)
            designs_full = [d[:, :len(exps_full)] for d in designs_full]
        designs_hi = [d[:, 3:] for d in designs_full]
        errors = {}

        calibrated = np.zeros(len(frames), dtype=bool)
        # Anneal the matching radius inward across iterations, deferring outlier
        # clipping until after iteration 0 locks down coarse offsets.
        radii = np.linspace(2.5 * self.crossid_radius_arcsec, self.crossid_radius_arcsec, max(self.n_iter, 1))
        for it_idx, r_arcsec in enumerate(radii):
            wcs_cur, calibrated = worker._run_bundle_iteration(
                frames, wcs_cur, xys, crpixs, uvs, uhs, designs_full, designs_hi, exps_full, m_global, ref_tree,
                ref_sky_deg, ref_var_deg2, len(ra_ref), float(r_arcsec), apply_clip=(it_idx >= 1),
                errors=errors if self.estimate_uncertainty and it_idx == len(radii) - 1 else None)

        solution = worker._compute_final_diagnostics(frames, wcs_cur, xys, contrasts, ref_tree, ref_xyz, ref_mags_arr,
                                                     calibrated, ref_mag_err_arr)

        self._assess_solution(frames, solution, errors, ref_tree)
        return solution

    @measured('logpolar.solve')
    def solve_field(self, frames_or_xy: Sequence[LogPolarFrameInput] | LogPolarFrameInput | ArrayLike,
                    image_shape: tuple[int, int] | None = None, *, initial_wcs: WCS | None = None,
                    fluxes: ArrayLike | None = None, mags: ArrayLike | None = None, mag_err: ArrayLike | None = None,
                    pos_err_px: ArrayLike | None = None,
                    center: (SkyCoord | str | bytes
                             | tuple[float | str, float | str] | NDArray[np.float64] | None) = None,
                    radius_deg: float | None = None, scale_hint_arcsec: tuple[float, float] | float | None = None,
                    max_mag: float | None = None, obstime: Time | str | None = None,
                    validation_xy: ArrayLike | None = None) -> LogPolarSolution:
        """Jointly calibrate one or more frames against constructor reference data.

        For a mosaic, pass a sequence of
        :class:`~astropop.astrometry.logpolar.LogPolarFrameInput` records.
        A single frame accepts the same ``(image_xy, image_shape)`` inputs as
        :meth:`QuadHashSolver.solve_field`.

        Parameters
        ----------
        frames_or_xy
            Multi-frame exposure sequence, single ``LogPolarFrameInput``, or
            ``(N, 2)`` 0-based detected star coordinates.
        image_shape
            Detector shape ``(ny, nx)`` when passing raw ``image_xy``.
        validation_xy
            Separate zero-based check detections for one frame. For a bundle
            set validation_xy on each LogPolarFrameInput instead.
        initial_wcs
            Optional initial WCS guess when passing raw ``image_xy``.
        fluxes, mags, mag_err, pos_err_px
            Per-star fluxes (converted to instrumental magnitudes when ``mags`` is
            omitted), magnitudes, uncertainties, and pixel centroid errors when
            passing raw ``image_xy``.
        center
            Field center hint (sets nominal frame center for raw ``image_xy`` and
            anchors cone queries for constructor-configured catalogs).
        radius_deg
            Catalog cone-search radius in degrees (inferred from frame footprints
            when omitted).
        scale_hint_arcsec
            Expected ``(min, max)`` scale interval or nominal scale in arcsec/px
            when passing raw ``image_xy`` without ``initial_wcs``.
        max_mag
            Faint magnitude cutoff forwarded to catalog queries.
        obstime
            Observation epoch for proper-motion propagation.

        Returns
        -------
        LogPolarSolution
            Calibrated WCS models, residual diagnostics, and relative/absolute
            photometric zero-points.
        """
        frames, eff_scale_bounds = self._coerce_frames(frames_or_xy, image_shape, initial_wcs=initial_wcs,
                                                       fluxes=fluxes, mags=mags, mag_err=mag_err, pos_err_px=pos_err_px,
                                                       center=center, scale_hint_arcsec=scale_hint_arcsec)
        if validation_xy is not None:
            from dataclasses import replace
            if len(frames) != 1 or frames[0].validation_xy is not None:
                raise ValueError('Specify validation_xy once per frame')
            frames = [replace(frames[0], validation_xy=validation_xy)]
        ra_ref, dec_ref, ref_xyz, ref_tree, ref_var_deg2, r_mags, r_mag_err = (self._resolve_reference(
            frames, center=center, radius_deg=radius_deg, max_mag=max_mag, obstime=obstime))
        return self._solve_bundle(frames, ra_ref, dec_ref, ref_xyz, ref_tree, ref_var_deg2, r_mags, r_mag_err,
                                  match_coarse=self.match_coarse, scale_bounds=eff_scale_bounds)

    def solve_overlaps(self, frames: Sequence[LogPolarFrameInput], *, anchor: int = 0, pairs: dict | None = None,
                       anchor_only: bool = True, **kwargs: Any) -> LogPolarSolution:
        """Seed exposures from a trusted anchor WCS and jointly refine them.

        Supply optional integer (frame row, anchor row) pairs keyed by frame
        index for sparse exposures. Otherwise register each exposure against
        the anchor. Keep check positions separate in each frame. The anchor
        must have an initial WCS and independent external reference support.
        Set anchor_only=False to use external constraints in other frames too.
        Results retain the seed index. This method never performs blind solving.
        """
        from dataclasses import replace

        from .overlap import seed_overlaps

        if self.external_weight == 0 or self.internal_weight == 0:
            raise ValueError('Both external and internal weights must be positive')
        seeded, support = seed_overlaps(frames, anchor, {} if pairs is None else pairs, self.allow_reflection,
                                        self.scale_bounds)
        worker = copy(self)
        if not seeded[anchor].fit_external:
            raise ValueError('Anchor must allow external fitting')
        if anchor_only:
            seeded = [replace(f, fit_external=i == anchor) for i, f in enumerate(seeded)]
        worker.match_coarse = False
        if self.auto_order:
            weakest = min(n for i, n in enumerate(support) if i != anchor)
            while worker.distort_order > 1:
                degree = worker.distort_order
                if weakest >= (degree + 1) * (degree + 2):
                    break
                worker.distort_order -= 1
        result = worker.solve_field(seeded, **kwargs)
        base = result.frames[anchor]
        if not base.calibrated or not base.training_check.passed:
            raise RuntimeError('No reliable external anchor for the overlap solution')
        for i, plate in enumerate(result.frames):
            if i == anchor:
                continue
            plate.seed_frame = int(anchor)
            if not plate.calibrated or plate.n_internal < 3:
                raise RuntimeError(f'Insufficient overlap constraints for frame {i}')
        return result

    @measured('logpolar.check_wcs')
    def check_wcs(self, frames_or_xy: Sequence[LogPolarFrameInput] | LogPolarFrameInput | ArrayLike,
                  image_shape: tuple[int, int] | None = None, wcs: WCS | None = None, *,
                  fluxes: ArrayLike | None = None, mags: ArrayLike | None = None, mag_err: ArrayLike | None = None,
                  pos_err_px: ArrayLike | None = None, center: (SkyCoord | str | bytes
                                                                | tuple[float | str, float | str] | NDArray[np.float64]
                                                                | None) = None, radius_deg: float | None = None,
                  max_mag: float | None = None, obstime: Time | str | None = None) -> LogPolarSolution:
        """Verify and refine candidate WCS header(s) directly without coarse search.

        Runs the log-polar IRLS cross-identification and distortion bundle directly
        around each frame's candidate WCS (with coarse matching disabled) and
        raises if any frame fails calibration.

        Parameters
        ----------
        frames_or_xy
            Frames carrying ``initial_wcs``, or raw ``(N, 2)`` star centroids.
        image_shape
            Detector shape ``(ny, nx)`` when passing raw ``image_xy``.
        wcs
            Candidate WCS required when passing raw ``image_xy``.
        fluxes, mags, mag_err, pos_err_px, center, radius_deg, max_mag, obstime
            Optional field parameters; see :meth:`solve_field`.

        Returns
        -------
        LogPolarSolution
            Verified and refined multi-/single-frame solution.

        Raises
        ------
        ValueError
            If a candidate WCS is missing for any input frame.
        RuntimeError
            If reference configuration is missing or any frame fails calibration.
        """
        if isinstance(frames_or_xy, LogPolarFrameInput):
            if frames_or_xy.initial_wcs is None and wcs is None:
                raise ValueError('check_wcs requires initial_wcs or explicit wcs.')
            if frames_or_xy.initial_wcs is None:
                frames_or_xy = LogPolarFrameInput(xy=frames_or_xy.xy, image_shape=frames_or_xy.image_shape,
                                                  initial_wcs=wcs, pos_err_px=frames_or_xy.pos_err_px,
                                                  mags=frames_or_xy.mags, frame_id=frames_or_xy.frame_id,
                                                  mag_err=frames_or_xy.mag_err)
            frames = [frames_or_xy]
        elif (isinstance(frames_or_xy, Sequence) and not isinstance(frames_or_xy, (str, bytes, np.ndarray))
              and (len(frames_or_xy) == 0 or isinstance(frames_or_xy[0], LogPolarFrameInput))):
            frames, _ = self._coerce_frames(frames_or_xy, image_shape)
            if any(frm.initial_wcs is None for frm in frames):
                raise ValueError('All frames passed to LogPolarSolver.check_wcs must supply '
                                 'initial_wcs.')
        else:
            if wcs is None or not isinstance(wcs, WCS) or not wcs.has_celestial:
                raise ValueError('check_wcs requires a celestial wcs when passing image_xy.')
            frames, _ = self._coerce_frames(frames_or_xy, image_shape, initial_wcs=wcs, fluxes=fluxes, mags=mags,
                                            mag_err=mag_err, pos_err_px=pos_err_px, center=center)

        ra_ref, dec_ref, ref_xyz, ref_tree, ref_var_deg2, r_mags, r_mag_err = (self._resolve_reference(
            frames, center=center, radius_deg=radius_deg, max_mag=max_mag, obstime=obstime))
        sol = self._solve_bundle(frames, ra_ref, dec_ref, ref_xyz, ref_tree, ref_var_deg2, r_mags, r_mag_err,
                                 match_coarse=False, scale_bounds=self.scale_bounds)
        failed = [f for f in sol.frames if not f.calibrated]
        if failed:
            details = ', '.join(f"{f.frame_id}: {f.failure_reason or 'uncalibrated'}" for f in failed)
            raise RuntimeError(f'LogPolarSolver.check_wcs failed verification ({details}).')
        return sol
