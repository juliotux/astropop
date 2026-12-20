"""Template-WCS astrometric solver using 2D FFT cross-correlation and WCS refit."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray

from ..core.catalogs import query_astropop_catalog
from ..core.geometry import propagate_proper_motion, radec_to_xyz
from ..core.types import AstrometrySolution, BaseAstrometrySolver
from ..core.validation import float_array, integer, points, positive_scalar
from ..core.validation import image_shape as validate_image_shape
from ..core.wcs import compute_wcs_residuals, fit_sip_distortion, fit_tan_wcs
from ..core.wcs.utils import linear_matrix, make_tan_wcs
from ..core.wcs.verification import score_wcs
from ..quadhash.verify import BayesianVerifier
from .fft_matcher import PairHistogramMatcher

__all__ = ['TemplateWCSSolver']


class TemplateWCSSolver(BaseAstrometrySolver):
    """WCS-refit plate solver using FFT cross-correlation from an initial WCS.

    Parameters
    ----------
    catalog
        Catalog identifier, pre-fetched ``SourcesCatalog``, or query callable
        used when resolving sky references without explicit arrays.
    band
        Photometric filter name(s) forwarded to catalog queries.
    catalog_kwargs
        Extra keyword arguments passed to the catalog query backend.
    ref_ra_deg, ref_dec_deg
        Explicit 1D reference star right ascension and declination in degrees.
    ref_skycoord
        Reference catalog as an Astropy ``SkyCoord`` object.
    bin_size
        Histogram bin size in pixels for FFT translation recovery.
    smooth_sigma
        Gaussian kernel width in histogram bins.
    match_tol_px
        Pixel radius used to associate FFT-shifted stars with predicted catalog
        positions.
    pixel_error
        Expected astrometric jitter in pixels passed to Bayesian verification.
    distractor_frac
        Prior probability that a detected source is an uncataloged distractor.
    log_odds_threshold
        Minimum Bayesian log-odds needed to validate a solved WCS.
    min_matches
        Minimum verified matched star count (>= 3).
    use_c
        Whether to accelerate Bayesian verification in the ``_core`` backend.

    Attributes
    ----------
    catalog : str, callable, SourcesCatalog, or None
        Configured catalog source.
    band : str, list[str], or None
        Photometric filter constraint forwarded to catalog queries.
    catalog_kwargs : dict or None
        Extra keyword arguments forwarded to catalog queries.
    ref_ra_deg, ref_dec_deg : array_like or None
        Configured explicit reference coordinate arrays.
    ref_skycoord : astropy.coordinates.SkyCoord or None
        Configured Astropy ``SkyCoord`` reference table.
    bin_size : float
        FFT raster bin spacing in pixels.
    smooth_sigma : float
        Gaussian smoothing width in histogram bins.
    match_tol_px : float
        Spatial association tolerance in pixels.
    pixel_error : float
        1-sigma positional uncertainty for Bayesian scoring.
    distractor_frac : float
        Background/distractor prior fraction.
    log_odds_threshold : float
        Acceptance threshold in natural log-odds.
    min_matches : int
        Minimum accepted match count.
    use_c : bool
        Flag toggling compiled C++ verification.
    matcher : PairHistogramMatcher
        Configured 2D FFT pre-alignment matcher.
    verifier : BayesianVerifier
        Configured Bayesian match scorer.
    """

    def __init__(self, *, catalog: str | Callable[..., Any] | Any | None = None, band: str | list[str] | None = None,
                 catalog_kwargs: dict[str, Any] | None = None, ref_ra_deg: ArrayLike | None = None,
                 ref_dec_deg: ArrayLike | None = None, ref_skycoord: SkyCoord | None = None, bin_size: float = 3.0,
                 smooth_sigma: float = 1.5, match_tol_px: float = 12.0, pixel_error: float = 1.5,
                 distractor_frac: float = 0.25, log_odds_threshold: float = 15.0, min_matches: int = 4,
                 use_c: bool = True) -> None:
        if (ref_ra_deg is None) != (ref_dec_deg is None):
            raise ValueError('Supply both ref_ra_deg and ref_dec_deg.')
        if (sum(x is not None for x in (catalog, ref_ra_deg, ref_skycoord)) > 1):
            raise ValueError('Specify only one of catalog, (ref_ra_deg, ref_dec_deg), or '
                             'ref_skycoord.')

        self.catalog = catalog
        self.band = band
        self.catalog_kwargs = (dict(catalog_kwargs) if catalog_kwargs is not None else None)
        self.ref_ra_deg = ref_ra_deg
        self.ref_dec_deg = ref_dec_deg
        self.ref_skycoord = ref_skycoord
        self.bin_size = float(bin_size)
        self.smooth_sigma = float(smooth_sigma)
        self.match_tol_px = float(match_tol_px)
        self.pixel_error = float(pixel_error)
        self.distractor_frac = float(distractor_frac)
        self.log_odds_threshold = float(log_odds_threshold)
        self.min_matches = integer(min_matches, 'min_matches', minimum=3)
        self.use_c = bool(use_c)

        self.matcher = PairHistogramMatcher(bin_size=self.bin_size, smooth_sigma=self.smooth_sigma,
                                            pixel_tol=self.match_tol_px, min_matches=max(3, self.min_matches),
                                            transform_type='similarity', allow_reflection=False)
        self.verifier = BayesianVerifier(pixel_error=self.pixel_error, distractor_frac=self.distractor_frac,
                                         log_odds_threshold=self.log_odds_threshold, use_c=self.use_c)

    @staticmethod
    def wcs_from_hint(center_deg: tuple[float, float], image_shape: tuple[int, int], pixel_scale_arcsec: float, *,
                      rotation_deg: float = 0.0, parity: int = -1) -> WCS:
        """Build a nominal ``RA---TAN`` / ``DEC--TAN`` WCS from pointing hints.

        Parameters
        ----------
        center_deg
            Approximate field center ``(ra_deg, dec_deg)``.
        image_shape
            Image shape ``(ny, nx)`` used to place ``CRPIX`` at the center.
        pixel_scale_arcsec
            Nominal plate scale in arcsec/pixel.
        rotation_deg
            Position angle rotation in degrees.
        parity
            Coordinate handedness; negative flips east-left relative to north.

        Returns
        -------
        astropy.wcs.WCS
            Gnomonic TAN WCS centered on ``center_deg``.
        """
        ny, nx = int(image_shape[0]), int(image_shape[1])
        scale_deg = float(pixel_scale_arcsec) / 3600.0
        angle_rad = np.radians(rotation_deg)
        cd = scale_deg * np.array([[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]])
        # Standard sky images mirror X so east points left when north is up.
        if parity < 0:
            cd[:, 0] *= -1.0
        crpix0 = (0.5 * (nx - 1), 0.5 * (ny - 1))
        return make_tan_wcs(crpix0, center_deg, cd)

    @staticmethod
    def rebase_template_wcs(template_wcs: WCS, new_center_deg: tuple[float, float]) -> WCS:
        """Copy an existing calibrated WCS and update ``CRVAL`` to a new center.

        Parameters
        ----------
        template_wcs
            Calibrated reference WCS whose ``CD`` and SIP terms match the setup.
        new_center_deg
            Updated pointing center ``(ra_deg, dec_deg)``.

        Returns
        -------
        astropy.wcs.WCS
            Deep copy of ``template_wcs`` pointed at ``new_center_deg``.
        """
        rebased = template_wcs.deepcopy()
        rebased.wcs.crval = [float(new_center_deg[0]), float(new_center_deg[1])]
        return rebased

    def _resolve_reference_catalog(
        self, initial_wcs: WCS, diag_px: float, center: Any | None, radius_deg: float | None,
        obstime: Time | str | None, max_mag: float | None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
        """Resolve finite reference coordinates, proper motions, and 3D unit vectors."""
        if self.ref_ra_deg is not None and self.ref_dec_deg is not None:
            ra = float_array(self.ref_ra_deg)
            dec = float_array(self.ref_dec_deg)
        else:
            if self.ref_skycoord is not None:
                skycoord = self.ref_skycoord
            elif self.catalog is not None:
                if radius_deg is None:
                    pix_scale_deg = float(np.sqrt(abs(np.linalg.det(linear_matrix(initial_wcs)))))
                    radius_deg = max(0.05, 0.85 * diag_px * pix_scale_deg)
                crval = initial_wcs.wcs.crval
                q_center = (center if center is not None else (float(crval[0]), float(crval[1])))
                sources = query_astropop_catalog(q_center, float(radius_deg), catalog=self.catalog, band=self.band,
                                                 max_mag=max_mag, **(self.catalog_kwargs or {}))
                skycoord = sources.skycoord()
            else:
                raise RuntimeError('No reference catalog, ref_skycoord, or (ref_ra_deg, '
                                   'ref_dec_deg) configured in TemplateWCSSolver.')

            skycoord = propagate_proper_motion(skycoord, obstime)
            ra = np.atleast_1d(np.asarray(skycoord.ra.deg, dtype=np.float64))
            dec = np.atleast_1d(np.asarray(skycoord.dec.deg, dtype=np.float64))

        if ra.ndim != 1 or dec.shape != ra.shape:
            raise ValueError('Reference coordinates must be matching 1D arrays.')
        if np.any(np.abs(dec[np.isfinite(dec)]) > 90):
            raise ValueError('Reference declination must be within [-90, 90].')

        valid_sky = np.isfinite(ra) & np.isfinite(dec)
        reference_rows = np.flatnonzero(valid_sky).astype(np.int32)
        ra = ra[valid_sky]
        dec = dec[valid_sky]
        if len(ra) < self.min_matches:
            raise ValueError(f'Need at least {self.min_matches} finite reference stars.')
        return ra, dec, radec_to_xyz(ra, dec), reference_rows

    def _align_and_verify(self, pts: NDArray[np.float64], initial_wcs: WCS, ra: NDArray[np.float64],
                          dec: NDArray[np.float64], ref_xyz: NDArray[np.float64], image_shape: tuple[int, int],
                          crpix0: tuple[float, float], margin_frac: float,
                          sip_order: int | None) -> tuple[WCS, Any, NDArray[np.int32]]:
        """Project catalog into template frame, recover FFT shift, and score WCS."""
        ny, nx = image_shape
        rx, ry = initial_wcs.all_world2pix(ra, dec, 0)

        # Restrict projected stars to a bounded margin around the detector so
        # stars on the opposite sky hemisphere or wide cone searches do not
        # stretch the FFT raster grid.
        mx = margin_frac * nx
        my = margin_frac * ny
        in_margin = (np.isfinite(rx) & np.isfinite(ry) & (rx >= -mx) & (rx <= nx + mx) & (ry >= -my) & (ry <= ny + my))
        if np.count_nonzero(in_margin) < self.min_matches:
            raise RuntimeError('Too few reference stars projected near initial_wcs footprint.')

        reg = self.matcher.match(pts, np.column_stack([rx[in_margin], ry[in_margin]]))
        if reg.n_matched < 3:
            raise RuntimeError(f'TemplateWCSSolver FFT matcher found only {reg.n_matched} pairs (< 3).')

        f_idx = reg.matched_src_idx
        r_idx = np.flatnonzero(in_margin)[reg.matched_dst_idx]
        model = self._fit_model(pts[f_idx], ref_xyz[r_idx], crpix0, image_shape, sip_order)
        ver, ref_idx_box = score_wcs(model, pts, ref_xyz, image_shape, self.verifier)
        if ver.n_matched < self.min_matches or ver.log_odds < self.log_odds_threshold:
            raise RuntimeError(f'TemplateWCSSolver verification failed '
                               f'(n_matched={ver.n_matched}, log_odds={ver.log_odds:.2f} '
                               f'< {self.log_odds_threshold:.2f}).')
        return model, ver, ref_idx_box

    @staticmethod
    def _fit_model(pixel_xy: NDArray[np.float64], sky_xyz: NDArray[np.float64], crpix0: tuple[float, float],
                   shape: tuple[int, int], sip_order: int | None) -> WCS:
        """Fit linear TAN WCS and optionally upgrade to SIP distortion."""
        model = fit_tan_wcs(pixel_xy, sky_xyz, crpix0=crpix0, n_iter=5, allow_shear=True)
        if sip_order is not None and sip_order >= 2:
            n_terms = (sip_order + 1) * (sip_order + 2) // 2
            # Require at least 4 spare degrees of freedom before fitting SIP
            # polynomials to prevent overfitting small matched sets.
            if len(pixel_xy) >= n_terms + 4:
                model = fit_sip_distortion(model, pixel_xy, sky_xyz, order=sip_order, inv_order=sip_order + 1,
                                           image_shape=shape)
        return model

    @staticmethod
    def _package_solution(wcs_refined: WCS, ver: Any, ref_idx_box: NDArray[np.int32], pts: NDArray[np.float64],
                          ref_xyz: NDArray[np.float64], reference_rows: NDArray[np.int32]) -> AstrometrySolution:
        """Package matched star residuals and provenance into ``AstrometrySolution``."""
        matched_f = pts[ver.matched_field_idx]
        matched_ref_local = ref_idx_box[ver.matched_ref_idx]
        matched_ref_global = reference_rows[matched_ref_local]
        matched_xyz = ref_xyz[matched_ref_local]
        n_ref_box = len(ref_idx_box)

        rms_px, rms_arcsec, res_px = compute_wcs_residuals(wcs_refined, matched_f, matched_xyz)
        cd = linear_matrix(wcs_refined)
        pix_scale_arcsec = float(np.sqrt(abs(np.linalg.det(cd))) * 3600.0)
        return AstrometrySolution(
            wcs=wcs_refined, log_odds=float(ver.log_odds), n_matched=len(matched_f), n_field=len(pts), n_ref=n_ref_box,
            matched_field_idx=ver.matched_field_idx.astype(np.int32),
            matched_ref_idx=matched_ref_global.astype(np.int32), residuals_px=res_px, rms_px=float(rms_px),
            rms_arcsec=float(rms_arcsec), pixel_scale_arcsec=pix_scale_arcsec,
            center_ra_deg=float(wcs_refined.wcs.crval[0]), center_dec_deg=float(wcs_refined.wcs.crval[1]),
            parity=-1 if np.linalg.det(cd) < 0 else 1, solver_name='TemplateWCSSolver', index_id=None)

    def solve_field(self, image_xy: ArrayLike, image_shape: tuple[int, int], *, initial_wcs: WCS | None = None,
                    center: (SkyCoord | str | bytes
                             | tuple[float | str, float | str] | NDArray[np.float64] | None) = None,
                    radius_deg: float | None = None, max_mag: float | None = None, obstime: Time | str | None = None,
                    margin_frac: float = 0.25, sip_order: int | None = 2) -> AstrometrySolution:
        """Align ``image_xy`` to constructor reference data via FFT shift and refit.

        Parameters
        ----------
        image_xy
            Detected source ``(N, 2)`` pixel coordinates in 0-based indexing.
        image_shape
            Detector image shape ``(ny, nx)``.
        initial_wcs
            Starting WCS close enough in scale and orientation that FFT shift
            recovery can bridge the remaining pointing offset.
        center
            Optional cone center override for catalog queries (defaults to
            ``initial_wcs`` center).
        radius_deg
            Catalog cone-search radius in degrees; inferred from image diagonal
            when omitted.
        max_mag
            Faint magnitude cutoff for catalog queries.
        obstime
            Observation epoch used for proper-motion propagation.
        margin_frac
            Fractional padding outside the image bounds when projecting
            catalog stars into the initial WCS plane.
        sip_order
            Polynomial SIP distortion order (``None`` or ``< 2`` fits pure TAN).

        Returns
        -------
        AstrometrySolution
            Verified WCS solution, matched indices, log-odds, and RMS errors.

        Raises
        ------
        ValueError
            If ``initial_wcs`` is missing or inputs have invalid shapes.
        RuntimeError
            If reference configuration is missing, too few projected reference
            stars exist, FFT matching fails, or verification rejects the fit.
        """
        if sip_order is not None:
            sip_order = integer(sip_order, 'sip_order', minimum=0)
        positive_scalar(margin_frac, 'margin_frac', allow_zero=True)
        if initial_wcs is None:
            raise ValueError('TemplateWCSSolver requires an initial_wcs.')
        pts = points(image_xy, 'image_xy')
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError('image_xy must have shape (N, 2).')
        if len(pts) < self.min_matches:
            raise ValueError(f'Need at least {self.min_matches} stars to solve.')

        ny, nx = validate_image_shape(image_shape)
        crpix0 = (0.5 * (nx - 1), 0.5 * (ny - 1))
        ra, dec, ref_xyz, reference_rows = self._resolve_reference_catalog(initial_wcs, float(np.hypot(nx, ny)), center,
                                                                           radius_deg, obstime, max_mag)
        wcs_refined, ver, ref_idx_box = self._align_and_verify(pts, initial_wcs, ra, dec, ref_xyz, (ny, nx), crpix0,
                                                               margin_frac, sip_order)

        # Keep the initial verified model unless refitting on verified pairs
        # maintains or improves Bayesian log-odds and match count.
        initial_r_idx = ref_idx_box[ver.matched_ref_idx]
        proposal = self._fit_model(pts[ver.matched_field_idx], ref_xyz[initial_r_idx], crpix0, image_shape, sip_order)
        proposed_ver, proposed_ids = score_wcs(proposal, pts, ref_xyz, image_shape, self.verifier)
        if (proposed_ver.log_odds >= ver.log_odds and proposed_ver.n_matched >= self.min_matches):
            wcs_refined = proposal
            ver = proposed_ver
            ref_idx_box = proposed_ids

        return self._package_solution(wcs_refined, ver, ref_idx_box, pts, ref_xyz, reference_rows)

    def check_wcs(self, image_xy: ArrayLike, image_shape: tuple[int, int], wcs: WCS, *,
                  center: (SkyCoord | str | bytes
                           | tuple[float | str, float | str] | NDArray[np.float64] | None) = None,
                  radius_deg: float | None = None, max_mag: float | None = None, obstime: Time | str | None = None,
                  sip_order: int | None = 2) -> AstrometrySolution:
        """Verify and refine a candidate ``wcs`` directly without FFT shift search.

        Parameters
        ----------
        image_xy
            Detected source ``(N, 2)`` pixel coordinates in 0-based indexing.
        image_shape
            Detector image shape ``(ny, nx)``.
        wcs
            Candidate celestial WCS to verify and refine.
        center, radius_deg, max_mag, obstime, sip_order
            Field-specific catalog and distortion parameters; see
            :meth:`solve_field`.

        Returns
        -------
        AstrometrySolution
            Verified and refined WCS solution.

        Raises
        ------
        ValueError
            If ``wcs`` lacks celestial axes or input coordinates are invalid.
        RuntimeError
            If reference configuration is missing or verification fails.
        """
        if not isinstance(wcs, WCS) or not wcs.has_celestial:
            raise ValueError('check_wcs requires a celestial astropy.wcs.WCS.')
        if sip_order is not None:
            sip_order = integer(sip_order, 'sip_order', minimum=0)

        pts = points(image_xy, 'image_xy')
        if len(pts) < self.min_matches:
            raise ValueError(f'Need at least {self.min_matches} stars to verify.')

        ny, nx = validate_image_shape(image_shape)
        crpix0 = (0.5 * (nx - 1), 0.5 * (ny - 1))
        _, _, ref_xyz, reference_rows = self._resolve_reference_catalog(wcs, float(np.hypot(nx, ny)), center,
                                                                        radius_deg, obstime, max_mag)

        ver, ref_idx_box = score_wcs(wcs, pts, ref_xyz, (ny, nx), self.verifier)
        wcs_out = wcs
        if ver.n_matched >= 3:
            matched_sky = ref_xyz[ref_idx_box[ver.matched_ref_idx]]
            proposal = self._fit_model(pts[ver.matched_field_idx], matched_sky, crpix0, (ny, nx), sip_order)
            p_ver, p_ids = score_wcs(proposal, pts, ref_xyz, (ny, nx), self.verifier)
            if (p_ver.n_matched >= self.min_matches
                    and (ver.n_matched < self.min_matches or p_ver.log_odds >= ver.log_odds)):
                wcs_out = proposal
                ver = p_ver
                ref_idx_box = p_ids

        if ver.n_matched < self.min_matches or ver.log_odds < self.log_odds_threshold:
            raise RuntimeError(f'TemplateWCSSolver.check_wcs verification failed '
                               f'(n_matched={ver.n_matched}, log_odds={ver.log_odds:.2f} '
                               f'< {self.log_odds_threshold:.2f}).')
        return self._package_solution(wcs_out, ver, ref_idx_box, pts, ref_xyz, reference_rows)
