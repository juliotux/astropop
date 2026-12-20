"""Data structures for log-polar multi-frame astrometric and photometric calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .uncertainty import PlateErrors

import numpy as np
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray

from .reliability import SkyValidation

__all__ = ['LogPolarFrameInput', 'LogPolarFrameSolution', 'LogPolarSolution']


@dataclass
class LogPolarFrameInput:
    """Per-frame inputs supplied to :class:`~astropop.astrometry.LogPolarSolver`.

    Attributes
    ----------
    xy : array_like
        Detected source ``(N, 2)`` pixel coordinates in 0-based indexing.
    image_shape : tuple[int, int]
        Detector image shape ``(ny, nx)``.
    initial_wcs : astropy.wcs.WCS or None, optional
        Initial WCS guess for this frame. When omitted, both
        ``center_hint_deg`` and ``pixel_scale_hint_arcsec`` must be set.
    center_hint_deg : tuple[float, float] or None, optional
        Approximate ``(ra_deg, dec_deg)`` field center when ``initial_wcs`` is
        not given.
    pixel_scale_hint_arcsec : float or None, optional
        Approximate pixel scale in arcsec/pixel when ``initial_wcs`` is not
        given.
    pos_err_px : array_like or None, optional
        Per-star centroid uncertainty in pixels (default assumed 0.1 px).
    mags : array_like or None, optional
        Instrumental magnitudes aligned with ``xy`` for relative photometry.
    frame_id : str, int, or None, optional
        Optional caller-supplied label echoed in :class:`LogPolarFrameSolution`.
    mag_err : array_like or None, optional
        Per-star instrumental magnitude uncertainties in mag.
    validation_xy : array_like, optional
        Separate check positions excluded from all fitting.
    fit_external : bool
        Include this frame in catalog fitting and external diagnostics.
    """

    xy: ArrayLike
    image_shape: tuple[int, int]
    initial_wcs: WCS | None = None
    center_hint_deg: tuple[float, float] | None = None
    pixel_scale_hint_arcsec: float | None = None
    pos_err_px: ArrayLike | None = None
    mags: ArrayLike | None = None
    frame_id: str | int | None = None
    mag_err: ArrayLike | None = None
    validation_xy: ArrayLike | None = None
    fit_external: bool = True


@dataclass
class LogPolarFrameSolution:
    """Calibrated single-frame results inside a :class:`LogPolarSolution`.

    Attributes
    ----------
    frame_id : str or int
        Caller-provided identifier, or the integer frame index when unset.
    wcs : astropy.wcs.WCS
        Refined local WCS for this frame (``SIP`` or ``TPV``).
    n_external : int
        Number of 1-to-1 external reference catalog matches within cross-ID
        tolerance.
    n_internal : int
        Total overlap matches pairing this frame with other calibrated frames.
    external_rms_arcsec : float
        RMS external astrometric residual in arcseconds (``NaN`` if unanchored).
    internal_rms_arcsec : float
        RMS internal overlap residual in arcseconds.
    matched_field_idx : ndarray of shape (M,)
        0-based indices into ``frame.xy`` for external matches.
    matched_ref_idx : ndarray of shape (M,)
        0-based indices into the reference catalog for external matches.
    pixel_scale_arcsec : float
        Local pixel scale derived from ``det(CD)`` in arcsec/pixel.
    rotation_deg : float
        Detector position angle in degrees after parity normalization.
    parity : {-1, 1}
        Sign of ``det(CD)`` (``-1`` for standard astronomical east-left images).
    zp_offset : float, optional
        Fitted photometric zero-point offset in magnitudes (``NaN`` when
        photometry could not be constrained).
    coarse_contrast : float, optional
        Peak contrast metric from coarse pre-alignment (``0.0`` if skipped).
    calibrated : bool, optional
        Whether the global astrometric bundle had sufficient constraints to
        calibrate this frame.
    failure_reason : str or None, optional
        Human-readable explanation when ``calibrated`` is ``False``.
    """

    frame_id: str | int
    wcs: WCS
    n_external: int
    n_internal: int
    external_rms_arcsec: float
    internal_rms_arcsec: float
    matched_field_idx: NDArray[np.int32]
    matched_ref_idx: NDArray[np.int32]
    pixel_scale_arcsec: float
    rotation_deg: float
    parity: int
    zp_offset: float = 0.0
    coarse_contrast: float = 0.0
    calibrated: bool = True
    failure_reason: str | None = None
    seed_frame: int | None = None
    training_check: SkyValidation | None = None
    validation: SkyValidation | None = None
    _errors: PlateErrors | None = field(default=None, repr=False)

    @property
    def parameter_covariance(self) -> np.ndarray | None:
        """Conditional plate coefficient covariance, or None if unavailable."""
        return None if self._errors is None else self._errors.covariance.copy()

    def pixel_to_world_with_errors(self, x: ArrayLike, y: ArrayLike, x_err: ArrayLike = 0.,
                                   y_err: ArrayLike = 0.) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return RA, Dec (degrees) and local east/north covariance in arcsec²."""
        if self._errors is None:
            raise ValueError('No plate covariance. Enable estimate_uncertainty and check rank and size limits.')
        return self._errors.project(self.wcs, x, y, x_err, y_err)

    @property
    def validated(self) -> bool:
        """True only after a successful separate sky check."""
        return self.calibrated and self.validation is not None and self.validation.passed

    @property
    def validation_score(self) -> float:
        """Independent log10 chance score, or NaN without holdout."""
        return self.validation.score if self.validation is not None else np.nan

    @property
    def rejection_reason(self) -> str | None:
        """First failure reason or None for an accepted holdout."""
        if not self.calibrated:
            return self.failure_reason or 'uncalibrated'
        if self.validation is None:
            return 'no_holdout'
        return self.validation.reason


@dataclass
class LogPolarSolution:
    """Global multi-frame calibration produced by :class:`~astropop.astrometry.LogPolarSolver`.

    Attributes
    ----------
    frames : list[LogPolarFrameSolution]
        Per-frame astrometric and photometric calibration summaries.
    wcs_list : list[astropy.wcs.WCS]
        Calibrated WCS objects ordered identically to the input frames.
    internal_rms_arcsec : float
        Global RMS internal overlap residual in arcseconds across all calibrated
        pairs.
    external_rms_arcsec : float
        Global RMS external catalog residual in arcseconds (``NaN`` if none).
    n_internal_pairs : int
        Total overlap star pairs linking calibrated frames.
    n_external_matches : int
        Total external catalog matches summed across all calibrated frames.
    distortion_mode : {"independent", "shared"}
        Bundle polynomial parameterization used during solving.
    distort_order : int
        Maximum spatial polynomial degree fitted per frame or focal plane.
    output_wcs : {"sip", "tpv"}
        Exported FITS distortion convention.
    zp_offsets : ndarray of shape (F,)
        Per-frame photometric zero-point offsets in magnitudes.
    """

    frames: list[LogPolarFrameSolution]
    wcs_list: list[WCS]
    internal_rms_arcsec: float
    external_rms_arcsec: float
    n_internal_pairs: int
    n_external_matches: int
    distortion_mode: str
    distort_order: int
    output_wcs: str
    zp_offsets: NDArray[np.float64]

    @property
    def calibrated(self) -> bool:
        """True when every frame has a fitted plate."""
        return bool(self.frames) and all(f.calibrated for f in self.frames)

    @property
    def validated(self) -> bool:
        """True when every frame passes its independent check."""
        return bool(self.frames) and all(f.validated for f in self.frames)

    @property
    def validation_score(self) -> float:
        """Weakest frame score. Missing checks propagate NaN."""
        return float(np.min([f.validation_score for f in self.frames])) if self.frames else np.nan

    @property
    def rejection_reason(self) -> str | None:
        """First rejected frame's reason."""
        return next((f.rejection_reason for f in self.frames if not f.validated), None)

    def pixel_to_world_with_errors(self, x: ArrayLike, y: ArrayLike, x_err: ArrayLike = 0., y_err: ArrayLike = 0., *,
                                   frame: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project points through a selected frame, including calibration errors."""
        return self.frames[frame].pixel_to_world_with_errors(x, y, x_err, y_err)
