"""Core dataclasses and abstract base interfaces shared across Astropop engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray

from .geometry import Transform2D, fit_transform

__all__ = ['AstrometrySolution', 'BaseAstrometrySolver', 'BaseMatcher', 'RegistrationResult']


@dataclass
class AstrometrySolution:
    """Result container returned by an astrometric plate solver.

    Attributes
    ----------
    wcs : astropy.wcs.WCS
        Fitted FITS world coordinate system solution.
    log_odds : float
        Bayesian verification log-odds score for the winning solution.
    n_matched : int
        Number of 1-to-1 matched field-to-catalog star pairs.
    n_field : int
        Total number of input field detections evaluated.
    n_ref : int
        Number of catalog reference stars projected inside the image footprint.
    matched_field_idx : ndarray of int32, shape (K,)
        Indices of matched stars in the caller's original field array.
    matched_ref_idx : ndarray of int32, shape (K,)
        Matched reference star indices inside the winning catalog/index.
    residuals_px : ndarray of float64, shape (K,)
        Euclidean pixel separation for each matched pair under ``wcs``.
    rms_px : float
        Root-mean-square astrometric residual in pixels.
    rms_arcsec : float
        Root-mean-square angular astrometric residual in arcseconds.
    pixel_scale_arcsec : float
        Characteristic image scale in arcseconds per pixel.
    center_ra_deg : float
        Solved image-center right ascension (ICRS) in degrees.
    center_dec_deg : float
        Solved image-center declination (ICRS) in degrees.
    parity : int
        Image parity relative to sky tangent projection (``+1`` or ``-1``).
    solver_name : str
        Identifier of the solver backend that produced the solution.
    index_id : int or None, optional
        Numeric identifier of the matching index file, when applicable.
    """

    wcs: WCS
    log_odds: float
    n_matched: int
    n_field: int
    n_ref: int
    matched_field_idx: NDArray[np.int32]
    matched_ref_idx: NDArray[np.int32]
    residuals_px: NDArray[np.float64]
    rms_px: float
    rms_arcsec: float
    pixel_scale_arcsec: float
    center_ra_deg: float
    center_dec_deg: float
    parity: int
    solver_name: str
    index_id: int | None = None


@dataclass
class RegistrationResult:
    """Result container returned by a 2D point-source image registration matcher.

    Attributes
    ----------
    transform : Transform2D
        Estimated homogeneous 2D transformation aligning ``src_xy`` onto ``dst_xy``.
    matched_src_idx : ndarray of int32, shape (K,)
        Indices of matched inliers in the source point array.
    matched_dst_idx : ndarray of int32, shape (K,)
        Indices of matched inliers in the destination point array.
    residuals_px : ndarray of float64, shape (K,)
        Euclidean pixel residuals after applying ``transform``.
    rms_px : float
        Root-mean-square inlier residual in pixels.
    n_matched : int
        Number of accepted 1-to-1 matched pairs.
    method : str
        Registration engine identifier (e.g., ``"quadhash"``, ``"logpolar"``, ``"fft"``).
    """

    transform: Transform2D
    matched_src_idx: NDArray[np.int32]
    matched_dst_idx: NDArray[np.int32]
    residuals_px: NDArray[np.float64]
    rms_px: float
    n_matched: int
    method: str


class BaseAstrometrySolver(ABC):
    """Abstract base interface for celestial plate solvers."""

    @abstractmethod
    def solve_field(self, image_xy: ArrayLike, image_shape: tuple[int, int], **kwargs: Any) -> AstrometrySolution:
        """Solve celestial WCS astrometry from detected 2D star centroids.

        Parameters
        ----------
        image_xy
            Detected star coordinates in 0-based image pixel coordinates.
        image_shape
            Detector dimensions ``(ny, nx)`` in pixels.
        **kwargs
            Field-specific solver options (e.g., ``center``, ``radius_deg``,
            ``scale_hint_arcsec``, ``max_mag``, ``obstime``).

        Returns
        -------
        AstrometrySolution
            Solved WCS, match statistics, and matched star indices.
        """

    @abstractmethod
    def check_wcs(self, image_xy: ArrayLike, image_shape: tuple[int, int], wcs: WCS,
                  **kwargs: Any) -> AstrometrySolution:
        """Verify and refine an existing candidate WCS against reference stars.

        Parameters
        ----------
        image_xy
            Detected star coordinates in 0-based image pixel coordinates.
        image_shape
            Detector dimensions ``(ny, nx)`` in pixels.
        wcs
            Candidate WCS to verify and refine.
        **kwargs
            Field-specific verification options.

        Returns
        -------
        AstrometrySolution
            Verified and refined WCS solution.
        """


class BaseMatcher(ABC):
    """Abstract base interface for 2D-to-2D point-source image registration."""

    @abstractmethod
    def match(self, src_xy: ArrayLike, dst_xy: ArrayLike, **kwargs: Any) -> RegistrationResult:
        """Estimate the 2D transformation aligning ``src_xy`` onto ``dst_xy``.

        Parameters
        ----------
        src_xy
            Source point coordinates.
        dst_xy
            Destination point coordinates.
        **kwargs
            Matcher-specific keyword options.

        Returns
        -------
        RegistrationResult
            Fitted 2D transform and matched inlier statistics.
        """

    @staticmethod
    def _build_result(src: NDArray[np.float64], dst: NDArray[np.float64], src_idx: NDArray[np.int32],
                      dst_idx: NDArray[np.int32], *, transform_type: str, allow_reflection: bool,
                      method: str) -> RegistrationResult:
        """Fit final transform on matched inliers and compute residual statistics.

        Parameters
        ----------
        src, dst
            Source and destination point arrays.
        src_idx, dst_idx
            Matched inlier index arrays.
        transform_type
            Target transform family (``"translation"``, ``"similarity"``, ``"affine"``).
        allow_reflection
            Whether improper (reflected) similarity fits are allowed.
        method
            Algorithm identifier recorded on the returned result.

        Returns
        -------
        RegistrationResult
            Refined transform and Euclidean residual summary.
        """
        final_tf = fit_transform(src[src_idx], dst[dst_idx], transform_type, allow_reflection)
        res_vec = np.linalg.norm(final_tf.apply(src[src_idx]) - dst[dst_idx], axis=1)
        return RegistrationResult(transform=final_tf, matched_src_idx=src_idx, matched_dst_idx=dst_idx,
                                  residuals_px=res_vec, rms_px=float(np.sqrt(np.mean(res_vec**2))),
                                  n_matched=len(src_idx), method=method)
