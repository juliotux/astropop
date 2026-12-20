"""Fast FFT cross-correlation matcher for translational and small-angle shifts."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..core.fft import fft_translation, raster_geometry
from ..core.geometry import validate_transform_type
from ..core.kdtree import RadiusKDTree
from ..core.matching import unique_nearest
from ..core.types import BaseMatcher, RegistrationResult
from ..core.validation import integer, points, positive_scalar

__all__ = ['PairHistogramMatcher']


class PairHistogramMatcher(BaseMatcher):
    """2D FFT point-density cross-correlation matcher for pre-alignment.

    Parameters
    ----------
    bin_size
        Histogram grid spacing in pixels before any safety downscaling.
    smooth_sigma
        Gaussian smoothing sigma (in bins) applied to both histograms to
        broaden narrow point spikes before FFT correlation.
    pixel_tol
        Base nearest-neighbor matching tolerance in pixels.
    min_matches
        Minimum unique matched pairs required to accept a solution.
    transform_type
        ``translation`` fits an offset, ``similarity`` also fits a rotation
        and uniform scale, and ``affine`` allows shear.
        Final geometric model fitted to the consensus pairs.
    allow_reflection
        Whether similarity/rigid fitting permits mirror flips.

    Attributes
    ----------
    bin_size : float
        Requested histogram pixel resolution.
    smooth_sigma : float
        Gaussian smoothing width in histogram bins.
    pixel_tol : float
        Minimum spatial matching threshold in pixels.
    min_matches : int
        Minimum consensus match count (>= 3).
    transform_type : str
        Validated output transform parameterization.
    allow_reflection : bool
        Flag allowing improper (flipped) transforms in final refinement.
    """

    def __init__(self, *, bin_size: float = 2.0, smooth_sigma: float = 1.5, pixel_tol: float = 4.0,
                 min_matches: int = 3, transform_type: str = 'similarity', allow_reflection: bool = False) -> None:
        self.bin_size = positive_scalar(bin_size, 'bin_size')
        self.smooth_sigma = positive_scalar(smooth_sigma, 'smooth_sigma', allow_zero=True)
        self.pixel_tol = positive_scalar(pixel_tol, 'pixel_tol')
        self.min_matches = integer(min_matches, 'min_matches', minimum=3)
        self.transform_type = validate_transform_type(transform_type)
        self.allow_reflection = bool(allow_reflection)

    def match(self, src_xy: ArrayLike, dst_xy: ArrayLike) -> RegistrationResult:
        """Estimate shift and refined transform aligning ``src_xy`` onto ``dst_xy``.

        Parameters
        ----------
        src_xy, dst_xy
            Source and destination ``(N, 2)`` pixel coordinate arrays.

        Returns
        -------
        RegistrationResult
            Fitted 2D transform and mutually unique consensus pair indices.

        Raises
        ------
        ValueError
            If fewer than ``min_matches`` points are provided.
        RuntimeError
            If fewer than ``min_matches`` unique pairs fall within tolerance
            after applying the FFT shift.
        """
        src = points(src_xy, 'src_xy')
        dst = points(dst_xy, 'dst_xy')
        if len(src) < self.min_matches or len(dst) < self.min_matches:
            raise ValueError('Not enough points for PairHistogramMatcher.')

        dx, dy = fft_translation(src, dst, self.bin_size, smooth_sigma=self.smooth_sigma)
        _, _, effective_bin = raster_geometry(src, dst, self.bin_size, 2048)

        # Widen the matching radius to cover coarse raster quantization and
        # any small residual rotation across the field edge.
        match_radius = max(self.pixel_tol, 2.5 * effective_bin)
        shifted_src = src + np.array([dx, dy])
        matched_src, matched_dst, _ = unique_nearest(shifted_src, RadiusKDTree(dst), match_radius)
        if len(matched_src) < self.min_matches:
            raise RuntimeError(f'PairHistogramMatcher unique matches {len(matched_src)} '
                               f'< {self.min_matches}.')

        return self._build_result(src, dst, matched_src, matched_dst, transform_type=self.transform_type,
                                  allow_reflection=self.allow_reflection, method='fft')
