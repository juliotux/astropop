# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Measure small offsets from source counts."""

from __future__ import annotations

import numpy.typing as _npt

from .sources import _SourceRegister
from .transforms import Family as _Family


class SourceMatchingRegister(_SourceRegister):
    """Measure a translation from the centroids of common stars.

    Use this for consecutive exposures with a small drift and fixed
    rotation and scale. Correlate star count maps to estimate the offset,
    then pair nearby centroids uniquely and measure their displacement.
    Each selected star contributes one vote regardless of brightness.

    Parameters
    ----------
    max_control_points
        Use at most this many bright sources per image (default 50).
        At least three common stars are required.
    detection_threshold
        Detection threshold in units of the background RMS (default 5).
        A sequence retries failed fits in the given order.
    detection_function
        ``'segfind'`` detects segments (default), ``'daofind'`` uses a supplied
        ``fwhm``, and ``'starfind'`` estimates it. Custom detectors follow the
        same calling convention as `AsterismRegister`.
    window
        Optional ``(rows, columns)`` slices for background estimation and
        detection. The shift applies to the full moving image.
    transform
        ``'translation'`` fits an offset, ``'euclidean'`` adds rotation,
        ``'similarity'`` also fits uniform scale, ``'affine'`` allows shear
        and ``'polynomial'`` fits spatially varying offsets.
        ``'auto'`` compares these models on held-out stars. By default
        use the motion described above.
    order
        Total degree for ``'polynomial'`` (2, 3 or 4, default 2).
    distortion
        Shared detector SIP calibration or WCS containing it. Match
        corrected positions and return a map in original pixels.
    **detection_kwargs
        Additional arguments for the detector.

    Examples
    --------
    >>> from astropop.image.register import SourceMatchingRegister
    >>> register = SourceMatchingRegister(detection_threshold=6)
    """

    _name = 'source-matching'

    _default_family: _Family = 'translation'

    def _pairs(self, reference: _npt.NDArray, moving: _npt.NDArray,
               minimum: int) -> tuple[_npt.NDArray, _npt.NDArray]:
        from ...astrometry.matchers import PairHistogramMatcher

        matcher = PairHistogramMatcher(transform_type='translation', min_matches=minimum)
        result = matcher.match(reference, moving)
        return result.matched_src_idx, result.matched_dst_idx
