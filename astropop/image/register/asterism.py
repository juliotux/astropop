# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Match geometric asterisms with QuadHash."""

from __future__ import annotations

import numpy.typing as _npt

from .sources import _SourceRegister


class AsterismRegister(_SourceRegister):
    """Fit translation, rotation and uniform scale with QuadHash.

    Match geometric patterns of four stars using
    ``astropop.astrometry.matchers.QuadHashMatcher``. With fewer than six
    control points in either image, use three-star patterns. The final
    similarity fit uses the common stars in the two images.

    Parameters
    ----------
    max_control_points
        Use at most this many bright sources per image (default 50,
        minimum 3).
    detection_threshold
        Detection threshold in units of the background RMS (default 5).
        A sequence retries failed fits in the given order.
    detection_function
        ``'segfind'`` detects segments (default), ``'daofind'`` finds stellar
        peaks with a supplied ``fwhm``, and ``'starfind'`` estimates the FWHM
        first. A callable receives image, threshold, background and noise
        and must return columns ``x``, ``y`` and ``flux``.
    window
        Optional ``(rows, columns)`` slices for background estimation and
        detection. The transform applies to the full moving image.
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
    >>> from astropop.image.register import AsterismRegister

    >>> # Limit the patterns to the brightest stars in each exposure.
    >>> register = AsterismRegister(max_control_points=20, detection_threshold=5)
    >>> print(type(register).__name__)
    AsterismRegister
    """

    _name = 'asterism-matching'

    def _pairs(self, reference: _npt.NDArray, moving: _npt.NDArray,
               minimum: int) -> tuple[_npt.NDArray, _npt.NDArray]:
        from ...astrometry.matchers import QuadHashMatcher

        vertices = 4 if min(len(reference), len(moving)) >= 6 else 3
        radius = 4.0 if self._family in ('affine', 'polynomial', 'auto') else 1.0
        matcher = QuadHashMatcher(max_control_points=self._max_cntl_pts, dimquads=vertices,
                                  min_matches=max(vertices, minimum), pixel_tol=radius)
        result = matcher.match(reference, moving)
        return result.matched_src_idx, result.matched_dst_idx
