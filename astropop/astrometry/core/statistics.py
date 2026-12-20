"""Robust scale estimators used by matching, WCS fitting, and photometry."""

from __future__ import annotations

import numpy as np
from astropy.stats import mad_std
from numpy.typing import ArrayLike

from .profiling import measured


def radial_clip_scale(residuals: ArrayLike, floor: float) -> float:
    """Compute a conservative robust scale for nonnegative radial residuals.

    Parameters
    ----------
    residuals
        Nonnegative radial residual distances (for example in pixels or degrees).
    floor
        Minimum allowed scale value to prevent divide-by-zero or over-clipping
        when residuals are noiseless or quantized.

    Returns
    -------
    float
        Maximum of the Gaussian-equivalent MAD (around the median), the
        zero-centered radial median scaled by ``1.4826``, and ``floor``.
    """
    values = np.asarray(residuals, dtype=float)
    # Use both median-centered MAD and zero-centered median scale because radial
    # distributions are one-sided (skewed positive); a small clean core with a
    # tight cluster near zero can otherwise yield a near-zero MAD.
    centered_scale = float(mad_std(values))
    radial_scale = float(np.median(values)) * 1.4826
    return max(centered_scale, radial_scale, floor)


@measured('stack.masked_median')
def masked_median_axis0(data: ArrayLike, mask: ArrayLike) -> np.ndarray:
    """Median of a float64 stack over axis zero, filling empty pixels with zero.

    Use a sorted float buffer and valid counts instead of sorting MaskedArray
    data and masks together. The reduction driver supplies bounded image tiles.
    Unmasked nonfinite values retain NumPy's existing MaskedArray behavior via
    a fallback; they must not be silently treated as rejected observations.
    """
    data = np.asarray(data, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if data.ndim < 2 or not len(data) or data.shape != mask.shape:
        raise ValueError('data and mask must have the same nonempty stack shape')
    if np.any(~np.isfinite(data) & ~mask):
        return np.ma.median(np.ma.array(data, mask=mask), axis=0).filled(0.0)
    work = np.array(data, copy=True, order='C')
    np.copyto(work, np.inf, where=mask)
    work.sort(axis=0)
    count = np.count_nonzero(~mask, axis=0)
    lower = np.take_along_axis(work, np.maximum((count - 1) // 2, 0)[None], axis=0)[0]
    upper = np.take_along_axis(work, (count // 2)[None], axis=0)[0]
    even = (count > 0) & (count % 2 == 0)
    lower[even] = (lower[even] + upper[even]) * 0.5
    lower[count == 0] = 0.0
    return lower
