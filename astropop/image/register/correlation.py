# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Pixel correlation surfaces in reference-to-moving displacement order."""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.fft import irfft2, rfft2
from numpy.typing import NDArray
from scipy.fft import next_fast_len

from ..._typing import ImageLike


def prepare(image: ImageLike, mask: ImageLike | None, stretch: float | None) -> tuple[NDArray, NDArray]:
    """Subtract a robust sky and exclude invalid data before any FFT."""
    pixels = np.asarray(image, dtype=float)
    valid = np.isfinite(pixels)
    if mask is not None:
        valid &= ~np.asarray(mask, dtype=bool)
    if valid.sum() < 3:
        raise ValueError('Insufficient valid pixels for correlation.')
    signal = np.where(valid, pixels - np.median(pixels[valid]), 0.)
    if stretch is not None:
        signal = np.arcsinh(signal / stretch)
    return signal, valid


def _normalized(ref: NDArray, mov: NDArray, a: NDArray, b: NDArray, y: NDArray, x: NDArray,
                overlap: float) -> NDArray:
    """Compute masked Pearson correlation from six overlap sums (Padfield)."""
    # Zero-pad just enough to prevent wraparound at the requested lags.
    shape = cast(tuple[int, int], (next_fast_len(len(a) + int(abs(y).max())),
                                   next_fast_len(a.shape[1] + int(abs(x).max()))))

    def corr(left: NDArray, right: NDArray) -> NDArray:
        values = irfft2(left.conj() * right, shape, axes=(0, 1))
        return values[np.ix_(y, x)]

    def fft(data: NDArray) -> NDArray:
        return rfft2(data, shape, axes=(0, 1))

    fa = fft(a)
    fb = fa if np.array_equal(a, b) else fft(b)
    fr, fm = fft(ref), fft(mov)
    n = np.rint(corr(fa, fb))
    valid = n >= max(3, overlap * min(a.sum(), b.sum()))
    n[~valid] = 1
    sr, sm = corr(fr, fb), corr(fa, fm)
    covariance = corr(fr, fm)
    del fr, fm
    covariance -= sr * sm / n
    var_r = corr(fft(ref**2), fb)
    var_r -= sr**2 / n
    del sr, fb
    var_m = corr(fa, fft(mov**2))
    var_m -= sm**2 / n
    del sm, fa
    # Constant patches have undefined correlation, including tiny positive
    # variances left by FFT roundoff on blank sky.
    valid &= (var_r > 1e-12 * var_r.max()) & (var_m > 1e-12 * var_m.max())
    # Reuse the count and covariance buffers for full-detector searches.
    np.multiply(var_r, var_m, out=n)
    np.sqrt(n, where=valid, out=n)
    np.divide(covariance, n, where=valid, out=covariance)
    covariance[~valid] = -np.inf
    return covariance


def _lags(n: int, center: float, limit: float | None) -> NDArray:
    """Include one extra neighbor for the quadratic peak fit."""
    if limit is None:
        return np.arange(1 - n, n)
    lo, hi = int(np.floor(center - limit)), int(np.ceil(center + limit))
    return np.arange(max(1 - n, lo - 1), min(n, hi + 2))


def _peak_offset(previous: float, peak: float, following: float) -> float:
    """Position of a parabola maximum relative to its central sample."""
    if not np.isfinite([previous, following]).all() or previous + following >= 2 * peak:
        return 0.
    return float(np.clip(0.5 * (previous - following) / (previous + following - 2 * peak), -0.5, 0.5))


def _peak(scores: NDArray, x: NDArray, y: NDArray, initial: NDArray, limit: float | None,
          factor: int) -> tuple[NDArray, float]:
    """Find an admissible peak, optionally refining its two coordinates."""
    valid = np.isfinite(scores)
    if limit is not None:
        valid &= (x[None, :] - initial[0])**2 + (y[:, None] - initial[1])**2 <= limit**2
    if not valid.any():
        # A subpixel prior can contain no integer lag. Start at the
        # nearest grid point and accept only an in-bounds refinement.
        if factor == 1 or limit is None:
            raise RuntimeError('No valid correlation peak in the search region.')
        nearest = np.argmin(abs(y - initial[1])), np.argmin(abs(x - initial[0]))
        if not np.isfinite(scores[nearest]):
            raise RuntimeError('No valid correlation peak in the search region.')
        valid[nearest] = True
    i, j = np.unravel_index(np.where(valid, scores, -np.inf).argmax(), scores.shape)
    peak = scores[i, j]
    if peak <= 0:
        raise RuntimeError('No positive correlation peak.')
    shift = np.array([x[j], y[i]], dtype=float)
    if factor > 1:
        dx = _peak_offset(scores[i, j-1], peak, scores[i, j+1]) if 0 < j < len(x)-1 else 0.
        dy = _peak_offset(scores[i-1, j], peak, scores[i+1, j]) if 0 < i < len(y)-1 else 0.
        refined = shift + np.round(np.array([dx, dy]) * factor) / factor
        if limit is None or np.linalg.norm(refined - initial) <= limit:
            shift = refined
    if limit is not None and np.linalg.norm(shift - initial) > limit:
        raise RuntimeError('No valid correlation peak in the search region.')
    # Exclude the main peak's immediate neighborhood.
    valid[max(0, i-2):i+3, max(0, j-2):j+3] = False
    second = np.max(scores, where=valid, initial=0.)
    return shift, float(second / peak)


def correlate(ref: NDArray, mov: NDArray, a: NDArray, b: NDArray, initial: NDArray, limit: float | None,
              overlap: float, factor: int) -> tuple[NDArray, float]:
    """Search the full masked surface or a disk around a predicted offset."""
    if ref.shape != mov.shape or ref.ndim != 2:
        raise ValueError('Correlation requires matching 2D images.')
    if not 0 <= overlap <= 1 or factor < 1:
        raise ValueError('Use overlap_ratio between 0 and 1 and upsample_factor >= 1.')
    y = _lags(ref.shape[0], initial[1], limit)
    x = _lags(ref.shape[1], initial[0], limit)
    if not x.size or not y.size:
        raise RuntimeError('Search region outside the image overlap.')
    scores = _normalized(ref, mov, a, b, y, x, overlap)
    return _peak(scores, x, y, initial, limit, factor)


def ambiguity(ref: NDArray, mov: NDArray, shift: NDArray) -> float | None:
    """Compare circular FFT peaks for the standard unmasked estimator."""
    spectrum = rfft2(ref).conj() * rfft2(mov)
    spectrum[0, 0] = 0
    scores = irfft2(spectrum, ref.shape, axes=(0, 1))
    j, i = np.rint(shift).astype(int) % np.array(ref.shape[::-1])
    peak = scores[i, j]
    if peak <= 0:
        return None
    indices = np.arange(-2, 3)
    scores[np.ix_((i + indices) % len(ref), (j + indices) % ref.shape[1])] = 0
    return float(scores.max() / peak)
