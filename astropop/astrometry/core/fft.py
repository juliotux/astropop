"""Point-density 2D FFT cross-correlation helpers for translation estimation."""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import gaussian_filter

from .profiling import measured


def quadratic_peak(previous: float, current: float, following: float) -> float:
    """Estimate sub-bin parabolic offset around a discrete 1D correlation peak.

    Parameters
    ----------
    previous, current, following
        Sample values at indices ``k - 1``, ``k``, and ``k + 1``.

    Returns
    -------
    float
        Fractional offset in ``[-0.5, 0.5]`` for a local maximum, or ``0.0``
        when the quadratic curvature denominator is nearly flat.
    """
    denominator = 2.0 * (previous - 2.0 * current + following)
    if abs(denominator) <= 1e-12:
        return 0.0
    return float((previous - following) / denominator)


def raster_geometry(src: NDArray[np.float64], dst: NDArray[np.float64], bin_size: float,
                    max_bins: int) -> tuple[NDArray[np.float64], NDArray[np.int_], float]:
    """Compute bounded raster origin, grid dimensions, and spacing for two clouds.

    Automatically coarsens ``bin_size`` when the combined point-cloud span
    would exceed ``max_bins``, preventing excessive FFT memory allocations
    while keeping all points inside the unclipped grid.

    Parameters
    ----------
    src, dst
        Source and destination 2D coordinate arrays.
    bin_size
        Requested pixel spacing per histogram bin.
    max_bins
        Maximum grid dimension allowed along either axis before coarsening.

    Returns
    -------
    origin : ndarray of float64, shape (2,)
        Lower-left world coordinate corresponding to bin ``(0, 0)``.
    shape : ndarray of int, shape (2,)
        Grid size ``(nx, ny)`` including padding margins.
    step : float
        Effective bin width in world pixels (``>= bin_size``).
    """
    minimum = np.minimum(src.min(axis=0), dst.min(axis=0))
    maximum = np.maximum(src.max(axis=0), dst.max(axis=0))
    span = float(np.max(maximum - minimum))

    # Reserve 10 margin bins (4 low, 6 high) so boundary points and Gaussian
    # smoothing tails remain strictly inside the grid.
    step = max(float(bin_size), span / (max_bins - 10))
    origin = minimum - 4.0 * step
    shape = np.maximum(32, np.ceil((maximum - minimum) / step).astype(int) + 10)
    return origin, shape, step


@measured('fft.translation')
def fft_translation(src: ArrayLike, dst: ArrayLike, bin_size: float, *, max_bins: int = 2048, smooth_sigma: float = 1.5,
                    highpass: bool = False, fast_padding: bool = False) -> tuple[float, float]:
    """Estimate the 2D shift mapping ``src`` onto ``dst`` via FFT cross-correlation.

    Parameters
    ----------
    src, dst
        Source and destination point sets.
    bin_size
        Target spatial bin size (pixels) before bounded-grid coarsening.
    max_bins
        Maximum histogram bins along either axis prior to zero-padding.
    smooth_sigma
        Gaussian PSF smoothing width in bin units applied to point rasters.
    highpass
        If ``True``, subtract a broader 6-bin Gaussian background (Difference of
        Gaussians) to suppress large-scale density gradients.

    fast_padding
        Extend the zero padding to FFT-friendly lengths. Recheck near ties
        on the original grid to preserve the first-maximum convention.

    Returns
    -------
    dx, dy : float
        Sub-bin translation vector aligning ``src + [dx, dy]`` onto ``dst``.
    """
    src_arr = np.asarray(src, dtype=np.float64)
    dst_arr = np.asarray(dst, dtype=np.float64)
    origin, shape, step = raster_geometry(src_arr, dst_arr, bin_size, max_bins)
    nx = int(shape[0])
    ny = int(shape[1])

    def _rasterize(points_2d: NDArray[np.float64]) -> NDArray[np.float64]:
        grid = np.zeros((ny, nx), dtype=np.float64)
        cells = np.rint((points_2d - origin) / step).astype(int)
        np.add.at(grid, (cells[:, 1], cells[:, 0]), 1.0)
        smooth = gaussian_filter(grid, smooth_sigma) if smooth_sigma > 0 else grid
        if highpass:
            return smooth - gaussian_filter(grid, 6.0)
        return smooth

    # Double the FFT domain `(2*ny, 2*nx)` to perform linear (non-circular)
    # cross-correlation without wrap-around aliasing across opposite edges.
    shape_fft = (2 * ny, 2 * nx)
    if fast_padding:
        shape_fft = tuple(next_fast_len(n, real=True) for n in shape_fft)
    # SciPy dispatches FFTs at runtime. These inputs use its NumPy backend.
    fft_dst = cast(np.ndarray, rfft2(_rasterize(dst_arr), s=shape_fft))
    fft_src = cast(np.ndarray, rfft2(_rasterize(src_arr), s=shape_fft))
    # Each transform is local to this call. Use its own storage for the
    # conjugate and product and release the second spectrum before inversion.
    np.conjugate(fft_src, out=fft_src)
    np.multiply(fft_dst, fft_src, out=fft_dst)
    del fft_src
    corr = cast(np.ndarray, irfft2(fft_dst, s=shape_fft, overwrite_x=True))
    del fft_dst

    iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
    py, px = shape_fft
    if fast_padding and shape_fft != (2 * ny, 2 * nx):
        peak = corr[iy, ix]
        corr[iy, ix] = -np.inf
        runner_up = corr.max()
        corr[iy, ix] = peak
        if np.isclose(peak, runner_up, rtol=1e-12, atol=1e-14):
            del corr
            return fft_translation(src_arr, dst_arr, bin_size, max_bins=max_bins, smooth_sigma=smooth_sigma,
                                   highpass=highpass)

    # Fold upper-half lags back to negative offsets matching zero-padded layout.
    lag_y = iy if iy < ny else iy - py
    lag_x = ix if ix < nx else ix - px

    dy = lag_y + quadratic_peak(float(corr[(iy - 1) % py, ix]), float(corr[iy, ix]), float(corr[(iy + 1) % py, ix]))
    dx = lag_x + quadratic_peak(float(corr[iy, (ix - 1) % px]), float(corr[iy, ix]), float(corr[iy, (ix + 1) % px]))
    return float(dx * step), float(dy * step)
