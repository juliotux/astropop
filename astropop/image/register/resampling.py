# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Project moving detector pixels onto a reference grid, one tile at a time."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from ..._typing import ImageLike
from .transforms import PixelMap, Transform


Interpolation = Literal['nearest', 'bilinear', 'cubic', 'lanczos3', 'adaptive', 'overlap']
_Weights = Iterator[tuple[NDArray, NDArray, NDArray]]
_TILE = 32768


@dataclass
class _Planes:
    """Detector samples and optional quality planes."""

    data: NDArray
    mask: NDArray
    uncertainty: NDArray | None
    flags: NDArray | None


@dataclass
class Projection(_Planes):
    """Resampled planes and a separate record of missing detector coverage."""

    outside: NDArray


def validate(interpolation: Interpolation, conserve_flux: bool) -> None:
    """Reject invalid options even for the reference or a skipped exposure."""
    if interpolation not in get_args(Interpolation):
        raise ValueError(f'Unknown interpolation {interpolation!r}. Choose from {get_args(Interpolation)}.')
    if not isinstance(conserve_flux, (bool, np.bool_)):
        raise TypeError('conserve_flux must be a boolean.')


def _kernel(distance: NDArray, method: Interpolation) -> NDArray:
    """Evaluate the one-dimensional kernel inside its support."""
    x = np.abs(distance)
    if method == 'bilinear':
        return 1 - x
    if method == 'lanczos3':
        return np.where(x == np.round(x), x == 0, np.sinc(x) * np.sinc(x / 3))
    # Keys (1981), cubic convolution with a = -1/2. Retain negative
    # lobes, since clipping them artificially adds counts to sharp peaks.
    return np.where(x <= 1, 1 + x*x * (1.5*x - 2.5), -0.5 * (x - 1) * (x - 2)**2)


def _axis(x: NDArray, method: Interpolation) -> list[tuple[NDArray, NDArray]]:
    """Return candidate indices and weights along a detector axis."""
    if method == 'nearest':
        return [(np.floor(x + 0.5).astype(int), np.ones_like(x))]
    radius = {'bilinear': 1, 'cubic': 2, 'lanczos3': 3}[method]
    ix = np.floor(x).astype(int)
    return [(ix + i, _kernel(x - ix - i, method)) for i in range(1 - radius, radius + 1)]


def _separable(x: NDArray, y: NDArray, method: Interpolation) -> _Weights:
    """Yield each detector sample once, with its full 2D weight."""
    columns = _axis(x, method)
    for iy, wy in _axis(y, method):
        for ix, wx in columns:
            yield ix, iy, wx * wy


def _shift_matrix(n: int, delta: float, method: Interpolation) -> csr_matrix:
    """Each row maps one output index to a handful of input indices."""
    samples = _axis(np.arange(n) + delta, method)
    columns, weights = (np.stack(values) for values in zip(*samples))
    rows = np.broadcast_to(np.arange(n), columns.shape)
    use = (columns >= 0) & (columns < n) & (weights != 0)
    return csr_matrix((weights[use], (rows[use], columns[use])), shape=(n, n))


def _translate(source: _Planes, result: Projection, offset: NDArray, method: Interpolation,
               conserve_flux: bool, fill: float) -> None:
    """Reuse one separable kernel across all rows and columns of a shift."""
    # For translation, square footprints have bilinear overlap fractions.
    kernel = 'bilinear' if method == 'overlap' else method
    height, width = source.data.shape
    dx, dy = offset
    wx = _shift_matrix(width, dx, kernel)
    wy = _shift_matrix(height, dy, kernel)
    x, y = np.arange(width) + dx, np.arange(height) + dy
    ix, iy = np.floor(x + 0.5).astype(int), np.floor(y + 0.5).astype(int)
    if method == 'overlap':
        result.outside[:] = ((y < 0) | (y > height - 1))[:, None] | (x < 0) | (x > width - 1)
    else:
        result.outside[:] = ((iy < 0) | (iy >= height))[:, None] | (ix < 0) | (ix >= width)
    nearest = np.ix_(iy.clip(0, height - 1), ix.clip(0, width - 1))
    if result.flags is not None and source.flags is not None:
        result.flags[:] = np.where(result.outside, 0, source.flags[nearest])

    # Restrict the temporary matrix products to short horizontal strips.
    step = max(1, _TILE // width)
    for start in range(0, height, step):
        rows = slice(start, start + step)
        strip = wy[rows]
        if not strip.nnz:
            result.data[rows] = fill
            result.mask[rows] = True
            if result.uncertainty is not None:
                result.uncertainty[rows] = np.nan
            continue
        block = slice(strip.indices.min(), strip.indices.max() + 1)
        strip = strip[:, block]
        valid = ~source.mask[block]
        norm = (wx @ (strip @ valid).T).T
        total = (wx @ (strip @ np.where(valid, source.data[block], 0.)).T).T
        variance = None
        if source.uncertainty is not None:
            errors = np.where(valid, source.uncertainty[block], 0.).astype(float)
            variance = (wx.power(2) @ (strip.power(2) @ (errors**2)).T).T
        bad = source.mask[nearest[0][rows], nearest[1]]
        _store(result, rows, total, norm, variance, np.ones_like(total), bad, method, conserve_flux, fill)


def _jacobian(model: Transform, xy: NDArray) -> NDArray:
    """Differentiate the entire reference-to-detector sampling map."""
    if not isinstance(model, PixelMap):
        return model.params[:2, :2]
    # Centered differences across one output pixel also work for composed
    # maps and for SIP, whose inverse may only be available numerically.
    dx = model(xy + [0.5, 0]) - model(xy - [0.5, 0])
    dy = model(xy + [0, 0.5]) - model(xy - [0, 0.5])
    return np.stack((dx, dy), axis=-1)


def _adaptive(x: NDArray, y: NDArray, jac: NDArray) -> _Weights:
    """Apply a Gaussian that widens along the compressed image axes."""
    # Add half-pixel Gaussian variances in the detector and reference
    # planes. Transform the latter to the detector with J C J^T.
    cov = (np.eye(2) + jac @ jac.swapaxes(-2, -1)) / 4
    a, b, c = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
    det = a*c - b*b
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    rx, ry = int(np.ceil(4 * np.sqrt(a.max()))), int(np.ceil(4 * np.sqrt(c.max())))
    for j in range(1 - ry, ry + 1):
        dy = iy + j - y
        for i in range(1 - rx, rx + 1):
            dx = ix + i - x
            distance = (c*dx*dx - 2*b*dx*dy + a*dy*dy) / det
            yield ix + i, iy + j, np.where(distance <= 16, np.exp(-0.5 * distance), 0.)


def _intersection(corners: NDArray, ix: NDArray, iy: NDArray) -> NDArray:
    """Area shared by each mapped quadrilateral and a detector pixel."""
    # Green's theorem gives area as the contour integral of x dy.
    # In pixel-local [0, 1] coordinates, clip each edge to the y interval
    # and integrate clamp(x, 0, 1) along it. This also accounts for edges
    # introduced by clipping at x=0 and x=1, without storing new vertices.
    area = np.zeros_like(ix, dtype=float)
    for index, start in enumerate(corners):
        end = corners[(index + 1) % 4]
        x, y = start.T
        dx, dy = (end - start).T
        y = y - iy + 0.5
        y0, y1 = np.clip(y, 0, 1), np.clip(y + dy, 0, 1)
        slope = np.divide(dx, dy, out=np.zeros_like(dx), where=dy != 0)
        x0 = x - ix + 0.5 + (y0 - y) * slope
        x1 = x0 + (y1 - y0) * slope
        lo, hi = np.minimum(x0, x1), np.maximum(x0, x1)
        # Average the linear ramp and the constant segment above one.
        left, right = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
        width = hi - lo
        integral = (right - left) * (right + left) / 2 + np.maximum(hi - np.maximum(lo, 1), 0)
        average = np.divide(integral, width, out=left, where=width > 0)
        area += (y1 - y0) * average
    return np.clip(np.abs(area), 0, 1)


def _overlap(corners: NDArray, shape: tuple[int, ...]) -> _Weights:
    """Visit detector squares in the bounding box of each footprint."""
    lower = np.floor(corners.min(axis=0) + 0.5).astype(int)
    upper = np.ceil(corners.max(axis=0) + 0.5).astype(int)
    lower = np.clip(lower, 0, shape[::-1])
    upper = np.clip(upper, 0, shape[::-1])
    nx, ny = (upper - lower).max(axis=0)
    for j in range(ny):
        for i in range(nx):
            ix, iy = lower[:, 0] + i, lower[:, 1] + j
            yield ix, iy, _intersection(corners, ix, iy)


def _corners(model: Transform, rows: slice, width: int, previous: NDArray | None) -> NDArray:
    """Evaluate each vertex once, including the boundary of the last tile."""
    start = rows.start if previous is None else rows.start + 1
    y, x = np.mgrid[start:rows.stop+1, :width+1]
    xy = np.column_stack((x.ravel(), y.ravel())) - 0.5
    vertices = model(xy).reshape(-1, width + 1, 2)
    if previous is not None:
        # Iterative SIP inversion may converge at a different iteration
        # for another batch of points. Reuse the same edge on both sides.
        vertices = np.concatenate((previous, vertices))
    return vertices


def _footprint(vertices: NDArray, shape: tuple[int, ...]) -> tuple[_Weights, NDArray, NDArray]:
    """Measure the areas bounded by adjacent mapped half-integer corners."""
    corners = np.stack((vertices[:-1, :-1], vertices[:-1, 1:],
                        vertices[1:, 1:], vertices[1:, :-1])).reshape(4, -1, 2)
    # The determinant of the diagonals gives twice the signed area.
    first, second = corners[2] - corners[0], corners[3] - corners[1]
    area = np.abs(first[:, 0]*second[:, 1] - first[:, 1]*second[:, 0]) / 2
    outside = np.any((corners < -0.5 - 1e-10) | (corners > np.array(shape[::-1]) - 0.5 + 1e-10), axis=(0, 2))
    return _overlap(corners, shape), area, outside


def _samples(model: Transform, xy: NDArray, mapped: NDArray, shape: tuple[int, ...],
             method: Interpolation) -> tuple[_Weights, NDArray, NDArray]:
    """Get sampling coefficients, pixel areas and detector boundaries."""
    jac = _jacobian(model, xy)
    area = np.broadcast_to(np.abs(np.linalg.det(jac)), len(xy))
    outside = np.any((mapped < -0.5) | (mapped >= np.array(shape[::-1]) - 0.5), axis=1)
    x, y = mapped.T
    if method == 'adaptive':
        return _adaptive(x, y, jac), area, outside
    return _separable(x, y, method), area, outside


def _accumulate(samples: _Weights, data: NDArray, invalid: NDArray, error: NDArray | None,
                size: int) -> tuple[NDArray, NDArray, NDArray | None]:
    """Accumulate unnormalized intensity, weight and independent variance."""
    total, norm = np.zeros(size), np.zeros(size)
    variance = None if error is None else np.zeros(size)
    height, width = data.shape
    for x, y, weight in samples:
        if not weight.any():
            continue
        use = (x >= 0) & (x < width) & (y >= 0) & (y < height) & (weight != 0)
        # Clipping makes the vector lookup safe. Outside pixels retain
        # zero weight, including those adjacent to a nonfinite sample.
        ix, iy = x.clip(0, width - 1), y.clip(0, height - 1)
        use &= ~invalid[iy, ix]
        w = np.where(use, weight, 0.)
        norm += w
        total += np.where(use, data[iy, ix], 0.) * w
        if variance is not None and error is not None:
            variance += (np.where(use, error[iy, ix], 0.) * w)**2
    return total, norm, variance


def _project_tile(source: _Planes, result: Projection, rows: slice, model: Transform,
                  method: Interpolation, conserve_flux: bool, fill: float, previous: NDArray | None) -> NDArray | None:
    """Apply one set of weights to data and errors before updating flags."""
    shape = source.data.shape
    y, x = np.divmod(np.arange(rows.start * shape[1], rows.stop * shape[1]), shape[1])
    xy = np.column_stack((x, y)).astype(float)
    mapped = model(xy)
    if method == 'overlap':
        vertices = _corners(model, rows, shape[1], previous)
        samples, area, outside = _footprint(vertices, shape)
        previous = vertices[-1:].copy()
    else:
        samples, area, outside = _samples(model, xy, mapped, shape, method)
    if not np.all(np.isfinite(area) & (area > 0)):
        raise ValueError('Invalid or degenerate pixel area in registration map.')

    ix, iy = np.floor(mapped + 0.5).astype(int).clip(0, np.array(shape[::-1]) - 1).T
    total, norm, variance = _accumulate(samples, source.data, source.mask, source.uncertainty, len(xy))
    result.outside[rows] = outside.reshape(-1, shape[1])
    _store(result, rows, total, norm, variance, area, source.mask[iy, ix], method, conserve_flux, fill)
    if result.flags is not None and source.flags is not None:
        result.flags[rows] = np.where(outside, 0, source.flags[iy, ix]).reshape(-1, shape[1])
    return previous


def _store(result: Projection, rows: slice, total: NDArray, norm: NDArray, variance: NDArray | None,
           area: NDArray, bad: NDArray, method: Interpolation, conserve_flux: bool, fill: float) -> None:
    """Normalize intensity and its standard deviation by the same factor."""
    outside = result.outside[rows].reshape(total.shape)
    # Area weights already integrate counts. Do not extrapolate missing
    # portions of a detector pixel across a boundary or a bad sample.
    empty = norm <= 1e-12
    if method == 'overlap':
        masked = outside | empty | (norm < area * (1 - 1e-9))
    else:
        empty |= outside | bad
        masked = empty
    if not (method == 'overlap' and conserve_flux):
        factor = np.divide(area if conserve_flux else 1., norm, out=np.zeros_like(total), where=~empty)
        total *= factor
        if variance is not None:
            variance *= factor**2

    result.data[rows] = np.where(empty, fill, total).reshape(result.data[rows].shape)
    result.mask[rows] = masked.reshape(result.mask[rows].shape)
    if result.uncertainty is not None and variance is not None:
        result.uncertainty[rows] = np.where(masked, np.nan, np.sqrt(variance)).reshape(result.mask[rows].shape)


def invalid_pixels(data: NDArray, mask: ImageLike | None) -> NDArray:
    """Combine nonfinite samples and explicit exclusions without broadcasting."""
    invalid = ~np.isfinite(data)
    if mask is not None:
        if np.shape(mask) != data.shape:
            raise ValueError('Mask and image shapes must agree.')
        invalid |= np.asarray(mask, dtype=bool)
    return invalid


def fill_value(data: NDArray, mask: NDArray, cval: float | Literal['median', 'mean']) -> float:
    """Use the whole valid exposure, independent of any matching window."""
    if cval not in ('mean', 'median'):
        return float(cval)
    pixels = data[~mask] if mask.any() else data
    if not pixels.size:
        return np.nan
    return float(np.mean(pixels) if cval == 'mean' else np.median(pixels))


def resample(image: ImageLike, mask: ImageLike | None, model: Transform, cval: float | Literal['median', 'mean'],
             method: Interpolation, conserve_flux: bool, uncertainty: ImageLike | None = None,
             flags: ImageLike | None = None) -> Projection:
    """Project an exposure once, without materializing a full coordinate grid."""
    data = np.asarray(image)
    invalid = invalid_pixels(data, mask)
    fill = fill_value(data, invalid, cval)
    source = _Planes(data, invalid, None if uncertainty is None else np.asarray(uncertainty),
                     None if flags is None else np.asarray(flags))
    dtype = np.float32 if data.dtype == np.float32 else np.float64
    result = Projection(np.empty(data.shape, dtype=dtype), np.empty_like(invalid),
                        None if uncertainty is None else np.empty(data.shape, dtype=dtype),
                        None if flags is None else np.empty(data.shape, dtype=np.uint8), np.empty_like(invalid))
    if method != 'adaptive' and not isinstance(model, PixelMap) and np.array_equal(model.params[:2, :2], np.eye(2)):
        _translate(source, result, model.translation, method, conserve_flux, fill)
    else:
        height, width = data.shape
        step = max(1, _TILE // width)
        previous = None
        for start in range(0, height, step):
            rows = slice(start, min(start + step, height))
            previous = _project_tile(source, result, rows, model, method, conserve_flux, fill, previous)
    return result
