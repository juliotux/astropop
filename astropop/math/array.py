# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Small module for simple matrix works. Possible deprecated in future."""

from __future__ import annotations

from math import floor

import numpy as np
import numpy.typing as _npt

from .._typing import ImageLike as _ImageLike

__all__ = ['xy2r', 'iraf_indices', 'trim_array', 'all_equal']


def xy2r(x: _npt.ArrayLike, y: _npt.ArrayLike, data: _npt.ArrayLike, xc: float,
         yc: float) -> tuple[_npt.NDArray, _npt.NDArray]:
    """Convert ``(x, y)`` coordinates to radial distances from ``(xc, yc)``.

    Parameters
    ----------
    x, y
        Pixel coordinate arrays matching ``data``.
    data
        Pixel values associated with ``(x, y)``.
    xc, yc
        Reference center coordinates in the same coordinate convention as
        ``x`` and ``y``.

    Returns
    -------
    r
        Flattened 1D array of Euclidean radial distances from ``(xc, yc)``.
    values
        Flattened 1D array of ``data`` values in matching element order.

    Examples
    --------
    >>> import numpy as np
    >>> from astropop.math.array import xy2r
    >>> radius, values = xy2r(np.array([0, 3]), np.array([0, 4]),
    ...                      np.array([10, 20]), xc=0, yc=0)
    >>> print(radius.tolist(), values.tolist())
    [0.0, 5.0] [10, 20]
    """
    r = np.hypot(np.asarray(x) - xc, np.asarray(y) - yc)
    return np.ravel(r), np.ravel(data)


def trim_array(data: _ImageLike, box_size: int | float, position: tuple[float, float],
               indices: tuple[_npt.NDArray, _npt.NDArray] | _npt.NDArray | None = None,
               origin: int = 0) -> tuple[_npt.NDArray, float, float] | tuple[_npt.NDArray, _npt.NDArray, _npt.NDArray]:
    """Trim a 2D NumPy array around a ``(x, y)`` position.

    Parameters
    ----------
    data
        2D array to slice.
    box_size
        Cutout size in pixels; half-width ``box_size / 2`` is applied on each
        side of ``position`` and clipped to the array bounds.
    position
        Center ``(x, y)`` coordinate.
    indices
        Optional ``(y_indices, x_indices)`` index grid (such as
        ``np.indices(data.shape)``). When provided, the sliced ``x`` and ``y``
        index arrays are returned instead of the shifted center coordinates.
    origin
        Coordinate offset added to ``position`` before slicing (for example,
        ``-1`` to convert 1-based coordinates to 0-based). Default is 0.

    Returns
    -------
    cutout
        2D cutout sliced from ``data``.
    x_out, y_out
        Center coordinates shifted to the cutout origin when ``indices`` is
        `None`, or sliced ``x`` and ``y`` index arrays when ``indices`` is
        supplied.

    Examples
    --------
    >>> import numpy as np
    >>> from astropop.math.array import trim_array
    >>> image = np.arange(25).reshape(5, 5)
    >>> cutout, cx, cy = trim_array(image, box_size=2, position=(2, 2))

    >>> # The center is relative to the cutout; upper bounds are inclusive.
    >>> print(cutout.shape, (cx, cy), int(cutout[cy, cx]))
    (3, 3) (1, 1) 12
    """
    data = np.asarray(data)
    x, y = position
    # Correct for 1-based indexing
    x += origin
    y += origin

    dx = dy = float(box_size) / 2

    x_min = min(max(floor(x - dx), 0), data.shape[1])
    x_max = max(0, min(floor(x + dx) + 1, data.shape[1]))
    y_min = min(max(floor(y - dy), 0), data.shape[0])
    y_max = max(0, min(floor(y + dy) + 1, data.shape[0]))

    d = data[y_min:y_max, x_min:x_max]

    if indices is None:
        return d, x - x_min, y - y_min

    xi = indices[1][y_min:y_max, x_min:x_max]
    yi = indices[0][y_min:y_max, x_min:x_max]
    return d, xi, yi


def all_equal(data: _npt.NDArray) -> np.bool_:
    """Check if all elements of a non-empty array are equal to its first
    element.

    Parameters
    ----------
    data
        Non-empty NumPy array to inspect.

    Returns
    -------
    equal
        `True` if every element equals ``data.ravel()[0]``, `False` otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> from astropop.math.array import all_equal
    >>> print(bool(all_equal(np.array([[2, 2], [2, 2]]))))
    True
    >>> print(bool(all_equal(np.array([2, 3]))))
    False
    """
    return np.all(data == data.flat[0])


def iraf_indices(data: _ImageLike) -> tuple[_npt.NDArray[np.int_], _npt.NDArray[np.int_]]:
    """Create zero-based ``(x, y)`` pixel-center index arrays for ``data``.

    Parameters
    ----------
    data
        2D array whose shape defines the output coordinate grids.

    Returns
    -------
    x, y
        Integer column (``x``) and row (``y``) index arrays matching
        ``data.shape``, with ``(0, 0)`` at the center of ``data[0, 0]``.
        This pixel appears at the bottom left when displayed with
        ``origin='lower'`` and at the top left with ``origin='upper'``.

    Examples
    --------
    >>> import numpy as np
    >>> from astropop.math.array import iraf_indices
    >>> x, y = iraf_indices(np.zeros((2, 3)))

    >>> # x follows columns and y follows rows, with zero-based pixel centers.
    >>> print(x.tolist(), y.tolist())
    [[0, 1, 2], [0, 1, 2]] [[0, 0, 0], [1, 1, 1]]
    """
    y, x = np.indices(np.shape(data))
    # Integer NumPy indices already locate pixel centers; no half-pixel shift.
    return np.asarray(x), np.asarray(y)
