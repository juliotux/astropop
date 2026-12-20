"""Input validation helpers enforcing public numerical and shape contracts.

Masked arrays are converted to ``float64`` with masked entries represented as
``NaN``. Geometry fitters reject missing values, whereas catalog matchers may
filter them while preserving row mappings. Validators never silently reshape.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def float_array(value: Any) -> NDArray[np.float64]:
    """Convert array-like inputs to ``float64``, filling masked entries with ``NaN``.

    Parameters
    ----------
    value
        Numeric sequence, ndarray, or masked array.

    Returns
    -------
    ndarray of float64
        Dense floating-point array with any masked entries filled as ``NaN``.
    """
    return np.asarray(np.ma.asarray(value, dtype=np.float64).filled(np.nan))


def points(value: ArrayLike, name: str = 'points', columns: int = 2, min_count: int = 0) -> NDArray[np.float64]:
    """Validate a finite 2D coordinate array of shape ``(N, columns)``.

    Parameters
    ----------
    value
        Input coordinate table.
    name
        Parameter label included in error messages.
    columns
        Expected coordinate dimensionality (e.g., 2 for pixels, 3 for unit vectors).
    min_count
        Minimum required row count ``N``.

    Returns
    -------
    ndarray of float64, shape (N, columns)
        C-contiguous native-endian coordinate array ready for Python or C kernels.

    Raises
    ------
    ValueError
        If the shape, minimum count, finiteness, or ``int32`` indexability check fails.
    """
    arr = float_array(value)
    if arr.ndim != 2 or arr.shape[1] != columns or len(arr) < min_count:
        raise ValueError(f'{name} must have shape (N, {columns}) with N >= {min_count}.')

    # Downstream C++ kernels and index tables store point indices as signed 32-bit ints.
    if len(arr) > np.iinfo(np.int32).max or not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} must contain finite coordinates and fit int32 indices.')
    return np.ascontiguousarray(arr)


def vector(value: ArrayLike, length: int, name: str, *, positive: bool = False,
           finite: bool = True) -> NDArray[np.float64]:
    """Validate a 1D floating-point vector of fixed length.

    Parameters
    ----------
    value
        Input vector.
    length
        Exact expected length.
    name
        Parameter label included in error messages.
    positive
        If ``True``, require every element to be strictly greater than zero.
    finite
        If ``True``, reject ``NaN`` and ``Inf`` values.

    Returns
    -------
    ndarray of float64, shape (length,)
        Validated 1D array.

    Raises
    ------
    ValueError
        If length, finiteness, or positivity checks fail.
    """
    arr = float_array(value)
    if arr.shape != (length,):
        raise ValueError(f'{name} must have shape ({length},).')
    if finite and not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} must contain finite values.')
    if positive and np.any(arr <= 0):
        raise ValueError(f'{name} must contain positive values.')
    return arr


def positive_scalar(value: Any, name: str, *, allow_zero: bool = False) -> float:
    """Validate a finite strictly positive (or nonnegative) Python float scalar.

    Parameters
    ----------
    value
        Scalar quantity to check.
    name
        Parameter label included in error messages.
    allow_zero
        If ``True``, allow ``0.0``; otherwise require strictly positive values.

    Returns
    -------
    float
        Validated scalar value.

    Raises
    ------
    ValueError
        If non-finite or outside the allowed bound.
    """
    val = float(value)
    is_invalid = not np.isfinite(val) or (val < 0 if allow_zero else val <= 0)
    if is_invalid:
        qualifier = 'nonnegative' if allow_zero else 'positive'
        raise ValueError(f'{name} must be a {qualifier} finite scalar.')
    return val


def integer(value: Any, name: str, *, minimum: int = 0) -> int:
    """Validate an integral scalar satisfying ``value >= minimum``.

    Parameters
    ----------
    value
        Integral value (accepts integer-valued NumPy scalars, rejects booleans/NaN).
    name
        Parameter label included in error messages.
    minimum
        Minimum allowed integer value.

    Returns
    -------
    int
        Validated Python ``int``.

    Raises
    ------
    ValueError
        If non-scalar, non-integral, or below ``minimum``.
    """
    if (not np.isscalar(value) or isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or int(value) != value
            or value < minimum):
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    return int(value)


def image_shape(value: Any) -> tuple[int, int]:
    """Validate a 2D image shape ``(ny, nx)`` with positive dimensions.

    Parameters
    ----------
    value
        Two-element sequence ``(height, width)``.

    Returns
    -------
    tuple of (int, int)
        Validated positive integer dimensions ``(ny, nx)``.

    Raises
    ------
    ValueError
        If not length 2 or any axis is non-integral or non-positive.
    """
    if len(value) != 2 or any(int(v) != v or v <= 0 for v in value):
        raise ValueError('image_shape must contain two positive integers.')
    return int(value[0]), int(value[1])


def scale_bounds(value: Any, name: str = 'scale_bounds') -> tuple[float, float]:
    """Validate an ordered pair of positive finite scale bounds ``(lo, hi)``.

    Parameters
    ----------
    value
        Two-element sequence ``(min_scale, max_scale)``.
    name
        Parameter label included in error messages.

    Returns
    -------
    tuple of (float, float)
        Validated ordered pair ``(lo, hi)`` with ``0 < lo <= hi``.

    Raises
    ------
    ValueError
        If not length 2, non-positive, non-finite, or unordered.
    """
    if len(value) != 2:
        raise ValueError(f'{name} must contain two bounds.')
    lo = positive_scalar(value[0], name)
    hi = positive_scalar(value[1], name)
    if hi < lo:
        raise ValueError(f'{name} must be ordered from low to high.')
    return lo, hi
