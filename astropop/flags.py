# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Utils for comparing and masking flags."""

from __future__ import annotations

import typing as _t
from collections.abc import Iterable as _Iterable
import numpy.typing as _npt

import numpy as np
from enum import Flag


__all__ = ['mask_from_flags']


def mask_from_flags(
    values: _npt.ArrayLike,
    flags_to_mask: Flag | _Iterable[Flag],
    allowed_flags_class: type[Flag] | tuple[type[Flag], ...] | None=None,
) -> _npt.NDArray[np.bool_]:
    """Generate a boolean mask `~numpy.ndarray` from a given set of flags.

    Given an array or 2D image containing integer flag bitmasks for each pixel
    or element, this function generates a boolean mask where elements matching
    any of the given flags are `True`.

    The comparison is performed using bitwise operations, and each entry in
    ``flags_to_mask`` must be an `~enum.Flag` instance (single bit or
    composite flag combined with ``|``).

    Parameters
    ----------
    values
        Array containing the integer flag values to be evaluated.
    flags_to_mask
        Single `~enum.Flag` or iterable of flags to mask.
    allowed_flags_class
        If not `None`, only flags from this class will be allowed. If `None`,
        any `~enum.Flag` subclass will be allowed.

    Returns
    -------
    mask
        Boolean mask with the same shape as ``values`` where all the pixels or
        elements that match any of the given flags will be masked.

    Raises
    ------
    TypeError
        If any element in ``flags_to_mask`` is not an `~enum.Flag` instance or
        does not belong to ``allowed_flags_class`` when specified.

    Examples
    --------
    >>> from astropop.flags import mask_from_flags
    >>> from astropop.framedata import PixelMaskFlags as F
    >>> values = [0, F.MASKED.value, (F.MASKED | F.SATURATED).value]

    >>> # Select saturation explicitly rather than treating every reason as a mask.
    >>> print(mask_from_flags(values, F.SATURATED).tolist())
    [False, False, True]
    """
    flag = 0
    if isinstance(flags_to_mask, Flag):
        flags_iter: _t.Iterable[object] = [flags_to_mask]
    elif isinstance(flags_to_mask, (str, bytes)) or not isinstance(flags_to_mask, _Iterable):
        raise TypeError('flags_to_mask must be a Flag or an iterable of Flag')
    else:
        flags_iter = flags_to_mask

    for f in flags_iter:
        if not isinstance(f, Flag):
            raise TypeError('flags_to_mask must be a Flag or an iterable of Flag')
        if allowed_flags_class is not None:
            if not isinstance(f, allowed_flags_class):
                raise TypeError('All flags must be from the same class')
        flag |= int(f.value)

    arr = np.asarray(values)
    target_dtype = np.result_type(arr.dtype, np.min_scalar_type(flag))
    arr_cast = arr.astype(target_dtype, copy=False)
    mask = np.not_equal(np.bitwise_and(arr_cast, target_dtype.type(flag)), 0)

    return mask
