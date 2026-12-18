# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Generate short identifiers from SHA-256 hashes."""
from __future__ import annotations

import hashlib
import operator

import numpy as np

__all__ = ['hasher']


def hasher(string: object, size: int = 8) -> str:
    """Return a truncated SHA-256 hexadecimal digest of a stringified value.

    Parameters
    ----------
    string
        Value converted with str and encoded as UTF-8 before hashing.
        NumPy arrays use a representation including every element.
    size
        Integer from 1 through 64 giving the number of leading hexadecimal
        characters to return. Default: 8.

    Returns
    -------
    digest
        Leading digest characters. Truncated digests can collide.

    Examples
    --------
    >>> from astropop.math.hasher import hasher
    >>> print(hasher('abc'))
    ba7816bf
    >>> print(hasher('abc', size=4))
    ba78
    """
    if isinstance(size, (bool, np.bool_)):
        raise TypeError('size must be an integer between 1 and 64.')
    size = operator.index(size)
    if not 1 <= size <= 64:
        raise ValueError('size must be between 1 and 64.')
    # NumPy's default string rendering elides large arrays. Expand only the
    # representation used for hashing, without changing global print options.
    if isinstance(string, np.ndarray):
        string = np.array2string(string, threshold=string.size)
    else:
        string = str(string)
    h = hashlib.sha256(string.encode()).hexdigest()
    return h[:size]
