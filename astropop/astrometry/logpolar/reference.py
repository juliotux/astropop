"""Fixed-epoch sky data and bounded, exact-input projection products."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from threading import RLock
from typing import TypeVar

import numpy as np
from astropy.time import Time
from numpy.typing import ArrayLike

from ..core.geometry import arcsec_to_chord, radec_to_xyz
from ..core.kdtree import RadiusKDTree
from ..core.profiling import counter
from ..core.validation import integer, vector


_Product = TypeVar('_Product', bound=np.ndarray | tuple[np.ndarray, ...])


def _freeze(a: np.ndarray) -> np.ndarray:
    # Bytes backing prevents changing the write flag after tree construction.
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


class PreparedCatalog:
    """Reusable reference coordinates in degrees, already at the target epoch.

    Optional magnitudes, magnitude errors and positive positional errors in
    arcseconds follow the original row order. The epoch is metadata only.
    cache_bytes bounds saved pair descriptors and reference spectra.
    """

    def __init__(self, ra: ArrayLike, dec: ArrayLike, *, magnitudes: ArrayLike | None = None,
                 mag_err: ArrayLike | None = None, pos_err_arcsec: ArrayLike | None = None,
                 epoch: Time | str | None = None, cache_bytes: int = 32 * 1024**2) -> None:
        if np.ndim(ra) != 1 or len(ra) == 0:
            raise ValueError('ra must be a nonempty vector')
        n = len(ra)
        self._ra = _freeze(vector(ra, n, 'ra'))
        self._dec = _freeze(vector(dec, n, 'dec'))
        if np.any(abs(self.dec) > 90):
            raise ValueError('Invalid declination')
        self._magnitudes = (None if magnitudes is None else _freeze(vector(magnitudes, n, 'magnitudes', finite=False)))
        self._mag_err = (None if mag_err is None else _freeze(vector(mag_err, n, 'mag_err', finite=False)))
        if self.mag_err is not None and np.any(self.mag_err < 0):
            raise ValueError('Negative magnitude uncertainty')
        self._pos_err = _freeze(
            vector(
                np.full(n, 0.05) if pos_err_arcsec is None else pos_err_arcsec, n, 'pos_err_arcsec', positive=True))
        self._epoch = epoch
        self._xyz = _freeze(radec_to_xyz(self.ra, self.dec))
        self._tree = RadiusKDTree(self.xyz)
        self._order = _freeze(np.arange(n) if magnitudes is None else np.argsort(self.magnitudes, kind='stable'))
        self._limit = integer(cache_bytes, 'cache_bytes', minimum=0)
        self._lock = RLock()
        self._cache = OrderedDict()
        self._size = 0

    ra = property(lambda self: self._ra)
    dec = property(lambda self: self._dec)
    xyz = property(lambda self: self._xyz)
    magnitudes = property(lambda self: self._magnitudes)
    mag_err = property(lambda self: self._mag_err)
    pos_err_arcsec = property(lambda self: self._pos_err)
    magnitude_order = property(lambda self: self._order)
    epoch = property(lambda self: self._epoch)

    @property
    def cache_size(self) -> int:
        """Number of cached array bytes, excluding small Python keys."""
        return self._size

    def clear_cache(self) -> None:
        """Drop projected products while keeping the Cartesian tree."""
        with self._lock:
            self._cache.clear()
            self._size = 0

    def _reuse(self, key: tuple, compute: Callable[[], _Product]) -> _Product:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                counter('reference.' + key[0] + '.hits')
                return self._cache[key][0]
            value = compute()
            size = (sum(a.nbytes for a in value) if isinstance(value, tuple) else value.nbytes)
            if size <= self._limit:
                while self._size + size > self._limit:
                    self._size -= self._cache.popitem(last=False)[1][1]
                self._cache[key] = (value, size)
                self._size += size
            return value

    def density(self, ra: ArrayLike, dec: ArrayLike, radius_arcsec: float = 30.0) -> np.ndarray:
        """Local surface density per square arcsecond inside spherical caps."""
        return local_density(self._tree, radec_to_xyz(ra, dec), radius_arcsec)


def local_density(tree: RadiusKDTree, xyz: ArrayLike, radius: float) -> np.ndarray:
    if not np.isfinite(radius) or not 0 < radius <= 648000:
        raise ValueError('Invalid density radius')
    chord = arcsec_to_chord(radius)
    count = tree.query_ball_point(np.atleast_2d(xyz), r=chord, return_length=True)
    return np.asarray(count) / (np.pi * (chord * 180 * 3600 / np.pi)**2)
