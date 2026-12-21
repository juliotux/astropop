"""Exact spatial searches using tuned SciPy cKDTree.

This is the radius and nearest-neighbor interface needed by Astropop. Coordinate
buffers must remain unchanged while a tree is alive.
"""

from __future__ import annotations

import hashlib
import operator
import os
import platform
import struct
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import IO, Any

import numpy as np
import scipy
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from .profiling import counter, measured, profiling_enabled


def _positive_integer(value: int, name: str) -> int:
    value = operator.index(value)
    if value < 1:
        raise ValueError(f'{name} must be positive')
    return value


class RadiusKDTree:
    """Retained float64 coordinates with tuned SciPy spatial searches.

    Parameters
    ----------
    data
        Finite coordinates. Compatible arrays are borrowed; retain them without
        modification for the lifetime of the tree.
    leafsize
        Maximum leaf population.
    """

    def __init__(self, data: ArrayLike, *, leafsize: int = 16) -> None:
        self._configure(data, leafsize)
        self._build()

    def _configure(self, data: ArrayLike, leafsize: int) -> None:
        self.data = np.ascontiguousarray(data, dtype=np.float64)
        if self.data.ndim != 2 or self.data.shape[1] not in (2, 3, 4):
            raise ValueError('coordinates must have shape (N, 2|3|4)')
        self.n, self.m = self.data.shape
        self.leafsize = _positive_integer(leafsize, 'leafsize')
        if not np.isfinite(self.data).all():
            raise ValueError('coordinates must be finite')
        self.backend = 'scipy'
        self._tree: Any = None

    @measured('tree.build')
    def _build(self) -> None:
        self.cache_reused = False
        counter('tree.builds')
        self._tree = cKDTree(self.data, leafsize=self.leafsize, balanced_tree=False, compact_nodes=False)

    @staticmethod
    @lru_cache(maxsize=1)
    def _node_record_bytes() -> int:
        # Calibrate using one empty tree; never serialize a full tree to count
        # its nodes. This follows SciPy's public pickle representation.
        prototype = cKDTree(np.empty((0, 3)))
        return prototype.__getstate__()[0].nbytes // prototype.size

    @classmethod
    def storage_bound(cls, n: int, dims: int, *, copied_coordinates: bool = False) -> int:
        """Conservative node/index capacity reservation, excluding temporaries."""
        return (max(1, 2 * n - 1) * cls._node_record_bytes() + n * np.dtype(np.intp).itemsize + 2 * dims * 8 +
                (n * dims * 8 if copied_coordinates else 0))

    def storage_arrays(self) -> list[np.ndarray]:
        """Live SciPy numeric buffers, for deduplicated resident accounting."""
        return [self.data, self._tree.data, self._tree.indices, self._tree.mins, self._tree.maxes]

    @property
    def node_bytes(self) -> int:
        """Node payload bytes, excluding Python/allocator overhead."""
        return self._tree.size * self._node_record_bytes()

    @property
    def cache_tag(self) -> str:
        """SciPy/version and construction settings for private disk caches."""
        return f'scipy-{scipy.__version__}-unbalanced-uncompacted-v3'

    @measured('tree.radius_query')
    def query_ball_point(self, x: ArrayLike, r: float, workers: int | None = None, *, return_length: bool = False,
                         ) -> list[int] | list[list[int]] | np.intp | NDArray[np.intp]:
        """Return every original point ID within inclusive Euclidean radius.

        A single coordinate returns a list of IDs; a batch returns one list
        per row. IDs are sorted, including for a scalar query. ``workers=-1``
        uses SciPy's CPU count; otherwise workers must be positive.
        The default is one query thread.
        ``return_length=True`` counts matches in SciPy without allocating IDs.
        """
        points = np.asarray(x, dtype=np.float64)
        scalar = points.ndim == 1
        if points.ndim not in (1, 2) or points.shape[-1] != self.m:
            raise ValueError(f'query coordinates must have shape ({self.m},) or (M, {self.m})')
        queries = np.ascontiguousarray(np.atleast_2d(points))
        radius = float(r)
        if not np.isfinite(radius) or radius < 0:
            raise ValueError('radius must be finite and nonnegative')
        threads = 1 if workers is None else operator.index(workers)
        if threads != -1 and threads < 1:
            raise ValueError('workers must be -1 or positive')
        rows = self._tree.query_ball_point(queries, radius, workers=threads, return_sorted=True,
                                           return_length=return_length)
        if profiling_enabled():
            counter('tree.query_rows', len(queries))
            counter('tree.radius_hits', int(np.sum(rows)) if return_length else sum(map(len, rows)))
        return rows[0] if scalar else (rows if return_length else rows.tolist())

    @measured('tree.nearest_query')
    def query(self, x: ArrayLike, k: int = 1, *, distance_upper_bound: float = np.inf, workers: int | None = None,
              ) -> tuple[float, int] | tuple[np.ndarray, np.ndarray]:
        """Find the exact nearest point, breaking distance ties by lowest ID.

        Only ``k=1`` is supported. The distance bound is exclusive, matching
        existing nearest-neighbor callers. A missing match returns ``(inf, n)``.
        Scalar input returns scalars; a batch returns one-dimensional arrays.
        """
        if operator.index(k) != 1:
            raise ValueError('Only k=1 nearest-neighbor queries are supported')
        points = np.asarray(x, dtype=np.float64)
        scalar = points.ndim == 1
        if points.ndim not in (1, 2) or points.shape[-1] != self.m:
            raise ValueError(f'query coordinates must have shape ({self.m},) or (M, {self.m})')
        bound = float(distance_upper_bound)
        if np.isnan(bound) or bound < 0:
            raise ValueError('distance_upper_bound must be nonnegative')
        threads = 1 if workers is None else operator.index(workers)
        if threads != -1 and threads < 1:
            raise ValueError('workers must be -1 or positive')
        queries = np.ascontiguousarray(np.atleast_2d(points))
        distances, ids = self._tree.query(queries, k=2, distance_upper_bound=bound, workers=threads)
        # A second neighbor detects distance ties without allocating radius
        # hit lists for ordinary queries. Keep the established lowest-ID rule.
        ties = np.flatnonzero(np.isfinite(distances[:, 0]) & (distances[:, 0] == distances[:, 1]))
        distance, index = distances[:, 0].copy(), ids[:, 0].copy()
        for row in ties:
            neighbors = self._tree.query_ball_point(queries[row], np.nextafter(distance[row], np.inf),
                                                    return_sorted=True)
            squared = np.sum((self.data[neighbors] - queries[row])**2, axis=1)
            best = squared.min()
            index[row] = min(j for j, d in zip(neighbors, squared, strict=True) if d == best)
        return (distance[0], index[0]) if scalar else (distance, index)

    def query_pairs(self, r: float) -> set[tuple[int, int]]:
        """Return all unique pairs within inclusive radius, excluding self-pairs.

        Chunk queries to bound intermediate storage for sparse overlap searches.
        """
        radius = float(r)
        if not np.isfinite(radius) or radius < 0:
            raise ValueError('radius must be finite and nonnegative')
        return self._tree.query_pairs(radius)

    @measured('tree.serialize')
    def _write_cache(self, stream: IO[bytes], digest: bytes) -> None:
        """Store only SciPy's fixed-width buffers, without Python objects."""
        nodes, _, _, _, _, maxima, minima, indices, _, _ = self._tree.__getstate__()
        checksum = hashlib.sha256(digest)
        stream.write(digest)
        for array in (maxima, minima, indices, nodes):
            checksum.update(array)
            stream.write(array)
        stream.write(checksum.digest())

    @measured('tree.restore')
    def _read_cache(self, path: Path, digest: bytes) -> None:
        """Restore a version-specific tree from a trusted local directory."""
        # Read fixed-size arrays using the current catalog's dimensions.
        # The remaining payload must contain whole SciPy node records.
        record = self._node_record_bytes()
        header = 2 * len(digest) + 2 * self.m * 8 + self.n * np.dtype(np.intp).itemsize
        with path.open('rb') as stream:
            size = os.fstat(stream.fileno()).st_size - header
            if size % record or not 1 <= size // record <= max(1, 2 * self.n - 1):
                raise ValueError('Invalid tree size')
            if stream.read(len(digest)) != digest:
                raise ValueError('Cache does not match coordinates')
            maxima = np.fromfile(stream, np.float64, self.m)
            minima = np.fromfile(stream, np.float64, self.m)
            indices = np.fromfile(stream, np.intp, self.n)
            nodes = np.fromfile(stream, 'S1', size)
            checksum = hashlib.sha256(digest)
            for array in (maxima, minima, indices, nodes):
                checksum.update(array)
            if checksum.digest() != stream.read(len(digest)):
                raise ValueError('Corrupt SciPy tree state')

        # Reuse the validated coordinates. Non-periodic trees have no box.
        tree = cKDTree.__new__(cKDTree)
        tree.__setstate__((nodes, self.data, self.n, self.m, self.leafsize, maxima, minima, indices, None, None))
        self._tree = tree
        self.cache_reused = True
        counter('tree.cache_hits')


@measured('tree.load')
def load_radius_tree(data: ArrayLike, kind: str, source: Path | None = None, cache_dir: Path | None = None,
                     ) -> RadiusKDTree:
    """Build a radius tree, optionally reusing a private trusted disk cache.

    SciPy caches contain tree nodes, point IDs and bounds. Reloading skips
    construction but still requires decoding and coordinate validation. Source
    metadata, coordinate hashes, SciPy version, architecture and leaf size
    invalidate stale caches.
    Corrupt or unwritable caches fall back to construction. The native cache
    directory must be trusted and locally controlled.
    """
    if source is None or cache_dir is None:
        return RadiusKDTree(data)
    tree = RadiusKDTree.__new__(RadiusKDTree)
    tree._configure(data, 16)
    try:
        stat = source.stat()
        key = hashlib.sha256(
            repr((str(source.resolve()), stat.st_mtime_ns, stat.st_size, kind, tree.data.shape, tree.leafsize,
                  tree.cache_tag, platform.machine(), sys.byteorder, struct.calcsize('P'))).encode()).hexdigest()[:24]
        path = cache_dir / f'{source.stem}-{kind}-{key}.kdt'
    except OSError:
        tree._build()
        return tree
    data_digest = _coordinate_digest(tree.data)
    try:
        tree._read_cache(path, data_digest)
        return tree
    except (OSError, EOFError, ValueError, TypeError, RuntimeError):
        pass

    tree._build()
    temporary = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=path.stem, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            tree._write_cache(stream.file, data_digest)
        os.replace(temporary, path)
    except OSError:
        pass
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return tree


@measured('tree.coordinate_hash')
def _coordinate_digest(data: np.ndarray) -> bytes:
    counter('tree.hashed_bytes', data.nbytes)
    return hashlib.sha256(data).digest()
