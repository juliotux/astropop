"""Caller-owned, byte-bounded resident FITS indexes with explicit leases."""

from __future__ import annotations

import operator
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import numpy as np

from ..core.kdtree import RadiusKDTree, load_radius_tree
from ..core.profiling import counter, measured, phase
from .index import CatalogIndex, _default_cache_dir, read_index_metadata


def _source(path: str | Path) -> tuple:
    stat = path.stat()
    return (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _unique_bytes(arrays: Sequence[np.ndarray | None]) -> int:
    intervals = sorted((a.ctypes.data, a.ctypes.data + a.nbytes) for a in arrays if a is not None and a.nbytes)
    total = 0
    end = 0
    for low, high in intervals:
        total += max(0, high - max(low, end))
        end = max(end, high)
    return total


def _payload(index: CatalogIndex) -> int:
    arrays = [index.stars_xyz, index.quads, index.codes, index.magnitudes, index.star_row_map]
    nodes = 0
    for tree in (index._code_tree, index._star_tree):
        if tree is not None:
            arrays.extend(tree.storage_arrays())
            nodes += tree.node_bytes
    # Reserve the optional three-double bounding cap before lazy computation.
    return _unique_bytes(arrays) + nodes + 24


@dataclass
class _Entry:
    key: tuple
    index: CatalogIndex
    size: int
    leases: int = 0


class IndexLease(AbstractContextManager):
    """Keep an index resident until closed; do not retain it beyond the lease."""

    def __init__(self, store: IndexStore, entry: _Entry) -> None:
        self._index = entry.index
        self._release = weakref.finalize(self, store._release, entry)

    @property
    def index(self) -> CatalogIndex:
        """The borrowed index; access after closing is an error."""
        if not self._release.alive:
            raise RuntimeError('Index lease is closed')
        return self._index

    def close(self) -> None:
        """Release the lease once; garbage collection is a final safeguard."""
        self._release()
        self._index = None

    def __enter__(self) -> CatalogIndex:
        return self.index

    def __exit__(self, *exc: object) -> None:
        self.close()


class IndexStore(AbstractContextManager):
    """Reuse immutable FITS data and lazy SciPy trees across solver instances.

    ``max_bytes`` bounds retained array/node payload, including leased entries;
    it is not an RSS limit. Decode/build temporaries, Python object overhead and
    objects retained by callers after a lease are outside that accounting.
    Admission reserves conservative tree capacity before building; insufficient
    capacity raises ``MemoryError`` instead of evicting active leases. Empty
    indexes are also bounded by ``max_entries``. Source files must be immutable
    while in use; stat identity is checked on acquisition and after decoding.

    A store serializes loading and construction to avoid duplicate work and
    simultaneous construction peaks. Completed trees support concurrent queries.
    """

    def __init__(self, max_bytes: int, *, max_entries: int = 128) -> None:
        self._max_bytes = operator.index(max_bytes)
        self._max_entries = operator.index(max_entries)
        if self.max_bytes < 1 or self.max_entries < 1:
            raise ValueError('max_bytes and max_entries must be positive')
        self._entries = OrderedDict()
        self._lock = RLock()
        self._bytes = 0
        self._closed = False
        self._counts = {'hits': 0, 'misses': 0, 'loads': 0, 'evictions': 0, 'tree_builds': 0}
        self._peak_reserved = 0
        self._peak_payload = 0

    @property
    def max_bytes(self) -> int:
        """Configured payload budget; create a new store to change it."""
        return self._max_bytes

    @property
    def max_entries(self) -> int:
        """Configured limit on retained indexes, including empty entries."""
        return self._max_entries

    def _capacity(self, extra: int, *, new_entry: bool = False) -> None:
        if extra > self.max_bytes:
            raise MemoryError('This index/tree exceeds the IndexStore payload budget')
        while self._bytes + extra > self.max_bytes or (new_entry and len(self._entries) >= self.max_entries):
            victim = next((e for e in self._entries.values() if not e.leases), None)
            if victim is None:
                raise MemoryError('IndexStore budget cannot admit this index/tree while active indexes are leased')
            del self._entries[victim.key]
            self._bytes -= victim.size
            self._counts['evictions'] += 1
            counter('index_store.evictions')
        self._peak_reserved = max(self._peak_reserved, self._bytes + extra)

    @measured('index_store.acquire')
    def acquire(self, path: str | Path, *, cache: bool | str | Path = False) -> IndexLease:
        """Lease a FITS index, reusing unchanged data without decoding or hashing."""
        path = Path(path).resolve()
        cache_dir = (_default_cache_dir() if cache is True else (Path(cache).resolve() if cache else None))
        if cache_dir is not None:
            cache_dir = cache_dir.resolve()
        with self._lock:
            if self._closed:
                raise RuntimeError('IndexStore is closed')
            source = _source(path)
            key = (source, str(cache_dir), 1)
            entry = self._entries.get(key)
            if entry is not None:
                entry.leases += 1
                self._entries.move_to_end(key)
                self._counts['hits'] += 1
                counter('index_store.hits')
                return IndexLease(self, entry)
            self._counts['misses'] += 1
            counter('index_store.misses')
            meta = read_index_metadata(path)
            dims = 4 if meta.dimquads == 4 else 2
            # Include optional magnitudes in the reservation. Immutable bytes
            # backing prevents callers from re-enabling writes on pooled arrays.
            estimate = (meta.n_stars * 32 + meta.n_quads * (4 * meta.dimquads + 8 * dims) + 24)
            self._capacity(estimate, new_entry=True)
            index = CatalogIndex.from_fits(path, cache=cache_dir or False)
            if _source(path) != source:
                raise RuntimeError(f'Index source changed during loading: {path}')
            with phase('index_store.freeze'):
                for name in ('stars_xyz', 'quads', 'codes', 'magnitudes', 'star_row_map'):
                    array = getattr(index, name)
                    if array is not None:
                        setattr(index, name, np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape))
            size = _payload(index)
            self._capacity(size, new_entry=True)
            entry = _Entry(key, index, size, 1)
            owner, reference = weakref.ref(self), weakref.ref(entry)

            def tree_factory(kind: str) -> RadiusKDTree:
                store, current = owner(), reference()
                if store is None or current is None:
                    raise RuntimeError('The index is no longer resident')
                return store._tree(current, kind)

            index._tree_factory = tree_factory
            index._read_only = True
            self._entries[key] = entry
            self._bytes += size
            self._peak_payload = max(self._peak_payload, self._bytes)
            self._counts['loads'] += 1
            counter('index_store.loads')
            return IndexLease(self, entry)

    @measured('index_store.tree')
    def _tree(self, entry: _Entry, kind: str) -> RadiusKDTree:
        attribute = '_code_tree' if kind == 'codes' else '_star_tree'
        with self._lock:
            if not entry.leases:
                raise RuntimeError('Keep an index lease open while using its trees')
            tree = getattr(entry.index, attribute)
            if tree is not None:
                return tree
            data = entry.index.codes if kind == 'codes' else entry.index.stars_xyz
            self._capacity(
                RadiusKDTree.storage_bound(len(data), data.shape[1], copied_coordinates=entry.index.tree_cache_dir
                                           is not None))
            tree = load_radius_tree(data, kind, entry.index._tree_source(), entry.index.tree_cache_dir)
            setattr(entry.index, attribute, tree)
            new_size = _payload(entry.index)
            self._bytes += new_size - entry.size
            self._peak_payload = max(self._peak_payload, self._bytes)
            entry.size = new_size
            self._counts['tree_builds'] += int(not tree.cache_reused)
            counter('index_store.tree_reuses' if tree.cache_reused else 'index_store.tree_builds')
            assert self._bytes <= self.max_bytes
            return tree

    def _release(self, entry: _Entry) -> None:
        with self._lock:
            entry.leases -= 1
            if self._closed and not entry.leases:
                self._entries.pop(entry.key)
                self._bytes -= entry.size

    def clear(self) -> None:
        """Evict unleased entries; active solvers retain their leases."""
        with self._lock:
            for key, entry in list(self._entries.items()):
                if not entry.leases:
                    del self._entries[key]
                    self._bytes -= entry.size

    def close(self) -> None:
        """Reject new acquisitions and release unleased data immediately."""
        with self._lock:
            self._closed = True
            self.clear()

    def stats(self) -> dict[str, int]:
        """Snapshot payload accounting and reuse counters (bytes, not RSS)."""
        with self._lock:
            return dict(self._counts, entries=len(self._entries), payload_bytes=self._bytes,
                        leased_bytes=sum(e.size for e in self._entries.values() if e.leases),
                        leases=sum(e.leases for e in self._entries.values()), peak_reserved_bytes=self._peak_reserved,
                        peak_payload_bytes=self._peak_payload, max_bytes=self.max_bytes)

    def __enter__(self) -> IndexStore:
        if self._closed:
            raise RuntimeError('IndexStore is closed')
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
