"""Atomic, source-bound canonical arrays for opt-in fresh-process reuse.

The cache contains JSON and NPY files only. Array checksums are verified before
use; files are immutable once published so readers may retain read-only maps.
Source index files must remain immutable while in use, as with IndexStore.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from ..core.profiling import counter, measured
from .index import CatalogIndex, IndexMetadata

SCHEMA = 1
ARRAYS = {
    'stars_xyz': ('float64', 3),
    'quads': ('int32', None),
    'codes': ('float64', None),
    'magnitudes': ('float64', None)}


def source_identity(path: str | Path) -> list[str | int]:
    path = Path(path).resolve()
    stat = path.stat()
    return [str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _digest(path: str | Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _directory(source: list[str | int], cache: str | Path) -> Path:
    key = hashlib.sha256(json.dumps([SCHEMA, source]).encode()).hexdigest()
    return Path(cache) / 'decoded-v1' / key


def _manifest(path: str | Path, cache: str | Path) -> tuple[Path, dict]:
    source = source_identity(path)
    directory = _directory(source, cache)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['schema'] != SCHEMA or manifest['source'] != source:
        raise ValueError('Decoded cache identity mismatch')
    return directory, manifest


@measured('index.cache_read')
def load(path: str | Path, cache: str | Path, metadata: IndexMetadata) -> dict[str, np.ndarray | None] | None:
    """Return checked canonical arrays, or None for any unusable cache entry."""
    try:
        directory, manifest = _manifest(path, cache)
        shapes = {
            'stars_xyz': [metadata.n_stars, 3],
            'quads': [metadata.n_quads, metadata.dimquads],
            'codes': [metadata.n_quads, 4 if metadata.dimquads == 4 else 2],
            'magnitudes': [metadata.n_stars]}
        result = {}
        for name, (dtype, _) in ARRAYS.items():
            record = manifest['arrays'][name]
            if record is None:
                if name != 'magnitudes':
                    raise ValueError('Required decoded array missing')
                result[name] = None
                continue
            filename = directory / (name + '.npy')
            if _digest(filename) != record['sha256']:
                raise ValueError('Decoded cache checksum mismatch')
            array = np.load(filename, mmap_mode='r', allow_pickle=False)
            if list(array.shape) != shapes[name] or array.dtype != np.dtype(dtype):
                raise ValueError('Decoded cache shape/dtype mismatch')
            if not array.flags.c_contiguous:
                raise ValueError('Decoded cache layout mismatch')
            result[name] = array
        if source_identity(path) != manifest['source']:
            raise ValueError('Index source changed while reading cache')
        counter('index.decoded_cache_hits')
        return result
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        counter('index.decoded_cache_misses')
        return None


@measured('index.cache_write')
def save(path: str | Path, cache: str | Path, index: CatalogIndex, source: list[str | int]) -> None:
    """Publish a complete generation atomically; inability to cache is harmless."""
    temporary = None
    try:
        if source_identity(path) != source:
            return
        destination = _directory(source, cache)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix='.building-', dir=destination.parent))
        records = {}
        for name in ARRAYS:
            array = getattr(index, name)
            if array is None:
                records[name] = None
            else:
                filename = temporary / (name + '.npy')
                np.save(filename, array, allow_pickle=False)
                records[name] = {'sha256': _digest(filename)}
        center, radius = index.bounding_cap
        manifest = {
            'schema': SCHEMA,
            'source': source,
            'arrays': records,
            'cap_center': center.tolist(),
            'cap_radius': radius}
        # The coverage summary is bound to the canonical star file digest.
        manifest['cap_sha256'] = hashlib.sha256(
            json.dumps([manifest['cap_center'], radius, records['stars_xyz']], sort_keys=True).encode()).hexdigest()
        (temporary / 'manifest.json').write_text(json.dumps(manifest) + '\n')
        if source_identity(path) == source:
            try:
                os.rename(temporary, destination)
            except OSError:
                # A concurrent publisher or a previous corrupt generation may
                # own this key. Never delete files behind active mmap readers.
                pass
    except (OSError, ValueError):
        pass
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)


def overlaps(path: str | Path, cache: str | Path, center: np.ndarray, radius: float, *, allsky: bool = False) -> bool:
    """Fail open without a checked source-bound coverage summary.

    No HEALPix numbering convention is assumed. The cap was derived from every
    decoded star, and includes a small angular padding at tangencies. Unknown,
    malformed, whole-sky and empty index metadata always admit the source.
    """
    if not cache or allsky:
        return True
    try:
        _, manifest = _manifest(path, cache)
        cap = np.asarray(manifest['cap_center'], dtype=float)
        cap_radius = float(manifest['cap_radius'])
        signature = hashlib.sha256(
            json.dumps([manifest['cap_center'], cap_radius, manifest['arrays']['stars_xyz']], sort_keys=True,
                       ).encode()).hexdigest()
        if signature != manifest['cap_sha256']:
            return True
        if cap.shape != (3,) or not np.isfinite(cap).all():
            return True
        if not np.isfinite(cap_radius) or not 0 <= cap_radius <= np.pi:
            return True
        if not np.isclose(np.linalg.norm(cap), 1, rtol=0, atol=1e-12):
            return True
        separation = np.arccos(np.clip(np.dot(cap, center), -1, 1))
        return bool(separation <= cap_radius + radius + 1e-7)
    except (OSError, ValueError, KeyError, TypeError):
        return True
