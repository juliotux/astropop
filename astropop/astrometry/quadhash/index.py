"""Astrometry.net FITS index parser and unified ``CatalogIndex`` container."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from numpy.typing import ArrayLike, NDArray

from ..core.geometry import radec_to_xyz
from ..core.kdtree import RadiusKDTree
from ..core.kdtree import load_radius_tree as _load_or_build_tree
from ..core.profiling import counter, measured, phase

__all__ = ['AstrometryNetIndex', 'CatalogIndex', 'IndexMetadata', 'read_index_metadata']


def _default_cache_dir() -> Path:
    """Return the on-disk KD-tree cache directory (``ASTROPOP_ASTROMETRY_CACHE_DIR`` override)."""
    env = os.environ.get('ASTROPOP_ASTROMETRY_CACHE_DIR')
    base = Path(env) if env else Path.home() / '.cache' / 'astropop-astrometry'
    return base / 'kdtrees'


_KDT_DTYPE_MAP = {'u16': 'u2', 'u32': 'u4', 'u64': 'u8', 'i16': 'i2', 'i32': 'i4', 'float': 'f4', 'double': 'f8'}

_MAG_CANDIDATE_COLS = ('MAG', 'mag', 'j_mag', 'J_MAG', 'MAG_VT', 'phot_g_mean_mag', 'Gmag')


@dataclass(frozen=True)
class IndexMetadata:
    """Header metadata describing an Astrometry.net quad-hash index.

    Attributes
    ----------
    index_id : int
        Unique index series identifier (from FITS ``INDEXID``).
    healpix : int
        HEALPix sky tile index covered by this file (``-1`` for whole-sky/un-tiled).
    nside : int
        HEALPix resolution parameter ``HPNSIDE``.
    allsky : bool
        Whether the index covers the full celestial sphere.
    n_quads : int
        Total number of stored asterisms.
    n_stars : int
        Total number of indexed catalog stars.
    dimquads : int
        Vertices per asterism (``3`` for triangles, ``4`` for quads).
    scale_l_rad : float
        Lower angular diameter bound in radians.
    scale_u_rad : float
        Upper angular diameter bound in radians.
    circle : bool, default=True
        Whether interior vertices obey the circumscribed circle cut.
    path : Path or None, optional
        Source FITS file path if loaded from disk.
    """

    index_id: int
    healpix: int
    nside: int
    allsky: bool
    n_quads: int
    n_stars: int
    dimquads: int
    scale_l_rad: float
    scale_u_rad: float
    circle: bool = True
    path: Path | None = None

    @property
    def scale_l_arcsec(self) -> float:
        """Lower index quad scale bound in arcseconds."""
        return float(np.degrees(self.scale_l_rad) * 3600.0)

    @property
    def scale_u_arcsec(self) -> float:
        """Upper index quad scale bound in arcseconds."""
        return float(np.degrees(self.scale_u_rad) * 3600.0)

    @property
    def scale_l_arcmin(self) -> float:
        """Lower index quad scale bound in arcminutes."""
        return float(np.degrees(self.scale_l_rad) * 60.0)

    @property
    def scale_u_arcmin(self) -> float:
        """Upper index quad scale bound in arcminutes."""
        return float(np.degrees(self.scale_u_rad) * 60.0)


class CatalogIndex:
    """Unified catalog stars and geometric hash quads container.

    Supports both FITS Astrometry.net index files (via :meth:`from_fits` and
    :meth:`from_directory`) and direct local catalog quad tables (via
    :meth:`from_catalog`) without requiring FITS serialization or all-sky
    headers when constructed from an online/local catalog.

    Parameters
    ----------
    stars_xyz
        Unit sky vectors for catalog stars.
    quads
        Asterism vertex index rows pointing into ``stars_xyz``.
    codes
        Normalized tangent-plane hash codes aligned with ``quads``.
    dimquads
        Vertices per asterism; inferred from ``metadata`` or ``quads.shape[1]``
        when omitted.
    scale_l_rad, scale_u_rad
        Lower and upper quad backbone angular diameter bounds in radians;
        falls back to ``metadata`` or full ``[0, pi]`` range when omitted.
    magnitudes
        Optional catalog magnitudes used to prioritize bright stars during
        verification cone truncation.
    star_row_map
        Optional mapping from indices in ``stars_xyz`` back to row indices in
        the caller's original catalog table.
    catalog
        Optional reference to the original catalog table (e.g., ``SourcesCatalog``).
    metadata
        Optional FITS header metadata populated for disk or FITS-style indexes.

    Attributes
    ----------
    stars_xyz : ndarray of float64, shape (N_stars, 3)
        C-contiguous unit sky direction vectors.
    quads : ndarray of int32, shape (N_quads, dimquads)
        C-contiguous quad vertex index array.
    codes : ndarray of float64, shape (N_quads, 2 or 4)
        C-contiguous geometric hash array.
    dimquads : int
        Vertices per asterism (``3`` or ``4``).
    scale_l_rad : float
        Minimum quad backbone angular diameter in radians.
    scale_u_rad : float
        Maximum quad backbone angular diameter in radians.
    magnitudes : ndarray of float64 or None
        Optional brightness array aligned with ``stars_xyz``.
    star_row_map : ndarray of int32 or None
        Original catalog table row indices corresponding to ``stars_xyz``.
    catalog : Any or None
        Original catalog object preserved for downstream star metadata lookup.
    metadata : IndexMetadata or None
        Parsed or exported FITS metadata when backed by an Astrometry.net index.
    """

    _protected = frozenset({
        'stars_xyz', 'quads', 'codes', 'magnitudes', 'star_row_map', 'metadata', 'catalog', 'dimquads', 'scale_l_rad',
        'scale_u_rad', 'tree_cache_dir'
    })

    def __setattr__(self, name: str, value: object) -> None:
        if name in self._protected and getattr(self, '_read_only', False):
            raise AttributeError('Resident index data are immutable; acquire a different index')
        object.__setattr__(self, name, value)

    def __init__(self, stars_xyz: NDArray[np.float64], quads: NDArray[np.int32], codes: NDArray[np.float64], *,
                 dimquads: int | None = None, scale_l_rad: float | None = None, scale_u_rad: float | None = None,
                 magnitudes: NDArray[np.float64] | None = None, star_row_map: NDArray[np.int32] | None = None,
                 catalog: Any | None = None, metadata: IndexMetadata | None = None) -> None:
        self.stars_xyz = np.ascontiguousarray(stars_xyz, dtype=np.float64)
        self.quads = np.ascontiguousarray(quads, dtype=np.int32)
        self.codes = np.ascontiguousarray(codes, dtype=np.float64)
        self.metadata = metadata

        if dimquads is not None:
            self.dimquads = int(dimquads)
        elif metadata is not None:
            self.dimquads = int(metadata.dimquads)
        else:
            self.dimquads = int(self.quads.shape[1])

        if scale_l_rad is not None:
            self.scale_l_rad = float(scale_l_rad)
        elif metadata is not None:
            self.scale_l_rad = float(metadata.scale_l_rad)
        else:
            self.scale_l_rad = 0.0

        if scale_u_rad is not None:
            self.scale_u_rad = float(scale_u_rad)
        elif metadata is not None:
            self.scale_u_rad = float(metadata.scale_u_rad)
        else:
            self.scale_u_rad = float(np.pi)

        self.magnitudes = (None if magnitudes is None else np.ascontiguousarray(magnitudes, dtype=np.float64))
        self.star_row_map = (None if star_row_map is None else np.ascontiguousarray(star_row_map, dtype=np.int32))
        self.catalog = catalog
        self._tree_factory = None
        self.tree_cache_dir: Path | None = None
        self._code_tree: RadiusKDTree | None = None
        self._star_tree: RadiusKDTree | None = None
        self._bounding_cap: tuple[NDArray[np.float64], float] | None = None

    @property
    def n_quads(self) -> int:
        """Total number of geometric asterisms stored."""
        return len(self.quads)

    @property
    def n_stars(self) -> int:
        """Total number of catalog stars stored."""
        return len(self.stars_xyz)

    def _tree_source(self) -> Path | None:
        """Backing index file path used as the tree-cache key, if any."""
        return None if self.metadata is None else self.metadata.path

    @property
    def code_tree(self) -> RadiusKDTree:
        """Lazily constructed geometric hash radius tree using tuned SciPy."""
        if self._code_tree is None:
            if self._tree_factory is not None:
                return self._tree_factory('codes')
            self._code_tree = _load_or_build_tree(self.codes, 'codes', self._tree_source(), self.tree_cache_dir)
        return self._code_tree

    @property
    def star_tree(self) -> RadiusKDTree:
        """Lazily constructed 3D unit-sphere radius tree using tuned SciPy."""
        if self._star_tree is None:
            if self._tree_factory is not None:
                return self._tree_factory('stars')
            self._star_tree = _load_or_build_tree(self.stars_xyz, 'stars', self._tree_source(), self.tree_cache_dir)
        return self._star_tree

    @property
    def bounding_cap(self) -> tuple[NDArray[np.float64], float]:
        """Cached ``(center_xyz, radius_rad)`` spherical cap enclosing all stars."""
        if self._bounding_cap is None:
            if len(self.stars_xyz) == 0:
                self._bounding_cap = (np.array([1.0, 0.0, 0.0], dtype=np.float64), np.pi)
            else:
                mean_xyz = self.stars_xyz.mean(axis=0)
                norm = float(np.linalg.norm(mean_xyz))
                if norm <= 1e-12:
                    self._bounding_cap = (np.array([1.0, 0.0, 0.0], dtype=np.float64), np.pi)
                else:
                    ctr = mean_xyz / norm
                    dots = np.clip(self.stars_xyz @ ctr, -1.0, 1.0)
                    self._bounding_cap = (ctr, float(np.arccos(np.min(dots))))
        if getattr(self, '_read_only', False) and self._bounding_cap[0].flags.writeable:
            center, radius = self._bounding_cap
            self._bounding_cap = (np.frombuffer(center.tobytes(), dtype=np.float64), radius)
        return self._bounding_cap

    def covers_region(self, center_xyz: ArrayLike, radius_rad: float) -> bool:
        """Check whether the index footprint overlaps a sky cap.

        Parameters
        ----------
        center_xyz
            Sky cone center direction vector.
        radius_rad
            Search cone angular radius in radians.

        Returns
        -------
        bool
            ``True`` if the index covers or overlaps the requested sky cap.
        """
        if (self.metadata is not None and self.metadata.allsky) or len(self.stars_xyz) == 0:
            return True

        cap_center, cap_radius = self.bounding_cap
        center = np.asarray(center_xyz, dtype=np.float64).ravel()
        norm = float(np.linalg.norm(center))
        if norm > 0.0:
            center = center / norm

        sep = float(np.arccos(np.clip(np.dot(cap_center, center), -1.0, 1.0)))
        return sep <= (cap_radius + float(radius_rad))

    def query_codes(self, query_codes: ArrayLike, radius: float, *, workers: int | None = None) -> list[list[int]]:
        """Return matching quad IDs within Euclidean ``radius`` in hash space.

        Parameters
        ----------
        query_codes
            Normalized field asterism hash codes.
        radius
            Euclidean search radius in geometric hash space.
        workers
            Radius-query thread count override. Defaults to multi-threaded when
            querying at least 1000 codes and single-threaded for smaller batches.

        Returns
        -------
        list of list of int
            Matching reference quad indices per query row.
        """
        queries = np.asarray(query_codes, dtype=np.float64)
        if queries.ndim == 1:
            queries = queries[np.newaxis, :]
        if len(self.codes) == 0:
            return [[] for _ in range(len(queries))]
        if len(queries) == 0:
            return []

        eff_workers = ((-1 if len(queries) >= 1000 else 1) if workers is None else int(workers))
        return self.code_tree.query_ball_point(queries, r=float(radius), workers=eff_workers)

    def cone_search(self, center_xyz: ArrayLike, radius_rad: float) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
        """Query catalog stars within great-circle ``radius_rad`` of ``center_xyz``.

        Parameters
        ----------
        center_xyz
            Sky direction center vector.
        radius_rad
            Angular cone radius in radians.

        Returns
        -------
        indices : ndarray of int32
            Matched star indices into ``stars_xyz``, ordered brightest-first when
            ``magnitudes`` is populated.
        xyz : ndarray of float64, shape (K, 3)
            Corresponding 3D unit sky vectors.
        """
        center = np.asarray(center_xyz, dtype=np.float64).ravel()
        norm = float(np.linalg.norm(center))
        if norm > 0.0:
            center = center / norm

        chord = 2.0 * np.sin(0.5 * min(float(radius_rad), np.pi))
        idxs = np.asarray(self.star_tree.query_ball_point(center, r=chord), dtype=np.int32)
        if self.magnitudes is not None and len(idxs) > 1:
            idxs = idxs[np.argsort(self.magnitudes[idxs])]
        return idxs, self.stars_xyz[idxs]

    def scale_compatible(self, min_field_diam_rad: float, max_field_diam_rad: float) -> bool:
        """Check whether stored quad scales overlap the candidate field diameter range.

        Parameters
        ----------
        min_field_diam_rad, max_field_diam_rad
            Expected minimum and maximum angular image size in radians.

        Returns
        -------
        bool
            ``True`` when the intervals overlap.
        """
        return (self.scale_u_rad >= min_field_diam_rad and self.scale_l_rad <= max_field_diam_rad)

    @classmethod
    @measured('index.load')
    def from_fits(cls, path: str | Path, *, cache: bool | str | Path = False) -> CatalogIndex:
        """Load and decode an Astrometry.net multi-HDU FITS index file.

        Handles little- and big-endian FITS libkd binary storage and undoes
        Astrometry.net's tree permutation tables so ``quads`` indices align
        directly with decoded ``stars_xyz`` and ``codes``.

        Parameters
        ----------
        path
            Filesystem path to an Astrometry.net ``index-*.fits`` file.
        cache
            Cache canonical decoded arrays and built code/star trees for later
            processes. Hits validate source identity and array checksums, then
            map read-only arrays. ``True`` uses ``$ASTROPOP_ASTROMETRY_CACHE_DIR`` or
            ``~/.cache/astropop-astrometry``; a path selects an explicit trusted directory.
            Missing/unusable entries fall back to FITS decoding.

        Returns
        -------
        CatalogIndex
            Decoded in-memory index ready for quad and cone queries.
        """
        from . import decoded_cache

        fpath = Path(path)
        cache_dir = _default_cache_dir() if cache is True else (Path(cache) if cache else None)
        source = decoded_cache.source_identity(fpath) if cache_dir is not None else None
        if cache_dir is not None:
            meta = read_index_metadata(fpath)
            arrays = decoded_cache.load(fpath, cache_dir, meta)
            if arrays is not None:
                obj = cls(**arrays, metadata=meta)
                obj.tree_cache_dir = cache_dir
                return obj
        counter('index.loads')
        with phase('index.fits_open'):
            hdul = fits.open(fpath, memmap=True)
        with hdul:
            # Parse FITS header metadata and HDU lookup tables first.
            meta, hdu_by_type, tagalong_hdu, endian = _extract_metadata_from_hdul(hdul, fpath)
            # Decode and align quads, hash codes, stars, and optional TAGALONG mags.
            stars_xyz, quads, codes, magnitudes = _decode_fits_tables(hdu_by_type, tagalong_hdu, meta, endian)

        obj = cls(stars_xyz=stars_xyz, quads=quads, codes=codes, dimquads=meta.dimquads, scale_l_rad=meta.scale_l_rad,
                  scale_u_rad=meta.scale_u_rad, magnitudes=magnitudes, metadata=meta)
        if cache:
            obj.tree_cache_dir = cache_dir
            decoded_cache.save(fpath, cache_dir, obj, source)
        return obj

    @classmethod
    def from_directory(cls, directory: str | Path, *, pattern: str = 'index-*.fits',
                       scale_bounds_arcmin: tuple[float, float] | None = None,
                       center_hint_deg: tuple[float, float] | None = None, radius_deg: float | None = None,
                       cache: bool | str | Path = False) -> list[CatalogIndex]:
        """Load matching FITS index files from ``directory`` using headers first.

        Parameters
        ----------
        directory
            Directory containing Astrometry.net index FITS files.
        pattern
            Glob pattern selecting candidate index files.
        scale_bounds_arcmin
            Filter to indexes overlapping ``[min_arcmin, max_arcmin]``.
        center_hint_deg
            Sky center ``(ra_deg, dec_deg)`` pruning non-overlapping tiles.
        radius_deg
            Search radius around ``center_hint_deg`` (defaults to ``15.0`` deg).
        cache
            Forwarded to :meth:`from_fits` to reuse decoded arrays and trees.
            Populated source-bound caps can reject files before decoding;
            unknown coverage is checked after loading.

        Returns
        -------
        list of CatalogIndex
            Decoded indexes matching requested scale and sky-cap filters.

        Raises
        ------
        FileNotFoundError
            If no files match ``pattern`` in ``directory``.
        RuntimeError
            If no matching index overlaps the requested scale or sky cap.
        """
        root = Path(directory)
        candidates = sorted(root.glob(pattern))
        if not candidates:
            raise FileNotFoundError(f'No index files matching {pattern!r} in {root}.')

        s_lo_rad = (None if scale_bounds_arcmin is None else np.radians(scale_bounds_arcmin[0] / 60.0))
        s_hi_rad = (None if scale_bounds_arcmin is None else np.radians(scale_bounds_arcmin[1] / 60.0))
        hint_xyz = None if center_hint_deg is None else radec_to_xyz(*center_hint_deg)
        search_rad = np.radians(15.0 if radius_deg is None else float(radius_deg))

        # Scan candidate FITS files using headers only before decoding binary tables.
        loaded: list[CatalogIndex] = []
        from .decoded_cache import overlaps
        cache_dir = _default_cache_dir() if cache is True else (Path(cache) if cache else None)
        for fpath in candidates:
            meta = read_index_metadata(fpath)
            # Skip files whose diameter band falls outside the requested scale window.
            if (s_lo_rad is not None and s_hi_rad is not None
                    and (meta.scale_u_rad < s_lo_rad or meta.scale_l_rad > s_hi_rad)):
                continue
            if hint_xyz is not None and not overlaps(fpath, cache_dir, hint_xyz, search_rad, allsky=meta.allsky):
                counter('index.preselected_out')
                continue
            idx = cls.from_fits(fpath, cache=cache)
            # Prune localized files that do not overlap the pointing search cone.
            if hint_xyz is not None and not idx.covers_region(hint_xyz, search_rad):
                continue
            loaded.append(idx)

        if not loaded:
            raise RuntimeError(f'No indexes in {root} matched requested scale/region constraints.')
        return loaded

    @classmethod
    def from_catalog(cls, center: (SkyCoord | str | bytes
                                   | tuple[float | str, float | str] | NDArray[np.float64]), radius_deg: float, *,
                     catalog: str | Callable[..., Any] | Any = 'gaiadr3', band: str | list[str] | None = None,
                     max_mag: float | None = None, max_stars: int = 400, brightness_steps: Sequence[int] | None = None,
                     obstime: Time | str | None = None, scale_bounds_arcmin: tuple[float, float] | None = None,
                     n_scales: int | None = None, dimquads: int = 4, max_quads_per_star: int = 32,
                     max_quads: int = 100_000, catalog_kwargs: dict[str, Any] | None = None,
                     use_c: bool = True) -> CatalogIndex:
        """Construct a local :class:`CatalogIndex` directly from a star catalog.

        Uses bright-first stepped quad extraction across balanced scale windows
        without creating FITS files or all-sky index metadata.

        Parameters
        ----------
        center
            Cone search pointing center.
        radius_deg
            Search radius around ``center`` in degrees.
        catalog
            Catalog name, pre-fetched ``SourcesCatalog``, or query callable.
        band
            Photometric band(s) requested from the catalog service.
        max_mag
            Faint magnitude cutoff.
        max_stars
            Maximum brightest stars used for quad generation.
        brightness_steps
            Progressive bright-star cohorts prioritized during extraction.
        obstime
            Observation epoch for proper-motion propagation.
        scale_bounds_arcmin
            Explicit quad separation bounds in arcminutes.
        n_scales
            Number of internal disjoint geometric scale windows.
        dimquads
            Asterism vertex count.
        max_quads_per_star
            Maximum quad emissions per anchor star per scale window.
        max_quads
            Global cap on extracted catalog quads.
        catalog_kwargs
            Extra keyword arguments forwarded to the online catalog query.
        use_c
            Enable compiled C++17/OpenMP quad builder when available.

        Returns
        -------
        CatalogIndex
            Unified catalog and geometric-quad table (``metadata=None``).
        """
        from .index_builder import build_catalog_quads

        return build_catalog_quads(center=center, radius_deg=radius_deg, catalog=catalog, band=band, max_mag=max_mag,
                                   max_stars=max_stars, brightness_steps=brightness_steps, obstime=obstime,
                                   scale_bounds_arcmin=scale_bounds_arcmin, n_scales=n_scales, dimquads=dimquads,
                                   max_quads_per_star=max_quads_per_star, max_quads=max_quads,
                                   catalog_kwargs=catalog_kwargs, use_c=use_c)


def _raw_hdu_bytes(hdu: Any) -> memoryview | bytes:
    """Expose FITS binary table buffer without copying when C-contiguous."""
    data = hdu.data
    return memoryview(data) if data.flags.c_contiguous else data.tobytes()


@measured('index.decode_table')
def _decode_kdtree_table(hdu_by_type: dict[str, fits.FitsHDU], prefix: str, n_rows: int,
                         endian: str) -> NDArray[np.float64]:
    """Decode and dequantize one Astrometry.net libkd table group."""
    hdr = hdu_by_type[f'kdtree_header_{prefix}'].header
    ndim = int(hdr['KDT_NDIM'])
    kdt_type = _KDT_DTYPE_MAP[str(hdr['KDT_DATA']).strip()]

    # Integer libkd tables quantize values as `round((x - low) * invscale)`.
    raw = _raw_hdu_bytes(hdu_by_type[f'kdtree_data_{prefix}'])
    arr = np.frombuffer(raw, dtype=f'{endian}{kdt_type}').reshape(n_rows, ndim)
    if kdt_type.startswith('f'):
        return arr.astype(np.float64, copy=True)

    range_raw = np.frombuffer(_raw_hdu_bytes(hdu_by_type[f'kdtree_range_{prefix}']), dtype=f'{endian}f8')
    low = range_raw[:ndim]
    invscale = range_raw[2 * ndim]
    return low + arr.astype(np.float64) / invscale


@measured('index.magnitudes')
def _read_tagalong_magnitudes(tagalong_hdu: Any) -> NDArray[np.float64] | None:
    """Extract optional magnitude column from an Astrometry.net ``TAGALONG`` HDU."""
    if tagalong_hdu is None or tagalong_hdu.data is None:
        return None
    col_names = list(tagalong_hdu.data.names)
    chosen = next((col for col in _MAG_CANDIDATE_COLS if col in col_names), None)
    if chosen is None:
        chosen = next((col for col in col_names if 'MAG' in col.upper()), None)
    if chosen is None:
        return None
    return np.asarray(tagalong_hdu.data[chosen], dtype=np.float64).copy()


@measured('index.parse_headers')
def _extract_metadata_from_hdul(hdul: fits.HDUList,
                                fpath: Path) -> tuple[IndexMetadata, dict[str, fits.FitsHDU], fits.FitsHDU | None, str]:
    """Index HDU table extensions and construct ``IndexMetadata`` from headers."""
    # Map each extension HDU by its primary column name (`TTYPE1`) and locate
    # the optional `TAGALONG` table carrying photometric magnitudes.
    hdu_by_type: dict[str, fits.FitsHDU] = {}
    tagalong_hdu: fits.FitsHDU | None = None
    for hdu in hdul[1:]:
        ttype = str(hdu.header.get('TTYPE1', '')).strip()
        if ttype:
            hdu_by_type[ttype] = hdu
        if str(hdu.header.get('AN_FILE', '')).strip() == 'TAGALONG':
            tagalong_hdu = hdu

    phdr = hdul[0].header
    ckdt_hdr_hdu = hdu_by_type.get('kdtree_header_codes')
    skdt_hdr_hdu = hdu_by_type.get('kdtree_header_stars')
    ckdt = ckdt_hdr_hdu.header if ckdt_hdr_hdu is not None else phdr
    skdt = skdt_hdr_hdu.header if skdt_hdr_hdu is not None else phdr

    # Determine binary byte order from libkd endianness tag (`04:03:02:01` = LE).
    endian = ('<' if str(ckdt.get('ENDIAN', '04:03:02:01')).strip().startswith('04:') else '>')
    meta = IndexMetadata(index_id=int(phdr.get('INDEXID', 0)), healpix=int(phdr.get('HEALPIX', ckdt.get('HEALPIX',
                                                                                                        -1))),
                         nside=int(phdr.get('HPNSIDE',
                                            ckdt.get('HPNSIDE',
                                                     1))), allsky=bool(phdr.get('ALLSKY', ckdt.get('ALLSKY', False))),
                         n_quads=int(phdr.get('NQUADS',
                                              ckdt.get('KDT_NDAT',
                                                       0))), n_stars=int(phdr.get('NSTARS', skdt.get('KDT_NDAT', 0))),
                         dimquads=int(phdr.get('DIMQUADS', 4)), scale_l_rad=float(phdr['SCALE_L']),
                         scale_u_rad=float(phdr['SCALE_U']), circle=bool(ckdt.get('CIRCLE', True)), path=fpath)
    return meta, hdu_by_type, tagalong_hdu, endian


@measured('index.decode')
def _decode_fits_tables(
        hdu_by_type: dict[str, fits.FitsHDU], tagalong_hdu: fits.FitsHDU | None, meta: IndexMetadata, endian: str
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.float64], NDArray[np.float64] | None]:
    """Decode FITS quad, code, star, and tagalong arrays and align permutations."""
    n_quads = meta.n_quads
    n_stars = meta.n_stars

    # Read raw quad vertex index rows (big/little-endian uint32 -> int32).
    with phase('index.decode_quads'):
        quads = (np.frombuffer(_raw_hdu_bytes(hdu_by_type['quads']),
                               dtype=f'{endian}u4').reshape(n_quads, meta.dimquads).astype(np.int32, copy=True))
    # Dequantize quad hash codes and 3D star coordinates from libkd tables.
    codes = _decode_kdtree_table(hdu_by_type, 'codes', n_quads, endian)
    stars_xyz = _decode_kdtree_table(hdu_by_type, 'stars', n_stars, endian)
    with phase('index.normalize_stars'):
        norms = np.linalg.norm(stars_xyz, axis=1, keepdims=True)
        stars_xyz = np.divide(stars_xyz, norms, out=stars_xyz, where=norms > 0)

    # Permute `quads` to match KD-tree leaf ordering of `codes`, and inverse-permute
    # `stars_xyz` back to raw star IDs referenced by `quads`.
    with phase('index.permutations'):
        if 'kdtree_perm_codes' in hdu_by_type:
            perm_c = np.frombuffer(_raw_hdu_bytes(hdu_by_type['kdtree_perm_codes']), dtype=f'{endian}u4')
            if len(perm_c) == n_quads:
                quads = quads[perm_c]

        if 'kdtree_perm_stars' in hdu_by_type:
            perm_s = np.frombuffer(_raw_hdu_bytes(hdu_by_type['kdtree_perm_stars']), dtype=f'{endian}u4')
            if len(perm_s) == n_stars:
                unperm = np.empty_like(stars_xyz)
                unperm[perm_s] = stars_xyz
                stars_xyz = unperm

    magnitudes = _read_tagalong_magnitudes(tagalong_hdu)
    counter('index.decoded_bytes',
            stars_xyz.nbytes + quads.nbytes + codes.nbytes + (0 if magnitudes is None else magnitudes.nbytes))
    return stars_xyz, quads, codes, magnitudes


AstrometryNetIndex = CatalogIndex


@measured('index.metadata')
def read_index_metadata(path: str | Path) -> IndexMetadata:
    """Read header metadata from an Astrometry.net FITS index without decoding tables.

    Parameters
    ----------
    path
        Path to an Astrometry.net FITS index file.

    Returns
    -------
    IndexMetadata
        Parsed scale bounds, tile ID, and entry counts.
    """
    fpath = Path(path)
    with fits.open(fpath, memmap=True) as hdul:
        meta, _, _, _ = _extract_metadata_from_hdul(hdul, fpath)
        return meta
