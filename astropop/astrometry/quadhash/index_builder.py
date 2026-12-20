"""Build in-memory catalog quad indexes backed by exact radius trees."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from numpy.typing import ArrayLike, NDArray

from ..core.backend import build_sky_quads_dispatch
from ..core.catalogs import extract_nominal_magnitudes, query_astropop_catalog
from ..core.geometry import center_to_xyz, gnomonic_project, propagate_proper_motion, radec_to_xyz
from ..core.kdtree import RadiusKDTree
from ..core.validation import positive_scalar, vector
from .asterisms import _emit_pair_quads, compute_quad_code
from .index import CatalogIndex, IndexMetadata

__all__ = ['build_catalog_quads', 'build_index', 'build_index_from_sources', 'iter_catalog_quad_steps']


class _SkyQuadAccumulator:
    """Collect deduplicated sky quads while tracking per-anchor emission quotas.

    Attributes
    ----------
    max_per_star : int
        Maximum candidate emissions per anchor star ``i`` (``0`` = unlimited).
    seen : set of tuple of int
        Unordered sorted star-index keys preventing identical sky asterisms from
        being indexed multiple times across different backbone anchors.
    quads : list of tuple of int
        Unique asterisms in canonical backbone vertex order.
    codes : list of tuple of float
        Corresponding canonical hash vectors.
    n_for_i : int
        Emission counter for the current anchor star ``i``.
    """

    def __init__(self, max_per_star: int) -> None:
        self.max_per_star = max_per_star
        self.seen: set[tuple[int, ...]] = set()
        self.quads: list[tuple[int, ...]] = []
        self.codes: list[tuple[float, ...]] = []
        self.n_for_i = 0

    def reset_star(self) -> None:
        """Reset per-anchor counter when moving to the next anchor star ``i``."""
        self.n_for_i = 0

    def add(self, indices: tuple[int, ...], code: tuple[float, ...]) -> bool:
        """Record one canonical sky quad and report whether anchor quota is reached."""
        key = tuple(sorted(indices))
        self.n_for_i += 1
        if key not in self.seen:
            self.seen.add(key)
            self.quads.append(indices)
            self.codes.append(code)
        return bool(self.max_per_star and self.n_for_i >= self.max_per_star)


def _build_sky_quads_python(xyz: NDArray[np.float64], chord_l: float, chord_u: float, dimquads: int,
                            max_quads_per_star: int, max_quads: int) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Python spherical quad extraction using tuned SciPy neighborhoods."""
    tree = RadiusKDTree(xyz)
    n_stars = len(xyz)
    acc = _SkyQuadAccumulator(max_quads_per_star)

    for i in range(n_stars):
        a_xyz = xyz[i]
        acc.reset_star()
        for j in sorted(tree.query_ball_point(a_xyz, r=chord_u)):
            if j <= i:
                continue

            b_xyz = xyz[j]
            ab_chord = float(np.linalg.norm(b_xyz - a_xyz))
            if ab_chord < chord_l or ab_chord > chord_u:
                continue

            mid = a_xyz + b_xyz
            mid_norm = float(np.linalg.norm(mid))
            if mid_norm <= 1e-12:
                # Antipodal pairs do not share a valid gnomonic tangent hemisphere.
                continue
            mid = mid / mid_norm

            # 0.55 * |AB| prefilters stars inside the 0.5 * |AB| circumradius
            # with margin for spherical-to-tangent projection stretch.
            cand_idx = sorted(k for k in tree.query_ball_point(mid, r=0.55 * ab_chord) if k != i and k != j)
            if len(cand_idx) < (dimquads - 2):
                continue

            ab_proj = gnomonic_project(np.vstack([a_xyz, b_xyz]), mid)
            c_proj = gnomonic_project(xyz[cand_idx], mid)
            uv_all, _ = compute_quad_code(ab_proj[0], ab_proj[1], c_proj, canonicalize=False)
            uv = uv_all.reshape(-1, 2)
            mask = ((uv[:, 0] - 0.5)**2 + (uv[:, 1] - 0.5)**2) <= (0.5 + 1e-9)
            if not np.any(mask):
                continue

            should_stop = _emit_pair_quads(i, j,
                                           np.asarray(cand_idx, dtype=np.intp)[mask], uv[mask, 0], uv[mask, 1],
                                           dimquads, acc)
            if should_stop:
                break

    code_dim = 2 if dimquads == 3 else 4
    quads_arr = (np.asarray(acc.quads, dtype=np.int32) if acc.quads else np.empty((0, dimquads), dtype=np.int32))
    codes_arr = (np.asarray(acc.codes, dtype=np.float64) if acc.codes else np.empty((0, code_dim), dtype=np.float64))

    priority = sorted(range(len(quads_arr)), key=lambda k:
                      (int(quads_arr[k].sum()), int(quads_arr[k].max()), *quads_arr[k]))
    if max_quads:
        priority = priority[:max_quads]
    return quads_arr[priority], codes_arr[priority]


def _build_index_from_xyz(xyz: NDArray[np.float64], scale_l_arcmin: float, scale_u_arcmin: float, *,
                          magnitudes: NDArray[np.float64] | None = None, dimquads: int = 4,
                          max_quads_per_star: int = 32, max_quads: int = 200_000, index_id: int = 9900,
                          healpix: int = -1, nside: int = 1, allsky: bool = True, use_c: bool = True) -> CatalogIndex:
    """Validate bounds, extract sky quads, and pack a ``CatalogIndex`` instance."""
    # Validate emission limits (`0` disables the per-star or global cap).
    for limit in (max_quads_per_star, max_quads):
        if int(limit) != limit or limit < 0:
            raise ValueError('Quad limits must be nonnegative integers; zero is unlimited.')

    # Convert arcminute scale bounds into angular radians and 3D unit-sphere chords.
    scale_l_rad = float(np.radians(positive_scalar(scale_l_arcmin, 'scale_l_arcmin') / 60.0))
    scale_u_rad = float(np.radians(positive_scalar(scale_u_arcmin, 'scale_u_arcmin') / 60.0))
    if scale_l_rad <= 0.0 or scale_u_rad <= scale_l_rad:
        raise ValueError('Require 0 < scale_l_arcmin < scale_u_arcmin.')
    if dimquads not in (3, 4):
        raise ValueError('dimquads must be 3 or 4.')

    chord_l = float(2.0 * np.sin(0.5 * scale_l_rad))
    chord_u = float(2.0 * np.sin(0.5 * scale_u_rad))

    # Extract canonical asterisms via compiled C++17/OpenMP kernel or Python fallback.
    quads_arr, codes_arr = build_sky_quads_dispatch(xyz, chord_l, chord_u, dimquads=dimquads,
                                                    max_quads_per_star=max_quads_per_star, max_quads=max_quads,
                                                    use_c=use_c, py_fallback=_build_sky_quads_python)

    # Record FITS/index header metadata for serialization or directory filtering.
    meta = IndexMetadata(index_id=index_id, healpix=healpix, nside=nside, allsky=allsky, n_quads=len(quads_arr),
                         n_stars=len(xyz), dimquads=dimquads, scale_l_rad=scale_l_rad, scale_u_rad=scale_u_rad,
                         circle=True, path=None)
    return CatalogIndex(stars_xyz=xyz, quads=quads_arr, codes=codes_arr, dimquads=dimquads, scale_l_rad=scale_l_rad,
                        scale_u_rad=scale_u_rad, magnitudes=magnitudes, metadata=meta)


def build_index(ra_deg: ArrayLike, dec_deg: ArrayLike, scale_l_arcmin: float, scale_u_arcmin: float, *,
                magnitudes: ArrayLike | None = None, dimquads: int = 4, max_quads_per_star: int = 32,
                max_quads: int = 200_000, index_id: int = 9900, healpix: int = -1, nside: int = 1, allsky: bool = True,
                use_c: bool = True) -> CatalogIndex:
    """Build an in-memory Astrometry.net geometric hash index from sky coordinates.

    Parameters
    ----------
    ra_deg, dec_deg
        Catalog ICRS coordinates in degrees.
    scale_l_arcmin, scale_u_arcmin
        Lower and upper quad backbone angular separation bounds in arcminutes.
    magnitudes
        Catalog magnitudes; when supplied, stars are sorted brightest-first so
        priority selection favors bright asterisms.
    dimquads
        Asterism vertex count (``3`` for triangles, ``4`` for quads).
    max_quads_per_star
        Maximum candidate quads emitted per anchor star (``0`` = unlimited).
    max_quads
        Global cap on unique indexed quads (``0`` = unlimited).
    index_id
        Numeric identifier stored in :class:`IndexMetadata`.
    healpix
        HEALPix tile index (``-1`` indicates un-tiled/regional).
    nside
        HEALPix resolution parameter ``HPNSIDE``.
    allsky
        Whether the index represents full-sky coverage.
    use_c
        Use compiled C++17/OpenMP sky quad builder when available.

    Returns
    -------
    CatalogIndex
        Populated in-memory index ready for geometric hash search.

    Raises
    ------
    ValueError
        If coordinates, declination range, scale bounds, or caps are invalid.
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    if ra.ndim != 1:
        raise ValueError('ra_deg must be one-dimensional.')
    ra = vector(ra, len(ra), 'ra_deg')
    dec = vector(dec_deg, len(ra), 'dec_deg')
    if np.any(np.abs(dec) > 90):
        raise ValueError('Declination must be within [-90, 90].')

    # Project finite catalog sky angles onto the 3D celestial unit sphere.
    xyz = np.ascontiguousarray(radec_to_xyz(ra, dec), dtype=np.float64)
    mags = (None if magnitudes is None else vector(magnitudes, len(ra), 'magnitudes', finite=False))
    # Sort stars brightest-first so priority capping selects bright asterisms.
    if mags is not None:
        order = np.argsort(mags, kind='stable')
        xyz = np.ascontiguousarray(xyz[order], dtype=np.float64)
        mags = mags[order]

    return _build_index_from_xyz(xyz, scale_l_arcmin, scale_u_arcmin, magnitudes=mags, dimquads=dimquads,
                                 max_quads_per_star=max_quads_per_star, max_quads=max_quads, index_id=index_id,
                                 healpix=healpix, nside=nside, allsky=allsky, use_c=use_c)


def _prepare_catalog_stars(
        sources: Any, *, band: str | list[str] | None = None, max_mag: float | None = None,
        obstime: Time | str | None = None, center: Any | None = None,
        radius_deg: float | None = None) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.int32]]:
    """Extract brightest-sorted 3D unit vectors, magnitudes, and original row map."""
    # Select the photometry band when `band` is a list/tuple of filter names.
    if isinstance(band, (list, tuple)) and band:
        mag_band: str | None = str(band[0])
    elif isinstance(band, str):
        mag_band = band
    else:
        mag_band = None

    # Propagate proper motions to `obstime` when catalog epoch differs.
    coords = propagate_proper_motion(sources.skycoord(), obstime)
    ra_deg = np.atleast_1d(np.asarray(coords.ra.deg, dtype=np.float64))
    dec_deg = np.atleast_1d(np.asarray(coords.dec.deg, dtype=np.float64))
    mags = extract_nominal_magnitudes(sources, mag_band)

    # Filter out non-finite coordinates first and record surviving row indices.
    keep_mask = np.isfinite(ra_deg) & np.isfinite(dec_deg)
    row_map = np.flatnonzero(keep_mask).astype(np.int32)
    stars_xyz = radec_to_xyz(ra_deg[keep_mask], dec_deg[keep_mask])
    if mags is not None:
        mags = mags[keep_mask]

    # Build a single selection mask across cone trim + faint-magnitude cutoff so
    # arrays are sliced once instead of copying on each filter stage.
    sel = np.ones(len(stars_xyz), dtype=bool)
    if center is not None and radius_deg is not None and len(stars_xyz) > 0:
        ctr_xyz = center_to_xyz(center)
        cone_rad = min(np.pi, np.radians(1.35 * float(radius_deg)))
        sel &= (stars_xyz @ ctr_xyz) >= float(np.cos(cone_rad))
    if mags is not None and max_mag is not None:
        sel &= np.isfinite(mags) & (mags <= float(max_mag))

    if not np.all(sel):
        stars_xyz = stars_xyz[sel]
        row_map = row_map[sel]
        if mags is not None:
            mags = mags[sel]

    # Sort surviving catalog entries brightest-first (`nan -> +inf` fallback).
    if mags is not None:
        mags = np.where(np.isfinite(mags), mags, np.inf)
        order = np.argsort(mags, kind='mergesort')
        stars_xyz = stars_xyz[order]
        mags = mags[order]
        row_map = row_map[order]

    return (np.ascontiguousarray(stars_xyz, dtype=np.float64),
            None if mags is None else np.ascontiguousarray(mags, dtype=np.float64),
            np.ascontiguousarray(row_map, dtype=np.int32))


def build_index_from_sources(sources: Any, *, scale_l_arcmin: float, scale_u_arcmin: float, band: str | None = None,
                             max_mag: float | None = None, max_stars: int = 400, obstime: Time | str | None = None,
                             dimquads: int = 4, max_quads_per_star: int = 32, max_quads: int = 200_000,
                             index_id: int = 9900, use_c: bool = True) -> CatalogIndex:
    """Build an Astrometry.net :class:`CatalogIndex` from ``SourcesCatalog``.

    Parameters
    ----------
    sources
        Reference catalog instance supplying positions and optional magnitudes.
    scale_l_arcmin, scale_u_arcmin
        Quad backbone separation bounds in arcminutes.
    band
        Photometric filter name used for magnitude sorting/filtering.
    max_mag
        Faint magnitude cutoff (requires finite magnitudes in ``band``).
    max_stars
        Maximum brightest stars retained when building the index.
    obstime
        Observation epoch used for proper-motion propagation before indexing.
    dimquads
        Asterism vertex count.
    max_quads_per_star
        Maximum candidate emissions per anchor star.
    max_quads
        Global maximum quad count.
    index_id
        Index series ID recorded in metadata.
    use_c
        Use compiled C++17/OpenMP quad builder when available.

    Returns
    -------
    CatalogIndex
        Single-scale regional catalog index.

    Raises
    ------
    ValueError
        If fewer than ``dimquads`` valid stars remain after filtering.
    """
    # Convert, filter, and bright-sort catalog stars once before slicing to `max_stars`.
    stars_xyz, mags, _rows = _prepare_catalog_stars(sources, band=band, max_mag=max_mag, obstime=obstime)
    if max_stars is not None and len(stars_xyz) > int(max_stars):
        cap = int(max_stars)
        stars_xyz = np.ascontiguousarray(stars_xyz[:cap], dtype=np.float64)
        if mags is not None:
            mags = np.ascontiguousarray(mags[:cap], dtype=np.float64)

    if len(stars_xyz) < dimquads:
        raise ValueError(f'Catalog yielded only {len(stars_xyz)} valid stars '
                         f'(< dimquads={dimquads}).')

    return _build_index_from_xyz(stars_xyz, float(scale_l_arcmin), float(scale_u_arcmin), magnitudes=mags,
                                 dimquads=dimquads, max_quads_per_star=max_quads_per_star, max_quads=max_quads,
                                 index_id=index_id, allsky=False, use_c=use_c)


def _plan_scale_bands(scale_bounds_arcmin: tuple[float, float] | None, radius_deg: float,
                      n_scales: int | None = None) -> tuple[float, float, list[tuple[float, float]]]:
    """Partition local quad scale bounds into disjoint geometric intervals."""
    if scale_bounds_arcmin is not None:
        s_min = float(scale_bounds_arcmin[0])
        s_max = float(scale_bounds_arcmin[1])
    else:
        diam_arcmin = 2.0 * float(radius_deg) * 60.0
        s_min = max(0.5, 0.08 * diam_arcmin)
        s_max = max(s_min * 1.5, 0.85 * diam_arcmin)

    if s_min <= 0.0 or s_max <= s_min:
        raise ValueError(f'Require 0 < s_min < s_max, got ({s_min}, {s_max}).')

    if n_scales is not None:
        k_bands = max(1, int(n_scales))
    else:
        ratio = s_max / s_min
        if ratio <= 2.5:
            k_bands = 1
        elif ratio <= 5.0:
            k_bands = 2
        elif ratio <= 12.0:
            k_bands = 3
        else:
            k_bands = 4

    s_min_rad = float(np.radians(s_min / 60.0))
    s_max_rad = float(np.radians(s_max / 60.0))
    edges = np.geomspace(s_min_rad, s_max_rad, k_bands + 1)

    # Disjoint half-open chord windows ensure large backbones in one tier cannot
    # saturate per-star quotas for smaller tiers without duplicating border quads.
    bands: list[tuple[float, float]] = []
    for b_idx in range(k_bands):
        lo_rad = float(edges[b_idx]) * (1.0 + 1e-12 if b_idx > 0 else 1.0)
        hi_rad = float(edges[b_idx + 1])
        bands.append((lo_rad, hi_rad))
    return s_min_rad, s_max_rad, bands


def _plan_brightness_steps(n_avail: int, max_stars: int | None, brightness_steps: Sequence[int] | None,
                           dimquads: int) -> list[int]:
    """Compute strictly ascending bright-star cohort sizes for stepped extraction."""
    cap = n_avail if max_stars is None else min(n_avail, int(max_stars))
    if cap < dimquads:
        return []

    raw_steps = ((60, 150, 400) if brightness_steps is None else tuple(brightness_steps))
    planned = sorted({min(cap, max(dimquads, int(step))) for step in raw_steps})
    if not planned or planned[-1] < cap:
        planned.append(cap)
    return planned


def _extract_step_quads(xyz_tier: NDArray[np.float64], prev_k: int, scale_bands: list[tuple[float, float]],
                        dimquads: int, max_quads_per_star: int, band_budget: int,
                        use_c: bool) -> tuple[NDArray[np.int32], NDArray[np.float64]] | None:
    """Extract novel quads across disjoint scale windows for one star cohort."""
    code_dim = 2 if dimquads == 3 else 4
    step_quads: list[NDArray[np.int32]] = []
    step_codes: list[NDArray[np.float64]] = []

    for lo_rad, hi_rad in scale_bands:
        # Convert angular scale edges to 3D unit-sphere chord lengths.
        chord_l = float(2.0 * np.sin(0.5 * lo_rad))
        chord_u = float(2.0 * np.sin(0.5 * hi_rad))
        q_band, c_band = build_sky_quads_dispatch(xyz_tier, chord_l, chord_u, dimquads=dimquads,
                                                  max_quads_per_star=max_quads_per_star, max_quads=band_budget,
                                                  use_c=use_c, py_fallback=_build_sky_quads_python)
        if len(q_band) == 0:
            continue

        # Quads whose maximum star index is below `prev_k` were already emitted
        # in an earlier brighter step; keep only quads introducing newer stars.
        if prev_k > 0:
            novel = q_band.max(axis=1) >= prev_k
            if not np.any(novel):
                continue
            q_band = q_band[novel]
            c_band = c_band[novel]

        step_quads.append(q_band)
        step_codes.append(c_band)

    if not step_quads:
        return None
    if len(step_quads) == 1:
        return step_quads[0], step_codes[0]
    return np.vstack(step_quads), np.vstack(step_codes).reshape(-1, code_dim)


def iter_catalog_quad_steps(center: (SkyCoord | str | bytes | tuple[float | str, float | str] | NDArray[np.float64]),
                            radius_deg: float, *, catalog: str | Callable[..., Any] | Any = 'gaiadr3',
                            band: str | list[str] | None = None, max_mag: float | None = None, max_stars: int = 400,
                            brightness_steps: Sequence[int] | None = None, obstime: Time | str | None = None,
                            scale_bounds_arcmin: tuple[float, float] | None = None, n_scales: int | None = None,
                            dimquads: int = 4, max_quads_per_star: int = 32, max_quads: int = 100_000,
                            catalog_kwargs: dict[str, Any] | None = None, use_c: bool = True) -> Iterator[CatalogIndex]:
    """Yield incremental bright-first :class:`CatalogIndex` tiers from a catalog.

    Extracts quads progressively from brightest star cohorts across geometric
    scale windows while keeping all catalog stars available via shared zero-copy
    arrays and original catalog row mappings for verification and WCS refinement.

    Parameters
    ----------
    center
        Cone center accepted by
        :func:`~astropop.astrometry.core.query_astropop_catalog`.
    radius_deg
        Local catalog search radius in degrees.
    catalog
        Catalog provider name, pre-loaded ``SourcesCatalog``, or custom query callable.
    band
        Photometric filter(s) requested from the catalog service.
    max_mag
        Faint magnitude cutoff forwarded to source filtering.
    max_stars
        Maximum brightest catalog stars included in quad generation (all valid
        catalog stars remain available for verification and refits).
    brightness_steps
        Progressive star counts evaluated brightest-first (defaults to
        ``(60, 150, 400)`` truncated to ``min(len(catalog), max_stars)``).
    obstime
        Observation epoch for proper-motion propagation before quad generation.
    scale_bounds_arcmin
        Explicit ``(min_arcmin, max_arcmin)`` quad scale bounds; inferred from
        ``radius_deg`` when omitted.
    n_scales
        Number of disjoint geometric scale windows used internally to balance
        small and large quads.
    dimquads
        Asterism vertex count (``3`` for triangles, ``4`` for quads).
    max_quads_per_star
        Maximum quads generated per anchor star inside each scale window.
    max_quads
        Total quad budget across scale windows per brightness step.
    catalog_kwargs
        Extra keyword arguments passed to the online catalog query.
    use_c
        Enable compiled C++17/OpenMP quad builder when available.

    Yields
    ------
    CatalogIndex
        Lightweight star/quad tier (``metadata=None``) for this cohort.

    Raises
    ------
    ValueError
        If ``dimquads``, ``scale_bounds_arcmin``, or star count is invalid.
    RuntimeError
        If all brightness steps yield zero valid quads.
    """
    if dimquads not in (3, 4):
        raise ValueError('dimquads must be 3 or 4.')

    # Query catalog once and extract sorted stars keeping original table row indices.
    sources = query_astropop_catalog(center, float(radius_deg), catalog=catalog, band=band, max_mag=max_mag,
                                     **(catalog_kwargs or {}))
    stars_xyz, mags, row_map = _prepare_catalog_stars(sources, band=band, max_mag=max_mag, obstime=obstime,
                                                      center=center, radius_deg=radius_deg)
    if len(stars_xyz) < dimquads:
        raise ValueError(f'Catalog yielded only {len(stars_xyz)} valid stars '
                         f'(< dimquads={dimquads}).')

    # Plan balanced disjoint scale windows and ascending brightness cohort sizes.
    s_min_rad, s_max_rad, scale_bands = _plan_scale_bands(scale_bounds_arcmin, float(radius_deg), n_scales)
    steps = _plan_brightness_steps(len(stars_xyz), max_stars, brightness_steps, dimquads)
    band_budget = max(1, int(max_quads) // len(scale_bands)) if max_quads else 0

    # Share one spatial star tree lazily across steps so verification never
    # allocates duplicate radius-tree structures over the same catalog stars.
    shared_star_tree = RadiusKDTree(stars_xyz) if len(stars_xyz) > 0 else None
    prev_k = 0
    emitted_any = False

    for step_k in steps:
        xyz_tier = np.ascontiguousarray(stars_xyz[:step_k], dtype=np.float64)
        extracted = _extract_step_quads(xyz_tier, prev_k, scale_bands, dimquads, max_quads_per_star, band_budget, use_c)
        prev_k = step_k
        if extracted is None:
            continue

        quads_arr, codes_arr = extracted
        emitted_any = True
        cq = CatalogIndex(stars_xyz=stars_xyz, quads=quads_arr, codes=codes_arr, dimquads=dimquads,
                          scale_l_rad=s_min_rad, scale_u_rad=s_max_rad, magnitudes=mags, star_row_map=row_map,
                          catalog=sources if hasattr(sources, 'skycoord') else None)
        cq._star_tree = shared_star_tree
        yield cq

    if not emitted_any:
        raise RuntimeError('Local catalog quad generator produced 0 quads; try increasing '
                           'radius_deg/max_stars or widening scale_bounds_arcmin.')


def build_catalog_quads(center: (SkyCoord | str | bytes | tuple[float | str, float | str] | NDArray[np.float64]),
                        radius_deg: float, *, catalog: str | Callable[..., Any] | Any = 'gaiadr3',
                        band: str | list[str] | None = None, max_mag: float | None = None, max_stars: int = 400,
                        brightness_steps: Sequence[int] | None = None, obstime: Time | str | None = None,
                        scale_bounds_arcmin: tuple[float, float] | None = None, n_scales: int | None = None,
                        dimquads: int = 4, max_quads_per_star: int = 32, max_quads: int = 100_000,
                        catalog_kwargs: dict[str, Any] | None = None, use_c: bool = True) -> CatalogIndex:
    """Build consolidated local :class:`CatalogIndex` directly from a catalog.

    Executes bright-stars-first stepped extraction across balanced scale windows
    and returns a single lightweight :class:`CatalogIndex` referencing the original
    catalog table without creating any FITS files or ``IndexMetadata``.

    Parameters
    ----------
    center
        Cone center accepted by
        :func:`~astropop.astrometry.core.query_astropop_catalog`.
    radius_deg
        Local catalog search radius in degrees.
    catalog
        Catalog provider name, pre-loaded ``SourcesCatalog``, or query callable.
    band
        Photometric filter(s) requested from the catalog service.
    max_mag
        Faint magnitude cutoff.
    max_stars
        Maximum brightest stars used for quad generation.
    brightness_steps
        Progressive bright-star counts merged in brightest-first tier order.
    obstime
        Observation epoch for proper-motion propagation.
    scale_bounds_arcmin
        Explicit ``(min_arcmin, max_arcmin)`` quad scale span.
    n_scales
        Number of internal disjoint geometric scale windows.
    dimquads
        Asterism vertex count (``3`` or ``4``).
    max_quads_per_star
        Maximum anchor emissions per scale window per step.
    max_quads
        Global cap on quads retained per brightness step (applied to total
        merged output if exceeded).
    catalog_kwargs
        Extra keyword arguments forwarded to the catalog query.
    use_c
        Enable compiled C++17/OpenMP quad builder when available.

    Returns
    -------
    CatalogIndex
        Index ready for :class:`~astropop.astrometry.QuadHashSolver`.
    """
    steps = list(
        iter_catalog_quad_steps(center=center, radius_deg=radius_deg, catalog=catalog, band=band, max_mag=max_mag,
                                max_stars=max_stars, brightness_steps=brightness_steps, obstime=obstime,
                                scale_bounds_arcmin=scale_bounds_arcmin, n_scales=n_scales, dimquads=dimquads,
                                max_quads_per_star=max_quads_per_star, max_quads=max_quads,
                                catalog_kwargs=catalog_kwargs, use_c=use_c))
    if len(steps) == 1:
        return steps[0]

    first = steps[0]
    quads_all = np.vstack([step.quads for step in steps])
    codes_all = np.vstack([step.codes for step in steps])
    if max_quads and len(quads_all) > int(max_quads):
        quads_all = np.ascontiguousarray(quads_all[:int(max_quads)])
        codes_all = np.ascontiguousarray(codes_all[:int(max_quads)])

    merged = CatalogIndex(stars_xyz=first.stars_xyz, quads=quads_all, codes=codes_all, dimquads=first.dimquads,
                          scale_l_rad=first.scale_l_rad, scale_u_rad=first.scale_u_rad, magnitudes=first.magnitudes,
                          star_row_map=first.star_row_map, catalog=first.catalog)
    merged._star_tree = first._star_tree
    return merged
