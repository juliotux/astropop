"""Quad-hash plate solver supporting catalog asterisms and TAN+SIP refinement."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS
from numpy.typing import ArrayLike, NDArray

from ..core.backend import evaluate_astrometry_hypotheses_dispatch, has_kernel
from ..core.catalogs import query_astropop_catalog
from ..core.deadline import check_deadline
from ..core.geometry import (Transform2D, center_to_xyz, fit_similarity, gnomonic_deproject, gnomonic_project,
                             radec_to_xyz, world_plane_project)
from ..core.profiling import counter, measured
from ..core.types import AstrometrySolution, BaseAstrometrySolver
from ..core.validation import image_shape as validate_image_shape
from ..core.validation import integer, points, positive_scalar, vector
from ..core.validation import scale_bounds as validate_scale_bounds
from ..core.wcs import compute_wcs_residuals, fit_tan_wcs, tweak_wcs
from ..core.wcs.utils import linear_matrix, make_tan_wcs
from ..core.wcs.verification import score_wcs
from .asterisms import extract_quads, flip_quads_with_indices
from .index import CatalogIndex, read_index_metadata
from .index_builder import _prepare_catalog_stars, iter_catalog_quad_steps
from .store import IndexStore
from .verify import BayesianVerifier, VerificationResult

__all__ = ['QuadHashSolver']


def _fit_fast_tan_trial(px_q: NDArray[np.float64], sky_q: NDArray[np.float64], crpix0: tuple[float, float],
                        q_center: NDArray[np.float64],
                        allow_reflection: bool) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Fit a fast 2-pass trial TAN projection without constructing ``astropy.wcs.WCS``.

    Parameters
    ----------
    px_q
        Detected 0-based pixel coordinates of the quad vertices.
    sky_q
        Matched catalog ICRS unit vectors for the same vertices.
    crpix0
        Zero-based image center tangent reference pixel.
    q_center
        Initial tangent point guess on the unit sphere (quad centroid).
    allow_reflection
        Whether parity flips are allowed during the similarity step.

    Returns
    -------
    crval_xyz : ndarray of float64, shape (3,)
        Re-centered tangent unit vector corresponding to ``crpix0``.
    cd_rad : ndarray of float64, shape (2, 2)
        Linear pixel-to-tangent-radian matrix.
    cd_inv_rad : ndarray of float64, shape (2, 2)
        Inverse linear matrix mapping tangent radians to pixel offsets.
    """
    uv = px_q - np.asarray(crpix0, dtype=np.float64)
    tangent_pt = q_center / np.linalg.norm(q_center)
    cd_rad = np.eye(2, dtype=np.float64)

    # Two iterations shift CRVAL from the quad centroid to crpix0, removing
    # first-order gnomonic projection skew before full-field verification.
    for _ in range(2):
        world_rad = world_plane_project(sky_q, tangent_pt)
        sim = fit_similarity(uv, world_rad, allow_reflection=allow_reflection)
        offset_en = np.array(sim.translation, dtype=np.float64)
        cd_rad = sim.matrix[:2, :2]
        tangent_pt = gnomonic_deproject(np.array([-offset_en[0], offset_en[1]], dtype=np.float64), tangent_pt)

    return tangent_pt, cd_rad, np.linalg.inv(cd_rad)


def _project_fast_tan(sky_xyz: NDArray[np.float64], crval_xyz: NDArray[np.float64], cd_inv_rad: NDArray[np.float64],
                      crpix0: tuple[float, float]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project sky unit vectors to 0-based pixels under fast trial TAN parameters."""
    world_rad = world_plane_project(sky_xyz, crval_xyz)
    uv = world_rad @ cd_inv_rad.T
    return uv[:, 0] + crpix0[0], uv[:, 1] + crpix0[1]


class QuadHashSolver(BaseAstrometrySolver):
    """Plate solver using geometric hashes of three- or four-star patterns.

    Uses :class:`~astropop.astrometry.quadhash.CatalogIndex` tables built
    from FITS files, directories or local star catalogs without reading
    all-sky tiling headers during calibration.

    Parameters
    ----------
    indexes
        Pre-built ``CatalogIndex`` tables, FITS index file paths or an
        index directory. Path inputs can share a caller-owned ``index_store``.
    catalog
        Catalog provider name, pre-fetched ``SourcesCatalog``, or query callable
        used by :meth:`solve_field` and :meth:`check_wcs` when no FITS/in-memory
        indexes are supplied.
    band
        Photometric band(s) requested during catalog queries and sorting.
    catalog_kwargs
        Extra keyword arguments forwarded to the catalog query backend.
    max_catalog_stars
        Maximum brightest catalog stars used when building on-the-fly quads.
    brightness_steps
        Progressive bright-star cohorts tested before including dimmer stars.
    scale_bounds_arcmin
        Explicit quad separation bounds in arcminutes for catalog quad building.
    n_scales
        Number of disjoint geometric scale windows when building catalog quads.
    dimquads
        Asterism vertex count used when building on-the-fly catalog quads.
    max_quads_per_star
        Maximum quad emissions per anchor star per scale window.
    max_catalog_quads
        Global quad budget across scale windows per brightness step.
    code_tol
        Euclidean search radius in normalized 2D/4D geometric hash code space.
    pixel_error
        Expected 1-sigma astrometric uncertainty in pixels passed to
        :class:`~astropop.astrometry.quadhash.BayesianVerifier`.
    distractor_frac
        Prior probability that a detected field source is uncatalogued.
    log_odds_threshold
        Early-stop Bayesian log-odds acceptance threshold.
    max_stars
        Nominal search depth cap on the brightest field stars for quad extraction.
    max_quads
        Maximum field quads extracted per search depth tier.
    use_c
        Dispatch quad extraction, hypothesis scoring, and verification to
        C++17/OpenMP kernels when available.
    index_store
        Caller-owned bounded cache of immutable FITS data and lazy SciPy trees.
        Solvers lease path inputs until :meth:`close`; prebuilt CatalogIndex
        objects remain caller-owned. Use the solver as a context manager to
        release leases promptly. The store must outlive its solvers.
    cache
        Optional trusted local SciPy tree-cache directory for FITS path inputs.
        ``True`` selects the user cache. A resident store hit avoids restoration;
        Disk hits may reuse checked canonical arrays as well as SciPy trees;
        resident hits avoid their source metadata, hashing and restoration.

    Attributes
    ----------
    indexes : list of CatalogIndex
        Loaded FITS or in-memory ``CatalogIndex`` tables searched by
        :meth:`solve_field`.
    catalog : str, SourcesCatalog, callable, or None
        Configured catalog source for on-the-fly regional solving and
        verification.
    band : str, list of str, or None
        Photometric band(s) forwarded to catalog queries.
    catalog_kwargs : dict or None
        Extra keyword options forwarded to catalog queries.
    max_catalog_stars : int
        Maximum brightest catalog stars retained per solve.
    brightness_steps : sequence of int or None
        Bright-star cohorts for stepped catalog quad generation.
    scale_bounds_arcmin : tuple of (float, float) or None
        Explicit quad separation bounds for catalog indexing.
    n_scales : int or None
        Disjoint scale window count for catalog indexing.
    dimquads : int
        Asterism vertex count for catalog quad construction.
    max_quads_per_star : int
        Per-anchor quad budget for catalog quad construction.
    max_catalog_quads : int
        Global quad budget per brightness step for catalog indexing.
    code_tol : float
        Geometric hash matching radius.
    pixel_error : float
        1-sigma astrometric noise estimate in pixels.
    distractor_frac : float
        Distractor fraction prior.
    log_odds_threshold : float
        Bayesian verification acceptance threshold.
    max_stars : int
        Nominal star depth cap.
    max_quads : int
        Maximum field quads extracted per tier.
    use_c : bool
        Whether compiled native acceleration is enabled.
    verifier : BayesianVerifier
        Verifier instance shared across hypothesis and final model scoring.
    """

    def __init__(self, indexes: (Sequence[CatalogIndex | str | Path] | CatalogIndex | str | Path) = (), *,
                 catalog: str | Callable[..., Any] | Any | None = None, band: str | list[str] | None = None,
                 catalog_kwargs: dict[str, Any] | None = None, max_catalog_stars: int = 400,
                 brightness_steps: Sequence[int] | None = None, scale_bounds_arcmin: tuple[float, float] | None = None,
                 n_scales: int | None = None, dimquads: int = 4, max_quads_per_star: int = 32,
                 max_catalog_quads: int = 100_000, code_tol: float = 0.015, pixel_error: float = 1.5,
                 distractor_frac: float = 0.25, log_odds_threshold: float = 20.0, max_stars: int = 60,
                 max_quads: int = 250_000, use_c: bool = True, index_store: IndexStore | None = None,
                 cache: bool | str | Path = False) -> None:
        self.indexes: list[CatalogIndex] = []
        self._index_store = index_store
        self._index_cache = cache
        self._index_leases = []
        self._closed = False
        if isinstance(indexes, (str, Path)):
            path = Path(indexes)
            if path.is_dir():
                paths = sorted(path.glob('index-*.fits'))
                if not paths:
                    raise FileNotFoundError(f'No index files in {path}')
                for candidate in paths:
                    self.add_index(candidate)
            else:
                self.add_index(path)
        elif isinstance(indexes, CatalogIndex):
            self.add_index(indexes)
        else:
            for ref in indexes:
                self.add_index(ref)

        self.catalog = catalog
        self.band = band
        self.catalog_kwargs = (dict(catalog_kwargs) if catalog_kwargs is not None else None)
        self.max_catalog_stars = integer(max_catalog_stars, 'max_catalog_stars', minimum=3)
        self.brightness_steps = (None if brightness_steps is None else tuple(brightness_steps))
        self.scale_bounds_arcmin = scale_bounds_arcmin
        self.n_scales = n_scales
        self.dimquads = integer(dimquads, 'dimquads', minimum=3)
        self.max_quads_per_star = integer(max_quads_per_star, 'max_quads_per_star')
        self.max_catalog_quads = integer(max_catalog_quads, 'max_catalog_quads')

        self.code_tol = positive_scalar(code_tol, 'code_tol')
        self.pixel_error = float(pixel_error)
        self.distractor_frac = float(distractor_frac)
        self.log_odds_threshold = float(log_odds_threshold)
        self.max_stars = integer(max_stars, 'max_stars', minimum=3)
        self.max_quads = integer(max_quads, 'max_quads')
        self.use_c = bool(use_c)
        self.verifier = BayesianVerifier(pixel_error=self.pixel_error, distractor_frac=self.distractor_frac,
                                         log_odds_threshold=self.log_odds_threshold, use_c=self.use_c)

    def add_index(self, ref: CatalogIndex | str | Path) -> None:
        """Append a ``CatalogIndex`` instance or load one from a FITS path.

        Parameters
        ----------
        ref
            Unified star/quad table or FITS index file path.
        """
        if self._closed:
            raise RuntimeError('QuadHashSolver is closed')
        lease = None
        if isinstance(ref, (str, Path)):
            if self._index_store is None:
                loaded = CatalogIndex.from_fits(ref, cache=self._index_cache)
            else:
                lease = self._index_store.acquire(ref, cache=self._index_cache)
                loaded = lease.index
        else:
            loaded = ref
        self.indexes.append(loaded)
        self._index_leases.append(lease)

    def close(self) -> None:
        """Release resident index leases; a closed solver cannot be reused."""
        for lease in self._index_leases:
            if lease is not None:
                lease.close()
        self._index_leases.clear()
        self.indexes.clear()
        self._closed = True

    def __enter__(self) -> QuadHashSolver:
        if self._closed:
            raise RuntimeError('QuadHashSolver is closed')
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @classmethod
    def from_paths(cls, paths: Sequence[str | Path], *, cache: bool | str | Path = False,
                   **solver_kwargs: Any) -> QuadHashSolver:
        """Construct a solver by loading one or more FITS index files.

        Parameters
        ----------
        paths
            FITS index file paths loaded with
            :meth:`~astropop.astrometry.quadhash.CatalogIndex.from_fits`.
        cache
            Persist the code and star trees as described in
            :meth:`~astropop.astrometry.quadhash.CatalogIndex.from_fits`.
        **solver_kwargs
            Keyword arguments forwarded to :class:`QuadHashSolver`.

        Returns
        -------
        QuadHashSolver
            Solver populated with loaded ``CatalogIndex`` tables.
        """
        return cls(indexes=paths, cache=cache, **solver_kwargs)

    @classmethod
    def from_directory(cls, directory: str | Path, *, pattern: str = 'index-*.fits',
                       scale_bounds_arcmin: tuple[float, float] | None = None,
                       center_hint_deg: tuple[float, float] | None = None, radius_deg: float | None = None,
                       cache: bool | str | Path = False, **solver_kwargs: Any) -> QuadHashSolver:
        """Load filtered FITS indexes from ``directory`` via ``CatalogIndex``.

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
            Persist the code and star trees as described in
            :meth:`~astropop.astrometry.quadhash.CatalogIndex.from_fits`.
        **solver_kwargs
            Additional options forwarded to :class:`QuadHashSolver`.

        Returns
        -------
        QuadHashSolver
            Solver populated with compatible ``CatalogIndex`` tables.
        """
        paths = sorted(Path(directory).glob(pattern))
        if not paths:
            raise FileNotFoundError(f'No index files matching {pattern!r} in {directory}')
        solver = cls(cache=cache, **solver_kwargs)
        hint = None if center_hint_deg is None else radec_to_xyz(*center_hint_deg)
        radius = np.radians(15.0 if radius_deg is None else radius_deg)
        from .decoded_cache import overlaps
        from .index import _default_cache_dir
        cache_dir = _default_cache_dir() if cache is True else (Path(cache) if cache else None)
        try:
            for path in paths:
                meta = None
                if scale_bounds_arcmin is not None or (hint is not None and cache_dir is not None):
                    meta = read_index_metadata(path)
                if scale_bounds_arcmin is not None:
                    low, high = np.radians(np.asarray(scale_bounds_arcmin) / 60.0)
                    if meta.scale_u_rad < low or meta.scale_l_rad > high:
                        continue
                if hint is not None and meta is not None and not overlaps(path, cache_dir, hint, radius,
                                                                          allsky=meta.allsky):
                    counter('index.preselected_out')
                    continue
                solver.add_index(path)
                if hint is not None and not solver.indexes[-1].covers_region(hint, radius):
                    solver.indexes.pop()
                    lease = solver._index_leases.pop()
                    if lease is not None:
                        lease.close()
            if not solver.indexes:
                raise RuntimeError(f'No indexes in {directory} matched requested scale/region constraints.')
            return solver
        except BaseException:
            solver.close()
            raise

    @classmethod
    def from_catalog(cls, center: (SkyCoord | str | bytes
                                   | tuple[float | str, float | str] | NDArray[np.float64]), radius_deg: float, *,
                     catalog: str | Callable[..., Any] | Any = 'gaiadr3', band: str | list[str] | None = None,
                     max_mag: float | None = None, max_stars: int = 400, brightness_steps: Sequence[int] | None = None,
                     obstime: Time | str | None = None, scale_bounds_arcmin: tuple[float, float] | None = None,
                     n_scales: int | None = None, dimquads: int = 4, max_quads_per_star: int = 32,
                     max_quads: int = 100_000, catalog_kwargs: dict[str, Any] | None = None,
                     **solver_kwargs: Any) -> QuadHashSolver:
        """Create a local solver directly from a star catalog via ``CatalogIndex``.

        Parameters
        ----------
        center
            Cone search pointing center.
        radius_deg
            Search radius around ``center`` in degrees.
        catalog
            Catalog name, pre-fetched ``SourcesCatalog``, or custom query callable.
        band
            Photometric band(s) requested from the catalog service.
        max_mag
            Faint magnitude cutoff.
        max_stars
            Maximum brightest stars used for quad extraction.
        brightness_steps
            Progressive bright-star cohorts prioritized in quad extraction.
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
            Extra keyword arguments passed to the online catalog query.
        **solver_kwargs
            Additional keyword arguments forwarded to :class:`QuadHashSolver`.

        Returns
        -------
        QuadHashSolver
            Solver loaded with a local catalog-backed ``CatalogIndex``.
        """
        idx = CatalogIndex.from_catalog(center=center, radius_deg=radius_deg, catalog=catalog, band=band,
                                        max_mag=max_mag, max_stars=max_stars, brightness_steps=brightness_steps,
                                        obstime=obstime, scale_bounds_arcmin=scale_bounds_arcmin, n_scales=n_scales,
                                        dimquads=dimquads, max_quads_per_star=max_quads_per_star, max_quads=max_quads,
                                        catalog_kwargs=catalog_kwargs, use_c=bool(solver_kwargs.get('use_c', True)))
        return cls(indexes=[idx], **solver_kwargs)

    def _prepare_field_inputs(
        self, image_xy: ArrayLike, fluxes: ArrayLike | None, pos_err_px: ArrayLike | None, depths: Sequence[int] | None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32], NDArray[np.float64] | None, list[int]]:
        """Validate coordinates, sort brightest-first, and plan search depths."""
        pts_orig = points(image_xy, 'image_xy', min_count=3)
        n_total = len(pts_orig)

        if fluxes is not None:
            flx = np.asarray(fluxes, dtype=np.float64)
            if flx.shape != (n_total,):
                raise ValueError('fluxes must match length of image_xy.')
            order_map = np.argsort(-np.nan_to_num(flx, nan=-np.inf), kind='mergesort').astype(np.int32)
        else:
            order_map = np.arange(n_total, dtype=np.int32)

        pts_all = pts_orig[order_map]
        weights_all = None
        if pos_err_px is not None:
            perr = vector(pos_err_px, n_total, 'pos_err_px', positive=True)
            weights_all = 1.0 / (np.clip(perr[order_map], 1e-3, None)**2)

        if depths is None:
            deep_cap = min(n_total, max(self.max_stars, 90))
            mid_cap = min(n_total, self.max_stars)
            tiers = [d for d in (25, mid_cap, deep_cap) if d <= n_total]
            depth_tiers = sorted(set(tiers)) if n_total > 30 else [n_total]
        else:
            depth_tiers = sorted({min(n_total, max(3, int(d))) for d in depths})

        if not depth_tiers:
            raise ValueError('depths must contain at least one search depth.')
        return pts_orig, pts_all, order_map, weights_all, depth_tiers

    def _evaluate_quad_hypothesis(self, cq: CatalogIndex, f_pts_q: NDArray[np.float64], ab_px: float,
                                  rq_stars: NDArray[np.int32], p_mode: str, pts_all: NDArray[np.float64],
                                  image_shape: tuple[int, int], crpix0: tuple[float, float], s_lo_rad: float,
                                  s_hi_rad: float, hint_xyz: NDArray[np.float64] | None, cos_hint: float,
                                  max_ref_verify: int) -> dict[str, Any] | None:
        """Evaluate one matched field-to-catalog quad hypothesis in pure Python."""
        r_xyz_q = cq.stars_xyz[rq_stars]

        # Reject catalog quads whose backbone midpoint falls outside the
        # user-supplied center cone before running any tangent projections.
        if hint_xyz is not None:
            q_mid = 0.5 * (r_xyz_q[0] + r_xyz_q[1])
            q_norm = float(np.linalg.norm(q_mid))
            if q_norm > 0.0 and float(np.dot(q_mid / q_norm, hint_xyz)) < cos_hint:
                return None

        # Check the implied pixel scale from the AB backbone chord against bounds.
        ab_chord = float(np.linalg.norm(r_xyz_q[1] - r_xyz_q[0]))
        trial_scale_rad = 2.0 * np.arcsin(min(1.0, 0.5 * ab_chord)) / ab_px
        if trial_scale_rad < 0.85 * s_lo_rad or trial_scale_rad > 1.15 * s_hi_rad:
            return None

        # Fit a 2D similarity on the quad tangent plane to reject distorted hits.
        q_center = r_xyz_q.mean(axis=0)
        q_center /= np.linalg.norm(q_center)
        r_tan_q = gnomonic_project(r_xyz_q, q_center)
        sim: Transform2D = fit_similarity(f_pts_q, r_tan_q, allow_reflection=(p_mode == 'flipped'))
        pred_tan = sim.apply(f_pts_q)
        q_res_px = float(np.sqrt(np.mean(np.sum((pred_tan - r_tan_q)**2, axis=1))) / max(sim.scale, 1e-12))
        if q_res_px > max(6.0, 4.0 * self.pixel_error):
            return None

        # Promote the quad similarity to a fast image-centered TAN trial WCS.
        ny, nx = image_shape
        diag_px = float(np.hypot(nx, ny))
        m_trial, cd_trial, cd_inv_trial = _fit_fast_tan_trial(f_pts_q, r_xyz_q, crpix0, q_center, allow_reflection=True)

        # Search a 0.65 * diag radius so field corners under rotation and TAN
        # distortion remain inside the cone before projecting into pixel bounds.
        ref_ids, ref_xyz = cq.cone_search(m_trial, 0.65 * diag_px * trial_scale_rad)
        if len(ref_ids) > max_ref_verify:
            ref_ids = ref_ids[:max_ref_verify]
            ref_xyz = ref_xyz[:max_ref_verify]

        # Keep catalog stars falling inside the image bounds (with 15px margin)
        # and score the trial projection with the Bayesian log-odds verifier.
        rx, ry = _project_fast_tan(ref_xyz, m_trial, cd_inv_trial, crpix0)
        in_box = (np.isfinite(rx)
                  & np.isfinite(ry)
                  & (rx >= -15.0)
                  & (rx <= nx + 15.0)
                  & (ry >= -15.0)
                  & (ry <= ny + 15.0))
        if not np.any(in_box):
            return None

        ref_px_box = np.column_stack([rx[in_box], ry[in_box]])
        ver = self.verifier.score(ref_px_box, pts_all, image_area=float(ny * nx), n_ref_in_field=len(ref_px_box))
        if ver.n_matched < min(len(pts_all), max(6, cq.dimquads + 2)):
            return None

        return {
            'ver': ver,
            'ref_ids': ref_ids[in_box],
            'ref_xyz': ref_xyz[in_box],
            'catalog_quads': cq,
            'm_trial': m_trial,
            'cd_trial': cd_trial,
            'parity': -1 if np.linalg.det(cd_trial) < 0 else 1}

    @measured('solver.quad_extraction')
    def _get_field_quads(
        self, cq: CatalogIndex, pts_quad: NDArray[np.float64], diag_px: float, s_lo_rad: float, s_hi_rad: float,
        deadline: float | None,
        quad_cache: dict[tuple[int, float, float], tuple[NDArray[np.int32], NDArray[np.float64]]] | None
    ) -> tuple[NDArray[np.int32], NDArray[np.float64]] | None:
        """Compute pixel diameter bounds and return cached or newly extracted quads."""
        if len(pts_quad) < cq.dimquads or cq.n_quads == 0:
            return None
        if not cq.scale_compatible(0.15 * diag_px * s_lo_rad, 1.2 * diag_px * s_hi_rad):
            return None

        # Convert index physical scale bounds [rad] into image pixel diameter limits.
        min_diam_px = (cq.scale_l_rad / max(s_hi_rad, 1e-12)) * 0.85
        max_diam_px = min(1.15 * diag_px, (cq.scale_u_rad / max(s_lo_rad, 1e-12)) * 1.15)
        if max_diam_px < max(min_diam_px, 4.0):
            return None

        check_deadline(deadline)
        cache_key = (cq.dimquads, min_diam_px, max_diam_px)
        cached = None if quad_cache is None else quad_cache.get(cache_key)
        if cached is not None:
            counter('quads.cache_hits')
            return cached

        counter('quads.extractions')
        f_quads, f_codes = extract_quads(pts_quad, min_diam=min_diam_px, max_diam=max_diam_px, dimquads=cq.dimquads,
                                         max_quads=self.max_quads, circle_cut=True, use_c=self.use_c, deadline=deadline)
        if quad_cache is not None:
            quad_cache[cache_key] = (f_quads, f_codes)
        counter('quads.generated', len(f_quads))
        return f_quads, f_codes

    @measured('solver.hypotheses')
    def _evaluate_parity_batch(self, cq: CatalogIndex, pts_quad: NDArray[np.float64], pts_all: NDArray[np.float64],
                               q_indices: NDArray[np.int32], hits: list[NDArray[np.intp]], batch_start: int,
                               image_shape: tuple[int, int], crpix0: tuple[float,
                                                                           float], s_lo_rad: float, s_hi_rad: float,
                               hint_xyz: NDArray[np.float64] | None, cos_hint: float, p_mode: str, max_ref_verify: int,
                               min_req_matches: int, deadline: float | None, best_cand: dict[str, Any] | None,
                               best_log_odds: float) -> tuple[dict[str, Any] | None, float, bool]:
        """Score one batch of matched quad codes via C++ or Python fallback."""
        ny, nx = image_shape

        def _py_eval_batch() -> bool:
            nonlocal best_cand, best_log_odds
            for fq_i, ref_q_list in enumerate(hits, batch_start):
                check_deadline(deadline)
                if not len(ref_q_list):
                    continue
                f_pts_q = pts_quad[q_indices[fq_i]]
                ab_px = float(np.linalg.norm(f_pts_q[1] - f_pts_q[0]))
                if ab_px <= 0.0:
                    continue
                for rq_i in ref_q_list:
                    check_deadline(deadline)
                    cand = self._evaluate_quad_hypothesis(cq, f_pts_q, ab_px, cq.quads[rq_i], p_mode, pts_all,
                                                          image_shape, crpix0, s_lo_rad, s_hi_rad, hint_xyz, cos_hint,
                                                          max_ref_verify)
                    check_deadline(deadline)
                    if cand is not None and cand['ver'].log_odds > best_log_odds:
                        best_cand = cand
                        best_log_odds = cand['ver'].log_odds
                        if best_log_odds >= self.log_odds_threshold:
                            return True
            return False

        used_c, res_c = evaluate_astrometry_hypotheses_dispatch(
            pts_quad=pts_quad, pts_all=pts_all, q_indices=q_indices, stars_xyz=cq.stars_xyz, r_quads=cq.quads,
            hits=hits, batch_start=batch_start, ny=ny, nx=nx, crpix0=crpix0, s_lo_rad=s_lo_rad, s_hi_rad=s_hi_rad,
            pixel_error=self.pixel_error, distractor_frac=self.distractor_frac,
            max_match_sigma=self.verifier.max_match_sigma, log_odds_threshold=self.log_odds_threshold,
            max_ref_verify=max_ref_verify, hint_xyz=hint_xyz, cos_hint=cos_hint, magnitudes=cq.magnitudes,
            allow_reflection=(p_mode == 'flipped'), min_req_matches=min_req_matches, use_c=self.use_c,
            py_fallback=_py_eval_batch)
        check_deadline(deadline)

        if not used_c:
            return best_cand, best_log_odds, bool(res_c)

        if res_c is not None:
            _pk, lo, m_tr, cd_tr, rids_b, rxyz_b, mf, mr, mres = res_c
            if lo > best_log_odds:
                best_log_odds = float(lo)
                best_cand = {
                    'ver':
                    VerificationResult(log_odds=float(lo), n_matched=len(mf), n_distractors=int(len(pts_all) - len(mf)),
                                       n_conflict=0, n_field=len(pts_all), matched_field_idx=mf, matched_ref_idx=mr,
                                       residuals_px=mres),
                    'ref_ids':
                    rids_b,
                    'ref_xyz':
                    rxyz_b,
                    'catalog_quads':
                    cq,
                    'm_trial':
                    m_tr,
                    'cd_trial':
                    cd_tr,
                    'parity':
                    -1 if np.linalg.det(cd_tr) < 0 else 1}
                if best_log_odds >= self.log_odds_threshold:
                    return best_cand, best_log_odds, True
        return best_cand, best_log_odds, False

    def _search_catalog_quads_at_depth(
        self, cq: CatalogIndex, pts_quad: NDArray[np.float64], pts_all: NDArray[np.float64],
        image_shape: tuple[int, int], crpix0: tuple[float, float], s_lo_rad: float, s_hi_rad: float,
        hint_xyz: NDArray[np.float64] | None, cos_hint: float, parity_modes: tuple[str, ...], max_ref_verify: int,
        deadline: float | None, best_cand: dict[str, Any] | None, best_log_odds: float,
        quad_cache: dict[tuple[int, float, float], tuple[NDArray[np.int32], NDArray[np.float64]]] | None = None
    ) -> tuple[dict[str, Any] | None, float]:
        """Extract field quads and search ``cq`` across requested parity modes."""
        ny, nx = image_shape
        extracted = self._get_field_quads(cq, pts_quad, float(np.hypot(nx, ny)), s_lo_rad, s_hi_rad, deadline,
                                          quad_cache)
        check_deadline(deadline)
        if extracted is None or len(extracted[0]) == 0:
            return best_cand, best_log_odds
        f_quads, f_codes = extracted

        batch_sz = (1024 if has_kernel('evaluate_astrometry_hypotheses_c', self.use_c) else 256)
        min_req_matches = min(len(pts_all), max(6, cq.dimquads + 2))

        for p_mode in parity_modes:
            q_indices, q_codes = ((f_quads, f_codes) if p_mode == 'normal' else flip_quads_with_indices(
                f_quads, f_codes, cq.dimquads))
            for start in range(0, len(q_codes), batch_sz):
                check_deadline(deadline)
                hits = cq.query_codes(q_codes[start:start + batch_sz], radius=self.code_tol)
                check_deadline(deadline)
                if not any(hits):
                    continue
                best_cand, best_log_odds, solved = self._evaluate_parity_batch(cq, pts_quad, pts_all, q_indices, hits,
                                                                               start, image_shape, crpix0, s_lo_rad,
                                                                               s_hi_rad, hint_xyz, cos_hint, p_mode,
                                                                               max_ref_verify, min_req_matches,
                                                                               deadline, best_cand, best_log_odds)
                if solved:
                    return best_cand, best_log_odds

        check_deadline(deadline)
        return best_cand, best_log_odds

    @measured('solver.refinement')
    def _select_refined_wcs(
            self, candidates: Sequence[Any], ref_xyz_all: NDArray[np.float64], pts_all: NDArray[np.float64],
            image_shape: tuple[int, int], sip_order: int | None, weights_all: NDArray[np.float64] | None,
            deadline: float | None, *, allow_tweak_failure: bool = False,
            failure_context: str = 'Final WCS verification') -> tuple[Any, VerificationResult, NDArray[np.int32]]:
        """Score candidate WCS models plus a tweaked SIP/TAN pass on one star pool."""
        accepted_wcs = None
        accepted_ver: VerificationResult | None = None
        accepted_ids: NDArray[np.int32] | None = None
        min_matched = min(len(pts_all), 6)
        best_seen_lo = -np.inf

        for candidate in candidates:
            check_deadline(deadline)
            score, ids = score_wcs(candidate, pts_all, ref_xyz_all, image_shape, self.verifier)
            best_seen_lo = max(best_seen_lo, float(score.log_odds))
            check_deadline(deadline)
            if (score.log_odds >= self.log_odds_threshold and score.n_matched >= min_matched
                    and (accepted_ver is None or score.log_odds >= accepted_ver.log_odds)):
                accepted_wcs = candidate
                accepted_ver = score
                accepted_ids = ids

        # Run multi-radius match refinement + optional SIP distortion fit starting
        # from the strongest linear model, then keep it only if it improves score.
        radii = (max(6.0, 4.0 * self.pixel_error), max(3.5, 2.5 * self.pixel_error), max(2.0, 1.5 * self.pixel_error))
        tweak_start = candidates[-1] if accepted_wcs is None else accepted_wcs
        tweaked = None
        try:
            tweaked, _, _ = tweak_wcs(tweak_start, pts_all, ref_xyz_all, image_shape=image_shape, sip_order=sip_order,
                                      inv_order=None if sip_order is None else sip_order + 1, match_radii_px=radii,
                                      sigma_clip=3.0, weights=weights_all, deadline=deadline)
        except ValueError:
            if not allow_tweak_failure:
                raise

        if tweaked is not None:
            check_deadline(deadline)
            score, ids = score_wcs(tweaked, pts_all, ref_xyz_all, image_shape, self.verifier)
            best_seen_lo = max(best_seen_lo, float(score.log_odds))
            check_deadline(deadline)
            if (score.log_odds >= self.log_odds_threshold and score.n_matched >= min_matched
                    and (accepted_ver is None or score.log_odds >= accepted_ver.log_odds)):
                accepted_wcs = tweaked
                accepted_ver = score
                accepted_ids = ids

        if accepted_wcs is None or accepted_ver is None or accepted_ids is None:
            raise RuntimeError(f'{failure_context} failed (best log_odds={best_seen_lo:.2f} '
                               f'< {self.log_odds_threshold:.2f}).')
        return accepted_wcs, accepted_ver, accepted_ids

    @staticmethod
    def _package_solution(accepted_wcs: WCS, accepted_ver: VerificationResult, accepted_ids: NDArray[np.int32],
                          pts_orig: NDArray[np.float64], pts_all: NDArray[np.float64], order_map: NDArray[np.int32],
                          ref_ids_all: NDArray[np.int32], ref_xyz_all: NDArray[np.float64],
                          star_row_map: NDArray[np.int32] | None) -> AstrometrySolution:
        """Map verified indices to caller rows and package ``AstrometrySolution``."""
        local_ref = accepted_ids[accepted_ver.matched_ref_idx]
        matched_f = pts_all[accepted_ver.matched_field_idx]
        matched_xyz = ref_xyz_all[local_ref]

        # Translate indices from working brightness-sorted arrays back to
        # original field detections and (if tracked) original catalog rows.
        matched_field_global = order_map[accepted_ver.matched_field_idx].astype(np.int32)
        matched_ref_global = ref_ids_all[local_ref].astype(np.int32)
        if star_row_map is not None:
            matched_ref_global = star_row_map[matched_ref_global].astype(np.int32)

        rms_px, rms_arcsec, res_px = compute_wcs_residuals(accepted_wcs, matched_f, matched_xyz)
        cd = linear_matrix(accepted_wcs)
        pix_scale_arcsec = float(np.sqrt(abs(np.linalg.det(cd))) * 3600.0)
        return AstrometrySolution(wcs=accepted_wcs, log_odds=float(accepted_ver.log_odds), n_matched=len(matched_f),
                                  n_field=len(pts_orig), n_ref=len(accepted_ids),
                                  matched_field_idx=matched_field_global, matched_ref_idx=matched_ref_global,
                                  residuals_px=res_px, rms_px=float(rms_px), rms_arcsec=float(rms_arcsec),
                                  pixel_scale_arcsec=pix_scale_arcsec, center_ra_deg=float(accepted_wcs.wcs.crval[0]),
                                  center_dec_deg=float(accepted_wcs.wcs.crval[1]),
                                  parity=-1 if np.linalg.det(cd) < 0 else 1, solver_name='QuadHashSolver',
                                  index_id=None)

    def _refine_and_build_solution(self, best_cand: dict[str, Any], pts_orig: NDArray[np.float64],
                                   pts_all: NDArray[np.float64], order_map: NDArray[np.int32],
                                   weights_all: NDArray[np.float64] | None, image_shape: tuple[int, int],
                                   crpix0: tuple[float, float], sip_order: int | None,
                                   deadline: float | None) -> AstrometrySolution:
        """Refine the winning trial WCS with TAN + SIP passes and package outputs."""
        ver = best_cand['ver']
        cq: CatalogIndex = best_cand['catalog_quads']
        ny, nx = image_shape

        matched_f_idx = ver.matched_field_idx
        matched_f = pts_all[matched_f_idx]
        matched_xyz = best_cand['ref_xyz'][ver.matched_ref_idx]

        # Build the initial astropy TAN WCS from the fast trial and refit a full
        # clipped TAN solution on the matched inliers before SIP tweaking.
        check_deadline(deadline)
        trial = make_tan_wcs(crpix0, best_cand['m_trial'], best_cand['cd_trial'] * (180.0 / np.pi))
        refined = fit_tan_wcs(matched_f, matched_xyz, crpix0=crpix0, crval_xyz=best_cand['m_trial'], n_iter=5,
                              allow_shear=True, weights=None if weights_all is None else weights_all[matched_f_idx],
                              sigma_clip=3.5)
        check_deadline(deadline)

        # Pull a consistent full-field catalog cone so every candidate WCS model is
        # scored on the exact same reference star population.
        scale = np.sqrt(abs(np.linalg.det(linear_matrix(trial))))
        ref_ids_all, ref_xyz_all = cq.cone_search(best_cand['m_trial'], 0.65 * np.hypot(nx, ny) * np.radians(scale))
        accepted_wcs, accepted_ver, accepted_ids = self._select_refined_wcs(
            (trial, refined), ref_xyz_all, pts_all, image_shape, sip_order, weights_all, deadline,
            failure_context='Final WCS verification after refinement')
        return self._package_solution(accepted_wcs, accepted_ver, accepted_ids, pts_orig, pts_all, order_map,
                                      ref_ids_all, ref_xyz_all, cq.star_row_map)

    @staticmethod
    def _parse_scale_hint(scale_hint_arcsec: tuple[float, float] | float | None) -> tuple[float, float]:
        """Parse scalar or bounded ``scale_hint_arcsec`` into ``(lo, hi)`` bounds."""
        if scale_hint_arcsec is None:
            return 0.05, 600.0
        if isinstance(scale_hint_arcsec, (int, float, np.number)):
            nominal = positive_scalar(scale_hint_arcsec, 'scale_hint_arcsec')
            return 0.5 * nominal, 2.0 * nominal
        return validate_scale_bounds(scale_hint_arcsec, 'scale_hint_arcsec')

    @classmethod
    def _parse_solve_bounds(
        cls, image_shape: tuple[int, int], scale_hint_arcsec: tuple[float, float] | float | None, center: Any | None,
        radius_deg: float | None, parity: str, sip_order: int | None, max_ref_verify: int, timeout_s: float | None
    ) -> tuple[tuple[int, int], tuple[float, float], int | None, int, float, float, NDArray[np.float64] | None, float,
               tuple[str, ...], float | None]:
        """Validate common ``solve_field`` parameters and compute search bounds."""
        max_ref_verify = integer(max_ref_verify, 'max_ref_verify', minimum=1)
        if sip_order is not None:
            sip_order = integer(sip_order, 'sip_order', minimum=0)
        if parity not in ('both', 'normal', 'flipped'):
            raise ValueError("parity must be 'both', 'normal', or 'flipped'.")

        ny, nx = validate_image_shape(image_shape)
        crpix0 = (0.5 * (nx - 1), 0.5 * (ny - 1))

        s_lo_arcsec, s_hi_arcsec = cls._parse_scale_hint(scale_hint_arcsec)
        s_lo_rad = float(np.radians(s_lo_arcsec / 3600.0))
        s_hi_rad = float(np.radians(s_hi_arcsec / 3600.0))

        hint_xyz = None if center is None else center_to_xyz(center)
        cos_hint = -2.0
        if hint_xyz is not None:
            # Pad the requested search radius by 0.6 * field diagonal so frame-edge
            # quads inside the FOV are not culled at the cone boundary.
            search_rad = np.radians(float(radius_deg if radius_deg is not None else 15.0))
            cos_hint = float(np.cos(min(np.pi, search_rad + 0.6 * float(np.hypot(nx, ny)) * s_hi_rad)))

        parity_modes = ('normal', 'flipped') if parity == 'both' else (parity,)
        deadline = (None if timeout_s is None else
                    (time.monotonic() + positive_scalar(timeout_s, 'timeout_s', allow_zero=True)))
        return ((ny, nx), crpix0, sip_order, max_ref_verify, s_lo_rad, s_hi_rad, hint_xyz, cos_hint, parity_modes,
                deadline)

    @measured('solver.finalize')
    def _finalize_solution(self, best_cand: dict[str, Any] | None, best_log_odds: float, pts_orig: NDArray[np.float64],
                           pts_all: NDArray[np.float64], order_map: NDArray[np.int32],
                           weights_all: NDArray[np.float64] | None, shape: tuple[int, int], crpix0: tuple[float, float],
                           sip_order: int | None, deadline: float | None, caller_name: str) -> AstrometrySolution:
        """Validate winning candidate threshold, refine WCS, and enforce deadline."""
        check_deadline(deadline)
        if best_cand is None or best_log_odds < self.log_odds_threshold:
            raise RuntimeError(f'{caller_name} failed to solve field '
                               f'(best log_odds={best_log_odds:.2f} < {self.log_odds_threshold:.2f}).')
        solution = self._refine_and_build_solution(best_cand, pts_orig, pts_all, order_map, weights_all, shape, crpix0,
                                                   sip_order, deadline)
        check_deadline(deadline)
        return solution

    @measured('solver.solve')
    def solve_field(self, image_xy: ArrayLike, image_shape: tuple[int, int], *, fluxes: ArrayLike | None = None,
                    pos_err_px: ArrayLike | None = None,
                    center: (SkyCoord | str | bytes
                             | tuple[float | str, float | str] | NDArray[np.float64] | None) = None,
                    radius_deg: float | None = None, scale_hint_arcsec: tuple[float, float] | float | None = None,
                    max_mag: float | None = None, obstime: Time | str | None = None, parity: str = 'both',
                    sip_order: int | None = 2, max_ref_verify: int = 300, depths: Sequence[int] | None = None,
                    timeout_s: float | None = None) -> AstrometrySolution:
        """Solve plate astrometry from 0-based field centroids against configured data.

        Searches loaded ``indexes`` directly or streams bright-first regional
        catalog cohorts from ``catalog`` when configured with an online or
        local catalog backend at solver construction.

        Parameters
        ----------
        image_xy
            Detected 0-based star coordinates.
        image_shape
            Detector height and width ``(ny, nx)`` in pixels.
        fluxes
            Source fluxes used to sort field detections brightest-first.
        pos_err_px
            Positive 1-sigma centroid uncertainties used for weighted TAN/SIP refits.
        center
            Approximate field center used for cone culling and required when
            solving directly from a constructor-configured catalog.
        radius_deg
            Search cone radius in degrees (estimated from ``image_shape`` and
            ``scale_hint_arcsec`` or defaulted to ``1.0`` deg for catalog solving,
            or ``15.0`` deg for prebuilt index culling).
        scale_hint_arcsec
            Expected ``(min_arcsec_px, max_arcsec_px)`` bounds or nominal scale.
        max_mag
            Faint magnitude cutoff passed when querying a configured catalog.
        obstime
            Observation epoch for catalog proper-motion propagation.
        parity
            Which coordinate handedness orientations to test.
        sip_order
            SIP distortion order during final refinement (``None`` for TAN).
        max_ref_verify
            Maximum reference stars per trial cone projected during verification.
        depths
            Custom progression of brightest star counts searched before escalating.
        timeout_s
            Cooperative wall-clock timeout in seconds (``None`` disables timeout).

        Returns
        -------
        AstrometrySolution
            Refined WCS solution, verification score, and matched indices.

        Raises
        ------
        RuntimeError
            If neither indexes nor catalog backend are configured, or solving
            fails to meet ``log_odds_threshold``.
        ValueError
            If image geometry, scale bounds, parity, fluxes, or required catalog
            ``center`` are invalid.
        TimeoutError
            If ``timeout_s`` is exceeded before a valid solution is finalized.
        """
        if self._closed:
            raise RuntimeError('QuadHashSolver is closed')
        if not self.indexes and self.catalog is None:
            raise RuntimeError('No CatalogIndex tables or catalog backend configured in '
                               'QuadHashSolver.')

        (shape, crpix0, sip_order, max_ref_verify, s_lo_rad, s_hi_rad, hint_xyz, cos_hint, parity_modes,
         deadline) = self._parse_solve_bounds(image_shape, scale_hint_arcsec, center, radius_deg, parity, sip_order,
                                              max_ref_verify, timeout_s)
        pts_orig, pts_all, order_map, weights_all, depth_tiers = (self._prepare_field_inputs(
            image_xy, fluxes, pos_err_px, depths))

        check_deadline(deadline)
        best_cand: dict[str, Any] | None = None
        best_log_odds = -np.inf
        quad_cache: dict[tuple[int, float, float], tuple[NDArray[np.int32], NDArray[np.float64]]] = {}

        if self.indexes:
            for n_depth in depth_tiers:
                pts_quad = pts_all[:n_depth]
                quad_cache.clear()
                for cq in self.indexes:
                    check_deadline(deadline)
                    best_cand, best_log_odds = self._search_catalog_quads_at_depth(cq, pts_quad, pts_all, shape, crpix0,
                                                                                   s_lo_rad, s_hi_rad, hint_xyz,
                                                                                   cos_hint, parity_modes,
                                                                                   max_ref_verify, deadline, best_cand,
                                                                                   best_log_odds, quad_cache=quad_cache)
                    if best_log_odds >= self.log_odds_threshold:
                        break
                if best_log_odds >= self.log_odds_threshold:
                    break
            return self._finalize_solution(best_cand, best_log_odds, pts_orig, pts_all, order_map, weights_all, shape,
                                           crpix0, sip_order, deadline, 'QuadHashSolver')

        if center is None:
            raise ValueError('QuadHashSolver configured with a catalog requires center '
                             'in solve_field.')

        ny, nx = shape
        if radius_deg is None:
            if scale_hint_arcsec is not None:
                hi_scale = self._parse_scale_hint(scale_hint_arcsec)[1]
                radius_deg = max(0.1, 0.75 * float(np.hypot(nx, ny)) * float(hi_scale) / 3600.0)
            else:
                radius_deg = 1.0

        step_gen = iter_catalog_quad_steps(center=center, radius_deg=float(radius_deg), catalog=self.catalog,
                                           band=self.band, max_mag=max_mag, max_stars=self.max_catalog_stars,
                                           brightness_steps=self.brightness_steps, obstime=obstime,
                                           scale_bounds_arcmin=self.scale_bounds_arcmin, n_scales=self.n_scales,
                                           dimquads=self.dimquads, max_quads_per_star=self.max_quads_per_star,
                                           max_quads=self.max_catalog_quads, catalog_kwargs=self.catalog_kwargs,
                                           use_c=self.use_c)
        steps_cache: list[CatalogIndex] = []
        exhausted = False

        # Advance brightness cohorts at shallow image depth before deepening to
        # noisier/denser field-star tiers so bright-star mismatches don't trigger
        # exhaustive 250k-quad field searches against a small bright-only slice.
        for n_depth in depth_tiers:
            pts_quad = pts_all[:n_depth]
            quad_cache.clear()
            step_i = 0
            while True:
                if step_i < len(steps_cache):
                    step_cq = steps_cache[step_i]
                elif not exhausted:
                    try:
                        step_cq = next(step_gen)
                    except StopIteration:
                        exhausted = True
                        break
                    steps_cache.append(step_cq)
                else:
                    break
                step_i += 1

                check_deadline(deadline)
                best_cand, best_log_odds = self._search_catalog_quads_at_depth(step_cq, pts_quad, pts_all, shape,
                                                                               crpix0, s_lo_rad, s_hi_rad, hint_xyz,
                                                                               cos_hint, parity_modes, max_ref_verify,
                                                                               deadline, best_cand, best_log_odds,
                                                                               quad_cache=quad_cache)
                if best_log_odds >= self.log_odds_threshold:
                    break
            if best_log_odds >= self.log_odds_threshold:
                break

        return self._finalize_solution(best_cand, best_log_odds, pts_orig, pts_all, order_map, weights_all, shape,
                                       crpix0, sip_order, deadline, 'QuadHashSolver')

    @measured('solver.check_wcs')
    def check_wcs(self, image_xy: ArrayLike, image_shape: tuple[int, int], wcs: WCS, *, fluxes: ArrayLike | None = None,
                  pos_err_px: ArrayLike | None = None,
                  center: (SkyCoord | str | bytes
                           | tuple[float | str, float | str] | NDArray[np.float64] | None) = None,
                  radius_deg: float | None = None, max_mag: float | None = None, obstime: Time | str | None = None,
                  sip_order: int | None = 2, timeout_s: float | None = None) -> AstrometrySolution:
        """Verify and refine a candidate ``wcs`` against loaded indexes or catalog.

        Evaluates Bayesian log-odds directly at ``wcs`` and runs multi-radius
        ``tweak_wcs`` refinement (analogous to ``solve-field --verify``) without
        performing a blind quad search.

        Parameters
        ----------
        image_xy
            Detected 0-based star coordinates.
        image_shape
            Detector height and width ``(ny, nx)`` in pixels.
        wcs
            Candidate celestial WCS to verify and refine.
        fluxes, pos_err_px, center, radius_deg, max_mag, obstime
            Optional field parameters forwarded alongside ``sip_order`` and
            ``timeout_s``; see :meth:`solve_field`.

        Returns
        -------
        AstrometrySolution
            Verified and refined WCS solution.

        Raises
        ------
        ValueError
            If ``wcs`` lacks celestial axes or projects non-finite coordinates.
        RuntimeError
            If no reference data are configured, the reference cone is empty, or
            verification fails to exceed ``log_odds_threshold``.
        """
        if self._closed:
            raise RuntimeError('QuadHashSolver is closed')
        if not self.indexes and self.catalog is None:
            raise RuntimeError('No CatalogIndex tables or catalog backend configured in '
                               'QuadHashSolver.')
        if not isinstance(wcs, WCS) or not wcs.has_celestial:
            raise ValueError('check_wcs requires a celestial astropy.wcs.WCS.')

        ny, nx = validate_image_shape(image_shape)
        if sip_order is not None:
            sip_order = integer(sip_order, 'sip_order', minimum=0)
        deadline = (None if timeout_s is None else
                    (time.monotonic() + positive_scalar(timeout_s, 'timeout_s', allow_zero=True)))
        pts_orig, pts_all, order_map, weights_all, _ = self._prepare_field_inputs(image_xy, fluxes, pos_err_px, None)
        check_deadline(deadline)

        # Project detector center to sky to size and anchor the verification cone.
        crpix0 = (0.5 * (nx - 1), 0.5 * (ny - 1))
        cra, cdec = wcs.all_pix2world(crpix0[0], crpix0[1], 0)
        cra_f, cdec_f = float(np.asarray(cra)), float(np.asarray(cdec))
        if not (np.isfinite(cra_f) and np.isfinite(cdec_f)):
            raise ValueError('Candidate wcs projects non-finite center coordinates.')
        wcs_center_xyz = radec_to_xyz(cra_f, cdec_f)
        scale_deg = float(np.sqrt(abs(np.linalg.det(linear_matrix(wcs)))))
        cone_rad = max(0.65 * float(np.hypot(nx, ny)) * float(np.radians(scale_deg)),
                       float(np.radians(radius_deg)) if radius_deg is not None else 0.0)

        ref_ids_all: NDArray[np.int32] | None = None
        ref_xyz_all: NDArray[np.float64] | None = None
        star_row_map: NDArray[np.int32] | None = None

        if self.indexes:
            best_init_lo = -np.inf
            for cq in self.indexes:
                check_deadline(deadline)
                r_ids, r_xyz = cq.cone_search(wcs_center_xyz, cone_rad)
                if len(r_ids) == 0:
                    continue
                score, _ = score_wcs(wcs, pts_all, r_xyz, (ny, nx), self.verifier)
                if ref_ids_all is None or score.log_odds > best_init_lo:
                    best_init_lo = float(score.log_odds)
                    ref_ids_all = r_ids
                    ref_xyz_all = r_xyz
                    star_row_map = cq.star_row_map
            if ref_ids_all is None or ref_xyz_all is None:
                raise RuntimeError('No loaded CatalogIndex stars found within candidate WCS cone.')
        else:
            q_center: Any = (center if center is not None else (cra_f, cdec_f))
            q_radius = (float(radius_deg) if radius_deg is not None else max(0.1, float(np.degrees(cone_rad)) * 1.15))
            sources = query_astropop_catalog(q_center, q_radius, catalog=self.catalog, band=self.band, max_mag=max_mag,
                                             **(self.catalog_kwargs or {}))
            stars_xyz, _, row_map = _prepare_catalog_stars(sources, band=self.band, max_mag=max_mag, obstime=obstime)
            if len(stars_xyz) == 0:
                raise RuntimeError('Catalog query returned zero valid stars.')
            ref_ids_all = np.arange(len(stars_xyz), dtype=np.int32)
            ref_xyz_all = stars_xyz
            star_row_map = row_map

        check_deadline(deadline)
        accepted_wcs, accepted_ver, accepted_ids = self._select_refined_wcs(
            (wcs,), ref_xyz_all, pts_all, (ny, nx), sip_order, weights_all, deadline, allow_tweak_failure=True,
            failure_context='QuadHashSolver.check_wcs')
        return self._package_solution(accepted_wcs, accepted_ver, accepted_ids, pts_orig, pts_all, order_map,
                                      ref_ids_all, ref_xyz_all, star_row_map)
