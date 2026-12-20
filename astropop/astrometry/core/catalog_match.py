"""Joint sky-position and magnitude catalog cross-matching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import astropy.units as u
import numpy as np
from astropy.coordinates import Angle, SkyCoord, frame_transform_graph
from astropy.stats import mad_std
from astropy.time import Time
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

from .geometry import arcsec_to_chord, propagate_proper_motion, radec_to_xyz
from .kdtree import RadiusKDTree
from .validation import float_array

if TYPE_CHECKING:
    from ...catalogs import SourcesCatalog
    from ...math import QFloat

__all__ = ['CatalogMatchResult', 'match_catalog_position_magnitude', 'match_sources_catalog']


@dataclass
class CatalogMatchResult:
    """Detailed cross-match outputs from :func:`match_catalog_position_magnitude`.

    Attributes
    ----------
    ref_indices : ndarray of int64, shape (N_obs,)
        Matched index into the reference catalog for each observed source, or
        ``-1`` when unmatched.
    sep_arcsec : ndarray of float64, shape (N_obs,)
        Angular separation in arcseconds for matched pairs (``NaN`` if unmatched).
    mag_diff : ndarray of float64, shape (N_obs,)
        Signed magnitude residual ``(obs_mag + zp_offset) - ref_mag`` for
        matched pairs with valid magnitudes in both catalogs (``NaN`` otherwise).
    score : ndarray of float64, shape (N_obs,)
        Dimensionless quadratic match cost for matched pairs (not reduced chi²).
    zp_offset : float
        Applied magnitude zero-point ``median(ref_mag - obs_mag)`` (``0.0`` when
        magnitude matching or zero-point estimation is inactive).
    zp_scatter : float
        Robust MAD scatter of ``mag_diff`` across matched pairs.
    n_matched : int
        Total count of successfully matched observed sources.
    """

    ref_indices: NDArray[np.int64]
    sep_arcsec: NDArray[np.float64]
    mag_diff: NDArray[np.float64]
    score: NDArray[np.float64]
    zp_offset: float
    zp_scatter: float
    n_matched: int

    @property
    def matched_mask(self) -> NDArray[np.bool_]:
        """Boolean mask selecting matched observed sources."""
        return self.ref_indices >= 0


def _validate_optional_array(arr: ArrayLike | None, length: int, name: str) -> NDArray[np.float64] | None:
    """Validate optional 1D magnitude or uncertainty vector aligned to ``length``."""
    if arr is None:
        return None
    out = np.atleast_1d(float_array(arr))
    if out.shape != (length,):
        raise ValueError(f'{name} length must match coordinate array length and be one-dimensional.')
    if name.endswith('_err') and np.any(out[np.isfinite(out)] < 0):
        raise ValueError(f'{name} cannot contain negative uncertainties.')
    return out


def _validate_match_inputs(obs_ra_deg: ArrayLike, obs_dec_deg: ArrayLike, ref_ra_deg: ArrayLike, ref_dec_deg: ArrayLike,
                           obs_mag: ArrayLike | None, ref_mag: ArrayLike | None, obs_mag_err: ArrayLike | None,
                           ref_mag_err: ArrayLike | None, limit_angle_arcsec: float, max_mag_diff: float | None,
                           pos_sigma_arcsec: float | None, mag_sigma: float) -> dict[str, Any]:
    """Validate coordinates, scalar gates, and optional magnitude arrays."""
    obs_ra = np.atleast_1d(float_array(obs_ra_deg))
    obs_dec = np.atleast_1d(float_array(obs_dec_deg))
    ref_ra = np.atleast_1d(float_array(ref_ra_deg))
    ref_dec = np.atleast_1d(float_array(ref_dec_deg))

    if obs_ra.ndim != 1 or obs_dec.ndim != 1 or len(obs_ra) != len(obs_dec):
        raise ValueError('obs_ra_deg and obs_dec_deg must be 1D arrays of equal length.')
    if ref_ra.ndim != 1 or ref_dec.ndim != 1 or len(ref_ra) != len(ref_dec):
        raise ValueError('ref_ra_deg and ref_dec_deg must be 1D arrays of equal length.')

    invalid_obs_dec = np.any(np.abs(obs_dec[np.isfinite(obs_dec)]) > 90)
    invalid_ref_dec = np.any(np.abs(ref_dec[np.isfinite(ref_dec)]) > 90)
    if invalid_obs_dec or invalid_ref_dec:
        raise ValueError('Declination must be within [-90, 90] degrees.')

    if limit_angle_arcsec <= 0.0 or not np.isfinite(limit_angle_arcsec):
        raise ValueError('limit_angle_arcsec must be a positive finite scalar.')
    if mag_sigma <= 0.0 or not np.isfinite(mag_sigma):
        raise ValueError('mag_sigma must be a positive finite scalar.')

    eff_pos_sigma = (float(limit_angle_arcsec) / 3.0 if pos_sigma_arcsec is None else float(pos_sigma_arcsec))
    if eff_pos_sigma <= 0.0 or not np.isfinite(eff_pos_sigma):
        raise ValueError('pos_sigma_arcsec must be a positive finite scalar.')
    if max_mag_diff is not None and (max_mag_diff < 0.0 or not np.isfinite(max_mag_diff)):
        raise ValueError('max_mag_diff must be non-negative or None.')

    n_obs = len(obs_ra)
    n_ref = len(ref_ra)
    obs_mag_arr = _validate_optional_array(obs_mag, n_obs, 'obs_mag')
    ref_mag_arr = _validate_optional_array(ref_mag, n_ref, 'ref_mag')
    obs_err_arr = _validate_optional_array(obs_mag_err, n_obs, 'obs_mag_err')
    ref_err_arr = _validate_optional_array(ref_mag_err, n_ref, 'ref_mag_err')

    return {
        'obs_ra': obs_ra,
        'obs_dec': obs_dec,
        'ref_ra': ref_ra,
        'ref_dec': ref_dec,
        'obs_mag': (obs_mag_arr if obs_mag_arr is not None else np.empty(0, dtype=np.float64)),
        'ref_mag': (ref_mag_arr if ref_mag_arr is not None else np.empty(0, dtype=np.float64)),
        'obs_err': obs_err_arr,
        'ref_err': ref_err_arr,
        'use_mag': obs_mag_arr is not None and ref_mag_arr is not None,
        'pos_sigma': eff_pos_sigma}


def _estimate_zeropoint(candidates: list[list[int]], obs_valid_indices: NDArray[np.int64],
                        obs_xyz_valid: NDArray[np.float64], ref_valid_indices: NDArray[np.int64],
                        ref_xyz_valid: NDArray[np.float64], obs_mag: NDArray[np.float64],
                        ref_mag: NDArray[np.float64]) -> float:
    """Estimate robust magnitude offset ``median(ref_mag - obs_mag)``."""
    unique_diffs: list[float] = []
    nearest_diffs: list[float] = []

    for local_i, cand_local in enumerate(candidates):
        if not cand_local:
            continue
        oi = int(obs_valid_indices[local_i])
        om = obs_mag[oi]
        if not np.isfinite(om):
            continue

        finite_js = [
            int(ref_valid_indices[rj]) for rj in cand_local if np.isfinite(ref_mag[int(ref_valid_indices[rj])])
        ]
        if not finite_js:
            continue

        # Isolated 1-to-1 spatial pairs give the cleanest zero-point sample; fall
        # back to closest neighbors only in crowded fields with few isolated stars.
        if len(cand_local) == 1 and len(finite_js) == 1:
            unique_diffs.append(float(ref_mag[finite_js[0]] - om))

        u_i = obs_xyz_valid[local_i]
        best_local_j = min((rj for rj in cand_local if np.isfinite(ref_mag[int(ref_valid_indices[rj])])),
                           key=lambda rj: float(np.sum((u_i - ref_xyz_valid[rj])**2)))
        nearest_diffs.append(float(ref_mag[int(ref_valid_indices[best_local_j])] - om))

    sample = unique_diffs if len(unique_diffs) >= 3 else nearest_diffs
    if not sample:
        return 0.0

    # Three rounds of 3-sigma MAD clipping remove variable stars or blended
    # contaminants before finalizing the zero-point shift.
    cur = np.asarray(sample, dtype=np.float64)
    for _ in range(3):
        if len(cur) < 3:
            break
        med = float(np.median(cur))
        thresh = max(3.0 * float(mad_std(cur)), 0.25)
        kept = cur[np.abs(cur - med) <= thresh]
        if len(kept) < 3 or len(kept) == len(cur):
            break
        cur = kept

    return float(np.median(cur))


def _build_candidate_edges(candidates: list[list[int]], obs_valid_idx: NDArray[np.int64], obs_xyz: NDArray[np.float64],
                           ref_valid_idx: NDArray[np.int64], ref_xyz: NDArray[np.float64], *, use_mag: bool,
                           obs_mag: NDArray[np.float64], ref_mag: NDArray[np.float64],
                           obs_err: NDArray[np.float64] | None, ref_err: NDArray[np.float64] | None, zp: float,
                           limit_angle_arcsec: float, pos_sigma_arcsec: float, mag_sigma: float,
                           max_mag_diff: float | None,
                           missing_mag_penalty: float) -> list[tuple[int, int, float, float, float]]:
    """Build scored bipartite edges ``(obs_i, ref_j, cost, sep_arcsec, mag_diff)``."""
    edges: list[tuple[int, int, float, float, float]] = []
    rad_to_arcsec = (180.0 / np.pi) * 3600.0
    inv_pos_sigma = 1.0 / pos_sigma_arcsec
    base_mag_var = mag_sigma**2

    for local_i, cand_local in enumerate(candidates):
        if not cand_local:
            continue
        oi = int(obs_valid_idx[local_i])
        u_i = obs_xyz[local_i]

        for rj_local in cand_local:
            rj = int(ref_valid_idx[rj_local])
            chord = float(np.linalg.norm(u_i - ref_xyz[rj_local]))
            sep = 2.0 * np.arcsin(min(1.0, 0.5 * chord)) * rad_to_arcsec
            if sep > limit_angle_arcsec:
                continue

            pos_cost = (sep * inv_pos_sigma)**2
            if not use_mag:
                edges.append((oi, rj, pos_cost, sep, np.nan))
                continue

            om = obs_mag[oi]
            rm = ref_mag[rj]
            if np.isfinite(om) and np.isfinite(rm):
                dm = float((om + zp) - rm)
                if max_mag_diff is not None and abs(dm) > max_mag_diff:
                    continue

                var_mag = base_mag_var
                if obs_err is not None and np.isfinite(obs_err[oi]):
                    var_mag += float(obs_err[oi])**2
                if ref_err is not None and np.isfinite(ref_err[rj]):
                    var_mag += float(ref_err[rj])**2
                cost = pos_cost + (dm * dm) / var_mag
            else:
                dm = np.nan
                cost = pos_cost + missing_mag_penalty

            edges.append((oi, rj, cost, sep, dm))

    return edges


def _solve_component_assignment(comp_obs: list[int], comp_ref: list[int], comp_edge_ids: list[int],
                                edges: list[tuple[int, int, float, float, float]], *,
                                unmatched_cost: float | None = None, max_component_cells: int = 4_000_000,
                                ) -> dict[int, tuple[int, float, float, float]]:
    """Solve optimal 1-to-1 assignment within one connected bipartite component."""
    if len(comp_obs) == 1 or len(comp_ref) == 1:
        best_eid = min(comp_edge_ids, key=lambda eid: edges[eid][2])
        oi, rj, cost, sep, dm = edges[best_eid]
        if unmatched_cost is not None and cost >= unmatched_cost:
            return {}
        return {oi: (rj, cost, sep, dm)}

    obs_local = {oi: idx for idx, oi in enumerate(comp_obs)}
    ref_local = {rj: idx for idx, rj in enumerate(comp_ref)}
    n_o = len(comp_obs)
    n_r = len(comp_ref)

    max_edge_cost = max(edges[eid][2] for eid in comp_edge_ids)
    dummy_cost = (max(1e6, (n_o + 1) * (max_edge_cost + 1.0) * 100.0) if unmatched_cost is None else unmatched_cost)
    forbid_cost = np.inf
    if n_o * (n_r + n_o) > max_component_cells:
        raise ValueError('Catalog assignment component is too large; reduce the search radius or split the field.')

    # Pad each observed row with an explicit unmatched dummy column costing
    # `dummy_cost`; invalid edges get `forbid_cost >> dummy_cost` so Hungarian
    # optimization cleanly leaves incompatible stars unmatched rather than
    # forcing wrong pairings.
    cost_mat = np.full((n_o, n_r + n_o), forbid_cost, dtype=np.float64)
    for i in range(n_o):
        cost_mat[i, n_r + i] = dummy_cost

    edge_lookup: dict[tuple[int, int], tuple[int, float, float, float]] = {}
    for eid in comp_edge_ids:
        oi, rj, cost, sep, dm = edges[eid]
        li = obs_local[oi]
        lj = ref_local[rj]
        cost_mat[li, lj] = cost
        edge_lookup[(li, lj)] = (rj, cost, sep, dm)

    row_ind, col_ind = linear_sum_assignment(cost_mat)
    return {
        comp_obs[li]: edge_lookup[(li, lj)]
        for li, lj in zip(row_ind, col_ind, strict=True) if lj < n_r and (li, lj) in edge_lookup
    }


def _solve_bipartite_components(edges: list[tuple[int, int, float, float, float]], *,
                                unmatched_cost: float | None = None, max_component_cells: int = 4_000_000,
                                ) -> dict[int, tuple[int, float, float, float]]:
    """Solve minimum-cost 1-to-1 matching per sparse connected component."""
    if not edges:
        return {}

    oi_arr = np.fromiter((e[0] for e in edges), dtype=np.int64, count=len(edges))
    rj_arr = np.fromiter((e[1] for e in edges), dtype=np.int64, count=len(edges))
    unique_obs, obs_local = np.unique(oi_arr, return_inverse=True)
    unique_ref, ref_local = np.unique(rj_arr, return_inverse=True)
    n_obs = len(unique_obs)
    n_ref = len(unique_ref)

    adj = sparse.coo_matrix((np.ones(len(edges), dtype=np.int8), (obs_local, n_obs + ref_local)),
                            shape=(n_obs + n_ref, n_obs + n_ref))
    n_comp, labels = connected_components(adj, directed=False, return_labels=True)

    comp_obs: list[list[int]] = [[] for _ in range(n_comp)]
    comp_ref: list[list[int]] = [[] for _ in range(n_comp)]
    comp_edges: list[list[int]] = [[] for _ in range(n_comp)]
    for u_idx, comp_id in enumerate(labels[:n_obs]):
        comp_obs[int(comp_id)].append(int(unique_obs[u_idx]))
    for v_idx, comp_id in enumerate(labels[n_obs:]):
        comp_ref[int(comp_id)].append(int(unique_ref[v_idx]))
    for eid, comp_id in enumerate(labels[obs_local]):
        comp_edges[int(comp_id)].append(eid)

    assignments: dict[int, tuple[int, float, float, float]] = {}
    for comp_id in range(n_comp):
        if comp_edges[comp_id]:
            assignments.update(
                _solve_component_assignment(comp_obs[comp_id], comp_ref[comp_id], comp_edges[comp_id], edges,
                                            unmatched_cost=unmatched_cost, max_component_cells=max_component_cells))
    return assignments


def match_catalog_position_magnitude(obs_ra_deg: ArrayLike, obs_dec_deg: ArrayLike, ref_ra_deg: ArrayLike,
                                     ref_dec_deg: ArrayLike, *, obs_mag: ArrayLike | None = None,
                                     ref_mag: ArrayLike | None = None, obs_mag_err: ArrayLike | None = None,
                                     ref_mag_err: ArrayLike | None = None, limit_angle_arcsec: float = 3.0,
                                     max_mag_diff: float | None = 1.5, pos_sigma_arcsec: float | None = None,
                                     mag_sigma: float = 0.3, zp_offset: float | None = None, estimate_zp: bool = True,
                                     one_to_one: bool = True, missing_mag_penalty: float = 1.0) -> CatalogMatchResult:
    """Cross-match observed sources to a reference catalog using position and magnitude.

    Computes a joint quadratic match cost
    ``(sep / pos_sigma)^2 + ((obs_mag + zp) - ref_mag)^2 / var_mag`` per candidate
    pair inside ``limit_angle_arcsec`` and resolves crowded conflicts optimally
    across connected components via the Hungarian algorithm.

    Parameters
    ----------
    obs_ra_deg, obs_dec_deg
        Observed source right ascension and declination in degrees.
    ref_ra_deg, ref_dec_deg
        Reference catalog right ascension and declination in degrees.
    obs_mag, ref_mag
        Instrumental/observed and catalog reference magnitudes. When both are
        supplied, magnitudes participate in scoring and gating.
    obs_mag_err, ref_mag_err
        Optional 1-sigma magnitude uncertainties added in quadrature with ``mag_sigma``.
    limit_angle_arcsec
        Maximum sky separation gate in arcseconds.
    max_mag_diff
        Max magnitude residual after zero-point alignment; ``None`` disables.
    pos_sigma_arcsec
        1-sigma positional uncertainty weight (defaults to ``limit_angle_arcsec / 3``).
    mag_sigma
        Intrinsic/systematic magnitude uncertainty floor in mag.
    zp_offset
        Fixed additive zero-point aligning ``obs_mag + zp_offset ~ ref_mag``.
    estimate_zp
        Estimate ``zp_offset`` from isolated matches when ``None``.
    one_to_one
        Enforce global minimum-cost 1-to-1 assignment via linear sum assignment.
    missing_mag_penalty
        Dimensionless score penalty added when a candidate lacks finite magnitude.

    Returns
    -------
    CatalogMatchResult
        Matched reference indices, separations, magnitude residuals, costs, and
        zero-point statistics.

    Raises
    ------
    ValueError
        If coordinate arrays, uncertainties, or scalar thresholds are invalid.
    """
    if zp_offset is not None and not np.isfinite(zp_offset):
        raise ValueError('zp_offset must be finite.')
    if not np.isfinite(missing_mag_penalty) or missing_mag_penalty < 0:
        raise ValueError('missing_mag_penalty must be finite and nonnegative.')

    cfg = _validate_match_inputs(obs_ra_deg, obs_dec_deg, ref_ra_deg, ref_dec_deg, obs_mag, ref_mag, obs_mag_err,
                                 ref_mag_err, limit_angle_arcsec, max_mag_diff, pos_sigma_arcsec, mag_sigma)
    obs_ra = cfg['obs_ra']
    obs_dec = cfg['obs_dec']
    ref_ra = cfg['ref_ra']
    ref_dec = cfg['ref_dec']
    use_mag = bool(cfg['use_mag'])
    n_obs = len(obs_ra)

    ref_indices = np.full(n_obs, -1, dtype=np.int64)
    sep_arcsec = np.full(n_obs, np.nan, dtype=np.float64)
    mag_diff_out = np.full(n_obs, np.nan, dtype=np.float64)
    score_out = np.full(n_obs, np.nan, dtype=np.float64)
    zp = float(zp_offset) if (use_mag and zp_offset is not None) else 0.0

    # Keep index maps back to original arrays so NaN rows stay `-1` cleanly.
    obs_valid_idx = np.flatnonzero(np.isfinite(obs_ra) & np.isfinite(obs_dec))
    ref_valid_idx = np.flatnonzero(np.isfinite(ref_ra) & np.isfinite(ref_dec))
    if len(obs_valid_idx) == 0 or len(ref_valid_idx) == 0:
        return CatalogMatchResult(ref_indices, sep_arcsec, mag_diff_out, score_out, zp, np.nan, 0)

    obs_xyz = radec_to_xyz(obs_ra[obs_valid_idx], obs_dec[obs_valid_idx])
    ref_xyz = radec_to_xyz(ref_ra[ref_valid_idx], ref_dec[ref_valid_idx])
    chord_limit = arcsec_to_chord(min(float(limit_angle_arcsec), 180.0 * 3600.0))
    candidates = RadiusKDTree(ref_xyz).query_ball_point(obs_xyz, r=chord_limit)

    if use_mag and zp_offset is None and estimate_zp:
        zp = _estimate_zeropoint(candidates, obs_valid_idx, obs_xyz, ref_valid_idx, ref_xyz, cfg['obs_mag'],
                                 cfg['ref_mag'])

    edges = _build_candidate_edges(candidates, obs_valid_idx, obs_xyz, ref_valid_idx, ref_xyz, use_mag=use_mag,
                                   obs_mag=cfg['obs_mag'], ref_mag=cfg['ref_mag'], obs_err=cfg['obs_err'],
                                   ref_err=cfg['ref_err'], zp=zp, limit_angle_arcsec=float(limit_angle_arcsec),
                                   pos_sigma_arcsec=cfg['pos_sigma'], mag_sigma=float(mag_sigma),
                                   max_mag_diff=max_mag_diff, missing_mag_penalty=float(missing_mag_penalty))

    if one_to_one:
        chosen = _solve_bipartite_components(edges)
    else:
        chosen = {}
        for oi, rj, cost, sep, dm in edges:
            prev = chosen.get(oi)
            if prev is None or cost < prev[1]:
                chosen[oi] = (rj, cost, sep, dm)

    for oi, (rj, cost, sep, dm) in chosen.items():
        ref_indices[oi] = rj
        sep_arcsec[oi] = sep
        score_out[oi] = cost
        mag_diff_out[oi] = dm

    matched_dm = mag_diff_out[np.isfinite(mag_diff_out)]
    zp_scatter = float(mad_std(matched_dm)) if len(matched_dm) >= 2 else float('nan')
    return CatalogMatchResult(ref_indices, sep_arcsec, mag_diff_out, score_out, zp, zp_scatter,
                              int(np.sum(ref_indices >= 0)))


def _select_catalog_band(catalog: SourcesCatalog, band: str | None) -> str:
    """Resolve photometric band name against ``catalog.filters``."""
    filters = tuple(getattr(catalog, 'filters', ()) or ())
    if band is not None:
        if filters and band not in filters:
            raise ValueError(f'Band {band!r} not available in catalog filters {filters}.')
        return str(band)
    if 'G' in filters:
        return 'G'
    if len(filters) == 1:
        return str(filters[0])
    if not filters:
        raise ValueError('Reference SourcesCatalog lacks photometry bands for magnitude matching.')
    raise ValueError(f'Catalog contains multiple photometry bands {filters}; '
                     'specify `band=` explicitly.')


def _extract_query_and_ref_mags(
    catalog: SourcesCatalog, mag: Any | None, mag_err: ArrayLike | None, band: str | None
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, NDArray[np.float64] | None, NDArray[np.float64]
           | None]:
    """Extract observed and catalog magnitude/uncertainty arrays."""
    obs_err = (np.atleast_1d(float_array(mag_err)) if mag_err is not None else None)
    if mag is None:
        return None, obs_err, None, None

    if hasattr(mag, 'nominal'):
        obs_mag = np.atleast_1d(float_array(mag.nominal))
        if obs_err is None and hasattr(mag, 'std_dev'):
            obs_err = np.atleast_1d(float_array(mag.std_dev))
    else:
        obs_mag = np.atleast_1d(float_array(mag))

    chosen_band = _select_catalog_band(catalog, band)
    if len(catalog) == 0:
        return (obs_mag, obs_err, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))

    qref = catalog.magnitude(chosen_band)
    return (obs_mag, obs_err, np.atleast_1d(float_array(qref.nominal)), np.atleast_1d(float_array(qref.std_dev)))


def _build_matched_sources_catalog(catalog: SourcesCatalog, ref_indices: NDArray[np.int64], n_obs: int) -> SourcesCatalog:
    """Build a SourcesCatalog via public APIs, preserving schema on empty hits."""
    from astropy.table import Table

    from ...catalogs import SourcesCatalog
    from ...math import QFloat

    if n_obs == 0:
        return catalog[np.empty(0, dtype=int)]
    matched = ref_indices >= 0

    def _gather(values: Any, fill: float | str = np.nan) -> NDArray[Any]:
        arr = np.asarray(values)
        dtype = arr.dtype if isinstance(fill, str) else np.float64
        out = np.full((n_obs, *arr.shape[1:]), fill, dtype=dtype)
        out[matched] = arr[ref_indices[matched]]
        return out

    # Gather sky coordinates and differentials explicitly through Astropy's frame
    # realization instead of relying on internal SourcesCatalog storage layout.
    original = catalog.skycoord()
    data = original.data
    components = {name: _gather(getattr(data, name).value) * getattr(data, name).unit for name in data.components}
    differentials = {}
    for key, diff in data.differentials.items():
        differentials[key] = type(diff)(**{
            name: _gather(getattr(diff, name).value) * getattr(diff, name).unit
            for name in diff.components
        })

    representation = type(data)(**components, differentials=differentials)
    frame = original.frame.realize_frame(representation)
    extra = {
        name: getattr(original, name)
        for name in frame_transform_graph.frame_attributes
        if name not in frame.frame_attributes and getattr(original, name, None) is not None
    }
    coordinates = SkyCoord(frame, **extra)

    magnitudes = {}
    for band in catalog.filters or ():
        if len(catalog) == 0:
            magnitudes[band] = QFloat(np.full(n_obs, np.nan), np.full(n_obs, np.nan), 'mag')
        else:
            qmag = catalog.magnitude(band)
            magnitudes[band] = QFloat(_gather(qmag.nominal), _gather(qmag.std_dev), qmag.unit)

    query = catalog.query_table
    output_query = None
    if query is not None:
        output_query = Table(np.zeros(n_obs, dtype=query.as_array().dtype), meta=query.meta.copy())
        for name in query.colnames:
            output_query[name].unit = query[name].unit
        output_query[matched] = query[ref_indices[matched]]

    return SourcesCatalog(coordinates, ids=_gather(catalog.sources_id().astype(str), ''), mag=magnitudes or None,
                          query_table=output_query)


def match_sources_catalog(catalog: SourcesCatalog, ra: ArrayLike, dec: ArrayLike,
                          limit_angle: float | str | bytes | Angle | u.Quantity, *, mag: ArrayLike | QFloat | None = None,
                          mag_err: ArrayLike | None = None, band: str | None = None, obstime: Time | str | None = None,
                          max_mag_diff: float | None = 1.5, pos_sigma_arcsec: float | None = None,
                          mag_sigma: float = 0.3, zp_offset: float | None = None, estimate_zp: bool = True,
                          one_to_one: bool = True,
                          return_details: bool = False) -> SourcesCatalog | tuple[SourcesCatalog, CatalogMatchResult]:
    """Match sky positions and magnitudes against an ``astropop`` catalog.

    Parameters
    ----------
    catalog
        Reference catalog supporting ``.skycoord()`` and ``.magnitude()``.
    ra, dec
        Observed source coordinates in degrees.
    limit_angle
        Angular gate (treated as arcseconds when passed as a numeric scalar).
    mag, mag_err
        Observed instrumental magnitudes and optional uncertainties.
    band
        Catalog filter name used for magnitude comparison.
    obstime
        Observation epoch for proper-motion propagation prior to matching.
    max_mag_diff
        Maximum allowed magnitude difference after zero-point shift.
    pos_sigma_arcsec
        1-sigma positional uncertainty weight in arcseconds.
    mag_sigma
        Intrinsic magnitude dispersion term in mag.
    zp_offset
        Fixed magnitude zero-point override.
    estimate_zp
        Estimate zero-point automatically when ``zp_offset is None``.
    one_to_one
        Enforce global 1-to-1 bipartite matching.
    return_details
        If ``True``, return ``(matched_catalog, CatalogMatchResult)``.

    Returns
    -------
    SourcesCatalog or tuple of (SourcesCatalog, CatalogMatchResult)
        Row-aligned matched reference ``SourcesCatalog`` (with empty/NaN entries
        for unmatched rows) and optionally the detailed :class:`CatalogMatchResult`.
    """
    ra_arr = np.atleast_1d(np.asarray(ra, dtype=np.float64))
    dec_arr = np.atleast_1d(np.asarray(dec, dtype=np.float64))
    limit_arcsec = (float(limit_angle) if isinstance(limit_angle,
                                                     (int, float, np.number)) else float(Angle(limit_angle).arcsec))

    cat_sk = propagate_proper_motion(catalog.skycoord(), obstime)
    ref_ra = np.atleast_1d(np.asarray(cat_sk.ra.deg, dtype=np.float64))
    ref_dec = np.atleast_1d(np.asarray(cat_sk.dec.deg, dtype=np.float64))

    obs_mag, obs_err, ref_mag, ref_err = _extract_query_and_ref_mags(catalog, mag, mag_err, band)
    result = match_catalog_position_magnitude(ra_arr, dec_arr, ref_ra, ref_dec, obs_mag=obs_mag, ref_mag=ref_mag,
                                              obs_mag_err=obs_err, ref_mag_err=ref_err, limit_angle_arcsec=limit_arcsec,
                                              max_mag_diff=max_mag_diff, pos_sigma_arcsec=pos_sigma_arcsec,
                                              mag_sigma=mag_sigma, zp_offset=zp_offset, estimate_zp=estimate_zp,
                                              one_to_one=one_to_one)
    ncat = _build_matched_sources_catalog(catalog, result.ref_indices, len(ra_arr))
    if return_details:
        return ncat, result
    return ncat
