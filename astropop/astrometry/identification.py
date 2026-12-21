"""Conservative, magnitude-aware catalog identification at known sky positions.

Likelihood-ratio associations have an explicit no-counterpart alternative.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from astropy import units as u
from astropy.coordinates import Angle
from astropy.time import Time
from numpy.typing import ArrayLike

from ..math import QFloat
from .core.catalog_match import (_build_matched_sources_catalog, _extract_query_and_ref_mags,
                                 _solve_bipartite_components)
from .core.geometry import propagate_proper_motion, radec_to_xyz
from .core.kdtree import RadiusKDTree
from .core.validation import float_array, integer, positive_scalar
from .photometry import PhotometricCalibration, fit_photometry, fit_zero_point

if TYPE_CHECKING:
    from ..catalogs import SourcesCatalog

__all__ = [
    'SourceIdentification', 'FieldCalibration', 'identify_catalog_sources', 'identify_sources_catalog',
    'calibrate_catalog_field']
_ARCSEC = 180 / np.pi * 3600


def _array(value: ArrayLike, n: int, name: str, *, broadcast: bool = False, error: bool = False) -> np.ndarray:
    arr = np.atleast_1d(float_array(value))
    if broadcast and arr.shape == (1,):
        arr = np.full(n, arr[0])
    if arr.shape != (n,):
        raise ValueError(f'{name} must have shape ({n},).')
    if error and (np.any(np.isinf(arr)) or np.any(arr[np.isfinite(arr)] < 0)):
        raise ValueError(f'{name} must contain nonnegative errors or NaN.')
    return arr


@dataclass
class SourceIdentification:
    """Row-aligned identification and local candidate diagnostics.

    ``ref_indices`` is -1 when rejected. ``probability`` is the selected local
    reliability; it is NOT a global posterior after the one-to-one assignment.
    ``reference_probability`` measures reverse competition from detections for
    a locally accepted candidate; it is also exposed when that edge is rejected.
    ``best_probability`` includes rejected candidates. ``no_match_probability``
    describes the local no-counterpart hypothesis. Probabilities are conditional
    on the supplied noise, background and counterpart-prior models.
    """

    ref_indices: np.ndarray
    sep_arcsec: np.ndarray
    mag_residual: np.ndarray
    probability: np.ndarray
    reference_probability: np.ndarray
    best_probability: np.ndarray
    no_match_probability: np.ndarray
    candidate_count: np.ndarray
    status: np.ndarray
    zero_point: float
    zero_point_error: float
    zero_point_fit: PhotometricCalibration | None
    seed_obs_indices: np.ndarray
    background_density_arcsec2: np.ndarray

    @property
    def matched_mask(self) -> np.ndarray:
        return self.ref_indices >= 0

    @property
    def n_matched(self) -> int:
        return int(self.matched_mask.sum())


@dataclass
class FieldCalibration:
    """Catalog identification and an absolute field-standard calibration.

    Calibration masks/residuals refer to the original observed-source rows.
    Identification magnitudes are used for selection, so independent holdouts
    are needed to assess the resulting photometric errors.
    """

    identification: SourceIdentification
    calibration: PhotometricCalibration


def _coordinates(obs_ra_deg: ArrayLike, obs_dec_deg: ArrayLike, ref_ra_deg: ArrayLike,
                 ref_dec_deg: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ora = np.atleast_1d(float_array(obs_ra_deg))
    rra = np.atleast_1d(float_array(ref_ra_deg))
    if ora.ndim != 1 or rra.ndim != 1:
        raise ValueError('Right ascensions must be one-dimensional.')
    n, nr = len(ora), len(rra)
    ode = _array(obs_dec_deg, n, 'obs_dec_deg')
    rde = _array(ref_dec_deg, nr, 'ref_dec_deg')
    for dec in (ode, rde):
        if np.any(np.abs(dec[np.isfinite(dec)]) > 90):
            raise ValueError('Declinations must be between -90 and 90 degrees.')
    return ora, ode, rra, rde


def _variability(variability_fraction: ArrayLike, variability_sigma: float, nr: int) -> tuple[np.ndarray, float]:
    fraction = _array(variability_fraction, nr, 'variability_fraction', broadcast=True)
    if not np.all((fraction >= 0) & (fraction <= 1)):
        raise ValueError('variability_fraction must be between 0 and 1')
    sigma_var = positive_scalar(variability_sigma, 'variability_sigma')
    return fraction, sigma_var


def _correct_reference(rm: np.ndarray, re: np.ndarray, ref_systematic_error: ArrayLike, ref_color: ArrayLike | None,
                       color_term: float, color_pivot: float) -> tuple[np.ndarray, np.ndarray]:
    nr = len(rm)
    systematic = _array(ref_systematic_error, nr, 'ref_systematic_error', broadcast=True, error=True)
    if not np.all(np.isfinite(systematic)):
        raise ValueError('ref_systematic_error must be finite')
    if np.any(systematic):
        re = np.hypot(re, systematic)
    if not np.isfinite(color_term) or not np.isfinite(color_pivot):
        raise ValueError('color_term and color_pivot must be finite')
    if color_term:
        if ref_color is None:
            raise ValueError('ref_color is required for a nonzero color_term')
        rm = rm + color_term * (_array(ref_color, nr, 'ref_color') - color_pivot)
    return rm, re


def _validate_zero_point(zero_point: float | None, zp_error: float) -> float | None:
    if zero_point is not None:
        zero_point = float(zero_point)
        if not np.isfinite(zero_point):
            raise ValueError('zero_point must be finite.')
    elif zp_error:
        raise ValueError('zero_point_error requires an explicit zero_point.')
    return zero_point


def _background(rm: np.ndarray, ri: np.ndarray, background_density_arcsec2: ArrayLike | None,
                background_mag_width: float | None, background_mag_pdf: ArrayLike | None,
                ) -> tuple[float | None, np.ndarray]:
    density = (None if background_density_arcsec2 is None else positive_scalar(background_density_arcsec2,
                                                                               'background_density_arcsec2'))
    width = (None if background_mag_width is None else positive_scalar(background_mag_width, 'background_mag_width'))
    if background_mag_pdf is not None:
        if width is not None:
            raise ValueError('Use only one of background_mag_pdf and background_mag_width.')
        pdf = _array(background_mag_pdf, len(rm), 'background_mag_pdf')[ri]
        if not np.all(np.isfinite(pdf) & (pdf > 0)):
            raise ValueError('background_mag_pdf must be finite and positive for usable stars.')
        log_background = np.log(pdf)
    else:
        if width is None:
            width = max(float(np.ptp(rm[ri])) + 1, 1.0) if len(ri) else 1.0
        log_background = np.full(len(ri), -np.log(width))
    return density, log_background


def _candidate_pairs(oxyz: np.ndarray, rxyz: np.ndarray, radius: float,
                     pair_limit: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.zeros(len(oxyz), dtype=np.intp)
    neighbors = np.empty(0, dtype=np.intp)
    if len(rxyz) and len(oxyz):
        tree = RadiusKDTree(rxyz)
        chord = 2 * np.sin(radius / _ARCSEC / 2)
        counts = cast(np.ndarray, tree.query_ball_point(oxyz, r=chord, return_length=True))
        total = int(np.sum(counts))
        if total > pair_limit:
            raise ValueError('Too many catalog candidate pairs; reduce the radius or split the field.')
        if total:
            candidates = cast(list[list[int]], tree.query_ball_point(oxyz, r=chord))
            neighbors = np.fromiter(chain.from_iterable(candidates), np.intp, count=total)
            del candidates
    offsets = np.r_[0, np.cumsum(counts)]
    return counts, neighbors, offsets


def identify_catalog_sources(
    obs_ra_deg: ArrayLike, obs_dec_deg: ArrayLike, ref_ra_deg: ArrayLike, ref_dec_deg: ArrayLike, *, obs_mag: ArrayLike,
    ref_mag: ArrayLike, obs_mag_err: ArrayLike, ref_mag_err: ArrayLike, obs_pos_err_arcsec: ArrayLike = 0.2,
    ref_pos_err_arcsec: ArrayLike = 0.1, search_radius_arcsec: float = 3.0, position_floor_arcsec: float = 0.05,
    magnitude_floor: float = 0.05, zero_point: float | None = None, zero_point_error: float = 0.0,
    min_standards: int = 5, counterpart_prior: float = 0.9, min_probability: float = 0.95,
    background_density_arcsec2: ArrayLike | None = None, background_mag_width: float | None = None,
    background_mag_pdf: ArrayLike | None = None, variability_fraction: float = 0.0, variability_sigma: float = 0.7,
    ref_color: ArrayLike | None = None, color_term: float = 0.0, color_pivot: float = 0.0,
    ref_systematic_error: ArrayLike = 0.0, max_candidate_pairs: int = 1_000_000, max_component_cells: int = 4_000_000,
) -> SourceIdentification:
    """Identify stars from position and compatible-passband photometry.

    Coordinates are degrees at a common epoch; positional errors are isotropic
    one-sigma errors *per coordinate* in arcseconds. Magnitude errors are required
    one-sigma values. Missing measurements are left unmatched. Automatic zero-point
    fitting requires ``min_standards`` mutually isolated spatial pairs, robustly
    retained by :func:`~astropop.astrometry.photometry.fit_zero_point`.
    Otherwise supply a measured ``zero_point`` and its ``zero_point_error``
    explicitly. Isolated inlier seeds are scored using
    leave-one-out mean offsets to avoid fitting their own magnitude residual away.

    ``counterpart_prior`` is the probability of a usable counterpart within the
    search aperture (strictly between 0 and 1). ``min_probability`` must exceed .5,
    ensuring that locally ambiguous candidates are rejected. Background density is
    that of usable reference stars per arcsec². If omitted, a conservative local
    count/aperture-area estimate (including candidates, minimum count one) is used.
    Optional ``background_mag_pdf`` supplies a normalized field-star density
    evaluated at each original reference magnitude, in inverse magnitudes.
    Values for usable references must be finite and positive. This replaces
    ``background_mag_width``. By default the distribution is uniform over ``background_mag_width``;
    default is the usable catalog span plus one magnitude, at least one. Supply a
    representative catalog subset. The Gaussian
    models are approximations, not guarantees of empirical false-match rates.

    Optional variability_fraction (scalar or per reference) mixes a second
    Gaussian with added variability_sigma in magnitudes. The predicted
    reference magnitude is ref_mag + color_term * (ref_color - color_pivot).
    ref_systematic_error adds independent scatter in quadrature. Supply an
    explicit zero point when there is no stable population for seeding.

    Candidates compete with each other and a no-match hypothesis. Accepted edges
    must also beat other detections competing for the same reference at the same
    threshold. They are assigned one-to-one, with unmatched rows allowed. Memory
    guards raise for excessive candidate counts or connected assignment matrices. See the technical
    documentation for the likelihood normalization, seed selection and caveats.
    """
    ora, ode, rra, rde = _coordinates(obs_ra_deg, obs_dec_deg, ref_ra_deg, ref_dec_deg)
    n, nr = len(ora), len(rra)
    om = _array(obs_mag, n, 'obs_mag')
    rm = _array(ref_mag, nr, 'ref_mag')
    oe = _array(obs_mag_err, n, 'obs_mag_err', error=True)
    re = _array(ref_mag_err, nr, 'ref_mag_err', error=True)
    fraction, sigma_var = _variability(variability_fraction, variability_sigma, nr)
    mixture = bool(np.any(fraction))
    rm, re = _correct_reference(rm, re, ref_systematic_error, ref_color, color_term, color_pivot)
    op = _array(obs_pos_err_arcsec, n, 'obs_pos_err_arcsec', broadcast=True, error=True)
    rp = _array(ref_pos_err_arcsec, nr, 'ref_pos_err_arcsec', broadcast=True, error=True)
    radius = positive_scalar(search_radius_arcsec, 'search_radius_arcsec')
    if radius > 3600:
        raise ValueError('search_radius_arcsec must not exceed 3600 for the tangent-plane likelihood.')
    pfloor = positive_scalar(position_floor_arcsec, 'position_floor_arcsec')
    mfloor = positive_scalar(magnitude_floor, 'magnitude_floor')
    zp_error = positive_scalar(zero_point_error, 'zero_point_error', allow_zero=True)
    minimum = integer(min_standards, 'min_standards', minimum=3)
    pair_limit = integer(max_candidate_pairs, 'max_candidate_pairs', minimum=1)
    cells = integer(max_component_cells, 'max_component_cells', minimum=1)
    prior = positive_scalar(counterpart_prior, 'counterpart_prior')
    threshold = positive_scalar(min_probability, 'min_probability')
    if prior >= 1 or not 0.5 < threshold < 1:
        raise ValueError('Require 0 < counterpart_prior < 1 and .5 < min_probability < 1.')
    zero_point = _validate_zero_point(zero_point, zp_error)
    ovalid = (np.isfinite(ora) & np.isfinite(ode) & np.isfinite(om) & np.isfinite(oe) & np.isfinite(op))
    rvalid = (np.isfinite(rra) & np.isfinite(rde) & np.isfinite(rm) & np.isfinite(re) & np.isfinite(rp))
    oi, ri = np.flatnonzero(ovalid), np.flatnonzero(rvalid)
    oxyz, rxyz = radec_to_xyz(ora[oi], ode[oi]), radec_to_xyz(rra[ri], rde[ri])
    density, log_background = _background(rm, ri, background_density_arcsec2, background_mag_width, background_mag_pdf)
    counts, neighbors, offsets = _candidate_pairs(oxyz, rxyz, radius, pair_limit)
    # Only mutually isolated detections can constrain the offset.
    degree = np.bincount(neighbors, minlength=len(ri))
    singles = np.flatnonzero(counts == 1)
    refs = neighbors[offsets[singles]]
    isolated = degree[refs] == 1
    seed_obs = oi[singles[isolated]]
    seed_ref = ri[refs[isolated]]
    zpfit = None
    offsets_by_obs = np.empty(n)
    errors_by_obs = np.empty(n)
    extra_scatter = 0.0
    if zero_point is None:
        if len(seed_obs) < minimum:
            raise ValueError(
                f'Need {minimum} isolated photometric pairs to determine the zero point; supply zero_point explicitly.')
        zpfit = fit_zero_point(om[seed_obs], rm[seed_ref], oe[seed_obs], re[seed_ref], min_stars=minimum,
                               bootstrap_samples=0)
        zero_point, zp_error = zpfit.zero_point, zpfit.zero_point_error
        extra_scatter = zpfit.intrinsic_scatter
    offsets_by_obs.fill(zero_point)
    errors_by_obs.fill(zp_error)
    if zpfit is not None:
        kept_obs = seed_obs[zpfit.inlier_mask]
        kept_ref = seed_ref[zpfit.inlier_mask]
        weight = 1 / (oe[kept_obs]**2 + re[kept_ref]**2 + extra_scatter**2)
        # Prefix/suffix sums avoid subtracting a dominant star from the total,
        # which loses all other weights at extreme precision ratios.
        centered_delta = rm[kept_ref] - om[kept_obs] - zero_point
        prefix_weight = np.r_[0.0, np.cumsum(weight)]
        suffix_weight = np.r_[np.cumsum(weight[::-1])[::-1], 0.0]
        prefix_delta = np.r_[0.0, np.cumsum(weight * centered_delta)]
        suffix_delta = np.r_[np.cumsum((weight * centered_delta)[::-1])[::-1], 0.0]
        remaining_weight = prefix_weight[:-1] + suffix_weight[1:]
        offsets_by_obs[kept_obs] += (prefix_delta[:-1] + suffix_delta[1:]) / remaining_weight
        errors_by_obs[kept_obs] = np.sqrt(1 / remaining_weight)
    indices = np.full(n, -1, dtype=int)
    separations = np.full(n, np.nan)
    residuals = np.full(n, np.nan)
    probability = np.full(n, np.nan)
    reverse_probability = np.full(n, np.nan)
    best = np.zeros(n)
    no_match = np.ones(n)
    count = np.zeros(n, dtype=int)
    status = np.full(n, 'invalid', dtype='<U20')
    status[ovalid] = 'no_candidates'
    used_density = np.full(n, np.nan)
    edges, edge_probability = [], {}
    reference_normalizer = np.zeros(nr)
    count[oi] = counts
    used_density[oi] = (density if density is not None else np.maximum(counts, 1) / (np.pi * radius**2))
    # Batch whole apertures so each local normalization sees every competitor.
    # Reverse competition spans batches and is evaluated only after all queries.
    start = 0
    while start < len(oi):
        stop = max(start + 1, int(np.searchsorted(offsets, offsets[start] + 65536, side='right')) - 1)
        local = np.repeat(np.arange(start, stop), counts[start:stop])
        ref = neighbors[offsets[start]:offsets[stop]]
        start = stop
        if not len(ref):
            continue
        i, j = oi[local], ri[ref]
        chord = np.linalg.norm(oxyz[local] - rxyz[ref], axis=1)
        sep = 2 * np.arcsin(np.clip(chord / 2, 0, 1)) * _ARCSEC
        dm = om[i] + offsets_by_obs[i] - rm[j]
        pv = op[i]**2 + rp[j]**2 + pfloor**2
        mv = (oe[i]**2 + re[j]**2 + mfloor**2 + extra_scatter**2 + errors_by_obs[i]**2)
        log_spatial = (-0.5 * sep**2 / pv - np.log(2 * np.pi * pv) - np.log(-np.expm1(-(radius**2) / (2 * pv))))
        log_photometric = -0.5 * dm**2 / mv - 0.5 * np.log(2 * np.pi * mv)
        if mixture:
            wide = mv + sigma_var**2
            log_variable = -0.5 * dm**2 / wide - 0.5 * np.log(2 * np.pi * wide)
            with np.errstate(divide='ignore'):
                log_photometric = np.logaddexp(
                    np.log1p(-fraction[j]) + log_photometric,
                    np.log(fraction[j]) + log_variable)
        log_lr = (log_spatial + log_photometric - np.log(used_density[i]) - log_background[ref])
        log_odds = np.log(prior / (1 - prior)) + log_lr
        np.logaddexp.at(reference_normalizer, j, log_odds)
        # Candidates are contiguous by observation. Include unit no-match odds.
        first = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
        rows = i[first]
        log_total = np.logaddexp.reduceat(log_odds, first)
        norm = np.logaddexp(0.0, log_total)
        probs = np.exp(log_odds - np.repeat(norm, count[rows]))
        best[rows] = np.maximum.reduceat(probs, first)
        no_match[rows] = np.exp(-norm)
        status[rows] = np.where(np.add.reduceat(probs, first) >= threshold, 'ambiguous', 'incompatible')
        for k in np.flatnonzero(probs >= threshold):
            row, col = int(i[k]), int(j[k])
            edges.append((row, col, float(-log_odds[k]), float(sep[k]), float(dm[k])))
            edge_probability[row, col] = probs[k]
            status[row] = 'conflict'
    eligible = []
    for edge in edges:
        i, j, cost, _, _ = edge
        reverse_probability[i] = np.exp(-cost - reference_normalizer[j])
        if reverse_probability[i] >= threshold:
            eligible.append(edge)
    chosen = _solve_bipartite_components(eligible, unmatched_cost=0.0, max_component_cells=cells)
    for i, (j, _, sep, dm) in chosen.items():
        indices[i], separations[i], residuals[i] = j, sep, dm
        probability[i] = edge_probability[i, j]
        status[i] = 'matched'
    return SourceIdentification(indices, separations, residuals, probability, reverse_probability, best, no_match,
                                count, status, zero_point, zp_error, zpfit, seed_obs, used_density)


def identify_sources_catalog(catalog: SourcesCatalog, ra: ArrayLike, dec: ArrayLike,
                             limit_angle: float | str | u.Quantity = 3.0, *, mag: ArrayLike | QFloat,
                             mag_err: ArrayLike | None = None, band: str | None = None,
                             obstime: Time | str | None = None, return_details: bool = False, **kwargs: Any,
                             ) -> SourcesCatalog | tuple[SourcesCatalog, SourceIdentification]:
    """Astropop SourcesCatalog adapter with proper-motion propagation.

    ``mag`` can be a QFloat. Reference and observed magnitude errors are required
    (missing rows remain unmatched); choose ``band`` explicitly for mixed catalogs.
    Other keyword arguments are passed to :func:`identify_catalog_sources`.
    """
    obs_mag, obs_err, ref_mag, ref_err = _extract_query_and_ref_mags(catalog, mag, mag_err, band)
    if obs_err is None or ref_err is None:
        raise ValueError('Observed and reference magnitude uncertainties are required.')
    coords = propagate_proper_motion(catalog.skycoord(), obstime)
    radius = (float(limit_angle) if isinstance(limit_angle,
                                               (int, float, np.number)) else float(Angle(limit_angle).arcsec))
    result = identify_catalog_sources(ra, dec, coords.ra.deg, coords.dec.deg, obs_mag=obs_mag, ref_mag=ref_mag,
                                      obs_mag_err=obs_err, ref_mag_err=ref_err, search_radius_arcsec=radius, **kwargs)
    matched = _build_matched_sources_catalog(catalog, result.ref_indices, len(result.ref_indices))
    return (matched, result) if return_details else matched


def calibrate_catalog_field(obs_ra_deg: ArrayLike, obs_dec_deg: ArrayLike, ref_ra_deg: ArrayLike,
                            ref_dec_deg: ArrayLike, *, obs_mag: ArrayLike, ref_mag: ArrayLike, obs_mag_err: ArrayLike,
                            ref_mag_err: ArrayLike, identification_options: dict[str, Any] | None = None,
                            calibration_options: dict[str, Any] | None = None) -> FieldCalibration:
    """Identify standards, then fit their photometric calibration.

    ``calibration_options`` accepts arguments for
    :func:`~astropop.astrometry.photometry.fit_photometry`. Supply predictors
    and quality masks in *observed-row order*. Unmatched rows are excluded.
    Returned residuals/masks also have observed-row order. Use held-out targets to
    validate errors: catalog identification itself selects on magnitude agreement.
    """
    result = identify_catalog_sources(obs_ra_deg, obs_dec_deg, ref_ra_deg, ref_dec_deg, obs_mag=obs_mag,
                                      ref_mag=ref_mag, obs_mag_err=obs_mag_err, ref_mag_err=ref_mag_err,
                                      **(identification_options or {}))
    reference = np.full(len(result.ref_indices), np.nan)
    reference_error = reference.copy()
    matched = result.matched_mask
    reference[matched] = float_array(ref_mag)[result.ref_indices[matched]]
    reference_error[matched] = float_array(ref_mag_err)[result.ref_indices[matched]]
    calibration = fit_photometry(obs_mag, reference, obs_mag_err, reference_error, **(calibration_options or {}))
    return FieldCalibration(result, calibration)
