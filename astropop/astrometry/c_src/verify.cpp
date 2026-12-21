/**
 * Bayesian verification and Astrometry.net batch WCS hypothesis scoring.
 *
 * Implements:
 * - `py_verify_matches_c`: OpenMP nearest-neighbor pre-pass followed by exact
 *   bright-to-faint sequential Bayesian log-odds scoring (`verify_points`).
 * - `py_evaluate_astrometry_hypotheses_c`: Chunked OpenMP batch evaluation of
 *   matched quad hypotheses (hint cone prefilter -> angular scale filter ->
 *   quad similarity residual check -> 2-pass trial TAN WCS -> spherical cone &
 *   field-box reference lookup -> Bayesian log-odds verification) with early
 *   chunk termination once `log_odds_threshold` is reached.
 */

#include "core_math.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace astrometry_core {
namespace {

/// Finds the closest reference point within `tol_sq` for each field point.
/// Runs with OpenMP across field stars while the GIL is released.
void find_nearest_refs_parallel(
    const std::vector<double>& rx, const std::vector<double>& ry,  // Reference pixel coords (SoA).
    const std::vector<double>& fx, const std::vector<double>& fy,  // Field pixel coords (SoA, bright-to-faint).
    double tol_sq,                                                 // Maximum squared Euclidean distance (`px^2`).
    std::vector<int32_t>& best_ref,                                // Output nearest reference index per field star (`-1` if none).
    std::vector<double>& best_d2                                   // Output squared pixel distance to `best_ref`.
) {
    const int32_t n_ref = static_cast<int32_t>(rx.size());
    const int32_t n_fld = static_cast<int32_t>(fx.size());
    best_ref.assign(static_cast<size_t>(n_fld), -1);
    best_d2.assign(static_cast<size_t>(n_fld), std::numeric_limits<double>::infinity());

    AllowThreads allow_threads;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_fld > 32 && n_ref > 32)
#endif
    for (int32_t i = 0; i < n_fld; ++i) {
        const double x = fx[i];
        const double y = fy[i];
        double min_d2 = tol_sq;
        int32_t min_j = -1;
        for (int32_t j = 0; j < n_ref; ++j) {
            const double dx = rx[j] - x;
            const double dy = ry[j] - y;
            const double d2 = dx * dx + dy * dy;
            if (d2 <= min_d2) {
                min_d2 = d2;
                min_j = j;
            }
        }
        best_ref[i] = min_j;
        best_d2[i] = min_d2;
    }
}

/// Evaluates sequential Bayesian log-odds over precomputed `(best_ref, best_d2)`
/// matches, counting distractors (no match within radius) and conflicts
/// (nearest reference already claimed by a brighter field star).
void score_precomputed_matches(
    int32_t n_ref,                                               // Total projected reference star count.
    const std::vector<int32_t>& best_ref,                        // Nearest reference index per field star (`-1` if outside gate).
    const std::vector<double>& best_d2,                          // Squared residual (`px^2`) for each `best_ref`.
    double area, double pixel_error, double distractor_frac,     // Image area (`px^2`), 1-sigma PSF noise (`px`), distractor prior.
    Py_ssize_t n_ref_in_field,                                   // Reference star count expected inside footprint.
    double& best_lo_out,                                         // Output peak cumulative Bayesian log-odds.
    Py_ssize_t& n_dist_out, Py_ssize_t& n_conf_out,              // Output distractor and already-claimed conflict counts.
    std::vector<int32_t>& matched_f, std::vector<int32_t>& matched_r,  // Output matched `(field, reference)` index pairs.
    std::vector<double>& matched_res                             // Output Euclidean pixel residuals (`px`).
) {
    const int32_t n_fld = static_cast<int32_t>(best_ref.size());
    const double sigma2 = pixel_error * pixel_error;
    const double fg_prefactor =
        (1.0 - distractor_frac) * area /
        (2.0 * kPi * sigma2 * static_cast<double>(std::max<Py_ssize_t>(1, n_ref_in_field)));
    const double log_distractor = std::log(distractor_frac);

    std::vector<bool> ref_used(static_cast<size_t>(n_ref), false);
    matched_f.clear();
    matched_r.clear();
    matched_res.clear();

    double cum_lo = 0.0;
    double best_lo = -std::numeric_limits<double>::infinity();
    n_dist_out = 0;
    n_conf_out = 0;

    for (int32_t i = 0; i < n_fld; ++i) {
        const int32_t j = best_ref[i];
        if (j >= 0 && !ref_used[static_cast<size_t>(j)]) {
            // Bright-to-faint ownership: claim reference star `j` and add its Bayes factor.
            ref_used[static_cast<size_t>(j)] = true;
            const double d2 = best_d2[i];
            cum_lo += std::log(distractor_frac + fg_prefactor * std::exp(-0.5 * d2 / sigma2));
            matched_f.push_back(i);
            matched_r.push_back(j);
            matched_res.push_back(std::sqrt(d2));
        } else if (j >= 0) {
            // Conflict: nearest reference star was already claimed by a brighter star.
            cum_lo += log_distractor;
            ++n_conf_out;
        } else {
            // Distractor: no catalog star inside tolerance radius.
            cum_lo += log_distractor;
            ++n_dist_out;
        }
        // Track peak prefix score so unmatched faint tails cannot mask a true solution.
        if (cum_lo > best_lo) {
            best_lo = cum_lo;
        }
    }
    best_lo_out = (n_fld == 0) ? -std::numeric_limits<double>::infinity() : best_lo;
}

enum HypCounter {
    Attempted, DegenerateRejected, HintRejected, ScaleRejected, FitRejected,
    Cones, StarsScanned, ConeCandidates, ProjectedStars, BoxStars, Verifications,
    CounterCount
};
using HypStats = std::array<uint64_t, CounterCount>;
const char* kHypCounterNames[CounterCount] = {
    "attempted", "degenerate_rejected", "hint_rejected", "scale_rejected", "fit_rejected",
    "cones", "stars_scanned", "cone_candidates", "projected_stars", "box_stars", "verifications"
};

/// Immutable configuration and borrowed array views for batch Astrometry.net evaluation.
/// Buffers stay pinned by Python `PyRef`s until after the OpenMP loop finishes.
struct AstrometryHypConfig {
    // Borrowed pointers into native-endian NumPy inputs and field coordinates (SoA).
    const double *pq = nullptr, *sz = nullptr;      // Quad vertex pixels (pq) and catalog unit vectors (sz).
    const int32_t *fq = nullptr, *rq = nullptr;     // Field (fq) and reference (rq) quad vertex index tables.
    const int32_t* pairs = nullptr;                 // Candidate matched `(field_quad_idx, ref_quad_idx)` pairs.
    std::vector<double> fx, fy;                     // Detected field star x/y pixel coordinates.
    const double* stars_mag = nullptr;                  // Optional catalog magnitudes aligned with `sz`.

    // Optional pointing prior and solver flags.
    bool has_hint = false, has_mag = false, allow_reflection = false;  // Enabled priors and parity option.
    double hint_xyz[3] = {0.0, 0.0, 0.0};                              // Field-center ICRS unit vector hint.
    double cos_hint = -2.0;                                            // Minimum dot product with `hint_xyz`.

    // Array dimensions and candidate/verification limits.
    int ny = 0, nx = 0;                             // Detector image height and width (px).
    int32_t dimquads = 4, n_fld = 0, n_stars = 0;   // Asterism arity, field star count, catalog star count.
    int64_t n_pairs = 0;                            // Number of candidate quad hypotheses in `pairs`.
    int max_ref_verify = 300, min_req_matches = 6;  // Cone verification cap and required inlier floor.

    // Projection center, pixel-scale bounds, and Bayesian scoring parameters.
    double crpix0_x = 0.0, crpix0_y = 0.0;                 // 0-based tangent reference pixel (CRPIX - 1).
    double s_lo_rad = 0.0, s_hi_rad = 0.0;                 // Allowed pixel scale bounds (rad/px).
    double diag_px = 0.0, area_px = 1.0;                   // Image diagonal (px) and area (px^2).
    double pixel_error = 1.5, distractor_frac = 0.25;      // 1-sigma astrometric noise (px) and distractor prior.
    double tol_sq = 20.25, q_res_thresh = 6.0;             // Squared match radius (px^2) and quad residual cap (px).
    double log_odds_threshold = 20.0;                      // Early-exit cumulative Bayesian log-odds target.
};

struct BestAstrometryHyp {
    int64_t pair_idx = -1;                                       // Winning index in `pairs` (`-1` if none).
    double log_odds = -std::numeric_limits<double>::infinity();  // Highest achieved cumulative Bayesian log-odds.
    double m_trial[3] = {0.0, 0.0, 0.0};                         // Fitted trial CRVAL tangent unit vector.
    double cd_trial[4] = {0.0, 0.0, 0.0, 0.0};                   // Flattened 2x2 trial CD matrix (rad/px).
    std::vector<int32_t> ref_ids_box, matched_f, matched_r;      // Guard-box catalog IDs and matched (field, ref) pairs.
    std::vector<double> ref_xyz_box, residuals;                  // Guard-box 3D vectors and per-match residuals (px).
};

/// Per-thread scratch storage reused across hypotheses to avoid heap churn.
struct HypEvalScratch {
    std::vector<int32_t> cone_ids, box_ids, mf, mr;      // Cone/box catalog IDs and temporary matched index pairs.
    std::vector<double> box_rx, box_ry, box_xyz, mres;   // Projected box pixel coords, 3D vectors, and residuals.
    std::vector<bool> ref_used;                          // Per-hypothesis strict 1-to-1 reference claim flags.

    HypEvalScratch() {
        cone_ids.reserve(512);
        box_ids.reserve(512);
        box_rx.reserve(512);
        box_ry.reserve(512);
        box_xyz.reserve(512 * 3);
    }
};

/// Deterministic winner selection: higher `log_odds`, breaking ties by smaller
/// hypothesis `pair_idx` so OpenMP and serial runs pick the exact same winner.
inline bool hyp_better(
    double lo, int64_t idx,         // Candidate log-odds and `pairs` row index.
    const BestAstrometryHyp& cur    // Current best hypothesis to compare against.
) {
    return lo > cur.log_odds || (lo == cur.log_odds && (cur.pair_idx < 0 || idx < cur.pair_idx));
}

/// Extracts quad vertices, applies optional pointing-hint cone cut, and checks
/// the backbone arc-length pixel scale against `[0.85 * s_lo_rad, 1.15 * s_hi_rad]`.
bool prepare_quad_pair(
    int64_t k,                        // Hypothesis row index into `cfg.pairs`.
    const AstrometryHypConfig& cfg,   // Immutable configuration and coordinate tables.
    double f_x[4], double f_y[4],     // Output detected pixel coordinates of matched quad vertices.
    double r_xyz_q[4][3],             // Output ICRS unit vectors of matched catalog quad vertices.
    double& trial_scale_rad,          // Output backbone pixel scale estimate in rad/px.
    HypStats* stats
) {
    const int32_t fqi = cfg.pairs[2 * k];
    const int32_t rqi = cfg.pairs[2 * k + 1];
    for (int q = 0; q < cfg.dimquads; ++q) {
        const int32_t si = cfg.fq[fqi * cfg.dimquads + q];
        f_x[q] = cfg.pq[2 * si];
        f_y[q] = cfg.pq[2 * si + 1];
    }
    const double ab_px = std::hypot(f_x[1] - f_x[0], f_y[1] - f_y[0]);
    if (ab_px <= 0.0) {
        if (stats) ++(*stats)[DegenerateRejected];
        return false;
    }

    for (int q = 0; q < cfg.dimquads; ++q) {
        const int32_t ri = cfg.rq[rqi * cfg.dimquads + q];
        r_xyz_q[q][0] = cfg.sz[3 * ri + 0];
        r_xyz_q[q][1] = cfg.sz[3 * ri + 1];
        r_xyz_q[q][2] = cfg.sz[3 * ri + 2];
    }

    if (cfg.has_hint) {
        // Pre-filter against the optional pointing hint using the backbone's spherical midpoint.
        const double qmx = 0.5 * (r_xyz_q[0][0] + r_xyz_q[1][0]);
        const double qmy = 0.5 * (r_xyz_q[0][1] + r_xyz_q[1][1]);
        const double qmz = 0.5 * (r_xyz_q[0][2] + r_xyz_q[1][2]);
        const double qn = std::sqrt(qmx * qmx + qmy * qmy + qmz * qmz);
        const double dot = qmx * cfg.hint_xyz[0] + qmy * cfg.hint_xyz[1] + qmz * cfg.hint_xyz[2];
        if (qn > 0.0 && dot / qn < cfg.cos_hint) {
            if (stats) ++(*stats)[HintRejected];
            return false;
        }
    }

    // Estimate trial pixel scale (rad/px) from spherical backbone arc length with a +-15% margin.
    const double dx = r_xyz_q[1][0] - r_xyz_q[0][0];
    const double dy = r_xyz_q[1][1] - r_xyz_q[0][1];
    const double dz = r_xyz_q[1][2] - r_xyz_q[0][2];
    const double ab_chord = std::sqrt(dx * dx + dy * dy + dz * dz);
    trial_scale_rad = 2.0 * std::asin(std::min(1.0, 0.5 * ab_chord)) / ab_px;
    const bool accepted = trial_scale_rad >= 0.85 * cfg.s_lo_rad && trial_scale_rad <= 1.15 * cfg.s_hi_rad;
    if (!accepted && stats) ++(*stats)[ScaleRejected];
    return accepted;
}

/// Checks 2D quad similarity residual against `q_res_thresh`, then fits a 2-pass
/// trial TAN WCS (`m_trial`, `cd_trial`, `cd_inv`).
bool fit_and_filter_trial_wcs(
    const double f_x[4], const double f_y[4],  // Detected quad corner pixel coordinates.
    const double r_xyz_q[4][3],                // Matched catalog corner unit vectors.
    const AstrometryHypConfig& cfg,            // Problem configuration (arities, `crpix0`, residual gate).
    double m_trial[3],                         // Output fitted trial CRVAL tangent unit vector.
    double cd_trial[4], double cd_inv[4]       // Output 2x2 CD matrix (`rad/px`) and inverse (`px/rad`).
) {
    double q_center[3] = {0.0, 0.0, 0.0};
    for (int q = 0; q < cfg.dimquads; ++q) {
        q_center[0] += r_xyz_q[q][0];
        q_center[1] += r_xyz_q[q][1];
        q_center[2] += r_xyz_q[q][2];
    }
    const double qcn = std::sqrt(
        q_center[0] * q_center[0] + q_center[1] * q_center[1] + q_center[2] * q_center[2]);
    if (qcn <= 0.0) {
        return false;
    }
    q_center[0] /= qcn;
    q_center[1] /= qcn;
    q_center[2] /= qcn;

    double c_q[3], ew_q[3], en_q[3], r_tan_x[4], r_tan_y[4];
    tangent_basis_3d(q_center, c_q, ew_q, en_q);
    for (int q = 0; q < cfg.dimquads; ++q) {
        if (!gnomonic_project_pt(r_xyz_q[q], c_q, ew_q, en_q, r_tan_x[q], r_tan_y[q])) {
            return false;
        }
    }

    Similarity2D sim{};
    if (!fit_similarity_2d(f_x, f_y, r_tan_x, r_tan_y, cfg.dimquads, cfg.allow_reflection, sim)) {
        return false;
    }
    double sum_sq = 0.0;
    for (int q = 0; q < cfg.dimquads; ++q) {
        double px_t = 0.0, py_t = 0.0;
        sim.apply(f_x[q], f_y[q], px_t, py_t);
        const double ex = px_t - r_tan_x[q];
        const double ey = py_t - r_tan_y[q];
        sum_sq += ex * ex + ey * ey;
    }
    // Normalize residual back to detector pixels (`sim.scale` maps px -> rad).
    if (std::sqrt(sum_sq / static_cast<double>(cfg.dimquads)) / std::max(sim.scale, 1e-12) >
        cfg.q_res_thresh) {
        return false;
    }

    return fit_fast_tan_trial(
        f_x, f_y, r_xyz_q, cfg.dimquads, cfg.crpix0_x, cfg.crpix0_y,
        q_center, m_trial, cd_trial, cd_inv);
}

/// Collects reference stars within the field circumradius (`0.65 * diag_px * scale`),
/// sorts brightest-first when magnitudes are supplied, and truncates to `max_ref_verify`.
void collect_cone_stars(
    const double m_trial[3],          // Fitted trial tangent-point unit vector.
    double trial_scale_rad,           // Trial pixel scale in rad/px.
    const AstrometryHypConfig& cfg,   // Catalog vectors, optional magnitudes, and `max_ref_verify` cap.
    std::vector<int32_t>& cone_ids,   // Output catalog star IDs inside field circumradius cone.
    HypStats* stats
) {
    // Enclosing cone radius (`0.65 * diag_px`) gives margin for projection shear near image corners.
    const double cos_field = std::cos(std::min(kPi, 0.65 * cfg.diag_px * trial_scale_rad));
    cone_ids.clear();
    if (stats) { ++(*stats)[Cones]; (*stats)[StarsScanned] += cfg.n_stars; }
    for (int32_t s = 0; s < cfg.n_stars; ++s) {
        const double dot = cfg.sz[3 * s] * m_trial[0] +
                           cfg.sz[3 * s + 1] * m_trial[1] +
                           cfg.sz[3 * s + 2] * m_trial[2];
        if (dot >= cos_field) {
            cone_ids.push_back(s);
        }
    }
    if (stats) (*stats)[ConeCandidates] += cone_ids.size();
    if (cfg.has_mag && cone_ids.size() > 1) {
        std::sort(cone_ids.begin(), cone_ids.end(), [&](int32_t a, int32_t b) {
            return cfg.stars_mag[static_cast<size_t>(a)] < cfg.stars_mag[static_cast<size_t>(b)];
        });
    }
    if (static_cast<int>(cone_ids.size()) > cfg.max_ref_verify) {
        cone_ids.resize(static_cast<size_t>(cfg.max_ref_verify));
    }
}

/// Gnomonically projects `cone_ids` into detector pixel coordinates using `cd_inv`
/// and retains stars inside a 15-pixel guard band around `[0, nx] x [0, ny]`.
void project_cone_stars_to_box(
    const double m_trial[3],          // Trial TAN tangent center unit vector (CRVAL).
    const double cd_inv[4],           // Flattened inverse CD matrix (`px/rad`) from `fit_fast_tan_trial`.
    const AstrometryHypConfig& cfg,   // Image box dimensions and catalog vectors.
    HypEvalScratch& scratch           // Scratch struct owning input `cone_ids` and output `box_*` buffers.
) {
    double ct[3], ewt[3], ent[3];
    tangent_basis_3d(m_trial, ct, ewt, ent);

    scratch.box_ids.clear();
    scratch.box_rx.clear();
    scratch.box_ry.clear();
    scratch.box_xyz.clear();

    const double max_x = static_cast<double>(cfg.nx) + 15.0;
    const double max_y = static_cast<double>(cfg.ny) + 15.0;
    for (int32_t sid : scratch.cone_ids) {
        const double* sp = cfg.sz + 3 * sid;
        double xiw = 0.0, etan = 0.0;
        if (!gnomonic_project_pt(sp, ct, ewt, ent, xiw, etan)) continue;
        // Map West-left `xiw` -> East-left IWC `wx = -xiw`.
        const double wx = -xiw;
        const double wy = etan;
        const double px_v = cd_inv[0] * wx + cd_inv[1] * wy + cfg.crpix0_x;
        const double py_v = cd_inv[2] * wx + cd_inv[3] * wy + cfg.crpix0_y;
        // Keep a 15-pixel guard band outside [0, nx] x [0, ny] to tolerate trial WCS jitter at image edges.
        if (px_v >= -15.0 && px_v <= max_x && py_v >= -15.0 && py_v <= max_y) {
            scratch.box_ids.push_back(sid);
            scratch.box_rx.push_back(px_v);
            scratch.box_ry.push_back(py_v);
            scratch.box_xyz.push_back(sp[0]);
            scratch.box_xyz.push_back(sp[1]);
            scratch.box_xyz.push_back(sp[2]);
        }
    }
}

/// Evaluates hypothesis `k` end-to-end and updates `local_best` if better.
void evaluate_single_hypothesis(
    int64_t k,                        // Hypothesis row index into `cfg.pairs`.
    const AstrometryHypConfig& cfg,   // Immutable configuration and input buffers.
    HypEvalScratch& scratch,          // Thread-local reusable buffers across hypotheses.
    BestAstrometryHyp& local_best,    // Thread-local best hypothesis accumulator.
    HypStats* stats
) {
    if (stats) ++(*stats)[Attempted];
    double f_x[4]{}, f_y[4]{}, r_xyz_q[4][3]{};
    double trial_scale_rad = 0.0;
    if (!prepare_quad_pair(k, cfg, f_x, f_y, r_xyz_q, trial_scale_rad, stats)) {
        return;
    }

    double m_trial[3], cd_trial[4], cd_inv[4];
    if (!fit_and_filter_trial_wcs(f_x, f_y, r_xyz_q, cfg, m_trial, cd_trial, cd_inv)) {
        if (stats) ++(*stats)[FitRejected];
        return;
    }

    collect_cone_stars(m_trial, trial_scale_rad, cfg, scratch.cone_ids, stats);
    if (scratch.cone_ids.empty()) {
        return;
    }

    if (stats) (*stats)[ProjectedStars] += scratch.cone_ids.size();
    project_cone_stars_to_box(m_trial, cd_inv, cfg, scratch);
    if (stats) (*stats)[BoxStars] += scratch.box_ids.size();
    if (scratch.box_ids.empty()) {
        return;
    }

    double lo = -std::numeric_limits<double>::infinity();
    const int32_t n_box = static_cast<int32_t>(scratch.box_ids.size());
    if (stats) ++(*stats)[Verifications];
    verify_points_serial(
        scratch.box_rx.data(), scratch.box_ry.data(), n_box,
        cfg.fx.data(), cfg.fy.data(), cfg.n_fld,
        cfg.tol_sq, cfg.area_px, cfg.pixel_error, cfg.distractor_frac, n_box,
        scratch.mf, scratch.mr, scratch.mres, scratch.ref_used, lo);

    if (static_cast<int>(scratch.mf.size()) >= cfg.min_req_matches &&
        hyp_better(lo, k, local_best)) {
        local_best.pair_idx = k;
        local_best.log_odds = lo;
        std::copy(m_trial, m_trial + 3, local_best.m_trial);
        std::copy(cd_trial, cd_trial + 4, local_best.cd_trial);
        local_best.ref_ids_box = scratch.box_ids;
        local_best.ref_xyz_box = scratch.box_xyz;
        local_best.matched_f = scratch.mf;
        local_best.matched_r = scratch.mr;
        local_best.residuals = scratch.mres;
    }
}

/// Packs the winning Astrometry.net trial WCS and matched IDs into a Python 9-tuple.
PyObject* pack_astrometry_hypothesis(
    const BestAstrometryHyp& best  // Winning hypothesis state materialized as a 9-tuple of NumPy arrays.
) {
    const npy_intp n_box = static_cast<npy_intp>(best.ref_ids_box.size());
    npy_intp d3[1] = {3};
    PyRef m_arr(PyArray_SimpleNew(1, d3, NPY_FLOAT64));
    if (m_arr) {
        std::copy(
            best.m_trial, best.m_trial + 3,
            static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(m_arr.get()))));
    }
    PyRef cd_arr = pack_2d_array(NPY_FLOAT64, 2, 2, best.cd_trial);
    PyRef rids_arr = pack_1d_array(NPY_INT32, best.ref_ids_box);
    PyRef rxyz_arr = pack_2d_array(
        NPY_FLOAT64, n_box, 3, best.ref_xyz_box.empty() ? nullptr : best.ref_xyz_box.data());
    PyRef mf_arr = pack_1d_array(NPY_INT32, best.matched_f);
    PyRef mr_arr = pack_1d_array(NPY_INT32, best.matched_r);
    PyRef mres_arr = pack_1d_array(NPY_FLOAT64, best.residuals);

    if (!m_arr || !cd_arr || !rids_arr || !rxyz_arr || !mf_arr || !mr_arr || !mres_arr) {
        return nullptr;
    }

    return Py_BuildValue(
        "LdNNNNNNN",
        static_cast<long long>(best.pair_idx),
        best.log_odds,
        m_arr.release(),
        cd_arr.release(),
        rids_arr.release(),
        rxyz_arr.release(),
        mf_arr.release(),
        mr_arr.release(),
        mres_arr.release());
}

bool valid_verification(double tol_sq, double area, double pixel_error, double distractor_frac,
                        Py_ssize_t n_ref_in_field) {
    if (!std::isfinite(tol_sq) || tol_sq < 0 || !std::isfinite(area) || area <= 0 ||
        !std::isfinite(pixel_error) || pixel_error <= 0 ||
        !(distractor_frac > 0 && distractor_frac < 1) || n_ref_in_field < 1) {
        PyErr_SetString(PyExc_ValueError, "invalid verification parameters");
        return false;
    }
    return true;
}

bool configure_prior(AstrometryHypConfig& cfg, PyObject* hint_obj, PyObject* mag_obj, PyRef& magnitude_owner) {
    cfg.has_hint = (hint_obj != Py_None);
    if (cfg.has_hint) {
        PyRef h_own(PyArray_FROM_OTF(hint_obj, NPY_FLOAT64, kNativeInFlags));
        PyArrayObject* h_arr = reinterpret_cast<PyArrayObject*>(h_own.get());
        if (!h_arr || PyArray_SIZE(h_arr) != 3) {
            PyErr_SetString(PyExc_ValueError, "hint_xyz must have 3 elements");
            return false;
        }
        const double* hd = static_cast<const double*>(PyArray_DATA(h_arr));
        cfg.hint_xyz[0] = hd[0];
        cfg.hint_xyz[1] = hd[1];
        cfg.hint_xyz[2] = hd[2];
    }

    cfg.has_mag = (mag_obj != Py_None);
    if (cfg.has_mag) {
        magnitude_owner.reset(PyArray_FROM_OTF(mag_obj, NPY_FLOAT64, kNativeInFlags));
        PyArrayObject* m_arr = reinterpret_cast<PyArrayObject*>(magnitude_owner.get());
        if (!m_arr) return false;
        if (PyArray_NDIM(m_arr) != 1 || PyArray_SIZE(m_arr) != cfg.n_stars) {
            PyErr_SetString(PyExc_ValueError, "magnitudes must have one value per catalog star");
            return false;
        }
        cfg.stars_mag = static_cast<const double*>(PyArray_DATA(m_arr));
    }
    return true;
}

bool configure_catalog(AstrometryHypConfig& cfg, PyArrayObject* pq_arr, PyArrayObject* pa_arr,
                       PyArrayObject* fq_arr, PyArrayObject* sz_arr, PyArrayObject* rq_arr, PyArrayObject* pr_arr) {
    if (!pq_arr || !pa_arr || !fq_arr || !sz_arr || !rq_arr || !pr_arr) return false;
    cfg.dimquads = static_cast<int32_t>(PyArray_DIM(fq_arr, 1));
    cfg.n_fld = static_cast<int32_t>(PyArray_DIM(pa_arr, 0));
    cfg.n_stars = static_cast<int32_t>(PyArray_DIM(sz_arr, 0));
    cfg.n_pairs = static_cast<int64_t>(PyArray_DIM(pr_arr, 0));
    if ((cfg.dimquads != 3 && cfg.dimquads != 4) ||
        PyArray_DIM(rq_arr, 1) != cfg.dimquads || PyArray_DIM(pr_arr, 1) != 2) {
        PyErr_SetString(PyExc_ValueError, "invalid quad/pair array dimensions");
        return false;
    }

    cfg.pq = static_cast<const double*>(PyArray_DATA(pq_arr));
    cfg.fq = static_cast<const int32_t*>(PyArray_DATA(fq_arr));
    cfg.sz = static_cast<const double*>(PyArray_DATA(sz_arr));
    cfg.rq = static_cast<const int32_t*>(PyArray_DATA(rq_arr));
    cfg.pairs = static_cast<const int32_t*>(PyArray_DATA(pr_arr));
    split_xy_columns(static_cast<const double*>(PyArray_DATA(pa_arr)), cfg.n_fld, cfg.fx, cfg.fy);
    return true;
}

void reduce_hypotheses(const std::vector<BestAstrometryHyp>& t_best, const std::vector<HypStats>& t_stats,
                       BestAstrometryHyp& global_best, HypStats& totals) {
    for (const auto& counts : t_stats)
        for (size_t i = 0; i < CounterCount; ++i) totals[i] += counts[i];
    for (const auto& tb : t_best) {
        if (tb.pair_idx >= 0 && hyp_better(tb.log_odds, tb.pair_idx, global_best)) {
            global_best = tb;
        }
    }
}

BestAstrometryHyp score_hypotheses(const AstrometryHypConfig& cfg, bool collect_stats, HypStats& totals) {
    BestAstrometryHyp global_best;
    {
        AllowThreads allow_threads;
        // Chunk hypotheses in batches of 1024 so early-exit checks trigger
        // frequently without serializing individual hypotheses.
        constexpr int64_t kChunkSize = 1024;
        for (int64_t start = 0; start < cfg.n_pairs; start += kChunkSize) {
            const int64_t end = std::min(cfg.n_pairs, start + kChunkSize);
            int n_threads = 1;
#ifdef _OPENMP
            n_threads = omp_get_max_threads();
#endif
            std::vector<BestAstrometryHyp> t_best(static_cast<size_t>(n_threads));
            std::vector<HypStats> t_stats(collect_stats ? static_cast<size_t>(n_threads) : 0);

#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                BestAstrometryHyp& local = t_best[static_cast<size_t>(tid)];
                HypEvalScratch scratch;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
                for (int64_t k = start; k < end; ++k) {
                    evaluate_single_hypothesis(k, cfg, scratch, local, collect_stats ? &t_stats[static_cast<size_t>(tid)] : nullptr);
                }
            }

            reduce_hypotheses(t_best, t_stats, global_best, totals);
            if (global_best.pair_idx >= 0 && global_best.log_odds >= cfg.log_odds_threshold) {
                break;
            }
        }
    }
    return global_best;
}

}  // namespace

/// Python binding target:
/// `astropop.astrometry._core.verify_matches_c(ref_xy, field_xy, tol_sq, area, pixel_error, distractor_frac, n_ref_in_field)`.
PyObject* py_verify_matches_c(
    PyObject* /*self*/,  // Unused module handle.
    PyObject* args       // Positional tuple `(ref_xy, field_xy, tol_sq, area, pixel_error, distractor_frac, n_ref_in_field)`.
) {
    PyObject *ref_obj = nullptr, *fld_obj = nullptr;
    double tol_sq = 0.0, area = 0.0, pixel_error = 1.5, distractor_frac = 0.25;
    Py_ssize_t n_ref_in_field = 1;

    if (!PyArg_ParseTuple(
            args, "OOddddn",
            &ref_obj, &fld_obj, &tol_sq, &area, &pixel_error, &distractor_frac, &n_ref_in_field)) {
        return nullptr;
    }

    PyRef ref_arr_owner(PyArray_FROM_OTF(ref_obj, NPY_FLOAT64, kNativeInFlags));
    PyRef fld_arr_owner(PyArray_FROM_OTF(fld_obj, NPY_FLOAT64, kNativeInFlags));
    PyArrayObject* ref_arr = reinterpret_cast<PyArrayObject*>(ref_arr_owner.get());
    PyArrayObject* fld_arr = reinterpret_cast<PyArrayObject*>(fld_arr_owner.get());
    if (!ref_arr || !fld_arr || !valid_points(ref_arr, 2) || !valid_points(fld_arr, 2)) {
        return nullptr;
    }
    if (!valid_verification(tol_sq, area, pixel_error, distractor_frac, n_ref_in_field)) return nullptr;

    const int32_t n_ref = static_cast<int32_t>(PyArray_DIM(ref_arr, 0));
    const int32_t n_fld = static_cast<int32_t>(PyArray_DIM(fld_arr, 0));
    std::vector<double> rx, ry, fx, fy;
    split_xy_columns(static_cast<const double*>(PyArray_DATA(ref_arr)), n_ref, rx, ry);
    split_xy_columns(static_cast<const double*>(PyArray_DATA(fld_arr)), n_fld, fx, fy);
    ref_arr_owner.reset();
    fld_arr_owner.reset();

    std::vector<int32_t> best_ref;
    std::vector<double> best_d2;
    find_nearest_refs_parallel(rx, ry, fx, fy, tol_sq, best_ref, best_d2);

    double best_lo = -std::numeric_limits<double>::infinity();
    Py_ssize_t n_dist = 0, n_conf = 0;
    std::vector<int32_t> matched_f, matched_r;
    std::vector<double> matched_res;
    score_precomputed_matches(
        n_ref, best_ref, best_d2, area, pixel_error, distractor_frac, n_ref_in_field,
        best_lo, n_dist, n_conf, matched_f, matched_r, matched_res);

    PyRef f_arr = pack_1d_array(NPY_INT32, matched_f);
    PyRef r_arr = pack_1d_array(NPY_INT32, matched_r);
    PyRef res_arr = pack_1d_array(NPY_FLOAT64, matched_res);
    if (!f_arr || !r_arr || !res_arr) {
        return nullptr;
    }

    return Py_BuildValue(
        "diiNNN",
        best_lo,
        static_cast<int>(n_dist),
        static_cast<int>(n_conf),
        f_arr.release(),
        r_arr.release(),
        res_arr.release());
}

/// Python binding target: `astropop.astrometry._core.evaluate_astrometry_hypotheses_c(...)`.
PyObject* py_evaluate_astrometry_hypotheses_c(
    PyObject* /*self*/,  // Unused module handle.
    PyObject* args       // 22-argument batch verification tuple forwarded from Python.
) {
    PyObject *pts_q_obj = nullptr, *pts_all_obj = nullptr, *f_quads_obj = nullptr;
    PyObject *stars_xyz_obj = nullptr, *r_quads_obj = nullptr, *pairs_obj = nullptr;
    PyObject *hint_obj = nullptr, *mag_obj = nullptr, *stats_obj = Py_None;
    AstrometryHypConfig cfg{};
    int allow_reflection_int = 0;

    if (!PyArg_ParseTuple(
            args, "OOOOOOiiddddddddiOdOii|O",
            &pts_q_obj, &pts_all_obj, &f_quads_obj, &stars_xyz_obj, &r_quads_obj, &pairs_obj,
            &cfg.ny, &cfg.nx, &cfg.crpix0_x, &cfg.crpix0_y, &cfg.s_lo_rad, &cfg.s_hi_rad,
            &cfg.pixel_error, &cfg.distractor_frac, &cfg.q_res_thresh, &cfg.log_odds_threshold,
            &cfg.max_ref_verify, &hint_obj, &cfg.cos_hint, &mag_obj,
            &allow_reflection_int, &cfg.min_req_matches, &stats_obj)) {
        return nullptr;
    }
    if (stats_obj != Py_None && !PyDict_Check(stats_obj)) {
        PyErr_SetString(PyExc_TypeError, "stats must be a dictionary or None");
        return nullptr;
    }
    HypStats totals{};
    const bool collect_stats = stats_obj != Py_None;
    const double max_match_sigma = cfg.q_res_thresh;
    cfg.allow_reflection = (allow_reflection_int != 0);
    cfg.q_res_thresh = std::max(6.0, 4.0 * cfg.pixel_error);
    const double tol = max_match_sigma * cfg.pixel_error;
    cfg.tol_sq = tol * tol;
    cfg.diag_px = std::hypot(static_cast<double>(cfg.nx), static_cast<double>(cfg.ny));
    cfg.area_px = std::max(1.0, static_cast<double>(cfg.ny) * static_cast<double>(cfg.nx));

    PyRef pq_own(PyArray_FROM_OTF(pts_q_obj, NPY_FLOAT64, kNativeInFlags));
    PyRef pa_own(PyArray_FROM_OTF(pts_all_obj, NPY_FLOAT64, kNativeInFlags));
    PyRef fq_own(PyArray_FROM_OTF(f_quads_obj, NPY_INT32, kNativeInFlags));
    PyRef sz_own(PyArray_FROM_OTF(stars_xyz_obj, NPY_FLOAT64, kNativeInFlags));
    PyRef rq_own(PyArray_FROM_OTF(r_quads_obj, NPY_INT32, kNativeInFlags));
    PyRef pr_own(PyArray_FROM_OTF(pairs_obj, NPY_INT32, kNativeInFlags));
    PyArrayObject* pq_arr = reinterpret_cast<PyArrayObject*>(pq_own.get());
    PyArrayObject* pa_arr = reinterpret_cast<PyArrayObject*>(pa_own.get());
    PyArrayObject* fq_arr = reinterpret_cast<PyArrayObject*>(fq_own.get());
    PyArrayObject* sz_arr = reinterpret_cast<PyArrayObject*>(sz_own.get());
    PyArrayObject* rq_arr = reinterpret_cast<PyArrayObject*>(rq_own.get());
    PyArrayObject* pr_arr = reinterpret_cast<PyArrayObject*>(pr_own.get());

    if (!configure_catalog(cfg, pq_arr, pa_arr, fq_arr, sz_arr, rq_arr, pr_arr)) return nullptr;
    PyRef magnitude_owner;  // Must outlive the entire GIL-free OpenMP region.
    if (!configure_prior(cfg, hint_obj, mag_obj, magnitude_owner)) return nullptr;

    const auto global_best = score_hypotheses(cfg, collect_stats, totals);

    if (collect_stats) {
        for (size_t i = 0; i < CounterCount; ++i) {
            PyRef value(PyLong_FromUnsignedLongLong(totals[i]));
            if (!value || PyDict_SetItemString(stats_obj, kHypCounterNames[i], value.get()) < 0)
                return nullptr;
        }
    }
    if (global_best.pair_idx < 0) {
        Py_RETURN_NONE;
    }
    return pack_astrometry_hypothesis(global_best);
}

}  // namespace astrometry_core
