/**
 * 2D affine/similarity quad consensus scoring kernel (`astropop.astrometry._core`).
 *
 * Implements OpenMP-parallel batch scoring of matched planar asterism pairs for
 * 2D point-set matching: fits an initial quad similarity transform, rejects
 * high-residual quads, gathers greedy 1-to-1 nearest-neighbor inliers, and
 * selects the transform maximizing inlier count (tie-broken by lower RMS and
 * lower pair index).
 */

#include "core_math.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace astrometry_core {
namespace {

/// Immutable problem specification for batch 2D quad matching scoring.
struct QuadScoreConfig {
    // Source/destination point clouds (SoA) and borrowed quad/pair tables.
    std::vector<double> sx, sy, dx, dy;          // Source `(sx, sy)` and destination `(dx, dy)` pixels.
    const int32_t *sq = nullptr, *dq = nullptr;  // Source (sq) and destination (dq) quad vertex tables.
    const int32_t* pairs = nullptr;              // Candidate `(src_quad_idx, dst_quad_idx)` pairs.

    // Problem dimensions, parity, and consensus bounds.
    int32_t dimquads = 4, n_src = 0, n_dst = 0;  // Vertices per asterism and source/destination counts.
    int64_t n_pairs = 0;                         // Total candidate pairs to evaluate.
    int min_matches = 4;                         // Minimum unique 1-to-1 inliers to accept a hypothesis.
    bool allow_reflection = false;               // Allow mirror reflection in 2D similarity fitting.

    // Scale ratio bounds and squared distance gates.
    double scale_lo = 0.5, scale_hi = 2.0;       // Allowed relative backbone scale window.
    double pixel_tol = 3.0, tol_sq = 9.0;        // Field match radius (px) and squared threshold (px^2).
    double q_tol_sq = 20.25;                     // `(1.5 * pixel_tol)^2` prefilter on generating quad corners.
};

struct BestReg {
    int64_t pair_idx = -1;                                  // Winning index in `pairs` (`-1` if none).
    int32_t n_inliers = 0;                                  // Largest unique 1-to-1 consensus count.
    double rms = std::numeric_limits<double>::infinity();   // Inlier root-mean-square residual (px).
    Similarity2D sim{};                                     // Best 2D similarity transform `(src -> dst)`.
    std::vector<int32_t> ks, kd;                            // Matched source (`ks`) and destination (`kd`) indices.
};

struct MatchEdge {
    double d2;       // Squared pixel residual between transformed source and destination star.
    int32_t si, di;  // Source (`si`) and destination (`di`) star indices.
};

/// Per-thread scratch storage reused across candidate pairs.
struct RegScratch {
    std::vector<MatchEdge> edges;  // Raw matches within `pixel_tol` prior to 1-to-1 resolution.
    std::vector<bool> seen_dst;    // Destination claim bitmap enforcing unique 1-to-1 matches.
    std::vector<int32_t> ks, kd;   // Temporary deduplicated source and destination index vectors.

    explicit RegScratch(size_t n_src) { edges.reserve(n_src); }
};

/// Deterministic winner ordering: more inliers -> lower RMS -> smaller pair index.
inline bool reg_better(
    int32_t n_u, double rms, int64_t idx,  // Candidate match count, RMS (`px`), and `pairs` index.
    const BestReg& cur                     // Current best hypothesis to compare against.
) {
    if (n_u != cur.n_inliers) return n_u > cur.n_inliers;
    if (rms != cur.rms) return rms < cur.rms;
    return cur.pair_idx < 0 || idx < cur.pair_idx;
}

void find_nearest_edges(const QuadScoreConfig& cfg, const Similarity2D& sim, RegScratch& scratch) {
    // Project all source stars under the trial similarity and record nearest destination within `pixel_tol`.
    scratch.edges.clear();
    for (int32_t i = 0; i < cfg.n_src; ++i) {
        double wx = 0.0, wy = 0.0;
        sim.apply(cfg.sx[static_cast<size_t>(i)], cfg.sy[static_cast<size_t>(i)], wx, wy);
        double best_d2 = cfg.tol_sq;
        int32_t best_j = -1;
        for (int32_t j = 0; j < cfg.n_dst; ++j) {
            const double ex = cfg.dx[static_cast<size_t>(j)] - wx;
            const double ey = cfg.dy[static_cast<size_t>(j)] - wy;
            const double d2 = ex * ex + ey * ey;
            if (d2 <= best_d2) {
                best_d2 = d2;
                best_j = j;
            }
        }
        if (best_j >= 0) {
            scratch.edges.push_back({best_d2, i, best_j});
        }
    }
}

/// Evaluates hypothesis `k`, fits a 2D quad similarity transform, computes
/// greedy 1-to-1 consensus inliers within `pixel_tol`, and updates `local_best`.
void evaluate_reg_pair(
    int64_t k,                    // Hypothesis index into `cfg.pairs`.
    const QuadScoreConfig& cfg,   // Immutable matching problem config and coordinates.
    RegScratch& scratch,          // Thread-local reusable buffers for edge matching.
    BestReg& local_best           // Thread-local accumulator updated on improvement.
) {
    const int32_t si = cfg.pairs[2 * k];
    const int32_t di = cfg.pairs[2 * k + 1];

    // Gather the 3 or 4 vertex pixel positions for both candidate quads.
    double sx_q[4]{}, sy_q[4]{}, dx_q[4]{}, dy_q[4]{};
    for (int q = 0; q < cfg.dimquads; ++q) {
        const int32_t ps = cfg.sq[si * cfg.dimquads + q];
        const int32_t pd = cfg.dq[di * cfg.dimquads + q];
        sx_q[q] = cfg.sx[static_cast<size_t>(ps)];
        sy_q[q] = cfg.sy[static_cast<size_t>(ps)];
        dx_q[q] = cfg.dx[static_cast<size_t>(pd)];
        dy_q[q] = cfg.dy[static_cast<size_t>(pd)];
    }

    // Filter on relative backbone scale before solving the full 2D similarity fit.
    const double ab_s = std::hypot(sx_q[1] - sx_q[0], sy_q[1] - sy_q[0]);
    if (ab_s <= 0.0) {
        return;
    }
    const double rel_scale = std::hypot(dx_q[1] - dx_q[0], dy_q[1] - dy_q[0]) / ab_s;
    if (rel_scale < cfg.scale_lo || rel_scale > cfg.scale_hi) {
        return;
    }

    Similarity2D sim{};
    if (!fit_similarity_2d(sx_q, sy_q, dx_q, dy_q, cfg.dimquads, cfg.allow_reflection, sim)) {
        return;
    }

    // Reject candidate quads whose vertices exceed 1.5 * pixel_tol before scanning
    // all points (similarity residual must hold tightly on generating corners).
    double max_q_d2 = 0.0;
    for (int q = 0; q < cfg.dimquads; ++q) {
        double wx = 0.0, wy = 0.0;
        sim.apply(sx_q[q], sy_q[q], wx, wy);
        const double ex = wx - dx_q[q];
        const double ey = wy - dy_q[q];
        max_q_d2 = std::max(max_q_d2, ex * ex + ey * ey);
    }
    if (max_q_d2 > cfg.q_tol_sq) {
        return;
    }

    find_nearest_edges(cfg, sim, scratch);

    // Upper bound on unique 1-to-1 inliers is `edges.size()`; prune early if
    // it cannot beat either `min_matches` or the thread's current best count.
    if (static_cast<int32_t>(scratch.edges.size()) <
        std::max<int32_t>(cfg.min_matches, local_best.n_inliers)) {
        return;
    }

    // Greedy 1-to-1 assignment in ascending squared-distance order prevents two
    // source stars from double-counting the same destination star.
    std::sort(scratch.edges.begin(), scratch.edges.end(), [](const MatchEdge& a, const MatchEdge& b) {
        return a.d2 < b.d2;
    });
    scratch.seen_dst.assign(static_cast<size_t>(cfg.n_dst), false);
    scratch.ks.clear();
    scratch.kd.clear();
    double sum_d2 = 0.0;
    for (const auto& e : scratch.edges) {
        if (!scratch.seen_dst[static_cast<size_t>(e.di)]) {
            scratch.seen_dst[static_cast<size_t>(e.di)] = true;
            scratch.ks.push_back(e.si);
            scratch.kd.push_back(e.di);
            sum_d2 += e.d2;
        }
    }

    const int32_t n_u = static_cast<int32_t>(scratch.ks.size());
    if (n_u < cfg.min_matches) {
        return;
    }
    const double rms = std::sqrt(sum_d2 / static_cast<double>(n_u));
    if (reg_better(n_u, rms, k, local_best)) {
        local_best.pair_idx = k;
        local_best.n_inliers = n_u;
        local_best.rms = rms;
        local_best.sim = sim;
        local_best.ks = scratch.ks;
        local_best.kd = scratch.kd;
    }
}

/// Packs `(pair_idx, n_inliers, rms, matrix_3x3, src_idx, dst_idx)` for Python.
PyObject* pack_matching_result(
    const BestReg& best  // Winning hypothesis state to materialize as Python/NumPy objects.
) {
    const double hom[9] = {
        best.sim.a, best.sim.b, best.sim.tx,
        best.sim.c, best.sim.d, best.sim.ty,
        0.0,        0.0,        1.0,
    };
    PyRef mat_arr = pack_2d_array(NPY_FLOAT64, 3, 3, hom);
    PyRef ks_arr = pack_1d_array(NPY_INT32, best.ks);
    PyRef kd_arr = pack_1d_array(NPY_INT32, best.kd);
    if (!mat_arr || !ks_arr || !kd_arr) {
        return nullptr;
    }

    return Py_BuildValue(
        "LidNNN",
        static_cast<long long>(best.pair_idx),
        static_cast<int>(best.n_inliers),
        best.rms,
        mat_arr.release(),
        ks_arr.release(),
        kd_arr.release());
}

BestReg score_quad_pairs(const QuadScoreConfig& cfg) {
    // Stop adding chunks once an 80% field consensus with sub-half-tolerance RMS is found.
    const int32_t early_stop =
        std::max<int32_t>(cfg.min_matches, static_cast<int32_t>(0.8 * std::min(cfg.n_src, cfg.n_dst)));

    BestReg global_best;
    {
        AllowThreads allow_threads;
        // Batch hypotheses in 1024-pair chunks so we can stop early once an 80%
        // field overlap with sub-half-tolerance RMS is achieved.
        constexpr int64_t kChunkSize = 1024;
        for (int64_t start = 0; start < cfg.n_pairs; start += kChunkSize) {
            const int64_t end = std::min(cfg.n_pairs, start + kChunkSize);
            int n_threads = 1;
#ifdef _OPENMP
            n_threads = omp_get_max_threads();
#endif
            std::vector<BestReg> t_best(static_cast<size_t>(n_threads));

#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                BestReg& local = t_best[static_cast<size_t>(tid)];
                RegScratch scratch(static_cast<size_t>(cfg.n_src));

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
                for (int64_t k = start; k < end; ++k) {
                    evaluate_reg_pair(k, cfg, scratch, local);
                }
            }

            // Deterministically reduce thread-local winners after each OpenMP chunk.
            for (const auto& tb : t_best) {
                if (tb.pair_idx >= 0 && reg_better(tb.n_inliers, tb.rms, tb.pair_idx, global_best)) {
                    global_best = tb;
                }
            }
            if (global_best.n_inliers >= early_stop && global_best.rms < 0.5 * cfg.pixel_tol) {
                break;
            }
        }
    }
    return global_best;
}

}  // namespace

/// Python binding target: `astropop.astrometry._core.score_quad_hypotheses_c(...)`.
PyObject* py_score_quad_hypotheses_c(
    PyObject* /*self*/,  // Unused module handle.
    PyObject* args       // Tuple `(src, dst, sq, dq, pairs, scale_lo, scale_hi, pixel_tol, allow_reflection, min_matches)`.
) {
    PyObject *src_obj = nullptr, *dst_obj = nullptr;
    PyObject *sq_obj = nullptr, *dq_obj = nullptr, *pairs_obj = nullptr;
    QuadScoreConfig cfg{};
    int allow_reflection_int = 0;

    if (!PyArg_ParseTuple(
            args, "OOOOOdddii",
            &src_obj, &dst_obj, &sq_obj, &dq_obj, &pairs_obj,
            &cfg.scale_lo, &cfg.scale_hi, &cfg.pixel_tol, &allow_reflection_int, &cfg.min_matches)) {
        return nullptr;
    }
    cfg.allow_reflection = (allow_reflection_int != 0);
    cfg.tol_sq = cfg.pixel_tol * cfg.pixel_tol;
    cfg.q_tol_sq = (1.5 * cfg.pixel_tol) * (1.5 * cfg.pixel_tol);

    PyRef src_own(PyArray_FROM_OTF(src_obj, NPY_FLOAT64, kNativeInFlags));
    PyRef dst_own(PyArray_FROM_OTF(dst_obj, NPY_FLOAT64, kNativeInFlags));
    PyRef sq_own(PyArray_FROM_OTF(sq_obj, NPY_INT32, kNativeInFlags));
    PyRef dq_own(PyArray_FROM_OTF(dq_obj, NPY_INT32, kNativeInFlags));
    PyRef pr_own(PyArray_FROM_OTF(pairs_obj, NPY_INT32, kNativeInFlags));
    if (!src_own || !dst_own || !sq_own || !dq_own || !pr_own) {
        return nullptr;
    }

    PyArrayObject* src_arr = reinterpret_cast<PyArrayObject*>(src_own.get());
    PyArrayObject* dst_arr = reinterpret_cast<PyArrayObject*>(dst_own.get());
    PyArrayObject* sq_arr = reinterpret_cast<PyArrayObject*>(sq_own.get());
    PyArrayObject* dq_arr = reinterpret_cast<PyArrayObject*>(dq_own.get());
    PyArrayObject* pr_arr = reinterpret_cast<PyArrayObject*>(pr_own.get());

    cfg.dimquads = static_cast<int32_t>(PyArray_DIM(sq_arr, 1));
    cfg.n_src = static_cast<int32_t>(PyArray_DIM(src_arr, 0));
    cfg.n_dst = static_cast<int32_t>(PyArray_DIM(dst_arr, 0));
    cfg.n_pairs = static_cast<int64_t>(PyArray_DIM(pr_arr, 0));
    if ((cfg.dimquads != 3 && cfg.dimquads != 4) ||
        PyArray_DIM(dq_arr, 1) != cfg.dimquads || PyArray_DIM(pr_arr, 1) != 2) {
        PyErr_SetString(PyExc_ValueError, "invalid quad/pair array dimensions");
        return nullptr;
    }

    split_xy_columns(static_cast<const double*>(PyArray_DATA(src_arr)), cfg.n_src, cfg.sx, cfg.sy);
    split_xy_columns(static_cast<const double*>(PyArray_DATA(dst_arr)), cfg.n_dst, cfg.dx, cfg.dy);
    cfg.sq = static_cast<const int32_t*>(PyArray_DATA(sq_arr));
    cfg.dq = static_cast<const int32_t*>(PyArray_DATA(dq_arr));
    cfg.pairs = static_cast<const int32_t*>(PyArray_DATA(pr_arr));

    const auto global_best = score_quad_pairs(cfg);
    if (global_best.pair_idx < 0 || global_best.n_inliers < cfg.min_matches) {
        Py_RETURN_NONE;
    }
    return pack_matching_result(global_best);
}

}  // namespace astrometry_core
