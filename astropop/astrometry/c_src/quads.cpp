/**
 * Geometric hash quad extraction kernels (2D planar and 3D spherical).
 *
 * Implements OpenMP-parallel extraction of Astrometry.net 3-star ("triangle")
 * and 4-star ("quad") geometric hash codes in a scale-, rotation-, and mirror-
 * invariant coordinate frame anchored on backbone pair (A, B) -> ((0,0), (1,1)).
 */

#include "core_math.hpp"

#include <atomic>
#include <chrono>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace astrometry_core {
namespace {

/// Canonicalized asterism with sorted star indices and hash coordinates.
struct QuadCandidate {
    int32_t i0, i1, i2, i3;  // Backbone (i0, i1) and interior (i2, i3); i3 == -1 for 3-star triangles.
    double c0, c1, c2, c3;   // Hash coordinates (cx, cy[, dx, dy]) in the (i0=(0,0), i1=(1,1)) frame.
};

/// Candidate star projected into the `(A, B)` similarity frame.
struct InnerStar {
    int32_t idx;     // Index of the interior star in the input coordinate array.
    double ux, uy;   // Coordinates normalized so backbone endpoints lie at (0, 0) and (1, 1).
};

/// Deterministic priority key favoring brighter (lower-index) star tuples.
/// Matches Python's tie-breaking rule so single- and multi-threaded runs agree.
inline auto quad_priority(
    const QuadCandidate& q  // Candidate quad whose brightness-ordered indices are scored.
) {
    const int64_t sum = static_cast<int64_t>(q.i0) + q.i1 + q.i2 + std::max(q.i3, 0);
    return std::make_tuple(sum, std::max({q.i0, q.i1, q.i2, q.i3}), q.i0, q.i1, q.i2, q.i3);
}

inline bool quad_better(
    const QuadCandidate& a, const QuadCandidate& b  // Candidates compared by `quad_priority(a) < quad_priority(b)`.
) {
    return quad_priority(a) < quad_priority(b);
}

/// Fixed-capacity max-heap under `quad_better` retaining the top-`limit` quads.
/// `limit == 0` disables the cap (retains all candidates).
struct BoundedQuads {
    std::vector<QuadCandidate> rows;  // Heap-ordered quad candidates (`rows.front()` is worst kept).
    size_t limit;                     // Capacity cap; `0` means keep all extracted quads.

    explicit BoundedQuads(size_t cap) : limit(cap) {}

    void push_back(const QuadCandidate& q) {
        if (!limit || rows.size() < limit) {
            rows.push_back(q);
            std::push_heap(rows.begin(), rows.end(), quad_better);
        } else if (quad_better(q, rows.front())) {
            // `rows.front()` holds the worst retained candidate under `quad_better`;
            // evict it whenever a higher-priority quad arrives.
            std::pop_heap(rows.begin(), rows.end(), quad_better);
            rows.back() = q;
            std::push_heap(rows.begin(), rows.end(), quad_better);
        }
    }
};

/// Computes the 2D similarity basis mapping A -> (0, 0) and B -> (1, 1).
/// Uses `(dx + dy)/d2, (dy - dx)/d2` directly instead of trig functions: a
/// point `(rx, ry)` relative to `A` has `u + i*v = (rx + i*ry) * (1 + i) / (dx + i*dy)`.
inline bool extract_pair_frame(
    double ax, double ay,            // Coordinates of first backbone star A.
    double bx, double by,            // Coordinates of second backbone star B.
    double min_d2, double max_d2,    // Inclusive squared distance limits for AB.
    double& d2_out,                  // Output squared backbone length `|AB|^2`.
    double& cos_t, double& sin_t     // Output scaled similarity basis components `(dx + dy)/d2`, `(dy - dx)/d2`.
) {
    const double dx = bx - ax;
    const double dy = by - ay;
    const double d2 = dx * dx + dy * dy;
    if (d2 < min_d2 || d2 > max_d2 || d2 <= 0.0) {
        return false;
    }
    d2_out = d2;
    cos_t = (dx + dy) / d2;
    sin_t = (dy - dx) / d2;
    return true;
}

/// Transforms `(px, py)` into the normalized `(A=(0,0), B=(1,1))` frame.
inline void project_to_quad(
    double px, double py,            // Interior star coordinates to normalize.
    double ax, double ay,            // Origin backbone star A coordinates.
    double cos_t, double sin_t,      // Similarity basis from `extract_pair_frame`.
    double& ux, double& uy           // Output canonical frame coordinates.
) {
    const double rx = px - ax;
    const double ry = py - ay;
    ux = rx * cos_t + ry * sin_t;
    uy = -rx * sin_t + ry * cos_t;
}

/// Checks whether `(ux, uy)` falls inside the circumcircle (`(0.5, 0.5)`, r^2 = 0.5)
/// or unit square `[0, 1]^2`. The circumscribed circle cut guarantees rotational
/// invariance of candidate selection independent of detector orientation.
inline bool in_unit_box_or_circle(
    double ux, double uy,  // Candidate coordinates in normalized backbone frame.
    bool circle_cut,       // `true` selects the circumcircle `(u-0.5)^2 + (v-0.5)^2 <= 0.5 + tol`; `false` uses `[0,1]^2`.
    double tol             // Numerical boundary slack (e.g. `1e-12` planar, `1e-9` spherical).
) {
    if (circle_cut) {
        const double du = ux - 0.5;
        const double dv = uy - 0.5;
        return (du * du + dv * dv) <= 0.5 + tol;
    }
    return ux >= 0.0 && ux <= 1.0 && uy >= 0.0 && uy <= 1.0;
}

/// Canonicalizes a 3-star asterism by enforcing `cx <= 0.5` (swapping backbone
/// endpoints A <-> B otherwise, sending `(u, v) -> (1 - u, 1 - v)`).
inline QuadCandidate canonicalize_three_star_quad(
    int32_t i, int32_t j,  // Backbone star indices A (`i`) and B (`j`).
    const InnerStar& c     // Third star projected into the `(i, j)` pair frame.
) {
    int32_t i0 = i, i1 = j;
    double cx = c.ux, cy = c.uy;
    if (cx > 0.5) {
        std::swap(i0, i1);
        cx = 1.0 - cx;
        cy = 1.0 - cy;
    }
    return {i0, i1, c.idx, -1, cx, cy, 0.0, 0.0};
}

/// Canonicalizes a 4-star quad using Astrometry.net parity/symmetry rules:
/// 1. Order interior stars so `cx <= dx` (`c2 <= d2` by normalized x).
/// 2. Break A <-> B backbone symmetry by requiring `cx + dx <= 1.0`; if violated,
///    swap `A <-> B` and `C <-> D` and reflect `(u, v) -> (1 - u, 1 - v)`.
inline QuadCandidate canonicalize_four_star_quad(
    int32_t i, int32_t j,               // Backbone star indices A (`i`) and B (`j`).
    const InnerStar& a, const InnerStar& b  // Pair of interior stars inside the `(i, j)` frame.
) {
    int32_t i0 = i, i1 = j;
    int32_t i2 = a.idx, i3 = b.idx;
    double cx = a.ux, cy = a.uy;
    double dx = b.ux, dy = b.uy;
    if (cx > dx) {
        std::swap(i2, i3);
        std::swap(cx, dx);
        std::swap(cy, dy);
    }
    if (cx + dx > 1.0) {
        std::swap(i0, i1);
        std::swap(i2, i3);
        const double ncx = 1.0 - dx, ncy = 1.0 - dy;
        const double ndx = 1.0 - cx, ndy = 1.0 - cy;
        cx = ncx;
        cy = ncy;
        dx = ndx;
        dy = ndy;
    }
    return {i0, i1, i2, i3, cx, cy, dx, dy};
}

/// Emits all canonical 3-star or 4-star quads from `inner` into `sink`.
/// Shared by both planar and spherical quad builders; optionally enforces a
/// per-backbone-star quota (`max_per_star > 0`) and invokes `check_time()`.
template <typename Sink, typename CheckTime>
inline void emit_quads_from_inner(
    int32_t i, int32_t j,             // Anchor star indices A (`i`) and B (`j`).
    const std::vector<InnerStar>& inner,  // Valid interior stars in the `(i, j)` frame.
    int dimquads,                     // Asterism vertex count (`3` or `4`).
    Py_ssize_t max_per_star,          // Per-star emission cap (`0` = unbounded).
    Py_ssize_t& n_for_i,              // Running count of quads emitted for anchor `i`.
    Sink& sink,                       // Output container supporting `push_back(QuadCandidate)`.
    CheckTime&& check_time            // Cooperative timeout callback checked across outer inner-star loops.
) {
    if (dimquads == 3) {
        for (const auto& c : inner) {
            if (max_per_star > 0 && n_for_i >= max_per_star) break;
            sink.push_back(canonicalize_three_star_quad(i, j, c));
            ++n_for_i;
        }
        return;
    }
    const size_t m = inner.size();
    for (size_t a = 0; a < m; ++a) {
        check_time();
        for (size_t b = a + 1; b < m; ++b) {
            if (max_per_star > 0 && n_for_i >= max_per_star) break;
            sink.push_back(canonicalize_four_star_quad(i, j, inner[a], inner[b]));
            ++n_for_i;
        }
        if (max_per_star > 0 && n_for_i >= max_per_star) break;
    }
}

/// Projects all field stars other than `(i, j)` into the 2D pair frame and
/// collects those inside the unit square or circumcircle.
inline void collect_planar_inner_stars(
    int32_t i, int32_t j, int32_t n,       // Backbone pair `(i, j)` and total star count `n`.
    const std::vector<double>& xs, const std::vector<double>& ys,  // Planar SoA star coordinates.
    double cos_t, double sin_t,            // Pair frame similarity basis from `extract_pair_frame`.
    bool use_circle,                       // True for circumcircle cut, false for unit square `[0, 1]^2`.
    std::vector<InnerStar>& inner          // Output buffer cleared and populated with normalized interior stars.
) {
    const double ax = xs[i], ay = ys[i];
    inner.clear();
    for (int32_t k = 0; k < n; ++k) {
        if (k == i || k == j) continue;
        double ux = 0.0, uy = 0.0;
        project_to_quad(xs[k], ys[k], ax, ay, cos_t, sin_t, ux, uy);
        if (in_unit_box_or_circle(ux, uy, use_circle, 1e-12)) {
            inner.push_back({k, ux, uy});
        }
    }
}

/// Gnomonically projects nearby 3D stars onto the tangent plane centered at the
/// spherical midpoint of `(i, j)` and collects circumcircle members.
inline bool collect_sky_inner_stars(
    int32_t i, int32_t j, int32_t n,       // Backbone pair `(i, j)` and catalog size `n`.
    const std::vector<double>& sx, const std::vector<double>& sy, const std::vector<double>& sz,  // 3D unit vectors (SoA).
    double chord_l2, double chord_u2,      // Squared 3D chord length bounds `[chord_l^2, chord_u^2]`.
    std::vector<InnerStar>& inner          // Output circumcircle stars in canonical tangent pair coordinates.
) {
    // Reject backbone pairs outside the index scale band using cheap squared 3D chord distance.
    const double aix = sx[i], aiy = sy[i], aiz = sz[i];
    const double bix = sx[j], biy = sy[j], biz = sz[j];
    const double dx3 = bix - aix, dy3 = biy - aiy, dz3 = biz - aiz;
    const double ab2 = dx3 * dx3 + dy3 * dy3 + dz3 * dz3;
    if (ab2 < chord_l2 || ab2 > chord_u2 || ab2 <= 0.0) {
        return false;
    }

    // Center the local gnomonic tangent plane on the spherical midpoint of (A, B).
    const double mid_raw[3] = {aix + bix, aiy + biy, aiz + biz};
    const double mnorm = std::sqrt(
        mid_raw[0] * mid_raw[0] + mid_raw[1] * mid_raw[1] + mid_raw[2] * mid_raw[2]);
    if (mnorm <= 1e-12) {
        return false;  // Antipodal stars do not define a single hemisphere.
    }

    double c[3], ew[3], en[3];
    tangent_basis_3d(mid_raw, c, ew, en);

    // Project backbone endpoints (A, B) into the tangent plane and build their normalized 2D basis.
    double ax = 0.0, ay = 0.0, bx = 0.0, by = 0.0;
    const double a_pt[3] = {aix, aiy, aiz};
    const double b_pt[3] = {bix, biy, biz};
    if (!gnomonic_project_pt(a_pt, c, ew, en, ax, ay) ||
        !gnomonic_project_pt(b_pt, c, ew, en, bx, by)) {
        return false;
    }

    double d2_tan = 0.0, cos_t = 0.0, sin_t = 0.0;
    if (!extract_pair_frame(ax, ay, bx, by, 0.0, 1e18, d2_tan, cos_t, sin_t)) {
        return false;
    }

    // Fast 3D Euclidean prefilter before projection: the quad circumcircle around
    // unit diagonal AB has radius 0.5 * |AB|, so 0.55^2 * |AB|^2 (= 0.3025 * ab2)
    // encloses the spherical circumcircle with margin for gnomonic curvature.
    const double circ_r2 = 0.3025 * ab2;
    inner.clear();
    for (int32_t k = 0; k < n; ++k) {
        if (k == i || k == j) continue;
        const double dkx = sx[k] - c[0], dky = sy[k] - c[1], dkz = sz[k] - c[2];
        if (dkx * dkx + dky * dky + dkz * dkz > circ_r2) continue;
        const double pk[3] = {sx[k], sy[k], sz[k]};
        double px = 0.0, py = 0.0;
        if (!gnomonic_project_pt(pk, c, ew, en, px, py)) continue;
        double ux = 0.0, uy = 0.0;
        project_to_quad(px, py, ax, ay, cos_t, sin_t, ux, uy);
        if (in_unit_box_or_circle(ux, uy, true, 1e-9)) {
            inner.push_back({k, ux, uy});
        }
    }
    return true;
}

/// Merges per-thread bounded heaps into a single sorted quad list.
std::vector<QuadCandidate> merge_bounded_thread_quads(
    const std::vector<BoundedQuads>& thread_bufs,  // Per-thread top-`k` max-heaps from OpenMP workers.
    Py_ssize_t max_quads                           // Global quad capacity (`0` = retain all).
) {
    BoundedQuads merged(static_cast<size_t>(max_quads));
    for (const auto& buf : thread_bufs) {
        for (const auto& q : buf.rows) {
            merged.push_back(q);
        }
    }
    std::sort(merged.rows.begin(), merged.rows.end(), quad_better);
    return std::move(merged.rows);
}

/// Deduplicates per-star sky quads by unordered star-index set while preserving
/// first-seen order (`seq`), then sorts by `quad_better` and caps to `max_quads`.
std::vector<QuadCandidate> deduplicate_and_cap_sky_quads(
    const std::vector<std::vector<QuadCandidate>>& per_star_bufs,  // Quads bucketed by anchor star `i`.
    int dimquads,                                                  // Asterism vertex count (`3` or `4`).
    Py_ssize_t max_quads                                           // Global quad cap (`0` = unbounded).
) {
    struct SortItem {
        std::array<int32_t, 4> key;  // Order-invariant sorted star-index tuple for deduplication.
        size_t seq;                  // Global discovery order preserving deterministic tie-breaks.
        QuadCandidate q;             // Original canonical quad with backbone-ordered indices.
    };
    // Canonicalize each candidate's star-index tuple into an order-independent key so the
    // same sky asterism generated from different backbone pairs deduplicates reliably.
    std::vector<SortItem> items;
    size_t seq = 0;
    for (const auto& buf : per_star_bufs) {
        for (const auto& q : buf) {
            std::array<int32_t, 4> k = {q.i0, q.i1, q.i2, q.i3};
            if (dimquads == 3) {
                if (k[0] > k[1]) std::swap(k[0], k[1]);
                if (k[1] > k[2]) std::swap(k[1], k[2]);
                if (k[0] > k[1]) std::swap(k[0], k[1]);
            } else {
                std::sort(k.begin(), k.end());
            }
            items.push_back({k, seq++, q});
        }
    }
    // Sort by sorted index key, keeping the earliest emission (`seq`) when duplicates collide.
    std::sort(items.begin(), items.end(), [](const SortItem& a, const SortItem& b) {
        if (a.key != b.key) return a.key < b.key;
        return a.seq < b.seq;
    });

    std::vector<QuadCandidate> results;
    results.reserve(items.size());
    std::array<int32_t, 4> prev_key = {-2, -2, -2, -2};
    for (const auto& it : items) {
        if (results.empty() || it.key != prev_key) {
            results.push_back(it.q);
            prev_key = it.key;
        }
    }
    // Re-order unique asterisms by brightness priority before applying the global `max_quads` cap.
    std::sort(results.begin(), results.end(), quad_better);
    if (max_quads > 0 && results.size() > static_cast<size_t>(max_quads)) {
        results.resize(static_cast<size_t>(max_quads));
    }
    return results;
}

/// Packs extracted quads into `(idx[N, dimquads] int32, code[N, 2|4] float64)`.
PyObject* pack_quads_tuple(
    const std::vector<QuadCandidate>& results,  // Final sorted quads to convert into NumPy outputs.
    int dimquads                                // Asterism vertex count (`3` -> 2 code cols, `4` -> 4 code cols).
) {
    const npy_intp n_out = static_cast<npy_intp>(results.size());
    const int code_cols = (dimquads == 3) ? 2 : 4;
    npy_intp idx_dims[2] = {n_out, dimquads};
    npy_intp code_dims[2] = {n_out, code_cols};

    PyRef idx_arr(PyArray_SimpleNew(2, idx_dims, NPY_INT32));
    PyRef code_arr(PyArray_SimpleNew(2, code_dims, NPY_FLOAT64));
    if (!idx_arr || !code_arr) {
        return nullptr;
    }

    int32_t* idx_out = static_cast<int32_t*>(
        PyArray_DATA(reinterpret_cast<PyArrayObject*>(idx_arr.get())));
    double* code_out = static_cast<double*>(
        PyArray_DATA(reinterpret_cast<PyArrayObject*>(code_arr.get())));

    for (npy_intp r = 0; r < n_out; ++r) {
        const auto& q = results[r];
        if (dimquads == 3) {
            idx_out[3 * r + 0] = q.i0;
            idx_out[3 * r + 1] = q.i1;
            idx_out[3 * r + 2] = q.i2;
            code_out[2 * r + 0] = q.c0;
            code_out[2 * r + 1] = q.c1;
        } else {
            idx_out[4 * r + 0] = q.i0;
            idx_out[4 * r + 1] = q.i1;
            idx_out[4 * r + 2] = q.i2;
            idx_out[4 * r + 3] = q.i3;
            code_out[4 * r + 0] = q.c0;
            code_out[4 * r + 1] = q.c1;
            code_out[4 * r + 2] = q.c2;
            code_out[4 * r + 3] = q.c3;
        }
    }

    PyRef tuple(PyTuple_New(2));
    if (!tuple) {
        return nullptr;
    }
    // `PyTuple_SET_ITEM` steals references, so release ownership from `PyRef` here.
    PyTuple_SET_ITEM(tuple.get(), 0, idx_arr.release());
    PyTuple_SET_ITEM(tuple.get(), 1, code_arr.release());
    return tuple.release();
}

bool valid_quad_bounds(double lower, double upper, Py_ssize_t limit) {
    return std::isfinite(lower) && std::isfinite(upper) && lower >= 0 &&
           upper > 0 && upper >= lower && limit >= 0;
}

template <typename CheckTime>
std::vector<QuadCandidate> planar_quads(const std::vector<double>& xs, const std::vector<double>& ys,
                                        double min_d2, double max_d2, int n_dim, bool use_circle,
                                        Py_ssize_t max_quads, const CheckTime& check_time) {
    const auto n = static_cast<int32_t>(xs.size());
    std::vector<QuadCandidate> results;
    {
        AllowThreads allow_threads;
        int n_threads = 1;
#ifdef _OPENMP
        n_threads = omp_get_max_threads();
#endif
        std::vector<BoundedQuads> thread_bufs;
        thread_bufs.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
            thread_bufs.emplace_back(static_cast<size_t>(max_quads));
        }

        // Capture any exception inside the OpenMP region so worker threads never
        // unwind across an OpenMP barrier (undefined behavior).
        std::exception_ptr worker_error;
        std::atomic<bool> failed(false);

#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto& local = thread_bufs[tid];
            std::vector<InnerStar> inner;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
            for (int32_t i = 0; i < n; ++i) {
                if (failed.load()) continue;
                try {
                    check_time();
                    for (int32_t j = i + 1; j < n; ++j) {
                        check_time();
                        double d2 = 0.0, cos_t = 0.0, sin_t = 0.0;
                        if (!extract_pair_frame(
                                xs[i], ys[i], xs[j], ys[j], min_d2, max_d2, d2, cos_t, sin_t)) {
                            continue;
                        }
                        collect_planar_inner_stars(i, j, n, xs, ys, cos_t, sin_t, use_circle, inner);
                        Py_ssize_t unused_count = 0;
                        emit_quads_from_inner(
                            i, j, inner, n_dim, 0, unused_count, local, check_time);
                    }
                } catch (...) {
                    failed.store(true);
#ifdef _OPENMP
#pragma omp critical(astrometry_worker_error)
#endif
                    { if (!worker_error) worker_error = std::current_exception(); }
                }
            }
        }
        if (worker_error) std::rethrow_exception(worker_error);

        results = merge_bounded_thread_quads(thread_bufs, max_quads);
        check_time();
    }
    return results;
}

std::vector<QuadCandidate> sky_quads(const std::vector<double>& sx, const std::vector<double>& sy,
                                     const std::vector<double>& sz, double chord_l2, double chord_u2,
                                     int dimquads, Py_ssize_t max_per_star, Py_ssize_t max_quads) {
    const auto n = static_cast<int32_t>(sx.size());
    std::vector<QuadCandidate> results;

    {
        AllowThreads allow_threads;
        // One buffer per star `i` guarantees deterministic emission ordering
        // regardless of OpenMP thread scheduling.
        std::vector<std::vector<QuadCandidate>> per_star_bufs(static_cast<size_t>(n));
        std::exception_ptr worker_error;
        std::atomic<bool> failed(false);
        const auto no_timeout = []() {};

#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            std::vector<InnerStar> inner;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
            for (int32_t i = 0; i < n; ++i) {
                if (failed.load()) continue;
                try {
                    auto& local = per_star_bufs[i];
                    Py_ssize_t n_for_i = 0;

                    for (int32_t j = i + 1; j < n; ++j) {
                        if (max_per_star > 0 && n_for_i >= max_per_star) break;
                        if (!collect_sky_inner_stars(
                                i, j, n, sx, sy, sz, chord_l2, chord_u2, inner)) {
                            continue;
                        }
                        emit_quads_from_inner(
                            i, j, inner, dimquads, max_per_star, n_for_i, local, no_timeout);
                    }
                } catch (...) {
                    failed.store(true);
#ifdef _OPENMP
#pragma omp critical(astrometry_worker_error)
#endif
                    { if (!worker_error) worker_error = std::current_exception(); }
                }
            }
        }
        if (worker_error) std::rethrow_exception(worker_error);

        results = deduplicate_and_cap_sky_quads(per_star_bufs, dimquads, max_quads);
    }
    return results;
}

}  // namespace

/// Python binding target: `astropop.astrometry._core.extract_quads_c(pts, min_diam, max_diam, n_dim, max_quads, circle_cut, timeout_s=-1.0)`.
PyObject* py_extract_quads_c(
    PyObject* /*self*/,  // Unused module handle.
    PyObject* args       // Positional tuple `(pts, min_diam, max_diam, n_dim, max_quads, circle_cut[, timeout_s])`.
) {
    PyObject* pts_obj = nullptr;
    double min_diam = 0.0, max_diam = 0.0, timeout_s = -1.0;
    int n_dim = 4, circle_cut = 1;
    Py_ssize_t max_quads = 100000;
    const auto start_time = std::chrono::steady_clock::now();

    if (!PyArg_ParseTuple(
            args, "Oddini|d",
            &pts_obj, &min_diam, &max_diam, &n_dim, &max_quads, &circle_cut, &timeout_s)) {
        return nullptr;
    }
    if (!std::isfinite(timeout_s) || (timeout_s < 0.0 && timeout_s != -1.0)) {
        PyErr_SetString(PyExc_ValueError, "timeout must be -1 or nonnegative");
        return nullptr;
    }
    const auto check_time = [&]() {
        if (timeout_s >= 0.0 &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count() >=
                timeout_s) {
            throw DeadlineExceeded();
        }
    };
    check_time();
    if (n_dim != 3 && n_dim != 4) {
        PyErr_SetString(PyExc_ValueError, "n_dim must be 3 or 4");
        return nullptr;
    }

    PyArrayObject* pts_arr = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(pts_obj, NPY_FLOAT64, kNativeInFlags));
    PyRef pts_arr_owner(reinterpret_cast<PyObject*>(pts_arr));
    if (!pts_arr || !valid_points(pts_arr, 2)) {
        return nullptr;
    }
    if (!valid_quad_bounds(min_diam, max_diam, max_quads)) {
        PyErr_SetString(PyExc_ValueError, "invalid diameter bounds or max_quads");
        return nullptr;
    }

    // Copy coordinate columns into pure C++ vectors so the NumPy input handle can be
    // released safely before entering the GIL-free OpenMP region.
    const int32_t n = static_cast<int32_t>(PyArray_DIM(pts_arr, 0));
    std::vector<double> xs, ys;
    split_xy_columns(static_cast<const double*>(PyArray_DATA(pts_arr)), n, xs, ys);
    pts_arr_owner.reset();

    const double min_d2 = min_diam * min_diam;
    const double max_d2 = max_diam * max_diam;
    const bool use_circle = (circle_cut != 0);

    const auto results = planar_quads(xs, ys, min_d2, max_d2, n_dim, use_circle, max_quads, check_time);
    return pack_quads_tuple(results, n_dim);
}

/// Python binding target: `astropop.astrometry._core.build_sky_quads_c(stars_xyz, chord_l, chord_u, dimquads, max_per_star, max_quads)`.
PyObject* py_build_sky_quads_c(
    PyObject* /*self*/,  // Unused module handle.
    PyObject* args       // Positional tuple `(stars_xyz, chord_l, chord_u, dimquads, max_per_star, max_quads)`.
) {
    PyObject* stars_obj = nullptr;
    double chord_l = 0.0, chord_u = 0.0;
    int dimquads = 4;
    Py_ssize_t max_per_star = 32, max_quads = 200000;

    if (!PyArg_ParseTuple(
            args, "Oddinn",
            &stars_obj, &chord_l, &chord_u, &dimquads, &max_per_star, &max_quads)) {
        return nullptr;
    }
    if (dimquads != 3 && dimquads != 4) {
        PyErr_SetString(PyExc_ValueError, "dimquads must be 3 or 4");
        return nullptr;
    }

    PyArrayObject* stars_arr = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(stars_obj, NPY_FLOAT64, kNativeInFlags));
    PyRef stars_arr_owner(reinterpret_cast<PyObject*>(stars_arr));
    if (!stars_arr || !valid_points(stars_arr, 3)) {
        return nullptr;
    }
    if (!valid_quad_bounds(chord_l, chord_u, max_quads) || max_per_star < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid chord bounds or quad limits");
        return nullptr;
    }

    const int32_t n = static_cast<int32_t>(PyArray_DIM(stars_arr, 0));
    const double* stars = static_cast<const double*>(PyArray_DATA(stars_arr));
    std::vector<double> sx(n), sy(n), sz(n);
    for (int32_t i = 0; i < n; ++i) {
        sx[i] = stars[3 * i + 0];
        sy[i] = stars[3 * i + 1];
        sz[i] = stars[3 * i + 2];
    }
    stars_arr_owner.reset();

    const double chord_l2 = chord_l * chord_l;
    const double chord_u2 = chord_u * chord_u;
    const auto results = sky_quads(sx, sy, sz, chord_l2, chord_u2, dimquads, max_per_star, max_quads);
    return pack_quads_tuple(results, dimquads);
}

}  // namespace astrometry_core
