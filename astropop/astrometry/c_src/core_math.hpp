#pragma once

/**
 * Shared math kernels, NumPy RAII helpers, and GIL/OpenMP safety primitives
 * for the `astropop.astrometry._core` C++17 extension.
 *
 * Architecture & invariants:
 * - Multi-translation-unit NumPy C-API linkage: `module.cpp` defines
 *   `import_array()` under `PY_ARRAY_UNIQUE_SYMBOL Astropop_CORE_ARRAY_API`; every
 *   other translation unit includes this header with `NO_IMPORT_ARRAY`.
 * - Endianness & contiguity: every NumPy input is normalized via
 *   `PyArray_FROM_OTF(..., NPY_ARRAY_IN_ARRAY | NPY_ARRAY_NOTSWAPPED)` so big-
 *   or little-endian arrays and non-contiguous slices are copied into native
 *   C-contiguous buffers transparently at entry without user intervention.
 * - GIL & exception safety: every Python-visible entrypoint is wrapped in
 *   `safe_call`, and parallel compute blocks release the GIL using RAII
 *   `AllowThreads`. While `AllowThreads` is active, NO Python/NumPy C-API call
 *   may run, and OpenMP worker regions must capture C++ exceptions manually
 *   before the parallel barrier rather than letting them unwind across it.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL Astropop_CORE_ARRAY_API
#include <numpy/arrayobject.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace astrometry_core {

constexpr double kPi = 3.14159265358979323846;

/// Flags ensuring C-contiguous, aligned, native-endian NumPy input buffers.
constexpr int kNativeInFlags = NPY_ARRAY_IN_ARRAY | NPY_ARRAY_NOTSWAPPED;

struct PyDeleter {
    void operator()(PyObject* object) const { Py_XDECREF(object); }
};

/// Owning smart pointer for Python/NumPy C-API references (`Py_XDECREF`).
using PyRef = std::unique_ptr<PyObject, PyDeleter>;

/// RAII guard that releases the Python GIL on construction and re-acquires it
/// on destruction, guaranteeing the GIL is held before `safe_call` catches any
/// propagated C++ exception.
class AllowThreads {
    PyThreadState* state_;

public:
    AllowThreads() : state_(PyEval_SaveThread()) {}
    ~AllowThreads() { PyEval_RestoreThread(state_); }
    AllowThreads(const AllowThreads&) = delete;
    AllowThreads& operator=(const AllowThreads&) = delete;
};

/// Thrown when cooperative wall-clock deadline checks exceed `timeout_s`.
struct DeadlineExceeded : std::exception {};

/// Exception firewall translating C++ exceptions into Python exceptions.
/// Must wrap entrypoints outside any `AllowThreads` scope so Python API error
/// indicators are set while the GIL is held.
template <PyObject* (*Function)(PyObject*, PyObject*)>
PyObject* safe_call(
    PyObject* self,  // Python module object (`astropop.astrometry._core`).
    PyObject* args   // Positional argument tuple forwarded from Python.
) {
    try {
        return Function(self, args);
    } catch (const DeadlineExceeded&) {
        PyErr_SetString(
            PyExc_TimeoutError,
            "QuadHashSolver exceeded timeout_s during extraction.");
        return nullptr;
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& exc) {
        PyErr_SetString(PyExc_RuntimeError, exc.what());
        return nullptr;
    }
}

/// Validates `(N, cols)` shape, `int32` indexability, and finite values.
inline bool valid_points(
    PyArrayObject* arr,  // Contiguous `float64` coordinate NumPy array to check.
    int cols             // Expected column count (2 for planar xy, 3 for unit xyz).
) {
    if (PyArray_NDIM(arr) != 2 || PyArray_DIM(arr, 1) != cols) {
        PyErr_Format(PyExc_ValueError, "coordinates must have shape (N, %d)", cols);
        return false;
    }
    if (PyArray_DIM(arr, 0) > std::numeric_limits<int32_t>::max()) {
        PyErr_SetString(PyExc_OverflowError, "coordinate count exceeds int32 indices");
        return false;
    }
    const double* data = static_cast<const double*>(PyArray_DATA(arr));
    for (npy_intp i = 0; i < PyArray_SIZE(arr); ++i) {
        if (!std::isfinite(data[i])) {
            PyErr_SetString(PyExc_ValueError, "coordinates must be finite");
            return false;
        }
    }
    return true;
}

/// De-interleaves `(n, 2)` coordinates into separate contiguous `x`/`y` vectors
/// so hot inner distance loops scan sequential scalars without stride-2 loads.
inline void split_xy_columns(
    const double* pts,         // Packed `(n, 2)` input coordinate buffer.
    int32_t n,                 // Number of `(x, y)` coordinate rows.
    std::vector<double>& x,    // Output contiguous x-coordinate column.
    std::vector<double>& y     // Output contiguous y-coordinate column.
) {
    x.resize(static_cast<size_t>(n));
    y.resize(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        x[static_cast<size_t>(i)] = pts[2 * i];
        y[static_cast<size_t>(i)] = pts[2 * i + 1];
    }
}

/// Allocates a 1D NumPy array of `typenum` and copies `vec` into its buffer.
template <typename T>
inline PyRef pack_1d_array(
    int typenum,                 // NumPy dtype enum (e.g. `NPY_INT32`, `NPY_FLOAT64`).
    const std::vector<T>& vec    // Source elements copied into the new NumPy array.
) {
    const npy_intp dim = static_cast<npy_intp>(vec.size());
    PyRef arr(PyArray_SimpleNew(1, &dim, typenum));
    if (arr && !vec.empty()) {
        std::memcpy(
            PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr.get())),
            vec.data(),
            vec.size() * sizeof(T));
    }
    return arr;
}

/// Allocates a 2D row-major NumPy array `(rows, cols)` of `typenum` and copies `src`.
template <typename T>
inline PyRef pack_2d_array(
    int typenum,              // NumPy dtype enum.
    npy_intp rows, npy_intp cols,  // Output matrix shape `(rows, cols)`.
    const T* src              // Row-major source buffer (`rows * cols` elements, nullable if empty).
) {
    const npy_intp dims[2] = {rows, cols};
    PyRef arr(PyArray_SimpleNew(2, dims, typenum));
    const size_t count = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (arr && count > 0) {
        std::memcpy(
            PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr.get())),
            src,
            count * sizeof(T));
    }
    return arr;
}

/// Affine 2D similarity matrix `(x', y') = [[a, b], [c, d]] (x, y) + (tx, ty)`.
struct Similarity2D {
    double a, b, tx;  // First affine row coefficients (`x' = a*x + b*y + tx`).
    double c, d, ty;  // Second affine row coefficients (`y' = c*x + d*y + ty`).
    double scale;     // Isotropic scale magnitude extracted from the linear block.

    inline void apply(double x, double y, double& ox, double& oy) const {
        ox = a * x + b * y + tx;
        oy = c * x + d * y + ty;
    }
};

/**
 * Closed-form 2D Umeyama (1991) similarity fit on `n >= 2` point pairs.
 *
 * Minimizes sum_i ||(s * R * (s_i - mu_s) + mu_d) - d_i||^2 without heap
 * allocation. For 2D centered cross-covariance C = 1/n sum (d_i - mu_d)(s_i - mu_s)^T:
 * - Proper rotation (det = +1) maximizes (c00 + c11) cos(theta) + (c10 - c01) sin(theta),
 *   giving norm_p = hypot(c00 + c11, c10 - c01).
 * - Reflected branch (det = -1) maximizes (c00 - c11) cos(theta) + (c10 + c01) sin(theta),
 *   giving norm_r = hypot(c00 - c11, c10 + c01), selected when `allow_reflection`
 *   is true and `norm_r > norm_p`.
 * Optimal uniform scale is `max(norm_p, norm_r) / var_s`.
 */
inline bool fit_similarity_2d(
    const double* sx, const double* sy,  // Source `x`/`y` coordinate arrays of length `n`.
    const double* dx, const double* dy,  // Destination `x`/`y` coordinate arrays of length `n`.
    int n,                               // Point count (`n >= 2`).
    bool allow_reflection,               // Permit determinant -1 improper rotation if better.
    Similarity2D& out                    // Output best-fit 2D similarity transform.
) {
    if (n < 2) {
        return false;
    }
    double mu_sx = 0.0, mu_sy = 0.0, mu_dx = 0.0, mu_dy = 0.0;
    for (int i = 0; i < n; ++i) {
        mu_sx += sx[i];
        mu_sy += sy[i];
        mu_dx += dx[i];
        mu_dy += dy[i];
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    mu_sx *= inv_n;
    mu_sy *= inv_n;
    mu_dx *= inv_n;
    mu_dy *= inv_n;

    double var_s = 0.0;
    double c00 = 0.0, c01 = 0.0, c10 = 0.0, c11 = 0.0;
    for (int i = 0; i < n; ++i) {
        const double ux = sx[i] - mu_sx;
        const double uy = sy[i] - mu_sy;
        const double vx = dx[i] - mu_dx;
        const double vy = dy[i] - mu_dy;
        var_s += ux * ux + uy * uy;
        c00 += vx * ux;
        c01 += vx * uy;
        c10 += vy * ux;
        c11 += vy * uy;
    }
    var_s *= inv_n;
    if (var_s <= 0.0) {
        return false;
    }
    c00 *= inv_n;
    c01 *= inv_n;
    c10 *= inv_n;
    c11 *= inv_n;

    // Branch traces of C give the optimal improper vs proper 2D rotation without calling SVD.
    const double a_p = c00 + c11;
    const double b_p = c10 - c01;
    const double norm_p = std::hypot(a_p, b_p);

    double a_r = 0.0, b_r = 0.0, norm_r = -1.0;
    if (allow_reflection) {
        a_r = c00 - c11;
        b_r = c10 + c01;
        norm_r = std::hypot(a_r, b_r);
    }

    // Choose proper rotation unless reflection is allowed and achieves higher alignment correlation.
    double r00, r01, r10, r11, sc;
    if (!allow_reflection || norm_p >= norm_r) {
        sc = norm_p / var_s;
        if (norm_p > 1e-15) {
            const double inv = 1.0 / norm_p;
            r00 = a_p * inv;
            r01 = -b_p * inv;
            r10 = b_p * inv;
            r11 = a_p * inv;
        } else {
            // Degenerate zero-correlation fallback keeps orientation valid at zero scale.
            r00 = 1.0; r01 = 0.0; r10 = 0.0; r11 = 1.0;
        }
    } else {
        sc = norm_r / var_s;
        if (norm_r > 1e-15) {
            const double inv = 1.0 / norm_r;
            r00 = a_r * inv;
            r01 = b_r * inv;
            r10 = b_r * inv;
            r11 = -a_r * inv;
        } else {
            r00 = 1.0; r01 = 0.0; r10 = 0.0; r11 = -1.0;
        }
    }

    out.a = sc * r00;
    out.b = sc * r01;
    out.c = sc * r10;
    out.d = sc * r11;
    out.tx = mu_dx - (out.a * mu_sx + out.b * mu_sy);
    out.ty = mu_dy - (out.c * mu_sx + out.d * mu_sy);
    out.scale = sc;
    return true;
}

/**
 * Builds an orthonormal tangent-plane basis at unit vector `c_in`.
 *
 * Uses Astrometry.net's West/North convention (`+xi_west` points West in ICRS,
 * `+eta_north` points North), matching `e_west = -e_east = (sin a, -cos a, 0)`
 * and `e_north = normalize(c x e_east)`. Near the celestial poles (`rho <= 1e-12`),
 * azimuth smoothly defaults to `alpha = 0` (`cos a = 1, sin a = 0`).
 */
inline void tangent_basis_3d(
    const double c_in[3],  // Input tangent center direction (normalized internally into `c`).
    double c[3],           // Output unit normal vector at tangent point.
    double e_west[3],      // Output unit West vector (`+xi_west`).
    double e_north[3]      // Output unit North vector (`+eta_north`).
) {
    const double nrm = std::sqrt(c_in[0] * c_in[0] + c_in[1] * c_in[1] + c_in[2] * c_in[2]);
    const double inv = (nrm > 0.0) ? (1.0 / nrm) : 1.0;
    c[0] = c_in[0] * inv;
    c[1] = c_in[1] * inv;
    c[2] = c_in[2] * inv;

    // Fall back to alpha = 0 at the celestial poles where RA is singular.
    const double rho = std::hypot(c[0], c[1]);
    double cos_a = 1.0, sin_a = 0.0;
    if (rho > 1e-12) {
        cos_a = c[0] / rho;
        sin_a = c[1] / rho;
    }
    const double e_east[3] = {-sin_a, cos_a, 0.0};
    e_west[0] = -e_east[0];
    e_west[1] = -e_east[1];
    e_west[2] = 0.0;

    // `e_north = normalize(c x e_east)` completes the right-handed tangent triad.
    const double nx = c[1] * e_east[2] - c[2] * e_east[1];
    const double ny = c[2] * e_east[0] - c[0] * e_east[2];
    const double nz = c[0] * e_east[1] - c[1] * e_east[0];
    const double nn = std::sqrt(nx * nx + ny * ny + nz * nz);
    const double inv_n = (nn > 0.0) ? (1.0 / nn) : 1.0;
    e_north[0] = nx * inv_n;
    e_north[1] = ny * inv_n;
    e_north[2] = nz * inv_n;
}

/// Projects 3D direction `p` onto the gnomonic tangent plane `(xi_west, eta_north)`
/// centered at `c`. Returns `false` if `p` lies in or behind the back hemisphere.
inline bool gnomonic_project_pt(
    const double p[3],                     // Unit vector on the sphere to project.
    const double c[3],                     // Tangent plane normal unit vector.
    const double e_west[3], const double e_north[3],  // Orthonormal tangent axes at `c`.
    double& xi_west, double& eta_north     // Output tangent-plane offsets in radians.
) {
    const double denom = p[0] * c[0] + p[1] * c[1] + p[2] * c[2];
    if (denom <= 1e-12) {
        return false;  // Reject points on or behind the tangent hemisphere horizon.
    }
    // Project ray `p` onto the unit tangent plane at distance 1 (`p / (p . c)`).
    const double inv = 1.0 / denom;
    const double dx = p[0] * inv - c[0];
    const double dy = p[1] * inv - c[1];
    const double dz = p[2] * inv - c[2];
    xi_west = dx * e_west[0] + dy * e_west[1] + dz * e_west[2];
    eta_north = dx * e_north[0] + dy * e_north[1] + dz * e_north[2];
    return true;
}

/// Inverse gnomonic projection from tangent offsets `(xi_west, eta_north)` back
/// onto the unit sphere around `c`.
inline void gnomonic_deproject_pt(
    double xi_west, double eta_north,      // Tangent-plane offsets (rad) around `c`.
    const double c[3],                     // Tangent center unit vector.
    const double e_west[3], const double e_north[3],  // Orthonormal tangent axes at `c`.
    double out[3]                          // Output unit direction vector on the sphere.
) {
    const double x = c[0] + xi_west * e_west[0] + eta_north * e_north[0];
    const double y = c[1] + xi_west * e_west[1] + eta_north * e_north[1];
    const double z = c[2] + xi_west * e_west[2] + eta_north * e_north[2];
    const double inv = 1.0 / std::sqrt(x * x + y * y + z * z);
    out[0] = x * inv;
    out[1] = y * inv;
    out[2] = z * inv;
}

/**
 * Fits a trial FITS TAN projection `(CRVAL = m_out, CD = cd_out)` from 3 or 4
 * matched quad vertices `(px_x, px_y) <-> sky_q` around 0-based `crpix0`.
 *
 * Performs two iterations of re-centering the tangent point:
 * 1. Project `sky_q` onto the initial tangent plane (`q_center`) in standard IWC
 *    coordinates `(w_x, w_y) = (-xi_west, eta_north)` (radians, East-left).
 * 2. Fit a 2D similarity (reflection allowed to support astronomical parity)
 *    mapping detector offset `(x - crpix0_x, y - crpix0_y)` -> `(w_x, w_y)`.
 * 3. Shift `CRVAL` (`m`) to the spherical point corresponding to `(tx, ty)` so
 *    the second pass eliminates first-order gnomonic projection skew at CRPIX.
 * Outputs `cd_out` (rad/px) and its 2x2 inverse `cd_inv_out` (px/rad).
 */
inline bool fit_fast_tan_trial(
    const double px_x[4], const double px_y[4],  // Detected quad corner pixels `(0..dimquads-1)`.
    const double sky_q[4][3],                    // Matching reference unit vectors `(0..dimquads-1)`.
    int dimquads,                                // Asterism vertex count (`3` or `4`).
    double crpix0_x, double crpix0_y,            // 0-based reference pixel coordinate `(CRPIX - 1)`.
    const double q_center[3],                    // Initial tangent center guess on unit sphere.
    double m_out[3],                             // Output re-centered CRVAL unit vector.
    double cd_out[4],                            // Output flattened 2x2 CD matrix `(rad/px)`.
    double cd_inv_out[4]                         // Output inverse CD matrix `(px/rad)`.
) {
    double uv_x[4], uv_y[4];
    for (int q = 0; q < dimquads; ++q) {
        uv_x[q] = px_x[q] - crpix0_x;
        uv_y[q] = px_y[q] - crpix0_y;
    }

    double m[3] = {q_center[0], q_center[1], q_center[2]};
    const double nrm = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
    if (nrm <= 0.0) return false;
    m[0] /= nrm; m[1] /= nrm; m[2] /= nrm;

    // Two-pass fit: pass 1 estimates CRVAL at `crpix0`, pass 2 re-fits CD at that exact center.
    Similarity2D sim{};
    for (int it = 0; it < 2; ++it) {
        double c[3], ew[3], en[3];
        tangent_basis_3d(m, c, ew, en);
        double w_x[4], w_y[4];
        for (int q = 0; q < dimquads; ++q) {
            double xiw = 0.0, etan = 0.0;
            if (!gnomonic_project_pt(sky_q[q], c, ew, en, xiw, etan)) {
                return false;
            }
            // Standard FITS IWC `(x, y)` increases East (opposite `xi_west`) and North.
            w_x[q] = -xiw;
            w_y[q] = etan;
        }
        // Reflections must be allowed here to support standard sky/detector handedness.
        if (!fit_similarity_2d(uv_x, uv_y, w_x, w_y, dimquads, true, sim)) {
            return false;
        }
        double m_next[3];
        // Deproject the new CRVAL offset back to the West-left tangent convention (`-sim.tx`).
        gnomonic_deproject_pt(-sim.tx, sim.ty, c, ew, en, m_next);
        m[0] = m_next[0]; m[1] = m_next[1]; m[2] = m_next[2];
    }

    const double det = sim.a * sim.d - sim.b * sim.c;
    if (std::abs(det) <= 1e-24) {
        return false;
    }
    const double inv_det = 1.0 / det;
    m_out[0] = m[0]; m_out[1] = m[1]; m_out[2] = m[2];
    cd_out[0] = sim.a; cd_out[1] = sim.b; cd_out[2] = sim.c; cd_out[3] = sim.d;
    cd_inv_out[0] = sim.d * inv_det;
    cd_inv_out[1] = -sim.b * inv_det;
    cd_inv_out[2] = -sim.c * inv_det;
    cd_inv_out[3] = sim.a * inv_det;
    return true;
}

/**
 * Computes Astrometry.net sequential Bayesian log-odds (Lang et al. 2010) in
 * bright-to-faint field order and collects matched pairs.
 *
 * Matching rules preserved identically to the Python reference:
 * - Each field star searches for its closest reference star within `tol_sq`.
 * - Each reference star can only be claimed once (`ref_used` strict 1-to-1
 *   ownership in brightness order); if its nearest reference star was already
 *   claimed by a brighter field star, the current field star is scored as a
 *   distractor rather than falling back to the second-nearest reference star.
 * - Foreground/background Bayes factor:
 *     bf = distractor_frac + ((1 - distractor_frac) * area /
 *          (2 * pi * sigma^2 * max(1, n_ref_in_field))) * exp(-d^2 / (2 * sigma^2))
 * - Tracks the running maximum cumulative `best_lo` over all prefixes `0..i` so
 *   faint catalog mismatch tails do not wash out a strong bright match.
 */
inline void verify_points_serial(
    const double* rx, const double* ry, int32_t n_ref,  // Reference pixel coords and count.
    const double* fx, const double* fy, int32_t n_fld,  // Field pixel coords (bright-to-faint) and count.
    double tol_sq, double area,                         // Squared match radius (`px^2`) and image area (`px^2`).
    double pixel_error, double distractor_frac,         // 1-sigma PSF noise (`px`) and distractor prior.
    int32_t n_ref_in_field,                             // Reference stars expected inside the image footprint.
    std::vector<int32_t>& matched_f, std::vector<int32_t>& matched_r,  // Output matched index pairs.
    std::vector<double>& matched_res,                   // Output Euclidean residuals (`px`).
    std::vector<bool>& ref_used,                        // Caller-provided scratch bitmap (`size >= n_ref`).
    double& best_lo_out                                 // Output peak cumulative Bayesian log-odds.
) {
    matched_f.clear();
    matched_r.clear();
    matched_res.clear();
    if (n_ref <= 0 || n_fld <= 0) {
        best_lo_out = -std::numeric_limits<double>::infinity();
        return;
    }

    ref_used.assign(static_cast<size_t>(n_ref), false);
    const double sigma2 = pixel_error * pixel_error;
    const double fg_prefactor =
        (1.0 - distractor_frac) * area /
        (2.0 * kPi * sigma2 * static_cast<double>(std::max<int32_t>(1, n_ref_in_field)));
    const double log_distractor = std::log(distractor_frac);

    double cum_lo = 0.0;
    double best_lo = -std::numeric_limits<double>::infinity();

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

        if (min_j >= 0 && !ref_used[static_cast<size_t>(min_j)]) {
            // Unclaimed nearest reference star: update log-odds with its foreground Bayes factor.
            ref_used[static_cast<size_t>(min_j)] = true;
            const double bf = distractor_frac + fg_prefactor * std::exp(-0.5 * min_d2 / sigma2);
            cum_lo += std::log(bf);
            matched_f.push_back(i);
            matched_r.push_back(min_j);
            matched_res.push_back(std::sqrt(min_d2));
        } else {
            // Unmatched or already claimed by a brighter star -> score as distractor.
            cum_lo += log_distractor;
        }
        // Track peak prefix score so uncatalogued faint stars do not drag down valid solves.
        if (cum_lo > best_lo) {
            best_lo = cum_lo;
        }
    }
    best_lo_out = best_lo;
}

// Module entrypoints implemented across the C++ translation units
PyObject* py_extract_quads_c(PyObject* self, PyObject* args);
PyObject* py_build_sky_quads_c(PyObject* self, PyObject* args);
PyObject* py_verify_matches_c(PyObject* self, PyObject* args);
PyObject* py_evaluate_astrometry_hypotheses_c(PyObject* self, PyObject* args);
PyObject* py_score_quad_hypotheses_c(PyObject* self, PyObject* args);
PyObject* py_flatten_hit_pairs_c(PyObject* self, PyObject* args);

}  // namespace astrometry_core
