/**
 * Python C-API module registration for `astropop.astrometry._core`.
 *
 * Defines `import_array()` once for the extension under `Astropop_CORE_ARRAY_API`
 * and exposes the OpenMP-accelerated kernels wrapped in `astrometry_core::safe_call`.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_ARRAY_UNIQUE_SYMBOL Astropop_CORE_ARRAY_API
#include <numpy/arrayobject.h>

#include "core_math.hpp"

namespace {

PyDoc_STRVAR(
    kModuleDoc,
    "C++17/OpenMP accelerated geometric hashing, verification, and registration kernels.\n"
    "\n"
    "All array inputs are automatically normalized to native-endian C-contiguous\n"
    "buffers (`NPY_ARRAY_IN_ARRAY | NPY_ARRAY_NOTSWAPPED`), so big-endian or\n"
    "non-contiguous NumPy arrays (e.g. FITS-backed arrays) work transparently.\n"
    "Heavy loops release the Python GIL and execute across OpenMP threads.");

PyDoc_STRVAR(
    kExtractQuadsDoc,
    "extract_quads_c(pts, min_diam, max_diam, n_dim, max_quads, circle_cut, timeout_s=-1.0)\n"
    "--\n\n"
    "Extract canonical 3-star or 4-star planar geometric hash quads.\n"
    "\n"
    "Parameters\n"
    "----------\n"
    "pts : array_like of float64, shape (N, 2)\n"
    "    Finite 2D star coordinates ordered by descending brightness.\n"
    "min_diam, max_diam : float\n"
    "    Inclusive backbone AB pixel separation bounds (0 <= min_diam <= max_diam).\n"
    "n_dim : int\n"
    "    Asterism size: 3 (triangles) or 4 (quads).\n"
    "max_quads : int\n"
    "    Maximum number of highest-priority quads to return (`0` = unbounded).\n"
    "circle_cut : int\n"
    "    Nonzero selects stars within the circumscribed circle around AB;\n"
    "    zero restricts to the unit square [0, 1]^2.\n"
    "timeout_s : float, optional\n"
    "    Cooperative wall-clock timeout in seconds (`-1.0` disables timeout).\n"
    "\n"
    "Returns\n"
    "-------\n"
    "idx : ndarray of int32, shape (M, n_dim)\n"
    "    Star indices into `pts` sorted deterministically by brightness priority.\n"
    "codes : ndarray of float64, shape (M, 2 or 4)\n"
    "    Canonical geometric hash coordinates `(cx, cy)` or `(cx, cy, dx, dy)`.");

PyDoc_STRVAR(
    kBuildSkyQuadsDoc,
    "build_sky_quads_c(stars_xyz, chord_l, chord_u, dimquads, max_per_star, max_quads)\n"
    "--\n\n"
    "Build a spherical Astrometry.net quad hash index from 3D unit vectors.\n"
    "\n"
    "Parameters\n"
    "----------\n"
    "stars_xyz : array_like of float64, shape (N, 3)\n"
    "    ICRS unit direction vectors ordered by catalog brightness.\n"
    "chord_l, chord_u : float\n"
    "    Inclusive 3D chord length bounds between backbone stars A and B.\n"
    "dimquads : int\n"
    "    Asterism size: 3 or 4.\n"
    "max_per_star : int\n"
    "    Maximum quads generated per anchor star A (`0` = unbounded).\n"
    "max_quads : int\n"
    "    Maximum deduplicated quads returned (`0` = unbounded).\n"
    "\n"
    "Returns\n"
    "-------\n"
    "idx : ndarray of int32, shape (M, dimquads)\n"
    "    Unique star-index tuples sorted by brightness priority.\n"
    "codes : ndarray of float64, shape (M, 2 or 4)\n"
    "    Canonical tangent-plane quad hash coordinates.");

PyDoc_STRVAR(
    kVerifyMatchesDoc,
    "verify_matches_c(ref_xy, field_xy, tol_sq, area, pixel_error, distractor_frac, n_ref_in_field)\n"
    "--\n\n"
    "Evaluate Astrometry.net sequential Bayesian 1-to-1 log-odds verification.\n"
    "\n"
    "Parameters\n"
    "----------\n"
    "ref_xy : array_like of float64, shape (R, 2)\n"
    "    Projected reference catalog positions in pixel coordinates.\n"
    "field_xy : array_like of float64, shape (F, 2)\n"
    "    Detected field star positions ordered bright-to-faint.\n"
    "tol_sq : float\n"
    "    Squared Euclidean match gate in px^2.\n"
    "area : float\n"
    "    Effective image area in px^2.\n"
    "pixel_error : float\n"
    "    1-sigma astrometric positional uncertainty in pixels (> 0).\n"
    "distractor_frac : float\n"
    "    Prior distractor fraction strictly in (0, 1).\n"
    "n_ref_in_field : int\n"
    "    Number of reference stars expected in the field (>= 1).\n"
    "\n"
    "Returns\n"
    "-------\n"
    "best_log_odds : float\n"
    "    Maximum cumulative log-odds across bright-to-faint prefixes.\n"
    "n_distractors : int\n"
    "    Number of field stars with no reference star within `sqrt(tol_sq)`.\n"
    "n_conflicts : int\n"
    "    Number of field stars whose nearest reference star was already claimed.\n"
    "matched_f : ndarray of int32\n"
    "    Matched indices into `field_xy`.\n"
    "matched_r : ndarray of int32\n"
    "    Matched indices into `ref_xy`.\n"
    "residuals : ndarray of float64\n"
    "    Euclidean pixel residuals for matched pairs.");

PyDoc_STRVAR(
    kEvalHypDoc,
    "evaluate_astrometry_hypotheses_c(pts_q, pts_all, f_quads, stars_xyz, r_quads, pairs, "
    "ny, nx, crpix0_x, crpix0_y, s_lo_rad, s_hi_rad, pixel_error, distractor_frac, "
    "max_match_sigma, log_odds_threshold, max_ref_verify, hint_xyz, cos_hint, "
    "stars_mag, allow_reflection, min_req_matches)\n"
    "--\n\n"
    "Batch evaluate candidate Astrometry.net quad hypotheses in parallel.\n"
    "\n"
    "Parameters\n"
    "----------\n"
    "pts_q : array_like of float64, shape (Q_pts, 2)\n"
    "    Pixel coordinates indexed by `f_quads`.\n"
    "pts_all : array_like of float64, shape (F, 2)\n"
    "    Full field detections ordered bright-to-faint for verification.\n"
    "f_quads : array_like of int32, shape (Nf, dimquads)\n"
    "    Field asterism vertex indices into `pts_q`.\n"
    "stars_xyz : array_like of float64, shape (S, 3)\n"
    "    Catalog ICRS unit direction vectors.\n"
    "r_quads : array_like of int32, shape (Nr, dimquads)\n"
    "    Reference asterism vertex indices into `stars_xyz`.\n"
    "pairs : array_like of int32, shape (P, 2)\n"
    "    Candidate `(field_quad_idx, ref_quad_idx)` hypothesis pairs.\n"
    "ny, nx : int\n"
    "    Detector image height and width in pixels.\n"
    "crpix0_x, crpix0_y : float\n"
    "    0-based tangent projection reference pixel (`CRPIX - 1`).\n"
    "s_lo_rad, s_hi_rad : float\n"
    "    Allowed pixel scale bounds in radians per pixel.\n"
    "pixel_error : float\n"
    "    1-sigma astrometric positional error in pixels (> 0).\n"
    "distractor_frac : float\n"
    "    Prior distractor fraction strictly in (0, 1).\n"
    "max_match_sigma : float\n"
    "    Match gate multiplier (`tol = max_match_sigma * pixel_error`).\n"
    "log_odds_threshold : float\n"
    "    Cumulative log-odds threshold triggering early chunk stop.\n"
    "max_ref_verify : int\n"
    "    Maximum cone reference stars projected into the verification box.\n"
    "hint_xyz : array_like of float64, shape (3,) or None\n"
    "    Optional field-center unit vector prior (`None` disables).\n"
    "cos_hint : float\n"
    "    Minimum dot product between quad midpoint and `hint_xyz`.\n"
    "stars_mag : array_like of float64, shape (S,) or None\n"
    "    Optional catalog magnitudes for bright-first cone truncation.\n"
    "allow_reflection : int\n"
    "    Nonzero allows parity-flipped 2D similarity residuals.\n"
    "min_req_matches : int\n"
    "    Minimum matched pairs required for a valid hypothesis.\n"
    "\n"
    "Returns\n"
    "-------\n"
    "result : tuple or None\n"
    "    `None` if no hypothesis reaches `min_req_matches`, or a 9-tuple\n"
    "    `(pair_idx, log_odds, m_trial, cd_trial, ref_ids_box, ref_xyz_box,\n"
    "    matched_f, matched_r, residuals)` for the winning hypothesis.");

PyDoc_STRVAR(
    kScoreRegHypDoc,
    "score_quad_hypotheses_c(src, dst, sq, dq, pairs, scale_lo, scale_hi, "
    "pixel_tol, allow_reflection, min_matches)\n"
    "--\n\n"
    "Batch score 2D quad registration hypotheses using greedy 1-to-1 consensus.\n"
    "\n"
    "Parameters\n"
    "----------\n"
    "src : array_like of float64, shape (Ns, 2)\n"
    "    Source star pixel coordinates.\n"
    "dst : array_like of float64, shape (Nd, 2)\n"
    "    Destination star pixel coordinates.\n"
    "sq : array_like of int32, shape (Nsq, dimquads)\n"
    "    Source asterism vertex indices into `src`.\n"
    "dq : array_like of int32, shape (Ndq, dimquads)\n"
    "    Destination asterism vertex indices into `dst`.\n"
    "pairs : array_like of int32, shape (P, 2)\n"
    "    Candidate `(src_quad_idx, dst_quad_idx)` hypothesis pairs.\n"
    "scale_lo, scale_hi : float\n"
    "    Allowed relative backbone scale bounds.\n"
    "pixel_tol : float\n"
    "    Euclidean pixel radius for inlier consensus.\n"
    "allow_reflection : int\n"
    "    Nonzero allows parity-flipped 2D similarity fits.\n"
    "min_matches : int\n"
    "    Minimum unique 1-to-1 inliers required to accept a match.\n"
    "\n"
    "Returns\n"
    "-------\n"
    "result : tuple or None\n"
    "    `None` if no hypothesis achieves `min_matches`, or a 6-tuple\n"
    "    `(pair_idx, n_inliers, rms, homography_3x3, src_idx, dst_idx)`.");

PyMethodDef CoreMethods[] = {
    {"flatten_hit_pairs_c", astrometry_core::safe_call<astrometry_core::py_flatten_hit_pairs_c>,
     METH_VARARGS, "Pack ordered ragged hit rows into one int32 (N,2) array."},
    {"extract_quads_c", astrometry_core::safe_call<astrometry_core::py_extract_quads_c>,
     METH_VARARGS, kExtractQuadsDoc},
    {"build_sky_quads_c", astrometry_core::safe_call<astrometry_core::py_build_sky_quads_c>,
     METH_VARARGS, kBuildSkyQuadsDoc},
    {"verify_matches_c", astrometry_core::safe_call<astrometry_core::py_verify_matches_c>,
     METH_VARARGS, kVerifyMatchesDoc},
    {"evaluate_astrometry_hypotheses_c",
     astrometry_core::safe_call<astrometry_core::py_evaluate_astrometry_hypotheses_c>,
     METH_VARARGS, kEvalHypDoc},
    {"score_quad_hypotheses_c",
     astrometry_core::safe_call<astrometry_core::py_score_quad_hypotheses_c>,
     METH_VARARGS, kScoreRegHypDoc},
    {nullptr, nullptr, 0, nullptr},
};

struct PyModuleDef core_module = {
    PyModuleDef_HEAD_INIT,
    "_core",
    kModuleDoc,
    -1,
    CoreMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__core(void) {
    import_array();
    PyObject* module = PyModule_Create(&core_module);
    return module;
}
