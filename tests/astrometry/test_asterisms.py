"""Unit tests for astropop.astrometry.asterisms (C++17/OpenMP vs NumPy fallback)."""

from __future__ import annotations

import numpy as np
import pytest

from astropop.astrometry.quadhash.asterisms import HAS_C_EXT, compute_quad_code, extract_quads, flip_quad_codes


def test_compute_quad_code_rotation_scale_translation_invariant():
    pts = np.array([[10.0, 20.0], [110.0, 70.0], [50.0, 45.0], [70.0, 25.0]])
    code1, _ = compute_quad_code(pts[0], pts[1], pts[2:])

    # Apply rotation + scale + translation
    theta = np.radians(58.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    pts2 = 2.75 * (pts @ rot.T) + np.array([-300.0, 810.0])
    code2, _ = compute_quad_code(pts2[0], pts2[1], pts2[2:])
    np.testing.assert_allclose(code1, code2, atol=1e-12)


def test_compute_quad_code_degenerate_backbone_raises():
    with pytest.raises(ValueError, match='distinct'):
        compute_quad_code([1.0, 2.0], [1.0, 2.0], [3.0, 4.0])


@pytest.mark.parametrize('dimquads', [3, 4])
def test_flip_quad_codes_matches_reflected_points(dimquads):
    rng = np.random.default_rng(11)
    # Keep stars well inside unit circle of AB
    a = np.array([100.0, 100.0])
    b = np.array([300.0, 260.0])
    pts_mid = np.array([[180.0, 190.0], [230.0, 150.0]])[:dimquads - 2]
    all_pts = np.vstack([a, b, pts_mid])

    code_orig, _ = compute_quad_code(all_pts[0], all_pts[1], all_pts[2:])
    c_flip, _ = flip_quad_codes(code_orig[np.newaxis, :], dimquads=dimquads)

    # Double flip restores original canonicalized code
    c_double, _ = flip_quad_codes(c_flip, dimquads=dimquads)
    np.testing.assert_allclose(c_double[0], code_orig, atol=1e-12)

    # Check direct reflection match against random reflected quads in extract_quads
    pts = rng.uniform(0, 1000, size=(12, 2))
    _iq_orig, cq_orig = extract_quads(pts, min_diam=50, dimquads=dimquads, use_c=False)
    flipped_pred, _ = flip_quad_codes(cq_orig, dimquads=dimquads)
    _iq_refl, cq_refl = extract_quads(pts[:, [1, 0]], min_diam=50, dimquads=dimquads, use_c=False)
    # Sort rounded lexicographically to avoid 1e-16 floating tie ambiguity
    p_round = np.round(flipped_pred, 10)
    r_round = np.round(cq_refl, 10)
    ord_pred = np.lexsort(p_round.T)
    ord_refl = np.lexsort(r_round.T)
    np.testing.assert_allclose(flipped_pred[ord_pred], cq_refl[ord_refl], atol=1e-12)


@pytest.mark.parametrize('dimquads', [3, 4])
def test_extract_quads_c_vs_numpy_parity(dimquads):
    rng = np.random.default_rng(42)
    pts = rng.uniform(0, 1000, size=(22, 2))
    iq_py, cq_py = extract_quads(pts, min_diam=40.0, max_diam=600.0, dimquads=dimquads, use_c=False)
    assert len(iq_py) > 0

    if dimquads == 4:
        assert np.all(cq_py[:, 0] <= cq_py[:, 2] + 1e-12)
        assert np.all(cq_py[:, 0] + cq_py[:, 2] <= 1.0 + 1e-12)
    else:
        assert np.all(cq_py[:, 0] <= 0.5 + 1e-12)

    if HAS_C_EXT:
        iq_c, cq_c = extract_quads(pts, min_diam=40.0, max_diam=600.0, dimquads=dimquads, use_c=True)
        assert len(iq_c) == len(iq_py)
        ord_c = np.lexsort(iq_c.T)
        ord_py = np.lexsort(iq_py.T)
        np.testing.assert_array_equal(iq_c[ord_c], iq_py[ord_py])
        np.testing.assert_allclose(cq_c[ord_c], cq_py[ord_py], atol=1e-12)


def test_extract_small_edge_cases():
    pts = np.array([[0.0, 0.0], [10.0, 0.0]])
    iq, cq = extract_quads(pts, use_c=False)
    assert iq.shape == (0, 4)
    assert cq.shape == (0, 4)


@pytest.mark.parametrize('dim', [3, 4])
def test_capped_extraction_has_identical_priority_in_both_backends(dim):
    """Review 17: bounded selection has a total, backend-independent order."""
    pts = np.random.default_rng(71).uniform(0, 1000, (25, 2))
    full_i, full_c = extract_quads(pts, dimquads=dim, max_quads=0, use_c=False)
    assert len(full_i) > 50
    for use_c in [False, True] if HAS_C_EXT else [False]:
        idx, codes = extract_quads(pts, dimquads=dim, max_quads=50, use_c=use_c)
        np.testing.assert_array_equal(idx, full_i[:50])
        np.testing.assert_allclose(codes, full_c[:50], atol=1e-12)


def test_capped_extraction_bounds_peak_memory():
    """The cap must bound retained candidates, not just the final array length."""
    import tracemalloc

    pts = np.random.default_rng(71).uniform(0, 1000, (26, 2))
    peaks = []
    for cap in (64, 0):
        tracemalloc.start()
        extract_quads(pts, max_quads=cap, use_c=False)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert peaks[0] < peaks[1] / 4


@pytest.mark.parametrize('use_c', [False, True])
def test_extraction_observes_deadline(use_c):
    import time

    pts = np.random.default_rng(71).uniform(0, 1000, (26, 2))
    with pytest.raises(TimeoutError):
        extract_quads(pts, use_c=use_c, deadline=time.monotonic() - 1.0)


def test_native_cap_bounds_peak_rss():
    """Observe native allocations in fresh Linux workers, beyond tracemalloc."""
    import json
    import os
    import subprocess
    import sys

    if not HAS_C_EXT or sys.platform != 'linux':
        pytest.skip('native Linux process RSS measurement required')
    # ru_maxrss can retain the pre-exec parent's high-water mark. VmHWM
    # belongs to the new Linux address space and measures this worker alone.
    program = """import json,numpy as np
from pathlib import Path
from astropop.astrometry.quadhash import extract_quads
points=np.random.default_rng(71).uniform(0,1000,(70,2))
idx,codes=extract_quads(points,max_quads={cap})
peak_kib=int(next(line for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')).split()[1])
print(json.dumps([len(idx),peak_kib*1024]))
"""
    runs = []
    for cap in (64, 0):
        result = subprocess.run([sys.executable, '-c', program.format(cap=cap)],
                                env=dict(os.environ,
                                         OMP_NUM_THREADS='2'), capture_output=True, text=True, check=True, timeout=45)
        runs.append(json.loads(result.stdout))
    assert runs[0][0] == 64
    assert runs[1][0] > 100_000
    assert runs[0][1] + 16 * 1024**2 < runs[1][1]


def test_canonical_vertex_permutation():
    from astropop.astrometry.quadhash.asterisms import flip_quads_with_indices

    # The unit diagonal makes detector positions equal to code coordinates.
    code, swapped = compute_quad_code([0, 0], [1, 1], [[.6, .7], [.2, .3]])
    assert not swapped
    np.testing.assert_allclose(code, [.2, .3, .6, .7])
    triangle, swapped = compute_quad_code([0, 0], [1, 1], [.8, .3])
    assert swapped
    np.testing.assert_allclose(triangle, [.2, .7])
    ids, reflected = flip_quads_with_indices([[0, 1, 2]], triangle, dimquads=3)
    np.testing.assert_array_equal(ids, [[1, 0, 2]])
    np.testing.assert_allclose(reflected, [[.3, .8]])
    pts = np.array([[0., 0.], [1., 1.], [.2, .3], [.6, .7]])
    indices, codes = extract_quads(pts, circle_cut=False, use_c=False)
    assert len(indices) == 1
    np.testing.assert_allclose(codes[0], code)


def test_invalid_quad_dimensions():
    for dim, code in [(3, np.zeros(4)), (4, np.zeros(2)), (5, np.zeros(6))]:
        with pytest.raises(ValueError, match='dimquads'):
            flip_quad_codes(code, dimquads=dim)
    with pytest.raises(ValueError, match='dimquads'):
        extract_quads(np.eye(2), dimquads=2)
    with pytest.raises(ValueError, match='diameter'):
        extract_quads(np.eye(2), min_diam=10., max_diam=5.)
