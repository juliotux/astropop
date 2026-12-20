"""Optimization must preserve rejection centers, scatter and mask semantics."""

import numpy as np
import pytest

from astropop.astrometry.core.statistics import masked_median_axis0


@pytest.mark.parametrize('n', [1, 2, 3, 5, 20, 40])
def test_masked_median_matches_reference_exactly(n):
    rng = np.random.default_rng(431)
    data = rng.normal(size=(n, 9, 13))
    mask = rng.random(data.shape) < 0.25
    mask[:, 0, 0] = True
    data[:, 1, 1] = 0.0
    data[0, 1, 1] = -0.0
    for x, m in [(data, mask), (data[:, ::-1], mask[:, ::-1]), (data.astype('>f8'), mask)]:
        expected = np.ma.median(np.ma.array(x, mask=m), axis=0).filled(0.0)
        actual = masked_median_axis0(x, m)
        np.testing.assert_array_equal(actual, expected)
        expected_scatter = np.ma.median(abs(np.ma.array(x, mask=m) - expected), axis=0).filled(0.0)
        np.testing.assert_array_equal(masked_median_axis0(abs(x - actual), m), expected_scatter)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_nonfinite_values_keep_reference_behavior(value):
    data = np.arange(5 * 3 * 4, dtype=float).reshape(5, 3, 4)
    mask = np.zeros(data.shape, bool)
    data[0, 0, 0] = value
    data[:, 1, 1] = value
    mask[:, 1, 1] = True
    with np.errstate(invalid='ignore'):
        expected = np.ma.median(np.ma.array(data, mask=mask), axis=0).filled(0.0)
        np.testing.assert_array_equal(masked_median_axis0(data, mask), expected)


def test_median_does_not_modify_sources_and_checks_shape():
    data = np.arange(3 * 4, dtype=float).reshape(3, 4)
    mask = data % 3 == 0
    original = data.copy()
    original_mask = mask.copy()
    masked_median_axis0(data, mask)
    np.testing.assert_array_equal(data, original)
    np.testing.assert_array_equal(mask, original_mask)
    with pytest.raises(ValueError):
        masked_median_axis0(np.empty((0, 4)), np.empty((0, 4), bool))
