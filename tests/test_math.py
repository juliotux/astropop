# Licensed under a 3-clause BSD style license - see LICENSE.rst
# flake8: noqa: F403, F405

from astropop.math.hasher import hasher
from astropop.math.array import xy2r, iraf_indices, trim_array,  \
                                all_equal
import pytest
import numpy as np

from astropop.testing import *


def test_hasher():
    s = 'asdf1234 &*()[]'
    h = hasher(s, 10)
    assert_equal(h, '4b37febb5e')


def test_xy2r():
    f = np.arange(4).reshape((2, 2))
    x, y = iraf_indices(f)
    r, outf = xy2r(x, y, f, 0.0, 0.0)
    assert_equal(r, [0, 1, 1, np.sqrt(2)])
    assert_equal(f.ravel(), outf)  # no reordering expected


def test_iraf_indices():
    f = np.arange(4).reshape((2, 2))
    x, y = iraf_indices(f)
    assert_equal(x, [[0, 1], [0, 1]])
    assert_equal(y, [[0, 0], [1, 1]])


class Test_AllEqual():
    def test_all_equal_1d_true(self):
        a = np.ones(10)
        assert_true(all_equal(a))

        a = np.zeros(10)
        assert_true(all_equal(a))

        a = np.array(['aAa']*10)
        assert_true(all_equal(a))

    def test_all_equal_1d_false(self):
        a = np.ones(10)
        a[2] = 2
        assert_false(all_equal(a))

        a = np.zeros(10)
        a[2] = 2
        assert_false(all_equal(a))

        a = np.array(['aAa']*10)
        a[2] = 'bBb'
        assert_false(all_equal(a))

    def test_all_equal_2d_true(self):
        a = np.ones((5, 5))
        assert_true(all_equal(a))

        a = np.zeros((5, 5))
        assert_true(all_equal(a))

        a = ['aAa']*5
        a = np.array([a]*5)
        assert_true(all_equal(a))

    def test_all_equal_2d_false(self):
        a = np.ones((5, 5))
        a[2][2] = 2
        assert_false(all_equal(a))

        a = np.zeros((5, 5))
        a[2][2] = 2
        assert_false(all_equal(a))

        a = ['aAa']*5
        a = np.array([a]*5)
        a[2][2] = 'bBb'
        assert_false(all_equal(a))


class Test_TrimArray():
    def test_trim_array_centered(self):
        y, x = np.indices((100, 100))
        a = x*y
        ta, tx, ty = trim_array(a, 21, (50, 50), (y, x))
        assert_equal(ta, a[39:61, 39:61])
        assert_equal(tx, x[39:61, 39:61])
        assert_equal(ty, y[39:61, 39:61])
        assert_equal(np.min(tx), 39)
        assert_equal(np.max(tx), 60)
        assert_equal(np.min(ty), 39)
        assert_equal(np.max(ty), 60)
        assert_equal(np.min(ta), 39*39)
        assert_equal(np.max(ta), 60*60)

    def test_trim_array_right(self):
        y, x = np.indices((100, 100))
        a = x*y
        ta, tx, ty = trim_array(a, 21, (95, 50), (y, x))
        assert_equal(ta, a[39:61, 84:])
        assert_equal(tx, x[39:61, 84:])
        assert_equal(ty, y[39:61, 84:])
        assert_equal(np.min(tx), 84)
        assert_equal(np.max(tx), 99)
        assert_equal(np.min(ty), 39)
        assert_equal(np.max(ty), 60)
        assert_equal(np.min(ta), 84*39)
        assert_equal(np.max(ta), 99*60)

    def test_trim_array_left(self):
        y, x = np.indices((100, 100))
        a = x*y
        ta, tx, ty = trim_array(a, 21, (5, 50), (y, x))
        assert_equal(ta, a[39:61, :16])
        assert_equal(tx, x[39:61, :16])
        assert_equal(ty, y[39:61, :16])
        assert_equal(np.min(tx), 0)
        assert_equal(np.max(tx), 15)
        assert_equal(np.min(ty), 39)
        assert_equal(np.max(ty), 60)
        assert_equal(np.min(ta), 0*39)
        assert_equal(np.max(ta), 15*60)

    def test_trim_array_bottom(self):
        y, x = np.indices((100, 100))
        a = x*y
        ta, tx, ty = trim_array(a, 21, (50, 5), (y, x))
        assert_equal(ta, a[:16, 39:61])
        assert_equal(tx, x[:16, 39:61])
        assert_equal(ty, y[:16, 39:61])
        assert_equal(np.min(ty), 0)
        assert_equal(np.max(ty), 15)
        assert_equal(np.min(tx), 39)
        assert_equal(np.max(tx), 60)
        assert_equal(np.min(ta), 0*39)
        assert_equal(np.max(ta), 15*60)

    def test_trim_array_top(self):
        y, x = np.indices((100, 100))
        a = x*y
        ta, tx, ty = trim_array(a, 21, (50, 95), (y, x))
        assert_equal(ta, a[84:, 39:61])
        assert_equal(tx, x[84:, 39:61])
        assert_equal(ty, y[84:, 39:61])
        assert_equal(np.min(ty), 84)
        assert_equal(np.max(ty), 99)
        assert_equal(np.min(tx), 39)
        assert_equal(np.max(tx), 60)
        assert_equal(np.min(ta), 84*39)
        assert_equal(np.max(ta), 99*60)

    def test_trim_array_no_indices(self):
        y, x = np.indices((100, 100))
        a = x*y
        ta, tx, ty = trim_array(a, 21, (50, 95))
        assert_equal(ta, a[84:, 39:61])
        assert_equal(tx, 11)
        assert_equal(ty, 11)

    def test_trim_array_one_origin(self):
        y, x = np.indices((100, 100))
        a = x*y
        ta, tx, ty = trim_array(a, 21, (50, 95), origin=1)
        assert_equal(ta, a[85:, 40:62])
        assert_equal(tx, 11)
        assert_equal(ty, 11)

    def test_trim_array_even(self):
        y, x = np.indices((100, 100))
        a = x*y
        ta, tx, ty = trim_array(a, 20, (50, 95))
        assert_equal(ta, a[85:, 40:61])
        assert_equal(tx, 10)
        assert_equal(ty, 10)


class Test_Deriv():
    def test_deriv_pow_and_copysign_edge_cases(self):
        from astropop.math._deriv import _deriv_pow_0, _deriv_copysign

        # Symmetric finite difference evaluates negative base at 0 - eps -> nan for fractional power
        with pytest.warns(RuntimeWarning, match='invalid value encountered in power'):
            assert_true(np.isnan(_deriv_pow_0(0.0, 1.5)))
        assert_equal(_deriv_copysign(-2.0, 1.0), -1.0)
        assert_equal(_deriv_copysign(-2.0, -1.0), 1.0)

    def test_numerical_derivative_zero_point(self):
        from astropop.math._deriv import numerical_derivative

        df = numerical_derivative(lambda x: x**2 + 3*x, 0)
        assert_almost_equal(df(0.0), 3.0)

    def test_propagate_error_fallback_returns_nan(self, monkeypatch):
        from astropop.math import _deriv

        def raise_zero_div(*args):
            raise ZeroDivisionError('boom')

        monkeypatch.setitem(_deriv.derivatives, '_bad1', raise_zero_div)
        monkeypatch.setitem(_deriv.derivatives, '_bad2', (raise_zero_div, raise_zero_div))

        assert_true(np.isnan(_deriv.propagate_1('_bad1', 1.0, 1.0, 0.1)))
        res1 = _deriv.propagate_1('_bad1', np.ones((2, 2)), np.ones((2, 2)), 0.1)
        assert_equal(res1.shape, (2, 2))
        assert_true(np.all(np.isnan(res1)))

        res2 = _deriv.propagate_2('_bad2', np.ones((2, 3)), np.ones((2, 3)), np.ones((2, 3)), 0.1, 0.1)
        assert_equal(res2.shape, (2, 3))
        assert_true(np.all(np.isnan(res2)))


class Test_MathRegressions:

    @pytest.mark.parametrize('position', [(-20, 3), (3, -20), (20, 3), (3, 20)])
    def test_trim_outside_image_is_empty(self, position):
        data = np.arange(36).reshape(6, 6)
        result, _, _ = trim_array(data, 2, position)
        assert_equal(result.size, 0)

    def test_trim_fractional_negative_edge(self):
        data = np.arange(36).reshape(6, 6)
        result, x, y = trim_array(data, 2, (-1.2, 2))
        assert_equal(result.shape, (3, 0))
        assert_equal((x, y), (-1.2, 1))

    def test_xy2r_accepts_lists(self):
        radius, values = xy2r([0, 3], [0, 4], [10, 20], 0, 0)
        assert_equal(radius, [0, 5])
        assert_equal(values, [10, 20])

    def test_hasher_large_arrays_include_middle_values(self):
        first = np.zeros(10000)
        second = first.copy()
        second[5000] = 1
        assert hasher(first) != hasher(second)

    @pytest.mark.parametrize('size', [0, -1, 65])
    def test_hasher_invalid_size(self, size):
        with pytest.raises(ValueError):
            hasher('abc', size)

    @pytest.mark.parametrize('size', [True, 1.5, '8'])
    def test_hasher_noninteger_size(self, size):
        with pytest.raises(TypeError):
            hasher('abc', size)
