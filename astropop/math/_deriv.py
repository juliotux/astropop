"""Function derivatives for error propagation."""

from __future__ import annotations

import sys
import typing as _t
from functools import partial

import numpy as np
import numpy.typing as _npt

from .._typing import NumberArray as _NumberArray

__all__ = ['derivatives', 'propagate_1', 'propagate_2']

STEP_SIZE = np.sqrt(sys.float_info.epsilon)


def _deriv_pow_0(x: _NumberArray, y: _NumberArray) -> _NumberArray:
    """Partial derivative of x**y in x, including exact constant powers."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    with np.errstate(all='ignore'):
        return np.where(y == 0, 0.0, y * np.float_power(x, np.asarray(y) - 1))


def _deriv_pow_1(x: _NumberArray, y: _NumberArray) -> _NumberArray:
    """Partial derivative of x**y in y on the real-valued domain."""
    with np.errstate(all='ignore'):
        return np.where((np.asarray(x) == 0) & (np.asarray(y) > 0), 0.0, np.log(x) * np.float_power(x, y))


def _deriv_mod_1(x: _NumberArray, y: _NumberArray) -> _NumberArray:
    """Differentiate x - floor(x/y)*y away from remainder jumps."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    with np.errstate(all='ignore'):
        remainder = np.remainder(x, y)
        distance = np.minimum(np.abs(remainder), np.abs(y - remainder))
        # Either sign of divisor has jumps on both sides of a multiple.
        near_jump = distance <= STEP_SIZE * np.maximum(1, np.abs(x))
        return np.where(near_jump & (x != 0), np.inf, -np.floor(x / y))


def _deriv_copysign(x: _NumberArray, y: _NumberArray) -> _NumberArray:
    """Differentiate copysign with respect to its magnitude argument."""
    return np.copysign(1.0, x) * np.copysign(1.0, y)


# Function partial derivatives for x and y
_binary_derivatives = {
    'add': (lambda x, y: 1.0, lambda x, y: 1.0),
    'sub': (lambda x, y: 1.0, lambda x, y: -1.0),
    'div': (lambda x, y: 1 / y, lambda x, y: -x / (y**2)),
    'truediv': (lambda x, y: 1 / y, lambda x, y: -x / (y**2)),
    'floordiv': (lambda x, y: 0.0, lambda x, y: 0.0),
    'mod': (lambda x, y: 1.0, _deriv_mod_1),
    'mul': (lambda x, y: y, lambda x, y: x),
    'arctan2': (lambda y, x:
                (x / np.hypot(x, y)) / np.hypot(x, y), lambda y, x: -(y / np.hypot(x, y)) / np.hypot(x, y)),
    'hypot': (lambda x, y: x / np.hypot(x, y), lambda x, y: y / np.hypot(x, y)),
    'copysign': (_deriv_copysign, lambda x, y: 0.0),
    'pow': (_deriv_pow_0, _deriv_pow_1),
}

_unary_derivatives = {
    'arccos': (lambda x: -1 / np.sqrt(1 - x**2)),
    'arccosh': (lambda x: 1 / np.sqrt(x**2 - 1)),
    'arcsin': (lambda x: 1 / np.sqrt(1 - x**2)),
    'arcsinh': (lambda x: 1 / np.sqrt(1 + x**2)),
    'arctan': (lambda x: 1 / (1 + x**2)),
    'arctanh': (lambda x: 1 / (1 - x**2)),
    'cos': (lambda x: -np.sin(x)),
    'cosh': (np.sinh),
    'exp': (np.exp),
    'expm1': (np.exp),
    'exp2': (lambda x: np.exp2(x) * np.log(2)),
    'log': (lambda x: 1 / x),  # for np, log=ln
    'log10': (lambda x: 1 / (x * np.log(10.0))),
    'log2': (lambda x: 1 / (x * np.log(2.0))),
    'log1p': (lambda x: 1 / (1 + x)),
    'sin': (np.cos),
    'sinh': (np.cosh),
    'tan': (lambda x: 1 + np.tan(x)**2),
    'tanh': (lambda x: 1 - np.tanh(x)**2)
}

# Retain the public lookup while keeping unary and binary definitions separate.
derivatives = {**_unary_derivatives, **_binary_derivatives}


def propagate_1(func: str, fx: _npt.ArrayLike, x: _npt.ArrayLike, sx: _npt.ArrayLike) -> _NumberArray:
    """Propagate errors using function derivatives.

    Parameters
    ----------
    func
        Function name to perform error propagation. Must be in derivatives
        keys.
    fx
        Numerical result of f(x, y).
    x
        Variable of the function.
    sx
        1-sigma errors of the function variable.

    Returns
    -------
    sf
        1-sigma uncorrelated error associated to the operation.
    """
    if func not in derivatives.keys():
        raise ValueError(f'func {func} not in derivatives.')

    if not callable(derivatives[func]):
        raise ValueError(f'func {func} is not a 1 variable function.')

    try:
        with np.errstate(all='ignore'):
            deriv = derivatives[func](np.asarray(x, dtype=float))
            return np.where(np.asarray(sx) == 0, 0.0, np.abs(deriv) * np.abs(sx))
    except (ValueError, ZeroDivisionError, OverflowError):
        shape = np.shape(fx)
        if len(shape) == 0:
            return np.nan
        else:
            return np.full(shape, fill_value=np.nan)


def propagate_2(func: str, fxy: _npt.ArrayLike, x: _npt.ArrayLike, y: _npt.ArrayLike, sx: _npt.ArrayLike,
                sy: _npt.ArrayLike) -> _NumberArray:
    """Propagate errors using function derivatives.

    Parameters
    ----------
    func
        Function name to perform error propagation. Must be in derivatives
        keys.
    fxy
        Numerical result of f(x, y).
    x, y
        Variables of the function.
    sx, sy
        1-sigma errors of the function variables.

    Returns
    -------
    sf
        1-sigma uncorrelated error associated to the operation.
    """
    if func not in derivatives.keys():
        raise ValueError(f'func {func} not in derivatives.')

    if callable(derivatives[func]):
        raise ValueError(f'func {func} is not a 2 variable function.')

    deriv_x, deriv_y = derivatives[func]
    try:
        x, y, sx, sy = (np.asarray(value, dtype=float) for value in (x, y, sx, sy))
        with np.errstate(all='ignore'):
            # An exact operand contributes no variance even where its partial
            # derivative is undefined (e.g. a negative base's exact power).
            dx = np.where(sx == 0, 0.0, deriv_x(x, y) * sx)
            dy = np.where(sy == 0, 0.0, deriv_y(x, y) * sy)
            return np.hypot(dx, dy)
    except (ValueError, ZeroDivisionError, OverflowError):
        shape = np.shape(fxy)
        if len(shape) == 0:
            return np.nan
        else:
            return np.full(shape, fill_value=np.nan)


def numerical_derivative(func: _t.Callable[..., _NumberArray], arg_ref: int | str,
                         step: float = STEP_SIZE) -> _t.Callable[..., _NumberArray]:
    """Create a function to compute a numerical derivative of func.

    Parameters
    ----------
    func
        The function to compute the numerical derivative.
    arg_ref
        Variable to be used for differentiation. If int, a position will be
        used. If string, a variable name will be used.
    step
        Epsilon to compute the numerical derivative, using the
        (-epsilon, +epsilon) method.

    Returns
    -------
    derivative_wrapper
        Partial derivative function.

    Notes
    -----
    - Implementation based on `uncertainties` package.
    """
    if not callable(func):
        raise TypeError(f'function {func} not callable.')

    # If reference variable is in kwargs (str) instead of args (int).

    @partial(np.vectorize, otypes=[float])
    def derivative_wrapper(*args: _NumberArray, **kwargs: _t.Any) -> _NumberArray:
        """
        Partial derivative, calculated with the (-epsilon, +epsilon)
        method, which is more precise than the (0, +epsilon) method.
        """
        # Scale the step to the selected parameter.
        if isinstance(arg_ref, str):
            var_v = kwargs[arg_ref]
        else:
            var_v = args[arg_ref]

        eps = step * abs(var_v)
        if not eps:
            # Arbitrary, but "small" with respect to 1:
            eps = step

        # Replace the selected argument with a new value rather than
        # mutating an array shared through the shallow argument copies.
        kwargs_p = kwargs.copy()
        kwargs_m = kwargs.copy()
        args_p = list(args)
        args_m = list(args)

        if isinstance(arg_ref, str):
            kwargs_p[arg_ref] = var_v + eps
            kwargs_m[arg_ref] = var_v - eps
        else:
            args_p[arg_ref] = var_v + eps
            args_m[arg_ref] = var_v - eps

        # Evaluate both sides of the centered difference.
        f_plus = func(*args_p, **kwargs_p)
        f_minus = func(*args_m, **kwargs_m)

        return (f_plus - f_minus) / 2 / eps

    return derivative_wrapper
