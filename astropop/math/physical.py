# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Math operations with uncertainties and units.

Simplified version of ``uncertainties`` python package with some
`~astropy.units` addings, in a much more free form."""

from __future__ import annotations

import numbers
import types as _types
import typing as _t
from functools import partial, wraps

import numpy as np
import numpy.typing as _npt
from astropy import units
from astropy.nddata import CCDData, StdDevUncertainty
from astropy.units import Quantity, UnitsError

from .._typing import Axis as _Axis
from .._typing import Index as _Index
from .._typing import NumberArray as _NumberArray
from .._typing import QuantityInput as _QuantityInput
from .._typing import UnitLike as _UnitLike
from .._unit_property import unit_property
from ._deriv import propagate_1, propagate_2

_F = _t.TypeVar('_F', bound=_t.Callable[..., object])
_FloatArray: _t.TypeAlias = float | _npt.NDArray[np.float64]

__all__ = ['unit_property', 'QFloat', 'qfloat', 'units', 'UnitsError', 'equal_within_errors']

HANDLED_AFUNCS = {}
HANDLED_UFUNCS = {}  # must be func(method, *inputs, **kwargs)


def _implements_array_func(numpy_function: _t.Callable[..., object]) -> _t.Callable[[_F], _F]:
    """Register an __array_function__ implementation for QFloat objects."""

    def decorator_array_func(func: _F) -> _F:
        """Register the callable for the selected NumPy array function and
        return it.
        """
        HANDLED_AFUNCS[numpy_function] = func
        return func

    return decorator_array_func


def _implements_ufunc(numpy_ufunc: np.ufunc) -> _t.Callable[[_F], _F]:
    """Register an ufunc implementation for QFloat objects."""

    def decorator_ufunc(func: _F) -> _F:
        """Register the callable for the selected NumPy ufunc and return it."""
        HANDLED_UFUNCS[numpy_ufunc] = func
        return func

    return decorator_ufunc


def convert_to_qfloat(value: _QuantityInput) -> QFloat:
    """Convert a value to QFloat.

    Notes
    -----
    - The ``unit`` is extracted from a ``unit`` attribute in the number.
      If this attribute is not present, the number is considered dimensionless.
    - Compliant inputs include:
        * Python standard real numbers;
        * NumPy arrays, lists and tuples of real numbers;
        * `~astropy.units.Quantity` and `~astropop.framedata.FrameData`
          instances;
        * `~astropy.nddata.CCDData` instances, converting variance or inverse
          variance uncertainties to standard deviations;
        * `~astropy.units.UnitBase` and unit strings (converted to ``1.0``
          with zero uncertainty in that unit).
    """
    # Not change if value is already a qfloat
    if isinstance(value, QFloat):
        return value

    # extract unit (force)
    unit = getattr(value, 'unit', None)

    # number support
    if isinstance(value, numbers.Number):
        # Pure numbers or NDArray don't have uncertainty
        return QFloat(value, None, unit)

    # Numpy arrays support. They need to handle single numbers or ufloat
    if isinstance(value, (np.ndarray, list, tuple)):
        # Astropy Quantities
        if isinstance(value, Quantity):
            return QFloat(value.value, None, _t.cast(_UnitLike, value.unit))
        # Everything else is considered numbers.
        return QFloat(value, None, unit)

    # FrameData support

    from ..framedata import FrameData

    if isinstance(value, FrameData):
        # avoid breaking the code due to cyclic imports
        return QFloat(value.data, value.get_uncertainty(False), value.unit)

    # Handle Astropy units to multiply
    if isinstance(value, (units.UnitBase, str)):
        return QFloat(1.0, 0.0, value)

    if isinstance(value, CCDData):
        uncertainty = value.uncertainty
        if uncertainty is not None:
            uncertainty = uncertainty.represent_as(StdDevUncertainty).array
        return QFloat(value.data, uncertainty, value.unit)

    raise ValueError(f'Value {value} is not QFloat compliant.')


def require_qfloat(func: _F) -> _F:
    """Require qfloat as argument decorator."""

    @wraps(func)
    def decorator(self: QFloat, *others: _QuantityInput) -> object:
        """Convert the other operands to QFloat before invoking the wrapped
        method.
        """
        try:
            others = tuple(convert_to_qfloat(i) for i in others)
        except (TypeError, ValueError):
            return NotImplemented
        return func(self, *others)

    return _t.cast(_F, decorator)


def _get_round_digit(std: float, sig: int) -> np.integer:
    """Get the number of digits to round the error."""
    return -np.int_(np.floor(np.log10(np.abs(std)))) + sig - 1


def _round_to_error(nom: float, std: float, sdig: int) -> tuple[float, float, float | np.integer]:
    """Round the numbers to the first digit of the error."""
    if not np.isfinite(std) or std == 0:
        return nom, std, np.nan
    dig = _get_round_digit(std, sdig)
    with np.errstate(all='ignore'):
        rounded = np.round(std, dig)
    if not np.isfinite(rounded) or rounded == 0:
        return nom, std, np.nan
    # Rounding can cross a decade (e.g. 0.98 -> 1); recompute the precision.
    dig = _get_round_digit(rounded, sdig)
    with np.errstate(all='ignore'):
        return np.round(nom, dig), np.round(rounded, dig), dig


def _format_qfloat(nominal: float, std_dev: float, sig_digits: int, pm_sign: str = '+-') -> str:
    """Format a qfloat number."""
    # TODO: scientific notation?
    # the numbers need to be rounded for larger than one error.
    nom, std, dig = _round_to_error(nominal, std_dev, sig_digits)
    if not np.isnan(dig):
        if dig > 0:
            return f'{nom:.{int(dig)}f}{pm_sign}{std:.{int(dig)}f}'
        return f'{nom:.0f}{pm_sign}{std:.0f}'
    return f'{nom}{pm_sign}{std}'


def _visible_errors(array: _npt.ArrayLike, summarize: bool, edgeitems: int) -> _t.Iterator[float]:
    """Yield errors in NumPy's displayed order without formatting hidden data.
    """
    array = np.asarray(array)
    if array.ndim == 0:
        yield float(array)
        return
    count = len(array)
    if summarize and count > 2 * edgeitems:
        indices = (*range(edgeitems), *range(count - edgeitems, count))
    else:
        indices = range(count)
    for index in indices:
        yield from _visible_errors(array[index], summarize, edgeitems)


def same_unit(qfloat1: _QuantityInput, qfloat2: _QuantityInput,
              func: _t.Callable[..., object] | None = None) -> tuple[QFloat, QFloat]:
    """Put 2 qfloats in the same unit."""
    qfloat1, qfloat2 = [convert_to_qfloat(i) for i in (qfloat1, qfloat2)]
    if qfloat1.unit == qfloat2.unit:
        return qfloat1, qfloat2
    return qfloat1, qfloat2.to(qfloat1.unit)


def equal_within_errors(qf1: _QuantityInput, qf2: _QuantityInput) -> bool | _npt.NDArray[np.bool_]:
    """Check if two QFloats are equal within errors.

    Parameters
    ----------
    qf1, qf2
        QFloats to compare.

    Returns
    -------
    equal
        `True` if the numbers are equal within the uncertainties
        (the difference is smaller than or equal to the sum of errors).
        `False` if they are different.

    Notes
    -----
    - We consider two numbers equal within errors when
      abs(number1 - number2) <= error1 + error2
    - Incompatible units means different numbers.

    Examples
    --------
    >>> from astropop.math import QFloat
    >>> from astropop.math.physical import equal_within_errors
    >>> first = QFloat(1., 0.1, 'm')
    >>> second = QFloat(115., 10., 'cm')

    >>> # Compare the difference with the sum of errors in compatible units.
    >>> print(bool(equal_within_errors(first, second)))
    True
    """
    qf1, qf2 = [convert_to_qfloat(i) for i in (qf1, qf2)]
    try:
        qf1, qf2 = same_unit(qf1, qf2, equal_within_errors)
    except UnitsError:
        # Incompatible units are different numbers.
        return False

    diff = np.abs(qf1.nominal - qf2.nominal)
    erro = qf1.uncertainty + qf2.uncertainty

    return diff <= erro


def qfloat(value: _QuantityInput, uncertainty: _npt.ArrayLike | None = None, unit: _UnitLike = None) -> QFloat:
    """Create a QFloat from the values.

    Parameters
    ----------
    value
        Nominal value(s) of the quantity.
    uncertainty
        Uncertainty value of the quantity. If `None`, the quantity will be
        considered with no errors. Must match ``value`` shape.
    unit
        The data unit. Must be `~astropy.units.Unit` compliant.

    Returns
    -------
    f
        The QFloat created.

    Examples
    --------
    >>> from astropop.math import qfloat
    >>> measurement = qfloat(10., 0.5, 'adu')
    >>> print(measurement.nominal, measurement.uncertainty, measurement.unit)
    10.0 0.5 adu
    """
    f = QFloat(value, uncertainty, unit)
    return f


@unit_property
class QFloat():
    """Storing float values with stddev uncertainties and units.

    Parameters
    ----------
    value
        Nominal value(s) of the quantity. Must be a real number, array of real
        numbers or a QFloat.
    uncertainty
        Uncertainty value of the quantity. If `None`, the quantity will be
        considered with no errors. Must match ``value`` shape.
    unit
        The data unit. Must be `~astropy.units.Unit` compliant.

    Notes
    -----
    - This class does not support memmapping and is intended for in-memory
      operations.
    - Units are handled by `~astropy.units`.
    - Math operations propagate units and uncertainties.

    Examples
    --------
    >>> from astropop.math import QFloat
    >>> length = QFloat(2., 0.1, 'm')

    >>> # Multiplying by an exact scalar scales the standard uncertainty too.
    >>> doubled = length * 3
    >>> print(f'{doubled.nominal:.1f} +/- '
    ...       f'{doubled.uncertainty:.1f} {doubled.unit}')
    6.0 +/- 0.3 m

    >>> # Arrays carry one standard uncertainty per nominal value.
    >>> samples = QFloat([1., 2.], [0.1, 0.2], 'm')
    >>> print(samples.shape, samples.uncertainty.tolist())
    (2,) [0.1, 0.2]
    """

    # The decorator installs this descriptor at runtime; expose both access
    # contracts to static tools without replacing the runtime implementation.
    if _t.TYPE_CHECKING:

        @property
        def unit(self) -> units.UnitBase:
            """Return the physical unit, using dimensionless units when none
            was stored.
            """
            ...

        @unit.setter
        def unit(self, value: _UnitLike) -> None:
            """Normalize and replace the unit without converting nominal values
            or errors.
            """
            ...

    _nominal: _FloatArray
    _uncert: _FloatArray
    _unit: units.UnitBase | None = None
    _sig_digits = 1

    def __init__(self, value: _QuantityInput, uncertainty: _npt.ArrayLike | None = None,
                 unit: _UnitLike = None) -> None:
        """Normalize nominal values, initialize standard uncertainties and
        assign the unit.
        """
        value, uncertainty, unit = self._check_inputs(value, uncertainty, unit)
        self._nominal = value
        self._set_uncert(uncertainty)
        self.unit = unit

    def _check_inputs(self, value: _QuantityInput, uncertainty: _npt.ArrayLike | None = None,
                      unit: _UnitLike = None) -> tuple[_FloatArray, _npt.ArrayLike | None, _UnitLike]:
        """Normalize real nominal values and extract an existing QFloat's
        components.

        Explicit uncertainty or unit overrides are rejected for QFloat inputs.
        Nonscalar nominal values are copied to floating-point arrays.
        """
        if isinstance(value, QFloat):
            qf = value
            value = value.nominal
            if uncertainty is not None:
                raise ValueError('uncertainty must be None if value is a '
                                 'QFloat.')
            uncertainty = qf.uncertainty
            if unit is not None:
                raise ValueError('unit must be None if value is a QFloat.')
            unit = qf.unit
        if np.any(np.asarray(value) == None):  # noqa: E711
            raise TypeError('value must be not None.')
        for i in value, uncertainty:
            if i is not None and (np.iscomplexobj(i) or not np.all(np.isreal(i))):
                raise TypeError('value and uncertainty must be real numbers, '
                                'or arrays of real numbers.')
        if not np.isscalar(value):
            value = np.array(value, dtype=float)
        else:
            value = float(_t.cast(float, value))
        return value, uncertainty, unit

    def _set_uncert(self, value: _npt.ArrayLike | None) -> None:
        """Store absolute uncertainties matching the nominal shape.

        None creates zero uncertainties. None entries in an uncertainty array
        are replaced by zero; mismatched shapes raise ValueError.
        """
        if value is None:
            if not np.isscalar(self._nominal):
                self._uncert = np.zeros_like(self._nominal)
            else:
                self._uncert = 0.0
        else:
            if np.iscomplexobj(value) or not np.all(np.isreal(value)):
                raise TypeError('uncertainty must be real numbers')
            if np.shape(value) != np.shape(self._nominal):
                raise ValueError('Uncertainty with shape different from '
                                 'nominal value: '
                                 f'{np.shape(value)} '
                                 f'{np.shape(self._nominal)}')
            if not np.isscalar(self._nominal):
                # Errors must be always positive
                original = np.asarray(value)
                value = np.array(original, dtype=float, copy=True)
                if original.dtype.kind == 'O':
                    value[original == None] = 0.0  # noqa: E711
                np.abs(value, out=value)
                self._uncert = value
            else:
                self._uncert = float(np.abs(value))

    def _set_nominal(self, value: _npt.ArrayLike) -> None:
        """Replace nominal values and reset their uncertainties.

        A tuple can supply value and uncertainty, optionally followed by a
        unit.
        Without a supplied unit the current unit is retained.
        """
        uncertainty = None
        unit = None
        if isinstance(value, tuple):
            if len(value) == 2:
                value, uncertainty = value
            else:
                value, uncertainty, unit = value
        value, uncertainty, unit = self._check_inputs(value, uncertainty, _t.cast(_UnitLike, unit))
        self._nominal = value
        self._set_uncert(uncertainty)
        if unit is not None:
            self.unit = unit

    @property
    def uncertainty(self) -> _FloatArray:
        """Uncertainty of the quantity."""
        return self._uncert

    @uncertainty.setter
    def uncertainty(self, value: _npt.ArrayLike | None) -> None:
        """Replace standard uncertainties after checking shape and taking
        absolute values.
        """
        self._set_uncert(value)

    @property
    def nominal(self) -> _FloatArray:
        """Nominal value of the quantity."""
        return self._nominal

    @nominal.setter
    def nominal(self, value: _npt.ArrayLike) -> None:
        """Replace nominal values, accepting optional uncertainty and unit
        tuple entries.
        """
        self._set_nominal(value)

    @property
    def std_dev(self) -> _FloatArray:
        """Alias for uncertainty."""
        return self.uncertainty

    @std_dev.setter
    def std_dev(self, value: _npt.ArrayLike | None) -> None:
        """Assign standard uncertainties through the uncertainty property."""
        self.uncertainty = value

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the quantity."""
        return np.shape(self.nominal)

    @property
    def size(self) -> int:
        """Number of elements in the quantity."""
        return np.size(self.nominal)

    @property
    def sig_digits(self) -> int:
        """Number of significant digits."""
        return self._sig_digits

    @sig_digits.setter
    def sig_digits(self, value: int) -> None:
        """Set display precision by converting a real value to an integer."""
        if not np.isreal(value):
            raise TypeError('sig_digits must be a real number.')
        self._sig_digits = int(value)

    def reset(self, value: _QuantityInput, uncertainty: _npt.ArrayLike | None = None, unit: _UnitLike = None) -> None:
        """Reset all the data.

        Parameters
        ----------
        value
            Nominal value(s) of the quantity.
        uncertainty
            Uncertainty value of the quantity. If `None`, the quantity will be
            considered with no errors. Must match ``value`` shape.
        unit
            The data unit. Must be `~astropy.units.Unit` compliant.
        """
        result = QFloat(value, uncertainty, unit)
        self._nominal, self._uncert, self._unit = result.nominal, result.uncertainty, result._unit

    def to(self, unit: _UnitLike) -> QFloat:
        """Convert this QFloat to another unit.

        Parameters
        ----------
        unit
            Target unit to convert to.

        Returns
        -------
        result
            A new instance of this class, converted to the new unit.

        Examples
        --------
        >>> from astropop.math import QFloat
        >>> meters = QFloat(1., 0.02, 'm')
        >>> centimeters = meters.to('cm')

        >>> # Convert both the nominal value and its standard uncertainty.
        >>> print(centimeters.nominal, centimeters.uncertainty,
        ...       centimeters.unit)
        100.0 2.0 cm
        >>> print(meters.nominal, meters.unit)
        1.0 m
        """
        # Unit's metaclass accepts the full UnitLike contract; its constructor
        # annotation describes only its string overload.
        unit_factory = _t.cast(_t.Callable[[_UnitLike], units.UnitBase], units.Unit)
        other = unit_factory(unit)
        # Absolute temperature conversion shifts values, but errors only scale.
        equivalencies = units.temperature()
        nominal = self.unit.to(other, self.nominal, equivalencies=equivalencies)
        factor = (self.unit.to(other, 1., equivalencies=equivalencies)
                  - self.unit.to(other, 0., equivalencies=equivalencies))
        uncertainty = np.multiply(self.uncertainty, abs(factor))
        return QFloat(nominal, uncertainty, other)

    @property
    def value(self) -> _FloatArray:
        """Same as nominal. For Astropy compatibility."""
        return self.nominal

    def __repr__(self) -> str:
        """Identify the quantity by its address and formatted value with
        uncertainty.
        """
        i = hex(id(self))
        return f'<QFloat at {i}>\n{self.__str__()}'

    def __str__(self) -> str:
        """Format nominal values and uncertainties with the selected precision
        and unit.
        """
        if self.shape == ():
            s = _format_qfloat(float(self.nominal), float(self.uncertainty), self.sig_digits)
        else:
            opt = np.get_printoptions()
            errors = iter(_visible_errors(np.asarray(self.uncertainty), self.size > 50, opt['edgeitems']))

            def formatter(value: np.floating) -> str:
                """Pair each visible nominal value with its corresponding
                error.
                """
                return _format_qfloat(float(value), next(errors), self.sig_digits)

            s = np.array2string(np.asarray(self.nominal), separator=', ', formatter={'float_kind': formatter},
                                max_line_width=opt['linewidth'], edgeitems=opt['edgeitems'], threshold=50)
        if self.unit != units.dimensionless_unscaled:
            if self.shape != ():
                s += ' unit='
            else:
                s += ' '
            s += f'{self.unit}'
        return s

    def __getitem__(self, index: _Index) -> QFloat:
        """Get one item of given index IF this is iterable."""
        if not isinstance(self.nominal, np.ndarray):
            raise TypeError('Scalar QFloat does not support indexing.')
        # NumPy accepts the dimension-dependent index forms in Index.
        numpy_index = _t.cast(_t.Any, index)
        v = self.nominal[numpy_index]
        s = np.asarray(self.uncertainty)[numpy_index]
        return QFloat(v, s, self.unit)

    def __setitem__(self, index: _Index, value: _QuantityInput) -> None:
        """Set one item at given index if this is iterable."""
        value = convert_to_qfloat(value)
        _, value = same_unit(self, value, self.__setitem__)

        if not isinstance(self._nominal, np.ndarray):
            raise TypeError('Scalar QFloat does not support item assignment.')
        numpy_index = _t.cast(_t.Any, index)
        self._nominal[numpy_index] = value.nominal
        _t.cast(np.ndarray, self._uncert)[numpy_index] = value.uncertainty

    def __len__(self) -> int:
        """Return the leading nominal-array length; scalar quantities raise
        TypeError.
        """
        if not isinstance(self.nominal, np.ndarray):
            raise TypeError('Scalar QFloat has no length.')
        return len(self.nominal)

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs: _QuantityInput,
                        **kwargs: _t.Any) -> QFloat | _NumberArray | tuple[QFloat, QFloat] | _types.NotImplementedType:
        """Wrap numpy ufuncs, using uncertainties and units.

        Parameters
        ----------
        ufunc
            Ufunc object that was called.
        method
            String indicating which Ufunc method was called
            (``__call__``, ``reduce``, ``reduceat``, ``accumulate``,
            ``outer`` or ``inner``).
        inputs
            Input arguments to the ``ufunc``.
        kwargs
            Optional keyword arguments of the ``ufunc``.

        Returns
        -------
        result
            Results of the ufunc, with the unit and uncertainty.
        """
        # Only call supported now
        if method != '__call__':
            return NotImplemented

        if ufunc not in HANDLED_UFUNCS:
            return NotImplemented

        # put all inputs as QFloats, a local "require_qfloat"
        converted = [convert_to_qfloat(i) for i in inputs]

        out = kwargs.get('out', None)
        if out is not None:
            raise NotImplementedError('`out` argument not supported yet.')

        result = HANDLED_UFUNCS[ufunc](*converted, **kwargs)

        return result

    def __array_function__(
            self, func: _t.Callable[..., object], types: _t.Collection[type], args: tuple[object, ...],
            kwargs: dict[str, _t.Any]) -> QFloat | _NumberArray | tuple[int, ...] | _types.NotImplementedType:
        """Wrap numpy functions.

        Parameters
        ----------
        func
            Arbitrary callable exposed by NumPy’s public API.
        types
            Collection of unique argument types from the original NumPy
            function call that implement ``__array_function__``.
        args
            Positional arguments directly passed on from the original call.
        kwargs
            Keyword arguments directly passed on from the original call.
        """
        if func not in HANDLED_AFUNCS:
            return NotImplemented

        return HANDLED_AFUNCS[func](*args, **kwargs)

    def __eq__(self, other: object) -> bool:
        """Test exact equality of all nominal values and uncertainties after
        unit conversion.

        Return False for incompatible units or objects that cannot be
        converted.
        This compares the complete quantity rather than returning an
        elementwise mask.
        """
        try:
            this, other = same_unit(self, other, self.__eq__)
        except Exception:
            # Incompatible units are different numbers.
            # Incompatible types are different
            return False

        if this.shape != other.shape:
            return False
        if np.any(this.nominal != other.nominal) or \
           np.any(this.uncertainty != other.uncertainty):
            return False
        return True

    def __ne__(self, other: object) -> bool:
        """Negate exact whole-quantity equality, including uncertainties and
        unit conversion.
        """
        return not self == other

    @require_qfloat
    def __gt__(self, other: _QuantityInput) -> bool | _npt.NDArray[np.bool_]:
        """Compare nominal values elementwise after converting to compatible
        units.
        """
        other = _t.cast(QFloat, other)
        this, other = same_unit(self, other, self.__gt__)
        return this.nominal > other.nominal

    @require_qfloat
    def __ge__(self, other: _QuantityInput) -> bool | _npt.NDArray[np.bool_]:
        """Test nominal values for greater-than-or-equal after unit conversion.
        """
        other = _t.cast(QFloat, other)
        this, other = same_unit(self, other, self.__ge__)
        return this.nominal >= other.nominal

    @require_qfloat
    def __lt__(self, other: _QuantityInput) -> bool | _npt.NDArray[np.bool_]:
        """Compare nominal values elementwise after converting to compatible
        units.
        """
        other = _t.cast(QFloat, other)
        this, other = same_unit(self, other, self.__lt__)
        return this.nominal < other.nominal

    @require_qfloat
    def __le__(self, other: _QuantityInput) -> bool | _npt.NDArray[np.bool_]:
        """Test nominal values for less-than-or-equal after unit conversion."""
        other = _t.cast(QFloat, other)
        this, other = same_unit(self, other, self.__le__)
        return this.nominal <= other.nominal

    def __lshift__(self, other: _UnitLike) -> QFloat:
        """Lshift operator used to convert units."""
        return self.to(other)

    def __ilshift__(self, other: _UnitLike) -> _t.Self:
        """Convert the nominal values and uncertainties to another unit in
        place.
        """
        res = self << other
        self._nominal, self._uncert, self._unit = res.nominal, res.uncertainty, res._unit
        return self

    @require_qfloat
    def __add__(self, other: _QuantityInput) -> QFloat:
        """Add quantities, converting compatible units and propagating
        independent errors.
        """
        other = _t.cast(QFloat, other)
        qf1, qf2 = same_unit(self, other, self.__add__)
        sum_n = qf1.nominal + qf2.nominal
        sum_s = propagate_2('add', sum_n, qf1.nominal, qf2.nominal, qf1.std_dev, qf2.std_dev)
        return QFloat(sum_n, sum_s, qf1.unit)

    @require_qfloat
    def __iadd__(self, other: _QuantityInput) -> _t.Self:
        """Add in place, converting units and updating nominal values and
        errors.
        """
        other = _t.cast(QFloat, other)
        res = self.__add__(other)
        self._nominal, self._uncert, self._unit = res.nominal, res.uncertainty, res._unit
        return self

    @require_qfloat
    def __radd__(self, other: _QuantityInput) -> QFloat:
        """Add the other operand to this quantity with compatible-unit
        conversion.
        """
        other = _t.cast(QFloat, other)
        return other.__add__(self)

    @require_qfloat
    def __sub__(self, other: _QuantityInput) -> QFloat:
        """Subtract quantities, converting compatible units and propagating
        independent errors.
        """
        other = _t.cast(QFloat, other)
        qf1, qf2 = same_unit(self, other, self.__sub__)
        sub_n = qf1.nominal - qf2.nominal
        sub_s = propagate_2('sub', sub_n, qf1.nominal, qf2.nominal, qf1.std_dev, qf2.std_dev)
        return QFloat(sub_n, sub_s, qf1.unit)

    @require_qfloat
    def __isub__(self, other: _QuantityInput) -> _t.Self:
        """Subtract in place, converting units and updating nominal values and
        errors.
        """
        other = _t.cast(QFloat, other)
        res = self.__sub__(other)
        self._nominal, self._uncert, self._unit = res.nominal, res.uncertainty, res._unit
        return self

    @require_qfloat
    def __rsub__(self, other: _QuantityInput) -> QFloat:
        """Subtract this quantity from the other operand with compatible-unit
        conversion.
        """
        other = _t.cast(QFloat, other)
        return other.__sub__(self)

    @require_qfloat
    def __mul__(self, other: _QuantityInput) -> QFloat:
        """Multiply quantities, combining units and propagating independent
        errors.
        """
        other = _t.cast(QFloat, other)
        unit = self.unit * other.unit
        qf1, qf2 = self, other
        mul_n = qf1.nominal * qf2.nominal
        mul_s = propagate_2('mul', mul_n, qf1.nominal, qf2.nominal, qf1.std_dev, qf2.std_dev)
        return QFloat(mul_n, mul_s, unit)

    @require_qfloat
    def __imul__(self, other: _QuantityInput) -> _t.Self:
        """Multiply in place, updating nominal values, uncertainties and unit.
        """
        other = _t.cast(QFloat, other)
        res = self.__mul__(other)
        self._nominal, self._uncert, self._unit = res.nominal, res.uncertainty, res._unit
        return self

    @require_qfloat
    def __rmul__(self, other: _QuantityInput) -> QFloat:
        """Multiply the other operand by this quantity, combining units and
        errors.
        """
        other = _t.cast(QFloat, other)
        return self.__mul__(other)

    @require_qfloat
    def __truediv__(self, other: _QuantityInput) -> QFloat:
        """Divide quantities, combining units and propagating independent
        errors.
        """
        other = _t.cast(QFloat, other)
        unit = self.unit / other.unit
        qf1, qf2 = self, other
        div_n = qf1.nominal / qf2.nominal
        div_s = propagate_2('truediv', div_n, qf1.nominal, qf2.nominal, qf1.std_dev, qf2.std_dev)
        return QFloat(div_n, div_s, unit)

    @require_qfloat
    def __itruediv__(self, other: _QuantityInput) -> _t.Self:
        """Divide in place, updating nominal values, uncertainties and unit."""
        other = _t.cast(QFloat, other)
        res = self.__truediv__(other)
        self._nominal, self._uncert, self._unit = res.nominal, res.uncertainty, res._unit
        return self

    @require_qfloat
    def __rtruediv__(self, other: _QuantityInput) -> QFloat:
        """Divide the other operand by this quantity, combining units and
        errors.
        """
        other = _t.cast(QFloat, other)
        return other.__truediv__(self)

    @require_qfloat
    def __floordiv__(self, other: _QuantityInput) -> QFloat:
        """Floor-divide after converting compatible units.

        Compatible operands give a dimensionless quotient. Incompatible
        operands retain the historical nominal quotient and ratio unit.
        """
        other = _t.cast(QFloat, other)
        unit = self.unit / other.unit
        qf1, qf2 = self, other
        if self.unit.is_equivalent(other.unit):
            qf2 = other.to(self.unit)
            unit = units.dimensionless_unscaled
        div_n = qf1.nominal // qf2.nominal
        div_s = propagate_2('floordiv', div_n, qf1.nominal, qf2.nominal, qf1.std_dev, qf2.std_dev)
        return QFloat(div_n, div_s, unit)

    @require_qfloat
    def __ifloordiv__(self, other: _QuantityInput) -> _t.Self:
        """Floor-divide in place, updating nominal values, uncertainties and
        unit.
        """
        other = _t.cast(QFloat, other)
        res = self.__floordiv__(other)
        self._nominal, self._uncert, self._unit = res.nominal, res.uncertainty, res._unit
        return self

    @require_qfloat
    def __rfloordiv__(self, other: _QuantityInput) -> QFloat:
        """Floor-divide the other operand by this quantity using raw nominal
        values.
        """
        other = _t.cast(QFloat, other)
        # As the argument always enter here as a qfloat...
        return other.__floordiv__(self)

    @require_qfloat
    def __mod__(self, other: _QuantityInput) -> QFloat:
        """Take a remainder in the first unit, converting compatible divisors.

        Incompatible units and bare numbers retain the historical numerical
        convention and operate directly on stored nominal values.
        """
        other = _t.cast(QFloat, other)
        qf1, qf2 = self, other
        if self.unit.is_equivalent(other.unit):
            qf2 = other.to(self.unit)
        mod_n = qf1.nominal % qf2.nominal
        mod_s = propagate_2('mod', mod_n, qf1.nominal, qf2.nominal, qf1.std_dev, qf2.std_dev)
        return QFloat(mod_n, mod_s, self.unit)

    @require_qfloat
    def __imod__(self, other: _QuantityInput) -> _t.Self:
        """Take the remainder in place, updating nominal values and
        uncertainties.
        """
        other = _t.cast(QFloat, other)
        res = self.__mod__(other)
        self._nominal, self._uncert, self._unit = res.nominal, res.uncertainty, res._unit
        return self

    @require_qfloat
    def __rmod__(self, other: _QuantityInput) -> QFloat:
        """Take the other operand modulo this quantity using raw nominal
        values.
        """
        other = _t.cast(QFloat, other)
        return other.__mod__(self)

    @require_qfloat
    def __pow__(self, other: _QuantityInput) -> QFloat:
        """Raise the quantity to a dimensionless scalar power and propagate
        uncertainty.

        The exponent may carry uncertainty, but must be scalar and
        dimensionless.
        The result unit is the input unit raised to the nominal exponent.
        """
        other = _t.cast(QFloat, other)
        # Important: different from normal arrays, QFloat cannot be raises
        # to an array due to inconsistencies in unit. Each element could
        # have it's own unit.
        other = other.to(units.dimensionless_unscaled)
        if other.shape != ():
            raise ValueError('Power operation size-1 require dimensionless'
                             ' exponent')
        qf1, qf2 = self, other
        pow_n = qf1.nominal**qf2.nominal
        pow_s = propagate_2('pow', pow_n, qf1.nominal, qf2.nominal, qf1.std_dev, qf2.std_dev)
        return QFloat(pow_n, pow_s, self.unit**float(other.nominal))

    @require_qfloat
    def __ipow__(self, other: _QuantityInput) -> _t.Self:
        """Apply exponentiation in place, replacing nominal values,
        uncertainties and unit.
        """
        other = _t.cast(QFloat, other)
        res = self.__pow__(other)
        self._nominal, self._uncert, self._unit = res.nominal, res.uncertainty, res._unit
        return self

    @require_qfloat
    def __rpow__(self, other: _QuantityInput) -> QFloat:
        """Raise the other operand to this dimensionless scalar exponent."""
        other = _t.cast(QFloat, other)
        return other.__pow__(self)

    def __neg__(self) -> QFloat:
        """Negate nominal values while preserving standard uncertainties and
        the unit.
        """
        return QFloat(-self.nominal, self.uncertainty, self.unit)

    def __pos__(self) -> QFloat:
        """Return a quantity with the same nominal values, uncertainties and
        unit.
        """
        return QFloat(self.nominal, self.uncertainty, self.unit)

    def __abs__(self) -> QFloat:
        """Take absolute nominal values while preserving uncertainties and the
        unit.
        """
        return QFloat(np.abs(self.nominal), self.uncertainty, self.unit)

    def __int__(self) -> int:
        """Convert the scalar nominal value to int, discarding its unit and
        uncertainty.
        """
        return int(self.nominal)

    def __float__(self) -> float:
        """Convert the scalar nominal value to float, discarding its unit and
        uncertainty.
        """
        return float(self.nominal)


# TODO:
# Array functions:
#             - copyto, broadcast, broadcast_to
#             - sum, prod, nanprod, nansum, cumprod, cumsum, nancumprod,
#             - nancumsum, diff, ediff1d, cross
#             - concatenate, stack, block, vstack, hstack, dstack, columnstack


@_implements_array_func(np.shape)
def _qfloat_shape(qf: QFloat) -> tuple[int, ...]:
    """Implement np.shape for qfloats."""
    return qf.shape


@_implements_array_func(np.size)
def _qfloat_size(qf: QFloat) -> int:
    """Return the total number of nominal elements for NumPy size dispatch."""
    return qf.size


@_implements_array_func(np.clip)
def _qfloat_clip(qf: QFloat, a_min: _npt.ArrayLike | None, a_max: _npt.ArrayLike | None, **kwargs: _t.Any) -> QFloat:
    """Clip nominal values while retaining the original uncertainties and unit.
    """

    # we mantain the original errors
    def bound(value: _QuantityInput | None) -> _NumberArray | None:
        """Convert unit-bearing bounds, leaving plain numbers in the input
        unit.
        """
        if value is None:
            return None
        if isinstance(value, (QFloat, Quantity)):
            return convert_to_qfloat(value).to(qf.unit).nominal
        return np.asarray(value)

    nominal = np.clip(qf.nominal, bound(a_min), bound(a_max), **kwargs)
    return QFloat(nominal, np.broadcast_to(qf.std_dev, np.shape(nominal)), qf.unit)


# Use a simple wrapper for general functions
def _array_func_simple_wrapper(numpy_func: _t.Callable[..., _t.Any]) -> None:
    """Wraps simple array functions.

    Notes
    -----
    - Functions elegible for these are that ones who applies for nominal and
      std_dev values and return a new QFloat with the applied values.
    - No conversion or special treatment is done in this wrapper.
    - Only for one array ate once.
    """

    def wrapper(qf: QFloat, *args: _t.Any, **kwargs: _t.Any) -> QFloat:
        """Apply the same array transformation to nominal values and
        uncertainties.
        """
        nominal = numpy_func(qf.nominal, *args, **kwargs)
        std = numpy_func(qf.uncertainty, *args, **kwargs)
        return QFloat(nominal, std, qf.unit)

    _implements_array_func(numpy_func)(wrapper)


_array_func_simple_wrapper(np.delete)
_array_func_simple_wrapper(np.expand_dims)
_array_func_simple_wrapper(np.flip)
_array_func_simple_wrapper(np.fliplr)
_array_func_simple_wrapper(np.flipud)
_array_func_simple_wrapper(np.moveaxis)
_array_func_simple_wrapper(np.ravel)
_array_func_simple_wrapper(np.repeat)
_array_func_simple_wrapper(np.reshape)
_array_func_simple_wrapper(np.resize)
_array_func_simple_wrapper(np.roll)
_array_func_simple_wrapper(np.rollaxis)
_array_func_simple_wrapper(np.rot90)
_array_func_simple_wrapper(np.squeeze)
_array_func_simple_wrapper(np.swapaxes)
_array_func_simple_wrapper(np.take)
_array_func_simple_wrapper(np.tile)
_array_func_simple_wrapper(np.transpose)


@_implements_array_func(np.round)
@_implements_array_func(np.around)
def _qfloat_round(qf: QFloat, decimals: int = 0) -> QFloat:
    """Implement np.round for qfloats."""
    nominal = np.round(qf.nominal, decimals)
    std = np.round(qf.uncertainty, decimals)
    return QFloat(nominal, std, qf.unit)


@_implements_array_func(np.append)
def _qfloat_append(qf: QFloat, values: _QuantityInput, axis: int | None = None) -> QFloat:
    """Implement np.append for qfloats."""
    # First, convert to the same unit.
    qf1, qf2 = same_unit(qf, values, func=np.append)
    nominal = np.append(np.asarray(qf1.nominal), np.asarray(qf2.nominal), axis=axis)
    std = np.append(np.asarray(qf1.uncertainty), np.asarray(qf2.uncertainty), axis=axis)
    return QFloat(nominal, std, qf1.unit)


@_implements_array_func(np.insert)
def _qfloat_insert(qf: QFloat, obj: int | slice | list[int] | _npt.NDArray, values: _QuantityInput,
                   axis: int | None = None) -> QFloat:
    """Implement np.insert for qfloats."""
    # Same unit needed too
    qf1, qf2 = same_unit(qf, values, func=np.insert)
    nominal = np.insert(np.asarray(qf1.nominal), obj, qf2.nominal, axis=axis)
    std = np.insert(np.asarray(qf1.uncertainty), obj, qf2.uncertainty, axis=axis)
    return QFloat(nominal, std, qf1.unit)


@_implements_array_func(np.sum)
def _qfloat_sum(qf: QFloat, axis: _Axis = None, **kwargs: _t.Any) -> QFloat:
    """Implement np.sum for qfloats."""
    if kwargs.get('out') is not None:
        raise NotImplementedError('QFloat reductions do not support out.')
    nominal = np.sum(qf.nominal, axis=axis, **kwargs)
    error_kwargs = {key: value for key, value in kwargs.items() if key != 'initial'}
    std = np.sqrt(np.sum(np.square(qf.uncertainty), axis=axis, **error_kwargs))
    return QFloat(nominal, std, qf.unit)


def _qfloat_average(qf: QFloat, statistic: _t.Callable[..., _t.Any], axis: _Axis, skip_nan: bool,
                    **kwargs: _t.Any) -> QFloat:
    """Retain the scatter/sqrt(N) estimator with the actual selected count."""
    if kwargs.get('out') is not None:
        raise NotImplementedError('QFloat reductions do not support out.')
    nominal = statistic(qf.nominal, axis=axis, **kwargs)
    std_kwargs: dict[str, _t.Any] = {'axis': axis, 'keepdims': kwargs.get('keepdims', False)}
    std_kwargs.update((key, kwargs[key]) for key in ('dtype', 'where') if key in kwargs)
    std_func = np.nanstd if skip_nan else np.std
    std = std_func(qf.nominal, **std_kwargs)
    if skip_nan or 'where' in kwargs:
        valid = ~np.isnan(qf.nominal) if skip_nan else np.ones(qf.shape, dtype=bool)
        valid &= kwargs.get('where', True)
        count = np.count_nonzero(valid, axis=axis, keepdims=std_kwargs['keepdims'])
    else:
        axes = range(len(qf.shape)) if axis is None else np.atleast_1d(axis)
        count = np.prod([qf.shape[i] for i in axes], dtype=np.intp)
    with np.errstate(divide='ignore', invalid='ignore'):
        std = std / np.sqrt(count)
    return QFloat(nominal, std, qf.unit)


@_implements_array_func(np.mean)
def _qfloat_mean(qf: QFloat, axis: _Axis = None, **kwargs: _t.Any) -> QFloat:
    """Compute the mean with scatter/sqrt(N) uncertainty."""
    return _qfloat_average(qf, np.mean, axis, False, **kwargs)


@_implements_array_func(np.nanmean)
def _qfloat_nanmean(qf: QFloat, axis: _Axis = None, **kwargs: _t.Any) -> QFloat:
    """Compute a NaN-ignoring mean with the count of non-NaN samples."""
    return _qfloat_average(qf, np.nanmean, axis, True, **kwargs)


@_implements_array_func(np.median)
def _qfloat_median(qf: QFloat, axis: _Axis = None, **kwargs: _t.Any) -> QFloat:
    """Compute a median retaining the established scatter/sqrt(N) estimator."""
    return _qfloat_average(qf, np.median, axis, False, **kwargs)


@_implements_array_func(np.nanmedian)
def _qfloat_nanmedian(qf: QFloat, axis: _Axis = None, **kwargs: _t.Any) -> QFloat:
    """Compute a NaN-ignoring median with the actual valid sample count."""
    return _qfloat_average(qf, np.nanmedian, axis, True, **kwargs)


@_implements_array_func(np.std)
def _qfloat_std(qf: QFloat, axis: _Axis = None, **kwargs: _t.Any) -> _NumberArray:
    """Compute nominal standard deviation, forwarding ddof and keepdims."""
    return np.std(qf.nominal, axis=axis, **kwargs)


@_implements_array_func(np.nanstd)
def _qfloat_nanstd(qf: QFloat, axis: _Axis = None, **kwargs: _t.Any) -> _NumberArray:
    """Compute NaN-ignoring nominal standard deviation."""
    return np.nanstd(qf.nominal, axis=axis, **kwargs)


@_implements_array_func(np.var)
def _qfloat_var(qf: QFloat, axis: _Axis = None, **kwargs: _t.Any) -> _NumberArray:
    """Compute nominal variance, forwarding ddof and keepdims."""
    return np.var(qf.nominal, axis=axis, **kwargs)


@_implements_array_func(np.nanvar)
def _qfloat_nanvar(qf: QFloat, axis: _Axis = None, **kwargs: _t.Any) -> _NumberArray:
    """Compute NaN-ignoring nominal variance."""
    return np.nanvar(qf.nominal, axis=axis, **kwargs)


def _implements_ufunc_on_nominal(func: np.ufunc) -> None:
    """Wraps ufuncs only on the nominal value and don't return QFloat."""

    def wrapper(qf: QFloat, *args: _t.Any, **kwargs: _t.Any) -> _NumberArray:
        """Apply the ufunc to nominal values and return its ordinary NumPy
        result.
        """
        return func(qf.nominal, *args, **kwargs)

    _implements_ufunc(func)(wrapper)


_implements_ufunc_on_nominal(np.isnan)
_implements_ufunc_on_nominal(np.isinf)
_implements_ufunc_on_nominal(np.isfinite)

_implements_ufunc_on_nominal(np.signbit)
_implements_ufunc_on_nominal(np.sign)


def _array_func_on_nominal(func: _t.Callable[..., _t.Any]) -> None:
    """Register a nominal-only NumPy array function."""

    def wrapper(qf: QFloat, *args: _t.Any, **kwargs: _t.Any) -> _t.Any:
        """Return NumPy's result for the nominal array."""
        return func(qf.nominal, *args, **kwargs)

    _implements_array_func(func)(wrapper)


for _function in (np.isneginf, np.isposinf, np.isreal, np.iscomplex):
    _array_func_on_nominal(_function)


def _qfloat_exp_log(qf: QFloat, func: np.ufunc) -> QFloat:
    """General implementation for exp and log functions."""
    if not qf.unit.is_equivalent(units.dimensionless_unscaled):
        raise UnitsError(f'{func.__name__} is only defined for dimensionless quantities.')
    qf = qf.to(units.dimensionless_unscaled)
    val = func(qf.nominal)
    std = propagate_1(func.__name__, val, qf.nominal, qf.uncertainty)
    return QFloat(val, std, units.dimensionless_unscaled)


_implements_ufunc(np.exp)(partial(_qfloat_exp_log, func=np.exp))
_implements_ufunc(np.exp2)(partial(_qfloat_exp_log, func=np.exp2))
_implements_ufunc(np.expm1)(partial(_qfloat_exp_log, func=np.expm1))
_implements_ufunc(np.log)(partial(_qfloat_exp_log, func=np.log))
_implements_ufunc(np.log2)(partial(_qfloat_exp_log, func=np.log2))
_implements_ufunc(np.log10)(partial(_qfloat_exp_log, func=np.log10))
_implements_ufunc(np.log1p)(partial(_qfloat_exp_log, func=np.log1p))


def _qfloat_floor_wrapper(qf: QFloat, func: np.ufunc) -> QFloat:
    """General implementation for floor, ceil and trunc."""
    return QFloat(func(qf.nominal), np.round(qf.uncertainty, 0), qf.unit)


_implements_ufunc(np.floor)(partial(_qfloat_floor_wrapper, func=np.floor))
_implements_ufunc(np.ceil)(partial(_qfloat_floor_wrapper, func=np.ceil))
_implements_ufunc(np.trunc)(partial(_qfloat_floor_wrapper, func=np.trunc))


@_implements_ufunc(np.radians)
@_implements_ufunc(np.deg2rad)
def _qfloat_radians(qf: QFloat, *args: _t.Any, **kwargs: _t.Any) -> QFloat:
    """Convert any qfloat angle to radian."""
    return qf.to(units.radian)


@_implements_ufunc(np.degrees)
@_implements_ufunc(np.rad2deg)
def _qfloat_degrees(qf: QFloat, *args: _t.Any, **kwargs: _t.Any) -> QFloat:
    """Convert angular nominal values and uncertainties to degrees."""
    return qf.to(units.degree)


def _trigonometric_simple_wrapper(numpy_ufunc: np.ufunc) -> None:
    """Register an angular ufunc with derivative-based uncertainty propagation.
    """

    def trig_wrapper(qf: QFloat, *args: _t.Any, **kwargs: _t.Any) -> QFloat:
        """Evaluate an angle in radians and return dimensionless values with
        errors.
        """
        # check if qf is angle
        qf = qf.to(units.radian)

        nominal = numpy_ufunc(qf.nominal)
        std = propagate_1(numpy_ufunc.__name__, nominal, qf.nominal, qf.std_dev)
        return QFloat(nominal, std, units.dimensionless_unscaled)

    _implements_ufunc(numpy_ufunc)(trig_wrapper)


def _inverse_trigonometric_simple_wrapper(numpy_ufunc: np.ufunc) -> None:
    """Register an inverse angular ufunc for dimensionless inputs."""

    def inv_wrapper(qf: QFloat, *args: _t.Any, **kwargs: _t.Any) -> QFloat:
        """Evaluate a dimensionless input and return radians with propagated
        errors.
        """
        qf = qf.to(units.dimensionless_unscaled)

        nominal = numpy_ufunc(qf.nominal)
        std = propagate_1(numpy_ufunc.__name__, nominal, qf.nominal, qf.std_dev)

        return QFloat(nominal, std, units.radian)

    _implements_ufunc(numpy_ufunc)(inv_wrapper)


_trigonometric_simple_wrapper(np.sin)
_trigonometric_simple_wrapper(np.cos)
_trigonometric_simple_wrapper(np.tan)
_implements_ufunc(np.sinh)(partial(_qfloat_exp_log, func=np.sinh))
_implements_ufunc(np.cosh)(partial(_qfloat_exp_log, func=np.cosh))
_implements_ufunc(np.tanh)(partial(_qfloat_exp_log, func=np.tanh))
_inverse_trigonometric_simple_wrapper(np.arcsin)
_inverse_trigonometric_simple_wrapper(np.arccos)
_inverse_trigonometric_simple_wrapper(np.arctan)
_implements_ufunc(np.arcsinh)(partial(_qfloat_exp_log, func=np.arcsinh))
_implements_ufunc(np.arccosh)(partial(_qfloat_exp_log, func=np.arccosh))
_implements_ufunc(np.arctanh)(partial(_qfloat_exp_log, func=np.arctanh))


@_implements_ufunc(np.arctan2)
def _qfloat_arctan2(qf1: QFloat, qf2: QFloat) -> QFloat:
    """Compute the arctangent of qf1/qf2."""
    # The 2 values must be in the same unit.
    qf2 = qf2.to(qf1.unit)
    nominal = np.arctan2(qf1.nominal, qf2.nominal)
    std = propagate_2('arctan2', nominal, qf1.nominal, qf2.nominal, qf1.std_dev, qf2.std_dev)
    return QFloat(nominal, std, units.radian)


_ufunc_translate = {
    'add': QFloat.__add__,
    'absolute': QFloat.__abs__,
    'divide': QFloat.__truediv__,
    'float_power': QFloat.__pow__,
    'floor_divide': QFloat.__floordiv__,
    'multiply': QFloat.__mul__,
    'negative': QFloat.__neg__,
    'positive': QFloat.__pos__,
    'power': QFloat.__pow__,
    'mod': QFloat.__mod__,
    'remainder': QFloat.__mod__,
    'subtract': QFloat.__sub__,
    'true_divide': QFloat.__truediv__,
    'divmod': lambda x, y: (QFloat.__floordiv__(x, y), QFloat.__mod__(x, y)),
}


def _general_ufunc_wrapper(numpy_ufunc: np.ufunc) -> None:
    """Implement ufuncs for general math operations.

    Notes
    -----
    - These functions will not operate with kwarg.
    - These functions will just wrap QFloat math methods.
    """
    ufunc_name = numpy_ufunc.__name__
    true_func = _ufunc_translate[ufunc_name]

    def ufunc_wrapper(*inputs: QFloat) -> QFloat | tuple[QFloat, QFloat]:
        """Dispatch converted operands to the corresponding QFloat arithmetic
        method.
        """
        return true_func(*inputs)

    _implements_ufunc(numpy_ufunc)(ufunc_wrapper)


_general_ufunc_wrapper(np.add)
_general_ufunc_wrapper(np.absolute)
_general_ufunc_wrapper(np.divide)
_general_ufunc_wrapper(np.divmod)
_general_ufunc_wrapper(np.float_power)
_general_ufunc_wrapper(np.floor_divide)
_general_ufunc_wrapper(np.mod)
_general_ufunc_wrapper(np.multiply)
_general_ufunc_wrapper(np.negative)
_general_ufunc_wrapper(np.positive)
_general_ufunc_wrapper(np.power)
_general_ufunc_wrapper(np.remainder)
_general_ufunc_wrapper(np.subtract)
_general_ufunc_wrapper(np.true_divide)


@_implements_ufunc(np.copysign)
def _qfloat_copysign(qf1: QFloat, qf2: QFloat) -> QFloat:
    """Return the first argument with the sign of the second argument."""
    nominal = np.copysign(qf1.nominal, qf2.nominal)
    std = propagate_2('copysign', nominal, qf1.nominal, qf2.nominal, qf1.std_dev, qf2.std_dev)
    return QFloat(nominal, std, qf1.unit)


@_implements_ufunc(np.square)
def _qfloat_square(qf: QFloat) -> QFloat:
    """Square a single measurement, propagating its derivative 2*x."""
    return QFloat(np.square(qf.nominal), 2 * np.abs(qf.nominal) * qf.uncertainty, qf.unit**2)


@_implements_ufunc(np.sqrt)
def _qfloat_sqrt(qf: QFloat) -> QFloat:
    """Take the square root through QFloat exponentiation and error
    propagation.
    """
    return qf**0.5


@_implements_ufunc(np.hypot)
def _qfloat_hypot(qf1: QFloat, qf2: QFloat) -> QFloat:
    """Compute a hypotenuse in the first operand unit with independent-error
    propagation.
    """
    qf2 = qf2.to(qf1.unit)
    nominal = np.hypot(qf1.nominal, qf2.nominal)
    std = propagate_2('hypot', nominal, qf1.nominal, qf2.nominal, qf1.std_dev, qf2.std_dev)
    return QFloat(nominal, std, qf1.unit)
