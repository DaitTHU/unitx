"""Optional NumPy operand/index validation, conversion and unit alignment.

Shared by operation adapters without importing their dispatch or write handlers.
Magnitude validation remains at each public boundary; array storage can change.
"""

import operator
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np

from .._coordinates.resolve import _Coordinate
from .._coordinates.resolve import convert_point as convert
from .._operands import _Point
from ..affinequantity import AffineQuantity
from ..exceptions import DimensionError, UnitOperationError
from ..factor import Factor, one
from ..quantity import Quantity
from ..unit import Unit
from .conversion import compatible

_UNITLESS = Unit()


def _wrap(value: Any, unit: Unit | _Coordinate) -> Any:
    return unit.__rmatmul__(value) if isinstance(unit, _Coordinate) else Quantity(value, unit)


def _is_numpy_magnitude(value: Any) -> bool:
    return (
        type(value) is np.ndarray
        or isinstance(value, np.number)
        and type(value).__module__ == 'numpy'
    ) and value.dtype.kind in 'iufc'


def validate_magnitude(value: Any) -> None:
    if not _is_numpy_magnitude(value):
        error_message = 'Only plain numeric ndarrays and NumPy numeric scalars are supported.'
        raise TypeError(error_message)


def astype_magnitude(value: Any, dtype: Any) -> Any:
    _validate_dtype(dtype)
    return value.astype(dtype)


def _is_supported_operand(value: Any) -> bool:
    if isinstance(value, (Quantity, _Point)):
        value = value.value
    return type(value) in (int, float, complex, Decimal, Fraction) or _is_numpy_magnitude(value)


def _numeric_value(value: Any) -> Any:
    # NumPy has no native Decimal/Fraction dtype. Enter its floating domain at
    # this boundary, leaving scalar Quantity arithmetic and constants intact.
    return float(value) if isinstance(value, (Decimal, Fraction)) else value


def scale_magnitude(value: Any, factor: Factor, *, where: Any = True) -> Any:
    if not _is_supported_operand(value):
        error_message = 'NumPy operations require numeric arrays or supported numeric scalars.'
        raise TypeError(error_message)
    value = _numeric_value(value)
    if factor == one:
        return value
    multiplier = factor.value
    if isinstance(multiplier, Fraction):
        multiplier = float(multiplier)
    # Do not pass a Fraction to NumPy (it would create object dtype).
    if isinstance(value, (complex, np.complexfloating)) or (
        isinstance(value, np.ndarray) and value.dtype.kind == 'c'
    ):
        # A real scale acts independently on both components. Complex
        # multiplication would introduce spurious 0 * inf cross-terms.
        array: np.ndarray[Any, np.dtype[np.complexfloating[Any, Any]]] = np.asarray(value)
        shape = None if where is True else np.broadcast_shapes(array.shape, np.shape(where))
        result = np.empty_like(array, dtype=array.dtype.newbyteorder('='), shape=shape)
        mask = where if where is True else np.asarray(where)[..., None]
        np.multiply(
            array[..., None].view(array.real.dtype),
            multiplier,
            out=result[..., None].view(result.real.dtype),
            where=mask,
        )
        return result[()] if result.ndim == 0 else result
    return np.multiply(value, multiplier, where=where, out=None)


def _operand_parts(value: Any) -> tuple[Any, Unit | _Coordinate]:
    if isinstance(value, (Quantity, _Point)):
        return _numeric_value(value.value), value.unit
    if isinstance(value, (Unit, _Coordinate)):
        return 1, value
    return _numeric_value(value), _UNITLESS


def _raw_linear_parts(value: Any) -> tuple[Any, Unit]:
    if isinstance(value, Quantity):
        return value.value, value.unit
    if isinstance(value, Unit):
        return 1, value
    if isinstance(value, (_Point, _Coordinate)):
        error_message = 'This operation requires linear quantities or differences.'
        raise UnitOperationError(error_message)
    return value, _UNITLESS


def _linear_parts(value: Any) -> tuple[Any, Unit]:
    raw, unit = _raw_linear_parts(value)
    return _numeric_value(raw), unit


def _integration_coordinates(value: Any) -> tuple[Any, Unit]:
    """Use affine readings and their difference unit, without applying the origin."""
    if isinstance(value, AffineQuantity):
        readings = _numeric_value(value.value)
        if np.ndim(readings) == 0:
            error_message = 'Integration requires an array of affine coordinates.'
            raise TypeError(error_message)
        return readings, value.unit.delta_unit
    return _linear_parts(value)


def _comparison_factors(left: Factor, right: Factor) -> tuple[Factor, Factor]:
    """Keep coherent rounding unless a positive multiplier cannot enter float."""
    try:
        if float(left) and float(right):
            return left, right
    except OverflowError:
        pass
    # A rational ratio selects the coarser input unit after cancellation.
    ratio = left / right
    if ratio.is_rational():
        return (ratio, one) if ratio.value < 1 else (one, one / ratio)
    # The geometric mean is a symmetric reference for symbolic scales.
    # Evaluate its relative multipliers without forming either full scale.
    root = ratio ** Fraction(1, 2)
    return root, one / root


def _linear_comparison_values(
    left: Any, right: Any, *, where: Any = True
) -> tuple[Any, Any] | None:
    """Use the same numeric comparison domain in both operand orders."""
    a, u = _linear_parts(left)
    b, v = _linear_parts(right)
    if not compatible(u, v):
        return None
    if u.factor == v.factor:
        return a, b
    left_factor, right_factor = _comparison_factors(u.factor, v.factor)

    def scaled(value: Any, factor: Factor) -> Any:
        if (
            factor != one
            and factor.is_integer()
            and (type(value) is int or _is_numpy_magnitude(value) and value.dtype.kind in 'iu')
        ):
            # Use the same range-checked integer arithmetic as for translated points.
            return wide_affine_magnitude(value, factor.value, 0)
        return scale_magnitude(value, factor, where=where)

    return scaled(a, left_factor), scaled(b, right_factor)


def _align_operands(
    left: Any, right: Any, *, where: Any = True, operation: str = 'align'
) -> tuple[Any, Any, Unit]:
    """Align compatible linear operands, evaluating scales only where selected."""
    a, u = _linear_parts(left)
    b, v = _linear_parts(right)
    if not compatible(u, v):
        error_message = (
            f'Cannot {operation} quantities with units {str(u)!r} ({u.dimension}) '
            f'and {str(v)!r} ({v.dimension}): incompatible dimensions or logarithmic degrees.'
        )
        raise DimensionError(error_message)
    # Addition retains the first Quantity's unit, even with a bare left input.
    target = u if isinstance(left, Quantity) else v
    return (
        scale_magnitude(a, u.factor / target.factor, where=where),
        scale_magnitude(b, v.factor / target.factor, where=where),
        target,
    )


def _selection_parts(
    left: Any, right: Any, *, where: Any = True
) -> tuple[Any, Any, Unit | _Coordinate]:
    """Align selection operands without crossing point/difference boundaries."""
    if not all(_is_supported_operand(x) for x in (left, right)):
        error_message = 'Selection requires numeric scalars, ndarrays, quantities or points.'
        raise TypeError(error_message)
    if isinstance(left, _Point) or isinstance(right, _Point):
        if not isinstance(left, _Point) or not isinstance(right, _Point):
            error_message = 'Selection cannot mix points and differences.'
            raise UnitOperationError(error_message)
        raw = _numeric_value(right.value)
        if where is not True:
            raw = np.where(where, raw, 0)
        return (
            _numeric_value(left.value),
            _numeric_value(convert(raw, right.unit, left.unit)),
            left.unit,
        )
    return _align_operands(left, right, where=where)


def _delta_unit(unit: Unit | _Coordinate) -> Unit:
    return unit.delta_unit if isinstance(unit, _Coordinate) else unit


def _validate_dtype(dtype: Any) -> None:
    if dtype is not None and np.dtype(dtype).kind not in 'iufc':
        error_message = 'Only numeric output dtypes are supported.'
        raise TypeError(error_message)


def _validate_where(mask: Any) -> None:
    if (
        type(mask) is not bool
        and not (type(mask) is np.ndarray and mask.dtype == np.dtype(bool))
        and type(mask) is not np.bool_
    ):
        error_message = 'where must be a unitless boolean mask.'
        raise TypeError(error_message)


def _boolean_condition(condition: Any) -> Any:
    if isinstance(condition, (Quantity, _Point)) or (
        isinstance(condition, np.ndarray) and type(condition) is not np.ndarray
    ):
        error_message = 'condition must be a bare boolean scalar, sequence or ndarray.'
        raise TypeError(error_message)
    if isinstance(condition, (list, tuple)) and not condition:
        return np.array([], dtype=bool)
    condition = np.asarray(condition)
    if condition.dtype.kind != 'b':
        error_message = 'condition must contain only bare booleans.'
        raise TypeError(error_message)
    return condition


def _snapshot_index(key: Any) -> Any:
    """Keep index arrays independent from storage modified by assignment."""
    if isinstance(key, np.ndarray):
        if type(key) is not np.ndarray or key.dtype.kind not in 'biu':
            error_message = 'Array indices must be plain boolean or integer ndarrays.'
            raise TypeError(error_message)
        return key.copy()
    if isinstance(key, (tuple, list)):
        return type(key)(_snapshot_index(item) for item in key)
    if isinstance(key, slice):
        return slice(
            *(
                None if item is None else operator.index(item)
                for item in (key.start, key.stop, key.step)
            )
        )
    if key is None or key is Ellipsis or isinstance(key, (bool, np.bool_)):
        return key
    return operator.index(key)


def affine_magnitude(value: Any, a: Any, b: Any) -> Any:
    """Apply a coordinate scale and offset in NumPy's numerical domain."""
    if np.iscomplexobj(value):
        error_message = 'Affine coordinates require real magnitudes.'
        raise TypeError(error_message)
    a = int(a) if isinstance(a, Fraction) and a.denominator == 1 else _numeric_value(a)
    b = int(b) if isinstance(b, Fraction) and b.denominator == 1 else _numeric_value(b)
    result = np.multiply(value, a) if a != 1 else value
    return np.add(result, b) if b != 0 else result


def wide_affine_magnitude(value: Any, scale: Any, offset: Any) -> Any:
    """Align without integer wraparound, using Python integers beyond 64 bits."""
    if scale == 1 and offset == 0:
        return _numeric_value(value)
    if not _is_numpy_magnitude(value):
        from .scaling import affine_value

        result = affine_value(value, scale, offset)
        if type(value) is int and isinstance(result, Fraction) and result.denominator == 1:
            return result.numerator
        return _numeric_value(result)
    if value.dtype.kind not in 'iu':
        return affine_magnitude(_numeric_value(value), scale, offset)
    raw = np.asarray(value)
    if not all(
        isinstance(term, (int, Fraction)) and term.denominator == 1 for term in (scale, offset)
    ):
        return affine_magnitude(raw.astype(np.float64), scale, offset)
    if not raw.size:
        return raw
    multiplier, shift = int(scale), int(offset)

    def integer_dtype(low: int, high: int) -> Any:
        low, high = low * multiplier + shift, high * multiplier + shift
        if -(1 << 63) <= low and high < 1 << 63:
            return np.int64
        if 0 <= low and high < 1 << 64:
            return np.uint64
        return None

    limits = np.iinfo(raw.dtype)
    dtype = integer_dtype(limits.min, limits.max)
    if dtype is None:
        dtype = integer_dtype(int(raw.min()), int(raw.max()))
    if dtype is None:
        # This temporary stays internal when even the actual extrema exceed fixed widths.
        return raw.astype(object) * multiplier + shift
    # The range check makes the final 64-bit representation exact. Unsigned
    # arithmetic also handles negative shifts and large cancelling intermediates.
    result = raw.astype(np.uint64, copy=False)
    if multiplier != 1:
        result = np.multiply(result, np.uint64(multiplier % (1 << 64)))
    if shift:
        result = np.add(result, np.uint64(shift % (1 << 64)))
    return result.view(dtype)


def logarithmic_exponent(value: Any, at: Fraction, scale: Factor) -> Any:
    """Subtract the defining reading before rounding an integer difference to float."""
    relative = wide_affine_magnitude(value, 1, -at)
    if value.dtype.kind in 'iu':
        relative = np.asarray(relative, dtype=np.float64)
    return scale_magnitude(relative, scale)
