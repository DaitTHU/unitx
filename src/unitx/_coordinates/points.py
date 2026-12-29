"""Numerical point operand alignment, comparison and tolerance helpers."""

from __future__ import annotations

import math
import operator
from decimal import Decimal
from fractions import Fraction
from typing import Any, cast

from .._numerics import Fractionable, is_numpy_object
from .._numerics.scaling import _finite
from .._numerics.scaling import affine_value as _affine
from .._operands import _Point
from ..affineunit import AffineUnit
from ..dimension import DIMENSIONLESS
from ..exceptions import DimensionError, UnitOperationError
from ..factor import one
from ..logunit import LogUnit
from ..quantity import Quantity
from ..unit import Unit
from .resolve import _Coordinate
from .resolve import convert_point as convert


def _addition_parts(
    left: Any, right: Any, *, subtract: bool
) -> tuple[Any, Any, Unit | _Coordinate]:

    if not isinstance(left, _Point):
        if not subtract and isinstance(left, Quantity) and isinstance(right, _Point):
            b, a, unit = _addition_parts(right, left, subtract=False)
            return a, b, unit
        error_message = 'A difference cannot subtract an affine point.'
        raise UnitOperationError(error_message)
    if isinstance(right, _Point):
        if not subtract:
            error_message = (
                'Two affine points cannot be added. '
                'Subtract points to obtain a difference, or add a difference '
                '(value * unit) to a point (value @ coordinate).'
            )
            raise UnitOperationError(error_message)
        if not left.unit._compatible_with(right.unit):
            error_message = 'Point subtraction requires the same coordinate convention.'
            raise DimensionError(error_message)
        raw = (
            Decimal(right.value)
            if isinstance(left.value, Decimal) and isinstance(right.value, int)
            else right.value
        )
        return left.value, convert(raw, right.unit, left.unit), left.unit.delta_unit
    if not isinstance(right, Quantity):
        error_message = 'Point arithmetic requires an explicit Quantity difference.'
        raise UnitOperationError(error_message)
    delta = convert(right.value, right.unit, left.unit.delta_unit)
    if isinstance(left.value, Decimal) and isinstance(delta, (int, Fraction)):
        delta = _affine(Decimal(0), 1, delta)
    return left.value, delta, left.unit


def _add_sub(left: Any, right: Any, *, subtract: bool) -> tuple[Any, Unit | _Coordinate]:
    if isinstance(right, (Quantity, _Point)) and (
        is_numpy_object(left.value) or is_numpy_object(right.value)
    ):
        from .._numerics.numpy import apply_ufunc

        result = apply_ufunc('subtract' if subtract else 'add', left, right)
        return result.value, result.unit
    a, b, unit = _addition_parts(left, right, subtract=subtract)
    # Avoid rounding the aligned coordinate before cancellation in a Decimal difference.
    if (
        isinstance(a, Decimal)
        and _finite(a)
        and isinstance(right.value, (Decimal, int))
        and _finite(right.value)
    ):
        target = left.unit if isinstance(right, _Point) else left.unit.delta_unit
        exact = (operator.sub if subtract else operator.add)(
            Fraction(a), convert(Fraction(right.value), right.unit, target)
        )
        value = (
            Decimal(exact.numerator) / Decimal(exact.denominator)
            if isinstance(exact, Fraction)
            else Decimal(str(exact))
        )
    else:
        value = (operator.sub if subtract else operator.add)(a, b)
    return value, unit


def _comparison_values(left: Any, right: Any) -> tuple[Any, Any, Unit]:
    """Align compatible points to one numerical coordinate in either operand order."""
    from .._numerics.numpy_operands import _numeric_value, wide_affine_magnitude

    u, v = left.unit, right.unit
    a, b = _numeric_value(left.value), _numeric_value(right.value)
    if u._mapping == v._mapping:
        return a, b, u.delta_unit
    ratio = u.delta_unit.factor / v.delta_unit.factor
    log = isinstance(u, LogUnit)
    p, q = (u.reference, v.reference) if log else (u.origin, v.origin)
    if ratio != one and ratio.is_rational():
        # Compare in the coarser step. Shared factors cancel even outside float range.
        common = u if ratio.value > 1 else v
    elif ratio == one and (p.unit.factor / q.unit.factor).is_rational():
        if p == q:
            if not log or u.at == v.at:
                return a, b, u.delta_unit
            common = u if u.at < v.at else v
        else:
            common = u if p < q else v
    else:
        # The geometric-mean scale cancels shared factors even for two symbolic steps.
        step = u.delta_unit / ratio ** Fraction(1, 2)
        anchor = p if p == q else Quantity(1 if log else 0, p.unit / p.unit.factor)
        common = (
            LogUnit(anchor, delta_unit=step, kind=u.kind)
            if log
            else AffineUnit(anchor, delta_unit=step)
        )

    def aligned(value: Any, source: _Coordinate) -> Any:
        if source is common:
            return value
        terms = source._mapping._conversion_terms(cast(Any, common._mapping))
        return wide_affine_magnitude(value, *terms)

    return aligned(a, u), aligned(b, v), common.delta_unit


def _compare(left: Any, right: Any, op: Any) -> Any:
    equal = op in (operator.eq, operator.ne)
    mismatch = not isinstance(right, _Point) or not left.unit._compatible_with(right.unit)
    if mismatch:
        if equal:
            raw = getattr(right, 'value', right)
            if is_numpy_object(left.value) or is_numpy_object(raw):
                from .._numerics.numpy import comparison_constant

                return comparison_constant(left.value, raw, op is operator.ne)
            return op is operator.ne
        error_message = 'Point comparison requires compatible coordinate readings.'
        raise DimensionError(error_message)
    if is_numpy_object(left.value) or is_numpy_object(right.value):
        a, b, _ = _comparison_values(left, right)
        return op(a, b)
    return left.unit._mapping._compare_values(left.value, right.value, right.unit._mapping, op)


def _isclose(left: Any, right: Any, rel_tol: Any, abs_tol: Any, *, equal_nan: bool = False) -> Any:

    if not isinstance(left, _Point) or not isinstance(right, _Point):
        error_message = 'Point isclose requires two coordinate readings.'
        raise TypeError(error_message)
    unit = left.unit
    if not left.unit._compatible_with(right.unit):
        error_message = 'Point comparison requires compatible coordinates.'
        raise DimensionError(error_message)
    if isinstance(rel_tol, Quantity):
        if rel_tol.dimension != DIMENSIONLESS:
            error_message = 'Relative tolerance must be dimensionless.'
            raise DimensionError(error_message)
        # All unit scales are positive. Test for zero before a conversion
        # could underflow or overflow the original magnitude.
        rel_tol = rel_tol.value
    if is_numpy_object(rel_tol):
        from .._numerics.numpy import zero_tolerance

        zero_tolerance(rel_tol)
    elif not isinstance(rel_tol, (int, float, Fraction, Decimal)):
        error_message = 'Relative tolerance must be real.'
        raise TypeError(error_message)
    elif rel_tol != 0:
        error_message = (
            'Point isclose requires rel_tol=0; use a difference abs_tol '
            'or convert to physical units.'
        )
        raise ValueError(error_message)
    if isinstance(abs_tol, Quantity):
        if abs_tol.dimension != unit.delta_unit.dimension:
            error_message = 'Absolute tolerance must match the dimension of the point difference.'
            raise DimensionError(error_message)
        tolerance = abs_tol.value
    elif is_numpy_object(abs_tol):
        from .._numerics.numpy import zero_tolerance

        zero_tolerance(abs_tol)
        tolerance = abs_tol
    elif isinstance(abs_tol, Fractionable) and abs_tol == 0:
        tolerance = 0
    else:
        error_message = 'Absolute tolerance must be a Quantity difference or real zero.'
        raise TypeError(error_message)
    if not is_numpy_object(tolerance) and not isinstance(tolerance, Fractionable):
        error_message = 'Absolute tolerance must be real.'
        raise TypeError(error_message)
    a, b = left.value, right.value
    if any(is_numpy_object(x) for x in (a, b, tolerance, rel_tol)):
        from .._numerics.numpy import _convert_tolerance, affine_close_magnitude
        from .._numerics.numpy_operands import _numeric_value

        a, b, step = _comparison_values(left, right)
        if isinstance(abs_tol, Quantity):
            tolerance = _convert_tolerance(abs_tol, step, 'abs_tol')
        return affine_close_magnitude(a, b, _numeric_value(tolerance), rel_tol, equal_nan=equal_nan)
    if not _finite(tolerance) or tolerance < 0:
        error_message = 'Absolute tolerance must be finite and nonnegative.'
        raise ValueError(error_message)
    finite_a, finite_b = _finite(a), _finite(b)
    if not finite_a or not finite_b:
        return a == b or (
            equal_nan and not (finite_a or finite_b) and math.isnan(a) and math.isnan(b)
        )
    if tolerance == 0:
        return _compare(left, right, operator.eq)
    # Express both readings as differences from the right-hand coordinate origin.
    origin = convert(0, right.unit, unit)
    left_delta = Quantity(Fraction(a) - Fraction(origin), unit.delta_unit)
    right_delta = Quantity(b, right.unit.delta_unit)
    return left_delta.isclose(right_delta, rel_tol=0, abs_tol=abs_tol)
