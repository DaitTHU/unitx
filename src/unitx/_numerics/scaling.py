"""Apply exact factors at scalar and array numerical boundaries."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from fractions import Fraction
from typing import Any, cast

from ..factor import Factor, one
from . import Magnitude, Scalar, is_numpy_object


def scale_value(value: Magnitude, factor: Factor) -> Magnitude:
    """Apply a unit ratio in the magnitude's numerical domain."""
    if is_numpy_object(value):
        from .numpy_operands import scale_magnitude

        return cast(Magnitude, scale_magnitude(value, factor))
    value = cast(Scalar, value)
    if factor == one:
        return value
    if isinstance(value, Decimal):
        if not value.is_finite() or value.is_zero():
            return value * 1
        rational, irrational = factor.decompose()
        if irrational != one:
            rational *= Fraction(Decimal(str(irrational.value)))
        # A logarithmic ratio may carry a huge exponent. Keep enough powers
        # of ten in the fraction to preserve the preferred exponent and Rounded
        # flag: below one or above the working precision, further shifts only
        # move the decimal point. Bit lengths bound decimal digit counts.
        sign, digits, exponent = value.as_tuple()
        assert isinstance(exponent, int)
        lower = -len(digits) - rational.numerator.bit_length()
        upper = getcontext().prec + rational.denominator.bit_length()
        bounded = min(max(exponent, lower), upper)
        if bounded != exponent:
            value = Decimal((sign, digits, bounded))
        scaled = Fraction(value) * rational
        # Round the final value once, avoiding intermediate Decimal range loss.
        numerator = Decimal(scaled.numerator)
        if bounded != exponent:
            sign, digits, _ = numerator.as_tuple()
            numerator = Decimal((sign, digits, exponent - bounded))
        return numerator / Decimal(scaled.denominator)
    if type(value) is complex and not (math.isfinite(value.real) and math.isfinite(value.imag)):
        # A positive real unit scale preserves the other component of a NaN or infinity.
        multiplier = factor.value
        return complex(value.real * multiplier, value.imag * multiplier)
    return cast(Scalar, value * cast(Scalar, factor.value))


def _coordinate_scalar(value: object, name: str) -> Fraction:
    """Validate a finite real defining value and preserve its exact stored value."""
    if (
        is_numpy_object(value)
        or isinstance(value, bool)
        or not isinstance(value, (int, float, Fraction, Decimal))
    ):
        error_message = f'{name} must have a real Python scalar magnitude.'
        raise TypeError(error_message)
    if not _finite(value):
        error_message = f'{name} must be finite.'
        raise ValueError(error_message)
    return Fraction(value)


def affine_value(value: Any, a: Any, b: Any) -> Any:
    if a == 1 and b == 0:
        return value
    if is_numpy_object(value):
        from .numpy_operands import affine_magnitude

        return affine_magnitude(value, a, b)
    if isinstance(value, Decimal):
        if not value.is_finite():
            return value * 1
        result = Fraction(value) * Fraction(a) + Fraction(b)
        return Decimal(result.numerator) / Decimal(result.denominator)
    return value * a + b


def _finite(value: Any) -> bool:
    if isinstance(value, Decimal):
        return value.is_finite()
    if isinstance(value, (int, Fraction)):
        return True
    return math.isfinite(value)
