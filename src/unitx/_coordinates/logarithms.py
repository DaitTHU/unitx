"""The two fixed logarithmic conventions; no unit or registry dependencies."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import MAX_EMAX, MIN_EMIN, Decimal, getcontext, localcontext
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal, cast

from .._numerics import is_numpy_object
from .._numerics.scaling import affine_value, scale_value
from ..dimension import _LOG_DIMENSION, DIMENSIONLESS
from ..exceptions import DimensionError
from ..factor import Factor, ln10, one, ten

if TYPE_CHECKING:
    from ..unit import Unit

type LogKind = Literal['power', 'amplitude']

_POWER_COEFFICIENT = ln10 / 2
_AMPLITUDE_COEFFICIENT = Factor(ln10)
_FLOAT_LOG_MIN = math.log10(sys.float_info.min)
_FLOAT_LOG_MAX = math.log10(sys.float_info.max)


def _ten_exponent(ratio: Fraction) -> int | None:
    numerator, denominator = ratio.numerator, ratio.denominator
    exponent = 0
    while numerator > 1 and numerator % 10 == 0:
        numerator //= 10
        exponent += 1
    while denominator > 1 and denominator % 10 == 0:
        denominator //= 10
        exponent -= 1
    return exponent if numerator == denominator == 1 else None


def _float_scale(scale: Factor) -> tuple[float | None, float]:
    """Return a normal multiplier when available, and its logarithm in any case."""
    try:
        multiplier = float(scale)
    except OverflowError:
        pass
    else:
        if multiplier >= sys.float_info.min:
            return multiplier, math.log10(multiplier)
    # The scale itself need not fit a float for its logarithm to be finite.
    return None, math.fsum(
        math.log10(base) * exponent for base, exponent in scale._monomial.components()
    )


def _log10_fraction(ratio: Fraction) -> float:
    """Evaluate a positive ratio without losing its range or its departure from one."""
    if ratio.denominator == 1:
        return math.log10(ratio.numerator)
    if Fraction(1, 2) <= ratio <= 2:
        return math.log1p(ratio - 1) / math.log(10)
    if sys.float_info.min <= ratio <= sys.float_info.max:
        return math.log10(ratio)
    return math.log10(ratio.numerator) - math.log10(ratio.denominator)


def _decimal_offset(scale: Factor) -> Decimal | None:
    """Use a log offset only if Decimal scaling cannot evaluate a symbolic residual."""
    if not scale.is_rational() and _float_scale(scale.decompose()[1])[0] is None:
        return Decimal(str(_float_scale(scale)[1]))
    return None


@contextmanager
def _wide_decimal_range() -> Iterator[None]:
    """Extend only the exponent range, preserving signals even when a trap fires."""
    outer = getcontext()
    with localcontext(Emax=MAX_EMAX, Emin=MIN_EMIN) as inner:
        try:
            yield
        finally:
            outer.flags.update(inner.flags)


def _log10(value: Any, scale: Factor) -> Any:
    """Take log10 of a physical ratio, checking its sign before any scaling."""
    if is_numpy_object(value):
        from .._numerics.numpy import logarithm_magnitude

        return logarithm_magnitude(value, *_float_scale(scale))
    if isinstance(value, Decimal) and value.is_nan():
        return value.log10()
    if value < 0:
        error_message = 'Logarithmic conversion requires nonnegative physical values.'
        raise ValueError(error_message)
    if isinstance(value, Decimal):
        if value.is_zero():
            return Decimal('-Infinity')
        if scale == one:
            return value.log10()
        if (offset := _decimal_offset(scale)) is not None:
            return value.log10() + offset
        # The intermediate ratio can exceed the context's exponent range even
        # when the logarithm fits. Keep its precision and round the log normally.
        with _wide_decimal_range():
            ratio = cast(Decimal, scale_value(value, scale))
        return ratio.log10()
    if value == 0:
        return -math.inf
    if isinstance(value, (int, Fraction)):
        rational, residual = scale.decompose()
        result = _log10_fraction(value * rational)
        return result if residual == one else result + _float_scale(residual)[1]
    multiplier, offset = _float_scale(scale)
    if multiplier is not None:
        scaled = value * multiplier
        if sys.float_info.min <= scaled <= sys.float_info.max:
            return math.log10(scaled)
    return math.log10(value) + offset


def _exp10(value: Any, scale: Factor) -> Any:
    """Evaluate the physical value including its reference in the requested unit."""
    if isinstance(value, complex):
        error_message = 'Logarithmic conversion requires real magnitudes.'
        raise TypeError(error_message)
    if is_numpy_object(value):
        from .._numerics.numpy import exponential_magnitude

        return exponential_magnitude(value, *_float_scale(scale))
    if isinstance(value, Decimal):
        if scale == one:
            return Decimal(10) ** value
        if (offset := _decimal_offset(scale)) is not None:
            return Decimal(10) ** (value + offset)
        with _wide_decimal_range():
            ratio = Decimal(10) ** value
        return scale_value(ratio, scale)
    if isinstance(value, (int, Fraction)) and Fraction(value).denominator == 1:
        n = int(value)
        if not scale.is_rational():
            return (ten**n * scale).value
        return scale_value(10**n if n >= 0 else Fraction(1, 10**-n), scale)
    if scale == one:
        return 10.0**value
    multiplier, shift = _float_scale(scale)
    if multiplier is not None and _FLOAT_LOG_MIN < value < _FLOAT_LOG_MAX:
        return 10.0**value * multiplier
    return 10.0 ** (value + shift)


@dataclass(frozen=True, slots=True)
class _LogConvention:
    """Own one convention's coefficient, numerical functions and reference shifts."""

    kind: LogKind

    @property
    def coefficient(self) -> Factor:
        return _POWER_COEFFICIENT if self.kind == 'power' else _AMPLITUDE_COEFFICIENT

    def to_ratio(
        self, value: Any, delta: Factor, scale: Factor = one, *, at: Fraction = Fraction(0)
    ) -> Any:
        step = delta / self.coefficient
        if is_numpy_object(value):
            from .._numerics.numpy_operands import logarithmic_exponent

            exponent = logarithmic_exponent(value, at, step)
        else:
            exponent = scale_value(affine_value(value, 1, -at), step)
        return _exp10(exponent, scale)

    def to_log(self, value: Any, source: Factor, target: Factor) -> Any:
        return scale_value(_log10(value, source), self.coefficient / target)

    def shift(self, ratio: Fraction, scale: Factor, delta: Factor, *, exact: bool = False) -> Any:
        rational, residual = scale.decompose()
        ratio *= rational
        if residual == one and ratio == 1:
            return 0
        coefficient = self.coefficient / delta
        exponent = _ten_exponent(ratio) if residual == one else None
        if exponent is not None:
            if exact and exponent and coefficient.decompose()[1] != one:
                error_message = (
                    'These references require approximate comparison; convert explicitly first.'
                )
                raise TypeError(error_message)
            return exponent * coefficient.value
        if exact:
            error_message = (
                'These references require approximate comparison; convert explicitly first.'
            )
            raise TypeError(error_message)
        return _log10(ratio, residual) * coefficient.value


_POWER_CONVENTION = _LogConvention('power')
_AMPLITUDE_CONVENTION = _LogConvention('amplitude')


def _log_convention(kind: LogKind) -> _LogConvention:
    if kind == 'power':
        return _POWER_CONVENTION
    if kind == 'amplitude':
        return _AMPLITUDE_CONVENTION
    error_message = "kind must be 'power' or 'amplitude'."
    raise ValueError(error_message)


def to_ratio(value: Any, unit: Unit, kind: LogKind) -> Any:
    if unit.dimension != _LOG_DIMENSION:
        error_message = 'Ratio conversion requires a pure logarithmic difference.'
        raise DimensionError(error_message)
    return _log_convention(kind).to_ratio(value, unit.factor)


def to_log(value: Any, source: Unit, target: Unit, kind: LogKind) -> Any:
    if source.dimension != DIMENSIONLESS:
        error_message = 'Logarithmic conversion requires an ordinary dimensionless ratio.'
        raise DimensionError(error_message)
    if target.dimension != _LOG_DIMENSION:
        error_message = 'Target must be a pure logarithmic difference.'
        raise DimensionError(error_message)
    return _log_convention(kind).to_log(value, source.factor, target.factor)
