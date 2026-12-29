"""Known scalar reductions stay scalar through subsequent numerical formulas."""

from decimal import Decimal
from fractions import Fraction
from typing import assert_type

import numpy as np
from numpy.typing import NDArray

from unitx import Quantity, math
from unitx import numpy as unp
from unitx.si import si


def scaled_total(values: NDArray[np.float64]) -> np.float64:
    samples = Quantity(values, si.m)
    total = samples.sum()
    assert_type(total, Quantity[np.float64])
    assert_type(total + total, Quantity[np.float64])
    assert_type(total - total, Quantity[np.float64])
    assert_type(total * total, Quantity[np.float64])
    assert_type(total**2, Quantity[np.float64])
    assert_type(+total, Quantity[np.float64])
    assert_type(-total, Quantity[np.float64])
    assert_type(abs(total), Quantity[np.float64])
    return (2 * total / si.m).n


def normalized_error(
    measured: Quantity[NDArray[np.float64]], expected: Quantity[NDArray[np.float64]]
) -> np.float64:
    error = unp.norm(measured - expected)
    scale = unp.norm(expected)
    return math.sqrt((error / scale) ** 2).n


def check_scalar_arithmetic(
    real: Quantity[np.float32], complex_value: Quantity[np.complex64]
) -> None:
    assert_type(real + real, Quantity[np.float32])
    assert_type(real - real, Quantity[np.float32])
    assert_type(real * real, Quantity[np.float32])
    assert_type(real / real, Quantity[np.float32])
    assert_type(real * Decimal('2'), Quantity[np.float32])
    assert_type(Fraction(1, 2) * real, Quantity[np.float32])
    assert_type(2 / real, Quantity[np.float32])
    assert_type(real**2, Quantity[np.float32])
    assert_type(real + complex_value, Quantity[np.complex64])
    assert_type(complex_value - real, Quantity[np.complex64])
    assert_type(real * complex_value, Quantity[np.complex64])
    assert_type(complex_value / real, Quantity[np.complex64])
    assert_type(1j * real, Quantity[np.complex64])
    assert_type(complex_value / 2j, Quantity[np.complex64])
    assert_type(abs(complex_value), Quantity[np.float32])


def check_scalar_math(real: Quantity[np.float32], complex_value: Quantity[np.complex64]) -> None:
    assert_type(math.sqrt(real**2), Quantity[np.float32])
    assert_type(math.sin(real / real), Quantity[np.float32])
    assert_type(math.sinpi(real / real), Quantity[np.float32])
    assert_type(math.atan2(real, real), Quantity[np.float32])
    assert_type(math.hypot(real, real), Quantity[np.float32])
    assert_type(math.exp(complex_value / complex_value), Quantity[np.complex64])
    assert_type(math.conj(complex_value), Quantity[np.complex64])
    assert_type(math.exp(np.float64(1)), Quantity[np.float64])


def check_scalar_promotion(
    real: Quantity[np.float64], complex_value: Quantity[np.complex128]
) -> None:
    assert_type(real + 1, Quantity[np.float64])
    assert_type(1 - real, Quantity[np.float64])
    assert_type(real + 1j, Quantity[np.complex128])
    assert_type(real * complex_value, Quantity[np.complex128])
    assert_type(math.atan2(real, 1), Quantity[np.float64])
    assert_type(math.hypot(1, real), Quantity[np.float64])
    assert_type(Quantity(np.complex64(2), si.one) ** np.float64(2), Quantity[np.complex128])
    # Unit alignment can promote a weak Python operand to a NumPy float64.
    ratio = Quantity(np.float32(2), si.percent)
    assert_type(ratio + 1, Quantity[np.float32 | np.float64])
    assert_type(1 - ratio, Quantity[np.float32 | np.float64])
    assert_type(Quantity(np.complex64(2), si.percent) + 1, Quantity[np.complex64 | np.complex128])
    # General ndarray input may contain zero dimensions and must keep the union.
    array = Quantity(np.ones(3, dtype=np.float64), si.m)
    assert_type(2 * array, Quantity[NDArray[np.float64] | np.float64])


def check_scalar_accumulation(values: NDArray[np.float64]) -> np.float64:
    total = Quantity(values, si.m).sum()
    total += total
    total -= total / 4
    total *= 2
    total /= 3
    total **= 2
    assert_type(total, Quantity[np.float64])
    return total.value_in(si.m**2)
