"""Runtime result domains for the corresponding scalar typing consumers."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import pytest

from unitx import Quantity, math
from unitx.si import si

np = pytest.importorskip('numpy')

from unitx import numpy as unp  # noqa: E402


@pytest.mark.parametrize('dtype', ['float32', 'float64', 'complex64', 'complex128'])
def test_quantity_numpy_scalar_arithmetic(dtype: str) -> None:
    scalar_type = np.dtype(dtype).type
    q = Quantity(scalar_type(3), si.m)
    for result, expected in (
        (q + q.to(si.cm), 6),
        (q - q.to(si.cm), 0),
        (q * q, 9),
        (q / q, 1),
        (Decimal('2') * q, 6),
        (q / Fraction(1, 2), 6),
        (2 / q, 2 / 3),
        (q**2, 9),
        (+q, 3),
        (-q, -3),
        (math.exp(q / q), np.e),
        (math.conj(q), 3),
    ):
        assert type(result.value) is scalar_type
        np.testing.assert_allclose(result.value, expected, rtol=2e-7, atol=1e-7)


def test_quantity_numpy_scalar_reduction_formula() -> None:
    samples = np.array([3.0, 4.0]) * si.m
    total = samples.sum()
    assert type((2 * total / si.m).n) is np.float64
    assert (2 * total / si.m).n == 14
    scale = unp.norm(samples)
    assert type(math.sqrt((total / scale) ** 2).n) is np.float64
    assert math.sqrt((total / scale) ** 2).n == 1.4
    total += total
    total -= total / 4
    total *= 2
    total /= 3
    total **= 2
    assert type(total.value) is np.float64
    assert total.value_in(si.m**2) == 49


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_math_numpy_scalar_domain(dtype: str) -> None:
    scalar_type = np.dtype(dtype).type
    q = Quantity(scalar_type(3), si.m)
    for result in (
        math.sqrt(q**2),
        math.sin(q / q),
        math.cospi(q / q),
        math.atan2(q, q),
        math.hypot(q, q),
    ):
        assert type(result.value) is scalar_type


def test_quantity_numpy_scalar_promotion() -> None:
    real = Quantity(np.float32(2), si.one)
    scaled = Quantity(np.float32(2), si.percent)
    assert type((real + 1).value) is np.float32
    assert type((scaled + 1).value) is np.float64
    assert type((real ** np.float64(2)).value) is np.float64
    complex_q = Quantity(np.complex64(2), si.one)
    assert type((complex_q ** np.float64(2)).value) is np.complex128
    assert type(abs(complex_q).value) is np.float32
