"""A single formal exponent can accompany a broadcast numerical array."""

from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any

import pytest

from unitx import Quantity
from unitx.exceptions import DimensionError
from unitx.factor import Factor, pi
from unitx.si import si

np = pytest.importorskip('numpy')


@pytest.mark.parametrize('operation', [np.power, np.float_power])
@pytest.mark.parametrize(
    'raw',
    [20, 20.0, Decimal(20), Fraction(20), np.int8(20), np.array(20), np.full((1, 3), 20)],
)
def test_quantity_power_exact_scale(operation: Any, raw: Any) -> None:
    volumes = np.array([[8.0], [27.0]]) * (Factor(2) * si.m) ** 3
    exponent = Quantity(raw, si.s / si.min)
    result = operation(volumes, exponent)
    assert result.unit == (volumes ** Fraction(1, 3)).unit == Factor(2) * si.m
    expected = np.broadcast_to([[4.0], [6.0]], np.broadcast_shapes(volumes.shape, np.shape(raw)))
    np.testing.assert_allclose(result.value_in(si.m), expected)
    assert (volumes**exponent).unit == result.unit


@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64, np.longdouble])
def test_quantity_power_float_spelling(dtype: Any) -> None:
    q = np.array([2.0], dtype=dtype) * si.m**30
    exponent = np.array([dtype('0.1')]) * (si.s / si.min)
    result = np.power(q, exponent)
    assert result.unit == si.m ** Fraction(1, 20)
    expected = np.power(q.value, exponent.n)
    np.testing.assert_array_equal(result.value, expected)
    assert result.dtype == expected.dtype


def test_quantity_power_cancelled_scales() -> None:
    q = np.array([8.0]) * si.m**3
    scale = (pi * si.s) / (pi * si.min)
    with localcontext() as context:
        context.prec = 2
        result = np.power(q, Decimal('20') * scale)
        assert result.unit == si.m
        np.testing.assert_allclose(result.value, [2.0])
    # The unscaled input alone is outside the float range.
    large = Fraction(10**400, 3) * (si.one / Factor(10) ** 400)
    assert np.power(q, large).unit == si.m
    assert np.power.outer(q, Fraction(1, 3)).unit == si.m


def test_quantity_power_integer_scale_preserves_numeric_exponent() -> None:
    q = np.array([1.001]) * si.m
    exponent = np.full(2, 10, dtype=np.uint8) * (si.min / si.s)
    result = np.power(q, exponent)
    assert result.unit == si.m**600
    np.testing.assert_allclose(result.value, np.full(2, 1.001**600))


@pytest.mark.parametrize('operation', [np.power, np.float_power])
@pytest.mark.parametrize('dtype', [np.int8, np.uint8])
def test_quantity_power_integer_scale_broadcast(operation: Any, dtype: Any) -> None:
    scaled = np.array([10, 11], dtype=dtype) * (si.min / si.s)
    bases = np.array([[1.001], [0.999]]) * si.one
    expected = np.array([600, 660])
    np.testing.assert_allclose(operation(bases, scaled).value, operation(bases.value, expected))
    np.testing.assert_array_equal(operation(scaled, 2).value, expected**2)


def test_quantity_power_integer_scale_invalid_range() -> None:
    scaled = np.array([2, 2**63], dtype=np.uint64) * (Factor(2) * si.one)
    target = np.full(2, 7.0) * si.one
    with pytest.raises(OverflowError, match='NumPy integer range'):
        np.power(scaled, 2, out=target)
    np.testing.assert_array_equal(target.value, [7, 7])
    np.power(scaled, 2, where=np.array([True, False]), out=target)
    np.testing.assert_array_equal(target.value, [16, 7])


def test_quantity_power_irrational_scale_invalid() -> None:
    q = np.array([2.0]) * si.m
    target = np.array([7.0]) * si.one
    with pytest.raises(TypeError, match='rational exponent'):
        np.power(q, 1 * si.deg, out=target, where=False)
    np.testing.assert_array_equal(target.value, [7.0])


def test_quantity_power_irrational_scale_numerical_cases() -> None:
    q = np.array([2.0]) * si.m
    assert np.power(q, 0 * si.deg).unit == si.one
    angles = np.array([0.0, 180.0]) * si.deg
    result = np.power(q / si.m, angles)
    assert result.unit == si.one
    np.testing.assert_allclose(result.value, [1.0, 2.0**np.pi])


@pytest.mark.parametrize('unit', [si.percent, si.deg, si.min / si.s])
def test_quantity_power_zero_scale_dtype(unit: Any) -> None:
    q = np.array([2, 3], dtype=np.uint8) * si.m
    exponent = np.zeros(1, dtype=np.uint8) * unit
    result = np.power(q, exponent)
    expected = np.power(q.value, exponent.n)
    assert result.unit == si.one
    np.testing.assert_array_equal(result.value, expected, strict=True)


@pytest.mark.parametrize('operation', [np.power, np.float_power])
@pytest.mark.parametrize('scaled', [False, True])
def test_quantity_power_uniform(operation: Any, scaled: bool) -> None:
    q = Quantity(np.array([[1.0], [4.0]]), Factor(4) * si.m**2)
    exponent = np.full((1, 3), 0.5)
    if scaled:
        exponent = Quantity(exponent * 100, si.percent)
    result = operation(q, exponent)
    assert result.unit == Factor(2) * si.m
    np.testing.assert_array_equal(result.value, [[1, 1, 1], [2, 2, 2]])
    target = Quantity(np.zeros((2, 3)), si.cm)
    assert operation(q, exponent, out=target) is target
    np.testing.assert_array_equal(target.value, [[200] * 3, [400] * 3])


@pytest.mark.parametrize(
    'exponent',
    [
        np.array([]),
        np.array([1, 2]),
        np.array([1, np.nan]),
        np.array([1, np.inf]),
        np.array([1j, 1j]),
        np.array([1.0, np.nextafter(1.0, 2.0)]),
    ],
)
def test_quantity_power_exponent_invalid(exponent: Any) -> None:
    target = Quantity(np.full(2, -1.0), si.m)
    with pytest.raises(TypeError):
        np.power(Quantity(np.ones(2), si.m), exponent, out=target, where=False)
    np.testing.assert_array_equal(target.value, [-1, -1])


def test_quantity_power_log_exponent_invalid() -> None:
    with pytest.raises(DimensionError):
        np.power(Quantity(np.ones(2), si.m), Quantity(np.ones(2), si.dB))


def test_quantity_power_broadcast_invalid() -> None:
    out = Quantity(np.full(2, -1.0), si.m**2)
    with pytest.raises(ValueError):
        np.power(Quantity(np.ones(2), si.m), np.full(3, 2), out=out)
    np.testing.assert_array_equal(out.value, [-1, -1])


def test_quantity_power_empty_base() -> None:
    result = np.power(Quantity(np.empty((0, 3)), si.m), np.full((1, 3), 2))
    assert result.shape == (0, 3) and result.unit == si.m**2
    empty = np.empty((0, 3), dtype=np.uint64) * (si.min / si.s)
    assert np.power(empty, 2).shape == np.power(2, empty).shape == (0, 3)
