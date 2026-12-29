"""Python exact scalars enter the numeric NumPy domain at array boundaries."""

from collections.abc import Callable
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any

import pytest

np = pytest.importorskip('numpy')

from unitx import AffineQuantity, Quantity  # noqa: E402
from unitx.si import si  # noqa: E402


@pytest.mark.parametrize('value', [Fraction(1, 3), Decimal('0.25')])
@pytest.mark.parametrize(
    'operation',
    [
        np.sum,
        np.nansum,
        np.mean,
        np.nanmean,
        np.median,
        np.nanmedian,
        np.std,
        np.nanstd,
        np.var,
        np.nanvar,
        np.min,
        np.nanmin,
        np.max,
        np.nanmax,
        np.cumsum,
        np.ravel,
        np.transpose,
        np.squeeze,
        np.copy,
        np.real,
        np.imag,
        np.round,
        pytest.param(
            np.fix,
            marks=pytest.mark.filterwarnings('ignore:numpy.fix is deprecated:DeprecationWarning'),
        ),
        np.atleast_1d,
        np.atleast_2d,
        np.atleast_3d,
        np.zeros_like,
        np.ones_like,
        np.unique,
    ],
)
def test_numpy_exact_scalar_domain(
    value: Fraction | Decimal, operation: Callable[..., Any]
) -> None:
    quantity = Quantity(value, si.m)
    result = operation(quantity)
    expected = operation(float(value))
    assert np.asarray(result.value).dtype.kind == 'f'
    np.testing.assert_array_equal(result.value, expected)
    assert quantity.value is value


@pytest.mark.parametrize('value', [Fraction(1, 3), Decimal('0.25')])
@pytest.mark.parametrize('operation', [np.mean, np.median, np.std, np.var, np.atleast_1d])
def test_numpy_point_exact_scalar_domain(
    value: Fraction | Decimal, operation: Callable[..., Any]
) -> None:
    point = AffineQuantity(value, si.degC)
    result = operation(point)
    assert np.asarray(result.value).dtype.kind == 'f'
    np.testing.assert_array_equal(result.value, operation(float(value)))
    assert point.value is value


@pytest.mark.parametrize('value', [Fraction(1, 3), Decimal('0.25')])
@pytest.mark.parametrize('options', [{}, {'where': True}])
def test_numpy_point_exact_scalar_arithmetic(
    value: Fraction | Decimal, options: dict[str, Any]
) -> None:
    point = AffineQuantity(value, si.degC)
    difference = Quantity(value, si.degC)
    shifted = np.add(point, difference, **options)
    restored = np.subtract(shifted, difference, **options)
    zero = np.subtract(point, point, **options)
    assert isinstance(shifted, AffineQuantity)
    assert isinstance(zero, Quantity)
    assert np.asarray(shifted.value).dtype.kind == 'f'
    assert np.asarray(zero.value).dtype.kind == 'f'
    assert shifted.unit == point.unit
    np.testing.assert_array_equal(restored.value, float(value))
    np.testing.assert_array_equal(zero.value, 0)


@pytest.mark.parametrize('options', [{}, {'where': True}])
def test_numpy_point_arithmetic_decimal_context(options: dict[str, Any]) -> None:
    reading = Decimal('20')
    point = AffineQuantity(reading, si.degC)
    linear = Quantity(reading, si.K)
    difference = Quantity(Fraction(1, 3), si.K)
    other = AffineQuantity(Fraction(1, 3), si.degC)
    with localcontext() as context:
        context.prec = 2
        for left, right in ((point, difference), (difference, point), (linear, difference)):
            result = np.add(left, right, **options)
            assert result.value == np.add(20.0, float(Fraction(1, 3)))
        for right in (difference, other):
            result = np.subtract(point, right, **options)
            assert result.value == np.subtract(20.0, float(Fraction(1, 3)))
        # Ordinary scalar arithmetic retains its own exact or Decimal domain.
        rounded = point + difference
        assert isinstance(rounded.value, Decimal)
        assert rounded.value == Decimal('20')
        exact = AffineQuantity(Fraction(20), si.degC) + difference
        assert exact.value == Fraction(61, 3)
    assert point.value is reading and linear.value is reading
    assert difference.value == Fraction(1, 3)


@pytest.mark.parametrize('value', [500, Fraction(500), Decimal(500)])
def test_numpy_point_array_scalar_operators(value: int | Fraction | Decimal) -> None:
    readings = np.array([0.0, 1.0]) @ si.degC
    difference = value * si.mK
    for shifted in (readings + difference, difference + readings):
        assert shifted.unit == si.degC
        np.testing.assert_array_equal(shifted.value, [0.5, 1.5])
    offset = readings - (273 @ si.K)
    assert offset.unit == si.degC.delta_unit
    np.testing.assert_allclose(offset.value, [0.15, 1.15])


def test_numpy_exact_scalar_broadcast() -> None:
    q = Quantity(Fraction(1, 3), si.m)
    values = np.ones(3, dtype=np.float32)
    result, other = np.broadcast_arrays(q, values)
    assert result.unit == si.m
    np.testing.assert_array_equal(result.value, np.full(3, float(q.value)))
    assert other.dtype == np.float32 and np.shares_memory(other, values)


@pytest.mark.parametrize('value', [Fraction(1, 3), Decimal('0.25')])
def test_numpy_exact_scalar_empty_like(value: Fraction | Decimal) -> None:
    result = np.empty_like(Quantity(value, si.m))
    assert result.unit == si.m
    assert result.value.shape == ()
    assert result.value.dtype == np.float64


def test_numpy_numeric_transform_storage() -> None:
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    q = Quantity(values, si.m)
    for result in (np.transpose(q), np.reshape(q, (6,)), np.atleast_3d(q)):
        assert np.shares_memory(result.value, values)
        assert result.value.dtype == values.dtype
    assert not np.shares_memory(np.copy(q).value, values)


def test_numpy_metadata_avoids_numeric_conversion() -> None:
    q = Quantity(Fraction(10**400), si.m)
    assert np.shape(a=q) == ()
    assert np.ndim(a=q) == 0
    assert np.size(a=q) == 1
