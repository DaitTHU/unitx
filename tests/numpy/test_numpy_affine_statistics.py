"""Affine statistics retain coordinates and remain invariant under conversion."""

from collections.abc import Callable
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

np = pytest.importorskip('numpy')

from unitx import AffineQuantity, AffineUnit, Quantity, Unit  # noqa: E402
from unitx.exceptions import DimensionError  # noqa: E402
from unitx.factor import Factor  # noqa: E402

QUANTILES = [np.quantile, np.percentile, np.nanquantile, np.nanpercentile]


@pytest.mark.parametrize('weights', [None, [1, 3, 2], [-1, 3, 2]])
def test_numpy_average_affine_coordinates(weights: object) -> None:
    values = np.array([[0.0, 10, 20], [30, 40, 50]])
    samples = AffineQuantity(values, 'degC')
    coordinate = AffineUnit(Quantity(100, 'K'), delta_unit=Unit('K', scale=Factor(2)))
    average, weight_sum = np.average(
        a=samples, axis=1, weights=weights, returned=True, keepdims=True
    )
    converted = np.average(samples.to(coordinate), axis=1, weights=weights, keepdims=True)
    expected, expected_sum = np.average(
        values, axis=1, weights=weights, returned=True, keepdims=True
    )
    assert isinstance(average, AffineQuantity) and average.unit is samples.unit
    assert isinstance(weight_sum, Quantity) and weight_sum.unit == Unit()
    np.testing.assert_allclose(average.value, expected)
    np.testing.assert_allclose(average.to(coordinate).value, converted.value)
    np.testing.assert_array_equal(weight_sum.value, expected_sum)
    np.testing.assert_array_equal(values, [[0, 10, 20], [30, 40, 50]])


@pytest.mark.parametrize('operation', QUANTILES)
@pytest.mark.parametrize('method', ['linear', 'nearest', 'inverted_cdf'])
def test_numpy_quantile_affine_coordinates(operation: Callable[..., object], method: str) -> None:
    values = np.array([[0.0, 10, 20], [30, 40, 50]])
    if operation in (np.nanquantile, np.nanpercentile):
        values[0, 1] = np.nan
    samples = AffineQuantity(values, 'degC')
    levels = [0.25, 0.75] if operation in (np.quantile, np.nanquantile) else [25, 75]
    result = operation(a=samples, q=levels, axis=1, method=method, keepdims=True)
    expected = operation(values, levels, axis=1, method=method, keepdims=True)
    converted = operation(samples.to('K'), levels, axis=1, method=method, keepdims=True)
    assert isinstance(result, AffineQuantity) and result.unit is samples.unit
    np.testing.assert_allclose(result.value, expected)
    np.testing.assert_allclose(result.to('K').value, converted.value)


@pytest.mark.parametrize('operation', QUANTILES)
def test_numpy_quantile_affine_weights(operation: Callable[..., object]) -> None:
    samples = AffineQuantity(np.array([0.0, 10, 20, 30]), 'degC')
    levels = [0.25, 0.75] if operation in (np.quantile, np.nanquantile) else [25, 75]
    weights = Quantity(np.array([10, 20, 40, 30]), 'percent')
    result = operation(samples, levels, weights=weights, method='inverted_cdf')
    expected = operation(samples.value, levels, weights=weights.n, method='inverted_cdf')
    np.testing.assert_array_equal(result.value, expected)
    assert result.unit is samples.unit


@pytest.mark.parametrize('operation', QUANTILES)
def test_numpy_quantile_affine_output_alias(operation: Callable[..., object]) -> None:
    samples = AffineQuantity(np.array([0.0, 10, 20, 30]), 'degC')
    target = AffineQuantity(samples.value[:2], 'K')
    levels = [0.25, 0.75] if operation in (np.quantile, np.nanquantile) else [25, 75]
    result = operation(samples, levels, out=target)
    assert result is target
    np.testing.assert_allclose(target.value, [280.65, 295.65])
    np.testing.assert_array_equal(samples.value[2:], [20, 30])


@pytest.mark.parametrize('target_kind', ['difference', 'dtype', 'shape', 'readonly'])
def test_numpy_quantile_invalid_affine_output(target_kind: str) -> None:
    samples = AffineQuantity(np.array([0.0, 10, 20, 30]), 'degC')
    storage = np.array([5, 6]) if target_kind == 'dtype' else np.array([5.0, 6])
    if target_kind == 'shape':
        storage = np.array([5.0])
    if target_kind == 'readonly':
        storage.flags.writeable = False
    target = Quantity(storage, 'K') if target_kind == 'difference' else AffineQuantity(storage, 'K')
    before = storage.copy()
    with pytest.raises((TypeError, ValueError, DimensionError)):
        np.quantile(samples, [0.25, 0.75], out=target)
    np.testing.assert_array_equal(storage, before)
    np.testing.assert_array_equal(samples.value, [0, 10, 20, 30])


@pytest.mark.parametrize('operation', [np.average, *QUANTILES])
def test_numpy_affine_statistics_invalid_complex_weights(operation: Callable[..., object]) -> None:
    samples = AffineQuantity(np.array([0.0, 10]), 'degC')
    args = () if operation is np.average else (0.5,)
    options = {} if operation is np.average else {'method': 'inverted_cdf'}
    with pytest.raises(TypeError, match='real weights'):
        operation(samples, *args, weights=[1 + 0j, 2 + 0j], **options)


@pytest.mark.parametrize('operation', [np.average, *QUANTILES])
def test_numpy_affine_statistics_scalar_domain(operation: Callable[..., object]) -> None:
    samples = AffineQuantity(Decimal('1.234567'), 'degC')
    args = () if operation is np.average else (Fraction(1, 2),)
    with localcontext() as context:
        context.prec = 2
        result = operation(samples, *args)
    assert isinstance(result, AffineQuantity) and result.unit is samples.unit
    assert result.value == 1.234567 and isinstance(result.value, np.floating)
    assert samples.value == Decimal('1.234567')
