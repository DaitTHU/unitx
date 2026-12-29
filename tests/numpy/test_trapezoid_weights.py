"""Reusable quadrature weights depend only on signed coordinate differences."""

from typing import Any

import pytest

from unitx import AffineQuantity, AffineUnit, LogQuantity, Quantity
from unitx.factor import Factor
from unitx.si import si
from unitx.testing import assert_allclose

np = pytest.importorskip('numpy')
unp = pytest.importorskip('unitx.numpy')


@pytest.mark.parametrize(
    ('grid', 'expected'),
    [
        ([], []),
        ([3], [0]),
        ([5, 2], [-1.5, -1.5]),
        ([0, 1, 3, 6], [0.5, 1.5, 2.5, 1.5]),
        ([0, 4, 4, 1, 7], [2, 2, -1.5, 1.5, 3]),
    ],
)
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int8, np.uint64])
def test_trapezoid_weights_grid(grid: list[int], expected: list[float], dtype: Any) -> None:
    values = np.array(grid, dtype=dtype)
    values.flags.writeable = False
    unit = Factor(3) * si.ms
    for x, sign in ((values, 1), (values[::-1], -1)):
        result = unp.trapezoid_weights(Quantity(x, unit))
        assert type(result) is Quantity and result.unit == unit
        assert result.dtype == (dtype if values.dtype.kind == 'f' else np.float64)
        assert result.value.flags.writeable and not np.shares_memory(result.value, x)
        np.testing.assert_array_equal(result.value, sign * np.array(expected[::sign]))
    np.testing.assert_array_equal(values, grid)


def test_trapezoid_weights_affine_origin() -> None:
    delta = Factor(5) * si.ms
    data = np.array([0, 2, 3, 8], dtype=np.int64)
    expected = Quantity(np.array([5.0, 7.5, 15.0, 12.5]), si.ms)
    for origin in (0, 10**30):
        clock = AffineUnit(origin * si.s, delta_unit=delta)
        weights = unp.trapezoid_weights(AffineQuantity(data, clock))
        assert type(weights) is Quantity and weights.unit == delta
        assert_allclose(weights, expected, rtol=0)


def test_trapezoid_weights_contraction() -> None:
    x = Quantity(np.array([0.0, 0.5, 2.5, 2.5, 1.0, 3.0]), si.s)
    weights = unp.trapezoid_weights(x)
    samples = Quantity(np.vstack([np.ones(x.size), x.value, np.exp(1j * x.value)]), si.A)
    charge = samples @ weights
    assert charge.unit == si.A * si.s
    assert_allclose(charge[:2], Quantity(np.array([3, 4.5]), si.C), rtol=0)
    assert_allclose(charge, unp.trapezoid(samples, x, axis=1), rtol=1e-14)
    assert_allclose(charge, unp.trapezoid_weights(x.to(si.ms)) @ samples.T, rtol=1e-14)


@pytest.mark.parametrize('unit', [si.percent, si.dB])
def test_trapezoid_weights_linear_unit(unit: Any) -> None:
    result = unp.trapezoid_weights(Quantity(np.arange(3), unit))
    assert result.unit == unit
    np.testing.assert_array_equal(result.value, [0.5, 1.0, 0.5])


@pytest.mark.parametrize('dtype', ['i1', 'u1', 'i4', 'u4', 'i8', 'u8', '>i8', '>u8'])
def test_trapezoid_weights_integer_limits(dtype: str) -> None:
    lo, hi = map(int, (np.iinfo(dtype).min, np.iinfo(dtype).max))
    ticks = [hi, hi - 1, hi - 3, lo, hi, lo, lo + 1]
    # Evaluate the sum of incident half-intervals independently with Python integers.
    twice = [0] * len(ticks)
    for index, (start, stop) in enumerate(zip(ticks, ticks[1:])):
        twice[index] += stop - start
        twice[index + 1] += stop - start
    with np.errstate(all='raise'):
        result = unp.trapezoid_weights(Quantity(np.array(ticks, dtype=dtype), si.ns))
    np.testing.assert_array_equal(result.value, [v / 2 for v in twice], strict=True)


@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64, np.longdouble])
def test_trapezoid_weights_floating_range(dtype: Any) -> None:
    limits = np.finfo(dtype)
    for size in (limits.max, limits.smallest_subnormal):
        with np.errstate(all='raise'):
            weights = unp.trapezoid_weights(Quantity(np.array([-size, size], dtype=dtype), si.s))
        np.testing.assert_array_equal(weights.value, np.full(2, size, dtype=dtype), strict=True)
    # The excursion cancels exactly at the interior node, even at extreme scale.
    folded = Quantity(np.array([1, limits.max, 2], dtype=dtype), si.s)
    assert unp.trapezoid_weights(folded).value[1] == 0.5


@pytest.mark.parametrize('x', [np.arange(3.0), LogQuantity(np.arange(3.0), si.dBm)])
def test_trapezoid_weights_invalid_family(x: Any) -> None:
    with pytest.raises(TypeError, match='Quantity or affine point'):
        unp.trapezoid_weights(x)


@pytest.mark.parametrize('value', [1, np.float64(1), np.array(1), np.ones((2, 2))])
def test_trapezoid_weights_invalid_rank(value: Any) -> None:
    with pytest.raises(ValueError, match='one-dimensional'):
        unp.trapezoid_weights(Quantity(value, si.s))


def test_trapezoid_weights_invalid_complex() -> None:
    with pytest.raises(TypeError, match='must be real'):
        unp.trapezoid_weights(Quantity(np.ones(2, dtype=complex), si.s))


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_trapezoid_weights_invalid_nonfinite(value: float) -> None:
    with pytest.raises(ValueError, match='must be finite'):
        unp.trapezoid_weights(Quantity(np.array([0.0, value, 1.0]), si.s))
