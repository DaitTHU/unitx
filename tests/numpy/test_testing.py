"""Unit-aware numerical assertions keep conversion and failure diagnostics together."""

from decimal import Decimal
from fractions import Fraction

import pytest

np = pytest.importorskip('numpy')

from unitx import Quantity  # noqa: E402
from unitx.exceptions import DimensionError  # noqa: E402
from unitx.si import si  # noqa: E402
from unitx.testing import assert_allclose  # noqa: E402


def test_assert_allclose_equivalent_units() -> None:
    actual = np.array([1.0, 2.0]) * si.m
    desired = np.array([100.01, 199.99]) * si.cm
    before = actual.value.copy()
    assert_allclose(actual, desired, rtol=0, atol=0.2 * si.mm)
    np.testing.assert_array_equal(actual.value, before)
    assert_allclose(actual.to(si.mm), desired, rtol=0, atol=0.2 * si.mm)


def test_assert_allclose_scaled_dimensionless_tolerances() -> None:
    assert_allclose(100 * si.percent, 1.001 * si.one, rtol=0.2 * si.percent)
    assert_allclose(100 * si.percent, 1.001 * si.one, rtol=0, atol=0.002)


def test_assert_allclose_scalar_domains() -> None:
    assert_allclose(Fraction(1, 3) * si.m, Decimal('0.333333333333') * si.m)
    assert_allclose(np.array([1.0, 1.0]) * si.V, 1000 * si.mV)
    assert_allclose((1 + 2j) * si.V, (1000 + 2000j) * si.mV)


def test_assert_allclose_nonfinite_values() -> None:
    q = np.array([np.nan, np.inf, -np.inf]) * si.m
    assert_allclose(q, q.to(si.cm))
    with pytest.raises(AssertionError):
        assert_allclose(q, q, equal_nan=False)


def test_assert_allclose_integer_comparison_does_not_wrap() -> None:
    with pytest.raises(AssertionError):
        assert_allclose(
            np.array([255], dtype=np.uint8) * si.m,
            np.array([0], dtype=np.uint8) * si.m,
            rtol=0,
            atol=2 * si.m,
        )


def test_assert_allclose_integer_unit_conversion_does_not_wrap() -> None:
    with pytest.raises(AssertionError):
        assert_allclose(
            np.array([44], dtype=np.uint8) * si.cm,
            np.array([3], dtype=np.uint8) * si.m,
            rtol=0,
            atol=0,
        )
    assert_allclose(
        np.array([0], dtype=np.uint8) * si.cm,
        np.array([200], dtype=np.uint8) * si.cm,
        rtol=0,
        atol=Quantity(np.array(3, dtype=np.uint8), si.m),
    )


def test_assert_allclose_failure_diagnostics() -> None:
    with pytest.raises(AssertionError) as caught:
        assert_allclose(
            np.array([1.0, 2.0]) * si.m,
            np.array([100.0, 220.0]) * si.cm,
            rtol=0,
            atol=1 * si.mm,
            err_msg='sensor comparison',
        )
    message = str(caught.value)
    assert 'sensor comparison' in message
    assert 'Comparison unit: m' in message
    assert 'Max absolute difference' in message
    assert '[(1,)]' in message


def test_assert_allclose_shape_mismatch() -> None:
    with pytest.raises(AssertionError, match='shapes'):
        assert_allclose(np.ones((2, 1)) * si.m, np.ones((2, 2)) * si.m)


def test_assert_allclose_invalid_dimensions() -> None:
    with pytest.raises(DimensionError):
        assert_allclose(1 * si.m, 1 * si.s)


def test_assert_allclose_invalid_absolute_tolerance_unit() -> None:
    with pytest.raises(DimensionError):
        assert_allclose(1 * si.m, 1 * si.m, atol=0.1)


@pytest.mark.parametrize('tolerance', [-1.0, float('nan'), float('inf')])
def test_assert_allclose_invalid_relative_tolerance(tolerance: float) -> None:
    with pytest.raises(ValueError):
        assert_allclose(1 * si.m, 1 * si.m, rtol=tolerance)


def test_assert_allclose_invalid_array_tolerance() -> None:
    with pytest.raises(TypeError, match='scalars'):
        assert_allclose(1 * si.m, 1 * si.m, atol=Quantity(np.array([0.1]), si.m))


def test_assert_allclose_invalid_points() -> None:
    with pytest.raises(TypeError, match='linear Quantities'):
        assert_allclose(20 @ si.degC, 20 @ si.degC)  # type: ignore[arg-type]
