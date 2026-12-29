"""Typed interpolation uses the same numerical and unit rules as np.interp."""

from decimal import Decimal
from typing import Any

import pytest

from unitx import AffineQuantity, AffineUnit, LogQuantity, Quantity
from unitx.exceptions import DimensionError, UnitOperationError
from unitx.factor import Factor
from unitx.si import si

np = pytest.importorskip('numpy')

from unitx import numpy as unp  # noqa: E402


@pytest.mark.parametrize('query', [0.5, Decimal('0.5'), np.float32(0.5), np.array(0.5)])
@pytest.mark.parametrize(
    ('dtype', 'result_type'),
    [(np.int16, np.float64), (np.float32, np.float64), (np.complex64, np.complex128)],
)
def test_typed_interp_scalar(query: Any, dtype: Any, result_type: Any) -> None:
    times = Quantity(np.array([0, 1000]), si.ms)
    samples = Quantity(np.array([2, 4], dtype=dtype), Factor(3) * si.mV)
    value = unp.interp(Quantity(query, si.s), times, samples)
    assert type(value) is Quantity and type(value.value) is result_type
    assert value.unit == samples.unit
    assert value.value_in(si.mV) == 9


def test_typed_interp_complex() -> None:
    samples = Quantity(np.array([0, 2 + 4j], dtype=np.complex64), si.V)
    query = [[-1, 0.5], [1, 2]]
    result = unp.interp(query, (0, 1), samples, 500j * si.mV, 3 * si.V, period=None)
    assert result.unit == si.V and result.dtype == np.dtype(np.complex128)
    np.testing.assert_array_equal(result.value, [[0.5j, 1 + 2j], [2 + 4j, 3]])


def test_typed_interp_affine() -> None:
    clock = AffineUnit(10 * si.s, delta_unit=si.ms)
    grid = AffineQuantity(np.array([0, 2000]), clock)
    samples = AffineQuantity(np.array([10, 20]), si.degC)
    queries = AffineQuantity(np.array([9, 11, 12]), si.s)
    result = unp.interp(x=queries, xp=grid, fp=samples, left=273.15 @ si.K)
    assert type(result) is AffineQuantity and result.unit == samples.unit
    assert result.dtype == np.dtype(np.float64)
    np.testing.assert_allclose(result.value, [0, 15, 20], atol=1e-12)
    linear = unp.interp(11 @ si.s, grid, Quantity(np.array([0, 2]), si.m))
    assert type(linear) is Quantity and linear == 1 * si.m


@pytest.mark.parametrize('samples', [np.ones(2), LogQuantity(np.ones(2), si.dBm)])
def test_typed_interp_invalid_samples(samples: Any) -> None:
    with pytest.raises(TypeError, match='linear Quantity or affine point samples'):
        unp.interp(0.5, [0, 1], samples)


def test_typed_interp_invalid_period() -> None:
    with pytest.raises(TypeError, match='period'):
        unp.interp(0.5, [0, 1], Quantity(np.ones(2), si.m), period=2)


def test_typed_interp_invalid_grid() -> None:
    with pytest.raises(ValueError, match='strictly increasing'):
        unp.interp(0.5, [1, 0], Quantity(np.ones(2), si.m))


def test_typed_interp_invalid_coordinates() -> None:
    with pytest.raises(UnitOperationError, match='point coordinates'):
        unp.interp(1 @ si.s, Quantity(np.arange(2), si.s), Quantity(np.ones(2), si.m))


def test_typed_interp_invalid_boundary() -> None:
    with pytest.raises(DimensionError, match='left'):
        unp.interp(-1, [0, 1], Quantity(np.ones(2), si.m), left=1 * si.s)
