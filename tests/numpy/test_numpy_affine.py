"""Array coordinate operations and fixed-buffer safety."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from typing import TYPE_CHECKING

import pytest

from unitx import AffineUnit, LogQuantity, LogUnit
from unitx.affinequantity import AffineQuantity
from unitx.exceptions import DimensionError
from unitx.factor import Factor, pi
from unitx.imperial import imperial
from unitx.quantity import Quantity
from unitx.si import si
from unitx.unit import Unit

if TYPE_CHECKING:
    from numpy.typing import NDArray


np = pytest.importorskip('numpy')


def test_array_construction_and_views() -> None:
    a = np.arange(6.0).reshape(2, 3)
    for q in (
        a @ si.degC,
        a @ AffineQuantity(0, 'degC').unit,
        AffineQuantity(a, 'degC'),
    ):
        assert isinstance(q, AffineQuantity)
        assert q.value is a
        assert q.to('degC').value is a
        assert np.shares_memory(q[0].value, a)
        assert q.T.unit == AffineQuantity(0, 'degC').unit
        assert np.reshape(q, (3, 2)).unit == AffineQuantity(0, 'degC').unit
        with pytest.raises(TypeError):
            np.asarray(q)


def test_array_conversion_and_statistics() -> None:
    q = LogQuantity(np.array([0.0, 20.0, 30.0]), 'dBm')
    np.testing.assert_allclose(q.to_quantity('W').value, [0.001, 0.1, 1])
    assert np.mean(q).unit == LogQuantity(0, 'dBm').unit
    assert np.median(q).unit == LogQuantity(0, 'dBm').unit
    assert np.std(q).unit == si.dB
    assert np.var(q).unit == Unit('dB**2')
    np.testing.assert_allclose(np.std(q).value, np.std(q.value))
    t = AffineQuantity(np.array([0.0, 100.0]), 'degC')
    np.testing.assert_allclose(t.value_in(imperial.degF), [32, 212])
    assert np.std(t).unit == si.K
    assert np.var(t).unit == Unit('K**2')
    joined = np.concatenate([t, AffineQuantity(np.array([32.0]), imperial.degF)])
    np.testing.assert_allclose(joined.value, [0, 100, 0])


def test_numpy_add_sub_and_comparison() -> None:
    q = LogQuantity(np.array([0.0, 20.0]), 'dBm')
    np.testing.assert_allclose((q + 10 * si.dB).value, [10, 30])
    result = q - LogQuantity(np.array([-30.0, -10.0]), 'dBW')
    assert result.unit == si.dB
    np.testing.assert_allclose(result.value, [0, 0])
    np.testing.assert_array_equal(q == Quantity(np.array([0.001, 0.1]), 'W'), [False, False])
    np.testing.assert_array_equal(q == q, [True, True])
    assert isinstance(q == Quantity(1, 'V'), np.ndarray)
    assert np.all(np.isclose(q, q, rtol=0, atol=Quantity(1, 'dB')))


@pytest.mark.parametrize(
    ('left', 'right'),
    [
        (np.array([0.29]) @ si.m, np.array([29.0]) @ si.cm),
        (np.array([5.1]) @ si.degC, np.array([278.25]) @ si.K),
        (np.array([0.1]) @ si.dBW, np.array([30.1]) @ si.dBm),
        (
            np.array([0.29]) @ si.dBW,
            np.array([29.0]) @ LogUnit(1 * si.W, delta_unit=si.dB / Factor(100), kind='power'),
        ),
    ],
)
def test_point_array_comparison_symmetry(
    left: AffineQuantity | LogQuantity, right: AffineQuantity | LogQuantity
) -> None:
    np.testing.assert_array_equal(left == right, right == left)
    np.testing.assert_array_equal(left < right, right > left)
    np.testing.assert_array_equal(left.isclose(right), right.isclose(left))
    np.testing.assert_array_equal(left.isclose(right), left == right)


def test_point_array_comparison_at_large_common_origin() -> None:
    seconds = AffineUnit(10**100 * si.s, delta_unit=si.s)
    millis = AffineUnit(10**100 * si.s, delta_unit=si.ms)
    a, b = np.array([1.0]) @ seconds, np.array([500.0]) @ millis
    assert (a > b).all() and (b < a).all()
    assert a.isclose(b, abs_tol=0.5 * si.s).all()
    assert b.isclose(a, abs_tol=0.5 * si.s).all()


@pytest.mark.parametrize('multiplier', [Factor(2), Factor(pi)])
def test_point_array_comparison_cancels_tiny_common_scale(multiplier: Factor) -> None:
    step = Factor(10) ** -400 * si.m
    left = np.array([1.0]) @ step
    right = np.array([1.0]) @ (multiplier * step)
    assert (left < right).all() and (right > left).all()


def test_log_quantity_array_comparison_cancels_large_anchor_readings() -> None:
    a = LogUnit(1 * si.W, delta_unit=si.dB, kind='power', at=10**30)
    b = LogUnit(1 * si.W, delta_unit=si.dB, kind='power', at=10**30 + 1)
    x, y = np.array([1.0]) @ a, np.array([1.0]) @ b
    assert (x > y).all() and (y < x).all()


def test_point_array_integer_comparison_preserves_translations() -> None:
    one = AffineUnit(1 * si.m)
    ten = AffineUnit(10 * si.m)
    small = np.array([4], dtype=np.uint8) @ si.m
    large = np.array([250], dtype=np.uint8) @ ten
    assert (large > small).all() and (small < large).all()
    for dtype in (np.int64, np.uint64):
        high = np.array([2**53 + 2], dtype=dtype) @ si.m
        low = np.array([2**53], dtype=dtype) @ one
        assert (high > low).all() and (low < high).all()
        assert (high != low).all()
    shifted = LogUnit(1 * si.W, delta_unit=si.dB, kind='power', at=1)
    a = np.array([1], dtype=np.uint64) @ shifted
    b = np.array([0], dtype=np.uint64) @ si.dBW
    assert (a == b).all() and (b == a).all()


@pytest.mark.parametrize('dtype', [np.int64, np.uint64])
def test_point_array_large_integer_broadcast_tolerance(dtype: type) -> None:
    values = np.array([2**60], dtype=dtype)
    a, b = values @ si.m, values @ AffineUnit(1 * si.m)
    tolerance = np.array([0.0, 0.5, 1.0]) * si.m
    for left, right in ((a, b), (b, a)):
        result = np.isclose(left, right, rtol=0, atol=tolerance)
        np.testing.assert_array_equal(result, [False, False, True])
        np.testing.assert_array_equal(result[:1], left.isclose(right))


def test_point_array_integer_comparison_at_storage_limits() -> None:
    shifted = AffineUnit(1 * si.m)
    exact = (2**63 - 1) @ shifted
    high = np.array([2**63], dtype=np.uint64) @ si.m
    assert (exact == high).all() and (high == exact).all()
    assert not (exact == np.array([-(2**63)], dtype=np.int64) @ si.m).any()
    biggest = np.array([2**64 - 1], dtype=np.uint64)
    a, b = biggest @ shifted, biggest @ si.m
    assert (a > b).all() and (b < a).all()
    assert not np.array_equal(a, b, equal_nan=True)
    assert not np.array_equiv(a, b)
    assert not np.isclose(a, b, rtol=0, atol=0).any()
    assert not np.isclose(a, b, rtol=0, atol=0.5 * si.m).any()
    assert np.isclose(a, b, rtol=0, atol=si.m * 1).all()
    for nonfinite in (np.inf, np.nan):
        other = np.array([nonfinite]) @ si.m
        assert not np.array_equal(a, other, equal_nan=True)
        assert not a.isclose(other, abs_tol=1 * si.m).any()


@pytest.mark.parametrize('tolerance', [Fraction(1, 2), Decimal('0.5')])
def test_point_array_real_scalar_tolerance(tolerance: Fraction | Decimal) -> None:
    a, b = np.array([0.5, 1.5]) @ si.m, 100 @ si.cm
    np.testing.assert_array_equal(a.isclose(b, abs_tol=tolerance * si.m), [True, True])


def test_point_array_scaled_integer_tolerance() -> None:
    a, b = np.array([0, 200], dtype=np.uint8) @ si.cm, 0 @ si.cm
    atol = np.uint8(3) * si.m
    assert np.allclose(a, b, rtol=0, atol=atol)
    assert a.isclose(b, abs_tol=atol).all()


def test_point_array_scaled_relative_tolerance_invalid() -> None:
    point = np.array([1.0]) @ si.K
    with pytest.raises(ValueError, match='must be zero'):
        point.isclose(point, rel_tol=np.uint8(128) * (Factor(2) * si.one))


def test_point_numpy_isclose_scalar_nan() -> None:
    a, b = float('nan') @ si.dBm, Decimal('NaN') @ si.dBW
    assert np.isclose(a, b, rtol=0, atol=0, equal_nan=True)
    assert not np.isclose(a, b, rtol=0, atol=0)
    assert not np.isclose(10**400 @ si.dBm, b, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize(
    'func',
    [
        np.sum,
        np.nansum,
        np.cumsum,
        np.prod,
        np.nanprod,
        np.exp,
        np.log,
        np.sin,
        np.negative,
        np.abs,
        lambda q: np.add.reduce(q),
        lambda q: np.modf(q),
        lambda q: np.frexp(q),
        lambda q: q * 2,
    ],
)
def test_array_forbidden(func: Callable[..., object] | np.ufunc) -> None:
    with pytest.raises(TypeError):
        func(AffineQuantity(np.array([1.0, 2.0]), 'degC'))


def test_staged_write_and_fixed_point_unit() -> None:
    a = np.array([0.0, 100.0])
    q = AffineQuantity(a, 'degC')
    out = np.add(q, Quantity(1, 'K'), out=q)
    assert out is q and q.value is a
    np.testing.assert_array_equal(a, [1, 101])
    q[:] = AffineQuantity(np.array([32.0, 212.0]), imperial.degF)
    np.testing.assert_allclose(a, [0, 100])
    before = a.copy()
    for op in (
        lambda: np.subtract(q, q, out=q),
        lambda: q.__setitem__(slice(None), Quantity(1, 'K')),
        lambda: np.std(q, out=q),
    ):
        with pytest.raises((TypeError, DimensionError)):
            op()
        np.testing.assert_array_equal(a, before)
    intq = AffineQuantity(np.array([0, 100]), 'degC')
    before = intq.value.copy()
    with pytest.raises(TypeError):
        np.add(intq, Quantity(0.5, 'K'), out=intq)
    np.testing.assert_array_equal(intq.value, before)


def test_inplace_and_logarithmic_degree() -> None:
    q = AffineQuantity(np.array([0.0, 100.0]), 'degC')
    original = q
    q += Quantity(1, 'K')
    assert q is original
    before = q.value.copy()
    with pytest.raises(DimensionError):
        q -= AffineQuantity(np.array([0.0, 0.0]), 'degC')
    np.testing.assert_array_equal(q.value, before)
    log = Quantity(np.array([1.0, 2.0]), 'dB')
    with pytest.raises(DimensionError):
        np.sin(log)
    with pytest.raises(DimensionError):
        np.add(log, 1)
    np.testing.assert_array_equal(np.square(log).value, [1, 4])
    assert np.square(log).unit == Unit('dB**2')
    with pytest.raises(DimensionError):
        np.add(log, log, out=Quantity(np.zeros(2), ''))
    assert np.power(log, 2).unit == Unit('dB**2')


def test_masked_scaling_does_not_evaluate_inactive_coordinates() -> None:
    q = AffineQuantity(np.array([0.0, 1e308]), 'degC')
    right = AffineQuantity(np.array([32.0, 1e308]), imperial.degF)
    target = AffineQuantity(np.array([7.0, 8.0]), imperial.degF)
    with np.errstate(over='raise', invalid='raise'):
        np.subtract(
            right, q, where=np.array([True, False]), out=Quantity(np.zeros(2), imperial.degR)
        )
        np.add(q, Quantity(np.array([1.0, 1e308]), 'K'), where=np.array([True, False]), out=target)
    np.testing.assert_allclose(target.value, [33.8, 8.0])


def test_predicates_comparison_masks_and_extrema() -> None:
    q = LogQuantity(np.array([0.0, 20.0]), 'dBm')
    assert np.min(q).unit == LogQuantity(0, 'dBm').unit
    assert np.max(q).value == 20
    assert np.min(q, initial=LogQuantity(-1, 'dBm')).value == -1
    np.testing.assert_array_equal(Quantity(np.array([0.0, 1.0]), 'dB') == 0, [False, False])
    out = np.array([False, False])
    np.equal(q, q, out=out, where=np.array([True, False]))
    np.testing.assert_array_equal(out, [True, False])
    readonly = q.value.copy()
    readonly.flags.writeable = False
    point = LogQuantity(readonly, 'dBm')
    assert point.to('dBm').value is readonly
    assert np.isfinite(point).all()
    with pytest.raises(ValueError):
        np.add(point, Quantity(1, 'dB'), out=point)


def test_logarithmic_reduction_and_hash_semantics() -> None:
    q = Quantity(np.array([1.0, 2.0]), 'dB')
    with pytest.raises(TypeError):
        hash(q)
    assert np.sum(q).unit == si.dB
    with pytest.raises(DimensionError):
        np.sum(q, initial=1)
    product = np.prod(q)
    assert product.unit == Unit('dB**2')
    with pytest.raises(DimensionError):
        np.prod(
            Quantity(np.ones((2, 2)), 'dB'), axis=1, where=np.array([[True, True], [True, False]])
        )


def test_affine_tolerance_arrays_participate_in_broadcasting() -> None:
    left = AffineQuantity(0, 'degC')
    right = AffineQuantity(1, 'degC')
    mask = left.isclose(right, rel_tol=np.zeros(3), abs_tol=Quantity(1, 'K'))
    np.testing.assert_array_equal(mask, [True, True, True])
    with pytest.raises(ValueError):
        AffineQuantity(np.zeros(2), 'degC').isclose(
            right, rel_tol=np.zeros(3), abs_tol=Quantity(1, 'K')
        )
    # Linear complex differences remain supported; absolute coordinates are real.
    np.testing.assert_array_equal(Quantity(np.array([0j]), 'K').value_in('degC'), [0j])
    with pytest.raises(TypeError):
        AffineQuantity(np.array([0j]), 'K')


def test_array_at_matrix_separation() -> None:
    values = np.array([0.0, 100.0])
    point = values @ si.degC
    delta = values * si.degC
    assert type(point) is AffineQuantity
    assert type(delta) is Quantity
    assert point.value is values and delta.value is values
    np.testing.assert_array_equal(point.value_in(imperial.degF), [32, 212])
    np.testing.assert_array_equal(delta.value_in(imperial.degF), [0, 180])
    left = Quantity(np.eye(2), 'm')
    right = Quantity(np.eye(2), 's')
    matrix = left @ right
    assert type(matrix) is Quantity
    assert matrix.unit == Unit('m s')
    np.testing.assert_array_equal(matrix.value, np.eye(2))
    with pytest.raises(TypeError):
        left @ si.degC


@pytest.mark.parametrize('value', [np.array(0), np.float64(0), np.arange(4.0)[::2]])
def test_array_at_magnitude_identity(value: NDArray[np.generic] | np.float64) -> None:
    point = value @ si.K
    assert type(point) is AffineQuantity
    assert point.value is value
    assert point.to('K').value is value


def test_array_at_output_semantics() -> None:
    values = np.array([0.0, 100.0])
    target = AffineQuantity(np.zeros(2), imperial.degF)
    result = np.matmul(values, si.degC, out=target)
    assert result is target
    np.testing.assert_array_equal(target.value, [32, 212])
    delta_target = Quantity(np.zeros(2), imperial.degF)
    with pytest.raises(DimensionError):
        np.matmul(values, si.degC, out=delta_target)
    np.testing.assert_array_equal(delta_target.value, [0, 0])


def test_descriptor_array_projection() -> None:
    values = np.array([1.0, 2.0])
    for delta in (Quantity(values, si.degC), values * si.degC, si.degC * values):
        assert type(delta) is Quantity
        assert delta.value is values
        assert delta.unit == Unit('degC')
    point = values @ si.degC
    assert type(point) is AffineQuantity
    assert point.unit is si.degC
    assert point.value is values
    target = Quantity(np.zeros(2), 'K')
    assert np.multiply(values, si.degC, out=target) is target
    np.testing.assert_array_equal(target.value, values)
    point_target = AffineQuantity(np.zeros(2), 'degC')
    with pytest.raises(DimensionError):
        np.multiply(values, si.degC, out=point_target)
    np.testing.assert_array_equal(point_target.value, [0, 0])
