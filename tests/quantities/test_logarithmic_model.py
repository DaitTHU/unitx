"""Complete algebra and explicit physical boundaries of logarithmic readings."""

from __future__ import annotations

import copy
import math
import operator
import pickle
from decimal import Decimal, Inexact, Overflow, Rounded, Underflow, localcontext
from fractions import Fraction

import pytest

from unitx import (
    DIMENSIONLESS,
    AffineQuantity,
    AffineUnit,
    Dimension,
    LogQuantity,
    LogUnit,
    Quantity,
    Registry,
    Unit,
)
from unitx._numerics.conversion import compatible, convert
from unitx.exceptions import DimensionError, SerializationError
from unitx.factor import Factor, pi
from unitx.logunit import LogKind
from unitx.serialization import from_dict, to_dict
from unitx.si import si


def test_dimension_complete_and_physical_views() -> None:
    log = si.dB.dimension
    assert log != DIMENSIONLESS
    assert log.physical is DIMENSIONLESS
    assert log.as_tuple() == DIMENSIONLESS.as_tuple()
    assert log.as_dict() == {}
    assert str(log) == '1'
    assert si.dB.is_dimensionless()
    assert Quantity(1, si.dB).is_dimensionless()
    assert not compatible(si.dB, si.one)
    assert len({log, DIMENSIONLESS}) == 2
    attenuation = Unit('dB/m').dimension
    assert attenuation.physical == Dimension(L=-1)
    assert attenuation.L == -1
    assert attenuation != Dimension(L=-1)
    assert Unit('dB/Np').dimension is DIMENSIONLESS
    assert log / log is DIMENSIONLESS
    assert log**0 is DIMENSIONLESS
    assert (log ** Fraction(-1, 3)) ** -3 == log
    assert ((log * Dimension(L=1)) ** 0.1) ** 10 == log * Dimension(L=1)
    assert copy.copy(log) is log
    assert copy.deepcopy(log) is log
    assert eval(repr(log)) == log
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        assert pickle.loads(pickle.dumps(attenuation, protocol=protocol)) == attenuation


@pytest.mark.parametrize('unit', [si.dB, si.dB**2, si.dB / si.m])
def test_quantity_complete_compatibility(unit: Unit) -> None:
    plain = Unit('' if unit.is_dimensionless() else '/m')
    quantity = 1 * unit
    assert quantity.dimension.physical == plain.dimension
    assert quantity != 1 * plain
    with pytest.raises(DimensionError):
        quantity.to(plain)
    with pytest.raises(DimensionError):
        quantity + 1 * plain
    with pytest.raises(DimensionError):
        quantity.isclose(1 * plain)
    assert 0 * unit != 0 * plain
    assert {0 * unit: 'log', 0 * plain: 'physical'}[0 * unit] == 'log'


@pytest.mark.parametrize(
    ('source', 'target'),
    [
        (si.dB, si.one),
        (si.one, si.dB),
        (si.dB**2, si.dB),
        (si.dB / si.m, si.m**-1),
        (si.Np, si.one),
    ],
)
def test_quantity_invalid_logarithmic_conversion_diagnostic(source: Unit, target: Unit) -> None:
    with pytest.raises(DimensionError, match='logarithmic degrees differ') as caught:
        (1 * source).value_in(target)
    message = str(caught.value)
    assert f'unit {str(source)!r}' in message
    assert f'unit {str(target)!r}' in message
    assert 'physical dimensions match' in message


def test_log_unit_concrete_family() -> None:
    assert type(si.degC) is AffineUnit
    assert type(si.dBm) is LogUnit
    assert not isinstance(si.dBm, AffineUnit)
    assert type(20 @ si.degC) is AffineQuantity
    assert type(30 @ si.dBm) is LogQuantity
    assert not isinstance(30 @ si.dBm, AffineQuantity)
    assert not hasattr(si.degC, 'kind')
    assert not hasattr(si.dB, 'log_degree')
    assert not hasattr(si.dB.dimension, 'log_degree')
    assert Quantity(2, si.dBm).unit == Unit('dBm')
    assert (2 * si.dBm).unit == Unit('dBm')
    assert type((30 @ si.dBm) + 2 * si.dB) is LogQuantity
    assert type((30 @ si.dBm) - (0 @ si.dBW)) is Quantity
    assert type(+(30 @ si.dBm)) is LogQuantity


def test_log_quantity_explicit_physical_boundary() -> None:
    level = 30 @ si.dBm
    assert level.to_quantity(si.W) == 1 * si.W
    assert level.to(si.dBW) == 0 @ si.dBW
    assert LogQuantity.from_quantity(1 * si.W, si.dBm) == level
    assert LogQuantity.from_quantity(0 * si.W, si.dBm).value == -float('inf')
    assert (-float('inf') @ si.dBm).to_quantity(si.W).value == 0
    with pytest.raises(ValueError):
        LogQuantity.from_quantity(-1 * si.W, si.dBm)
    with pytest.raises(DimensionError):
        LogQuantity.from_quantity(1 * si.V, si.dBm)
    with pytest.raises(TypeError):
        AffineQuantity(30, si.dBm)
    with pytest.raises(TypeError):
        LogQuantity(1, si.W)
    with pytest.raises(TypeError):
        (1 @ si.W).to(si.dBm)
    with pytest.raises(TypeError):
        level.to(si.W)
    with pytest.raises(TypeError):
        AffineUnit(1 * si.W, kind='power')
    for source, target in ((si.dBm, si.W), (si.W, si.dBm), (si.degC, si.K)):
        with pytest.raises(TypeError, match='Linear conversion requires Unit'):
            convert(1, source, target)


@pytest.mark.parametrize(('kind', 'coefficient'), [('power', 10), ('amplitude', 20)])
@pytest.mark.parametrize('exponent', [-400, 400])
def test_quantity_to_log_extreme_ratios(kind: LogKind, coefficient: int, exponent: int) -> None:
    ratio = Fraction(10) ** exponent
    expected = coefficient * exponent
    for quantity in (ratio * si.one, 1.0 * (Factor(10) ** exponent * si.one)):
        assert quantity.to_log(si.dB, kind=kind).value == pytest.approx(expected)
    fractional = (3 * ratio * si.one).to_log(si.dB, kind=kind)
    assert fractional.value == pytest.approx(expected + coefficient * math.log10(3))


def test_quantity_to_log_near_unity() -> None:
    increment = Fraction(1, 10**20)
    ratio = (1 + increment) * si.one
    result = ratio.to_log(si.dB, kind='power')
    assert result.value == pytest.approx(1e-19 / math.log(10), rel=1e-15, abs=0)


@pytest.mark.parametrize(
    ('value', 'unit', 'target', 'shift'),
    [(1e307, si.W, si.dBm, 30), (math.ulp(0.0), si.mW, si.dBW, -30)],
)
def test_log_quantity_extreme_physical_input(
    value: float, unit: Unit, target: LogUnit, shift: int
) -> None:
    reading = LogQuantity.from_quantity(value * unit, target)
    assert reading.value == pytest.approx(10 * math.log10(value) + shift)
    assert reading.to_quantity(unit).value == pytest.approx(value, rel=1e-13, abs=0)


@pytest.mark.parametrize(
    ('reading', 'target', 'unit', 'expected'),
    [(3100.0, si.dBm, si.W, 1e307), (-3300.0, si.dBW, Unit('yW'), 1e-306)],
)
def test_log_quantity_extreme_physical_output(
    reading: float, target: LogUnit, unit: Unit, expected: float
) -> None:
    value = (reading @ target).to_quantity(unit)
    assert value.value == pytest.approx(expected, rel=1e-13, abs=0)


@pytest.mark.parametrize('value', [-math.ulp(0.0), -math.inf])
def test_log_quantity_invalid_negative_input(value: float) -> None:
    with pytest.raises(ValueError, match='nonnegative'):
        LogQuantity.from_quantity(value * si.mW, si.dBW)


@pytest.mark.parametrize('exponent', [-400, 400])
def test_log_quantity_extreme_reference_shift(exponent: int) -> None:
    reference = 3 * (Factor(10) ** exponent * si.W)
    level = si.dB(reference, kind='power')
    expected = 10 * (exponent + math.log10(3))
    assert (0 @ level).value_in(si.dBW) == pytest.approx(expected)
    assert (0 @ si.dBW).value_in(level) == pytest.approx(-expected)


def test_log_quantity_extreme_symbolic_scale() -> None:
    unit = pi**1000 * si.W
    level = si.dB(1 * unit, kind='power')
    expected = 10000 * math.log10(math.pi)
    reading = LogQuantity.from_quantity(1.0 * unit, si.dBW)
    assert reading.value == pytest.approx(expected)
    assert reading.to_quantity(unit).value == pytest.approx(1)
    precise = LogQuantity.from_quantity(Decimal(1) * unit, si.dBW)
    assert precise.to_quantity(unit).value == Decimal(1)
    assert (0 @ level).value_in(si.dBW) == pytest.approx(expected)
    with pytest.raises(TypeError, match='approximate'):
        (0 @ level) == (0 @ si.dBW)


def test_log_quantity_decimal_exponent_range() -> None:
    with localcontext(prec=6, Emin=-40, Emax=40):
        high = LogQuantity.from_quantity(Decimal('1e40') * si.W, si.dBm)
        low = LogQuantity.from_quantity(Decimal('1e-45') * si.mW, si.dBW)
        assert high.value == Decimal(430) and low.value == Decimal(-480)
        assert isinstance(high.value, Decimal) and isinstance(low.value, Decimal)
        assert high.to_quantity(si.W).value == Decimal('1e40')
        assert low.to_quantity(si.mW).value == Decimal('1e-45')


@pytest.mark.parametrize('inverse', [False, True])
def test_log_quantity_decimal_signals(inverse: bool) -> None:
    def convert_level() -> object:
        if inverse:
            return (Decimal(1) @ si.dBm).to_quantity(si.W)
        return LogQuantity.from_quantity(Decimal('1.0001') * si.W, si.dBm)

    with localcontext(prec=3) as context:
        context.clear_flags()
        convert_level()
        assert context.flags[Inexact] and context.flags[Rounded]
        context.clear_flags()
        context.traps[Inexact] = True
        # A trap can interrupt Decimal before it sets every rounding flag.
        # Compare with the same intermediate operation in the active runtime.
        with pytest.raises(Inexact):
            if inverse:
                Decimal(10) ** Decimal('0.1')
            else:
                Decimal(10001) / Decimal(10)
        expected = context.flags.copy()
        context.clear_flags()
        with pytest.raises(Inexact):
            convert_level()
        assert dict(context.flags) == expected


def test_log_quantity_decimal_large_exponents() -> None:
    with localcontext(prec=8, Emin=-40, Emax=40) as context:
        context.traps[Overflow] = context.traps[Underflow] = True
        for exponent in (10000, -10000):
            physical = Decimal(f'1e{exponent}') * si.W
            level = LogQuantity.from_quantity(physical, si.dBm)
            assert level.value == 10 * (exponent + 3)
            with pytest.raises(Overflow if exponent > 0 else Underflow):
                level.to_quantity(si.W)


@pytest.mark.parametrize('precision', [2, 28, 50])
def test_log_unit_defining_anchor_exactness(precision: int) -> None:
    coordinate = LogUnit(1 * si.W, at=1, delta_unit=si.dB, kind='power')
    with localcontext() as context:
        context.prec = precision
        assert coordinate.reference == 1 * si.W
        assert coordinate.at == 1
        assert (Decimal(1) @ coordinate).to_quantity(si.W).value == Decimal(1)
        assert LogQuantity.from_quantity(Decimal(1) * si.W, coordinate).value == Decimal(1)
        assert (Decimal(1) @ coordinate).to(si.dBm).value == Decimal(30)
        assert Decimal(1) @ coordinate == 30 @ si.dBm
        for restored in (
            pickle.loads(pickle.dumps(coordinate)),
            eval(repr(coordinate)),
            from_dict(to_dict(coordinate)),
        ):
            assert restored == coordinate
            assert hash(restored) == hash(coordinate)
            assert restored.reference == 1 * si.W
            assert restored.at == 1
            assert (Decimal(1) @ restored).to_quantity(si.W).value == Decimal(1)


def test_log_unit_definition_does_not_evaluate_origin() -> None:
    coordinate = LogUnit(1 * si.W, at=10**6, delta_unit=si.dB, kind='power')
    assert (10**6 @ coordinate).to_quantity(si.W) == 1 * si.W
    assert from_dict(to_dict(coordinate)) == coordinate


def test_log_unit_anchor_identity_retains_exact_definition() -> None:
    coordinate = LogUnit(1 * si.W, at=1, delta_unit=si.dB, kind='power')
    approximated = LogUnit(coordinate.origin, delta_unit=si.dB, kind='power')
    assert coordinate != approximated
    assert len({coordinate, approximated}) == 2


@pytest.mark.parametrize('precision', [2, 8, 28])
def test_log_quantity_decimal_domains(precision: int) -> None:
    with localcontext() as context:
        context.prec = precision
        level = Decimal('30') @ si.dBm
        assert level.to_quantity(si.W).value == Decimal(1)
        assert isinstance(level.to_quantity(si.W).value, Decimal)
        assert LogQuantity.from_quantity(Decimal(1) * si.W, si.dBm).value == Decimal(30)
        assert (level - Decimal(0) @ si.dBW).value == Decimal(0)
        exact = (2**60 + 1) @ si.dBm
        assert exact != float(2**60 + 1) @ si.dBm


@pytest.mark.parametrize('kind', ['power', 'amplitude'])
def test_log_unit_registry_reconstruction(kind: LogKind) -> None:
    coordinate = LogUnit(1 * si.W, delta_unit=si.dB, kind=kind).define('privateLevel')
    registry = Registry([coordinate])
    point = LogQuantity(Fraction(3, 2), registry.parse('privateLevel'))
    assert type(point.unit) is LogUnit
    for value in (point, coordinate):
        assert pickle.loads(pickle.dumps(value)) == value
        assert from_dict(to_dict(value), registry=registry) == value
    record = to_dict(point)
    record['type'] = 'affine_quantity'
    with pytest.raises(SerializationError):
        from_dict(record, registry=registry)


def test_numpy_complete_dimension_writes() -> None:
    np = pytest.importorskip('numpy')
    target = Quantity(np.array([1.0, 2.0]), si.dB)
    saved = target.value.copy()
    for operation in (
        lambda: target.__setitem__(slice(None), Quantity(np.array([3.0, 4.0]), si.one)),
        lambda: np.add(target, target, out=Quantity(np.empty(2), si.one)),
    ):
        with pytest.raises(DimensionError):
            operation()
        np.testing.assert_array_equal(target.value, saved)
    for function in (np.exp, np.sin):
        with pytest.raises(DimensionError):
            function(target)
    assert np.var(target).dimension == si.dB.dimension**2


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize(('unit', 'target', 'shift'), [(si.W, si.dBm, 30), (si.mW, si.dBW, -30)])
def test_log_quantity_numpy_physical_range(
    dtype: str, unit: Unit, target: LogUnit, shift: int
) -> None:
    np = pytest.importorskip('numpy')
    limits = np.finfo(dtype)
    values = np.array([limits.max, limits.smallest_subnormal, 1, 0, np.inf, np.nan], dtype=dtype)
    expected = [10 * math.log10(float(x)) + shift for x in values[:3]]
    with np.errstate(all='raise'):
        reading = LogQuantity.from_quantity(values * unit, target)
        scalar = LogQuantity.from_quantity(Quantity(values[0], unit), target)
    assert reading.dtype == np.dtype(dtype)
    assert isinstance(scalar.value, np.dtype(dtype).type)
    np.testing.assert_allclose(reading.value, [*expected, -np.inf, np.inf, np.nan], rtol=2e-7)


def test_log_quantity_numpy_integer_scaling() -> None:
    np = pytest.importorskip('numpy')
    values = np.array([1, 2, 255], dtype=np.uint8)
    result = LogQuantity.from_quantity(values * si.W, si.dBm)
    np.testing.assert_allclose(result.value, 10 * np.log10(values.astype(float)) + 30)
    coarse = LogUnit(1 * si.W, delta_unit=Factor(100) * si.dB, kind='power')
    level = np.array([30], dtype=np.uint8) @ coarse
    np.testing.assert_allclose(level.to_quantity(si.W).value, [1e300])


@pytest.mark.parametrize(
    ('dtype', 'at', 'readings'),
    [('uint8', 10, [1, 200]), ('int8', -100, [5, 120]), ('uint64', 2**63, [2**63 - 1, 2**63 + 1])],
)
def test_log_quantity_numpy_integer_anchor(dtype: str, at: int, readings: list[int]) -> None:
    np = pytest.importorskip('numpy')
    level = LogUnit(1 * si.W, delta_unit=si.dB, kind='power', at=at)
    expected = [10 ** ((reading - at) / 10) for reading in readings]
    values = np.array(readings, dtype=dtype)
    with np.errstate(all='raise'):
        result = (values @ level).to_quantity(si.W)
        scalar = (values[0] @ level).to_quantity(si.W)
    np.testing.assert_allclose(result.value, expected)
    assert scalar.value == pytest.approx(expected[0])


@pytest.mark.parametrize(('dtype', 'exponent'), [('float32', 37), ('float64', 307)])
def test_log_quantity_numpy_extreme_physical_output(dtype: str, exponent: int) -> None:
    np = pytest.importorskip('numpy')
    readings = np.array([10 * (exponent + 3), 30, 0, np.nan, np.inf, -np.inf], dtype=dtype)
    with np.errstate(all='raise'):
        result = (readings @ si.dBm).to_quantity(si.W)
        scalar = (readings[0] @ si.dBm).to_quantity(si.W)
    assert result.dtype == np.dtype(dtype)
    assert isinstance(scalar.value, np.dtype(dtype).type)
    np.testing.assert_allclose(result.value, [10.0**exponent, 1, 1e-3, np.nan, np.inf, 0])


def test_log_quantity_invalid_negative_numpy_input() -> None:
    np = pytest.importorskip('numpy')
    values = np.array([1.0, -math.ulp(0.0)])
    with np.errstate(all='raise'), pytest.raises(ValueError, match='nonnegative'):
        LogQuantity.from_quantity(values * si.mW, si.dBW)


def test_numpy_log_quantity_storage_and_family() -> None:
    np = pytest.importorskip('numpy')
    raw = np.array([0.0, 20.0, 30.0])
    point = raw @ si.dBm
    assert type(point) is LogQuantity
    assert point.value is raw
    assert type(point[:2]) is LogQuantity
    assert type(point.T) is LogQuantity
    assert type(point.flatten()) is LogQuantity
    assert type(np.mean(point)) is LogQuantity
    assert type(np.std(point)) is Quantity
    restored = LogQuantity.from_quantity(point.to_quantity(si.W), si.dBm)
    np.testing.assert_allclose(restored.value, raw)
    point[:] = LogQuantity(np.array([-30.0, -10.0, 0.0]), si.dBW)
    np.testing.assert_allclose(raw, [0, 20, 30])
    saved = raw.copy()
    affine = AffineQuantity(np.array([1.0, 2.0, 3.0]), si.W)
    for operation in (
        lambda: point.__setitem__(slice(None), affine),
        lambda: np.add(point, 1 * si.dB, out=affine),
        lambda: operator.iadd(point, 1 * si.W),
    ):
        with pytest.raises(DimensionError):
            operation()
        np.testing.assert_array_equal(raw, saved)
    with pytest.raises(TypeError):
        np.asarray(point)
