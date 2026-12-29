"""Read fixed historical records independently of the current encoder."""

import json
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import cast

import pytest

from unitx import AffineQuantity, AffineUnit, LogQuantity, Quantity, Registry, Unit
from unitx.exceptions import SerializationError, UnitSymbolError
from unitx.factor import Factor
from unitx.serialization import from_dict
from unitx.si import si

_FIXTURE = Path(__file__).parent / 'fixtures' / 'serialization' / 'v2-0.19.1.json'


@pytest.fixture
def historical_records() -> dict[str, object]:
    return cast(dict[str, object], json.loads(_FIXTURE.read_text(encoding='utf-8')))


def test_serialization_historical_scaled_linear(historical_records: dict[str, object]) -> None:
    restored = from_dict(historical_records['scaled_linear'])
    assert type(restored) is Quantity and type(restored.value) is Fraction
    assert restored.value == Fraction(-5, 7)
    assert restored.unit == Unit(si.cm, scale=Factor(3) ** Fraction(1, 2))
    assert restored.unit.scale**2 == Factor(3)
    assert restored.unit**2 == Unit(si.cm**2, scale=Factor(3))


def test_serialization_historical_named_affine(historical_records: dict[str, object]) -> None:
    restored = from_dict(historical_records['named_affine'])
    assert type(restored) is AffineQuantity and type(restored.value) is Decimal
    assert restored.value.as_tuple() == Decimal('20.00').as_tuple()
    assert restored.unit == si.degC
    assert restored.to_quantity(si.K).value == Decimal('293.15')


def test_serialization_historical_anonymous_affine(historical_records: dict[str, object]) -> None:
    restored = from_dict(historical_records['anonymous_affine'])
    assert type(restored) is AffineQuantity and type(restored.value) is Fraction
    assert restored.value == Fraction(5, 4)
    assert restored.unit.origin.value == Fraction(-7, 3)
    assert restored.unit.origin.unit == Unit(si.s, scale=Factor(3))
    assert restored.unit.delta_unit == Unit(si.ms, scale=Factor(7))
    assert restored.to_quantity(si.s).value == Fraction(-5593, 800)
    assert (restored + 7 * si.ms) - restored == 7 * si.ms


def test_serialization_historical_named_logarithmic(historical_records: dict[str, object]) -> None:
    restored = from_dict(historical_records['named_logarithmic'])
    assert type(restored) is LogQuantity and type(restored.value) is Decimal
    assert restored.value.as_tuple() == Decimal('20.00').as_tuple()
    assert restored.unit == si.dBm and restored.unit.kind == 'power'
    assert restored.to_quantity(si.mW).value == 100


def test_serialization_historical_anonymous_logarithmic(
    historical_records: dict[str, object],
) -> None:
    restored = from_dict(historical_records['anonymous_logarithmic'])
    assert type(restored) is LogQuantity and type(restored.value) is Fraction
    assert restored.value == Fraction(17, 2)
    assert restored.unit.reference.value == Fraction(2, 3)
    assert restored.unit.reference.unit == Unit(si.W, scale=Factor(3))
    assert restored.unit.delta_unit == Unit(si.dB, scale=Factor(2))
    assert restored.unit.at == Fraction(7, 2) and restored.unit.kind == 'power'
    assert restored.to_quantity(si.W).value == 20


def test_serialization_historical_custom_definitions(historical_records: dict[str, object]) -> None:
    from .fixtures.serialization.catalogue import laboratory

    receiver = Registry([laboratory.span, laboratory.dial])
    length = from_dict(historical_records['custom_linear'], registry=receiver)
    point = from_dict(historical_records['custom_affine'], registry=receiver)
    assert type(length) is Quantity and type(length.value) is Fraction
    assert length.value == Fraction(6, 5) and length.unit == laboratory.span
    assert length.value_in(si.m) == Fraction(14, 5)
    assert type(point) is AffineQuantity and type(point.value) is Fraction
    assert point.value == Fraction(5, 2) and point.unit == laboratory.dial
    assert point.unit.origin.value == Fraction(11, 2)
    assert point.unit.origin.unit == laboratory.span
    assert point.unit.delta_unit == Unit(laboratory.span, scale=Factor(Fraction(1, 4)))
    assert point.to_quantity(si.m).value == Fraction(343, 24)


@pytest.mark.parametrize('name', ['custom_linear', 'custom_affine'])
def test_serialization_historical_invalid_missing_definition(
    historical_records: dict[str, object], name: str
) -> None:
    receiver = Registry([si.m])
    before = receiver._bindings.copy()
    with pytest.raises(SerializationError) as caught:
        from_dict(historical_records[name], registry=receiver)
    assert isinstance(caught.value.__cause__, UnitSymbolError)
    assert receiver._bindings == before


@pytest.mark.parametrize('name', ['custom_linear', 'custom_affine'])
def test_serialization_historical_invalid_definition_identity(
    historical_records: dict[str, object], name: str
) -> None:
    from .fixtures.serialization.catalogue import laboratory

    if name == 'custom_linear':
        duplicate = (Fraction(7, 3) * si.m).define('fixtureSpan')
        receiver = Registry([duplicate])
    else:
        duplicate_coordinate = AffineUnit(
            laboratory.dial.origin, delta_unit=laboratory.dial.delta_unit
        ).define('fixtureDial')
        receiver = Registry([laboratory.span, duplicate_coordinate])
    before = receiver._bindings.copy()
    with pytest.raises(SerializationError, match='conflicts'):
        from_dict(historical_records[name], registry=receiver)
    assert receiver._bindings == before


def test_serialization_historical_fresh_process(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    script = """
import importlib.util
import json
from pathlib import Path
import sys

sys.path[:0] = sys.argv[2:]
assert importlib.util.find_spec('numpy') is None
from unitx import AffineQuantity, Quantity, Registry
from unitx.exceptions import SerializationError
from unitx.serialization import from_dict
from unitx.si import si

records = json.loads(Path(sys.argv[1]).read_text())
module = 'tests.fixtures.serialization.catalogue'
assert module not in sys.modules
receiver = Registry([si.m])
before = receiver._bindings.copy()
try:
    from_dict(records['custom_linear'], registry=receiver)
except SerializationError:
    pass
else:
    raise AssertionError('Missing application definitions were accepted.')
assert receiver._bindings == before and module not in sys.modules

from tests.fixtures.serialization.catalogue import laboratory
receiver = Registry([laboratory.span, laboratory.dial])
length = from_dict(records['custom_linear'], registry=receiver)
point = from_dict(records['custom_affine'], registry=receiver)
assert type(length) is Quantity and length.unit == laboratory.span
assert type(point) is AffineQuantity and point.unit == laboratory.dial
assert 'numpy' not in sys.modules
"""
    subprocess.run(
        [sys.executable, '-I', '-S', '-c', script, str(_FIXTURE), str(root / 'src'), str(root)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
