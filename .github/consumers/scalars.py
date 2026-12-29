"""Check the installed wheel before optional NumPy is installed."""

import json
import os
import pickle
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from importlib import import_module
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
from typing import Final, assert_type

import unitx
from unitx import (
    AffineQuantity,
    LogQuantity,
    LogUnit,
    Quantity,
    Registry,
    Unit,
    UnitCatalog,
    math,
    statistics,
    time,
)
from unitx.cgs import cgs, emu, esu, gaussian, hl
from unitx.exceptions import ImplicitConversionError, UnitOperationError, UnitxError
from unitx.factor import Factor
from unitx.imperial import imperial, us
from unitx.information import information
from unitx.quantity import quantity as decimal_quantity
from unitx.scipy import simpson
from unitx.serialization import from_dict, to_dict
from unitx.si import SI, si
from unitx.testing import assert_allclose
from unitx.unitdefinition import PrefixFamily, PrefixPolicy

installed = distribution('unitx')
package_root = Path(str(installed.locate_file('unitx')))
assert installed.version == os.environ['EXPECTED_VERSION']
assert Path(unitx.__file__).resolve() == (package_root / '__init__.py').resolve()
assert (package_root / 'py.typed').is_file()
assert (package_root / 'quantity.pyi').is_file()
assert find_spec('numpy') is None
assert import_module('unitx.math') is math
assert import_module('unitx.time') is time
assert callable(simpson)
assert callable(assert_allclose)
assert import_module('unitx.statistics') is statistics
average = statistics.mean([1 * si.m, 200 * si.cm, 3 * si.m])
assert_type(average, Quantity[int | float | Fraction | Decimal])
assert average == 2 * si.m
assert statistics.fmean([20 @ si.degC, 30 @ si.degC]) == 25 @ si.degC
assert statistics.variance([1 * si.m, 2 * si.m, 3 * si.m]) == 1 * si.m**2
assert statistics.pvariance([20 @ si.degC, 30 @ si.degC]) == 25 * si.K**2
assert statistics.stdev([1 * si.m, 2 * si.m, 3 * si.m]) == 1 * si.m
assert statistics.pstdev([20 @ si.degC, 30 @ si.degC]) == 5 * si.K
assert statistics.covariance([1 * si.m, 2 * si.m], [1 * si.s, 3 * si.s]) == 1 * si.m * si.s
assert statistics.correlation([1, 2, 3], [20 @ si.degC, 30 @ si.degC, 40 @ si.degC]).value == 1
assert_type(SI.re, Quantity[Decimal])
assert_type(SI.c**2, Quantity[int])
assert type(SI.re.value) is Decimal

impedance = (1 + 2j) * si.ohm
impedance_record = to_dict(impedance)
assert impedance_record['version'] == 3
restored_impedance = from_dict(json.loads(json.dumps(impedance_record, allow_nan=False)))
assert isinstance(restored_impedance, Quantity)
assert type(restored_impedance.value) is complex
assert restored_impedance == impedance

assert_type(information.MiB, Unit)
assert_type(information.QiB, Unit)
assert_type(3 * information.MiB, Quantity[int])
assert (1 * information.QiB).value_in(information.B) == 2**100
assert (1 * information.MB).value_in(information.B) == 10**6
assert information.unit('kibibyte') == information.KiB
assert Unit('B') == si.B
assert si.turn is si.cycle
assert (1 * si.cycle).value_in(si.deg) == 360
assert (1 * si.ppm).value_in(si.one) == Fraction(1, 10**6)
assert_type(si.Ci, Unit)
assert_type(si.uCi, Unit)
assert_type(si.mmHg, Unit)
assert_type(si.Torr, Unit)
assert_type(Unit.from_unicode('㏖'), Unit)
assert Unit.from_unicode('㏖') == si.mol
assert Unit.from_unicode('㎏/㎡') == si.kg / si.m**2
assert Unit.from_unicode('㏊') == si.ha
assert (10000 * si.a).compact().unit == si.ha
assert_type(si.kt, Unit)
assert_type(si.Mt, Unit)
assert_type(si.Gt, Unit)
assert_type(si.kn, Unit)
assert_type(imperial.kn, Unit)
assert (1 * si.kt).value_in(si.kg) == 10**6
assert (1 * si.Gt).to(si.t).value == 10**9
assert Unit('nt') == si.nt
assert si.kn is si.knot
assert (1000 * si.t).compact().unit == si.kt
assert (1 * si.mmHg).value_in(si.Pa) == Fraction('133.322387415')
assert (1 * us.inHg).value_in(si.mmHg) == Fraction('25.4')
assert (760 * si.Torr).value_in(si.atm) == 1
assert 1 * si.Torr < 1 * si.mmHg
assert_type(si.a_j, Unit)
assert_type(si.a_t, Unit)
assert_type((1.0 * si.uCi).to(si.Bq), Quantity[float])
assert (1 * si.uCi).value_in(si.Bq) == 37000
assert (1 * si.Bq).value_in(si.Ci) == Fraction(1, 37000000000)
assert Unit('microcurie') == si.uCi
assert si.yr is si.a_j
assert (1 * si.mo_j).value_in(si.s) == 2629800
assert (1 * si.Myr).value_in(si.yr) == 10**6
assert (1 * si.a_c).value_in(si.s) == 31536000
assert (1 * si.a_g).value_in(si.s) == 31556952
assert (1 * si.a_t).value_in(si.s) == Decimal('31556925.216')
assert (1 * si.a_s).value_in(si.s) == Decimal('31558149.7635456')
assert from_dict(to_dict(si.a_t)) == si.a_t
assert pickle.loads(pickle.dumps(si.a_j)) == si.yr
assert (1 * si.Jy).value_in(si.W / si.m**2 / si.Hz) == Fraction(1, 10**26)
assert pickle.loads(pickle.dumps(information.MiB)) == information.MiB
information_registry = Registry((information.B,))
assert from_dict(to_dict(3 * information.MiB), registry=information_registry) == 3 * information.MiB
prefix_policy: PrefixPolicy = {'octet': PrefixFamily.ALL, 'sample byte': True}
restricted = Registry(prefixable='kMG')
span = restricted.define(si.m, 'span', 'survey span')
assert_type(span, Unit)
assert restricted.parse('Mspan') == restricted.parse('[megasurvey span]')
assert (1000 * span).compact().unit == restricted.parse('kspan')
private_information = Registry()
octet = private_information.define(si.one, 'octet', 'sample byte', prefixable=prefix_policy)
assert_type(octet, Unit)
assert private_information.parse('Kioctet').factor == 1024 * octet.factor
assert private_information.parse('[kilosample byte]').factor == 1000 * octet.factor

distance = Quantity(Decimal('1.25'), si.m)
assert_type(distance.to(si.cm), Quantity[Decimal])
assert distance.value_in(si.cm) == Decimal(125)
assert Quantity(1, si.cm).value_in(si.m) == Fraction(1, 100)
assert_type(Quantity(Decimal('25'), si.percent).n, Decimal)
assert Quantity(Decimal('25'), si.percent).n == Decimal('0.25')
assert (1 * si.km / si.m).n == 1000
assert_type(distance.to_base(), Quantity[Decimal])
assert distance.to_base().value == Decimal('1.25')
assert (1 * si.J).to_base().unit == si.kg * si.m**2 / si.s**2
assert_type(distance.simplify(), Quantity[Decimal])
assert (1 * si.cm * si.m**2).simplify().value == Fraction(1, 100)
assert_type(distance.compact(), Quantity[Decimal])
assert Quantity(Fraction(1, 10**9), si.m**3).compact().unit == si.mm**3
assert_type(distance.as_pair(), tuple[Decimal, Unit])
assert distance.as_pair()[0] is distance.value
assert 2 * Unit(si.m, scale=Factor(3)) == 6 * si.m

assert (1 * cgs.erg).value_in(si.J) == Fraction(1, 10**7)
charge = gaussian.convert(1 * si.C, gaussian.statC)
assert_type(charge, Quantity[int | Fraction | float])
assert abs(gaussian.convert(charge, si.C).value - 1) < 1e-15
assert_type(si.em.k1, Quantity[float])
assert_type(gaussian.em.k2, Quantity[float])
assert isinstance(si.c, Unit) and si.em.c == 1 * si.c
assert gaussian.em.c is si.em.c
assert issubclass(gaussian, cgs) and gaussian.dyn is cgs.dyn
assert gaussian.unit('erg/statC') == cgs.erg / gaussian.statC
assert from_dict(to_dict(gaussian.statC), registry=Registry([gaussian.statC])) == gaussian.statC
assert pickle.loads(pickle.dumps(gaussian.G)) == gaussian.G
for catalogue, charge_unit in ((esu, esu.statC), (emu, emu.abC), (hl, hl.charge)):
    converted = catalogue.convert(1 * si.C, charge_unit)
    assert_type(converted, Quantity[int | Fraction | float])
    assert abs(catalogue.convert(converted, si.C).value - 1) < 1e-15
    assert catalogue.unit(charge_unit.expression()) == charge_unit
    assert pickle.loads(pickle.dumps(charge_unit)) == charge_unit
    assert from_dict(to_dict(charge_unit), registry=Registry([charge_unit])) == charge_unit

distance_float = 3.0 * si.m
duration_float = 2.0 * si.s
speed_float = distance_float / duration_float
assert_type(speed_float, Quantity[float])
assert_type(2 * speed_float, Quantity[float])
assert_type(speed_float**2, Quantity[float])
assert type(speed_float.value) is float and speed_float.value == 1.5
converted_float = speed_float.to(si.km / si.h).astype(float)
assert_type(converted_float, Quantity[float])
assert abs(converted_float.value - 5.4) < 1e-12
assert_type(distance_float + distance_float, Quantity[float])
assert_type(1 - (1.0 * si.one), Quantity[float])
constant_mixed = 0.5 * SI.e
assert_type(constant_mixed, Quantity[float])
assert type(constant_mixed.value) is float and constant_mixed.value == 8.01088317e-20
constant_float = SI.e.astype(float)
assert_type(constant_float, Quantity[float])
assert type(constant_float.value) is float and constant_float.unit == SI.e.unit

root = math.sqrt(9 * si.m**2)
assert_type(root, Quantity[float])
assert root == 3 * si.m
assert math.sin(90 * si.deg).value == 1.0
assert math.hypot(3 * si.m, 400 * si.cm) == 5 * si.m
assert_type(math.exp(1j), Quantity[complex])
assert_type(math.conj(2 + 3j), Quantity[complex])
assert math.conj(Quantity(2 + 3j, si.m)).value == 2 - 3j

stamp = time.time()
start = time.perf_counter()
elapsed = time.perf_counter() - start
assert_type(stamp, AffineQuantity[int])
assert_type(start, AffineQuantity[int])
assert_type(elapsed.unit, Unit)
assert type(stamp.value) is int and stamp.unit.delta_unit == si.ns
assert type(elapsed.value) is int and elapsed.unit == si.ns and elapsed.value >= 0
local_zone = timezone(timedelta(hours=8))
instant = datetime(2000, 1, 1, 12, 34, 56, 123456, tzinfo=local_zone)
point = time.from_datetime(instant)
assert_type(point, AffineQuantity[int])
assert_type(time.to_datetime(point), datetime)
utc_instant = time.to_datetime(point)
local_instant = time.to_datetime(point, tz=local_zone)
assert utc_instant == instant and utc_instant.tzinfo is timezone.utc
assert local_instant == instant and local_instant.tzinfo is local_zone
assert time.to_datetime(AffineQuantity(1500, si.ns)) == datetime(
    1970, 1, 1, 0, 0, 0, 2, tzinfo=timezone.utc
)
duration = time.from_timedelta(timedelta(microseconds=123456))
assert_type(duration, Quantity[int])
assert duration == 123456 * si.us
assert time.to_timedelta(Quantity(Decimal('0.0000015'), si.s)) == timedelta(microseconds=2)

celsius = 20 @ si.degC
level = 30 @ si.dBm
assert_type(celsius, AffineQuantity[int])
assert_type(level, LogQuantity[int])
assert_type(level.as_pair(), tuple[int, LogUnit])
assert celsius.to_quantity(si.K) == Fraction(5863, 20) * si.K
assert (32 @ imperial.degF).to(si.degC) == 0 @ si.degC
assert level.to_quantity(si.W) == 1 * si.W
assert LogQuantity.from_quantity(1 * si.W, si.dBm) == level
assert_type(si.dB(si.V), LogUnit)
assert si.dB(si.mW) is si.dBm
assert Unit('decibel')(si.V) is si.dBV
millivolt_level = Decimal(20) @ si.dB(si.mV)
assert_type(millivolt_level, LogQuantity[Decimal])
assert millivolt_level.to_quantity(si.mV).value == Decimal(10)

registry = Registry([si.m])
with registry.defining():
    span = (2 * si.m).define('installedSpan')


class laboratory(UnitCatalog, units=(span,)):
    length: Final = span


assert_type(laboratory.unit('installedSpan'), Unit)
assert laboratory.unit('installedSpan') == span
quantity = 3 * span
assert from_dict(to_dict(quantity), registry=registry) == quantity
for value in (quantity, celsius, level):
    assert pickle.loads(pickle.dumps(value)) == value
assert 'numpy' not in sys.modules
assert 'sympy' not in sys.modules
assert 'scipy' not in sys.modules
assert 'matplotlib' not in sys.modules

# The sibling stub must retain the module-level Decimal factory.
assert_type(decimal_quantity(1.25, si.m), Quantity[Decimal])
assert decimal_quantity(1.25, si.m).value == Decimal('1.25')

assert issubclass(UnitOperationError, TypeError)
assert issubclass(UnitOperationError, UnitxError)
assert issubclass(ImplicitConversionError, UnitOperationError)
try:
    _ = (20 @ si.degC) * 2
except UnitOperationError as error:
    assert isinstance(error, TypeError)
else:
    error_message = 'Multiplying a coordinate point must fail.'
    raise AssertionError(error_message)

# Public annotations do not import optional NumPy into a scalar installation.
from unitx.typing import Array, Magnitude, Scalar  # noqa: E402


def public_quantity[T: Magnitude](value: T) -> Quantity[T]:
    return Quantity(value, si.m)


assert_type(public_quantity(1), Quantity[int])
assert Scalar.__name__ == 'Scalar' and Array.__name__ == 'Array'
assert 'numpy' not in sys.modules

# Half-turn functions and scientific float conversion inference work without NumPy.

assert math.sinpi(1).value == 0.0
assert math.cospi(0.5).value == 0.0
assert_type(Quantity(1.25, si.m).to(si.cm), Quantity[float])
assert_type(Quantity(1.25, si.m).value_in(si.cm), float)
