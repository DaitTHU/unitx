"""Application-owned definitions shared by the historical writer and reader.

The module and catalogue names are part of the fixture's persistence locations.
Keep these definitions unchanged when adding samples from newer writer versions.
"""

from fractions import Fraction

from unitx import AffineUnit, Quantity, Unit, UnitCatalog
from unitx.factor import Factor
from unitx.si import si


class laboratory(UnitCatalog):
    span = (Fraction(7, 3) * si.m).define('fixtureSpan')
    dial = AffineUnit(
        Quantity(Fraction(11, 2), span),
        delta_unit=Unit(span, scale=Factor(Fraction(1, 4))),
    ).define('fixtureDial')
