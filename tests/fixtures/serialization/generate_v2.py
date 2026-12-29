"""Explicitly regenerate the v0.19.1 samples with the historical writer only."""

import hashlib
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from unitx import AffineQuantity, AffineUnit, LogQuantity, LogUnit, Quantity, Unit, serialization
from unitx.factor import Factor
from unitx.si import si

from .catalogue import laboratory


def main() -> None:
    writer = Path(serialization.__file__)
    digest = hashlib.sha256(writer.read_bytes()).hexdigest()
    if digest != '3ff798597e407b9690fe75d4212d0f3e0b79e2075f434b41cbfd1ff2ca1a70d0':
        error_message = 'Generate these records with the unchanged v0.19.1 source, not the reader.'
        raise RuntimeError(error_message)
    affine = AffineUnit(
        Quantity(Fraction(-7, 3), Unit('s', scale=Factor(3))),
        delta_unit=Unit('ms', scale=Factor(7)),
    )
    logarithmic = LogUnit(
        Quantity(Fraction(2, 3), Unit('W', scale=Factor(3))),
        delta_unit=Unit('dB', scale=Factor(2)),
        kind='power',
        at=Fraction(7, 2),
    )
    values = {
        'scaled_linear': Quantity(Fraction(-5, 7), Unit('cm', scale=Factor(3) ** Fraction(1, 2))),
        'named_affine': AffineQuantity(Decimal('20.00'), si.degC),
        'anonymous_affine': AffineQuantity(Fraction(5, 4), affine),
        'named_logarithmic': LogQuantity(Decimal('20.00'), si.dBm),
        'anonymous_logarithmic': LogQuantity(Fraction(17, 2), logarithmic),
        'custom_linear': Quantity(Fraction(6, 5), laboratory.span),
        'custom_affine': AffineQuantity(Fraction(5, 2), laboratory.dial),
    }
    records = {name: serialization.to_dict(value) for name, value in values.items()}
    assert all(record['version'] == 2 for record in records.values())
    text = json.dumps(records, indent=2, sort_keys=True, allow_nan=False) + '\n'
    assert '"uuid"' not in text
    Path(__file__).with_name('v2-0.19.1.json').write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
