# Array storage with explicit metadata

Store each numeric array under a field name in one `.npz` archive. Use the
same name in a JSON object holding the complete unit or coordinate for that
field. NumPy preserves the stored values, shapes and dtypes. The
[unitx records](serialization.md) preserve the unit scales, coordinate
origins, physical references and logarithmic conventions.

## Save a frequency sweep

This instrument records two complex voltage channels, the temperature and
the input power level at three frequencies. The archive reserves the name
`metadata` for the JSON text. All other entries are numeric arrays.

```python
import io
import json

import numpy as np
from unitx import AffineQuantity, AffineUnit, LogQuantity, LogUnit, Quantity, Unit
from unitx.serialization import from_dict, to_dict
from unitx.si import si

sweep = {
    'frequency': Quantity(np.array([1.0, 2.0, 4.0]), si.kHz),
    'voltage': Quantity(np.array([[1j, 2, 3 - 4j], [2j, 4, 6 - 8j]], dtype=np.complex64), si.mV),
    'temperature': AffineQuantity(np.array([20.0, 20.5, 21.0], dtype=np.float32), si.degC),
    'level': LogQuantity(np.array([-10.0, -5.0, 0.0]), si.dBm),
}
values = {name: q.value for name, q in sweep.items()}
records = {name: to_dict(q.unit) for name, q in sweep.items()}
archive = io.BytesIO()  # A file path also works.
np.savez(archive, metadata=json.dumps(records, allow_nan=False, sort_keys=True), **values)
```

## Check the fields and restore the readings

Define the expected fields independently of the archive. The reference units
below specify the family and physical dimension each field must have.
For example, the frequency can be stored in kHz or Hz. A temperature
difference in K cannot replace an absolute temperature, even though the
dimensions agree. A power level also needs the expected logarithmic convention.

```python
expected = {
    'frequency': (si.Hz, np.float64, (3,)),
    'voltage': (si.V, np.complex64, (2, 3)),
    'temperature': (si.degC, np.float32, (3,)),
    'level': (si.dBW, np.float64, (3,)),
}
families = {Unit: Quantity, AffineUnit: AffineQuantity, LogUnit: LogQuantity}


def read_sweep(saved):
    if set(saved) != expected.keys() | {'metadata'}:
        error_message = 'Unexpected archive fields.'
        raise ValueError(error_message)
    records = json.loads(saved['metadata'].item())
    if not isinstance(records, dict) or records.keys() != expected.keys():
        error_message = 'Unit records must match the array names.'
        raise ValueError(error_message)

    restored = {}
    for name, (reference, dtype, shape) in expected.items():
        unit = from_dict(records[name])
        if type(unit) is not type(reference) or unit.dimension != reference.dimension:
            error_message = f'Unexpected unit family or dimension for {name}.'
            raise ValueError(error_message)
        if isinstance(unit, LogUnit) and unit.kind != reference.kind:
            error_message = f'Unexpected logarithmic convention for {name}.'
            raise ValueError(error_message)
        data = saved[name]
        if data.dtype != dtype or data.shape != shape:
            error_message = f'Unexpected dtype or shape for {name}.'
            raise ValueError(error_message)
        restored[name] = families[type(unit)](data, unit)
    return restored


archive.seek(0)
with np.load(archive, allow_pickle=False) as saved:
    restored = read_sweep(saved)

for name, original in sweep.items():
    result = restored[name]
    assert type(result) is type(original)
    assert result.unit == original.unit
    np.testing.assert_array_equal(result.value, original.value, strict=True)

np.testing.assert_allclose(restored['frequency'].value_in(si.Hz), [1000, 2000, 4000])
np.testing.assert_allclose(restored['level'].value_in(si.dBW), [-40, -35, -30])
```

Loading performs no unit conversion. The final two lines explicitly request
different units after the archive has closed. Memory layout, shared views
and custom subclasses are outside this recipe.

For custom units/coordinates, load the matching definitions first and supply
`registry=your_registry` to `from_dict`. The scalar record checks definition
identity and meaning. Storing only `unit.symbol` would lose this guarantee.
See [registry requirements](serialization.md#registry-requirements) for missing
or conflicting definitions. Anonymous coordinates retain their complete mapping
under the same prerequisites for their referenced units. Keep `allow_pickle=False`
and avoid object arrays. For external files, enforce size limits before loading
arrays. The example checks shapes after the arrays are in memory.

Keep the scalar schema version in the JSON. Applications extending this archive
layout should version their own envelope separately, and record the unitx,
NumPy and constant-data versions needed to reproduce calculations. NumPy storage
and [unitx record compatibility](compatibility.md#data-and-reconstruction) are
separate contracts.

## Write a large array in blocks

Choose the file's unit once. A plain ndarray view of the memory map shares
its storage, so indexed Quantity writes convert each block into the file's
unit. Keep the original memory map to flush writes.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    path = Path(directory) / 'voltage.npy'
    mapped = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64, shape=(4,))
    voltage = Quantity(np.asarray(mapped), si.V)
    voltage[:2] = np.array([250.0, 1500.0]) * si.mV
    voltage[2:] = np.array([2.0, 3.0]) * si.V
    mapped.flush()
    del voltage, mapped
    np.testing.assert_array_equal(np.load(path), [0.25, 1.5, 2.0, 3.0])
```

A `.npy` file stores the numerical values, shape and dtype. Before deleting the
wrapper, save `to_dict(voltage.unit)` alongside the file. You can also specify
the unit in the application's file format.
