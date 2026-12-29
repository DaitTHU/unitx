# Direct array methods

For NumPy magnitudes, Quantity, AffineQuantity and LogQuantity provide
`reshape`, `ravel`, `copy`, `transpose`, `squeeze`, `diagonal`, `mean`, `std`,
`var`, `min` and `max`. Linear Quantities also provide `conj`, `sum` and
`cumsum`. Mean preserves a point's coordinate, standard deviation returns
its difference unit, and variance returns the square of that difference unit.
Logarithmic statistics operate on readings; convert to physical values explicitly
before averaging power or amplitude.

`reshape((m, n))` and `reshape(m, n)` accept `order='C'/'F'/'A'` and
`copy=None/True/False`, following NumPy's view/copy rules. `ravel` accepts
`C/F/A/K` and copies only when needed. `copy(order='C')` creates independent
ndarray storage, including for a NumPy scalar. Its C default follows
[ndarray.copy](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.copy.html);
`np.copy(q)` keeps NumPy's K default. Native reshape of a NumPy scalar to `()`
can remain a NumPy scalar; ndarray input remains ndarray with the same dtype.
Python scalar magnitudes require the scalar APIs or explicit array construction.

`transpose()` reverses the axes; `transpose((2, 0, 1))` and
`transpose(2, 0, 1)` select a permutation. Axis inputs are positional.
`squeeze(axis=None)` removes all length-one axes, or only the selected integer
or tuple of axes. Both retain the complete unit, coordinate family and dtype,
and share storage for ndarray inputs. A fully squeezed ndarray remains a
zero-dimensional ndarray; a NumPy scalar remains a NumPy scalar. Invalid
axes raise native NumPy errors without changing the input.

`diagonal(offset=0, axis1=0, axis2=1)` takes a diagonal along two axes,
retaining the complete unit or coordinate. NumPy puts the diagonal axis last.
The result follows `np.diagonal`'s view and writeability rules. Use `.copy()`
for independent, writable storage.

`conj()` applies `np.conjugate` to the magnitude. The unit stays unchanged.
`cumsum(axis=None, dtype=None, out=None)` accumulates along one axis, or
flattens the input first if the axis is omitted. The result keeps the input
unit unless a compatible `out` specifies another unit. The accumulator follows
NumPy's integer promotion and explicit `dtype` rules.

Sum, mean, std and var accept `axis`, `dtype`, `out`, `keepdims` and `where`. Sum also
accepts a compatible `initial` (bare zero is the additive identity); std and var
support `ddof`, `correction` and a compatible precomputed `mean`. These use
the existing [statistics](statistics.md) and
[fixed-unit output](writes.md#output-buffers) rules, including returning
the original out object and staging writes. Numerical result dtypes follow
NumPy; a reduction need not preserve the input dtype or ndarray storage.
Min and max accept `axis`, `out`, `keepdims`, `initial` and `where`, without a
`dtype` argument. An explicit initial must carry a compatible unit or the same
point family; even bare zero is rejected. Empty reductions need an initial,
and masked reductions follow NumPy's initial requirement. Extrema retain the
point family. Complex variance uses NumPy's real squared-absolute deviations
by default, rather than retaining the input's complex dtype.

Direct methods retain the wrapper in static types; general NumPy function
inference still has the [documented limits](../typing.md#numpy-magnitude-types).

```python
import numpy as np
from unitx import Quantity

samples = Quantity(np.arange(6.0), 'm').reshape(2, 3)
np.testing.assert_allclose(samples.mean(axis=1).value, [1, 4])
assert samples.sum(initial=Quantity(100, 'cm')) == Quantity(16, 'm')
assert np.shares_memory(samples.ravel().value, samples.value)
assert not np.shares_memory(samples.copy().value, samples.value)
channels = samples.reshape(2, 1, 3).transpose(2, 0, 1).squeeze(-1)
np.testing.assert_array_equal(channels.value, samples.value.T)
assert np.trapezoid(np.array([1.0, 2, 3]), dx=Quantity(2, 's')) == Quantity(8, 's')
```

For complex samples arranged in columns, the diagonal of the Gram matrix
contains the sum of squared magnitudes for each column.

```python
signals = Quantity(np.array([[1j, 2], [3, -1j]]), 'V')
gram = signals.conj().T @ signals
squared_norms = gram.diagonal().copy()
running = (abs(signals) ** 2).cumsum(axis=0)
np.testing.assert_allclose(squared_norms.value_in('V**2'), [10, 5])
np.testing.assert_allclose(running[-1].value, squared_norms.value)
```

[NumPy overview](../numpy.md) · [Type hints](../typing.md)
