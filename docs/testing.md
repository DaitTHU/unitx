# Numerical assertions with units

`unitx.testing.assert_allclose` compares two linear Quantities with NumPy's
numerical assertion diagnostics. NumPy loads when the function is called;
install `unitx[numpy]` to use it.

```python
import numpy as np
from unitx.si import si
from unitx.testing import assert_allclose

measured = np.array([1.0, 2.0]) * si.m
reference = np.array([100.01, 199.99]) * si.cm
assert_allclose(measured, reference, rtol=0, atol=0.2 * si.mm)
```

Both inputs must be linear Quantities with supported Python numerical scalars,
NumPy scalars or plain numeric ndarrays. Compatible units convert to the
`actual` input's complete unit. Inputs and tolerances enter a floating domain
before unit conversion to avoid integer wraparound during scaling or
subtraction. Large integers, Fraction and Decimal inputs can lose precision.
Complex and extended-precision inputs retain their numerical domain.

The keyword arguments are `rtol=1e-7`, `atol=0`, `equal_nan=True` and
`err_msg=''`. Tolerances must be finite, nonnegative real scalars. Relative
tolerance is dimensionless and can carry a dimensionless unit. A nonzero
absolute tolerance for dimensional quantities must carry compatible units;
bare zero is allowed. Bare absolute tolerances for dimensionless quantities
are coherent values, even when the quantities use percent or another scale.

The comparison uses NumPy's asymmetric rule, with the second input as the
relative reference. Shapes must agree unless one input is scalar, following
`numpy.testing.assert_allclose`; general broadcasting of different array shapes
is not accepted. Dtypes need not match. Points are unsupported; subtract a
reference point first to compare differences with a physical tolerance.

A failed assertion includes the comparison unit, NumPy's mismatched-element
count and numerical error information, and up to five mismatching indices.
`err_msg` adds application context. Invalid units and inputs retain their
ordinary unitx/Python exceptions. Inputs and their storage remain unchanged.

For a boolean result or elementwise mask, use `np.allclose` or `np.isclose`
directly. See [NumPy close comparisons](numpy.md#close-comparisons).
