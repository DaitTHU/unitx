# Interpolation, integration, differences and gradients

```python
import numpy as np
from unitx import Quantity, Unit
from unitx import numpy as unp
```

## Linear interpolation

`np.interp(x, xp, fp, left=None, right=None, period=None)` evaluates a
one-dimensional piecewise linear interpolant. Use linear Quantities, affine
points, bare numeric scalars/ndarrays, or numeric lists/tuples. Bare inputs are
dimensionless, including zero. LogQuantity points are unsupported; convert
explicitly first. At least one of x, xp or fp must be a Quantity or affine point
for NumPy to dispatch to unitx; a wrapped left/right value alone is insufficient.

`x` and `xp` must have compatible dimensions, including any logarithmic degree.
If either is an affine point, both must be compatible affine points; points and
differences cannot mix. Query readings convert to `xp.unit`, accounting for the
origins and difference scales. Numerical values enter the floating interpolation
domain before conversion. `xp` must be a nonempty,
finite, strictly increasing real 1-D array; duplicates, decreasing/unsorted
coordinates and NaN/Inf are rejected. The check uses the float64 coordinates
passed to NumPy, so coordinates that collapse together at that precision are
also rejected. A single sample is allowed. Query x may be a real scalar or an
array of any shape and need not be sorted. Results have the same shape as x.

`fp` must have one-dimensional readings with the same length as xp. Linear
samples may be real or complex; affine samples are real. The result retains
the complete `fp.unit`, including an exact extra scale, and is an affine point
when fp is affine, independently of the coordinate family of x/xp. For affine
samples, supplied left/right values must be compatible scalar affine points.
For linear samples, they must be numeric scalars or scalar Quantities with
fp's dimension. Compatible units/coordinates convert to `fp.unit`.
Bare values remain dimensionless and do not implicitly acquire fp's unit.
Defaults repeat the first/last fp value outside the sample interval, rather
than extrapolating its slope. A scaled dimensionless fp retains its stored
coordinates, while bare dimensionless boundaries convert to those coordinates.
Affine interpolation is independent of the chosen coordinate origin; it does
not average physical logarithmic powers or amplitudes implicitly.

NumPy controls float64/complex128 evaluation, dtype acceptance, query NaN/Inf
and sample-value NaN/Inf behavior. Fraction/Decimal scalars enter its floating
domain; object, boolean, masked and subclass arrays are unsupported.
The wrapper does not modify any input. Non-None `period` is unsupported, as are
`out`, `dtype` and `where`. See
[NumPy interp](https://numpy.org/doc/stable/reference/generated/numpy.interp.html)
for the numerical definition; unitx additionally checks the coordinate order
and the unit rules above.

Use `unitx.numpy.interp` when a type checker needs the sample wrapper and
result dtype. It requires a Quantity or AffineQuantity for `fp` and dispatches
to the same interpolation code. See [typed NumPy entries](../typing.md#finite-typed-numpy-entries).

```python
sample_time = Quantity(np.array([0.0, 1, 3]), 's')
sample_current = Quantity(np.array([0.0, 2, 6]), 'A')
midpoint = unp.interp(Quantity(500, 'ms'), sample_time, sample_current)
assert midpoint == Quantity(1, 'A')
time = Quantity(np.array([0.0, 500, 1000, 2000, 3000]), 'ms')
current = np.interp(time, sample_time, sample_current)
assert current.unit == sample_current.unit
np.testing.assert_allclose(current.value, [0, 1, 2, 4, 6])
assert np.trapezoid(current, time).isclose(Quantity(9, 'C'))
np.testing.assert_allclose(np.gradient(current, time).value_in('A/s'), 2)
np.testing.assert_allclose(np.diff(current).value, [1, 1, 2, 2])
```

```python
from unitx import AffineQuantity, AffineUnit

clock = AffineUnit(Quantity(100, 's'), delta_unit='s')
timestamps = AffineQuantity(np.array([0.0, 1, 3]), clock)
temperatures = AffineQuantity(np.array([10.0, 20, 40]), 'degC')
reading = np.interp(AffineQuantity(102, 's'), timestamps, temperatures)
assert isinstance(reading, AffineQuantity) and reading.value == 30
```

## Trapezoidal integration

`np.trapezoid(y, x=x)` accepts linear samples y and linear or affine coordinate
arrays x. Linear coordinates give the result unit `y.unit * x.unit`; an
AffineQuantity contributes its complete `x.unit.delta_unit` instead. The kernel
uses stored readings, without adding the coordinate origin, so changing the
origin does not change the integral. Point-valued y and logarithmic coordinate
x are unsupported. Bare inputs are dimensionless. With
`x=None`, scalar `dx` supplies the coordinate unit instead (default: dimensionless
1). This step must be linear; a scalar point cannot serve as dx or x.
NumPy dispatches this function on y and x, so at least one of those must be
a Quantity or AffineQuantity to enter its handler. When only dx is a Quantity and y is a plain
numeric array, NumPy's native arithmetic also works, finishing with the
Quantity `sum` method. This returns the spacing unit.
Explicit x makes dx irrelevant. Numeric arrays, scalar spacing, axis handling,
coordinate order (including reversed or nonmonotonic x), broadcasting, and
empty intervals follow [NumPy trapezoid](https://numpy.org/doc/stable/reference/generated/numpy.trapezoid.html).
No coordinate sorting, interpolation, dtype option, or output buffer is added.

```python
from unitx import AffineQuantity, AffineUnit

clock = AffineUnit(Quantity(100, 's'), delta_unit=Unit('ms'))
timestamps = AffineQuantity(np.array([0.0, 500, 1000]), clock)
power = Quantity(np.array([2.0, 2, 2]), 'W')
energy = np.trapezoid(power, x=timestamps)
assert energy.isclose(Quantity(2, 'J'))
assert energy.isclose(np.trapezoid(power, x=timestamps - timestamps[0]))
```

## Differences and gradients

`np.diff(q, n=1, axis=-1)` computes differences in q's stored coordinates.
Linear quantities retain their unit; AffineQuantity and LogQuantity points
return ordinary Quantities in their complete difference unit for every positive
order n. Logarithmic differences describe changes in readings, without an
implicit conversion to physical power or amplitude. `prepend` and `append` may be numeric
scalars/arrays or Quantities; their dimensions must match the input, and their
values convert to the input unit before differencing. Bare boundaries are
dimensionless, including bare zero. A bare input with a Quantity boundary is
also dimensionless. Scaled dimensionless boundaries therefore normalize to the
input's coordinates. Explicit list inputs/boundaries remain unsupported.
For points, boundaries must be compatible points and convert to the input
coordinate first; a difference or bare zero cannot stand in for a point.

With `n=0`, diff returns its input object unchanged and ignores axis and
boundaries. Other orders follow [NumPy diff](https://numpy.org/doc/stable/reference/generated/numpy.diff.html)
for shapes, scalar-boundary expansion, dtype promotion, unsigned wraparound,
and empty results. A difference is not a derivative: its unit is not divided
by a coordinate unit or raised to n.

`np.gradient(f, *spacing, axis=None, edge_order=1)` accepts numeric values,
Quantities and coordinate points. Each spacing is a scalar difference step or one-dimensional coordinate
array; bare inputs and spacings are dimensionless. A single scalar step applies
to every selected axis. Otherwise supply one spacing per selected axis, in
the order given by axis. Each component has unit `f.unit / spacing.unit`,
including exact Unit factors. No spacing means dimensionless unit steps.
For point-valued f, use its difference unit in the numerator. A point coordinate
array contributes its difference unit in the denominator; a scalar point is
not a step. Changing a coordinate origin does not change the derivative.
The kernels use stored numerical coordinates; no implicit SI conversion is
needed because each result retains the corresponding unit ratio.

One selected axis returns one Quantity; multiple axes return a tuple of
Quantities, which may have different dimensions. No selected axes returns an
empty tuple. Output shapes, nonuniform/decreasing coordinates, edge_order,
dtype, and numerical warnings follow
[NumPy gradient](https://numpy.org/doc/stable/reference/generated/numpy.gradient.html).
Coordinates are not sorted or interpolated. Neither function accepts out,
where, or dtype. These NumPy entry points require at least one Quantity among
their dispatched inputs; the existing NumPy stub limitations still apply.

```python
time = Quantity(np.array([0.0, 1, 3, 6]), 's')
distance = Quantity(np.array([0.0, 2, 6, 12]), 'm')
increments = np.diff(distance)
assert increments.unit == Unit('m')
velocity = np.gradient(distance, time, edge_order=2)
assert velocity.unit == Unit('m/s')
np.testing.assert_allclose(velocity.value, 2)
assert np.trapezoid(velocity, time).isclose(distance[-1] - distance[0])
```

## Reusable trapezoidal weights

Use `unitx.numpy.trapezoid_weights(x)` when several signals share a sampling
grid. Each interval contributes half its signed width to each endpoint.
For an interior sample at index `i`, the two contributions give
`(x[i+1] - x[i-1]) / 2`. The first and last samples each receive half
of their one adjacent interval. No sorting takes place, so a repeated
coordinate contributes a zero interval and a reversed interval contributes
negative weight. An empty grid gives an empty array. A single sample has
zero weight.

```python
from unitx.testing import assert_allclose

time = Quantity(np.array([0.0, 1, 3, 6]), 's')
current = Quantity(np.array([[0.0, 2, 6, 12], [2.0, 2, 2, 2]]), 'A')
weights = unp.trapezoid_weights(time)
np.testing.assert_allclose(weights.value, [0.5, 1.5, 2.5, 1.5])
charge = current @ weights
assert_allclose(charge, Quantity(np.array([36.0, 12.0]), 'C'))
assert_allclose(charge, unp.trapezoid(current, time, axis=-1))
```

Supply a one-dimensional Quantity or AffineQuantity of finite real coordinates.
The result is a linear Quantity in the complete coordinate unit or, for affine
points, the complete difference unit. An affine origin cancels from every
width. Logarithmic points require an explicit conversion first.

Floating grids retain their precision. Integer widths are computed before
conversion to float64, so large timestamps can still resolve small intervals.
The weighted sum and interval-by-interval integration are mathematically
equivalent, but their rounding and overflow behavior can differ. For a single
integral, `np.trapezoid` or `unp.trapezoid` also supports multidimensional grids.

[NumPy overview and support matrix](../numpy.md) · [Documentation index](../README.md)
