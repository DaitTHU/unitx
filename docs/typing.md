# Type hints

unitx ships `quantity.pyi` for Quantity's complete static interface, inline
annotations for the other modules, and `py.typed`. Fine-grained Quantity
overloads live in the stub; its runtime implementation retains checked
annotations and docstrings. The module's `quantity()` factory, dimensionless
`n` property, array components and subclass boundaries remain available.
The parameter in `Quantity[T]`
or `AffineQuantity[T]` / `LogQuantity[T]` describes the magnitude type, not a physical dimension.
Units and compatible dimensions are validated at runtime.

CI checks the source and installed-wheel typing examples with Pyright.

## Scalar construction and arithmetic

```pycon
>>> from decimal import Decimal
>>> from unitx import Quantity
>>> from unitx.si import si
>>> q = Decimal('1.25') * si.m
>>> type(q.value) is Decimal
True
>>> (q / si.s).value is q.value
True

```

Constructing a Quantity or changing its unit product without numerical
arithmetic preserves T. Conversion and arithmetic can change the result type;
annotations use the corresponding result domain. `unitx.math` returns
`Quantity[float]` for supported Python real scalars. Its typed phase functions
retain known NumPy dtypes, while other array overloads use `Quantity[Array]`;
see [mathematical functions](stdlib.md#mathematical-functions).
`unitx.time` clocks return `AffineQuantity[int]`;
duration adapters use ordinary Quantity objects. `time.from_datetime()` returns
`AffineQuantity[int]`; `time.to_datetime()` returns an aware datetime.

`unitx.serialization.from_dict()` returns a union of the supported unit and
scalar quantity classes. Use `isinstance` to narrow it. The magnitude type is
`int | float | Fraction | Decimal`; the input record determines its runtime type.
See [scalar data exchange](serialization.md).

A signature such as `Quantity[float]` does not require metres rather than
seconds. An `Annotated` label alone does not teach a type checker dimensional
algebra. unitx does not currently supply dimension-parameterized quantities
or a call-validation decorator.

## Float calculations

Float addition/subtraction, ordinary int/float multiplication and division
retain a float-compatible result domain, and integer powers of float-compatible
quantities do too. Explicit int/int addition/subtraction keeps its wider exact
result type. For example,
`distance / duration` can return `Quantity[float]` directly when both inputs
have that annotation. Fractional powers can produce complex
magnitudes and keep a wider result type; `unitx.math.sqrt` is the real-valued
float boundary for scalar square roots.

Integer magnitudes raised to literal exponents 0 through 25 retain
`Quantity[int]`; literal exponents -20 through -1 return `Quantity[float]`.
These finite Literal overloads follow the approach used by
[typeshed's integer annotations](https://github.com/python/typeshed/blob/main/stdlib/builtins.pyi).
An unrestricted integer exponent keeps a wider real result type because its
sign is unknown. This also lets computed Decimal constants such as `SI.re`
retain their type through formulas containing positive integer powers, without
casts or changes to their numerical calculation.

Use `q.astype(float)` to convert the magnitude explicitly while retaining the
complete unit. It returns `Quantity[float]` for Python scalar input. This is a
real numeric conversion, unlike `typing.cast`, which does not change a value.
Decimal constants can participate directly in float formulas; the implicit
precision downgrade is described in [scalar behavior](scalars.md). Use an
explicit float conversion at a result boundary when its annotation must be
narrowed:

```pycon
>>> from unitx.si import SI, si
>>> length = 3.0 * si.m
>>> energy = (2.5 * si.V * SI.e).to(si.J).astype(float)
>>> duration = (length / SI.c).to(si.s).astype(float)
>>> type(duration.value) is float
True

```

`SI` keeps its existing integer and Decimal constants. Conversion to float
rounds, can overflow, and does not preserve Decimal precision. Scalar
`astype` accepts `int`, `float`, `complex`, `Fraction` and `Decimal`;
their native constructors control errors. NumPy magnitudes use their own
`astype` operation and numeric dtypes, retaining ndarray/NumPy-scalar results.
Only the dtype argument is supported; this method does not change units.

For scientific scalar formulas, `.to()` and `.value_in()` preserve the declared
float domain, consistently with `.n` and float arithmetic. This is an inference
convention, not a runtime coercion. Python's float annotation also accepts
integer values, so even an object
annotated `Quantity[float]` may store an int: `Quantity[float](1, 'cm').to('m')`
really produces a Fraction. The float addition/subtraction overloads prioritize
ordinary scientific float inputs: if an object annotated `Quantity[float]`
actually stores an int, aligned addition can likewise produce a Fraction,
despite the inferred float result. Concrete int/Fraction overloads preserve
their wider result domains; runtime arithmetic remains exact for these inputs.
Use `q.to(target).astype(float)` when an output must have a float magnitude,
rather than merely a float annotation.
Mixed float/Decimal overloads likewise infer float for scientific formulas.
If a float annotation hides an int, its interaction with Decimal can instead
retain Decimal at runtime. Explicit int/Decimal inputs infer Decimal.

The dimensionless `q.n` property also preserves the declared float domain for
ordinary scientific calculations. For example,
`(energy / (SI.me * SI.c**2)).n` infers `float` when `energy` is
`Quantity[float]`. Concrete `Quantity[int]` inputs retain `int | Fraction | float`,
and Fraction, Decimal and NumPy inputs keep their conversion-specific result
domains. As with float arithmetic, an integer hidden inside `Quantity[float]`
can still produce a Fraction at runtime; this annotation does not coerce values.
Use `float(q.n)` when a float result must be guaranteed for such inputs.

## Quantity subclasses

Preserving the magnitude parameter T does not preserve a Quantity subclass.
Quantity's ordinary binary arithmetic, unary operators and `.to()` construct
ordinary Quantity objects. A subclass must explicitly implement the operations
that preserve its own invariants. Scalar augmented operators delegate to the
corresponding binary operation; their annotations must describe the subclass's
results too.
For example, the [Impedance extension](https://github.com/DaitTHU/unitx/blob/main/examples/impedance.md)
preserves its type for addition of two Impedances, parallel composition and
conversion. Adding an ordinary Quantity returns an ordinary Quantity in either
operand order. Its local overrides specialize the base class's wider input
domain; they are not a template for preserving every array or coordinate overload.

## NumPy magnitude types

The public `unitx.typing` module exports `Scalar`, `Array`, and `Magnitude = Array | Scalar`
without importing NumPy. It also exports `NumpyArray` and `NumpyValue` for result
annotations with NumPy installed. These aliases resolve to the Array protocol
at runtime; they are annotations, not runtime type validators. Private
`_numerics` imports are implementation details; use this public entry or concrete
`numpy.typing.NDArray` annotations in consumers. Array is an input capability protocol, not a guarantee
of other backend support. Construction and unit-only operators preserve
`Quantity[T]`. Transpose retains the dtype and can change the shape.
For a known NumPy floating or complex dtype S,
linear conversion, `n`, unary signs, same-dtype array arithmetic, multiplication
and division by Python real scalars, and real Python scalar powers retain
`Quantity[NDArray[S] | S]`. Sum and mean retain this dtype when dtype/out are
omitted. A complete `sum()` or `mean()` with `axis=None` and `keepdims=False`
returns the corresponding NumPy scalar type. Its `n`, `value_in()` and `to()`
also preserve that scalar type for known floating/complex dtypes. With the
default dtype, summing signed or unsigned integers up to 32 bits uses `intp`
or `uintp`, respectively, and 64-bit integers retain their dtype.
The default mean of integer measurements or point readings uses float64.
Indexing and iteration retain known numeric dtypes, including integers.
Shape/copy methods retain a known ndarray dtype without retaining its shape.
Other numerical paths use `Quantity[NDArray[Any] | numpy.number[Any]]`, including
mixed NumPy dtypes without a specific promotion overload, integer conversion
and float32 array/scalar aligned addition.
For example, scaling a Python scalar before addition can introduce a strong
float64 NumPy scalar and promote a float32 array. General scalar annotations
can also hide NumPy scalar subclasses; concrete dtype inference assumes inputs
describe their actual numerical domains.

`.value` exposes native NumPy methods; `.flatten()` returns an ndarray.
Reduction `out` retains the concrete destination type. Point shape/copy/mean
retain their coordinate family, as do min/max, while std returns a Quantity
difference and var returns its squared unit. The
NumPy diff and gradient functions also return differences. Point sums remain
undefined. `.dtype` exposes
a NumPy dtype. Possible zero-dimensional-array to NumPy-scalar results remain
in the result union.
Array comparisons produce NumPy boolean masks. So does `.isclose()` when either
operand or a tolerance has a concrete NumPy array or scalar type. These masks
support `&`, `|`, `~`, `.any()`, `.all()` and direct indexing.
An array annotation of unknown rank permits a NumPy boolean scalar result.

### Fewer conversions in scientific formulas

Use ordinary quantity arithmetic and the direct methods before introducing a
numeric conversion or a `cast`. For a known floating dtype, multiplication and
division with a Python complex scalar retain the corresponding complex dtype:
float32 produces complex64 and float64 produces complex128, in either operand
order. Existing complex dtypes retain their precision. Strong NumPy scalar
operands use the NumPy-dtype overloads instead; this follows
[NumPy's scalar promotion rules](https://numpy.org/neps/nep-0050-scalar-promotion.html).
The result still includes the possible NumPy scalar because zero-dimensional
array arithmetic can remove the array container.

The type signatures distinguish known NumPy scalar results in common arithmetic
and mathematical formulas. This includes complete reductions such as `sum()` and
`unitx.numpy.norm()`, followed by scaling, powers or other scalar formulas:

```python
import numpy as np
from numpy.typing import NDArray
from unitx import Quantity
from unitx.si import si


def doubled_length(values: NDArray[np.float64]) -> np.float64:
    total = Quantity(values, si.m).sum()
    return (2 * total / si.m).n
```

No `float()` or `cast` is needed at this return boundary. Dtype promotion still
applies: aligning a bare number with a scaled float32 quantity can produce
float64, and a strong NumPy float64 exponent can widen a complex64 result to
complex128. Such inputs retain the appropriate scalar result or scalar union;
they do not gain an unnecessary ndarray alternative. General ndarray inputs
still retain their possible scalar result.

A slice, boolean index, ellipsis or new axis retains an ndarray result and its
numeric dtype. Inference recognizes these selectors at either end of a tuple
and after a leading integer, as in `q[:, 0, 0]`, `q[0, mask]` and `q[0, :, 0]`.
`q[0, ...]` on a vector returns a zero-dimensional ndarray.
An all-integer tuple may select a scalar or a subarray depending on the input
rank. An empty tuple or a zero-dimensional integer index can also select a scalar.
Indexed assignment requires ndarray storage. NumPy scalar magnitudes support
reading and reject indexed writes.
These distinctions follow [NumPy indexing](https://numpy.org/doc/stable/user/basics.indexing.html).

```python
import numpy as np
from numpy.typing import NDArray
from typing import assert_type
from unitx import Quantity
from unitx.si import si


def inspect_spectrum(values: NDArray[np.float64]) -> None:
    spectrum = Quantity(values, si.J)
    mask = (500 * si.mJ <= spectrum) & (spectrum < 2 * si.J)
    selected = spectrum[mask]
    assert_type(selected, Quantity[NDArray[np.float64]])
    assert_type(selected.sum().to(si.mJ), Quantity[np.float64])
    assert_type(spectrum[:], Quantity[NDArray[np.float64]])
    assert_type(1j * spectrum, Quantity[NDArray[np.complex128] | np.complex128])
    assert_type(spectrum.sum(), Quantity[np.float64])
    assert_type(spectrum.sum().value_in(si.mJ), np.float64)
```

When a numerical conversion is required, `q.astype(int)`, `q.astype(float)`
and `q.astype(complex)` infer NumPy's platform integer (`np.intp`), float64
and complex128 respectively. An ndarray stays an ndarray and a NumPy scalar
stays a scalar. Both `q.astype(np.float32)` and `q.astype(np.dtype(np.float32))`
infer the requested dtype. String dtype codes retain the array or scalar
container with a statically unknown dtype. On a Python scalar, `q.astype(int)` returns a
`Quantity[int]`.

Keep a model's promised array shape in its public fields and return types.
An annotation such as `NDArray[np.float64]` does not prove a nonzero rank, so
general arithmetic and partial reductions can still require a local `cast`
at a known model boundary. NumPy/SciPy function stubs can also lose Quantity
dispatch information. These assertions should stay at the relevant boundary;
adding `astype`, `float` or a reshape solely to satisfy the checker would
introduce numerical work or alter the shape contract without improving the
formula. An explicit numerical exit remains appropriate for an external API
that actually requires plain numbers.

For a sequence of transcendental calls, use the typed `unitx.math` entry points
for supported functions. In particular, `math.atan`, `math.hypot`, `math.exp`
and `math.conj` can retain Quantity and float64/complex128 through a full
complex-field expression and its augmented products. Unitx's known
float32/complex64 and float64/complex128 mixed arithmetic also retains the
corresponding complex dtype; `abs(q)` retains the real component dtype.
This avoids dependence on NumPy ufunc stubs that may return an incomplete
ndarray. These functions do not require explicit dtype arguments or casts.

For Bessel sums, `from unitx.scipy import jv` supplies the corresponding typed
entry for float64/complex128 arguments. `jv(orders, argument)`,
`unitx.numpy.zeros_like(argument)` and augmented accumulation infer their types
without local Quantity annotations. See the [Bessel example](scipy.md#bessel-function).
Quantity matrix products (`q @ other`) retain known same-precision floating and
complex dtypes, including float32/complex64 and float64/complex128 mixtures.
They keep an array/scalar union because a vector inner product returns a scalar.

Float64 array addition/subtraction with real Python scalars or scalar Quantities
also keeps float64; Python complex scalars produce complex128. When combining
a bare ndarray with a scalar Quantity, put the Quantity on the left where the
formula permits it: `offset + values` retains the wrapper's inferred type.
NumPy's left-operand stubs can claim an ndarray for `values + offset` or
`values @ q` despite Quantity dispatch at runtime. The reflected Quantity
methods have dtype-aware signatures, but cannot override an earlier match in
NumPy's own overloads.

The precision available upstream still matters: NumPy 2.1 annotates ordinary
`linspace` outputs as generic floating arrays, whereas NumPy 2.5 can infer
float64. unitx cannot recover a missing input dtype in general. Public function
parameters may describe known numerical inputs using `NDArray[np.float64]`;
the Quantity intermediates then infer automatically, without local annotations.

```python
import numpy as np
from numpy.typing import NDArray
from typing import assert_type
from unitx import Quantity


def travel(time: Quantity[NDArray[np.float64]]) -> None:
    distance = Quantity(2.5, 'm/s') * time
    assert_type(distance, Quantity[NDArray[np.float64] | np.float64])
    assert_type(distance.to('cm'), Quantity[NDArray[np.float64] | np.float64])
```

Fraction multiplication/division with integers or Fractions retain Fraction.
Complex scalar arithmetic/conversion uses concrete complex or Number domains
instead of the open Scalar fallback. A Python complex annotation can also hide
an int, whose conversion may produce a Fraction; its conversion therefore keeps
the Number union. Float conversion follows the scientific float convention above;
concrete int inputs retain the Real union.
The `q.n` property evaluates `q.value_in(si.one)` at runtime. Its float
inference follows the scientific-calculation convention described above.
At runtime `n` is an ordinary read-only property; its stub uses
descriptor overloads to select the result domain from the magnitude type.

`Scalar` is nonrecursive: its arithmetic methods return object at the protocol
boundary, while equality still returns bool. Concrete scalar and array result
types are described by Quantity's public overloads. Custom scalar magnitudes
must still return valid scalar results. This avoids recursively comparing
NumPy's many arithmetic overloads against Scalar's own return protocol.

`_numerics/numpy_typing.py` imports concrete NumPy types only for static analysis; core
runtime imports still do not load NumPy. Strict scalar-consumer checks also
run with NumPy absent. Checking the full library's optional NumPy annotations
requires NumPy; `pyright tests/typing` checks scalar consumers without it.
All checks share `pyrightconfig.json`; the test runner selects the input
directories and skips optional cases when their dependencies are unavailable.

NumPy's left-operand and function stubs do not generally describe every
unit-aware dispatch. With NumPy 2.5 stubs and Pyright 1.1.414, the documented
`np.asarray([3000, 4000, 5000]) * si.K` expression retains a Quantity type
without an explicit dtype. This path has strict regression coverage. NumPy
2.1 and 2.4 stubs can still infer Any here; runtime support remains NumPy >= 2.1.
`np.array([...]) * unit` can also become Any because its unknown-dtype array
matches NumPy's object-array multiplication fallback. `unit * array` or
`Quantity(array, unit)` provide alternatives across the supported versions.
Arbitrary shape/dtype inference is not promised, including the dtype NumPy
infers for unannotated input lists.

A direct `np.expm1(q)` works at runtime but NumPy's stubs may infer Any or ndarray
rather than Quantity for that intermediate result. The full example's final
Quantity types are checked independently; this does not imply that NumPy's
ufunc stubs preserve the wrapper at every intermediate call. For an explicit
numerical boundary, use `np.expm1(np.asarray(q.value_in(si.one)))` after
checking dimensions and normalizing the scale.

The same NumPy stub limitation applies to linear systems and matrix measures,
the supported vector/tensor products,
`einsum`, and shape transformations,
broadcasting, rearrangement, repetition and copying,
`where`, `clip`,
`minimum/maximum`, `average`, `quantile`, `percentile`, the supported `nan*`
statistics, and `interp`: runtime results
preserve the documented Quantity/point wrappers, but NumPy may annotate them
as ndarrays or Any. NumPy's `out` annotations also accept only ndarrays.
The `moveaxis` and `rollaxis` input annotations likewise require ndarrays
and can reject a Quantity/point argument during static checking, despite
working at runtime. Their installed type consumers check the dispatch protocol
directly; runtime tests use ordinary NumPy calls.
Runtime support and installed-consumer checks cover
these calls; unitx does not replace NumPy's stubs. This also applies to
allocation/grids, padding, sliding windows, fixed-unit write functions, ufunc
methods and the compatibility sweep. In particular, NumPy's write/destination
annotations may require an ndarray even when the runtime target is a Quantity;
installed consumers exercise the public dispatch protocol in those cases.
The adapters preserve units and concrete destination storage at runtime, but
do not add blanket static inference for NumPy's function APIs.

### Finite typed NumPy entries

The optional `unitx.numpy` module provides `is_array`, `interp`, `norm`,
`trapezoid`, `trapezoid_weights`, `gradient`, `zeros_like`, `ones_like`,
`empty_like` and `full_like`.
Import it explicitly with NumPy installed.

```python
import numpy as np
from unitx import Quantity
from unitx import numpy as unp
from unitx.si import si

samples = Quantity(np.linspace(0.0, 1.0, 5), si.m)
coordinates = Quantity(np.linspace(0.0, 2.0, 5), si.s)
area = unp.trapezoid(samples, coordinates)
weights = unp.trapezoid_weights(coordinates)
assert (samples @ weights).isclose(area)
slope = unp.gradient(samples, coordinates, axis=0)
workspace = unp.zeros_like(samples)
```

Use `unp.is_array(q, ndim=1)` to check that a Quantity or point holds a
one-dimensional ndarray. Omitting `ndim` accepts any rank, including a
zero-dimensional ndarray. NumPy scalars, Python scalars and bare arrays
return false. The check looks at existing storage without copying it.
The type guard keeps the wrapper and known dtype. The optional rank check
applies at runtime. It does not encode axis lengths in the inferred type.

```python
from numpy.typing import NDArray


def row_totals(table: Quantity[NDArray[np.float64]]) -> Quantity[NDArray[np.float64]]:
    totals = table.sum(axis=1)
    if not unp.is_array(totals, ndim=1):
        error_message = 'Expected one total per row.'
        raise ValueError(error_message)
    return totals


assert row_totals(Quantity(np.ones((3, 2)), si.V)).shape == (3,)
```

`unp.interp(x, xp, fp)` retains the linear or affine family of the wrapped
samples `fp`. Real samples yield float64 and complex samples yield complex128.
A scalar query gives a NumPy scalar magnitude. Lists and tuples give arrays.
An ndarray query can have rank zero, so the inferred result includes both
possibilities. The [interpolation rules](numpy/calculus.md#linear-interpolation)
for coordinates, boundaries and units also apply here.

`unp.norm(q)` forwards to `np.linalg.norm`. For float64 or complex128 input
the default reduction returns a `Quantity[np.float64]`. Specifying axes or
retaining dimensions can produce an ndarray. The relative error in these two
sampled signals stays unit-checked until the final numerical result.

```python
reference = Quantity(np.array([3.0, 4.0], dtype=np.float64), si.V)
measured = Quantity(np.array([3030.0, 4040.0], dtype=np.float64), si.mV)
relative_error = (unp.norm(measured - reference) / unp.norm(reference)).n
np.testing.assert_allclose(relative_error, 0.01)
```

[`unp.trapezoid_weights(x)`](numpy/calculus.md#reusable-trapezoidal-weights)
returns a linear Quantity holding an ndarray, even for a single sample.
Floating coordinates retain their dtype and integer coordinates yield
float64. Affine coordinates supply their complete difference unit.

The explicit entries supply signatures that upstream NumPy functions cannot
infer from arbitrary dispatch. Norms and integration require linear samples.
Gradient and allocation also accept affine/log points. Bare-only computations
continue to use NumPy. Known same-dtype floating/complex integration retains its
numeric domain and the possible scalar result. A NumPy float64 spacing can
promote float32 samples. Gradient accepts point readings as one-dimensional
coordinates. With `axis=0` or `axis=(0,)` it returns one Quantity, with two or
more selected axes it returns a tuple, and with `axis=()` it returns an empty
tuple. An unknown number of axes keeps both possible result forms.
Like allocations return ndarrays even for supported Python or NumPy scalar
templates. They retain the coordinate family and infer a known template or
explicit numeric dtype.
They preserve the complete unit; `ones_like` is one stored reading, not a
coherent dimensionless mathematical constant.

These entries do not infer arbitrary rank. A partial integral or Quantity
arithmetic can still produce a NumPy scalar from a zero-dimensional result.
If a model promises an array, validate that contract at its boundary and narrow
the checked value; do not replace it with an unchecked cast, a widened public
field or a numeric conversion solely to satisfy a checker.

### NumPy component inference

For NumPy magnitudes, `q.real` and `q.imag` preserve the complete unit and
the magnitude's native component type. NumPy's `real` and `imag` annotations
recognize these properties, so ordinary NumPy calls retain precise Quantity
types too:

```python
import numpy as np
from numpy.typing import NDArray
from typing import assert_type
from unitx import Quantity


def components(q: Quantity[NDArray[np.complex128]]) -> None:
    assert_type(q.real, Quantity[NDArray[np.float64]])
    assert_type(np.real(q), Quantity[NDArray[np.float64]])
    assert_type(np.imag(q), Quantity[NDArray[np.float64]])
```

Strict consumers verify complex64/complex128 arrays and NumPy scalars with
minimum/current NumPy. This is a structural property protocol already present
in NumPy's annotations; adding return annotations to `__array_function__` alone
does not refine arbitrary calls such as `np.reshape(q, shape)`, `np.trapezoid`
or `np.linalg.norm(q)`. Type checkers resolve each function's declared overloads,
rather than executing its dispatch implementation. When those overloads lose
the wrapper, a local `typing.cast` can state a separately verified return type.
It neither validates units nor converts the magnitude.

An exact ndarray-only return is a separate issue: even scalar/array arithmetic
can return a NumPy scalar for a zero-dimensional ndarray. General `NDArray`
annotations do not establish that an input has a nonzero number of axes.
Conversions can also promote integer dtypes to floating types. Therefore the
wider numerical result annotations are intentional; annotating all arithmetic
as the input dtype or `Self` would hide real changes. The
[finite typed entries](#finite-typed-numpy-entries) provide explicit signatures
for their documented calls; they do not change inference for arbitrary NumPy
functions. unitx does not install global NumPy stub replacements or type-checker plugins.

See NumPy's [component annotations](https://github.com/numpy/numpy/blob/v2.4.4/numpy/lib/_type_check_impl.pyi)
and Python's [overload resolution rules](https://typing.python.org/en/latest/spec/overload.html).

### External-library boundaries

The optional [Matplotlib adapter](matplotlib.md) can handle the plotting
boundary directly, so `ax.plot(t, q)` needs no manual magnitude extraction.
Other external-library boundaries still use `.value` or `.value_in(unit)`.
`.to()` returns a new Quantity; write `q = q.to(unit)` to retain the conversion.
It has no `inplace` option. NumPy-free scalar consumers retain working type hints.

For `unitx.math` array results, the NumPy-independent Array protocol avoids
unknown optional types in strict scalar users without NumPy. Use
`np.asarray(result.value)` when additional native ndarray methods are needed
in static analysis. Result dtype and shape remain determined by NumPy.

## Verify a consumer

The test suite runs strict scalar fixtures with and without NumPy and checks
array consumers separately when NumPy is installed. `tests/typing` and
`tests/numpy_typing` are static fixtures excluded from pytest collection.
The small `check_asarray.py` regression requires NumPy >= 2.5 stubs; other array
fixtures cover the full supported NumPy range. Notebook checks extract the
actual code and add selected type assertions, rather than maintaining copies
of scientific examples. Runtime test annotations describe fixtures and test
data; they do not replace static `assert_type()` checks of public inference.

```sh
python -m pyright --pythonpath /path/to/your/python
```

Use an interpreter containing NumPy for full-library and array checks.
An installed-consumer check should run outside the checkout and confirm
that the wheel contains `unitx/py.typed`; source-tree inference alone does
not establish that annotations were packaged correctly.

[Documentation index](README.md) · [Scalar numerical behavior](scalars.md) ·
[NumPy support](numpy.md)

### Native array methods and metadata

Quantity and point `shape` retain a declared ndarray shape. A NumPy scalar
has shape `tuple[()]`, and a result that could be either an array of unknown
rank or a scalar has shape `tuple[int, ...]`. The `dtype` property preserves
the magnitude's dtype. `flatten`, `ravel` and `copy` retain a known NumPy dtype, including
when the input magnitude is a NumPy scalar. These annotations do not change
array storage or coerce magnitudes.

`diagonal()` preserves the known dtype and wrapper family. For linear
quantities, `cumsum()` returns array storage with the accumulator dtype or the
supplied output type. `conj()` keeps the numerical dtype and can return a
NumPy scalar for a zero-dimensional array.

`min` and `max` retain known numeric dtypes. With default dtype and no supplied
mean, `std` and `var` retain floating precision; complex64/complex128 Quantity
inputs produce float32/float64 results, and integer inputs produce float64.
A complete reduction with `axis=None, keepdims=False` infers a NumPy scalar;
partial reductions retain an array/scalar union. Explicit dtype, mean and output
arguments use their corresponding broader or destination-specific signatures.

For example, ordinary ndarray-style code needs no local type annotations:

```python
import numpy as np
from unitx.si import si

samples = np.ones((3, 4)) * si.m
centered = samples - samples.mean()
spread = centered.std()
flat = centered.flatten()
```

This does not imply that `np.std(centered)` has the same static inference:
NumPy's function stubs do not generally propagate custom dispatch return types.
The runtime supports both forms. Neither rejecting implicit array conversion in
annotations nor assuming every unknown-rank ndarray is nonzero-dimensional
solves that upstream limitation without introducing other errors.
