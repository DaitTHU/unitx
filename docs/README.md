# unitx documentation

Start with [your first ten minutes](quickstart.md), then try a
[complete scientific workflow](workflows.md). The
[project README](https://github.com/DaitTHU/unitx/blob/main/README.md)
also has installation instructions and a short blackbody example.
These guides describe the current source tree; select a release tag when
reading about an older version.

## Choose a guide

| Task | Guide |
| --- | --- |
| Install, calculate, correct a mistake and make a first plot | [Ten-minute introduction](quickstart.md) |
| Run a formula, a fit or sampled integration with storage | [Three scientific workflows](workflows.md) |
| Construct, combine, convert or compare quantities | [Units and quantities](units.md) |
| Expand SI base units, combine like units, choose prefixes or obtain a value–unit pair | [Unit representations](representation.md) |
| Choose and parse a unit catalogue | [Unit catalogues](catalogues/README.md) |
| Find SI units, constants, prefixes and Unicode spellings | [SI reference](catalogues/si.md) |
| Calculate with bit, byte, nat, hartley and binary multiples | [Information units](catalogues/information.md) |
| Find Imperial units and their exact conventions | [Imperial reference](catalogues/imperial.md) |
| Calculate with CGS units and convert Gaussian, ESU, EMU and H–L electromagnetism | [CGS reference](catalogues/cgs.md) |
| Define an exact scale or register a new unit | [Custom units and registries](custom-units.md) |
| Understand Fraction, Decimal, float and exact equality | [Scalar numerical behavior](scalars.md) |
| Work with absolute temperatures | [Points and differences](affine.md) |
| Work with logarithmic differences and readings | [Logarithmic quantities](logarithmic.md) |
| Call unit-aware mathematical functions or read a clock | [Standard-library enhancements](stdlib.md) |
| Compute scalar means, dispersion and paired statistics | [Scalar statistics](statistics.md) |
| Calculate with arrays, masks, reductions and output buffers | [NumPy support](numpy.md) |
| Assert numerical agreement with unit-aware tolerances and diagnostics | [Numerical assertions](testing.md) |
| Use Bessel functions and Simpson integration | [SciPy support](scipy.md) |
| Plot quantities with automatic axis conversion | [Matplotlib plots](matplotlib.md) |
| Format text or export LaTeX, HTML and siunitx | [Display and formatting](display.md) |
| Choose tolerances, readings, spectral transforms or sampling scales | [Scientific boundaries](scientific-boundaries.md) |
| Store several arrays with their units and check them on reload | [Array storage](array-storage.md) |
| Integrate multiple signals on the same grid | [Reusable trapezoidal weights](numpy/calculus.md#reusable-trapezoidal-weights) |
| Save and restore scalar quantities as JSON-compatible records | [Scalar data exchange](serialization.md) |
| Narrow array results and use typed interpolation, norms, integration, gradients and allocation | [Typed NumPy entries](typing.md#finite-typed-numpy-entries) |
| Understand annotations and NumPy inference limits | [Typing](typing.md) |
| Check public API, compatibility and data update promises | [Compatibility policy](compatibility.md) |
| Update code written for an earlier release | [Migration notes](migration.md) |
| Run scientific examples | [Scientific examples](https://github.com/DaitTHU/unitx/blob/main/examples/README.md) |
| Test or contribute a change | [Contributing](https://github.com/DaitTHU/unitx/blob/main/CONTRIBUTING.md) |
| Understand model and implementation boundaries | [Architecture](architecture.md) |
| Reproduce measured costs and identify their source snapshot | [Performance](https://github.com/DaitTHU/unitx/blob/main/benchmarks/performance.md) |

After the introduction, use units and quantities and the catalogue as references. Read the
scalar numerical guide before relying on concrete result types or exact
comparisons. Array users should also read NumPy's storage and conversion rules.

## Choose an object

| Object | Represents | Example |
| --- | --- | --- |
| `Unit` | A formal unit product with an optional exact scale | `si.m`, `Unit('m', scale=Factor(2))` |
| `Quantity[T]` | A magnitude of type T paired with a linear unit | `3 * si.m`, `5 * si.K` |
| `AffineUnit` | A linear coordinate origin and difference scale | `si.degC` |
| `LogUnit` | A logarithmic physical reference, scale and convention | `si.dBm` |
| `AffineQuantity[T]` | A reading in a linear affine coordinate | `20 @ si.degC` |
| `LogQuantity[T]` | A reading in a logarithmic coordinate | `30 @ si.dBm` |

Formal unit identity, physical dimension and conversion scale are distinct.
For example, metres and centimetres are different Unit objects, while
`1 * si.m == 100 * si.cm`. Points retain their class after conversion, even
to a zero-origin coordinate such as K.

## Imports and boundaries

The package root exports `Quantity`, `AffineQuantity`, `Unit`, `AffineUnit`,
`LogUnit`, `LogQuantity`, `Dimension`, `DIMENSIONLESS`, `UnitCatalog`, `Registry`, `one`, `ten`, `pi`, the `si`,
`imperial`, `information`, `cgs`, `math`, `statistics`, and `time` modules. Import the unit and constant namespaces with
`from unitx.si import si, SI`. `Factor` and other building blocks
remain available from their own modules; names beginning with `_` are internal.
Public magnitude annotations live in `unitx.typing`. The supported imports,
subclass boundary and 1.x promises are defined in the [compatibility policy](compatibility.md).

Unit algebra is exact within its documented symbolic/factorization model.
Numerical magnitudes follow their own arithmetic and backend rules. Neither
symbolic pi nor Decimal input implies arbitrary-precision numerical functions.
Type annotations describe magnitude types; physical dimensions are checked
at runtime.

NumPy, SciPy and SymPy are optional. Core scalar use requires neither. Supported
NumPy inputs are plain numeric arrays/scalars, not arbitrary duck arrays,
masked arrays, or object arrays. The explicit `.value` and `.value_in(unit)`
exits let callers choose where to hand numerical data to another library.
For coherent dimensionless numerical values, `q.n` is an explicit shorthand
for `q.value_in(si.one)` with the same complete compatibility checks.
