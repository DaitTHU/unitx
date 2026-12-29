# Migration notes

## Upgrading to 0.20.0

### NumPy powers and point writes

For dimensional bases, NumPy powers now derive the unit exponent from the
original number and its exact scale. A nonzero exponent with an irrational
unit scale raises `TypeError`. If a numerical approximation is intended, pass
that approximation explicitly, for example `np.power(q, exponent.n)`.
Dimensionless bases still accept varying numerical exponents.

Indexed assignment, `np.copyto` and `out` now enforce the same logarithmic
convention as other point writes. Use `target[...] = source.to(target.unit)`
when a change of convention is intentional.

### Scalar JSON format 3

`to_dict` now writes format 3 for all supported objects. The new format adds
Python complex magnitudes for linear quantities, storing each component as
canonical `float.hex()` text. Readers continue to accept format 2 without
changing its real-scalar domain or definition checks; format 1 remains unsupported.

Upgrade receiving applications before sending new records: a format 2-only
reader rejects format 3 even when its magnitude is real. Existing format 2
records need no migration. To rewrite one, load it with `from_dict` under its
required definition environment and save the result with `to_dict`.
See [scalar data exchange](serialization.md) for the complete format rules.

## Upgrading to 0.19.0

### Mercury columns and Torr

`si.mHg` and `si.mmHg` now use the same conventional mercury density and
standard gravity as `us.inHg`. One `mmHg` is exactly `133.322387415 Pa`,
instead of `101325/760 Pa`, an increase of about 0.1425 parts per million.
`us.inHg` retains its value; `1 inHg = 25.4 mmHg` now holds exactly.
`si.Torr` and its prefixes retain the independent definition `1 Torr = 1/760 atm`.

To preserve physical values of old magnitudes stored with `mmHg`, relabel
them as `Torr`. For other mercury-column prefixes or expressions, convert
to Pa using the old version before exchanging the records. Old JSON and
pickle definitions for `mHg` and its prefixes are incompatible and are
rejected; migrate them through the old version and export Pa quantities.
Records using Torr or `us.inHg` retain compatible definitions.

### Explicit prefix sets

`prefixable` strings and tuples now select **prefix symbols**, not unit
spellings. For example, `prefixable='kMG'` permits only kilo, mega and giga.
`True`, `False` and `PrefixFamily` members remain accepted shorthands for sets.
Use a spelling mapping to preserve an old spelling selector:

| Before | After |
| --- | --- |
| `prefixable='Da'` | `prefixable={'Da': True}` |
| `prefixable=('arcsec', 'arcsecond')` | `prefixable={'arcsec': True, 'arcsecond': True}` |

`UnitDefinition.prefixable` now exposes frozen canonical symbol sets, directly
or as values in a read-only spelling mapping. Registry defaults accept prefix
selections too. Permission checks, prefix rendering and `compact()` all use
these sets. Equivalent old pickle permissions remain compatible despite the
new internal representation; spelling or physical-definition changes are
still checked.

### Tonne prefixes and knot

`t` / `tonne` now accept only `k`, `M` and `G` prefixes; `si.kt`, `si.Mt` and
`si.Gt` expose the common multiples. Text `kt` changes from knot to kilotonne,
exactly 1,000,000 kg. Replace old knot text with `kn` or `knot`, including
prefixed or composite expressions (`mkt` becomes `mkn`). Update stored text
and calls to parsers, `.to(...)` and `.value_in(...)` before upgrading.
`si.kn` and `imperial.kn` are new aliases for the existing `knot` attributes.
`nt`, `nit`, `si.nt` and their existing prefixes retain their luminance meaning.

Old JSON records for tonne and knot remain compatible: canonical identities
and physical scales are unchanged. Old pickle definitions for SI tonne and
knot are rejected because their prefix permissions or spellings changed.
Decode these with the old version, convert to kg or m/s, and export those
quantities. Imperial knot records remain compatible. Do not edit serialized
metadata to bypass validation.

### Hectare and CJK square characters

`si.ha` now represents the `h` prefix of `si.a`, with the unchanged physical
value of 10,000 m². Are permits only `h`; `Pa` remains pascal. Both `hectare`
and `hectoare` parse as `ha`, and `SingleUnit('ha').without_prefix()` returns
`SingleUnit('a')`. Old hectare JSON and pickle records must be decoded with
the old version and exported as m² quantities in JSON. Old are pickle records
also change because are now permits `h`; its old JSON identity is unchanged.

CJK square unit characters move from registered aliases to
`Unit.from_unicode(...)`. Replace `Unit('㏖')` with
`Unit.from_unicode('㏖')`, for example. This entry also accepts prefixed and
compound glyphs such as `㎏` and `㎨`, preserving their ordinary formal units.
It rejects external prefixes such as `k㏖` and `µ㏖`; use `kmol` and `µmol`.
The supported table is in the [SI guide](catalogues/si.md#unicode-unit-characters).
Ordinary Unicode symbols and letterlike aliases such as `µ`, `Ω` and `℃`
retain their existing syntax.

Removing square-character aliases changes pickle metadata for the affected
SI roots and named units (including mol, cd, rad, sr, Hz, Pa, Wb, lm, lx,
Bq, Gy, Sv, au, pc, kn, bar and cal). Old pickle expressions containing those
definitions are rejected. Decode them using the previous version and export
JSON using canonical symbols. Except for the separately changed mercury and
hectare definitions, their JSON records retain the same identities and scales.
Do not use old-version pickle as the migration interchange format; even a
base-unit expression can contain a definition whose spelling metadata changed.

## Upgrading to 0.18.0

The default scientific year now uses the Julian convention consistently:

| Previous spelling or API | Current behavior or replacement | Numerical effect |
| --- | --- | --- |
| `si.a_j`, `'a_j'` | Retained as an alias of `si.yr`, displayed as `yr` | Still exactly 365.25 days |
| `si.yr`, `'yr'`, `'year'` | Use `si.a_c` or `'common year'` to preserve old values | `yr` / `year` now mean 365.25 days instead of 365 |
| `si.mo`, `'mo'`, `'month'` | Use `si.mo_j`, `'mo_j'` or `'Julian month'` | Same fixed interval of 2,629,800 seconds; explicit mean-month convention |

`kyr`, `Myr` and `Gyr` are convenience attributes. `a` remains the are,
so it cannot also be a year spelling. Removed unqualified month names raise
instead of silently selecting a new meaning. `si.ly` retains its exact
existing length, based on the Julian year. The new `a_g`, `a_t` and `a_s`
have explicit fixed conventions described in the
[SI guide](catalogues/si.md#years-and-calendar-boundaries).

Audit persisted magnitudes paired with textual units before upgrading: old
`yr` / `year` records must use `a_c` to retain their physical values.
Old JSON definition metadata for renamed or changed units is not automatically
migrated; decode with the previous version, convert to seconds, then export
for the new version. Recreate old pickle payloads through the same route.
Do not relabel dataset years as Julian or tropical without checking their
source's seconds-per-year convention.

## Upgrading to 0.17.5

Derived SI/Particle/atomic/natural/Planck constants now use a fixed 28-digit
`ROUND_HALF_EVEN` Decimal context during import. Changing the caller context
before importing no longer changes catalogue values or makes import fail on
inexact-operation traps. The values match the previous default-context path.
Applications requiring different evaluation precision should recompute the
required formulas explicitly from appropriate input data; increasing context
precision does not add information to stored measured constants. Subsequent
user arithmetic continues to honor the active context.

Import magnitude annotations from `unitx.typing` instead of private `_numerics`
modules. Existing internal definitions retain their identities; this adds a
supported consumer entry without moving the implementation. See the
[compatibility policy](compatibility.md) for the 1.x boundary.

## Upgrading to 0.16.7

Linear Quantity arithmetic now permits built-in float/Decimal mixing in
`+`, `-`, `*`, `/` and their augmented forms. The float is converted through
`Decimal(repr(x))`; unit alignment and arithmetic run under the active Decimal
context, then the result is converted to float. This replaces a TypeError
with an implicit precision downgrade. Pure Decimal arithmetic, exact
comparison and hashing retain their existing rules. See [scalar behavior](scalars.md).

`np.ones_like(q)` now preserves q's unit or point coordinate, with ones in
that stored representation. New math and complex functions have the explicit
unit rules in the [NumPy guide](numpy.md#mathematical-and-complex-functions).

## Upgrading to 0.15.1

Catalogue lookup is now `catalogue.unit(expression)`. Replace calls such as
`si.parse('m/s')`, `imperial.parse('ft/s')` and `gaussian.parse('statC')` with
`si.unit('m/s')`, `imperial.unit('ft/s')` and `gaussian.unit('statC')`.
The old catalogue `parse()` method is removed. The input remains a string,
resolved in the catalogue's own environment, and the result is a linear Unit.
`Registry.parse()` and `UnitParser.parse()` retain their names and behavior.

## Upgrading to 0.14.0

### Coordinate families and algebraic dimensions

- Use `LogUnit(reference, delta_unit=..., kind=...)` for logarithmic coordinates;
  AffineUnit now defines linear coordinates only and has no `kind` argument.
- `si.dBm`, `si.dBW` and `si.dBV` are LogUnit descriptors. `value @ descriptor`
  produces LogQuantity; use `LogQuantity(value, 'dBm')` for explicit construction.
- `.to()` and `.value_in()` stay within the point's coordinate family. Replace
  logarithmic `.to('W')` with `.to_quantity('W')`, and physical-point
  `.to('dBm')` with `LogQuantity.from_quantity(physical_quantity, 'dBm')`.
- Complete algebraic compatibility is `left.dimension == right.dimension`.
  Use `.dimension.physical` for seven-axis physical comparisons. Physical
  dimensionless tests and physical exponent views continue to ignore the internal
  logarithmic axis. Independent public `log_degree` properties are removed.
- Scalar JSON format version 2 retains its derived `log_degree` wire field and
  adds `log_unit`/`log_quantity` tags. Coordinate family and mapping are validated
  together; logarithmic data tagged as an affine coordinate must be migrated.
- LogUnit preserves its defining `reference` and `at` rather than storing an
  evaluated zero-reading reference. Its `origin` property is a numerical view.
  Anonymous logarithmic identity compares the exact anchor, difference Unit and
  convention; equivalent readings can still compare equal across coordinates.
  Logarithmic JSON records use `reference` and `at`. Regenerate development
  records that used the earlier normalized `origin` schema from their original
  definitions; an approximate origin cannot recover an exact defining anchor.


### Catalogue isolation and definition identity

The unit value is now represented by `Unit` itself, including its exact `scale`.
Use `Unit(base, scale=factor)` or combine units with `Factor`/`SymbolicConstant`;
the separate scaled-unit class and its constructor are removed. Named coordinate
references and difference units also preserve extra scales.

Import `UnitDefinition` and `PrefixPolicy` from `unitx.unitdefinition`. Definition
construction validates its own metadata before it can be bound. Module-level
registry table views and spelling resolver functions are removed; applications
use `Registry.parse()` and `Registry.include(*units)` instead. Each include call
validates the whole batch before changing the environment.

Use `from unitx.imperial import imperial` for the ready-to-use Imperial
catalogue, following the existing `from unitx.si import si` structure.
Its `unit()` uses the catalogue environment. Default `Quantity(..., 'm')` and
`.to('cm')` retain their existing behavior; extra catalogue imports do not
change default spellings.

`.define()` no longer registers into the default environment implicitly.
Outside a `with registry.defining():` block,
Unit, Quantity and AffineUnit `.define()` calls
create standalone named objects. Their arithmetic and conversions work
immediately. To make strings parse, explicitly include the object in a Registry,
define related units inside `with registry.defining():`, or use
`registry.define(source, symbol, name)` for one linear unit. Applications
that intentionally extend the default table can import `default_registry` from
`unitx.unitregistry` and call its `define()` or `include()` method.

Definition blocks restore their enclosing selection even after an exception.
Nested blocks use the innermost explicit environment. Blocks follow ContextVar
semantics for asyncio task inheritance; they do not synchronize shared registries
or change default string parsing.

Catalogue classes collect their public Unit and named AffineUnit attributes only
after the body finishes. Class keywords `units=` and `registry=` select additional
shared definitions or an explicit receiving environment. Helpers return ordinary
objects; their unexported temporary definitions are not collected. Replace
`Unit('newSpelling')` within a class body with the earlier unit object. An enclosing
explicit definition block continues to apply normally during class execution.
Module-level declarations provide structured persistence locations. Identity,
conversion data and prefix policy are final before `.define()` returns. A failed
collection leaves the receiving spelling indexes unchanged. Named affine
coordinates retain bound reference and difference definitions and can use private
units without default registration.

Formal identity now uses shared definition objects rather than symbols.
Independent blocks and local catalogue declarations create independent units;
use `include()` to share existing definitions. Import the same module-level
catalogue before restoring its records in another process. Definition IDs are
internal persistence details; public `identity` and `identity_namespace` options
are removed. Compatible cross-environment quantities still interact normally.

The name defaults to the symbol, allowing `.define('twip')`.
`Registry(prefixable=False)` supplies the default in explicit definition blocks
and `registry.define()`; individual policies override it. UnitCatalog does not
supply construction defaults. Imperial, historical English and US definitions
use explicit `Registry(prefixable=False).defining()` blocks to disable prefixes
from construction onward. Fahrenheit and Rankine are accessed as
`imperial.degF` and `imperial.degR` instead of SI attributes or default strings.

JSON records advance to version 2; version 1 is explicitly rejected because it
cannot distinguish same-name private identities. Pickle records use the current
definition IDs and metadata shape; older pickle payloads are not supported. See
[serialization migration](serialization.md#migrating-version-1-records) and
[catalogue reconstruction](custom-units.md#reconstruction-and-exchange).


## Upgrading to 0.13.2: clock readings are points

The five `unitx.time` clock functions now return `AffineQuantity[int]` instead
of `Quantity[int]`, still storing integer nanoseconds. Subtract two readings
from the same clock to get a duration Quantity. Adding two readings and
multiplying a reading are rejected. `.unit` is now an AffineUnit;
`.unit.delta_unit` gives the linear ns unit. Use `.value_in('s')` for a numeric
timestamp in seconds. `sleep()`, `from_timedelta()` and `to_timedelta()` keep
their duration contracts. `from_datetime()` imports an aware datetime as an
integer ns Unix point; `to_datetime()` exports a Unix-referenced time point as
an aware datetime (UTC by default). Existing AffineUnit references support
custom known epochs. Naive datetimes are rejected, and export rounds to
microseconds with ties to even. Clock identity and epoch labels remain outside
the model, so mixing different clocks is still not detected.

## Upgrading to 0.13.0

The release adds `unitx.math` and `unitx.time` without changing ordinary
Quantity arithmetic. Mathematical wrappers always return Quantity, including
bare scalar calls. Their Python scalar backend uses float results; this is
not an arbitrary-precision math API. Clock functions return integer ns,
including `time()`; they do not mirror the standard library's float seconds.

The guides have been reorganized around the [documentation index](README.md).
The former math-time guide is now [standard-library enhancements](stdlib.md).
Unit registration, catalogue conventions and typing have their own guides.

## Upgrading from 0.11.0

- Import factor constants as `one`, `two`, `ten`, and `pi`; the former
  uppercase names are removed. `ln10` is available from `unitx.factor`.
- Unit and AffineUnit attributes are immutable. Build a new unit instead of
  assigning or deleting internal state.
- Use `value @ si.degC` or `AffineQuantity(value, 'degC')` for an absolute
  temperature reading. `value * si.degC` and ordinary Quantity construction
  represent temperature differences. The same point/difference distinction
  applies to logarithmic coordinates; see [affine coordinates](affine.md).
- `.to()` preserves the point class. Use `.to_quantity('K')`, `.to_quantity('W')`
  or `.to_quantity('V')` to explicitly obtain an ordinary physical quantity.
- The built-in atmosphere unit `atm` no longer accepts SI prefixes. Represent
  scaled magnitudes with an explicit Quantity, or register a separate unit.

## Upgrading from 0.8.x


Version 0.9 adds indexed writes and changes ndarray augmented arithmetic from
rebinding to updating the existing buffer. Aliases now observe `q += other` and
the other supported augmented operators. The array, dtype, shape, and unit stay
fixed, so integer `q /= 2` and dimensional `q **= 2` can raise where the old
rebinding behavior succeeded. Python and NumPy scalar arithmetic is unchanged.

To retain the previous allocation and rebinding behavior, write `q = q + other`,
`q = q / 2`, or `q = q ** 2` explicitly. Use ordinary multiplication and rebinding
when changing units or dimensions. Indexed assignment uses `same_kind` casting;
it does not inherit ndarray assignment's implicit float-to-integer truncation.
The supported array domain and explicit unit-removal rules are unchanged.


## Upgrading from 0.3.0

Version 0.4.0 replaced the implementation previously published on PyPI as 0.3.0.
It introduced incompatible changes:

- Python 3.12 or later is required; Python 3.11 is no longer supported.
- The former `unitx.utils` namespace was removed. Classes can be imported from
  their modules, with the current documented imports; the current source tree also exports `Unit`,
  `Quantity`, and `Dimension` at the package root.
- `Unit` no longer defines `len()` or special truth-value behavior. Use
  `unit == Unit('')` to check the formal identity, or `unit.is_dimensionless()`
  to check physical dimensions.
- Conversion and arithmetic can produce different magnitude types, especially
  for Decimal inputs. Review the [scalar numerical behavior](scalars.md)
  before relying on a result's concrete type or approximate equality.


[Documentation index](README.md)
