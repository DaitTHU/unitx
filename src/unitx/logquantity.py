"""Log readings with concrete result construction and point/difference rules."""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterator
from decimal import Decimal
from fractions import Fraction
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Never,
    SupportsIndex,
    TypeVar,
    cast,
    overload,
)

from ._coordinates.points import _add_sub, _compare, _isclose
from ._numerics import Array, Fractionable, Magnitude, Scalar, is_numpy_object
from ._numerics.methods import call_numpy_method
from ._numerics.numpy_typing import (
    _UNSET,
    HasDType,
    NumpyArray,
    NumpyValue,
    WritableArray,
    _ArrayResultIndex,
    _Axis,
    _DTypeValue,
    _Float64,
    _FloatingScalar,
    _HasTranspose,
    _IntegerScalar,
    _MaskOperand,
    _NumpyArrayOf,
    _NumpyDTypeOf,
    _NumpyMask,
    _NumpyNumber,
    _NumpyScalar,
    _NumpyValueOf,
    _Shape,
    _ShapeProperty,
    _TypedArray,
    _TypedScalar,
)
from ._operands import _Point, linear_unit
from .dimension import Dimension
from .exceptions import ImplicitConversionError, UnitOperationError
from .logunit import LogUnit, _as_log_unit
from .quantity import Quantity
from .unit import Unit

__all__ = ['LogQuantity']
T = TypeVar('T', bound=Magnitude, covariant=True)


class LogQuantity(_Point['LogQuantity[Magnitude]'], Generic[T]):
    """A real reading relative to a positive logarithmic physical reference.

    Construct with `LogQuantity(value, coordinate)` or `value @ coordinate`.
    A LogUnit or a named coordinate's bound Unit/default-registry spelling
    supplies the reference, logarithmic difference unit and power/amplitude
    convention. A bare difference such as dB supplies no physical reference.
    Construction retains the reading's magnitude type; supported NumPy arrays
    use one coordinate for the entire array. Bools and complex readings reject.

    Subtract compatible points to obtain a logarithmic Quantity difference.
    Adding or subtracting such a difference returns a point. `.to()` stays
    within logarithmic coordinates of the same physical dimension and can
    explicitly change power/amplitude convention. `.to_quantity()` evaluates the
    physical quantity, and `from_quantity()` performs the inverse mapping.
    Means average readings, not physical powers. Points are unhashable, and
    array comparisons return masks.

    >>> point = LogQuantity(30, 'dBm')
    >>> point.to_quantity('W') == Quantity(1, 'W')
    True
    >>> point.to('dBW')
    LogQuantity(0, 'dBW')
    """

    __slots__ = ('_value', '_unit')

    _value: T

    _unit: LogUnit

    def __init__(self, value: T, unit: str | Unit | LogUnit, /) -> None:
        if is_numpy_object(value):
            from ._numerics.numpy_operands import validate_magnitude

            validate_magnitude(value)
            if getattr(value, 'dtype').kind == 'c':
                error_message = 'Logarithmic coordinates require real magnitudes.'
                raise TypeError(error_message)
        elif isinstance(value, bool) or not isinstance(value, (int, float, Fraction, Decimal)):
            error_message = 'Logarithmic coordinates require real numeric magnitudes.'
            raise TypeError(error_message)
        self._value = value
        self._unit = self._resolve_coordinate(unit)

    @staticmethod
    def _resolve_coordinate(unit: str | Unit | LogUnit) -> LogUnit:
        return _as_log_unit(unit)

    @property
    def value(self) -> T:
        return self._value

    @property
    def unit(self) -> LogUnit:
        return self._unit

    def as_pair(self) -> tuple[T, LogUnit]:
        """Return the stored reading and coordinate without conversion or copy."""
        return self.value, self.unit

    @property
    def dimension(self) -> Dimension:
        return self.unit.dimension

    def __repr__(self) -> str:
        expression = self.unit._default_expression()
        unit = repr(expression) if expression is not None else repr(self.unit)
        return f'{type(self).__name__}({self.value!r}, {unit})'

    def __str__(self) -> str:
        from ._formatting.render import text_quantity

        return text_quantity(self.value, self.unit)

    def __format__(self, format_spec: str) -> str:
        from ._formatting.render import format_quantity

        return format_quantity(self.value, self.unit, format_spec)

    def to_latex(self, format_spec: str = '', *, fraction: bool = True) -> str:
        from ._formatting.render import quantity_body

        return quantity_body(self.value, self.unit, format_spec, 'latex', fraction=fraction)

    def to_html(self, format_spec: str = '') -> str:
        from ._formatting.render import html_span, quantity_body

        return html_span(quantity_body(self.value, self.unit, format_spec, 'html'))

    def to_siunitx(self, format_spec: str = '') -> str:
        from ._formatting.render import siunitx_quantity

        return siunitx_quantity(self.value, self.unit, format_spec)

    def _repr_latex_(self) -> str:
        return '$' + self.to_latex() + '$'

    def _repr_html_(self) -> str:
        return self.to_html()

    def is_dimensionless(self) -> bool:
        return self.unit.is_dimensionless()

    def __bool__(self) -> bool:
        return bool(self.value)

    @overload
    def value_in(
        self: LogQuantity[_TypedScalar[_FloatingScalar]], unit: str | Unit | LogUnit, /
    ) -> _FloatingScalar: ...

    @overload
    def value_in(
        self: LogQuantity[_DTypeValue[_FloatingScalar]], unit: str | Unit | LogUnit, /
    ) -> _NumpyValueOf[_FloatingScalar]: ...

    @overload
    def value_in(self: LogQuantity[Array], unit: str | Unit | LogUnit, /) -> NumpyValue: ...

    @overload
    def value_in(self: LogQuantity[Decimal], unit: str | Unit | LogUnit, /) -> Decimal: ...

    @overload
    def value_in(self, unit: str | Unit | LogUnit, /) -> Magnitude: ...

    def value_in(self, unit: str | Unit | LogUnit, /) -> Magnitude:
        """Return the reading in a compatible logarithmic coordinate without a wrapper.

        This is the numeric reading of `self.to(unit)`. Use `to_quantity()`
        to evaluate physical power or amplitude instead.
        """
        return cast(
            Magnitude,
            self.unit._mapping._value_in(self.value, self._resolve_coordinate(unit)._mapping),
        )

    @overload
    def to(
        self: LogQuantity[_TypedScalar[_FloatingScalar]], unit: str | Unit | LogUnit, /
    ) -> LogQuantity[_FloatingScalar]: ...

    @overload
    def to(
        self: LogQuantity[_DTypeValue[_FloatingScalar]], unit: str | Unit | LogUnit, /
    ) -> LogQuantity[_NumpyValueOf[_FloatingScalar]]: ...

    @overload
    def to(self: LogQuantity[Array], unit: str | Unit | LogUnit, /) -> LogQuantity[NumpyValue]: ...

    @overload
    def to(self: LogQuantity[Decimal], unit: str | Unit | LogUnit, /) -> LogQuantity[Decimal]: ...

    @overload
    def to(self: LogQuantity[T], unit: str | Unit | LogUnit, /) -> LogQuantity[Magnitude]: ...

    def to(self, unit: str | Unit | LogUnit, /) -> LogQuantity[Magnitude]:
        """Return a logarithmic point with compatible physical dimensions.

        Strings use the default registry. The target must retain a logarithmic
        physical reference; a difference unit or ordinary physical unit cannot
        replace it. Conversion explicitly applies the target's power/amplitude
        convention; comparison and subtraction require matching conventions.
        """
        target = self._resolve_coordinate(unit)
        return LogQuantity(self.unit._mapping._value_in(self.value, target._mapping), target)

    @overload
    def to_quantity(
        self: LogQuantity[_TypedScalar[_FloatingScalar]], unit: str | Unit | LogUnit, /
    ) -> Quantity[_FloatingScalar]: ...

    @overload
    def to_quantity(
        self: LogQuantity[_DTypeValue[_FloatingScalar]], unit: str | Unit | LogUnit, /
    ) -> Quantity[_NumpyValueOf[_FloatingScalar]]: ...

    @overload
    def to_quantity(
        self: LogQuantity[Array], unit: str | Unit | LogUnit, /
    ) -> Quantity[NumpyValue]: ...

    @overload
    def to_quantity(
        self: LogQuantity[Decimal], unit: str | Unit | LogUnit, /
    ) -> Quantity[Decimal]: ...

    @overload
    def to_quantity(self, unit: str | Unit | LogUnit, /) -> Quantity[Magnitude]: ...

    def to_quantity(self, unit: str | Unit | LogUnit, /) -> Quantity[Magnitude]:
        """Evaluate the physical quantity in a linear unit, explicitly exiting point rules."""
        target = linear_unit(unit)
        if target.dimension != target.dimension.physical:
            error_message = (
                'A physical exit requires an ordinary physical unit, not a logarithmic difference.'
            )
            raise TypeError(error_message)
        return Quantity(
            cast(Magnitude, self.unit._mapping._physical_value(self.value, target)), target
        )

    __hash__ = None  # type: ignore[assignment]

    def _compare(self, other: object, op: Callable[[Any, Any], Any]) -> Any:
        return _compare(self, other, op)

    @overload
    def __eq__(self: LogQuantity[WritableArray], other: object, /) -> _NumpyMask: ...

    @overload
    def __eq__(self: LogQuantity[Array | float], other: LogQuantity[Array], /) -> _NumpyMask: ...

    @overload
    def __eq__(self: LogQuantity[Array], other: object, /) -> bool | _NumpyMask: ...

    @overload
    def __eq__(self: LogQuantity[Scalar], other: LogQuantity[Array], /) -> bool | _NumpyMask: ...

    @overload
    def __eq__(self: LogQuantity[Scalar], other: object, /) -> bool: ...

    @overload
    def __eq__(self, other: object, /) -> bool | _NumpyMask: ...

    def __eq__(self, other: object, /) -> Any:
        return self._compare(other, operator.eq)

    if TYPE_CHECKING:
        # All six comparisons have the same operand and mask types.
        __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __eq__
    else:

        def __ne__(self, other: object, /) -> Any:
            return self._compare(other, operator.ne)

        def __lt__(self, other: object, /) -> Any:
            return self._compare(other, operator.lt)

        def __le__(self, other: object, /) -> Any:
            return self._compare(other, operator.le)

        def __gt__(self, other: object, /) -> Any:
            return self._compare(other, operator.gt)

        def __ge__(self, other: object, /) -> Any:
            return self._compare(other, operator.ge)

    @overload
    def isclose(
        self: LogQuantity[Array],
        other: LogQuantity[Magnitude],
        *,
        rel_tol: Any = 0,
        abs_tol: Any = 0,
    ) -> _NumpyMask: ...

    @overload
    def isclose[Mask: Array](
        self, other: LogQuantity[_MaskOperand[Mask]], *, rel_tol: object = 0, abs_tol: object = 0
    ) -> Mask: ...

    @overload
    def isclose[Mask: Array](
        self,
        other: LogQuantity[Magnitude],
        *,
        rel_tol: _MaskOperand[Mask] | Quantity[_MaskOperand[Mask]],
        abs_tol: object = 0,
    ) -> Mask: ...

    @overload
    def isclose[Mask: Array](
        self,
        other: LogQuantity[Magnitude],
        *,
        rel_tol: object = 0,
        abs_tol: _MaskOperand[Mask] | Quantity[_MaskOperand[Mask]],
    ) -> Mask: ...

    @overload
    def isclose(
        self: LogQuantity[Scalar],
        other: LogQuantity[Array],
        *,
        rel_tol: Any = 0,
        abs_tol: Any = 0,
    ) -> Array: ...

    @overload
    def isclose(
        self: LogQuantity[Scalar],
        other: LogQuantity[Scalar],
        *,
        rel_tol: Fractionable | Quantity[Fractionable] = 0,
        abs_tol: Fractionable | Quantity[Fractionable] = 0,
    ) -> bool: ...

    @overload
    def isclose(
        self: LogQuantity[Scalar],
        other: LogQuantity[Scalar],
        *,
        rel_tol: Any = 0,
        abs_tol: Any = 0,
    ) -> bool | Array: ...

    @overload
    def isclose(
        self, other: LogQuantity[Magnitude], *, rel_tol: Any = 0, abs_tol: Any = 0
    ) -> Any: ...

    def isclose(self, other: LogQuantity[Magnitude], *, rel_tol: Any = 0, abs_tol: Any = 0) -> Any:
        """Compare points with a difference tolerance; relative tolerance must be zero."""
        return _isclose(self, other, rel_tol, abs_tol)

    def __pos__(self) -> LogQuantity[Magnitude]:
        return LogQuantity(cast(Magnitude, +cast(Any, self.value)), self.unit)

    def __neg__(self) -> Never:
        error_message = 'Negation is undefined for an logarithmic reading.'
        raise UnitOperationError(error_message)

    def __abs__(self) -> Never:
        error_message = 'Absolute value is undefined for an logarithmic reading.'
        raise UnitOperationError(error_message)

    @overload
    def __add__(
        self: LogQuantity[_DTypeValue[_FloatingScalar]],
        other: Quantity[_DTypeValue[_FloatingScalar]],
        /,
    ) -> LogQuantity[_NumpyValueOf[_FloatingScalar]]: ...

    @overload
    def __add__(self: LogQuantity[Array], other: Quantity[Array], /) -> LogQuantity[NumpyValue]: ...

    @overload
    def __add__(self, other: Quantity[Magnitude], /) -> LogQuantity[Magnitude]: ...

    def __add__(self, other: Quantity[Magnitude], /) -> LogQuantity[Magnitude]:
        value, _ = _add_sub(self, other, subtract=False)
        return LogQuantity(value, self.unit)

    __radd__ = __add__

    @overload
    def __sub__(
        self: LogQuantity[_DTypeValue[_FloatingScalar]],
        other: LogQuantity[_DTypeValue[_FloatingScalar]],
        /,
    ) -> Quantity[_NumpyValueOf[_FloatingScalar]]: ...

    @overload
    def __sub__(self: LogQuantity[Array], other: LogQuantity[Array], /) -> Quantity[NumpyValue]: ...

    @overload
    def __sub__(
        self: LogQuantity[_DTypeValue[_FloatingScalar]],
        other: Quantity[_DTypeValue[_FloatingScalar]],
        /,
    ) -> LogQuantity[_NumpyValueOf[_FloatingScalar]]: ...

    @overload
    def __sub__(self: LogQuantity[Array], other: Quantity[Array], /) -> LogQuantity[NumpyValue]: ...

    @overload
    def __sub__(self: LogQuantity[T], other: LogQuantity[Magnitude], /) -> Quantity[Magnitude]: ...

    @overload
    def __sub__(self: LogQuantity[T], other: Quantity[Magnitude], /) -> LogQuantity[Magnitude]: ...

    @overload
    def __sub__(
        self: LogQuantity[T], other: object, /
    ) -> Quantity[Magnitude] | LogQuantity[Magnitude]: ...

    def __sub__(self, other: object, /) -> Quantity[Magnitude] | LogQuantity[Magnitude]:
        value, unit = _add_sub(self, other, subtract=True)
        return Quantity(value, unit) if isinstance(unit, Unit) else LogQuantity(value, self.unit)

    def __rsub__(self, other: object, /) -> Never:
        error_message = 'A difference cannot subtract an logarithmic reading.'
        raise UnitOperationError(error_message)

    def __mul__(self, other: object, /) -> Never:
        error_message = 'Convert an logarithmic reading to_quantity(unit) before multiplication.'
        raise UnitOperationError(error_message)

    def __rmul__(self, other: object, /) -> Never:
        error_message = 'Convert an logarithmic reading to_quantity(unit) before multiplication.'
        raise UnitOperationError(error_message)

    def __truediv__(self, other: object, /) -> Never:
        error_message = 'Convert an logarithmic reading to_quantity(unit) before division.'
        raise UnitOperationError(error_message)

    def __rtruediv__(self, other: object, /) -> Never:
        error_message = 'Convert an logarithmic reading to_quantity(unit) before division.'
        raise UnitOperationError(error_message)

    def __pow__(self, exponent: object, /) -> Never:
        error_message = 'Convert an logarithmic reading to_quantity(unit) before powers.'
        raise UnitOperationError(error_message)

    def __matmul__(self, other: object, /) -> Never:
        error_message = 'Matrix multiplication is undefined for logarithmic readings.'
        raise UnitOperationError(error_message)

    def __rmatmul__(self, other: object, /) -> Never:
        error_message = 'Matrix multiplication is undefined for logarithmic readings.'
        raise UnitOperationError(error_message)

    @overload
    def __iadd__[A: WritableArray](
        self: LogQuantity[A], other: Quantity[Magnitude], /
    ) -> LogQuantity[A]: ...

    @overload
    def __iadd__(self: LogQuantity[T], other: Quantity[Magnitude], /) -> LogQuantity[Magnitude]: ...

    def __iadd__(self, other: Quantity[Magnitude], /) -> LogQuantity[Magnitude]:
        result = self + other
        if is_numpy_object(self.value):
            from ._numerics.numpy_writes import write_inplace

            return write_inplace(self, result)
        return result

    @overload
    def __isub__[A: WritableArray](self: LogQuantity[A], other: object, /) -> LogQuantity[A]: ...

    @overload
    def __isub__(self: LogQuantity[T], other: LogQuantity[Magnitude], /) -> Quantity[Magnitude]: ...

    @overload
    def __isub__(self: LogQuantity[T], other: Quantity[Magnitude], /) -> LogQuantity[Magnitude]: ...

    @overload
    def __isub__(
        self: LogQuantity[T], other: Any, /
    ) -> Quantity[Magnitude] | LogQuantity[Magnitude]: ...

    def __isub__(self, other: Any, /) -> Quantity[Magnitude] | LogQuantity[Magnitude]:
        result = self - other
        if is_numpy_object(self.value):
            from ._numerics.numpy_writes import write_inplace

            return write_inplace(self, result)
        return result

    def __array__(self, dtype: object = None, copy: object = None) -> Any:
        error_message = 'Implicit unit removal is forbidden; use q.value_in(unit) or q.value.'
        raise ImplicitConversionError(error_message)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        from ._numerics.numpy import dispatch_ufunc

        return dispatch_ufunc(ufunc, method, inputs, kwargs)

    def __array_function__(
        self, func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        from ._numerics.numpy import dispatch_function

        return dispatch_function(func, types, args, kwargs)

    def _array_value(self) -> Any:
        if not is_numpy_object(self.value):
            error_message = 'Array attributes require a NumPy magnitude.'
            raise AttributeError(error_message)
        return self.value

    @_ShapeProperty
    def shape(self) -> tuple[int, ...]:
        return self._array_value().shape

    @property
    def ndim(self: LogQuantity[Array]) -> int:
        return self._array_value().ndim

    @property
    def size(self: LogQuantity[Array]) -> int:
        return self._array_value().size

    @property
    def dtype[D](self: LogQuantity[HasDType[D]]) -> D:
        return self._array_value().dtype

    @property
    def T[R](self: _HasTranspose[R]) -> R:
        return self.transpose()

    @overload
    def __getitem__[S: _NumpyNumber](
        self: LogQuantity[_DTypeValue[S]], key: _ArrayResultIndex
    ) -> LogQuantity[_NumpyArrayOf[S]]: ...

    @overload
    def __getitem__[S: _NumpyNumber](
        self: LogQuantity[_DTypeValue[S]], key: Any
    ) -> LogQuantity[_NumpyValueOf[S]]: ...

    @overload
    def __getitem__(self: LogQuantity[Array], key: Any) -> LogQuantity[NumpyValue]: ...

    def __getitem__(self: LogQuantity[Array], key: Any) -> LogQuantity[NumpyValue]:
        return LogQuantity(self._array_value()[key], self.unit)

    def __setitem__(
        self: LogQuantity[WritableArray], key: Any, value: LogQuantity[Magnitude]
    ) -> None:
        from ._numerics.numpy_writes import assign_item

        assign_item(self, key, value)

    def __len__(self: LogQuantity[Array]) -> int:
        if not is_numpy_object(self.value):
            error_message = 'Scalar quantities have no len().'
            raise TypeError(error_message)
        return len(self._array_value())

    @overload
    def __iter__[S: _NumpyNumber](
        self: LogQuantity[_TypedArray[S]],
    ) -> Iterator[LogQuantity[_NumpyValueOf[S]]]: ...

    @overload
    def __iter__(self: LogQuantity[Array]) -> Iterator[LogQuantity[NumpyValue]]: ...

    def __iter__(self: LogQuantity[Array]) -> Iterator[LogQuantity[NumpyValue]]:
        if not is_numpy_object(self.value):
            error_message = 'Scalar quantities are not iterable.'
            raise TypeError(error_message)
        return (LogQuantity(value, self.unit) for value in self._array_value())

    @overload
    def transpose[S: _NumpyScalar](
        self: LogQuantity[_TypedArray[S]], axes: _Axis = None, /, *more_axes: SupportsIndex
    ) -> LogQuantity[_NumpyArrayOf[S]]: ...
    @overload
    def transpose[S: _NumpyNumber](
        self: LogQuantity[_TypedScalar[S]], axes: _Axis = None, /, *more_axes: SupportsIndex
    ) -> LogQuantity[S]: ...
    @overload
    def transpose[S: _NumpyNumber](
        self: LogQuantity[_DTypeValue[S]], axes: _Axis = None, /, *more_axes: SupportsIndex
    ) -> LogQuantity[_NumpyValueOf[S]]: ...
    @overload
    def transpose(
        self: LogQuantity[Array], axes: _Axis = None, /, *more_axes: SupportsIndex
    ) -> LogQuantity[NumpyValue]: ...
    def transpose(
        self: LogQuantity[Array], axes: _Axis = None, /, *more_axes: SupportsIndex
    ) -> LogQuantity[NumpyValue]:
        """Permute axes, accepting a tuple or positional axes; reverse them by default."""
        self._array_value()
        from ._numerics.numpy import _transpose

        order = (axes, *more_axes) if more_axes or isinstance(axes, SupportsIndex) else axes
        return _transpose(self, order)

    @overload
    def squeeze[S: _NumpyScalar](
        self: LogQuantity[_TypedArray[S]], axis: _Axis = None
    ) -> LogQuantity[_NumpyArrayOf[S]]: ...
    @overload
    def squeeze[S: _NumpyNumber](
        self: LogQuantity[_TypedScalar[S]], axis: _Axis = None
    ) -> LogQuantity[S]: ...
    @overload
    def squeeze(self: LogQuantity[Array], axis: _Axis = None) -> LogQuantity[NumpyValue]: ...
    def squeeze(self: LogQuantity[Array], axis: _Axis = None) -> LogQuantity[NumpyValue]:
        """Remove length-one axes, retaining the complete unit and NumPy storage rules."""
        return call_numpy_method(self, 'squeeze', axis=axis)

    @overload
    def reshape[S: _NumpyScalar](
        self: LogQuantity[_TypedArray[S]],
        shape: _Shape,
        /,
        *dimensions: SupportsIndex,
        order: Literal['C', 'F', 'A'] = 'C',
        copy: bool | None = None,
    ) -> LogQuantity[_NumpyArrayOf[S]]: ...
    @overload
    def reshape(
        self: LogQuantity[Array],
        shape: _Shape,
        /,
        *dimensions: SupportsIndex,
        order: Literal['C', 'F', 'A'] = 'C',
        copy: bool | None = None,
    ) -> LogQuantity[NumpyValue]: ...
    def reshape(
        self: LogQuantity[Array],
        shape: _Shape,
        /,
        *dimensions: SupportsIndex,
        order: Literal['C', 'F', 'A'] = 'C',
        copy: bool | None = None,
    ) -> LogQuantity[Array]:
        """Reshape with a tuple or positional dimensions and NumPy's copy/view rules."""
        self._array_value()
        from ._numerics.numpy import _reshape

        new_shape = (shape, *dimensions) if dimensions else shape
        return _reshape(self, new_shape, order=order, copy=copy)

    @overload
    def ravel[S: _NumpyScalar](
        self: LogQuantity[_DTypeValue[S]],
        order: Literal['C', 'F', 'A', 'K'] = 'C',
    ) -> LogQuantity[_NumpyArrayOf[S]]: ...
    @overload
    def ravel(
        self: LogQuantity[Array],
        order: Literal['C', 'F', 'A', 'K'] = 'C',
    ) -> LogQuantity[NumpyArray]: ...
    def ravel(
        self: LogQuantity[Array],
        order: Literal['C', 'F', 'A', 'K'] = 'C',
    ) -> LogQuantity[Array]:
        """Return a one-dimensional array, sharing storage when NumPy permits."""
        return call_numpy_method(self, 'ravel', order=order)

    @overload
    def copy[S: _NumpyScalar](
        self: LogQuantity[_DTypeValue[S]],
        order: Literal['C', 'F', 'A', 'K'] = 'C',
    ) -> LogQuantity[_NumpyArrayOf[S]]: ...
    @overload
    def copy(
        self: LogQuantity[Array],
        order: Literal['C', 'F', 'A', 'K'] = 'C',
    ) -> LogQuantity[NumpyArray]: ...
    def copy(
        self: LogQuantity[Array],
        order: Literal['C', 'F', 'A', 'K'] = 'C',
    ) -> LogQuantity[Array]:
        """Copy into independent ndarray storage; the default order is `C`."""
        return call_numpy_method(self, 'copy', order=order)

    @overload
    def diagonal[S: _NumpyScalar](
        self: LogQuantity[_DTypeValue[S]],
        offset: SupportsIndex = 0,
        axis1: SupportsIndex = 0,
        axis2: SupportsIndex = 1,
    ) -> LogQuantity[_NumpyArrayOf[S]]: ...
    @overload
    def diagonal(
        self: LogQuantity[Array],
        offset: SupportsIndex = 0,
        axis1: SupportsIndex = 0,
        axis2: SupportsIndex = 1,
    ) -> LogQuantity[NumpyArray]: ...
    def diagonal(
        self: LogQuantity[Array],
        offset: SupportsIndex = 0,
        axis1: SupportsIndex = 0,
        axis2: SupportsIndex = 1,
    ) -> LogQuantity[Array]:
        """Select a diagonal with NumPy's view rules, retaining the coordinate."""
        return call_numpy_method(self, 'diagonal', offset=offset, axis1=axis1, axis2=axis2)

    @overload
    def mean(
        self: LogQuantity[_DTypeValue[_FloatingScalar]],
        axis: None = None,
        dtype: None = None,
        out: None = None,
        keepdims: Literal[False] = False,
        *,
        where: object = True,
    ) -> LogQuantity[_FloatingScalar]: ...
    @overload
    def mean(
        self: LogQuantity[_DTypeValue[_FloatingScalar]],
        axis: _Axis = None,
        dtype: None = None,
        out: None = None,
        keepdims: bool = False,
        *,
        where: object = True,
    ) -> LogQuantity[_NumpyValueOf[_FloatingScalar]]: ...
    @overload
    def mean(
        self: LogQuantity[_DTypeValue[_IntegerScalar]],
        axis: None = None,
        dtype: None = None,
        out: None = None,
        keepdims: Literal[False] = False,
        *,
        where: object = True,
    ) -> LogQuantity[_Float64]: ...
    @overload
    def mean(
        self: LogQuantity[_DTypeValue[_IntegerScalar]],
        axis: _Axis = None,
        dtype: None = None,
        out: None = None,
        keepdims: bool = False,
        *,
        where: object = True,
    ) -> LogQuantity[_NumpyValueOf[_Float64]]: ...
    @overload
    def mean[S: _NumpyNumber](
        self: LogQuantity[Array],
        axis: None = None,
        *,
        dtype: type[S] | _NumpyDTypeOf[S],
        out: None = None,
        keepdims: Literal[False] = False,
        where: object = True,
    ) -> LogQuantity[S]: ...
    @overload
    def mean[S: _NumpyNumber](
        self: LogQuantity[Array],
        axis: _Axis = None,
        *,
        dtype: type[S] | _NumpyDTypeOf[S],
        out: None = None,
        keepdims: bool = False,
        where: object = True,
    ) -> LogQuantity[_NumpyValueOf[S]]: ...
    @overload
    def mean(
        self: LogQuantity[Array],
        axis: _Axis = None,
        dtype: object = None,
        out: None = None,
        keepdims: bool = False,
        *,
        where: object = True,
    ) -> LogQuantity[NumpyValue]: ...
    @overload
    def mean[O: WritableArray](
        self: LogQuantity[Array],
        axis: _Axis,
        dtype: object,
        out: LogQuantity[O],
        keepdims: bool = False,
        *,
        where: object = True,
    ) -> LogQuantity[O]: ...
    @overload
    def mean[O: WritableArray](
        self: LogQuantity[Array],
        axis: _Axis = None,
        dtype: object = None,
        *,
        out: LogQuantity[O],
        keepdims: bool = False,
        where: object = True,
    ) -> LogQuantity[O]: ...
    def mean(
        self: LogQuantity[Array],
        axis: _Axis = None,
        dtype: object = None,
        out: LogQuantity[Array] | None = None,
        keepdims: bool = False,
        *,
        where: object = True,
    ) -> LogQuantity[Array]:
        """Average stored readings, using the existing NumPy unit and output rules."""
        return call_numpy_method(
            self,
            'mean',
            axis=axis,
            dtype=dtype,
            out=out,
            keepdims=keepdims,
            where=where,
        )

    @overload
    def std(
        self: LogQuantity[_DTypeValue[_FloatingScalar]],
        axis: None = None,
        dtype: None = None,
        out: None = None,
        ddof: int | float = ...,
        keepdims: Literal[False] = False,
        *,
        where: object = True,
        mean: Never = ...,
        correction: int | float = ...,
    ) -> Quantity[_FloatingScalar]: ...
    @overload
    def std(
        self: LogQuantity[_DTypeValue[_FloatingScalar]],
        axis: _Axis = None,
        dtype: None = None,
        out: None = None,
        ddof: int | float = ...,
        keepdims: bool = False,
        *,
        where: object = True,
        mean: Never = ...,
        correction: int | float = ...,
    ) -> Quantity[_NumpyValueOf[_FloatingScalar]]: ...
    @overload
    def std(
        self: LogQuantity[_DTypeValue[_IntegerScalar]],
        axis: None = None,
        dtype: None = None,
        out: None = None,
        ddof: int | float = ...,
        keepdims: Literal[False] = False,
        *,
        where: object = True,
        mean: Never = ...,
        correction: int | float = ...,
    ) -> Quantity[_Float64]: ...
    @overload
    def std(
        self: LogQuantity[_DTypeValue[_IntegerScalar]],
        axis: _Axis = None,
        dtype: None = None,
        out: None = None,
        ddof: int | float = ...,
        keepdims: bool = False,
        *,
        where: object = True,
        mean: Never = ...,
        correction: int | float = ...,
    ) -> Quantity[_NumpyValueOf[_Float64]]: ...
    @overload
    def std(
        self: LogQuantity[Array],
        axis: _Axis = None,
        dtype: object = None,
        out: None = None,
        ddof: object = ...,
        keepdims: bool = False,
        *,
        where: object = True,
        mean: object = ...,
        correction: object = ...,
    ) -> Quantity[NumpyValue]: ...
    @overload
    def std[O: WritableArray](
        self: LogQuantity[Array],
        axis: _Axis,
        dtype: object,
        out: Quantity[O],
        ddof: object = ...,
        keepdims: bool = False,
        *,
        where: object = True,
        mean: object = ...,
        correction: object = ...,
    ) -> Quantity[O]: ...
    @overload
    def std[O: WritableArray](
        self: LogQuantity[Array],
        axis: _Axis = None,
        dtype: object = None,
        *,
        out: Quantity[O],
        ddof: object = ...,
        keepdims: bool = False,
        where: object = True,
        mean: object = ...,
        correction: object = ...,
    ) -> Quantity[O]: ...
    def std(
        self: LogQuantity[Array],
        axis: _Axis = None,
        dtype: object = None,
        out: Quantity[Array] | None = None,
        ddof: object = _UNSET,
        keepdims: bool = False,
        *,
        where: object = True,
        mean: object = _UNSET,
        correction: object = _UNSET,
    ) -> Quantity[Array]:
        """Return a difference standard deviation using NumPy unit/output rules."""
        return call_numpy_method(
            self,
            'std',
            axis=axis,
            dtype=dtype,
            out=out,
            ddof=ddof,
            keepdims=keepdims,
            where=where,
            mean=mean,
            correction=correction,
        )

    @overload
    def var(
        self: LogQuantity[_DTypeValue[_FloatingScalar]],
        axis: None = None,
        dtype: None = None,
        out: None = None,
        ddof: int | float = ...,
        keepdims: Literal[False] = False,
        *,
        where: object = True,
        mean: Never = ...,
        correction: int | float = ...,
    ) -> Quantity[_FloatingScalar]: ...
    @overload
    def var(
        self: LogQuantity[_DTypeValue[_FloatingScalar]],
        axis: _Axis = None,
        dtype: None = None,
        out: None = None,
        ddof: int | float = ...,
        keepdims: bool = False,
        *,
        where: object = True,
        mean: Never = ...,
        correction: int | float = ...,
    ) -> Quantity[_NumpyValueOf[_FloatingScalar]]: ...
    @overload
    def var(
        self: LogQuantity[_DTypeValue[_IntegerScalar]],
        axis: None = None,
        dtype: None = None,
        out: None = None,
        ddof: int | float = ...,
        keepdims: Literal[False] = False,
        *,
        where: object = True,
        mean: Never = ...,
        correction: int | float = ...,
    ) -> Quantity[_Float64]: ...
    @overload
    def var(
        self: LogQuantity[_DTypeValue[_IntegerScalar]],
        axis: _Axis = None,
        dtype: None = None,
        out: None = None,
        ddof: int | float = ...,
        keepdims: bool = False,
        *,
        where: object = True,
        mean: Never = ...,
        correction: int | float = ...,
    ) -> Quantity[_NumpyValueOf[_Float64]]: ...
    @overload
    def var(
        self: LogQuantity[Array],
        axis: _Axis = None,
        dtype: object = None,
        out: None = None,
        ddof: object = ...,
        keepdims: bool = False,
        *,
        where: object = True,
        mean: object = ...,
        correction: object = ...,
    ) -> Quantity[NumpyValue]: ...
    @overload
    def var[O: WritableArray](
        self: LogQuantity[Array],
        axis: _Axis,
        dtype: object,
        out: Quantity[O],
        ddof: object = ...,
        keepdims: bool = False,
        *,
        where: object = True,
        mean: object = ...,
        correction: object = ...,
    ) -> Quantity[O]: ...
    @overload
    def var[O: WritableArray](
        self: LogQuantity[Array],
        axis: _Axis = None,
        dtype: object = None,
        *,
        out: Quantity[O],
        ddof: object = ...,
        keepdims: bool = False,
        where: object = True,
        mean: object = ...,
        correction: object = ...,
    ) -> Quantity[O]: ...
    def var(
        self: LogQuantity[Array],
        axis: _Axis = None,
        dtype: object = None,
        out: Quantity[Array] | None = None,
        ddof: object = _UNSET,
        keepdims: bool = False,
        *,
        where: object = True,
        mean: object = _UNSET,
        correction: object = _UNSET,
    ) -> Quantity[Array]:
        """Return a variance in squared difference units using NumPy unit/output rules."""
        return call_numpy_method(
            self,
            'var',
            axis=axis,
            dtype=dtype,
            out=out,
            ddof=ddof,
            keepdims=keepdims,
            where=where,
            mean=mean,
            correction=correction,
        )

    @overload
    def min[S: _NumpyNumber](
        self: LogQuantity[_DTypeValue[S]],
        axis: None = None,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: object = ...,
        where: object = True,
    ) -> LogQuantity[S]: ...
    @overload
    def min[S: _NumpyNumber](
        self: LogQuantity[_DTypeValue[S]],
        axis: _Axis = None,
        out: None = None,
        keepdims: bool = False,
        initial: object = ...,
        where: object = True,
    ) -> LogQuantity[_NumpyValueOf[S]]: ...
    @overload
    def min(
        self: LogQuantity[Array],
        axis: _Axis = None,
        out: None = None,
        keepdims: bool = False,
        initial: object = ...,
        where: object = True,
    ) -> LogQuantity[NumpyValue]: ...
    @overload
    def min[O: WritableArray](
        self: LogQuantity[Array],
        axis: _Axis,
        out: LogQuantity[O],
        keepdims: bool = False,
        initial: object = ...,
        where: object = True,
    ) -> LogQuantity[O]: ...
    @overload
    def min[O: WritableArray](
        self: LogQuantity[Array],
        axis: _Axis = None,
        *,
        out: LogQuantity[O],
        keepdims: bool = False,
        initial: object = ...,
        where: object = True,
    ) -> LogQuantity[O]: ...
    def min(
        self: LogQuantity[Array],
        axis: _Axis = None,
        out: LogQuantity[Array] | None = None,
        keepdims: bool = False,
        initial: object = _UNSET,
        where: object = True,
    ) -> LogQuantity[Array]:
        """Return the minimum, retaining the unit or coordinate and fixed out rules."""
        return call_numpy_method(
            self,
            'min',
            axis=axis,
            out=out,
            keepdims=keepdims,
            initial=initial,
            where=where,
        )

    @overload
    def max[S: _NumpyNumber](
        self: LogQuantity[_DTypeValue[S]],
        axis: None = None,
        out: None = None,
        keepdims: Literal[False] = False,
        initial: object = ...,
        where: object = True,
    ) -> LogQuantity[S]: ...
    @overload
    def max[S: _NumpyNumber](
        self: LogQuantity[_DTypeValue[S]],
        axis: _Axis = None,
        out: None = None,
        keepdims: bool = False,
        initial: object = ...,
        where: object = True,
    ) -> LogQuantity[_NumpyValueOf[S]]: ...
    @overload
    def max(
        self: LogQuantity[Array],
        axis: _Axis = None,
        out: None = None,
        keepdims: bool = False,
        initial: object = ...,
        where: object = True,
    ) -> LogQuantity[NumpyValue]: ...
    @overload
    def max[O: WritableArray](
        self: LogQuantity[Array],
        axis: _Axis,
        out: LogQuantity[O],
        keepdims: bool = False,
        initial: object = ...,
        where: object = True,
    ) -> LogQuantity[O]: ...
    @overload
    def max[O: WritableArray](
        self: LogQuantity[Array],
        axis: _Axis = None,
        *,
        out: LogQuantity[O],
        keepdims: bool = False,
        initial: object = ...,
        where: object = True,
    ) -> LogQuantity[O]: ...
    def max(
        self: LogQuantity[Array],
        axis: _Axis = None,
        out: LogQuantity[Array] | None = None,
        keepdims: bool = False,
        initial: object = _UNSET,
        where: object = True,
    ) -> LogQuantity[Array]:
        """Return the maximum, retaining the unit or coordinate and fixed out rules."""
        return call_numpy_method(
            self,
            'max',
            axis=axis,
            out=out,
            keepdims=keepdims,
            initial=initial,
            where=where,
        )

    @overload
    def flatten[S: _NumpyScalar](
        self: LogQuantity[_DTypeValue[S]], order: str = 'C'
    ) -> LogQuantity[_NumpyArrayOf[S]]: ...

    @overload
    def flatten(self: LogQuantity[Array], order: str = 'C') -> LogQuantity[NumpyArray]: ...

    def flatten(self: LogQuantity[Array], order: str = 'C') -> LogQuantity[NumpyArray]:
        return LogQuantity(self._array_value().flatten(order), self.unit)

    @classmethod
    @overload
    def from_quantity(
        cls, quantity: Quantity[Array], unit: str | Unit | LogUnit, /
    ) -> LogQuantity[Array]: ...

    @classmethod
    @overload
    def from_quantity(
        cls, quantity: Quantity[Decimal], unit: str | Unit | LogUnit, /
    ) -> LogQuantity[Decimal]: ...

    @classmethod
    @overload
    def from_quantity(
        cls, quantity: Quantity[Magnitude], unit: str | Unit | LogUnit, /
    ) -> LogQuantity[Magnitude]: ...

    @classmethod
    def from_quantity(
        cls, quantity: Quantity[Magnitude], unit: str | Unit | LogUnit, /
    ) -> LogQuantity[Magnitude]:
        """Explicitly map a physical Quantity to a logarithmic reading."""
        if not isinstance(quantity, Quantity):
            error_message = 'Logarithmic input must be a physical Quantity.'
            raise TypeError(error_message)
        coordinate = _as_log_unit(unit)
        return cls(coordinate._mapping._reading_from(quantity.value, quantity.unit), coordinate)
