"""Optional NumPy operation dispatch and numerical kernels.

Operand validation, normalization and scaling are shared through numpy_operands;
array construction and magnitude conversion do not need this dispatcher.
Fixed-buffer writes are delegated to numpy_writes after the kernel returns.

An identity scale retains storage. Integral scales use a Python int multiplier;
nonintegral rational scales use one Python float multiplier, and irrational
scales use Factor's approximation. NumPy then controls promotion and errors.
No Fraction/Decimal object arrays are produced. Explicit outputs write
only after computing, converting, and casting a temporary result.
"""

import math
import operator
import sys
import warnings
from decimal import Decimal
from fractions import Fraction
from functools import partial
from typing import Any, Literal, cast

import numpy as np  # pyright: ignore[reportMissingImports]

from .._coordinates.resolve import _Coordinate
from .._coordinates.resolve import convert_point as convert
from .._operands import _Point, linear_unit
from ..affinequantity import AffineQuantity
from ..dimension import DIMENSIONLESS
from ..exceptions import _WARNING_SKIP_PREFIXES, DimensionError, UnitOperationError
from ..factor import Factor, one
from ..logquantity import LogQuantity
from ..quantity import Quantity
from ..unit import Unit
from . import as_exponent
from .conversion import compatible
from .numpy_operands import (
    _UNITLESS,
    _align_operands,
    _boolean_condition,
    _comparison_factors,
    _delta_unit,
    _integration_coordinates,
    _is_numpy_magnitude,
    _is_supported_operand,
    _linear_comparison_values,
    _linear_parts,
    _numeric_value,
    _operand_parts,
    _raw_linear_parts,
    _selection_parts,
    _snapshot_index,
    _validate_dtype,
    _validate_where,
    _wrap,
    scale_magnitude,
    wide_affine_magnitude,
)
from .numpy_typing import _UNSET
from .numpy_writes import _write_output, _write_outputs

_MATRIX_VECTOR_UFUNCS = tuple(
    value for name in ('matvec', 'vecmat') if isinstance(value := getattr(np, name, None), np.ufunc)
)

_COMPARISON_UFUNCS = {
    operator.eq: np.equal,
    operator.ne: np.not_equal,
    operator.lt: np.less,
    operator.le: np.less_equal,
    operator.gt: np.greater,
    operator.ge: np.greater_equal,
}

_COMPARISON_UFUNC_SET = frozenset(_COMPARISON_UFUNCS.values())
_MULTIPLICATIVE_UFUNCS = frozenset(
    (np.multiply, np.divide, np.true_divide, np.matmul, np.vecdot, *_MATRIX_VECTOR_UFUNCS)
)
_PRESERVE_UNIT_UFUNCS = frozenset(
    (
        np.positive,
        np.negative,
        np.absolute,
        np.fabs,
        np.conjugate,
        np.floor,
        np.ceil,
        np.trunc,
        np.rint,
    )
)
_DIMENSIONLESS_UFUNCS = frozenset(
    (
        np.sin,
        np.cos,
        np.tan,
        np.sinh,
        np.cosh,
        np.tanh,
        np.arcsinh,
        np.arccosh,
        np.arctanh,
        np.exp,
        np.expm1,
        np.exp2,
        np.log,
        np.log2,
        np.log10,
        np.log1p,
    )
)
_UFUNC_OPTIONS = frozenset(('where', 'dtype', 'casting', 'order', 'subok'))


def dispatch_ufunc(ufunc: Any, method: str, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if method != '__call__':
        from .numpy_writes import dispatch_method

        return dispatch_method(ufunc, method, inputs, kwargs)
    if ufunc in (np.modf, np.frexp, np.divmod):
        return _dispatch_multi_output(ufunc, inputs, kwargs)
    outputs = kwargs.get('out', ())
    if any(x is not None for x in outputs):
        if ufunc.nout != 1 or len(outputs) != 1:
            return NotImplemented
        target = outputs[0]
        if ufunc in _COMPARISON_UFUNC_SET or ufunc in (
            np.isfinite,
            np.isnan,
            np.isinf,
            np.signbit,
        ):
            if type(target) is not np.ndarray or target.dtype.kind != 'b':
                return NotImplemented
        elif not isinstance(target, (Quantity, _Point)):
            return NotImplemented
        options = {k: v for k, v in kwargs.items() if k != 'out'}
        result = _dispatch_ufunc(ufunc, inputs, options)
        if result is NotImplemented:
            return NotImplemented
        return _write_output(
            result,
            target,
            where=options.get('where', True),
            casting=options.get('casting', 'same_kind'),
            broadcast=True,
        )
    return _dispatch_ufunc(ufunc, inputs, kwargs)


def _dispatch_multi_output(ufunc: Any, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    outputs = kwargs.get('out', (None, None))
    if len(outputs) != 2:
        return NotImplemented
    for index, target in enumerate(outputs):
        if target is None:
            continue
        if ufunc is np.frexp and index == 1:
            if type(target) is not np.ndarray or target.dtype.kind not in 'iu':
                return NotImplemented
        elif not isinstance(target, (Quantity, _Point)):
            return NotImplemented
    options = {k: v for k, v in kwargs.items() if k != 'out'}
    result = _dispatch_ufunc(ufunc, inputs, options)
    if result is NotImplemented:
        return NotImplemented
    return _write_outputs(
        result,
        outputs,
        where=options.get('where', True),
        casting=options.get('casting', 'same_kind'),
    )


def _dispatch_ufunc(ufunc: Any, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    has_coordinate = False
    has_point = False
    for value in inputs:
        if isinstance(value, Unit):
            continue
        if isinstance(value, _Coordinate):
            has_coordinate = True
            continue
        if not _is_supported_operand(value):
            return NotImplemented
        has_point |= isinstance(value, _Point)
    if kwargs:
        if any(x is not None for x in kwargs.get('out', ())):
            return NotImplemented
        if 'out' in kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k != 'out'}
    if ufunc is np.matmul and isinstance(inputs[1], (Unit, _Coordinate)):
        if isinstance(inputs[0], (Quantity, _Point, Unit, _Coordinate)):
            raise TypeError('Only a bare numeric magnitude can construct a point with @.')
        if kwargs:
            return NotImplemented
        return (
            inputs[1].__rmatmul__(inputs[0])
            if isinstance(inputs[1], _Coordinate)
            else AffineQuantity(inputs[0], inputs[1])
        )
    if has_coordinate:
        inputs = tuple(linear_unit(x) if isinstance(x, _Coordinate) else x for x in inputs)
    if has_point:
        return _affine_ufunc(ufunc, inputs, kwargs)
    if kwargs:
        allowed = _UFUNC_OPTIONS | {'axis', 'axes'} if ufunc is np.vecdot else _UFUNC_OPTIONS
        if kwargs.keys() - allowed:
            return NotImplemented
        _validate_where(kwargs.get('where', True))
    # Explicit dtype=object/str/etc must not escape the supported numerical domain.
    if 'dtype' in kwargs and np.dtype(kwargs['dtype']).kind not in 'biufc':
        return NotImplemented
    if 'where' in kwargs:
        # A masked temporary intentionally has unspecified unused elements.
        kwargs = {**kwargs, 'out': (None,) * ufunc.nout}
    # Input scaling is part of the elementwise calculation, so it uses the
    # same mask as the numerical kernel and the final output conversion.
    where = kwargs.get('where', True)
    if ufunc in _MULTIPLICATIVE_UFUNCS:
        a, u = _linear_parts(inputs[0])
        b, v = _linear_parts(inputs[1])
        # Unit multiplication constructs a Quantity without copying the array.
        if ufunc is np.multiply and not kwargs:
            if isinstance(inputs[0], Unit):
                return Quantity(b, u * v)
            if isinstance(inputs[1], Unit):
                return Quantity(a, u * v)
        if ufunc in (np.divide, np.true_divide) and isinstance(inputs[1], Unit) and not kwargs:
            return Quantity(a, u / v)
        unit = u / v if ufunc in (np.divide, np.true_divide) else u * v
        return Quantity(ufunc(a, b, **kwargs), unit)
    if ufunc in _PRESERVE_UNIT_UFUNCS:
        a, unit = _linear_parts(inputs[0])
        return Quantity(ufunc(a, **kwargs), unit)
    if ufunc in _DIMENSIONLESS_UFUNCS:
        a, unit = _linear_parts(inputs[0])
        if unit.dimension != DIMENSIONLESS:
            error_message = (
                f'{ufunc.__name__} requires dimensionless input; got unit '
                f'{str(unit)!r} (dimension {unit.dimension}). '
                'Divide by a reference quantity with the same dimension first.'
            )
            raise DimensionError(error_message)
        return Quantity(ufunc(scale_magnitude(a, unit.factor, where=where), **kwargs), _UNITLESS)
    if ufunc in (np.add, np.subtract):
        if any(isinstance(x, Unit) for x in inputs):
            return NotImplemented
        a, b, unit = _align_operands(*inputs, where=where, operation=ufunc.__name__)
        return Quantity(ufunc(a, b, **kwargs), unit)
    if ufunc in (np.minimum, np.maximum, np.fmin, np.fmax):
        a, b, unit = _selection_parts(*inputs, where=where)
        return Quantity(ufunc(a, b, **kwargs), unit)
    if ufunc in (np.remainder, np.fmod, np.floor_divide, np.divmod):
        a, b, unit = _align_operands(*inputs, where=where)
        result = ufunc(a, b, **kwargs)
        if ufunc is np.divmod:
            return Quantity(result[0], _UNITLESS), Quantity(result[1], unit)
        return Quantity(result, _UNITLESS if ufunc is np.floor_divide else unit)
    if ufunc is np.copysign:
        a, unit = _linear_parts(inputs[0])
        b, _ = _linear_parts(inputs[1])
        return Quantity(ufunc(a, b, **kwargs), unit)
    if ufunc in (np.logaddexp, np.logaddexp2):
        a, u = _linear_parts(inputs[0])
        b, v = _linear_parts(inputs[1])
        if u.dimension != DIMENSIONLESS or v.dimension != DIMENSIONLESS:
            error_message = 'This function requires dimensionless inputs.'
            raise DimensionError(error_message)
        return Quantity(
            ufunc(
                scale_magnitude(a, u.factor, where=where),
                scale_magnitude(b, v.factor, where=where),
                **kwargs,
            ),
            _UNITLESS,
        )
    if ufunc in (np.hypot, np.arctan2):
        a, b, unit = _align_operands(*inputs, where=where)
        if unit.dimension != unit.dimension.physical:
            raise DimensionError('Convert logarithmic quantities to physical ratios first.')
        return Quantity(ufunc(a, b, **kwargs), Unit('rad') if ufunc is np.arctan2 else unit)
    if ufunc in _COMPARISON_UFUNC_SET:
        values = _linear_comparison_values(*inputs, where=where)
        if values is None:
            if ufunc in (np.equal, np.not_equal):
                # Broadcast even when dimensions alone determine the answer.
                shape = np.broadcast_shapes(*(np.shape(_linear_parts(x)[0]) for x in inputs))
                result = np.full(shape, ufunc is np.not_equal, dtype=bool)
                return np.equal(result, True, **kwargs)
            error_message = 'Cannot compare quantities with different dimensions.'
            raise DimensionError(error_message)
        return ufunc(*values, **kwargs)
    a, unit = _linear_parts(inputs[0])
    if ufunc in (np.modf, np.frexp):
        first, second = ufunc(a, **kwargs)
        # Decompose the stored coordinates. Both modf parts, and the frexp
        # mantissa, carry the input unit; the binary exponent is a bare integer.
        return Quantity(first, unit), Quantity(second, unit) if ufunc is np.modf else second
    if ufunc is np.ldexp:
        exponent, exponent_unit = _linear_parts(inputs[1])
        if exponent_unit.dimension != DIMENSIONLESS:
            error_message = 'ldexp requires dimensionless integer exponents.'
            raise DimensionError(error_message)
        exponent = scale_magnitude(exponent, exponent_unit.factor, where=where)
        return Quantity(ufunc(a, exponent, **kwargs), unit)
    if ufunc is np.nextafter:
        a, b, unit = _align_operands(*inputs, where=where)
        return Quantity(ufunc(a, b, **kwargs), unit)
    if ufunc is np.spacing:
        return Quantity(ufunc(a, **kwargs), unit)
    if ufunc is np.heaviside:
        b, v = _linear_parts(inputs[1])
        if v.dimension != DIMENSIONLESS:
            error_message = 'heaviside requires a dimensionless value at zero.'
            raise DimensionError(error_message)
        return Quantity(ufunc(a, scale_magnitude(b, v.factor, where=where), **kwargs), _UNITLESS)
    if ufunc is np.sign:
        return Quantity(ufunc(a, **kwargs), _UNITLESS)
    if ufunc in (np.degrees, np.rad2deg, np.radians, np.deg2rad):
        if unit.dimension != DIMENSIONLESS:
            error_message = 'Angle conversion requires dimensionless input.'
            raise DimensionError(error_message)
        source = Unit('rad') if ufunc in (np.degrees, np.rad2deg) else Unit('deg')
        target = Unit('deg') if ufunc in (np.degrees, np.rad2deg) else Unit('rad')
        return Quantity(
            ufunc(scale_magnitude(a, unit.factor / source.factor, where=where), **kwargs), target
        )
    if ufunc in (np.isfinite, np.isnan, np.isinf, np.signbit):
        return ufunc(a, **kwargs)
    if ufunc in (np.square, np.sqrt, np.cbrt, np.reciprocal):
        power = {np.square: 2, np.sqrt: Fraction(1, 2), np.cbrt: Fraction(1, 3), np.reciprocal: -1}[
            ufunc
        ]
        return Quantity(ufunc(a, **kwargs), unit**power)
    if ufunc in (np.power, np.float_power):
        # Keep exact scalars intact until the formal exponent is known.
        raw, exponent_unit = _raw_linear_parts(inputs[1])
        if exponent_unit.dimension != DIMENSIONLESS:
            error_message = 'Exponents must be dimensionless.'
            raise DimensionError(error_message)
        if unit.dimension == DIMENSIONLESS:
            exponent = _power_magnitude(raw, exponent_unit.factor)
            a = _power_magnitude(a, unit.factor, where=where)
            unit = _UNITLESS
        else:
            exponent, power = _dimensional_exponent(raw, exponent_unit.factor)
            unit = unit**power
        if np.iscomplexobj(exponent) or not np.all(np.isfinite(exponent)):
            error_message = 'Exponents must be finite real values.'
            raise TypeError(error_message)
        return Quantity(ufunc(a, exponent, **kwargs), unit)
    if ufunc in (np.arcsin, np.arccos, np.arctan):
        if unit.dimension != DIMENSIONLESS:
            raise DimensionError('This function requires dimensionless input.')
        return Quantity(ufunc(scale_magnitude(a, unit.factor, where=where), **kwargs), Unit('rad'))
    # SciPy's public ufunc is already loaded when it dispatches here. Identity
    # lookup avoids importing SciPy or accepting an unrelated same-name ufunc.
    if ufunc is getattr(sys.modules.get('scipy.special'), 'jv', None):
        a, u = _linear_parts(inputs[0])
        b, v = _linear_parts(inputs[1])
        if u.dimension != DIMENSIONLESS or v.dimension != DIMENSIONLESS:
            error_message = 'Bessel order and argument must be dimensionless.'
            raise DimensionError(error_message)
        return Quantity(
            ufunc(
                scale_magnitude(a, u.factor, where=where),
                scale_magnitude(b, v.factor, where=where),
                **kwargs,
            ),
            _UNITLESS,
        )
    return NotImplemented


def apply_ufunc(name: str, *inputs: Any) -> Any:
    """Enter NumPy dispatch, including other operands' protocol overrides."""
    return getattr(np, name)(*inputs)


def compare(left: Any, right: Any, op: Any) -> Any:
    """Map Python comparisons at the optional NumPy boundary."""
    return _COMPARISON_UFUNCS[op](left, right)


def _convert_tolerance(value: Any, unit: Unit, name: str) -> Any:
    raw, source = _linear_parts(value)
    if not _is_supported_operand(value):
        error_message = f'{name} must be a real numeric scalar or array.'
        raise TypeError(error_message)
    raw = np.asarray(raw, dtype=np.result_type(raw, np.float64))
    if np.iscomplexobj(raw) or not np.all(np.isfinite(raw)) or np.any(np.less(raw, 0)):
        error_message = f'{name} must be finite and nonnegative.'
        raise ValueError(error_message)
    # Bare zero absolute tolerance is meaningful in any dimension.
    if (
        isinstance(source, _Coordinate)
        or isinstance(unit, _Coordinate)
        or not compatible(source, unit)
    ):
        if (
            name == 'abs_tol'
            and not isinstance(value, (Quantity, _Point))
            and np.all(np.equal(raw, 0))
        ):
            return raw
        error_message = f'{name} has an incompatible dimension.'
        raise DimensionError(error_message)
    try:
        result = scale_magnitude(raw, source.factor / unit.factor)
    except OverflowError:
        if np.all(np.equal(raw, 0)):
            return raw
        raise
    if not np.all(np.isfinite(result)):
        error_message = f'{name} must be finite after unit conversion.'
        raise ValueError(error_message)
    return result


def _close_values(left: Any, right: Any, *, symmetric: bool) -> tuple[Any, Any, Unit]:
    """Choose the comparison unit and promote both values before scaling."""
    a, u = _linear_parts(left)
    b, v = _linear_parts(right)
    if not compatible(u, v):
        error_message = f'Cannot compare quantities with units {str(u)!r} and {str(v)!r}.'
        raise DimensionError(error_message)
    if symmetric:
        left_factor, right_factor = _comparison_factors(u.factor, v.factor)
        unit = u / left_factor
    else:
        unit = u if isinstance(left, Quantity) else v
        left_factor, right_factor = u.factor / unit.factor, v.factor / unit.factor
    # An integer conversion can wrap even if the subsequent subtraction
    # uses floats. Use the same working precision for both operands.
    dtype = np.result_type(a, b, np.float64)
    a = scale_magnitude(np.asarray(a, dtype=dtype), left_factor)
    b = scale_magnitude(np.asarray(b, dtype=dtype), right_factor)
    return np.asarray(a), np.asarray(b), unit


def isclose(
    left: Any, right: Any, rel_tol: Any, abs_tol: Any, *, symmetric: bool, equal_nan: bool = False
) -> Any:
    if not _is_supported_operand(left) or not _is_supported_operand(right):
        error_message = 'isclose requires supported numeric magnitudes.'
        raise TypeError(error_message)
    if any(
        isinstance(x, (Quantity, _Point)) and isinstance(x.unit, _Coordinate) for x in (left, right)
    ):
        from .._coordinates.points import _isclose

        return _isclose(left, right, rel_tol, abs_tol, equal_nan=equal_nan)
    a, b, unit = _close_values(left, right, symmetric=symmetric)
    relative = _convert_tolerance(rel_tol, _UNITLESS, 'rel_tol')
    absolute = _convert_tolerance(abs_tol, unit, 'abs_tol')
    with np.errstate(invalid='ignore', over='ignore'):
        reference = np.maximum(np.abs(a), np.abs(b)) if symmetric else np.abs(b)
        limit = (
            np.maximum(relative * reference, absolute)
            if symmetric
            else absolute + relative * reference
        )
        result = (a == b) | (np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) <= limit))
    if equal_nan:
        result = result | (np.isnan(a) & np.isnan(b))
    return result


def dispatch_function(
    func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    if any(t not in (Quantity, AffineQuantity, LogQuantity, np.ndarray) for t in types):
        return NotImplemented
    # Move the named leading inputs needed by our shared positional handlers.
    # Positional-only inputs are deliberately absent from this finite mapping.
    if kwargs:
        names = _FUNCTION_INPUTS.get(func, ())
        if len(args) < len(names) and names[len(args)] in kwargs:
            kwargs = kwargs.copy()
            while len(args) < len(names) and names[len(args)] in kwargs:
                args += (kwargs.pop(names[len(args)]),)
    handler = _QUANTITY_FUNCTIONS.get(func)
    if handler is not None:
        if not args or not isinstance(args[0], (Quantity, _Point)):
            return NotImplemented
        if (
            isinstance(args[0].unit, _Coordinate)
            and func not in _POINT_FUNCTIONS
            and not (isinstance(args[0], AffineQuantity) and func in _AFFINE_FUNCTIONS)
        ):
            error_message = (
                'This NumPy function does not support coordinate points; convert explicitly.'
            )
            raise TypeError(error_message)
        if not _is_supported_operand(args[0]):
            return NotImplemented
        return handler(*args, **kwargs)
    if func in (
        np.block,
        np.nan_to_num,
        np.ediff1d,
        np.cumulative_sum,
        np.cumulative_prod,
        np.array_equal,
        np.array_equiv,
        np.isreal,
        np.iscomplex,
        np.isrealobj,
        np.iscomplexobj,
        np.shares_memory,
        np.may_share_memory,
        np.all,
        np.any,
        np.choose,
        np.select,
        np.unstack,
        np.i0,
        np.isposinf,
        np.isneginf,
        np.resize,
        np.trim_zeros,
        np.astype,
    ):
        from .numpy_misc import dispatch

        return dispatch(func, *args, **kwargs)
    if func in (np.copyto, np.put, np.put_along_axis, np.putmask, np.place, np.fill_diagonal):
        from .numpy_writes import FUNCTIONS

        return FUNCTIONS[func](*args, **kwargs)
    if func in (
        np.full_like,
        np.linspace,
        np.geomspace,
        np.logspace,
        np.meshgrid,
        np.pad,
        np.lib.stride_tricks.sliding_window_view,
    ):
        from .numpy_creation import FUNCTIONS

        return FUNCTIONS[func](*args, **kwargs)
    if func in _FFT_FUNCTIONS:
        return _fft(func, *args, **kwargs)
    if func in (np.cov, np.corrcoef):
        return _covariance(func, *args, **kwargs)
    if func in (
        np.histogram,
        np.histogram_bin_edges,
        np.histogram2d,
        np.histogramdd,
        np.digitize,
        np.bincount,
    ):
        from .numpy_histograms import dispatch

        return dispatch(func, *args, **kwargs)
    if func is np.ptp:
        return _ptp(*args, **kwargs)
    if func in (
        np.dot,
        np.linalg.matmul,
        np.linalg.outer,
        np.linalg.cross,
        np.linalg.tensordot,
        np.inner,
        np.outer,
        np.vdot,
        np.linalg.vecdot,
        np.tensordot,
        np.kron,
        np.cross,
        np.convolve,
        np.correlate,
    ):
        return _binary_product(func, *args, **kwargs)
    if func in (np.einsum, np.einsum_path):
        return _einsum(func, *args, **kwargs)
    if func is np.linalg.multi_dot:
        return _multi_dot(*args, **kwargs)
    if func is np.linalg.norm:
        return _norm(*args, **kwargs)
    if func in _LINALG_FUNCTIONS:
        return _LINALG_FUNCTIONS[func](*args, **kwargs)
    if func is np.trace:
        return _trace(*args, **kwargs)
    if func is np.where:
        return _where(*args, **kwargs)
    if func is np.clip:
        return _clip(*args, **kwargs)
    if func is np.interp:
        return _interp(*args, **kwargs)
    if func in (np.atleast_1d, np.atleast_2d, np.atleast_3d, np.broadcast_arrays):
        return _multiple_arrays(func, *args, **kwargs)
    if func in (np.hstack, np.vstack, np.dstack, np.column_stack):
        return _stack_arrays(func, *args, **kwargs)
    if func is np.append:
        return _append(*args, **kwargs)
    if func is np.insert:
        return _insert(*args, **kwargs)
    if func is np.compress:
        return _compress(*args, **kwargs)
    if func is np.extract:
        return _extract(*args, **kwargs)
    if func is np.lexsort:
        return _lexsort(*args, **kwargs)
    if func is np.searchsorted:
        return _searchsorted(*args, **kwargs)
    if func in (np.isin, np.intersect1d, np.union1d, np.setdiff1d, np.setxor1d):
        return _set_operation(func, *args, **kwargs)
    if (
        args
        and isinstance(args[0], (Quantity, _Point))
        and isinstance(args[0].unit, _Coordinate)
        and func not in _POINT_FUNCTIONS
        and func not in (np.isclose, np.allclose, np.diff, np.gradient)
    ):
        error_message = (
            'This NumPy function does not support coordinate points; convert explicitly.'
        )
        raise TypeError(error_message)
    if func in (np.isclose, np.allclose):
        return _close_comparison(func, *args, **kwargs)
    if func in (np.concatenate, np.stack):
        return _join_arrays(func, *args, **kwargs)
    if func is np.trapezoid:
        return _trapezoid(*args, **kwargs)
    if func is np.diff:
        return _diff(*args, **kwargs)
    if func is np.gradient:
        return _gradient(*args, **kwargs)
    return NotImplemented


def _fft(func: Any, a: Any, *args: Any, **kwargs: Any) -> Any:
    if not _is_supported_operand(a):
        error_message = 'FFT requires numeric scalars, ndarrays or linear quantities.'
        raise TypeError(error_message)
    values, unit = _linear_parts(a)
    # Every supported transform has three options followed by out, after a:
    # n/axis/norm for 1-D transforms, or s/axes/norm for multidimensional ones.
    if len(args) > 4 or (len(args) == 4 and 'out' in kwargs):
        error_message = 'Supply at most three FFT options and one output buffer.'
        raise TypeError(error_message)
    if len(args) == 4:
        args, out = args[:3], args[3]
    else:
        out = kwargs.pop('out', None)
    result = Quantity(_call_with_warnings(func, values, *args, **kwargs), unit)
    return _write_output(result, out)


_FFT_FUNCTIONS = {
    np.fft.fft,
    np.fft.ifft,
    np.fft.fft2,
    np.fft.ifft2,
    np.fft.fftn,
    np.fft.ifftn,
    np.fft.rfft,
    np.fft.irfft,
    np.fft.rfft2,
    np.fft.irfft2,
    np.fft.rfftn,
    np.fft.irfftn,
    np.fft.hfft,
    np.fft.ihfft,
}


def _linalg_parts(value: Any) -> tuple[Any, Unit]:
    if not _is_supported_operand(value):
        error_message = 'Linear algebra requires numeric scalars, ndarrays or linear quantities.'
        raise TypeError(error_message)
    return _linear_parts(value)


def _linalg_cutoff(value: Any, unit: Unit, name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        value = np.asarray(value)
    raw, source = _linalg_parts(value)
    if np.iscomplexobj(raw):
        error_message = f'{name} must be real.'
        raise TypeError(error_message)
    # Bare cutoffs are in the stored numerical domain, as in NumPy. Quantity
    # cutoffs explicitly specify either an absolute unit or a relative scale.
    if isinstance(value, Quantity):
        if not compatible(source, unit):
            error_message = f'{name} has an incompatible dimension or logarithmic degree.'
            raise DimensionError(error_message)
        return scale_magnitude(raw, source.factor / unit.factor)
    return raw


def _solve(a: Any, b: Any) -> Any:
    av, au = _linalg_parts(a)
    bv, bu = _linalg_parts(b)
    return Quantity(np.linalg.solve(av, bv), bu / au)


def _tensorsolve(a: Any, b: Any, axes: Any = None) -> Any:
    av, au = _linalg_parts(a)
    bv, bu = _linalg_parts(b)
    return Quantity(np.linalg.tensorsolve(av, bv, axes=axes), bu / au)


def _lstsq(a: Any, b: Any, rcond: Any = None) -> Any:
    av, au = _linalg_parts(a)
    bv, bu = _linalg_parts(b)
    solution, residuals, rank, singular = np.linalg.lstsq(
        av, bv, rcond=_linalg_cutoff(rcond, _UNITLESS, 'rcond')
    )
    return Quantity(solution, bu / au), Quantity(residuals, bu**2), rank, Quantity(singular, au)


def _inverse(func: Any, a: Any, *args: Any, **kwargs: Any) -> Any:
    values, unit = _linalg_parts(a)
    return Quantity(func(values, *args, **kwargs), unit**-1)


def _pinv(a: Any, rcond: Any = None, hermitian: bool = False, *, rtol: Any = _UNSET) -> Any:
    options = {} if rtol is _UNSET else {'rtol': _linalg_cutoff(rtol, _UNITLESS, 'rtol')}
    return _inverse(
        np.linalg.pinv,
        a,
        rcond=_linalg_cutoff(rcond, _UNITLESS, 'rcond'),
        hermitian=hermitian,
        **options,
    )


def _matrix_power(a: Any, n: Any) -> Any:
    values, unit = _linalg_parts(a)
    result = np.linalg.matrix_power(values, n)
    return Quantity(result, unit ** operator.index(n))


def _det(a: Any) -> Any:
    values, unit = _linalg_parts(a)
    result = np.linalg.det(values)
    return Quantity(result, unit ** values.shape[-1])


def _norm_result(func: Any, x: Any, **kwargs: Any) -> Any:
    values, unit = _linalg_parts(x)
    ord = kwargs['ord']
    if isinstance(ord, (Quantity, _Point, Unit, _Coordinate)):
        error_message = 'Norm order must be a bare number or a matrix norm string.'
        raise TypeError(error_message)
    result = func(values, **kwargs)
    return Quantity(result, _UNITLESS if ord == 0 else unit)


def _norm(x: Any, ord: Any = None, axis: Any = None, keepdims: bool = False) -> Any:
    return _norm_result(np.linalg.norm, x, ord=ord, axis=axis, keepdims=keepdims)


def _vector_norm(x: Any, /, *, axis: Any = None, keepdims: bool = False, ord: Any = 2) -> Any:
    return _norm_result(np.linalg.vector_norm, x, ord=ord, axis=axis, keepdims=keepdims)


def _matrix_norm(x: Any, /, *, keepdims: bool = False, ord: Any = 'fro') -> Any:
    return _norm_result(np.linalg.matrix_norm, x, ord=ord, keepdims=keepdims)


def _cond(x: Any, p: Any = None) -> Any:
    values, _ = _linalg_parts(x)
    if isinstance(p, (Quantity, _Point, Unit, _Coordinate)):
        error_message = 'Condition number order must be a bare number or a matrix norm string.'
        raise TypeError(error_message)
    return Quantity(np.linalg.cond(values, p=p), _UNITLESS)


def _matrix_rank(A: Any, tol: Any = None, hermitian: bool = False, *, rtol: Any = None) -> Any:
    values, unit = _linalg_parts(A)
    return np.linalg.matrix_rank(
        values,
        tol=_linalg_cutoff(tol, unit, 'tol'),
        hermitian=hermitian,
        rtol=_linalg_cutoff(rtol, _UNITLESS, 'rtol'),
    )


def _qr(a: Any, mode: str = 'reduced') -> Any:
    values, unit = _linalg_parts(a)
    if mode not in ('reduced', 'complete', 'r'):
        error_message = (
            'Quantity QR supports only reduced, complete and r modes; '
            'packed raw and deprecated modes are unsupported.'
        )
        raise ValueError(error_message)
    # NumPy's result stubs only allow ndarray fields; dispatch replaces them
    # with quantities while retaining the native namedtuple container.
    result: Any = np.linalg.qr(values, mode=mode)
    if mode == 'r':
        return Quantity(result, unit)
    return result._replace(Q=Quantity(result.Q, _UNITLESS), R=Quantity(result.R, unit))


def _cholesky(a: Any, /, *, upper: bool = False) -> Any:
    values, unit = _linalg_parts(a)
    # NumPy 2.1 supports upper at runtime, but its stubs omit the keyword.
    cholesky = cast(Any, np.linalg.cholesky)
    return Quantity(cholesky(values, upper=upper), unit ** Fraction(1, 2))


def _svd(
    a: Any, full_matrices: bool = True, compute_uv: bool = True, hermitian: bool = False
) -> Any:
    values, unit = _linalg_parts(a)
    result: Any = np.linalg.svd(
        values, full_matrices=full_matrices, compute_uv=compute_uv, hermitian=hermitian
    )
    if not compute_uv:
        return Quantity(result, unit)
    return result._replace(
        U=Quantity(result.U, _UNITLESS),
        S=Quantity(result.S, unit),
        Vh=Quantity(result.Vh, _UNITLESS),
    )


def _svdvals(x: Any, /) -> Any:
    values, unit = _linalg_parts(x)
    return Quantity(np.linalg.svdvals(values), unit)


def _eigen(func: Any, a: Any, *args: Any, **kwargs: Any) -> Any:
    values, unit = _linalg_parts(a)
    result = func(values, *args, **kwargs)
    if isinstance(result, tuple):
        return cast(Any, result)._replace(
            eigenvalues=Quantity(result[0], unit), eigenvectors=Quantity(result[1], _UNITLESS)
        )
    return Quantity(result, unit)


_LINALG_FUNCTIONS = {
    np.linalg.solve: _solve,
    np.linalg.tensorsolve: _tensorsolve,
    np.linalg.lstsq: _lstsq,
    np.linalg.inv: partial(_inverse, np.linalg.inv),
    np.linalg.pinv: _pinv,
    np.linalg.tensorinv: partial(_inverse, np.linalg.tensorinv),
    np.linalg.matrix_power: _matrix_power,
    np.linalg.det: _det,
    np.linalg.vector_norm: _vector_norm,
    np.linalg.matrix_norm: _matrix_norm,
    np.linalg.cond: _cond,
    np.linalg.matrix_rank: _matrix_rank,
    np.linalg.qr: _qr,
    np.linalg.cholesky: _cholesky,
    np.linalg.svd: _svd,
    np.linalg.svdvals: _svdvals,
    np.linalg.eig: partial(_eigen, np.linalg.eig),
    np.linalg.eigh: partial(_eigen, np.linalg.eigh),
    np.linalg.eigvals: partial(_eigen, np.linalg.eigvals),
    np.linalg.eigvalsh: partial(_eigen, np.linalg.eigvalsh),
}


def _product_parts(operands: Any) -> tuple[list[Any], Unit]:
    values = []
    unit = _UNITLESS
    for operand in operands:
        if not _is_supported_operand(operand):
            error_message = 'Products require numeric scalars, ndarrays or linear quantities.'
            raise TypeError(error_message)
        value, source = _linear_parts(operand)
        # The first operand already supplies a complete immutable Unit.
        unit = unit * source if values else source
        values.append(value)
    return values, unit


def _binary_product(func: Any, a: Any, b: Any, *args: Any, **kwargs: Any) -> Any:
    values, unit = _product_parts((a, b))
    out = None
    if func in (np.dot, np.outer):
        if args:
            if len(args) != 1 or 'out' in kwargs:
                error_message = 'Supply out once.'
                raise TypeError(error_message)
            out, args = args[0], ()
        else:
            out = kwargs.pop('out', None)
    value = (
        _call_with_warnings(func, *values, *args, **kwargs)
        if func is np.cross
        else func(*values, *args, **kwargs)
    )
    return _write_output(_wrap(value, unit), out)


def _einsum(func: Any, *operands: Any, **kwargs: Any) -> Any:
    if not operands:
        error_message = 'einsum requires operands and subscripts.'
        raise TypeError(error_message)
    if isinstance(operands[0], str):
        indices = range(1, len(operands))
    else:
        if len(operands) < 2:
            error_message = 'einsum requires operands and subscripts.'
            raise TypeError(error_message)
        indices = range(0, len(operands) - 1, 2)
    arguments = list(operands)
    values, unit = _product_parts(arguments[i] for i in indices)
    for i, value in zip(indices, values):
        arguments[i] = value
    if func is np.einsum_path:
        return func(*arguments, **kwargs)
    out = kwargs.pop('out', None)
    _validate_dtype(kwargs.get('dtype'))
    result = _wrap(func(*arguments, **kwargs), unit)
    return _write_output(result, out, casting=kwargs.get('casting', 'safe'))


def _multi_dot(arrays: Any, *, out: Any = None) -> Any:
    values, unit = _product_parts(arrays)
    return _write_output(_wrap(np.linalg.multi_dot(values), unit), out)


def _trace(
    a: Any, offset: int = 0, axis1: int = 0, axis2: int = 1, dtype: Any = None, out: Any = None
) -> Any:
    values, unit = _product_parts((a,))
    _validate_dtype(dtype)
    value = np.trace(values[0], offset=offset, axis1=axis1, axis2=axis2, dtype=dtype)
    return _write_output(_wrap(value, unit), out)


def _where(condition: Any, x: Any, y: Any, /) -> Any:
    _validate_where(condition)
    a, b, unit = _selection_parts(x, y)
    return _wrap(np.where(condition, a, b), unit)


def _clip(
    a: Any,
    a_min: Any = _UNSET,
    a_max: Any = _UNSET,
    out: Any = None,
    *,
    min: Any = _UNSET,
    max: Any = _UNSET,
    **kwargs: Any,
) -> Any:
    if not isinstance(a, (Quantity, _Point)) or not _is_supported_operand(a):
        error_message = 'clip requires a Quantity or point input.'
        raise TypeError(error_message)
    if a_min is _UNSET and a_max is _UNSET:
        a_min = None if min is _UNSET else min
        a_max = None if max is _UNSET else max
    elif a_min is _UNSET or a_max is _UNSET or min is not _UNSET or max is not _UNSET:
        error_message = 'Supply both a_min/a_max, or use only min/max.'
        raise TypeError(error_message)
    if kwargs.keys() - {'where', 'dtype', 'casting', 'order', 'subok'}:
        error_message = 'Unsupported clip keyword.'
        raise TypeError(error_message)
    _validate_where(kwargs.get('where', True))
    if 'dtype' in kwargs and np.dtype(kwargs['dtype']).kind not in 'iufc':
        error_message = 'clip requires a numeric output dtype.'
        raise TypeError(error_message)
    where = kwargs.get('where', True)
    lower = None if a_min is None else _selection_parts(a, a_min, where=where)[1]
    upper = None if a_max is None else _selection_parts(a, a_max, where=where)[1]
    result = _wrap(np.clip(_numeric_value(a.value), lower, upper, **kwargs), a.unit)
    return _write_output(
        result,
        out,
        where=where,
        casting=kwargs.get('casting', 'same_kind'),
        broadcast=True,
    )


def _close_comparison(func: Any, *args: Any, **kwargs: Any) -> Any:
    if not 2 <= len(args) <= 5 or kwargs.keys() - {'rtol', 'atol', 'equal_nan'}:
        return NotImplemented
    options: dict[str, Any] = dict(zip(('rtol', 'atol', 'equal_nan'), args[2:]))
    if options.keys() & kwargs.keys():
        raise TypeError('Multiple values for tolerance argument.')
    options.update(kwargs)
    if not all(_is_supported_operand(x) for x in args[:2]):
        return NotImplemented
    result = isclose(
        args[0],
        args[1],
        options.get('rtol', 1e-5),
        options.get('atol', 1e-8),
        symmetric=False,
        equal_nan=options.get('equal_nan', False),
    )
    return bool(np.all(result)) if func is np.allclose else result


def _join_values(arrays: Any) -> tuple[list[Any], Unit | _Coordinate]:
    """Align compatible samples to the first wrapped input's complete unit."""
    arrays = tuple(arrays)
    if not arrays or not all(_is_supported_operand(x) for x in arrays):
        error_message = 'Joining requires numeric scalars, ndarrays, quantities or points.'
        raise TypeError(error_message)
    first = next((x for x in arrays if isinstance(x, (Quantity, _Point))), None)
    if first is None:
        error_message = 'Joining requires at least one Quantity or point.'
        raise TypeError(error_message)
    values = []
    for x in arrays:
        raw, unit = _operand_parts(x)
        if unit.dimension != first.dimension:
            error_message = 'All joined inputs must have compatible dimensions.'
            raise DimensionError(error_message)
        if isinstance(unit, _Coordinate) != isinstance(first.unit, _Coordinate):
            error_message = 'Joining requires matching point/difference semantics.'
            raise DimensionError(error_message)
        values.append(_numeric_value(convert(raw, unit, first.unit)))
    return values, first.unit


def _join_arrays(
    func: Any,
    arrays: Any,
    axis: Any = 0,
    out: Any = None,
    *,
    dtype: Any = None,
    casting: str = 'same_kind',
) -> Any:
    if out is not None and dtype is not None:
        error_message = 'Cannot provide both dtype and out for concatenate/stack.'
        raise TypeError(error_message)
    values, unit = _join_values(arrays)
    if dtype is not None and np.dtype(dtype).kind not in 'iufc':
        error_message = 'Only numeric output dtypes are supported.'
        raise TypeError(error_message)
    result = _wrap(func(values, axis=axis, dtype=dtype, casting=casting), unit)
    return _write_output(result, out, casting=casting)


def _stack_arrays(func: Any, arrays: Any, **kwargs: Any) -> Any:
    values, unit = _join_values(arrays)
    if kwargs.get('dtype') is not None:
        _validate_dtype(kwargs['dtype'])
    return _wrap(func(values, **kwargs), unit)


def _append(arr: Any, values: Any, axis: Any = None) -> Any:
    (a, b), unit = _join_values((arr, values))
    return _wrap(np.append(a, b, axis=axis), unit)


def _insert(arr: Any, obj: Any, values: Any, axis: Any = None) -> Any:
    (a, b), unit = _join_values((arr, values))
    return _wrap(np.insert(a, _snapshot_index(obj), b, axis=axis), unit)


def _split_arrays(func: Any, q: Any, indices_or_sections: Any, *args: Any, **kwargs: Any) -> Any:
    results = func(_numeric_value(q.value), _snapshot_index(indices_or_sections), *args, **kwargs)
    return [_wrap(value, q.unit) for value in results]


def _take(
    a: Any,
    indices: Any,
    axis: Any = None,
    out: Any = None,
    mode: Literal['raise', 'wrap', 'clip'] = 'raise',
) -> Any:
    result = np.take(_numeric_value(a.value), _snapshot_index(indices), axis=axis, mode=mode)
    return _write_output(_wrap(result, a.unit), out)


def _take_along_axis(arr: Any, indices: Any, axis: Any = _UNSET) -> Any:
    indices = _snapshot_index(indices)
    # NumPy 2.1 requires axis; newer versions supply a default. Let the
    # installed kernel own that version-specific signature behavior.
    options = {} if axis is _UNSET else {'axis': axis}
    return _wrap(np.take_along_axis(_numeric_value(arr.value), indices, **options), arr.unit)


def _compress(condition: Any, a: Any, axis: Any = None, out: Any = None) -> Any:
    if not isinstance(a, (Quantity, _Point)) or not _is_supported_operand(a):
        error_message = 'compress requires a Quantity or point input.'
        raise TypeError(error_message)
    result = np.compress(_boolean_condition(condition), _numeric_value(a.value), axis=axis)
    return _write_output(_wrap(result, a.unit), out)


def _extract(condition: Any, arr: Any) -> Any:
    if not isinstance(arr, (Quantity, _Point)) or not _is_supported_operand(arr):
        error_message = 'extract requires a Quantity or point input.'
        raise TypeError(error_message)
    return _wrap(np.extract(_boolean_condition(condition), _numeric_value(arr.value)), arr.unit)


def _delete(arr: Any, obj: Any, axis: Any = None) -> Any:
    return _wrap(np.delete(_numeric_value(arr.value), _snapshot_index(obj), axis=axis), arr.unit)


def _lexsort(keys: Any, axis: Any = -1) -> Any:
    keys = tuple(keys)
    if not keys or not all(_is_supported_operand(key) for key in keys):
        error_message = 'lexsort requires numeric arrays, quantities or points as keys.'
        raise TypeError(error_message)
    values = tuple(_operand_parts(key)[0] for key in keys)
    return np.lexsort(values, axis=axis)


def _searchsorted(a: Any, v: Any, side: Any = 'left', sorter: Any = None) -> Any:
    left, right, _ = _selection_parts(a, v)
    if sorter is not None:
        sorter = _snapshot_index(sorter)
    return np.searchsorted(left, right, side=side, sorter=sorter)


def _set_operation(func: Any, ar1: Any, ar2: Any, *args: Any, **kwargs: Any) -> Any:
    left, right, unit = _selection_parts(ar1, ar2)
    result = func(left, right, *args, **kwargs)
    if func is np.isin:
        return result
    if isinstance(result, tuple):
        return (_wrap(result[0], unit), *result[1:])
    return _wrap(result, unit)


def _unique(func: Any, q: Any, *args: Any, **kwargs: Any) -> Any:
    result = func(_numeric_value(q.value), *args, **kwargs)
    if isinstance(result, tuple):
        values = _wrap(result[0], q.unit)
        if func is np.unique:
            return (values, *result[1:])
        return cast(Any, result)._replace(values=values)
    return _wrap(result, q.unit)


def _partition(func: Any, q: Any, kth: Any, *args: Any, **kwargs: Any) -> Any:
    result = func(_numeric_value(q.value), _snapshot_index(kth), *args, **kwargs)
    return result if func is np.argpartition else _wrap(result, q.unit)


def _reshape(
    q: Any, shape: Any, order: Literal['C', 'F', 'A'] = 'C', *, copy: bool | None = None
) -> Any:
    return _wrap(np.reshape(_numeric_value(q.value), shape, order=order, copy=copy), q.unit)


def _transpose(q: Any, axes: Any = None) -> Any:
    return _wrap(np.transpose(_numeric_value(q.value), axes), q.unit)


def _squeeze(q: Any, axis: Any = None) -> Any:
    return _wrap(np.squeeze(_numeric_value(q.value), axis=axis), q.unit)


def _expand_dims(q: Any, axis: Any) -> Any:
    return _wrap(np.expand_dims(_numeric_value(q.value), axis), q.unit)


def _moveaxis(q: Any, source: Any, destination: Any) -> Any:
    return _wrap(np.moveaxis(_numeric_value(q.value), source, destination), q.unit)


def _swapaxes(q: Any, axis1: Any, axis2: Any) -> Any:
    return _wrap(np.swapaxes(_numeric_value(q.value), axis1, axis2), q.unit)


def _rollaxis(q: Any, axis: Any, start: Any = 0) -> Any:
    return _wrap(np.rollaxis(_numeric_value(q.value), axis, start), q.unit)


def _ravel(q: Any, order: Literal['C', 'F', 'A', 'K'] = 'C') -> Any:
    return _wrap(np.ravel(_numeric_value(q.value), order=order), q.unit)


def _array_transform(func: Any, q: Any, *args: Any, **kwargs: Any) -> Any:
    """Transform storage without changing values, units or coordinates."""
    return _wrap(func(_numeric_value(q.value), *args, **kwargs), q.unit)


def _round(q: Any, decimals: int = 0, out: Any = None) -> Any:
    return _write_output(_wrap(np.round(_numeric_value(q.value), decimals=decimals), q.unit), out)


def _fix(q: Any, out: Any = None) -> Any:
    return _write_output(_wrap(_call_with_warnings(np.fix, _numeric_value(q.value)), q.unit), out)


def _call_with_warnings(func: Any, *args: Any, **kwargs: Any) -> Any:
    # Forward NumPy deprecations at the user's call site,
    # respecting their filters, before committing any output.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', DeprecationWarning)
        value = func(*args, **kwargs)
    for warning in caught:
        warnings.warn(
            warning.message,
            warning.category,
            skip_file_prefixes=(*_WARNING_SKIP_PREFIXES, *np.__path__),
        )
    return value


def _angle(q: Any, deg: bool = False) -> Any:
    return _wrap(np.angle(_numeric_value(q.value), deg=deg), Unit('deg') if deg else Unit('rad'))


def _sinc(x: Any) -> Any:
    values, unit = _linear_parts(x)
    if unit.dimension != DIMENSIONLESS:
        error_message = 'sinc requires dimensionless linear input.'
        raise DimensionError(error_message)
    return Quantity(np.sinc(scale_magnitude(values, unit.factor)), _UNITLESS)


def _unwrap(p: Any, discont: Any = None, axis: int = -1, *, period: Any = 2 * math.pi) -> Any:
    if p.dimension != DIMENSIONLESS:
        error_message = 'unwrap requires dimensionless linear phase input.'
        raise DimensionError(error_message)

    def threshold(value: Any, name: str) -> Any:
        if not _is_supported_operand(value):
            error_message = f'{name} must be a finite real scalar.'
            raise TypeError(error_message)
        raw, unit = _linear_parts(value)
        if unit.dimension != DIMENSIONLESS:
            error_message = f'{name} must be dimensionless.'
            raise DimensionError(error_message)
        raw = scale_magnitude(raw, unit.factor)
        if np.ndim(raw) != 0 or np.iscomplexobj(raw) or not np.isfinite(raw):
            error_message = f'{name} must be a finite real scalar.'
            raise ValueError(error_message)
        if raw < 0 or (name == 'period' and raw == 0):
            error_message = (
                f'{name} must be positive.' if name == 'period' else f'{name} must be nonnegative.'
            )
            raise ValueError(error_message)
        return raw

    period = threshold(period, 'period')
    discont = None if discont is None else threshold(discont, 'discont')
    values = scale_magnitude(p.value, p.unit.factor)
    result = np.unwrap(values, discont=discont, axis=axis, period=period)
    return _wrap(scale_magnitude(result, 1 / p.unit.factor), p.unit)


def _array_metadata(func: Any, q: Any, *args: Any, **kwargs: Any) -> Any:
    values = q.value if func in (np.shape, np.ndim, np.size) else _numeric_value(q.value)
    return func(values, *args, **kwargs)


def _multiple_arrays(func: Any, *arrays: Any, **kwargs: Any) -> Any:
    """Rearrange each operand independently, retaining bare and wrapped inputs."""
    if not all(_is_supported_operand(x) for x in arrays):
        return NotImplemented
    values = tuple(_operand_parts(x)[0] for x in arrays)
    result = func(*values, **kwargs)
    if func is not np.broadcast_arrays and len(arrays) == 1:
        source = arrays[0]
        return _wrap(result, source.unit) if isinstance(source, (Quantity, _Point)) else result
    return type(result)(
        _wrap(raw, source.unit) if isinstance(source, (Quantity, _Point)) else raw
        for raw, source in zip(result, arrays)
    )


def _interp(
    x: Any, xp: Any, fp: Any, left: Any = None, right: Any = None, period: Any = None
) -> Any:
    if period is not None:
        error_message = 'period is not supported for Quantity interpolation.'
        raise TypeError(error_message)
    inputs = tuple(np.asarray(v) if isinstance(v, (list, tuple)) else v for v in (x, xp, fp))
    if not all(_is_supported_operand(v) for v in inputs):
        return NotImplemented
    if any(isinstance(v, LogQuantity) for v in inputs):
        error_message = (
            'Interpolation requires linear quantities or affine points, not logarithmic points.'
        )
        raise UnitOperationError(error_message)
    x, xp, fp = inputs
    query, query_unit = _operand_parts(x)
    coordinates, coordinate_unit = _operand_parts(xp)
    samples, sample_unit = _operand_parts(fp)
    # Interpolation evaluates in double precision. Convert before alignment so
    # integer scaling cannot wrap and Decimal context cannot round a reading.
    # Large Python ints must not become object arrays before this conversion.
    if type(query) is int:
        query = float(query)
    query = np.asarray(query).astype(np.float64, casting='safe', copy=False)
    coordinates = np.asarray(coordinates).astype(np.float64, casting='safe', copy=False)
    if isinstance(x, AffineQuantity) or isinstance(xp, AffineQuantity):
        if not isinstance(x, AffineQuantity) or not isinstance(xp, AffineQuantity):
            error_message = 'Interpolation cannot mix point coordinates and differences.'
            raise UnitOperationError(error_message)
        query = convert(query, query_unit, coordinate_unit)
    else:
        assert isinstance(query_unit, Unit) and isinstance(coordinate_unit, Unit)
        if not compatible(query_unit, coordinate_unit):
            error_message = 'x and xp must have compatible dimensions.'
            raise DimensionError(error_message)
        query = scale_magnitude(query, query_unit.factor / coordinate_unit.factor)
    # Check the coordinates actually used by interp's double-precision kernel.
    # Compare adjacent values directly to avoid integer diff overflow.
    if coordinates.ndim != 1 or coordinates.size == 0:
        error_message = 'xp must be a nonempty one-dimensional coordinate array.'
        raise ValueError(error_message)
    if not np.all(np.isfinite(coordinates)) or not np.all(coordinates[1:] > coordinates[:-1]):
        error_message = 'xp must contain finite, strictly increasing coordinates.'
        raise ValueError(error_message)
    boundaries = {}
    for name, boundary in (('left', left), ('right', right)):
        if boundary is None:
            continue
        if not _is_supported_operand(boundary):
            error_message = f'{name} must be a numeric scalar or scalar Quantity/affine point.'
            raise TypeError(error_message)
        if isinstance(boundary, LogQuantity):
            error_message = (
                'Interpolation requires linear quantities or affine points, not logarithmic points.'
            )
            raise UnitOperationError(error_message)
        value, unit = _operand_parts(boundary)
        if np.ndim(value) != 0:
            error_message = f'{name} must be a numeric scalar or scalar Quantity/affine point.'
            raise TypeError(error_message)
        if type(value) is int:
            value = float(value)
        dtype = np.complex128 if np.iscomplexobj(value) else np.float64
        value = np.asarray(value).astype(dtype, casting='safe', copy=False)[()]
        if isinstance(fp, AffineQuantity) or isinstance(boundary, AffineQuantity):
            if not isinstance(fp, AffineQuantity) or not isinstance(boundary, AffineQuantity):
                error_message = f'{name} cannot mix a point and a difference.'
                raise UnitOperationError(error_message)
            boundaries[name] = convert(value, unit, sample_unit)
        else:
            assert isinstance(unit, Unit) and isinstance(sample_unit, Unit)
            if not compatible(unit, sample_unit):
                error_message = f'{name} has an incompatible dimension.'
                raise DimensionError(error_message)
            boundaries[name] = scale_magnitude(value, unit.factor / sample_unit.factor)
    return _wrap(np.interp(query, coordinates, samples, **boundaries), sample_unit)


def trapezoid_weights_magnitude(x: np.ndarray) -> np.ndarray:
    """Half the span between each sample's two neighbours, clamped at the ends."""
    if np.iscomplexobj(x):
        error_message = 'Trapezoidal coordinates must be real.'
        raise TypeError(error_message)
    if not np.all(np.isfinite(x)):
        error_message = 'Trapezoidal coordinates must be finite.'
        raise ValueError(error_message)
    if x.size < 2:
        return np.zeros(x.shape, dtype=x.dtype if x.dtype.kind == 'f' else np.float64)

    # Shift signed integers by 2**63 by flipping the sign bit. Then even the
    # full span from int64.min to int64.max fits in an unsigned difference.
    if x.dtype.kind == 'i':
        x = x.astype(np.int64, copy=False).view(np.uint64) ^ np.uint64(1 << 63)
    padded = np.pad(x, 1, mode='edge')
    left, right = padded[:-2], padded[2:]
    if x.dtype.kind == 'u':
        span = np.maximum(left, right) - np.minimum(left, right)
        weights = span.astype(np.float64) / 2
        weights[right < left] *= -1
        return weights

    # Subtract first to preserve small and subnormal intervals. Only halve
    # the operands first when their full span exceeds the floating range.
    with np.errstate(over='ignore'):
        weights = (right - left) / 2
    overflow = np.isinf(weights)
    if np.any(overflow):
        weights[overflow] = right[overflow] / 2 - left[overflow] / 2
    return weights


def _trapezoid(y: Any, x: Any = None, dx: Any = 1.0, axis: int = -1) -> Any:
    if not _is_supported_operand(y):
        return NotImplemented
    value, unit = _linear_parts(y)
    if x is None:
        if not _is_supported_operand(dx):
            return NotImplemented
        spacing, coordinate_unit = _linear_parts(dx)
        if np.ndim(spacing) != 0:
            error_message = 'dx must be a numeric scalar or scalar Quantity.'
            raise TypeError(error_message)
        result = np.trapezoid(value, dx=spacing, axis=axis)
    else:
        if not _is_supported_operand(x):
            return NotImplemented
        coordinates, coordinate_unit = _integration_coordinates(x)
        result = np.trapezoid(value, x=coordinates, axis=axis)
    return _wrap(result, unit * coordinate_unit)


def _diff(a: Any, n: int = 1, axis: int = -1, prepend: Any = _UNSET, append: Any = _UNSET) -> Any:
    if not _is_supported_operand(a):
        return NotImplemented
    # Like NumPy, the no-op retains the input and ignores axis and boundaries.
    if n == 0:
        return a
    value, unit = _operand_parts(a)
    boundaries = {}
    for name, boundary in (('prepend', prepend), ('append', append)):
        if boundary is _UNSET:
            continue
        if not _is_supported_operand(boundary):
            return NotImplemented
        if isinstance(unit, _Coordinate):
            _, boundaries[name], _ = _selection_parts(a, boundary)
        else:
            raw, source = _linear_parts(boundary)
            if not compatible(source, unit):
                error_message = f'{name} has an incompatible dimension.'
                raise DimensionError(error_message)
            boundaries[name] = scale_magnitude(raw, source.factor / unit.factor)
    return Quantity(np.diff(value, n=n, axis=axis, **boundaries), _delta_unit(unit))


def _gradient(f: Any, *varargs: Any, axis: Any = None, edge_order: Literal[1, 2] = 1) -> Any:
    if not all(_is_supported_operand(x) for x in (f, *varargs)):
        return NotImplemented
    value, unit = _operand_parts(f)
    unit = _delta_unit(unit)
    spacings = []
    for coordinate in varargs:
        raw, source = _operand_parts(coordinate)
        if isinstance(source, _Coordinate) and np.ndim(raw) == 0:
            error_message = 'A scalar point is not a spacing step; use a Quantity difference.'
            raise UnitOperationError(error_message)
        spacings.append((raw, _delta_unit(source)))
    result = np.gradient(value, *(x[0] for x in spacings), axis=axis, edge_order=edge_order)
    # NumPy validates axes, coordinate shapes, and argument counts. Scalar
    # spacing applies to every selected axis; otherwise each axis has its own.
    if not isinstance(result, tuple):
        return _wrap(result, unit / (spacings[0][1] if spacings else _UNITLESS))
    if not spacings or len(spacings) == 1 and np.ndim(spacings[0][0]) == 0:
        coordinate_units = [spacings[0][1] if spacings else _UNITLESS] * len(result)
    else:
        coordinate_units = [x[1] for x in spacings]
    return tuple(_wrap(raw, unit / source) for raw, source in zip(result, coordinate_units))


def _argmin_max(
    func: Any, q: Any, axis: Any = None, out: Any = None, *, keepdims: bool = False
) -> Any:
    return _write_output(func(_numeric_value(q.value), axis=axis, keepdims=keepdims), out)


def _median(
    func: Any,
    q: Any,
    axis: Any = None,
    out: Any = None,
    overwrite_input: bool = False,
    keepdims: bool = False,
) -> Any:
    if overwrite_input:
        error_message = 'overwrite_input is not supported for Quantity.'
        raise TypeError(error_message)
    return _write_output(
        _wrap(func(_numeric_value(q.value), axis=axis, keepdims=keepdims), q.unit), out
    )


def _cumsum(q: Any, axis: Any = None, dtype: Any = None, out: Any = None) -> Any:
    _validate_dtype(dtype)
    return _write_output(
        _wrap(np.cumsum(_numeric_value(q.value), axis=axis, dtype=dtype), q.unit), out
    )


def _ptp(a: Any, axis: Any = None, out: Any = None, keepdims: bool = False) -> Any:
    if not _is_supported_operand(a):
        error_message = 'Statistics require numeric scalars, ndarrays, quantities or points.'
        raise TypeError(error_message)
    values, unit = _operand_parts(a)
    result = Quantity(np.ptp(values, axis=axis, keepdims=keepdims), _delta_unit(unit))
    return _write_output(result, out)


def _cumulative(func: Any, a: Any, axis: Any = None, dtype: Any = None, out: Any = None) -> Any:
    _validate_dtype(dtype)
    values, unit = _linear_parts(a)
    if func in (np.cumprod, np.nancumprod):
        if unit.dimension != DIMENSIONLESS:
            error_message = 'Cumulative products support only dimensionless input.'
            raise DimensionError(error_message)
        values, unit = scale_magnitude(values, unit.factor), _UNITLESS
    result = Quantity(func(values, axis=axis, dtype=dtype), unit)
    return _write_output(result, out)


def _covariance(
    func: Any,
    m: Any = _UNSET,
    y: Any = None,
    rowvar: bool = True,
    bias: Any = _UNSET,
    ddof: Any = _UNSET,
    fweights: Any = None,
    aweights: Any = None,
    *,
    dtype: Any = None,
    x: Any = _UNSET,
) -> Any:
    # corrcoef names its first parameter x; cov names it m.
    if x is not _UNSET:
        if m is not _UNSET or func is np.cov:
            error_message = 'Supply the first covariance input once.'
            raise TypeError(error_message)
        m = x
    if m is _UNSET:
        error_message = 'A covariance input is required.'
        raise TypeError(error_message)
    _validate_dtype(dtype)
    if not _is_supported_operand(m) or (y is not None and not _is_supported_operand(y)):
        error_message = 'Covariance requires numeric scalars, ndarrays, quantities or points.'
        raise TypeError(error_message)
    mv, mu = _operand_parts(m)
    unit = _delta_unit(mu)
    yv = None
    if y is not None:
        yv, yu = _operand_parts(y)
        if func is np.cov:
            delta = _delta_unit(yu)
            if not compatible(unit, delta):
                error_message = 'A joint covariance matrix requires compatible difference units.'
                raise DimensionError(error_message)
            yv = scale_magnitude(yv, delta.factor / unit.factor)
    options = {'rowvar': rowvar, 'dtype': dtype}
    if bias is not _UNSET:
        options['bias'] = bias
    if ddof is not _UNSET:
        options['ddof'] = _statistic_parameter(ddof, 'ddof') if ddof is not None else None
    if func is np.cov:
        options['fweights'] = (
            None if fweights is None else _statistic_parameter(fweights, 'fweights')
        )
        options['aweights'] = (
            None if aweights is None else _statistic_parameter(aweights, 'aweights')
        )
    elif fweights is not None or aweights is not None:
        error_message = 'corrcoef does not accept weights.'
        raise TypeError(error_message)
    result = _call_with_warnings(func, mv, yv, **options)
    return Quantity(result, unit**2 if func is np.cov else _UNITLESS)


def _mean(
    func: Any,
    q: Any,
    axis: Any = None,
    dtype: Any = None,
    out: Any = None,
    keepdims: bool = False,
    *,
    where: Any = True,
) -> Any:
    _validate_dtype(dtype)
    _validate_where(where)
    result = _wrap(
        func(_numeric_value(q.value), axis=axis, dtype=dtype, keepdims=keepdims, where=where),
        q.unit,
    )
    return _write_output(result, out)


def _statistic_parameter(value: Any, name: str) -> Any:
    """Normalize dimensionless weights or probabilities for NumPy statistics."""
    if isinstance(value, Quantity):
        if value.dimension != DIMENSIONLESS:
            error_message = f'{name} must be dimensionless.'
            raise DimensionError(error_message)
        return scale_magnitude(value.value, value.unit.factor)
    if isinstance(value, (list, tuple)):
        value = np.asarray(value)
    if not _is_supported_operand(value) or isinstance(value, _Point):
        error_message = f'{name} must be numeric dimensionless values.'
        raise TypeError(error_message)
    return _numeric_value(value)


def _average(
    a: Any,
    axis: Any = None,
    weights: Any = None,
    returned: bool = False,
    *,
    keepdims: bool = False,
) -> Any:
    if weights is not None:
        weights = _statistic_parameter(weights, 'weights')
    if isinstance(a, AffineQuantity) and weights is not None and np.iscomplexobj(weights):
        error_message = 'Affine averages require real weights.'
        raise TypeError(error_message)
    value = _numeric_value(a.value)
    if returned:
        average, weight_sum = np.average(
            value, axis=axis, weights=weights, returned=True, keepdims=keepdims
        )
        return _wrap(average, a.unit), Quantity(weight_sum, _UNITLESS)
    return _wrap(np.average(value, axis=axis, weights=weights, keepdims=keepdims), a.unit)


def _quantile(
    func: Any,
    a: Any,
    q: Any,
    axis: Any = None,
    out: Any = None,
    overwrite_input: bool = False,
    method: str = 'linear',
    keepdims: bool = False,
    *,
    weights: Any = None,
) -> Any:
    if overwrite_input:
        error_message = 'overwrite_input is not supported for Quantity.'
        raise TypeError(error_message)
    q = _statistic_parameter(q, 'q')
    value = _numeric_value(a.value)
    if weights is not None:
        weights = _statistic_parameter(weights, 'weights')
        if isinstance(a, AffineQuantity) and np.iscomplexobj(weights):
            error_message = 'Affine quantiles require real weights.'
            raise TypeError(error_message)
        if func in (np.nanquantile, np.nanpercentile):
            # NumPy 2.1 mishandles tuple axes with weights; its NaN kernels
            # also index reduced-axis weights without broadcasting in 2.1/2.5.
            if isinstance(axis, tuple):
                error_message = 'Weighted NaN quantiles require one integer axis or axis=None.'
                raise TypeError(error_message)
            if np.ndim(value) > 1 and axis is not None and np.shape(weights) != np.shape(value):
                error_message = (
                    'NaN quantiles require full-shape weights for multidimensional samples.'
                )
                raise ValueError(error_message)
    result = func(value, q, axis=axis, method=method, keepdims=keepdims, weights=weights)
    return _write_output(_wrap(result, a.unit), out)


def _sum(
    func: Any,
    q: Any,
    axis: Any = None,
    dtype: Any = None,
    out: Any = None,
    keepdims: bool = False,
    initial: Any = 0,
    where: Any = True,
) -> Any:
    _validate_dtype(dtype)
    _validate_where(where)
    value, unit = _linear_parts(q)
    initial_value = None
    if initial is not None:
        if not _is_supported_operand(initial):
            error_message = 'initial must be a numeric scalar or scalar Quantity.'
            raise TypeError(error_message)
        initial_value, initial_unit = _linear_parts(initial)
        if np.ndim(initial_value) != 0:
            error_message = 'initial must be a numeric scalar or scalar Quantity.'
            raise TypeError(error_message)
        if not compatible(initial_unit, unit):
            # Bare zero is the additive identity in any dimension. A Quantity
            # zero still has its declared dimension and must be compatible.
            if isinstance(initial, (Quantity, _Point)) or initial != 0:
                error_message = 'initial has an incompatible dimension.'
                raise DimensionError(error_message)
        else:
            initial_value = scale_magnitude(initial_value, initial_unit.factor / unit.factor)
    result = _wrap(
        func(value, axis=axis, dtype=dtype, keepdims=keepdims, initial=initial_value, where=where),
        unit,
    )
    return _write_output(result, out)


def _prod(
    func: Any,
    q: Any,
    axis: Any = None,
    dtype: Any = None,
    out: Any = None,
    keepdims: bool = False,
    initial: Any = 1,
    where: Any = True,
) -> Any:
    _validate_dtype(dtype)
    _validate_where(where)
    initial_value, initial_unit = None, _UNITLESS
    if initial is not None:
        if not _is_supported_operand(initial):
            error_message = 'initial must be a numeric scalar or scalar Quantity.'
            raise TypeError(error_message)
        initial_value, initial_unit = _linear_parts(initial)
        if np.ndim(initial_value) != 0:
            error_message = 'initial must be a numeric scalar or scalar Quantity.'
            raise TypeError(error_message)

    value, unit = _linear_parts(q)
    mask = np.broadcast_to(where, np.shape(value))
    # Different counts still have one coherent unit for dimensionless inputs.
    if unit.dimension == DIMENSIONLESS:
        value = scale_magnitude(value, unit.factor, where=mask)
        unit = _UNITLESS
    result = func(
        value, axis=axis, dtype=dtype, keepdims=keepdims, initial=initial_value, where=where
    )
    if unit.dimension != DIMENSIONLESS:
        shape = np.shape(value)
        axes = range(len(shape)) if axis is None else axis if isinstance(axis, tuple) else (axis,)
        # NumPy has already validated axes, including its scalar 0/-1 special case.
        count = math.prod(shape[i] for i in axes) if shape else 1
        if func is np.nanprod:
            mask = mask & ~np.isnan(value)
        if np.ndim(where) == 0:
            count = count if bool(where) else 0
        if np.ndim(where) != 0 or func is np.nanprod:
            counts = np.sum(mask, axis=axis)
            if np.size(counts):
                count = int(np.asarray(counts).flat[0])
                if np.any(counts != count):
                    error_message = 'Product reductions require equal element counts per result.'
                    raise DimensionError(error_message)
            # With no output elements, retain the nominal reduction extent.
        unit = unit**count
    assert isinstance(unit, Unit) and isinstance(initial_unit, Unit)
    return _write_output(_wrap(result, unit * initial_unit), out)


def _std_var(
    func: Any,
    q: Any,
    axis: Any = None,
    dtype: Any = None,
    out: Any = None,
    ddof: Any = _UNSET,
    keepdims: bool = False,
    *,
    where: Any = True,
    mean: Any = _UNSET,
    correction: Any = _UNSET,
) -> Any:
    _validate_dtype(dtype)
    _validate_where(where)
    delta = q.unit.delta_unit if isinstance(q.unit, _Coordinate) else q.unit
    unit = delta**2 if func in (np.var, np.nanvar) else delta
    options = {}
    if ddof is not _UNSET:
        options['ddof'] = _statistic_parameter(ddof, 'ddof')
    if correction is not _UNSET:
        options['correction'] = _statistic_parameter(correction, 'correction')
    if mean is not _UNSET:
        options['mean'] = _selection_parts(q, mean)[1]
    result = _wrap(
        _call_with_warnings(
            func,
            _numeric_value(q.value),
            axis=axis,
            dtype=dtype,
            keepdims=keepdims,
            where=where,
            **options,
        ),
        unit,
    )
    return _write_output(result, out)


def _power_magnitude(value: Any, scale: Factor, *, where: Any = True) -> Any:
    """Normalize a power operand without wrapping integral scale changes."""
    if scale == one:
        return _numeric_value(value)
    if scale.is_integer() and (
        type(value) is int or _is_numpy_magnitude(value) and value.dtype.kind in 'iu'
    ):
        if where is not True:
            value = np.where(where, value, 0)
        result = np.asarray(wide_affine_magnitude(value, scale.value, 0))
        if result.dtype.hasobject:
            error_message = 'Scaled integer power operand exceeds NumPy integer range.'
            raise OverflowError(error_message)
        return result[()] if result.ndim == 0 else result
    if isinstance(value, (Fraction, Decimal)) and scale.is_rational():
        if not isinstance(value, Decimal) or value.is_finite():
            return float(Fraction(value) * scale.value)
    return scale_magnitude(value, scale, where=where)


def _dimensional_exponent(raw: Any, scale: Factor) -> tuple[Any, Fraction]:
    """Separate NumPy's numerical exponent from the single exact unit power."""
    # The unit covers every position, including those excluded by where.
    if isinstance(raw, np.ndarray):
        if not raw.size or not np.all(raw == raw.flat[0]):
            error_message = 'Dimensional powers require a nonempty array of identical exponents.'
            raise TypeError(error_message)
        scalar = raw.flat[0]
    else:
        scalar = raw
    if isinstance(scalar, (int, np.integer, Fraction)):
        number = Fraction(int(scalar)) if isinstance(scalar, np.integer) else Fraction(scalar)
    elif isinstance(scalar, Decimal) and scalar.is_finite():
        number = Fraction(scalar)
    elif isinstance(scalar, np.floating) and np.isfinite(scalar):
        # item() would expand a float16/32 to a different decimal spelling.
        number = Fraction(np.format_float_scientific(scalar, unique=True, trim='-'))
    elif isinstance(scalar, float) and math.isfinite(scalar):
        number = as_exponent(scalar)
    else:
        error_message = 'Exponents must be finite real values.'
        raise TypeError(error_message)

    if scale == one:
        return _numeric_value(raw), number
    if not number:
        # Zero cancels even an unevaluable scale. Preserve the numeric domain
        # (a nonintegral multiplier promotes an integer exponent to floating).
        zero = _numeric_value(raw)
        return (zero if scale.is_integer() else np.multiply(zero, 1.0)), number
    if not scale.is_rational():
        error_message = 'Dimensional powers require a rational exponent after unit scaling.'
        raise TypeError(error_message)
    power = number * Fraction(scale.value)
    if isinstance(scalar, (int, np.integer, Fraction, Decimal)) and not scale.is_integer():
        # Combine exact operands before rounding the common exponent just once.
        numeric: Any = float(power)
        if isinstance(raw, np.ndarray):
            numeric = np.broadcast_to(numeric, raw.shape)
        return numeric, power
    return _power_magnitude(raw, scale), power


# These handlers share the validated Quantity-first input contract. Sequence
# and mixed-input functions retain their separate dispatch paths above.


def logarithm_magnitude(value: Any, multiplier: float | None, offset: float) -> Any:
    """Use a direct ratio near the reference and log-space scaling outside its range."""
    if np.iscomplexobj(value) or np.any(value < 0):
        error_message = 'Logarithmic conversion requires nonnegative real values.'
        raise ValueError(error_message)
    if value.dtype.kind in 'iu':
        value = value.astype(np.float64)
    with np.errstate(divide='ignore'):
        if multiplier == 1:
            return np.log10(value)
        limits = np.finfo(value.dtype)
        if multiplier is None or not limits.tiny <= np.float64(multiplier) <= limits.max:
            return np.log10(value) + offset
        with np.errstate(over='ignore', under='ignore'):
            scaled = np.multiply(value, multiplier)
        normal = np.isfinite(scaled) & (scaled >= limits.tiny)
        if np.all(normal):
            return np.log10(scaled)
        result = np.where(normal, np.log10(scaled), np.log10(value) + offset)
        return result[()] if result.ndim == 0 else result


def exponential_magnitude(value: Any, multiplier: float | None, offset: float) -> Any:
    """Include the reference in the exponent where the power alone is out of range."""
    if np.iscomplexobj(value):
        error_message = 'Logarithmic conversion requires real magnitudes.'
        raise TypeError(error_message)
    if multiplier == 1:
        return np.power(10.0, value)
    limits = np.finfo(value.dtype)
    if multiplier is None or not limits.tiny <= np.float64(multiplier) <= limits.max:
        return np.power(10.0, value + offset)
    with np.errstate(over='ignore', under='ignore'):
        ratio = np.power(10.0, value)
    normal = np.isfinite(ratio) & (ratio >= limits.tiny)
    if np.all(normal):
        return ratio * multiplier
    result = np.empty_like(ratio)
    np.multiply(ratio, multiplier, out=result, where=normal)
    np.power(10.0, value + offset, out=result, where=~normal)
    return result[()] if result.ndim == 0 else result


def comparison_constant(left: Any, right: Any, value: bool) -> Any:
    return np.full(np.broadcast_shapes(np.shape(left), np.shape(right)), value, dtype=bool)


def zero_tolerance(value: Any) -> None:
    if np.iscomplexobj(value) or not np.all(np.equal(value, 0)):
        raise ValueError(
            'Affine relative/bare tolerance must be zero; use a difference absolute tolerance.'
        )


def affine_close_magnitude(
    a: Any, b: Any, tolerance: Any, relative: Any, *, equal_nan: bool
) -> Any:
    if np.iscomplexobj(tolerance) or not np.all(np.isfinite(tolerance)) or np.any(tolerance < 0):
        raise ValueError('Absolute tolerance must be finite and nonnegative.')
    a, b, tolerance, _ = np.broadcast_arrays(a, b, tolerance, relative)
    if not np.any(tolerance):
        result = np.equal(a, b)
        if equal_nan and a.dtype.kind == b.dtype.kind == 'f':
            return result | (np.isnan(a) & np.isnan(b))
        return result
    # Converting large integer coordinates before subtraction can erase an
    # offset of one, even at a zero entry in a broadcast tolerance array.
    wide_integers = (
        a.dtype.kind in 'iu'
        and b.dtype.kind in 'iu'
        and any(
            x.dtype.itemsize == 8 and (np.any(x > 2**53) or np.any(x < -(2**53))) for x in (a, b)
        )
    )
    if wide_integers or a.dtype.hasobject or b.dtype.hasobject:

        def close_integer(x: Any, y: Any, limit: Any) -> bool:
            try:
                difference = Fraction(*x.as_integer_ratio()) - Fraction(*y.as_integer_ratio())
            except (ValueError, OverflowError):
                return False
            return abs(difference) <= Fraction(*limit.as_integer_ratio())

        return np.asarray(np.frompyfunc(close_integer, 3, 1)(a, b, tolerance), dtype=bool)[()]
    # Floating subtraction avoids signed/unsigned integer overflow.
    dtype = np.result_type(a, b, np.float64)
    a, b = np.asarray(a, dtype=dtype), np.asarray(b, dtype=dtype)
    with np.errstate(invalid='ignore', over='ignore'):
        result = (a == b) | (np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) <= tolerance))
    return result | (np.isnan(a) & np.isnan(b)) if equal_nan else result


def _affine_ufunc(ufunc: Any, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    from .._coordinates.points import _addition_parts, _compare

    if kwargs.keys() - {'where', 'dtype', 'casting', 'order', 'subok'}:
        return NotImplemented
    _validate_where(kwargs.get('where', True))
    if 'dtype' in kwargs and np.dtype(kwargs['dtype']).kind not in 'biuf':
        raise TypeError('Affine operations require real numeric output.')
    if 'where' in kwargs:
        kwargs = {**kwargs, 'out': (None,) * ufunc.nout}
    if any(isinstance(x, (_Coordinate, Unit)) for x in inputs):
        error_message = 'Affine unit objects cannot participate in this ufunc.'
        raise UnitOperationError(error_message)
    if 'where' in kwargs:
        mask = kwargs['where']
        inputs = tuple(
            _wrap(np.where(mask, _numeric_value(x.value), 0), x.unit)
            if isinstance(x, (Quantity, _Point))
            else np.where(mask, x, 0)
            for x in inputs
        )
    if ufunc in (np.add, np.subtract):
        # Enter NumPy's numeric domain before coordinate conversion can round
        # an exact scalar using the caller's Decimal context.
        inputs = tuple(
            _wrap(_numeric_value(x.value), x.unit)
            if isinstance(x, (Quantity, _Point)) and isinstance(x.value, (Decimal, Fraction))
            else x
            for x in inputs
        )
        a, b, unit = _addition_parts(*inputs, subtract=ufunc is np.subtract)
        return _wrap(ufunc(_numeric_value(a), _numeric_value(b), **kwargs), unit)
    if ufunc in _COMPARISON_UFUNCS.values():
        op = next(op for op, func in _COMPARISON_UFUNCS.items() if func is ufunc)
        left, right = inputs
        if not isinstance(left, (Quantity, _Point)):
            left = _wrap(left, _UNITLESS)
        if not isinstance(left, _Point) and isinstance(right, _Point):
            reverse = {
                operator.eq: operator.eq,
                operator.ne: operator.ne,
                operator.lt: operator.gt,
                operator.le: operator.ge,
                operator.gt: operator.lt,
                operator.ge: operator.le,
            }
            result = _compare(right, left, reverse[op])
        else:
            result = _compare(left, right, op)
        return np.equal(result, True, **kwargs) if kwargs else result
    q = inputs[0]
    if ufunc in (np.positive, np.floor, np.ceil, np.trunc, np.rint):
        return _wrap(ufunc(_numeric_value(q.value), **kwargs), q.unit)
    if ufunc in (np.isfinite, np.isnan, np.isinf):
        return ufunc(_numeric_value(q.value), **kwargs)
    if ufunc in (np.minimum, np.maximum, np.fmin, np.fmax):
        a, b, unit = _selection_parts(*inputs)
        return _wrap(ufunc(a, b, **kwargs), unit)
    error_message = 'This ufunc is undefined for affine points; convert to physical units first.'
    raise UnitOperationError(error_message)


def _extremum(
    func: Any,
    q: Any,
    axis: Any = None,
    out: Any = None,
    keepdims: bool = False,
    initial: Any = _UNSET,
    where: Any = True,
) -> Any:
    _validate_where(where)
    kwargs = dict(axis=axis, keepdims=keepdims, where=where)
    if initial is not _UNSET:
        if not isinstance(initial, (Quantity, _Point)):
            error_message = 'initial must carry the result coordinate/unit.'
            raise TypeError(error_message)
        kwargs['initial'] = _selection_parts(q, initial)[1]
    return _write_output(_wrap(func(_numeric_value(q.value), **kwargs), q.unit), out)


_POINT_FUNCTIONS = {
    np.fft.fftshift: partial(_array_transform, np.fft.fftshift),
    np.fft.ifftshift: partial(_array_transform, np.fft.ifftshift),
    np.reshape: _reshape,
    np.transpose: _transpose,
    np.squeeze: _squeeze,
    np.expand_dims: _expand_dims,
    np.moveaxis: _moveaxis,
    np.swapaxes: _swapaxes,
    np.rollaxis: _rollaxis,
    np.ravel: _ravel,
    np.matrix_transpose: partial(_array_transform, np.matrix_transpose),
    np.linalg.matrix_transpose: partial(_array_transform, np.linalg.matrix_transpose),
    np.broadcast_to: partial(_array_transform, np.broadcast_to),
    np.flip: partial(_array_transform, np.flip),
    np.fliplr: partial(_array_transform, np.fliplr),
    np.flipud: partial(_array_transform, np.flipud),
    np.rot90: partial(_array_transform, np.rot90),
    np.roll: partial(_array_transform, np.roll),
    np.repeat: partial(_array_transform, np.repeat),
    np.tile: partial(_array_transform, np.tile),
    np.copy: partial(_array_transform, np.copy),
    np.shape: partial(_array_metadata, np.shape),
    np.ndim: partial(_array_metadata, np.ndim),
    np.size: partial(_array_metadata, np.size),
    np.split: partial(_split_arrays, np.split),
    np.array_split: partial(_split_arrays, np.array_split),
    np.hsplit: partial(_split_arrays, np.hsplit),
    np.vsplit: partial(_split_arrays, np.vsplit),
    np.dsplit: partial(_split_arrays, np.dsplit),
    np.take: _take,
    np.take_along_axis: _take_along_axis,
    np.delete: _delete,
    np.diagonal: partial(_array_transform, np.diagonal),
    np.linalg.diagonal: partial(_array_transform, np.linalg.diagonal),
    np.diag: partial(_array_transform, np.diag),
    np.diagflat: partial(_array_transform, np.diagflat),
    np.tril: partial(_array_transform, np.tril),
    np.triu: partial(_array_transform, np.triu),
    np.sort: partial(_array_transform, np.sort),
    np.argsort: partial(_array_metadata, np.argsort),
    np.partition: partial(_partition, np.partition),
    np.argpartition: partial(_partition, np.argpartition),
    np.unique: partial(_unique, np.unique),
    np.unique_all: partial(_unique, np.unique_all),
    np.unique_counts: partial(_unique, np.unique_counts),
    np.unique_inverse: partial(_unique, np.unique_inverse),
    np.unique_values: partial(_unique, np.unique_values),
    np.nonzero: partial(_array_metadata, np.nonzero),
    np.flatnonzero: partial(_array_metadata, np.flatnonzero),
    np.argwhere: partial(_array_metadata, np.argwhere),
    np.count_nonzero: partial(_array_metadata, np.count_nonzero),
    np.zeros_like: partial(_array_transform, np.zeros_like),
    np.ones_like: partial(_array_transform, np.ones_like),
    np.empty_like: partial(_array_transform, np.empty_like),
    np.round: _round,
    np.around: _round,
    np.fix: _fix,
    np.argmin: partial(_argmin_max, np.argmin),
    np.argmax: partial(_argmin_max, np.argmax),
    np.nanargmin: partial(_argmin_max, np.nanargmin),
    np.nanargmax: partial(_argmin_max, np.nanargmax),
    np.median: partial(_median, np.median),
    np.nanmedian: partial(_median, np.nanmedian),
    np.std: partial(_std_var, np.std),
    np.var: partial(_std_var, np.var),
    np.nanstd: partial(_std_var, np.nanstd),
    np.nanvar: partial(_std_var, np.nanvar),
    np.mean: partial(_mean, np.mean),
    np.nanmean: partial(_mean, np.nanmean),
    np.min: partial(_extremum, np.min),
    np.max: partial(_extremum, np.max),
    np.amin: partial(_extremum, np.amin),
    np.amax: partial(_extremum, np.amax),
    np.nanmin: partial(_extremum, np.nanmin),
    np.nanmax: partial(_extremum, np.nanmax),
}

_AFFINE_FUNCTIONS = {
    np.average: _average,
    np.quantile: partial(_quantile, np.quantile),
    np.percentile: partial(_quantile, np.percentile),
    np.nanquantile: partial(_quantile, np.nanquantile),
    np.nanpercentile: partial(_quantile, np.nanpercentile),
}

_QUANTITY_FUNCTIONS = {
    **_POINT_FUNCTIONS,
    **_AFFINE_FUNCTIONS,
    np.linalg.trace: partial(_array_transform, np.linalg.trace),
    np.sort_complex: partial(_array_transform, np.sort_complex),
    np.real: partial(_array_transform, np.real),
    np.imag: partial(_array_transform, np.imag),
    np.real_if_close: partial(_array_transform, np.real_if_close),
    np.angle: _angle,
    np.unwrap: _unwrap,
    np.sinc: _sinc,
    np.cumsum: _cumsum,
    np.nancumsum: partial(_cumulative, np.nancumsum),
    np.cumprod: partial(_cumulative, np.cumprod),
    np.nancumprod: partial(_cumulative, np.nancumprod),
    np.prod: partial(_prod, np.multiply.reduce),
    np.nanprod: partial(_prod, np.nanprod),
    np.sum: partial(_sum, np.add.reduce),
    np.nansum: partial(_sum, np.nansum),
}


# Shared handlers use positional inputs even where NumPy calls them a, m,
# array, etc. Positional-only public inputs must not acquire a keyword alias.
_FUNCTION_INPUTS = {
    **dict.fromkeys(
        _QUANTITY_FUNCTIONS.keys()
        - {
            np.reshape,
            np.empty_like,
            np.matrix_transpose,
            np.linalg.matrix_transpose,
            np.linalg.diagonal,
            np.linalg.trace,
        },
        ('a',),
    ),
    **dict.fromkeys((np.fft.fftshift, np.fft.ifftshift, np.fix, np.sinc), ('x',)),
    **dict.fromkeys(
        (
            np.unique_all,
            np.unique_counts,
            np.unique_inverse,
            np.unique_values,
        ),
        ('x',),
    ),
    **dict.fromkeys((np.flip, np.fliplr, np.flipud, np.rot90, np.tril, np.triu), ('m',)),
    **dict.fromkeys((np.split, np.array_split, np.hsplit, np.vsplit, np.dsplit), ('ary',)),
    **dict.fromkeys((np.diag, np.diagflat), ('v',)),
    **dict.fromkeys((np.take_along_axis, np.delete), ('arr',)),
    **dict.fromkeys((np.real, np.imag), ('val',)),
    **dict.fromkeys((np.hstack, np.vstack, np.dstack, np.column_stack), ('tup',)),
    **dict.fromkeys((np.isclose, np.allclose), ('a', 'b')),
    **dict.fromkeys((np.convolve, np.correlate), ('a', 'v')),
    np.broadcast_to: ('array',),
    # NumPy accepts prototype= at runtime despite its displayed positional-only signature.
    np.empty_like: ('prototype',),
    np.tile: ('A',),
    np.unique: ('ar',),
    np.angle: ('z',),
    np.unwrap: ('p',),
    np.resize: ('a',),
    np.trim_zeros: ('filt',),
    np.isin: ('element', 'test_elements'),
}
