"""Finite typed NumPy entry points for wrapped arrays.

Import this optional module explicitly; importing it requires NumPy. Calls
require wrapped inputs and retain ordinary NumPy dispatch, complete units,
coordinate families and native numerical behavior. Public overloads live in
`numpy.pyi`; this module owns runtime validation and forwarding.
"""

import operator
from typing import Any, Literal, SupportsIndex

import numpy as np

from ._numerics.numpy_operands import _integration_coordinates, _is_numpy_magnitude
from ._operands import _Point
from .affinequantity import AffineQuantity
from .quantity import Quantity

__all__ = [
    'empty_like',
    'full_like',
    'gradient',
    'interp',
    'is_array',
    'norm',
    'ones_like',
    'trapezoid',
    'trapezoid_weights',
    'zeros_like',
]


def is_array(q: object, *, ndim: SupportsIndex | None = None) -> bool:
    """Check for a Quantity or point holding a numeric ndarray of the requested rank.

    Zero-dimensional arrays count as arrays. Python and NumPy scalars never do.
    The check neither converts values nor inspects the unit. A successful check
    narrows the wrapper's magnitude to an ndarray, retaining a known dtype.
    """
    if ndim is not None:
        ndim = operator.index(ndim)
        if ndim < 0:
            error_message = 'ndim must be nonnegative.'
            raise ValueError(error_message)
    if not isinstance(q, (Quantity, _Point)):
        return False
    value = q.value
    return (
        isinstance(value, np.ndarray)
        and _is_numpy_magnitude(value)
        and (ndim is None or value.ndim == ndim)
    )


def _require_quantity(value: Any) -> None:
    if not isinstance(value, (Quantity, _Point)):
        error_message = 'This entry point requires a Quantity or point template.'
        raise TypeError(error_message)


def zeros_like(
    a: Any,
    dtype: Any = None,
    order: Literal['K', 'A', 'C', 'F'] = 'K',
    subok: bool = True,
    shape: Any = None,
    *,
    device: Any = None,
) -> Any:
    """Allocate zero readings in the template's complete unit or coordinate."""
    _require_quantity(a)
    return np.zeros_like(a, dtype, order, subok, shape, device=device)


def ones_like(
    a: Any,
    dtype: Any = None,
    order: Literal['K', 'A', 'C', 'F'] = 'K',
    subok: bool = True,
    shape: Any = None,
    *,
    device: Any = None,
) -> Any:
    """Allocate one reading per element, retaining the template's complete unit."""
    _require_quantity(a)
    return np.ones_like(a, dtype, order, subok, shape, device=device)


def empty_like(
    a: Any,
    dtype: Any = None,
    order: Literal['K', 'A', 'C', 'F'] = 'K',
    subok: bool = True,
    shape: Any = None,
    *,
    device: Any = None,
) -> Any:
    """Allocate uninitialized storage in the template's unit or coordinate."""
    _require_quantity(a)
    return np.empty_like(a, dtype, order, subok, shape, device=device)


def full_like(
    a: Any,
    fill_value: Any,
    dtype: Any = None,
    order: Literal['K', 'A', 'C', 'F'] = 'K',
    subok: bool = True,
    shape: Any = None,
    *,
    device: Any = None,
) -> Any:
    """Fill readings in the template's unit or coordinate, retaining its family.

    Bare fills are stored readings, not coherent dimensionless values. Quantity
    fills convert to the template unit; point fills require compatible points.
    Dtype, shape, order and casting follow the existing NumPy allocation rules.
    """
    _require_quantity(a)
    return np.full_like(a, fill_value, dtype, order, subok, shape, device=device)


def interp(
    x: Any, xp: Any, fp: Any, left: Any = None, right: Any = None, period: None = None
) -> Any:
    """Interpolate linear Quantity or affine point samples with `numpy.interp`.

    Query coordinates `x` align to the increasing grid `xp`. The result
    retains the unit or coordinate of `fp`. Boundary values must be compatible
    with the samples. Only `period=None` is supported.
    """
    if not isinstance(fp, (Quantity, AffineQuantity)):
        error_message = 'interp requires linear Quantity or affine point samples.'
        raise TypeError(error_message)
    return np.interp(x, xp, fp, left=left, right=right, period=period)


def trapezoid(y: Any, x: Any = None, dx: Any = 1.0, axis: int = -1) -> Any:
    """Integrate linear Quantity samples, returning sample unit times coordinate unit.

    With `x`, its unit supplies the coordinate unit and `dx` is ignored.
    Affine coordinate arrays supply their complete difference unit; their
    origin does not enter the result. Otherwise `dx` is a scalar difference;
    bare spacing is dimensionless. Point samples and logarithmic coordinates
    are unsupported. Shapes and sampling follow `numpy.trapezoid`.
    See `docs/numpy/calculus.md` for the runtime contract.
    """
    if not isinstance(y, Quantity):
        error_message = 'trapezoid requires linear Quantity samples.'
        raise TypeError(error_message)
    return np.trapezoid(y, x=x, dx=dx, axis=axis)


def trapezoid_weights(x: Any) -> Any:
    """Return signed trapezoidal weights for a finite real one-dimensional grid.

    Each interval contributes half its width to both endpoints in input order.
    Linear and affine coordinates yield a Quantity in their difference unit.
    Empty grids give empty weights and a single sample has zero weight.
    Floating dtypes retain their precision and integer grids yield float64.
    """
    from ._numerics.numpy import trapezoid_weights_magnitude

    if not isinstance(x, (Quantity, AffineQuantity)):
        error_message = 'trapezoid_weights requires a Quantity or affine point grid.'
        raise TypeError(error_message)
    if not is_array(x, ndim=1):
        error_message = 'trapezoid_weights requires a one-dimensional coordinate array.'
        raise ValueError(error_message)
    values, unit = _integration_coordinates(x)
    return Quantity(trapezoid_weights_magnitude(values), unit)


def gradient(f: Any, *varargs: Any, axis: Any = None, edge_order: Literal[1, 2] = 1) -> Any:
    """Differentiate wrapped values, using difference units for point coordinates.

    Each result has the input difference unit divided by its spacing unit.
    Bare spacing is dimensionless. A single selected axis returns one Quantity;
    multiple axes return a tuple. NumPy controls shapes and numerical kernels.
    See `docs/numpy/calculus.md` for coordinate and boundary rules.
    """
    _require_quantity(f)
    return np.gradient(f, *varargs, axis=axis, edge_order=edge_order)


def norm(x: Any, ord: Any = None, axis: Any = None, keepdims: bool = False) -> Any:
    """Return a linear Quantity's NumPy norm, retaining its complete unit.

    A vector norm of order zero counts nonzero entries and is dimensionless.
    Orders, axes, retained dimensions and numerical evaluation follow
    `numpy.linalg.norm`.
    """
    if not isinstance(x, Quantity):
        error_message = 'norm requires a linear Quantity.'
        raise TypeError(error_message)
    return np.linalg.norm(x, ord=ord, axis=axis, keepdims=keepdims)
