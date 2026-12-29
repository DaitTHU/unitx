"""Finite unit-aware assertions; NumPy loads only when an assertion is called."""

from ._numerics import Fractionable, Magnitude
from .quantity import Quantity

__all__ = ['assert_allclose']


def assert_allclose(
    actual: Quantity[Magnitude],
    desired: Quantity[Magnitude],
    *,
    rtol: Fractionable | Quantity[Magnitude] = 1e-7,
    atol: Fractionable | Quantity[Magnitude] = 0,
    equal_nan: bool = True,
    err_msg: str = '',
) -> None:
    """Assert numerical closeness of linear quantities in the actual input's unit.

    Both inputs must be linear Quantities with supported numeric magnitudes.
    Relative tolerance is dimensionless; nonzero dimensional absolute tolerance
    carries compatible units. Tolerances are finite nonnegative real scalars.
    NumPy's asymmetric rule, scalar broadcasting, shape checks and NaN handling
    apply. This is a numerical assertion, not exact scalar Quantity equality.

    Failures show the comparison unit, NumPy's numerical error diagnostics and
    up to five mismatching indices. Unit/type errors remain ordinary exceptions.
    Array dtypes need not match; inputs and their storage are never modified.
    """
    import numpy as np

    from ._numerics.numpy import _close_values, _convert_tolerance
    from ._numerics.numpy_operands import _UNITLESS, _is_supported_operand

    if not all(
        isinstance(value, Quantity) and _is_supported_operand(value) for value in (actual, desired)
    ):
        error_message = 'assert_allclose requires two linear Quantities with numeric magnitudes.'
        raise TypeError(error_message)

    left, right, unit = _close_values(actual, desired, symmetric=False)
    relative = _convert_tolerance(rtol, _UNITLESS, 'rel_tol')
    absolute = _convert_tolerance(atol, unit, 'abs_tol')
    if np.ndim(relative) or np.ndim(absolute):
        error_message = 'assert_allclose tolerances must be real scalars.'
        raise TypeError(error_message)
    context = f'Comparison unit: {unit}; absolute errors and atol use this unit.'
    if err_msg:
        context = f'{err_msg}\n{context}'
    try:
        np.testing.assert_allclose(
            left, right, rtol=relative, atol=absolute, equal_nan=equal_nan, err_msg=context
        )
    except AssertionError as error:
        error_message = str(error)
        if left.shape == right.shape or left.ndim == 0 or right.ndim == 0:
            mismatch = ~np.isclose(left, right, rtol=relative, atol=absolute, equal_nan=equal_nan)
            indices = [
                tuple(int(index) for index in np.unravel_index(flat, mismatch.shape))
                for flat in np.flatnonzero(mismatch)[:5]
            ]
            error_message += f'\nMismatching indices (first five): {indices}'
        raise AssertionError(error_message) from None
