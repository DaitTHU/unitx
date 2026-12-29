"""Interpolation preserves the sample family and NumPy's double precision."""

from decimal import Decimal
from typing import Any, assert_type

import numpy as np
from numpy.typing import NDArray

from unitx import AffineQuantity, Quantity
from unitx import numpy as unp
from unitx.si import si
from unitx.typing import Array


def check_interp(
    x: NDArray[np.float32],
    xp: NDArray[np.int32],
    fp: NDArray[np.complex64],
    unknown: Quantity[Array],
    untyped: NDArray[Any],
) -> None:
    times = Quantity(xp, si.s)
    signal = Quantity(x, si.V)
    complex_signal = Quantity(fp, si.V)
    assert_type(unp.interp(1.5 * si.s, times, signal), Quantity[np.float64])
    assert_type(unp.interp(Decimal('0.5'), [0, 1], Quantity(xp, si.m)), Quantity[np.float64])
    assert_type(
        unp.interp(np.float32(0.5), xp, complex_signal, left=1j * si.mV, period=None),
        Quantity[np.complex128],
    )
    assert_type(unp.interp((0, 1), xp, signal), Quantity[NDArray[np.float64]])
    assert_type(unp.interp([0, 1], xp, complex_signal), Quantity[NDArray[np.complex128]])
    assert_type(unp.interp(x, xp, signal), Quantity[NDArray[np.float64] | np.float64])
    assert_type(
        unp.interp(Quantity(x, si.ms), times, complex_signal),
        Quantity[NDArray[np.complex128] | np.complex128],
    )
    assert_type(unp.interp(1, xp, unknown), Quantity[np.float64 | np.complex128])
    samples = Quantity(untyped, si.V)
    assert_type(unp.interp(1, xp, samples), Quantity[np.float64 | np.complex128])
    assert_type(unp.interp([1], xp, samples), Quantity[NDArray[np.float64 | np.complex128]])
    assert_type(
        unp.interp(x, xp, samples),
        Quantity[NDArray[np.float64 | np.complex128] | np.float64 | np.complex128],
    )


def check_interp_affine(x: NDArray[np.float64]) -> None:
    temperatures = AffineQuantity(x, si.degC)
    times = AffineQuantity(x, si.s)
    assert_type(
        unp.interp(1 @ si.s, times, temperatures, right=283 @ si.K),
        AffineQuantity[np.float64],
    )
    assert_type(unp.interp([1, 2], x, temperatures), AffineQuantity[NDArray[np.float64]])
    assert_type(unp.interp(x, x, temperatures), AffineQuantity[NDArray[np.float64] | np.float64])
    assert_type(
        unp.interp(0 @ si.s, times, Quantity(x, si.W)),
        Quantity[np.float64],
    )
