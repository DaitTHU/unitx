"""Affine coordinate arrays retain the sample dtype in typed integration."""

from typing import Any, assert_type

import numpy as np
from numpy.typing import NDArray

from unitx import AffineQuantity, AffineUnit, Quantity
from unitx import numpy as unp
from unitx.scipy import simpson
from unitx.si import si
from unitx.typing import Array


def check_affine_integration(values: NDArray[np.float32]) -> None:
    times = AffineQuantity(values, AffineUnit(100 * si.s, delta_unit=si.ms))
    samples = Quantity(values, si.W)
    assert_type(unp.trapezoid(samples, times), Quantity[NDArray[np.float32] | np.float32])
    assert_type(simpson(samples, x=times), Quantity[Array])
    assert_type(unp.trapezoid_weights(times), Quantity[NDArray[np.float32]])


def check_trapezoid_weights(
    ticks: NDArray[np.uint64],
    times: Quantity[NDArray[np.float64] | np.float64],
    unknown: Quantity[Array],
) -> None:
    assert_type(unp.trapezoid_weights(times), Quantity[NDArray[np.float64]])
    assert_type(unp.trapezoid_weights(Quantity(ticks, si.ns)), Quantity[NDArray[np.float64]])
    assert_type(unp.trapezoid_weights(AffineQuantity(ticks, si.s)), Quantity[NDArray[np.float64]])
    assert_type(unp.trapezoid_weights(unknown), Quantity[NDArray[np.floating[Any]]])
