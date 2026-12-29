"""Wrapped numerical operations keep their types through public NumPy adapters."""

from decimal import Decimal
from fractions import Fraction
from typing import Any, assert_type

import numpy as np
from numpy.typing import NDArray

from unitx import AffineQuantity, LogQuantity, Quantity, math
from unitx import numpy as unp
from unitx.si import si
from unitx.typing import Array


def check_array_narrowing(
    measurements: Quantity[NDArray[np.float64] | np.float64],
    matrix: Quantity[NDArray[np.complex128]],
    readings: AffineQuantity[NDArray[np.float32] | np.float32],
    levels: LogQuantity[NDArray[np.int32] | np.int32],
    unknown: Quantity[Array],
) -> None:
    if unp.is_array(measurements):
        assert_type(measurements, Quantity[NDArray[np.float64]])
    total = matrix.sum(axis=(1, 2))
    assert_type(total, Quantity[NDArray[np.complex128] | np.complex128])
    if unp.is_array(total, ndim=1):
        assert_type(total, Quantity[NDArray[np.complex128]])
    if unp.is_array(readings, ndim=0):
        assert_type(readings, AffineQuantity[NDArray[np.float32]])
    if unp.is_array(levels, ndim=np.int64(2)):
        assert_type(levels, LogQuantity[NDArray[np.int32]])
    if unp.is_array(unknown):
        assert_type(unknown, Quantity[NDArray[np.number[Any]]])


def check_calculus(values: NDArray[np.float64]) -> None:
    q = Quantity(values, si.m)
    x = Quantity(values, si.s)
    assert_type(unp.trapezoid(q, x), Quantity[NDArray[np.float64] | np.float64])
    assert_type(unp.gradient(q, axis=0), Quantity[NDArray[np.float64]])
    assert_type(unp.zeros_like(q), Quantity[NDArray[np.float64]])
    assert_type(unp.ones_like(q), Quantity[NDArray[np.float64]])
    assert_type(unp.full_like(q, 2 * si.cm), Quantity[NDArray[np.float64]])
    assert_type(unp.empty_like(Quantity(np.float64(1), si.s)), Quantity[NDArray[np.float64]])
    assert_type(
        unp.zeros_like(AffineQuantity(values, si.degC)), AffineQuantity[NDArray[np.float64]]
    )
    assert_type(unp.ones_like(LogQuantity(values, si.dBm)), LogQuantity[NDArray[np.float64]])
    assert_type(math.sinpi(q / si.m), Quantity[NDArray[np.float64] | np.float64])
    assert_type(math.cospi(q / si.m), Quantity[NDArray[np.float64] | np.float64])


def check_allocations(values: NDArray[np.float32]) -> None:
    q = Quantity(values, si.m)
    assert_type(unp.zeros_like(q, dtype=int), Quantity[NDArray[np.intp]])
    assert_type(unp.ones_like(q, dtype=np.float64), Quantity[NDArray[np.float64]])
    assert_type(unp.empty_like(q, dtype=np.dtype(np.complex64)), Quantity[NDArray[np.complex64]])
    assert_type(unp.full_like(2 * si.m, 30 * si.cm, np.float32), Quantity[NDArray[np.float32]])
    assert_type(unp.ones_like(20 @ si.degC, dtype=float), AffineQuantity[NDArray[np.float64]])
    assert_type(unp.zeros_like(20 @ si.dBm, dtype=np.int32), LogQuantity[NDArray[np.int32]])
    # A Python integer's default native dtype can depend on its value.
    assert_type(unp.zeros_like(2 * si.m), Quantity[NDArray[Any]])


def check_norm(
    measured: Quantity[NDArray[np.float64]],
    expected: Quantity[NDArray[np.float64]],
    complex_values: NDArray[np.complex128],
) -> None:
    assert_type(unp.norm(measured), Quantity[np.float64])
    assert_type((unp.norm(measured - expected) / unp.norm(expected)).n, np.float64)
    signal = Quantity(complex_values, si.V)
    assert_type(unp.norm(signal), Quantity[np.float64])
    assert_type(unp.norm(signal, axis=0), Quantity[NDArray[np.float64] | np.float64])
    assert_type(unp.norm(signal, keepdims=True), Quantity[NDArray[np.float64] | np.float64])
    assert_type(unp.norm(signal.astype(np.complex64), ord=np.float64(1.3)), Quantity[np.float32])
    assert_type(unp.norm(measured.astype(int)), Quantity[np.float64])


def check_steps(values: NDArray[np.float32], axis: tuple[int, ...]) -> None:
    q = Quantity(values, si.m)
    assert_type(
        unp.trapezoid(q, dx=Quantity(Fraction(1, 2), si.s)),
        Quantity[NDArray[np.float32] | np.float32],
    )
    assert_type(unp.trapezoid(q, dx=Decimal('0.5')), Quantity[NDArray[np.float32] | np.float32])
    assert_type(unp.trapezoid(q, dx=np.float64(0.5)), Quantity[NDArray[np.float64] | np.float64])
    times = AffineQuantity(values, si.s)
    levels = LogQuantity(values, si.dBm)
    assert_type(unp.gradient(q, times, axis=(0,)), Quantity[NDArray[np.float32]])
    assert_type(unp.gradient(levels, times, axis=0), Quantity[NDArray[np.float32]])
    assert_type(unp.gradient(q, axis=(1, 0)), tuple[Quantity[NDArray[np.float32]], ...])
    assert_type(unp.gradient(q, axis=()), tuple[()])
    assert_type(
        unp.gradient(q, axis=axis),
        Quantity[NDArray[np.float32]] | tuple[Quantity[NDArray[np.float32]], ...],
    )
    assert_type(unp.gradient(2 * si.m), tuple[()])
