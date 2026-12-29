"""Trapezoidal integrals combine ordinate and coordinate units."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from unitx._numerics import Magnitude

np = pytest.importorskip('numpy')

from unitx import Quantity, Unit  # noqa: E402
from unitx.factor import Factor  # noqa: E402

if TYPE_CHECKING:
    from numpy.typing import NDArray


@pytest.mark.parametrize('y_unit', [Unit('A'), Factor(2) * Unit('mA')])
@pytest.mark.parametrize('x_unit', [Unit('ms'), Factor(3) * Unit('s')])
def test_trapezoid_coordinate_units(y_unit: Unit, x_unit: Unit) -> None:
    current = Quantity(np.array([1.0, 2, 4]), y_unit)
    time = Quantity(np.array([0.0, 2, 5]), x_unit)
    charge = np.trapezoid(current, x=time)
    assert charge.unit == y_unit * x_unit
    assert charge.value == 12
    assert charge.isclose(Quantity(12, y_unit * x_unit))
    np.testing.assert_array_equal(current.value, [1, 2, 4])
    np.testing.assert_array_equal(time.value, [0, 2, 5])


def test_trapezoid_mixed_inputs() -> None:
    values = np.array([1.0, 2, 3])
    coordinates = np.array([0.0, 1, 2])
    assert np.trapezoid(Quantity(values, 'V'), coordinates).isclose(Quantity(4, 'V'))
    assert np.trapezoid(values, Quantity(coordinates, 'ms')).isclose(Quantity(4, 'ms'))
    result = np.trapezoid(Quantity(values, 'nm^-1'), Quantity(coordinates, 'nm'))
    assert result.unit == Unit() and result.value == 4


@pytest.mark.parametrize('spacing', [2, np.float32(2), np.array(2.0), Quantity(2, 's')])
def test_trapezoid_spacing(
    spacing: int | np.float32 | NDArray[np.generic] | Quantity[Magnitude],
) -> None:
    current = Quantity(np.array([1.0, 2, 3]), 'A')
    result = np.trapezoid(current, dx=spacing)
    assert result.value == 8
    assert result.unit == current.unit * (spacing.unit if isinstance(spacing, Quantity) else Unit())


@pytest.mark.parametrize('axis', [0, 1, -1])
@pytest.mark.parametrize('coordinate_rank', [1, 2])
def test_trapezoid_axes(axis: int, coordinate_rank: int) -> None:
    values = np.arange(12.0).reshape(3, 4)[:, ::-1]
    coordinates = np.arange(values.shape[axis], dtype=float)
    if coordinate_rank == 2:
        coordinates = np.broadcast_to(
            coordinates[:, None] if axis == 0 else coordinates, values.shape
        )
    result = np.trapezoid(Quantity(values, 'W'), Quantity(coordinates, 's'), axis=axis)
    assert result.unit == Unit('W s')
    np.testing.assert_array_equal(result.value, np.trapezoid(values, coordinates, axis=axis))


@pytest.mark.parametrize('size', [0, 1])
def test_trapezoid_empty_intervals(size: int) -> None:
    result = np.trapezoid(Quantity(np.ones(size), 'V'), dx=Quantity(2, 's'))
    assert result.value == 0 and result.unit == Unit('V s')


def test_trapezoid_oriented_coordinates() -> None:
    y = Quantity(np.array([1.0, 2, 4]), 'A')
    x = Quantity(np.array([0.0, 2, 5]), 's')
    forward = np.trapezoid(y, x)
    reverse = np.trapezoid(y[::-1], x[::-1])
    assert reverse.isclose(-forward)
    # Explicit coordinates make dx irrelevant, including its unit and type.
    assert np.trapezoid(y, x, dx=object()).isclose(forward)


def test_trapezoid_invalid_spacing() -> None:
    with pytest.raises(TypeError, match='dx must be'):
        np.trapezoid(Quantity(np.arange(3.0), 'm'), dx=Quantity(np.ones(2), 's'))


def test_trapezoid_invalid_shape() -> None:
    with pytest.raises(ValueError):
        np.trapezoid(Quantity(np.arange(3.0), 'm'), Quantity(np.arange(5.0), 's'))


def test_trapezoid_invalid_options() -> None:
    q = Quantity(np.arange(3.0), 'm')
    with pytest.raises(TypeError):
        np.trapezoid(q, out=q)


def test_trapezoid_foreign_protocol() -> None:
    class Foreign:
        def __array_function__(
            self,
            func: Callable[..., object],
            types: tuple[type[object], ...],
            args: tuple[object, ...],
            kwargs: dict[str, object],
        ) -> str:
            return 'foreign dispatched'

    q = Quantity(np.arange(3.0), 'm')
    assert np.trapezoid(q, Foreign()) == 'foreign dispatched'


@pytest.mark.parametrize('origin', [Quantity(100, 's'), Quantity(10**300, 's')])
@pytest.mark.parametrize('reverse', [False, True])
def test_trapezoid_affine_coordinates(origin: Quantity[int], reverse: bool) -> None:
    from unitx import AffineQuantity, AffineUnit

    delta = Factor(2) * Unit('ms')
    coordinates = np.array([0.0, 2.0, 5.0])
    samples = np.array([[1.0, 2.0, 4.0], [2.0, 3.0, 5.0]]) * (1 + 2j)
    if reverse:
        coordinates, samples = coordinates[::-1], samples[:, ::-1]
    x = AffineQuantity(coordinates, AffineUnit(origin, delta_unit=delta))
    y = Quantity(samples, 'W')
    result = np.trapezoid(y=y, x=x, dx=object())
    assert result.unit == y.unit * delta
    np.testing.assert_array_equal(result.value, np.trapezoid(samples, coordinates))
    np.testing.assert_array_equal(result.value, np.trapezoid(y, x=x - x[0]).value)
    bare = np.trapezoid(samples, x=x)
    assert bare.unit == delta
    np.testing.assert_array_equal(bare.value, result.value)


def test_trapezoid_invalid_scalar_point() -> None:
    from unitx import AffineQuantity

    with pytest.raises(TypeError, match='array of affine coordinates'):
        np.trapezoid(Quantity(np.ones(3), 'W'), x=AffineQuantity(1, 's'))


def test_trapezoid_invalid_point_spacing() -> None:
    from unitx import AffineQuantity

    with pytest.raises(TypeError, match='requires linear quantities'):
        np.trapezoid(Quantity(np.ones(3), 'W'), dx=AffineQuantity(1, 's'))


def test_trapezoid_invalid_logarithmic_coordinates() -> None:
    from unitx import LogQuantity
    from unitx.si import si

    with pytest.raises(TypeError, match='requires linear quantities'):
        np.trapezoid(Quantity(np.ones(3), 'W'), x=LogQuantity(np.arange(3.0), si.dBm))
