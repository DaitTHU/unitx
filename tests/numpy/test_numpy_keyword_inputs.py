"""Supported NumPy calls retain their ordinary input parameter names."""

from collections.abc import Callable
from typing import Any

import pytest

np = pytest.importorskip('numpy')

from unitx import AffineQuantity, Quantity  # noqa: E402
from unitx.si import si  # noqa: E402


@pytest.mark.parametrize(
    'operation,name,options',
    [
        (np.sum, 'a', {}),
        (np.mean, 'a', {'axis': 0}),
        (np.std, 'a', {'axis': 0}),
        (np.median, 'a', {}),
        (np.sort, 'a', {}),
        (np.clip, 'a', {'min': 50 * si.cm, 'max': 1 * si.m}),
        (np.transpose, 'a', {}),
        (np.ravel, 'a', {}),
        (np.zeros_like, 'a', {'dtype': np.float32}),
        (np.flip, 'm', {}),
        (np.tile, 'A', {'reps': 2}),
        (np.broadcast_to, 'array', {'shape': (2, 3)}),
        (np.diag, 'v', {}),
        (np.unique, 'ar', {}),
        (np.real, 'val', {}),
        (np.angle, 'z', {}),
        (np.fft.fftshift, 'x', {}),
        (np.resize, 'a', {'new_shape': (2, 3)}),
        (np.trim_zeros, 'filt', {}),
        (np.take_along_axis, 'arr', {'indices': np.array([2, 0]), 'axis': 0}),
        (np.delete, 'arr', {'obj': 1}),
    ],
)
def test_numpy_keyword_input(
    operation: Callable[..., Any], name: str, options: dict[str, Any]
) -> None:
    q = Quantity(np.array([0.0, 2.0, 1.0]), si.m)
    result = operation(**{name: q}, **options)
    expected = operation(q, **options)
    assert result.unit == expected.unit
    np.testing.assert_array_equal(result.value, expected.value)


@pytest.mark.parametrize('operation', [np.mean, np.std, np.transpose, np.zeros_like])
def test_numpy_point_keyword_input(operation: Callable[..., Any]) -> None:
    q = AffineQuantity(np.array([10.0, 20.0]), si.degC)
    result = operation(a=q)
    expected = operation(q)
    assert type(result) is type(expected)
    assert result.unit == expected.unit
    np.testing.assert_array_equal(result.value, expected.value)


@pytest.mark.parametrize('operation', [np.hstack, np.vstack, np.dstack, np.column_stack])
def test_numpy_stack_keyword_input(operation: Callable[..., Any]) -> None:
    q = Quantity(np.array([1.0, 2.0]), si.m)
    result = operation(tup=[q, q.to(si.cm)])
    expected = operation([q, q.to(si.cm)])
    assert result.unit == expected.unit
    np.testing.assert_array_equal(result.value, expected.value)


def test_numpy_split_keyword_input() -> None:
    q = Quantity(np.arange(4.0), si.m)
    result = np.split(ary=q, indices_or_sections=2)
    for actual, expected in zip(result, np.split(q, 2), strict=True):
        np.testing.assert_array_equal(actual.value, expected.value)
        assert actual.unit == expected.unit


@pytest.mark.parametrize('operation', [np.isclose, np.allclose])
def test_numpy_close_keyword_inputs(operation: Callable[..., Any]) -> None:
    q = Quantity(np.array([1.0, 2.0]), si.m)
    np.testing.assert_array_equal(operation(a=q, b=q.to(si.cm), atol=0), True)
    np.testing.assert_array_equal(operation(q, b=q.to(si.cm), atol=0), True)


def test_numpy_set_keyword_inputs() -> None:
    q = Quantity(np.array([1.0, 2.0]), si.m)
    np.testing.assert_array_equal(
        np.isin(element=q, test_elements=Quantity(np.array([100]), si.cm)), [True, False]
    )


@pytest.mark.parametrize('operation', [np.convolve, np.correlate])
def test_numpy_convolution_keyword_inputs(operation: Callable[..., Any]) -> None:
    a = Quantity(np.array([1.0, 2.0]), si.V)
    b = Quantity(np.array([3.0, 4.0]), si.A)
    actual = operation(a=a, v=b)
    expected = operation(a, b)
    assert actual.unit == si.V * si.A
    np.testing.assert_array_equal(actual.value, expected.value)


def test_numpy_keyword_invalid_duplicate() -> None:
    q = Quantity(np.arange(3.0), si.m)
    with pytest.raises(TypeError):
        np.sum(q, a=q)


def test_numpy_empty_like_keyword_input() -> None:
    q = Quantity(np.arange(3.0), si.m)
    result = np.empty_like(prototype=q, dtype=np.float32, shape=(2, 3))
    assert result.unit == q.unit
    assert result.value.shape == (2, 3)
    assert result.value.dtype == np.float32


def test_numpy_keyword_invalid_positional_only() -> None:
    q = Quantity(np.eye(2), si.m)
    with pytest.raises(TypeError):
        np.linalg.matrix_transpose(x=q)
