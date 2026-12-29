"""The assertion accepts inferred array and scalar quantities without casts."""

from typing import assert_type

import numpy as np

from unitx.si import si
from unitx.testing import assert_allclose

actual = np.array([1.0, 2.0], dtype=np.float64) * si.m
desired = np.array([100.0, 200.0], dtype=np.float64) * si.cm
assert_type(assert_allclose(actual, desired, atol=0.1 * si.mm), None)
assert_allclose(actual.sum(), desired.sum(), rtol=1e-8)
