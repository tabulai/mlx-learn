"""Input preparation and size rules of the logistic estimator."""

import numpy as np
import pytest

from mlxlearn._common.preparation import prepare_float32
from mlxlearn.exceptions import UnsupportedInputError
from mlxlearn.linear_model._logistic import MLXLogisticMixin


def test_checked_cast_reuses_conversion_without_changing_input():
    X = np.arange(120.0).reshape(12, 10)[:, ::2]
    original = X.copy()
    prepared, finite = prepare_float32(X)
    assert finite
    np.testing.assert_array_equal(prepared, X.astype(np.float32))
    np.testing.assert_array_equal(X, original)
    assert prepared.dtype == np.float32
    assert prepared.flags.c_contiguous
    assert not np.shares_memory(prepared, X)


@pytest.mark.parametrize("other", [0.0, np.nan, np.inf, -np.inf])
def test_checked_cast_preserves_finite_overflow_capability_error(other):
    with pytest.raises(UnsupportedInputError, match="infinite in float32"):
        prepare_float32(np.array([[1e300, other]]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_checked_cast_leaves_invalid_nonfinite_values_for_validation(bad):
    X = np.array([[bad, 1.0]])
    prepared, finite = prepare_float32(X)
    assert prepared is X and not finite


def test_checked_cast_preserves_array_subclass_validation():
    # validate_data must still see the original subclass and enforce its rules.
    class ArraySubclass(np.ndarray):
        pass

    X = np.arange(4.0).reshape(2, 2).view(ArraySubclass)
    assert prepare_float32(X)[0] is X


@pytest.mark.parametrize(
    "rows, columns, below",
    [(5000, 32, True), (20000, 512, True), (20000, 1024, False),
     (249999, 32, True), (250000, 32, False), (500000, 16, False),
     (250000, 16, True)],
)
def test_tall_crossover_keeps_both_size_floors(rows, columns, below):
    assert MLXLogisticMixin()._below_crossover(rows, columns)[0] is below
