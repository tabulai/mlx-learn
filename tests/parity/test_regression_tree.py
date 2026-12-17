"""Exact splits and packed queries on standalone regression trees."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor as SklearnDecisionTreeRegressor
from sklearn.tree import ExtraTreeRegressor

from mlxlearn.ensemble._forest_regression import (
    _ForestExtraRegressionTree,
    _ForestRegressionTree,
    native_predict,
)
from mlxlearn.tree import DecisionTreeRegressor


@pytest.mark.skipif(native_predict is None, reason="requires the packed tree walker")
@pytest.mark.parametrize(
    "estimator, reference",
    [(DecisionTreeRegressor, SklearnDecisionTreeRegressor), (_ForestExtraRegressionTree, ExtraTreeRegressor)],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("outputs", [1, 3])
def test_packed_tree_queries_preserve_lazy_values(estimator, reference, dtype, outputs):
    rng = np.random.default_rng(71)
    X = rng.normal(size=(200, 5)).astype(np.float32)
    y = rng.normal(size=(len(X), outputs)).squeeze()
    weight = rng.uniform(0.1, 3, len(X))
    params = {"min_samples_leaf": 4, "random_state": 15}
    model = estimator(**params).fit(X, y, sample_weight=weight)
    ref = reference(**params).fit(X, y, sample_weight=weight)
    query = rng.normal(size=(259, 5)).astype(dtype)

    expected = ref.predict(query)
    np.testing.assert_array_equal(model.predict(query), expected)
    np.testing.assert_array_equal(model.apply(query), ref.apply(query))
    assert (model.decision_path(query) != ref.decision_path(query)).nnz == 0
    assert model.tree_._value_cache is None
    assert model._plans.cpu is None

    # The value array becomes authoritative once exposed to the caller.
    model.tree_.value[...] += 2.0
    np.testing.assert_array_equal(model.predict(query), expected + 2.0)


def test_packed_tree_queries_defer_nonfinite_coordinates_to_validation():
    # Missing samples belong with the minority, contrary to the default route.
    X = np.array([[0.0, 0.0]] * 2 + [[1.0, 0.0]] * 5 + [[np.nan, 0.0]])
    model = _ForestRegressionTree(random_state=3, max_depth=1).fit(X, [0, 0, 1, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(model.predict(X[-1:]), [0.0])
    np.testing.assert_array_equal(model.apply(X[-1:]), model.apply(X[:1]))

    # Even an unused column must fit in float32.
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="infinity|too large"):
        model.predict(np.array([[0.0, 1e100]]))


@pytest.mark.parametrize("outputs", [1, 3])
def test_parallel_tied_features_keep_sklearn_order(outputs):
    # Every column has more than 256 levels (presorted) but many repeated
    # values. Each tied run depends on the preceding draw's sample order.
    rng = np.random.default_rng(835)
    X = rng.integers(0, 900, size=(4097, 9)).astype(np.float32)
    y = rng.normal(size=(len(X), outputs)).squeeze()
    weights = rng.uniform(0.2, 2.0, len(X))
    actual = _ForestRegressionTree(random_state=42).fit(X, y, sample_weight=weights).tree_
    expected = SklearnDecisionTreeRegressor(random_state=42).fit(X, y, sample_weight=weights).tree_
    for name in ("feature", "threshold", "value", "weighted_n_node_samples", "impurity"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize(
    "estimator, reference",
    [(DecisionTreeRegressor, SklearnDecisionTreeRegressor), (_ForestExtraRegressionTree, ExtraTreeRegressor)],
)
@pytest.mark.parametrize("outputs", [4, 5, 9])
def test_multi_output_split_score_rounding(estimator, reference, outputs):
    # Several features can separate the same two samples in opposite
    # directions. The proxy score must round identically for each direction.
    rng = np.random.default_rng(42)
    X = rng.standard_normal((301, 8)).astype(np.float32)
    y = rng.standard_normal((len(X), outputs))
    actual = estimator(random_state=13).fit(X, y).tree_
    expected = reference(random_state=13).fit(X, y).tree_
    for name in ("feature", "threshold", "value", "impurity"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize("n", [601, 5001])
def test_near_constant_last_draw_preserves_sample_order(n):
    # Sorting the last feature still affects child sums when its entire
    # range is below the split tolerance.
    rng = np.random.default_rng(33)
    X = rng.normal(size=(n, 8)).astype(np.float32)
    X[:, 1] = rng.uniform(0, 1e-8, len(X))
    y = rng.normal(size=len(X))
    model = _ForestRegressionTree(random_state=42, max_depth=1).fit(X, y)
    ref = SklearnDecisionTreeRegressor(random_state=42, max_depth=1).fit(X, y)
    np.testing.assert_array_equal(model.tree_.value, ref.tree_.value)
    np.testing.assert_array_equal(model.tree_.impurity, ref.tree_.impurity)


@pytest.mark.parametrize("n", [2, 3])
def test_extra_tree_rejects_empty_child_at_rng_endpoint(n):
    def endpoint_rng():
        # Seed the splitter so its second draw hits RAND_R_MAX.
        rng = np.random.RandomState(0)
        state = list(rng.get_state())
        state[1][0] = 2136116525
        state[2] = 0
        rng.set_state(tuple(state))
        return rng

    # Cancellation rounds the threshold to zero, above every sample.
    X = np.array([[-1.0], [-1e-20], [-0.7]][:n], dtype=np.float32)
    y = np.array([0.1, 0.7, 0.3][:n])
    model = _ForestExtraRegressionTree(random_state=endpoint_rng()).fit(X, y)
    ref = ExtraTreeRegressor(random_state=endpoint_rng()).fit(X, y)
    assert model.tree_.node_count == ref.tree_.node_count
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))


def test_extra_tree_overflowing_sum_of_squares():
    # Each square is finite, but their sum overflows and the gain becomes NaN.
    X = np.array([[0.0], [1.0]], dtype=np.float32)
    y = np.array([-1e154, 1e154])
    with np.errstate(over="ignore", invalid="ignore"):
        model = _ForestExtraRegressionTree(random_state=0).fit(X, y)
        ref = ExtraTreeRegressor(random_state=0).fit(X, y)
    assert model.tree_.node_count == ref.tree_.node_count
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))


def test_presort_keeps_child_order_after_overflow():
    # A single very large target leaves the right child with NaN impurity
    # (inf - inf). It still splits, so its lists must omit the left child.
    rng = np.random.default_rng(33)
    X = rng.normal(size=(601, 8)).astype(np.float32)
    X[0, 0] = -10
    y = rng.normal(size=len(X))
    y[0] = 1.5e154
    with np.errstate(over="ignore", invalid="ignore"):
        model = _ForestRegressionTree(random_state=42, max_depth=2).fit(X, y)
        ref = SklearnDecisionTreeRegressor(random_state=42, max_depth=2).fit(X, y)
    for field in ("feature", "threshold", "n_node_samples", "value", "impurity"):
        np.testing.assert_array_equal(getattr(model.tree_, field), getattr(ref.tree_, field))
