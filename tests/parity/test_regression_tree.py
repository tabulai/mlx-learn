"""Exact splits and packed queries on standalone regression trees."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

from mlxlearn.ensemble._forest_regression import (
    _ForestExtraRegressionTree,
    _ForestRegressionTree,
    native_predict,
)


@pytest.mark.skipif(native_predict is None, reason="requires the packed tree walker")
@pytest.mark.parametrize(
    "estimator, reference",
    [(_ForestRegressionTree, DecisionTreeRegressor), (_ForestExtraRegressionTree, ExtraTreeRegressor)],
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
    expected = DecisionTreeRegressor(random_state=42).fit(X, y, sample_weight=weights).tree_
    for name in ("feature", "threshold", "value", "weighted_n_node_samples", "impurity"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize(
    "estimator, reference",
    [(_ForestRegressionTree, DecisionTreeRegressor), (_ForestExtraRegressionTree, ExtraTreeRegressor)],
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
