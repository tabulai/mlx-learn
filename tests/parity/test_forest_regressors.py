"""Exact scikit-learn parity for the random forest and extra-trees regressors.

Regression sums ``sample_weight * y``, which rounds, so scikit-learn's trees
depend on the order in which it visits samples. These tests compare every tree
bit for bit: structure, thresholds, impurities, node weights and node means.
Predictions are compared bit for bit with scikit-learn at one job, where it
adds the trees in order.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import sklearn
from sklearn.base import clone, is_regressor
from sklearn.datasets import load_diabetes
from sklearn.ensemble import ExtraTreesRegressor as SkExtraTreesRegressor
from sklearn.ensemble import RandomForestRegressor as SkRandomForestRegressor
from sklearn.exceptions import DataConversionWarning, NotFittedError
from sklearn.inspection import partial_dependence
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor as SkDecisionTreeRegressor
from sklearn.tree import ExtraTreeRegressor as SkExtraTreeRegressor
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted

from mlxlearn import config_context, get_last_backend_event
from mlxlearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, _forest
from mlxlearn.exceptions import UnsupportedInputError, UnsupportedParameterError

SKLEARN = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
# scikit-learn 1.7 treated a feature whose non-missing values were all equal as
# constant even when values were missing, and its final partition skipped one
# sample; 1.8 fixed both. The forests follow the fixed behavior. scikit-learn 1.8.0
# can still take a column with missing values for a complete one when several
# columns have them, so its trees can differ then; 1.9 does not.
needs_fixed_missing = pytest.mark.skipif(
    SKLEARN < (1, 8), reason="scikit-learn 1.7 mishandles missing values in trees"
)

PAIRS = [
    pytest.param(RandomForestRegressor, SkRandomForestRegressor, id="forest"),
    pytest.param(ExtraTreesRegressor, SkExtraTreesRegressor, id="extra"),
]
TREE_ARRAYS = (
    "children_left",
    "children_right",
    "feature",
    "threshold",
    "impurity",
    "n_node_samples",
    "weighted_n_node_samples",
    "value",
)
PARAMS = [
    {},
    {"bootstrap": True, "max_samples": 0.6},
    {"bootstrap": False, "max_features": "sqrt", "min_samples_leaf": 3},
    {"max_depth": 6, "min_samples_split": 12, "max_features": 0.5},
    {"min_weight_fraction_leaf": 0.02, "min_impurity_decrease": 1e-3},
    {"bootstrap": True, "max_samples": 40, "max_features": 2},
    {"ccp_alpha": 0.01},
]


def _assert_same_trees(model, ref):
    assert model.n_outputs_ == ref.n_outputs_
    assert len(model.estimators_) == len(ref.estimators_)
    for i, (member, other) in enumerate(zip(model.estimators_, ref.estimators_, strict=True)):
        assert member.random_state == other.random_state
        a, b = member.tree_, other.tree_
        assert a.node_count == b.node_count, f"tree {i} node_count mismatch"
        assert a.max_depth == b.max_depth
        for name in TREE_ARRAYS:
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=f"tree {i} {name}")
        branch = b.children_left != -1
        np.testing.assert_array_equal(a.missing_go_to_left[branch], b.missing_go_to_left[branch])


def _assert_same_queries(model, ref, X_query):
    prediction, expected = model.predict(X_query), ref.predict(X_query)
    assert prediction.dtype == expected.dtype and prediction.shape == expected.shape
    np.testing.assert_array_equal(prediction, expected)
    np.testing.assert_array_equal(model.apply(X_query), ref.apply(X_query))


def _fit_pair(estimator, reference, X, y, sample_weight=None, **params):
    params = {"n_estimators": 6, "random_state": 7, **params}
    model = estimator(**params).fit(X, y, sample_weight=sample_weight)
    event = get_last_backend_event()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = reference(n_jobs=1, **params).fit(X, y, sample_weight=sample_weight)
    assert event.backend == "cpu"
    expected_solver = "random-native" if estimator is ExtraTreesRegressor else "exact-native"
    assert event.extra["solver"] == expected_solver
    return model, ref


def _continuous(seed=0, n=700, d=9):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = 2.0 * X[:, 0] + np.sin(3.0 * X[:, 1]) + X[:, 2] * X[:, 3] + 0.3 * rng.standard_normal(n)
    return X, y, rng.standard_normal((300, d))


def _tied(seed=1, n=700, d=9):
    """Integer-valued features with heavy ties, signed zeros, a constant and a duplicate column."""
    rng = np.random.default_rng(seed)
    X = rng.integers(-3, 8, size=(n, d)).astype(np.float32)
    X[:, 4] = 5.0
    X[:, 5] = X[:, 0]
    X[rng.random(n) < 0.3, 6] = -0.0
    X[rng.random(n) < 0.3, 6] = 0.0
    y = 1.7 * X[:, 0] + 0.01 * X[:, 1] * X[:, 2] + rng.standard_cauchy(n) * 0.05
    return X, y, rng.integers(-4, 9, size=(300, d)).astype(np.float64)


def _with_missing(rng, X, rate=0.12):
    X = np.array(X, dtype=np.float32)
    X[rng.random(X.shape) < rate] = np.nan
    return X


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_defaults_tags_and_clone(estimator, reference):
    X, y, _ = _continuous(n=200)
    model = estimator()
    assert model.get_params() == reference().get_params()
    assert is_regressor(model) and isinstance(model, reference)
    tags = get_tags(model)
    assert tags.input_tags.sparse and tags.input_tags.allow_nan
    assert tags.target_tags.multi_output
    with pytest.raises(NotFittedError):
        model.predict(X)

    model.set_params(n_estimators=4, max_depth=3, random_state=7)
    assert model.fit(X, y) is model
    event = get_last_backend_event()
    assert (event.estimator, event.operation, event.backend) == (estimator.__name__, "fit", "cpu")
    assert model.execution_backend_ == "cpu"
    fresh = clone(model)
    assert type(fresh) is estimator and fresh.get_params() == model.get_params()
    with pytest.raises(NotFittedError):
        check_is_fitted(fresh)
    np.testing.assert_array_equal(fresh.fit(X, y).predict(X), model.predict(X))


@pytest.mark.parametrize("estimator", [RandomForestRegressor, ExtraTreesRegressor])
def test_failed_fits_keep_the_previous_state(estimator):
    X, y, X_query = _continuous(n=250)
    model = estimator(n_estimators=3, random_state=1)
    with pytest.raises(ValueError, match="n_jobs == 0"):
        model.set_params(n_jobs=0).fit(X, y)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)

    model.set_params(n_jobs=None, bootstrap=True, oob_score=True, warm_start=True).fit(X, y)
    trees = list(model.estimators_)
    expected, oob = model.predict(X_query), model.oob_prediction_.copy()
    for change in ("features", "rows", "fewer-trees", "criterion"):
        model.set_params(n_estimators=5, criterion="squared_error")
        args = (X, y)
        if change == "features":
            args = (X[:, :-1], y)
        elif change == "rows":
            args = (X[:-10], y[:-10])
        elif change == "fewer-trees":
            model.set_params(n_estimators=2)
        else:
            model.set_params(criterion="poisson")
        with pytest.raises(ValueError):
            model.fit(*args)
        assert model.estimators_ == trees
        np.testing.assert_array_equal(model.oob_prediction_, oob)
    model.set_params(n_estimators=3, criterion="squared_error")
    np.testing.assert_array_equal(model.predict(X_query), expected)

    # A cold refit without out-of-bag scoring drops the stale results.
    model.set_params(warm_start=False, oob_score=False).fit(X, y)
    assert not hasattr(model, "oob_prediction_") and not hasattr(model, "oob_score_")


@pytest.mark.skipif(SKLEARN < (1, 9), reason="scikit-learn before 1.9 draws bootstrap rows uniformly")
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_bootstrap_draws_survive_caller_mutating_sample_weights(estimator, reference):
    X, y, _ = _continuous(seed=6, n=250)
    weights = np.random.default_rng(8).uniform(0.2, 3.0, size=len(X))
    params = {"n_estimators": 4, "random_state": 3, "bootstrap": True}
    model = estimator(**params).fit(X, y, sample_weight=weights)
    ref = reference(**params).fit(X, y, sample_weight=weights.copy())
    weights[:] = 1.0
    for drawn, expected in zip(model.estimators_samples_, ref.estimators_samples_, strict=True):
        np.testing.assert_array_equal(drawn, expected)


def _repeated(seed=2, n=4000, d=6):
    """Many distinct values with frequent repeats: ties at large nodes that vanish deeper."""
    rng = np.random.default_rng(seed)
    X = np.round(rng.standard_normal((n, d)) * 150).astype(np.float32)  # about 1,000 levels
    X[:, 1] = rng.standard_normal(n).astype(np.float32)                 # continuous, rarely tied
    X[rng.random(n) < 0.2, 2] = 0.0
    X[rng.random(n) < 0.2, 2] = -0.0
    y = X[:, 0] / 100 + np.sin(X[:, 1]) + 0.3 * rng.standard_normal(n)
    return X, y, np.round(rng.standard_normal((300, d)) * 150)


@pytest.mark.parametrize("data", [_continuous, _tied], ids=["continuous", "tied"])
@pytest.mark.parametrize("params", PARAMS)
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_exact_parity(estimator, reference, params, data):
    X, y, X_query = data()
    model, ref = _fit_pair(estimator, reference, X, y, **params)
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, X_query)


@pytest.mark.parametrize(
    "params", [{}, {"bootstrap": False, "max_features": 0.5}, {"max_depth": 9, "min_samples_leaf": 3}]
)
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_values_repeated_at_large_nodes_exact_parity(estimator, reference, params):
    X, y, X_query = _repeated()
    model, ref = _fit_pair(estimator, reference, X, y, **params)
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, X_query)


@pytest.mark.parametrize("missing", [False, pytest.param(True, marks=needs_fixed_missing)])
@pytest.mark.parametrize("data", [_continuous, _repeated], ids=["continuous", "repeated"])
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_exact_sum_targets_on_continuous_features(estimator, reference, data, missing):
    # Integer targets with integer tree weights sum exactly in any order, so
    # these fits skip scikit-learn's sample order; the trees must not change.
    X, y, X_query = data()
    rng = np.random.default_rng(23)
    if missing:
        X = _with_missing(rng, X)
        X_query = _with_missing(rng, X_query)
    y = np.round(y * 10)
    # max_features=1 draws too few features for presorted lists to pay.
    for params in (
        {},
        {"bootstrap": False},
        {"bootstrap": True, "max_samples": 0.5, "min_samples_leaf": 2},
        {"max_features": 1},
    ):
        model, ref = _fit_pair(estimator, reference, X, y, **params)
        _assert_same_trees(model, ref)
        _assert_same_queries(model, ref, X_query)


@pytest.mark.parametrize(
    "kind", ["fractional", "integer", "zeros", "float32", "uniform", "tiny"]
)
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_sample_weights_exact_parity(estimator, reference, bootstrap, kind):
    X, y, X_query = _tied(seed=5)
    rng = np.random.default_rng(11)
    n = len(X)
    weights = {
        "fractional": rng.uniform(0.2, 3.0, size=n),
        "integer": rng.integers(1, 5, size=n).astype(np.float64),
        "zeros": np.where(rng.random(n) < 0.3, 0.0, rng.uniform(0.5, 2.0, size=n)),
        "float32": rng.uniform(0.2, 3.0, size=n).astype(np.float32),
        "uniform": np.full(n, 0.3),
        "tiny": rng.uniform(1e-9, 3e-9, size=n),
    }[kind]
    model, ref = _fit_pair(
        estimator, reference, X, y, sample_weight=weights, bootstrap=bootstrap,
        min_weight_fraction_leaf=0.01,
    )
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, X_query)


@pytest.mark.skipif(
    SKLEARN >= (1, 9), reason="scikit-learn 1.9 draws bootstrap rows in proportion to their weights"
)
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_bootstrap_trees_without_any_weight_match(estimator, reference):
    # Before 1.9 a tree can draw only rows whose weight is zero. scikit-learn
    # stores a single node with 0/0 for its impurity and its mean.
    X, y, X_query = _continuous(seed=15, n=40)
    weights = np.zeros(len(X))
    weights[:3] = 1.0
    params = {"n_estimators": 12, "bootstrap": True, "max_samples": 3}
    with np.errstate(invalid="ignore"):
        model, ref = _fit_pair(estimator, reference, X, y, sample_weight=weights, **params)
        empty = [m for m in ref.estimators_ if m.tree_.weighted_n_node_samples[0] == 0]
        assert empty and np.isnan(empty[0].tree_.impurity[0])
        _assert_same_trees(model, ref)
        _assert_same_queries(model, ref, X_query)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("params", [{}, {"bootstrap": True, "min_samples_leaf": 2, "max_features": 0.6}])
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_multi_output_exact_parity(estimator, reference, params, weighted):
    X, y, X_query = _continuous(seed=3)
    rng = np.random.default_rng(4)
    Y = np.column_stack([y, 1e3 * np.cos(X[:, 2]) + rng.standard_normal(len(X)), X[:, 4] ** 2])
    weights = rng.uniform(0.3, 2.0, size=len(X)) if weighted else None
    model, ref = _fit_pair(estimator, reference, X, Y, sample_weight=weights, **params)
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, X_query)
    assert model.predict(X_query).shape == (len(X_query), 3)
    np.testing.assert_array_equal(
        model.estimators_[0].predict(X_query), ref.estimators_[0].predict(X_query)
    )


@pytest.mark.parametrize(
    "target",
    ["integer", "constant", "offset", "float32", "int64", "tiny", "two-values"],
)
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_target_values_exact_parity(estimator, reference, target):
    X, y, X_query = _tied(seed=9)
    y = {
        "integer": np.round(10 * y),
        "constant": np.full(len(y), 3.25),
        "offset": y + 1e9,
        "float32": y.astype(np.float32),
        "int64": np.round(10 * y).astype(np.int64),
        "tiny": y * 1e-200,
        "two-values": (y > np.median(y)).astype(np.float64),
    }[target]
    model, ref = _fit_pair(estimator, reference, X, y)
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, X_query)


def test_exact_sum_detection():
    from mlxlearn.ensemble._forest import _FitWeights
    from mlxlearn.ensemble._forest_regression import _sums_are_exact

    def weights(n, sample_weight=None, n_bootstrap=0):
        return _FitWeights(sample_weight, n_bootstrap, False, False, True, n_bootstrap, False)

    n = 1000
    integers = np.arange(n, dtype=np.float64)[:, None] - 500
    assert _sums_are_exact(integers, weights(n), bootstrap=False)
    assert _sums_are_exact(integers * 0.25, weights(n), bootstrap=False)       # dyadic
    assert _sums_are_exact(integers * 2.0**80, weights(n), bootstrap=False)    # large quantum
    assert _sums_are_exact(np.zeros((n, 2)), weights(n), bootstrap=False)
    assert not _sums_are_exact(integers + 0.1, weights(n), bootstrap=False)
    assert not _sums_are_exact(integers * 1e10, weights(n), bootstrap=False)   # squares too large
    assert not _sums_are_exact(integers * 2.0**600, weights(n), bootstrap=False)  # overflow
    assert not _sums_are_exact(integers * 2.0**-600, weights(n), bootstrap=False)  # underflow
    fractional = np.full(n, 0.1)
    assert not _sums_are_exact(integers, weights(n, fractional), bootstrap=False)
    assert _sums_are_exact(integers, weights(n, np.full(n, 0.5)), bootstrap=False)
    # Bootstrap counts are integers; before 1.9 they multiply the sample weights.
    assert _sums_are_exact(integers, weights(n, None, n), bootstrap=True)
    # Integer weights whose total passes 2**52 make even the weight sums round.
    huge = np.full(n, 2.0**44)
    huge[0] = 1.0
    assert not _sums_are_exact(np.zeros((n, 1)) + 1, weights(n, huge), bootstrap=False)


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_integer_weights_past_exact_range_match(estimator, reference):
    # Integer targets and weights, but the weights add past 2**53: sums round,
    # so the order-free shortcut must not apply.
    rng = np.random.default_rng(300)
    n = 1500
    X = rng.integers(0, 16, size=(n, 6)).astype(np.float32)
    y = np.where(rng.random(n) < 0.4, rng.integers(1, 6, size=n), 0).astype(np.float64)
    w = np.where(y != 0, 1.0, rng.integers(2**44, 2**45, size=n).astype(np.float64))
    for bootstrap in (False, True):
        model, ref = _fit_pair(estimator, reference, X, y, w, n_estimators=3, bootstrap=bootstrap)
        _assert_same_trees(model, ref)


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_subnormal_split_scores_match(estimator, reference):
    # Every split score is subnormal: a relative-error screen would misjudge it.
    X = np.array([[2.0], [2.0], [0.0], [1.0], [2.0]], dtype=np.float32)
    y = np.array([1.0, -1.0, 2.0**-534, 1.375 * 2.0**-534, 1.8125 * 2.0**-532])
    w = np.array([
        float.fromhex("0x1.490992cc8e956p+0"),
        float.fromhex("0x1.490992cc8e956p+0"),
        float.fromhex("0x1.15669f56bd30bp-2"),
        float.fromhex("0x1.070fba5c71636p-3"),
        float.fromhex("0x1.8ca07b07aa47p-1"),
    ])
    for seed in range(4):
        model, ref = _fit_pair(estimator, reference, X, y, w, random_state=seed, bootstrap=False)
        _assert_same_trees(model, ref)


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_column_vector_target_warns_and_matches(estimator, reference):
    X, y, X_query = _continuous(seed=13, n=300)
    with pytest.warns(DataConversionWarning, match="column-vector y"):
        model = estimator(n_estimators=4, random_state=0).fit(X, y[:, None])
    ref = reference(n_estimators=4, random_state=0).fit(X, y)
    _assert_same_trees(model, ref)
    assert model.predict(X_query).shape == (len(X_query),)


@needs_fixed_missing
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"bootstrap": False, "max_features": "sqrt"},
        {"bootstrap": True, "min_samples_leaf": 4},
        {"min_weight_fraction_leaf": 0.03},
        {"bootstrap": True, "oob_score": True, "n_estimators": 25, "min_weight_fraction_leaf": 0.01},
    ],
)
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_missing_values_exact_parity(estimator, reference, params, weighted):
    X, y, X_query = _tied(seed=17)
    rng = np.random.default_rng(18)
    X = _with_missing(rng, X)
    X[:, 7] = np.where(rng.random(len(X)) < 0.5, np.nan, 2.0)  # constant when present
    X_query = _with_missing(rng, X_query)
    weights = rng.uniform(0.3, 2.0, size=len(X)) if weighted else None
    model, ref = _fit_pair(estimator, reference, X, y, sample_weight=weights, **params)
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, X_query)
    indicator, pointers = model.decision_path(X_query)
    expected_indicator, expected_pointers = ref.decision_path(X_query)
    np.testing.assert_array_equal(pointers, expected_pointers)
    assert (indicator != expected_indicator).nnz == 0
    if params.get("oob_score"):
        np.testing.assert_array_equal(model.oob_prediction_, ref.oob_prediction_)
        assert model.oob_score_ == ref.oob_score_


@needs_fixed_missing
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_missing_values_multi_output_and_queries_without_training_nans(estimator, reference):
    X, y, X_query = _continuous(seed=21)
    rng = np.random.default_rng(22)
    Y = np.column_stack([y, y**2])
    model, ref = _fit_pair(estimator, reference, _with_missing(rng, X), Y)
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, _with_missing(rng, X_query))
    # Trees trained on complete data send a missing query value to the larger child.
    model, ref = _fit_pair(estimator, reference, X, Y)
    assert all(member.tree_._missing_left is None for member in model.estimators_)
    _assert_same_queries(model, ref, _with_missing(rng, X_query))


def _plan_info(model, sparse=False):
    """Layout of the compiled CPU query plan."""
    return _forest._cpu_native.forest_plan_info(model._ensure_cpu_plan(sparse))


@pytest.mark.parametrize("outputs", [1, 2, 3])
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_lopsided_forests_answer_dense_queries_with_preorder_plans(estimator, reference, outputs):
    # Mostly-zero features give deep trees whose splits send nearly every row one way.
    rng = np.random.default_rng(111)
    X = (rng.standard_normal((900, 12)) * (rng.random((900, 12)) < 0.02)).astype(np.float32)
    Y = np.column_stack([X @ rng.standard_normal(12) + 0.01 * rng.standard_normal(900)] * 3)
    Y[:, 1] = np.abs(Y[:, 1])
    Y[:, 2] += X[:, 0]
    y = Y[:, 0] if outputs == 1 else Y[:, :outputs]
    params = {"n_estimators": 20, "bootstrap": True, "oob_score": True}
    model, ref = _fit_pair(estimator, reference, X, y, **params)
    assert _plan_info(model)["preorder"]
    _assert_same_trees(model, ref)
    np.testing.assert_array_equal(model.oob_prediction_, ref.oob_prediction_)
    query = rng.standard_normal((300, 12)) * (rng.random((300, 12)) < 0.05)
    for rows in (query, query.astype(np.float32), _with_missing(rng, query)):
        _assert_same_queries(model, ref, rows)


@pytest.mark.parametrize(
    "outputs, params",
    [
        (1, {"n_estimators": 4}),
        # A depth cap keeps these paths even, which rules out the preorder plan.
        (2, {"n_estimators": 12, "max_depth": 20}),
    ],
)
def test_large_forests_answer_many_rows(outputs, params):
    # More than 2 MB of 16-byte nodes and at least 512 query rows.
    rng = np.random.default_rng(113)
    X = rng.standard_normal((30_000, 5)).astype(np.float32)
    y = X[:, 0] * X[:, 1] + 0.3 * rng.standard_normal(len(X))
    if outputs == 2:
        y = np.column_stack([y, X[:, 2] - y])
    params = {"random_state": 7, **params}
    model = RandomForestRegressor(**params).fit(X, y)
    ref = SkRandomForestRegressor(n_jobs=-1, **params).fit(X, y)
    ref.set_params(n_jobs=1)  # scikit-learn adds the trees in order only with one job
    assert not _plan_info(model)["preorder"]
    assert sum(member.tree_.node_count for member in model.estimators_) * 16 > 2 * 1024 * 1024
    _assert_same_trees(model, ref)
    query = rng.standard_normal((700, 5))
    _assert_same_queries(model, ref, query)
    _assert_same_queries(model, ref, query[:100])


def test_infinite_features_are_rejected():
    X, y, _ = _continuous(n=200)
    X[3, 2] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        RandomForestRegressor(n_estimators=2).fit(X, y)


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
@pytest.mark.parametrize(
    "params", [{}, {"bootstrap": False, "max_features": "sqrt", "min_samples_leaf": 2}]
)
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_sparse_exact_parity(estimator, reference, params, fmt):
    rng = np.random.default_rng(31)
    dense = rng.standard_normal((600, 25)) * (rng.random((600, 25)) < 0.08)
    dense[:, 3] = np.round(dense[:, 3])  # ties among the nonzeros, including negatives
    X = sp.csr_matrix(dense.astype(np.float32)).asformat(fmt)
    y = dense[:, :6].sum(axis=1) + 0.1 * rng.standard_normal(600)
    weights = rng.uniform(0.4, 2.0, size=600)
    model, ref = _fit_pair(estimator, reference, X, y, sample_weight=weights, **params)
    _assert_same_trees(model, ref)
    query = sp.csr_matrix(rng.standard_normal((200, 25)) * (rng.random((200, 25)) < 0.1))
    _assert_same_queries(model, ref, query)
    np.testing.assert_array_equal(model.predict(query.toarray()), ref.predict(query))


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_sparse_multi_output_and_unmodified_input(estimator, reference):
    rng = np.random.default_rng(33)
    X = sp.random(400, 20, density=0.1, random_state=5, dtype=np.float32, format="csc")
    # Reverse every column's entries: a valid CSC matrix with unsorted row indices.
    for j in range(X.shape[1]):
        a, b = X.indptr[j], X.indptr[j + 1]
        X.indices[a:b] = X.indices[a:b][::-1].copy()
        X.data[a:b] = X.data[a:b][::-1].copy()
    X.has_sorted_indices = False
    Y = np.column_stack([np.asarray(X.sum(axis=1)).ravel(), rng.standard_normal(400)])
    before = X.copy()
    model = estimator(n_estimators=5, random_state=7).fit(X, Y)
    for name in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(getattr(X, name), getattr(before, name))
    ref = reference(n_estimators=5, random_state=7).fit(before, Y)
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, sp.csr_matrix(X))
    with pytest.raises(ValueError):
        estimator(n_estimators=2).fit(sp.csr_matrix(np.array([[np.nan, 1.0], [0.0, 2.0]])), [0.0, 1.0])


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_query_containers_and_dtypes(estimator, reference):
    pd = pytest.importorskip("pandas")
    X, y, X_query = _continuous(seed=41, n=400)
    columns = [f"f{i}" for i in range(X.shape[1])]
    model = estimator(n_estimators=5, random_state=1).fit(pd.DataFrame(X, columns=columns), y)
    ref = reference(n_estimators=5, random_state=1).fit(pd.DataFrame(X, columns=columns), y)
    np.testing.assert_array_equal(model.feature_names_in_, ref.feature_names_in_)
    expected = ref.predict(pd.DataFrame(X_query, columns=columns))
    for query in (
        pd.DataFrame(X_query, columns=columns),
        pd.DataFrame(X_query.astype(np.float32), columns=columns),
    ):
        np.testing.assert_array_equal(model.predict(query), ref.predict(query))

    model, ref = _fit_pair(estimator, reference, X, y)
    expected = ref.predict(X_query)
    for query in (
        X_query,
        np.asfortranarray(X_query),
        X_query[::-1][::-1],
        X_query.tolist(),
    ):
        np.testing.assert_array_equal(model.predict(query), expected)
    np.testing.assert_array_equal(
        model.predict(X_query.astype(np.float32)), ref.predict(X_query.astype(np.float32))
    )
    integers = np.round(X_query).astype(np.int64)
    np.testing.assert_array_equal(model.predict(integers), ref.predict(integers))
    with pytest.raises(ValueError):
        model.predict(X_query[:, :-1])


@pytest.mark.parametrize("multi_output", [False, True])
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_out_of_bag_predictions_and_scores(estimator, reference, multi_output):
    X, y, _ = _continuous(seed=51, n=500)
    if multi_output:
        y = np.column_stack([y, -2.0 * y + X[:, 5]])
    params = {"n_estimators": 30, "bootstrap": True, "oob_score": True}
    model, ref = _fit_pair(estimator, reference, X, y, **params)
    np.testing.assert_array_equal(model.oob_prediction_, ref.oob_prediction_)
    assert model.oob_score_ == ref.oob_score_
    assert not hasattr(model, "oob_decision_function_")

    model, ref = _fit_pair(estimator, reference, X, y, **{**params, "oob_score": mean_absolute_error})
    assert model.oob_score_ == ref.oob_score_


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_out_of_bag_with_weights_sparse_rows_and_few_trees(estimator, reference):
    rng = np.random.default_rng(53)
    X = sp.random(300, 12, density=0.3, random_state=2, dtype=np.float32, format="csr")
    y = np.asarray(X.sum(axis=1)).ravel() + 0.1 * rng.standard_normal(300)
    weights = rng.uniform(0.5, 2.0, size=300)
    params = {"n_estimators": 3, "bootstrap": True, "oob_score": True, "random_state": 5}
    with pytest.warns(UserWarning, match="Some inputs do not have OOB scores"):
        model = estimator(**params).fit(X, y, sample_weight=weights)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = reference(**params).fit(X, y, sample_weight=weights)
    np.testing.assert_array_equal(model.oob_prediction_, ref.oob_prediction_)
    assert model.oob_score_ == ref.oob_score_
    with pytest.raises(ValueError, match="Out of bag"):
        estimator(bootstrap=False, oob_score=True).fit(X, y)


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_warm_start_pickle_and_threads(estimator, reference):
    X, y, X_query = _tied(seed=61)
    model = estimator(n_estimators=4, random_state=3, warm_start=True, bootstrap=True).fit(X, y)
    first = [member.tree_ for member in model.estimators_]
    model.set_params(n_estimators=9).fit(X, y)
    assert [member.tree_ for member in model.estimators_[:4]] == first
    ref = reference(n_estimators=9, random_state=3, bootstrap=True).fit(X, y)
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, X_query)
    with pytest.warns(UserWarning, match="does not fit new trees"):
        model.fit(X, y)
    with pytest.raises(ValueError, match="same number of outputs"):
        model.set_params(n_estimators=11).fit(X, np.column_stack([y, y]))
    assert len(model.estimators_) == 9

    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X_query), model.predict(X_query))
    np.testing.assert_array_equal(
        restored.estimators_[2].predict(X_query), model.estimators_[2].predict(X_query)
    )
    one = estimator(n_estimators=9, random_state=3, bootstrap=True, n_jobs=1).fit(X, y)
    _assert_same_trees(one, ref)
    np.testing.assert_array_equal(one.predict(X_query), model.predict(X_query))


@pytest.mark.parametrize(
    "estimator, reference, tree",
    [
        pytest.param(RandomForestRegressor, SkRandomForestRegressor, SkDecisionTreeRegressor, id="forest"),
        pytest.param(ExtraTreesRegressor, SkExtraTreesRegressor, SkExtraTreeRegressor, id="extra"),
    ],
)
def test_members_are_trees_that_refit_like_scikit_learn(estimator, reference, tree):
    X, y, X_query = _tied(seed=71)
    rng = np.random.default_rng(72)
    # scikit-learn 1.7 mishandles missing values in trees; compare complete data there.
    rate = 0.12 if SKLEARN >= (1, 8) else 0.0
    X_missing, query_missing = _with_missing(rng, X, rate), _with_missing(rng, X_query, rate)
    Y = np.column_stack([y, np.abs(y)])
    weights = rng.uniform(0.3, 2.0, size=len(X))
    model, ref = _fit_pair(estimator, reference, X_missing, Y, sample_weight=weights)
    for member, other in zip(model.estimators_, ref.estimators_, strict=True):
        assert isinstance(member, tree) and is_regressor(member)
        np.testing.assert_array_equal(member.predict(query_missing), other.predict(query_missing))
        np.testing.assert_array_equal(member.apply(query_missing), other.apply(query_missing))
        assert (member.decision_path(query_missing) != other.decision_path(query_missing)).nnz == 0
        assert member.get_depth() == other.get_depth()
        assert member.get_n_leaves() == other.get_n_leaves()
        assert member.max_features_ == other.max_features_
        assert member.execution_backend_ == "cpu"

    params = {"random_state": 11, "max_features": 0.6, "min_samples_leaf": 2}
    member = clone(model.estimators_[0]).set_params(**params)
    member.fit(X_missing, Y, sample_weight=weights)
    other = tree(**params).fit(X_missing, Y, sample_weight=weights)
    for name in TREE_ARRAYS:
        np.testing.assert_array_equal(getattr(member.tree_, name), getattr(other.tree_, name))
    np.testing.assert_array_equal(member.predict(query_missing), other.predict(query_missing))
    path = member.cost_complexity_pruning_path(X_missing, Y, sample_weight=weights)
    expected = other.cost_complexity_pruning_path(X_missing, Y, sample_weight=weights)
    np.testing.assert_array_equal(path.ccp_alphas, expected.ccp_alphas)
    np.testing.assert_array_equal(path.impurities, expected.impurities)
    np.testing.assert_allclose(
        member.feature_importances_, other.feature_importances_, rtol=1e-12, atol=1e-15
    )
    restored = pickle.loads(pickle.dumps(member))
    np.testing.assert_array_equal(restored.predict(query_missing), member.predict(query_missing))


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_importances_samples_and_score(estimator, reference):
    X, y, X_query = _continuous(seed=81)
    rng = np.random.default_rng(82)
    weights = rng.uniform(0.3, 2.0, size=len(X))
    model, ref = _fit_pair(
        estimator, reference, X, y, sample_weight=weights, bootstrap=True, max_samples=0.7
    )
    np.testing.assert_allclose(
        model.feature_importances_, ref.feature_importances_, rtol=1e-12, atol=1e-15
    )
    for drawn, expected in zip(model.estimators_samples_, ref.estimators_samples_, strict=True):
        np.testing.assert_array_equal(drawn, expected)
    assert model.score(X, y) == ref.score(X, y)
    assert is_regressor(model) and not hasattr(model, "predict_proba")
    assert not hasattr(model, "classes_") and not hasattr(model.estimators_[0], "classes_")


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_partial_dependence_recursion_matches_scikit_learn(estimator, reference, monkeypatch):
    X, y, _ = _continuous(seed=91, n=500)
    weights = np.random.default_rng(92).uniform(0.5, 2.0, size=len(X))
    model, ref = _fit_pair(estimator, reference, X, y, sample_weight=weights, min_samples_leaf=2)
    # scikit-learn offers the recursion method for random forests and single trees only.
    if estimator is RandomForestRegressor:
        for features in ([0], [1, 3]):
            result = partial_dependence(model, X, features, grid_resolution=12, method="recursion")
            expected = partial_dependence(ref, X, features, grid_resolution=12, method="recursion")
            np.testing.assert_array_equal(result["average"], expected["average"])
    automatic = partial_dependence(model, X, [0], grid_resolution=12)
    np.testing.assert_array_equal(
        automatic["average"], partial_dependence(ref, X, [0], grid_resolution=12)["average"]
    )
    member = partial_dependence(model.estimators_[0], X, [2], grid_resolution=9)
    expected = partial_dependence(ref.estimators_[0], X, [2], grid_resolution=9)
    np.testing.assert_array_equal(member["average"], expected["average"])

    # The NumPy traversal visits the same nodes without the native extension.
    grid = np.ascontiguousarray(expected["grid_values"][0][:, None], dtype=np.float32)
    native = np.zeros(len(grid))
    model.estimators_[0].tree_.compute_partial_dependence(grid, np.array([2]), native)
    monkeypatch.setattr(_forest, "_cpu_native", None)
    portable = np.zeros(len(grid))
    model.estimators_[0].tree_.compute_partial_dependence(grid, np.array([2]), portable)
    np.testing.assert_allclose(portable, native, rtol=1e-13)


@pytest.mark.parametrize(
    "params, parameter",
    [
        ({"criterion": "absolute_error"}, "criterion"),
        ({"criterion": "poisson"}, "criterion"),
        ({"max_leaf_nodes": 8}, "max_leaf_nodes"),
        ({"monotonic_cst": [1, 0, 0, 0, 0, 0, 0, 0, 0]}, "monotonic_cst"),
    ],
)
@pytest.mark.parametrize("estimator", [RandomForestRegressor, ExtraTreesRegressor])
def test_unsupported_parameters_raise(estimator, params, parameter):
    X, y, _ = _continuous(n=120)
    with pytest.raises(UnsupportedParameterError) as raised:
        estimator(n_estimators=2, **params).fit(X, np.abs(y))
    assert raised.value.parameter == parameter


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_friedman_mse_follows_the_installed_scikit_learn(estimator, reference):
    X, y, _ = _continuous(seed=95, n=300)
    if SKLEARN >= (1, 9):
        # scikit-learn 1.9 maps the deprecated name to squared_error.
        with pytest.warns(FutureWarning, match="friedman_mse"):
            model = estimator(n_estimators=4, random_state=2, criterion="friedman_mse")
        assert model.criterion == "squared_error"
        model.fit(X, y)
        _assert_same_trees(model, reference(n_estimators=4, random_state=2).fit(X, y))
    else:
        with pytest.raises(UnsupportedParameterError):
            estimator(n_estimators=2, criterion="friedman_mse").fit(X, y)


@pytest.mark.parametrize("estimator", [RandomForestRegressor, ExtraTreesRegressor])
def test_explicit_gpu_is_refused_and_auto_trains_on_the_cpu(estimator):
    X, y, X_query = _continuous(n=200)
    with config_context(device="gpu"), pytest.raises(UnsupportedInputError, match="classification only"):
        estimator(n_estimators=2).fit(X, y)
    with config_context(device="auto"):
        model = estimator(n_estimators=3, random_state=0).fit(X, y)
        assert get_last_backend_event().backend == "cpu"
        model.predict(X_query)
        event = get_last_backend_event()
    assert event.backend == "cpu" and event.extra["solver"] == "cpu-forest-traversal"
    assert model.execution_backend_ == "cpu"


@pytest.mark.parametrize("estimator", [RandomForestRegressor, ExtraTreesRegressor])
def test_portable_queries_and_native_requirement(estimator, monkeypatch):
    X, y, X_query = _continuous(seed=97, n=300)
    Y = np.column_stack([y, y - X[:, 0]])
    for target in (y, Y):
        model = estimator(n_estimators=5, random_state=4).fit(X, target)
        expected, leaves = model.predict(X_query), model.apply(X_query)
        member_expected = model.estimators_[0].predict(X_query)
        with monkeypatch.context() as patch:
            # A model unpickled where the extension is missing still answers queries.
            patch.setattr(_forest, "_cpu_native", None)
            model._plan_cache.clear()
            np.testing.assert_array_equal(model.predict(X_query), expected)
            np.testing.assert_array_equal(model.apply(X_query), leaves)
            np.testing.assert_array_equal(model.estimators_[0].predict(X_query), member_expected)
    monkeypatch.setattr(_forest, "_cpu_native", None)
    with pytest.raises(UnsupportedInputError, match="native forest extension"):
        estimator(n_estimators=2).fit(X, y)


def test_invalid_inputs_follow_scikit_learn():
    X, y, _ = _continuous(n=150)
    with pytest.raises(ValueError):
        RandomForestRegressor(n_estimators=2).fit(X, np.where(np.arange(150) == 3, np.nan, y))
    with pytest.raises(ValueError):
        RandomForestRegressor(n_estimators=2).fit(X, np.array(["a"] * 150))
    with pytest.raises(ValueError, match="max_sample"):
        RandomForestRegressor(n_estimators=2, bootstrap=False, max_samples=0.5).fit(X, y)
    with pytest.raises(ValueError):
        RandomForestRegressor(n_estimators=2).fit(X, y, sample_weight=np.zeros(150))
    with pytest.raises(ValueError):
        ExtraTreesRegressor(n_estimators=2).fit(X, y[:-1])


def test_larger_fit_and_default_forests_match_on_diabetes():
    # Enough rows for the radix sort and for nodes on both sides of its size cutoffs.
    rng = np.random.default_rng(101)
    X = rng.standard_normal((20_000, 6)).astype(np.float32)
    X[:, 5] = np.round(X[:, 5] * 2)
    y = X[:, 0] + np.abs(X[:, 1]) + 0.5 * X[:, 5] + 0.2 * rng.standard_normal(len(X))
    for estimator, reference in ((RandomForestRegressor, SkRandomForestRegressor),
                                 (ExtraTreesRegressor, SkExtraTreesRegressor)):
        model, ref = _fit_pair(estimator, reference, X, y, n_estimators=3, min_samples_leaf=2)
        _assert_same_trees(model, ref)

    data = load_diabetes()
    for estimator, reference in ((RandomForestRegressor, SkRandomForestRegressor),
                                 (ExtraTreesRegressor, SkExtraTreesRegressor)):
        model = estimator(random_state=0).fit(data.data, data.target)
        ref = reference(random_state=0).fit(data.data, data.target)
        _assert_same_trees(model, ref)
        _assert_same_queries(model, ref, data.data)


@pytest.mark.parametrize("estimator, reference", PAIRS)
@pytest.mark.parametrize("bootstrap", [False, True], ids=["full", "boot"])
def test_exact_single_tree_parallel_and_mini_paths(estimator, reference, bootstrap):
    # Exercises speculative parallel exact subtrees, parallel init_lists (both size == n and
    # size < n), 4-wide NEON big/mini presort scans, bit-parallel ET, and zero-copy tied lists.
    rng = np.random.default_rng(109)
    X = rng.standard_normal((2048, 16)).astype(np.float32)
    X[10, 0] = X[20, 0]  # deliberate float32 ties across multiple columns
    X[30, 1] = X[40, 1]
    X[50, 2] = X[60, 2]
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3] + rng.standard_normal(len(X))
    model = estimator(n_estimators=1, bootstrap=bootstrap, random_state=7, n_jobs=-1).fit(X, y)
    ref = reference(n_estimators=1, bootstrap=bootstrap, random_state=7, n_jobs=1).fit(X, y)
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, X[:128])


@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_exact_speculation_fallback_and_edge_shapes(estimator, reference):
    # Speculation fallback (repeated targets + constant column), negative zero, and a second block of candidate draws.
    rng = np.random.default_rng(113)
    X = rng.standard_normal((1500, 16)).astype(np.float32)
    X[:, 4] = 0.0
    X[0::2, 5] = np.float32(-0.0)
    X[1::2, 5] = np.float32(0.0)
    y = np.round(X[:, 0] + X[:, 1], 1)
    y[:400] = 0.0
    model = estimator(n_estimators=1, bootstrap=False, random_state=5, n_jobs=-1).fit(X, y)
    ref = reference(n_estimators=1, bootstrap=False, random_state=5, n_jobs=1).fit(X, y)
    _assert_same_trees(model, ref)

    X_wide = rng.standard_normal((600, 28)).astype(np.float32)
    y_wide = X_wide[:, 0] - 0.5 * X_wide[:, 25] + 0.1 * rng.standard_normal(len(X_wide))
    model_w = estimator(n_estimators=4, random_state=3, n_jobs=-1).fit(X_wide, y_wide)
    ref_w = reference(n_estimators=4, random_state=3, n_jobs=1).fit(X_wide, y_wide)
    _assert_same_trees(model_w, ref_w)


@pytest.mark.parametrize("width", [24, 25, 32, 33, 48, 49, 64, 65])
def test_extra_trees_exact_candidate_blocks(width):
    # Large nodes pack 32 thresholds, and small nodes pack 24. The last
    # candidate in a block determines the sample order for the next block.
    rng = np.random.default_rng(458)
    X = rng.normal(size=(561, width)).astype(np.float32)
    y = rng.normal(size=len(X))
    model, ref = _fit_pair(ExtraTreesRegressor, SkExtraTreesRegressor, X, y, n_estimators=2)
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, rng.normal(size=(41, width)).astype(np.float32))


@pytest.mark.parametrize("mixed", [False, True])
def test_extra_trees_exact_wide_codes(mixed):
    # A single continuous column switches large nodes from byte codes to
    # packed float comparisons. Small descendants use the same packed tile.
    rng = np.random.default_rng(583)
    X = rng.integers(0, 16, size=(1301, 32)).astype(np.float32)
    if mixed:
        X[:, -1] = rng.normal(size=len(X))
    y = rng.normal(size=len(X))
    model, ref = _fit_pair(
        ExtraTreesRegressor, SkExtraTreesRegressor, X, y, n_estimators=2, max_depth=10
    )
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, X[::5])


@pytest.mark.parametrize("outputs", [1, 2, 3])
def test_extra_trees_exact_row_ids(outputs):
    # Zero weights leave gaps in the global row IDs. Constant columns and
    # a partial feature draw also decouple draw order from column number.
    rng = np.random.default_rng(88)
    width = 64 if outputs == 1 else 17
    X = rng.normal(size=(679, width)).astype(np.float32)
    X[:, ::11] = 0
    y = rng.normal(size=(len(X), outputs)).squeeze()
    weights = np.ones(len(X))
    weights[::5] = 0
    if outputs == 1:
        weights[1::5] = 2
    model, ref = _fit_pair(
        ExtraTreesRegressor,
        SkExtraTreesRegressor,
        X,
        y,
        weights,
        n_estimators=2,
        max_features=0.85,
        min_samples_leaf=2,
    )
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, X[::7])


@pytest.mark.parametrize("estimator, reference", PAIRS)
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("trees", [1, 4])
def test_exact_integer_targets_and_signed_zero(estimator, reference, bootstrap, trees):
    # Integer-valued targets can use the ordered splitter. A singleton
    # containing -0.0 must still add its weighted target to +0.0.
    rng = np.random.default_rng(105)
    X = rng.normal(size=(1301, 13)).astype(np.float32)
    y = rng.permutation(len(X)).astype(np.float64)
    y[::17] = -0.0
    model, ref = _fit_pair(estimator, reference, X, y, n_estimators=trees, bootstrap=bootstrap)
    _assert_same_trees(model, ref)
    for a, b in zip(model.estimators_, ref.estimators_, strict=True):
        np.testing.assert_array_equal(np.signbit(a.tree_.value), np.signbit(b.tree_.value))
    _assert_same_queries(model, ref, X[::5])


@needs_fixed_missing
def test_presorted_missing_prefix_and_tail():
    # Mix missing rows already in the tail with rows exchanged from the
    # prefix. Fractional weights make their summation order observable.
    rng = np.random.default_rng(861)
    X, y, q = _continuous(seed=861, n=1101, d=8)
    X[::9, 0::2] = np.nan
    X[-50:, 2:5] = np.nan
    X[1::3, 1::2] = np.nan
    w = rng.uniform(0.25, 1.5, len(X))
    model, ref = _fit_pair(
        RandomForestRegressor, SkRandomForestRegressor, X, y, w, n_estimators=2, bootstrap=False
    )
    _assert_same_trees(model, ref)
    _assert_same_queries(model, ref, _with_missing(rng, q))
