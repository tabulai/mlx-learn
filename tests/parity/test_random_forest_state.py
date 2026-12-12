"""Regression tests for fitted forest state and the labels exposed by member trees."""

import numpy as np
import pytest
import sklearn
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from mlxlearn import config_context
from mlxlearn.ensemble import RandomForestClassifier

weighted_draws = pytest.mark.skipif(
    tuple(int(p) for p in sklearn.__version__.split(".")[:2]) < (1, 9),
    reason="scikit-learn before 1.9 draws bootstrap rows uniformly",
)


@pytest.fixture(autouse=True)
def _cpu():
    with config_context(device="cpu"):
        yield


@pytest.fixture
def data():
    X = np.random.default_rng(5).normal(size=(100, 5)).astype(np.float32)
    return X, np.where(X[:, 0] > 0, "east", "west")


@pytest.mark.parametrize("multi_output", [False, True])
def test_member_trees_predict_encoded_labels(data, multi_output):
    X, y = data
    if multi_output:
        y = np.column_stack([y, np.where(X[:, 1] > 0, "north", "south")])
    params = {"n_estimators": 5, "random_state": 1, "n_jobs": 1}
    model = RandomForestClassifier(**params).fit(X, y)
    ref = SkRandomForestClassifier(**params).fit(X, y)
    assert model.estimator_.get_params() == ref.estimator_.get_params()
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))
    for member, expected in zip(model.estimators_, ref.estimators_, strict=True):
        assert member.get_params() == expected.get_params()
        assert member.max_features_ == expected.max_features_
        np.testing.assert_array_equal(member.classes_, expected.classes_)
        np.testing.assert_array_equal(member.predict(X), expected.predict(X))
        assert member.predict(X[:1]).dtype == expected.predict(X[:1]).dtype


def test_oob_rejects_unequal_class_counts_before_traversal(data, monkeypatch):
    X, y = data
    targets = np.column_stack([y == "east", np.zeros(len(y), dtype=bool)])
    model = RandomForestClassifier(n_estimators=3, random_state=3, oob_score=True)

    def unexpected_query(*args, **kwargs):
        pytest.fail("Invalid OOB targets should be rejected before querying the forest")

    monkeypatch.setattr(model, "_predict_validated", unexpected_query)
    with pytest.raises(ValueError, match="same number of classes"):
        model.fit(X, targets)
    assert not hasattr(model, "estimators_")


@pytest.mark.parametrize("sparse_query", [False, True])
def test_multi_output_near_tie_uses_averaged_probabilities(sparse_query):
    # At row 54, the second output averages 7/12, 3/4 and 1/6 for class 1.
    # Multiplication by the reciprocal of 3 rounds it down to a tie.
    X = np.random.default_rng(22).integers(0, 4, (60, 3)).astype(np.float32)
    y = np.random.default_rng(32).integers(0, 2, (60, 2))
    params = {
        "n_estimators": 3,
        "random_state": 22,
        "n_jobs": 1,
        "min_samples_leaf": 3,
        "max_depth": 5,
    }
    model = RandomForestClassifier(**params).fit(X, y)
    ref = SkRandomForestClassifier(**params).fit(X, y)
    query = csr_matrix(X) if sparse_query else X
    np.testing.assert_array_equal(model.predict(query), ref.predict(query))
    np.testing.assert_array_equal(model.predict_proba(query)[1], ref.predict_proba(query)[1])


@weighted_draws
@pytest.mark.parametrize("scalar", [True, False], ids=["scalar-one", "float32-fraction"])
def test_explicit_sample_weights_match_bootstrap_draws_and_oob(data, scalar):
    # sklearn 1.9 switches to weighted draws even for scalar 1.0. With float32
    # weights, summing 40 copies of 0.7 in double precision loses one draw.
    X, y = data
    X, y = X[:40], y[:40]
    weight = 1.0 if scalar else np.full(len(X), 0.7, dtype=np.float32)
    params = {
        "n_estimators": 32,
        "random_state": 1,
        "n_jobs": 1,
        "max_samples": 1.0,
        "oob_score": True,
    }
    model = RandomForestClassifier(**params).fit(X, y, sample_weight=weight)
    ref = SkRandomForestClassifier(**params).fit(X, y, sample_weight=weight)
    np.testing.assert_array_equal(model.estimators_samples_, ref.estimators_samples_)
    np.testing.assert_allclose(model.oob_decision_function_, ref.oob_decision_function_, atol=1e-14)
    assert model.oob_score_ == ref.oob_score_


@weighted_draws
def test_float32_bootstrap_probabilities_are_normalized_before_promotion():
    # The first draw lies between the float32 and float64 cumulative probabilities.
    X, y = [[0], [1]], [0, 1]
    weight = np.array([2.4302366, 2.5697634], dtype=np.float32)
    model = RandomForestClassifier(n_estimators=1, random_state=0).fit(X, y, sample_weight=weight)
    ref = SkRandomForestClassifier(n_estimators=1, random_state=0).fit(X, y, sample_weight=weight)
    np.testing.assert_array_equal(model.estimators_samples_, ref.estimators_samples_)
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))


@weighted_draws
def test_bootstrap_draws_survive_caller_mutating_sample_weights(data):
    X, y = data
    weight = np.linspace(0.1, 1.1, len(X))
    model = RandomForestClassifier(n_estimators=5, random_state=1).fit(X, y, sample_weight=weight)
    draws = model.estimators_samples_
    weight.fill(1)
    np.testing.assert_array_equal(model.estimators_samples_, draws)


def test_cold_refit_discards_stale_oob_results(data):
    X, y = data
    model = RandomForestClassifier(n_estimators=32, random_state=1, oob_score=True).fit(X, y)
    assert model.oob_decision_function_.shape == (len(X), 2)
    model.set_params(oob_score=False).fit(X[:60], y[:60])
    assert not hasattr(model, "oob_decision_function_")
    assert not hasattr(model, "oob_score_")


def test_failed_warm_start_oob_scoring_keeps_previous_trees_and_scores(data):
    X, y = data
    Y = np.column_stack([y == "east", X[:, 1] > 0]).astype(int)
    model = RandomForestClassifier(
        n_estimators=32, random_state=1, warm_start=True, oob_score=True
    ).fit(X, Y)
    trees = tuple(model.estimators_)
    before = model.predict(X)
    oob = model.oob_decision_function_.copy()
    score = model.oob_score_

    def reject_score(y_true, y_pred):
        raise ValueError("custom scorer failed")

    model.set_params(n_estimators=36, oob_score=reject_score)
    with pytest.raises(ValueError, match="custom scorer failed"):
        model.fit(X, Y)
    assert tuple(model.estimators_) == trees
    np.testing.assert_array_equal(model.predict(X), before)
    np.testing.assert_array_equal(model.oob_decision_function_, oob)
    assert model.oob_score_ == score


def test_zero_jobs_is_invalid(data):
    X, y = data
    with pytest.raises(ValueError, match="n_jobs"):
        RandomForestClassifier(n_estimators=2, n_jobs=0).fit(X, y)


def test_single_output_rejects_list_of_class_weights(data):
    X, y = data
    with pytest.raises(ValueError):
        RandomForestClassifier(n_estimators=2, class_weight=[{"east": 1, "west": 2}]).fit(X, y)


@pytest.mark.parametrize("warm_start", [False, True])
def test_failed_first_fit_is_not_fitted(data, warm_start):
    X, y = data
    invalid = X.copy()
    invalid[0, 0] = np.inf
    model = RandomForestClassifier(n_estimators=3, random_state=1, warm_start=warm_start)
    with pytest.raises(ValueError, match="infinity"):
        model.fit(invalid, y)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)
    with pytest.raises(NotFittedError):
        model.predict(X)
    model.fit(X, y)
    check_is_fitted(model)


@pytest.mark.parametrize("change", ["features", "classes", "outputs", "fewer-trees"])
def test_incompatible_warm_start_preserves_previous_fit(data, change):
    X, y = data
    model = RandomForestClassifier(n_estimators=3, random_state=1, warm_start=True).fit(X, y)
    before = model.predict(X)
    X_new, y_new = X, y
    model.set_params(n_estimators=4)
    if change == "features":
        X_new = X[:, :2]
    elif change == "classes":
        # A no-op fit must not silently relabel the previous trees.
        model.set_params(n_estimators=3)
        y_new = np.where(y == "east", "north", "south")
    elif change == "outputs":
        y_new = np.column_stack([y, y])
    else:
        model.set_params(n_estimators=2)
        X_new = X[:, :2]
    with pytest.raises(ValueError):
        model.fit(X_new, y_new)
    assert len(model.estimators_) == 3
    assert model.n_features_in_ == X.shape[1]
    assert model.n_outputs_ == 1
    np.testing.assert_array_equal(model.classes_, np.unique(y))
    np.testing.assert_array_equal(model.predict(X), before)


@pytest.mark.parametrize(
    "change", ["max_samples", "rows", pytest.param("weights", marks=weighted_draws)]
)
def test_warm_start_cannot_rewrite_previous_bootstrap_draws(data, change):
    X, y = data
    model = RandomForestClassifier(n_estimators=3, random_state=1, warm_start=True).fit(X, y)
    draws = model.estimators_samples_
    model.set_params(n_estimators=4)
    weight = None
    if change == "max_samples":
        model.set_params(max_samples=0.5)
    elif change == "rows":
        X, y = X[:80], y[:80]
    else:
        weight = np.linspace(0.1, 1.1, len(X))
    with pytest.raises(ValueError):
        model.fit(X, y, sample_weight=weight)
    np.testing.assert_array_equal(model.estimators_samples_, draws)


@pytest.mark.parametrize("multi_output", [False, True])
def test_refit_cloned_member_uses_standalone_seed_and_labels(data, multi_output):
    from sklearn.base import clone
    from sklearn.tree import DecisionTreeClassifier

    X, y = data
    if multi_output:
        y = np.column_stack([y, np.where(X[:, 1] > 0, "north", "south")])
    model = RandomForestClassifier(
        n_estimators=1, random_state=12, max_features=2, criterion="entropy"
    ).fit(X, y)
    member = clone(model.estimators_[0])
    with pytest.raises(NotFittedError):
        member.predict(X)
    with pytest.raises(NotFittedError):
        member.predict_proba(X)
    member.set_params(class_weight="balanced")
    weights = np.linspace(0.3, 2, len(X))
    expected = DecisionTreeClassifier(**member.get_params()).fit(X, y, sample_weight=weights)
    assert member.fit(X, y, sample_weight=weights) is member
    np.testing.assert_array_equal(member.tree_.threshold, expected.tree_.threshold)
    np.testing.assert_array_equal(member.predict(X), expected.predict(X))
    np.testing.assert_array_equal(member.apply(csr_matrix(X)), expected.apply(csr_matrix(X)))
    np.testing.assert_allclose(
        member.cost_complexity_pruning_path(X, y).ccp_alphas,
        expected.cost_complexity_pruning_path(X, y).ccp_alphas,
        atol=1e-14,
    )
