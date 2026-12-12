"""Public estimator contract and fitted state of ExtraTreesClassifier."""

import pickle

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone, is_classifier
from sklearn.ensemble import ExtraTreesClassifier as SkExtraTreesClassifier
from sklearn.exceptions import NotFittedError
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted

from mlxlearn import config_context, get_last_backend_event
from mlxlearn.ensemble import ExtraTreesClassifier
from mlxlearn.exceptions import UnsupportedParameterError


@pytest.fixture(autouse=True)
def _cpu():
    with config_context(device="cpu"):
        yield


@pytest.fixture
def data():
    X = np.random.default_rng(13).normal(size=(128, 6)).astype(np.float32)
    y = np.where(X[:, 0] + X[:, 1] > 0, "east", "west")
    return X, y


def test_defaults_tags_and_clone(data):
    X, y = data
    model = ExtraTreesClassifier()
    assert model.get_params() == SkExtraTreesClassifier().get_params()
    assert model.bootstrap is False
    assert is_classifier(model)
    tags = get_tags(model)
    assert tags.input_tags.sparse and tags.input_tags.allow_nan
    assert tags.target_tags.multi_output and tags.classifier_tags.multi_label
    with pytest.raises(NotFittedError):
        model.predict(X)

    model.set_params(n_estimators=4, max_depth=3, random_state=7)
    assert model.fit(X, y) is model
    event = get_last_backend_event()
    assert (event.estimator, event.operation, event.backend) == (
        "ExtraTreesClassifier",
        "fit",
        "cpu",
    )
    assert model.execution_backend_ == "cpu"
    model.predict_proba(X)
    fresh = clone(model)
    assert type(fresh) is ExtraTreesClassifier
    assert fresh.get_params() == model.get_params()
    with pytest.raises(NotFittedError):
        check_is_fitted(fresh)
    np.testing.assert_array_equal(fresh.fit(X, y).apply(X), model.apply(X))


def test_random_splits_and_full_sample_members(data):
    X, y = data
    params = {"n_estimators": 5, "max_depth": 4, "max_features": 0.5, "random_state": 7}
    model = ExtraTreesClassifier(**params).fit(X, y)
    ref = SkExtraTreesClassifier(**params).fit(X, y)
    assert model.estimator_.get_params() == ref.estimator_.get_params()
    np.testing.assert_array_equal(model.classes_, ref.classes_)
    for member, expected, rows in zip(
        model.estimators_, ref.estimators_, model.estimators_samples_, strict=True
    ):
        np.testing.assert_array_equal(rows, np.arange(len(X)))
        assert member.splitter == "random"
        assert member.get_params() == expected.get_params()
        assert member.max_features_ == expected.max_features_
        np.testing.assert_array_equal(member.classes_, expected.classes_)
        np.testing.assert_array_equal(member.tree_.feature, expected.tree_.feature)
        np.testing.assert_array_equal(member.tree_.threshold, expected.tree_.threshold)
        np.testing.assert_array_equal(member.predict(X), expected.predict(X))
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))
    np.testing.assert_allclose(model.predict_proba(X), ref.predict_proba(X), atol=1e-14)
    np.testing.assert_allclose(model.feature_importances_, ref.feature_importances_, atol=1e-14)
    paths, offsets = model.decision_path(X)
    expected_paths, expected_offsets = ref.decision_path(X)
    np.testing.assert_array_equal(offsets, expected_offsets)
    assert (paths != expected_paths).nnz == 0


@pytest.mark.parametrize("class_weight", [None, "balanced_subsample", {"east": 1.5, "west": 0.5}])
def test_weighted_bootstrap_and_oob_follow_installed_sklearn(data, class_weight):
    X, y = data
    weights = np.linspace(0.6, 1.4, len(y), dtype=np.float32)
    params = {
        "n_estimators": 40,
        "max_depth": 4,
        "bootstrap": True,
        "max_samples": 0.625,
        "oob_score": True,
        "class_weight": class_weight,
        "random_state": 13,
        "n_jobs": 1,
    }
    model = ExtraTreesClassifier(**params).fit(X, y, sample_weight=weights)
    ref = SkExtraTreesClassifier(**params).fit(X, y, sample_weight=weights)
    draws = ref.estimators_samples_
    weights.fill(1)
    np.testing.assert_array_equal(model.estimators_samples_, draws)
    np.testing.assert_array_equal(model.apply(X), ref.apply(X))
    np.testing.assert_allclose(model.oob_decision_function_, ref.oob_decision_function_, atol=1e-14)
    assert model.oob_score_ == ref.oob_score_

    model.set_params(bootstrap=False, max_samples=None, oob_score=False).fit(X, y)
    assert not hasattr(model, "oob_score_")
    assert not hasattr(model, "oob_decision_function_")
    np.testing.assert_array_equal(model.estimators_samples_[0], np.arange(len(X)))


def test_warm_growth_reuses_members_and_rebuilds_cached_queries(data):
    X, y = data
    model = ExtraTreesClassifier(n_estimators=3, warm_start=True, random_state=12).fit(X, y)
    original = tuple(model.estimators_)
    model.predict_proba(X)
    model.set_params(n_estimators=9, n_jobs=2).fit(X, y)
    assert tuple(model.estimators_[:3]) == original
    ref = SkExtraTreesClassifier(n_estimators=9, random_state=12).fit(X, y)
    np.testing.assert_array_equal(model.apply(X), ref.apply(X))
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))
    with pytest.warns(UserWarning, match="without increasing n_estimators"):
        model.fit(X, y)
    with pytest.raises(ValueError, match="warm_start"):
        model.set_params(n_estimators=10).fit(X, np.where(y == "east", "a", "b"))
    assert len(model.estimators_) == 9
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))


def test_pickle_after_dense_and_sparse_queries_and_cold_refit(data):
    X, y = data
    Y = np.column_stack([y, np.where(X[:, 3] > 0, "north", "south")])
    params = {"n_estimators": 7, "random_state": 4, "max_depth": 5}
    model = ExtraTreesClassifier(**params).fit(X, Y)
    ref = SkExtraTreesClassifier(**params).fit(X, Y)
    sparse = csr_matrix(X[::3])
    model.predict(X)
    model.predict_proba(sparse)
    model.estimators_[0].apply(sparse)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), ref.predict(X))
    np.testing.assert_array_equal(restored.apply(sparse), ref.apply(sparse))
    np.testing.assert_array_equal(restored.estimators_[0].predict(X), ref.estimators_[0].predict(X))
    for actual, expected in zip(
        restored.predict_proba(sparse), ref.predict_proba(sparse), strict=True
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-14)

    restored.fit(X[:, :3], y)
    assert restored.n_outputs_ == 1 and restored.n_features_in_ == 3
    ref.fit(X[:, :3], y)
    np.testing.assert_array_equal(restored.apply(X[:, :3]), ref.apply(X[:, :3]))


@pytest.mark.parametrize(
    "params",
    [{"max_samples": 0.5}, {"oob_score": True}, {"n_estimators": 0}, {"n_jobs": 0}],
)
def test_invalid_fit_leaves_estimator_unfitted(data, params):
    X, y = data
    model = ExtraTreesClassifier(**params)
    with pytest.raises(ValueError):
        model.fit(X, y)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)


def test_unsupported_parameter_names_the_correct_estimator(data):
    X, y = data
    with pytest.raises(UnsupportedParameterError, match="ExtraTreesClassifier") as exc:
        ExtraTreesClassifier(max_leaf_nodes=3).fit(X, y)
    assert exc.value.parameter == "max_leaf_nodes"


def test_warm_start_without_growth_reuses_oob_and_query_plans(data):
    X, y = data
    scores = []

    def score(y_true, y_pred):
        scores.append(np.mean(y_true.ravel() == y_pred))
        return scores[-1]

    model = ExtraTreesClassifier(
        n_estimators=32, warm_start=True, random_state=4, bootstrap=True, oob_score=score
    ).fit(X, y)
    before = model.predict(X)
    plan = model._plan_cache.cpu
    with pytest.warns(UserWarning, match="without increasing n_estimators"):
        model.fit(X, y)
    assert scores == [model.oob_score_]
    assert model._plan_cache.cpu is plan
    np.testing.assert_array_equal(model.predict(X), before)
    model.set_params(n_estimators=33).fit(X, y)
    assert len(scores) == 2
    assert model.oob_score_ == scores[-1]


def test_sparse_query_rejects_overflow_when_duplicates_are_summed(data):
    X, y = data
    model = ExtraTreesClassifier(n_estimators=1, random_state=2).fit(X, y)
    values = np.full(2, np.finfo(np.float32).max, dtype=np.float32)
    query = csr_matrix((values, [1, 1], [0, 2]), shape=(1, X.shape[1]))
    with pytest.raises(ValueError, match="infinity"):
        model.predict(query)
    assert query.nnz == 2
    assert np.isfinite(query.data).all()
