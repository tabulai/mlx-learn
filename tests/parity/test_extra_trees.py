"""Random threshold draws, partitions and inference against scikit-learn."""

import numpy as np
import pytest
import sklearn
from scipy import sparse
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier as SkExtraTrees
from sklearn.tree import ExtraTreeClassifier as SkExtraTree

from mlxlearn import config_context, get_last_backend_event, gpu_available
from mlxlearn.ensemble import ExtraTreesClassifier, _forest
from mlxlearn.exceptions import UnsupportedInputError

SKLEARN = tuple(map(int, sklearn.__version__.split(".")[:2]))


def _compare(X, y, query, sample_weight=None, **options):
    params = dict(n_estimators=9, random_state=27, **options)
    with config_context(device="cpu"):
        model = ExtraTreesClassifier(**params).fit(X, y, sample_weight=sample_weight)
    assert get_last_backend_event().extra["solver"] == "random-native"
    ref = SkExtraTrees(**params).fit(X, y, sample_weight=sample_weight)
    for member, other in zip(model.estimators_, ref.estimators_, strict=True):
        assert isinstance(member, SkExtraTree)
        a, b = member.tree_, other.tree_
        for name in (
            "children_left",
            "children_right",
            "feature",
            "threshold",
            "n_node_samples",
            "weighted_n_node_samples",
            "impurity",
            "value",
        ):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
        branches = b.children_left >= 0
        np.testing.assert_array_equal(
            a.missing_go_to_left[branches], b.missing_go_to_left[branches]
        )
    np.testing.assert_array_equal(model.apply(query), ref.apply(query))
    np.testing.assert_array_equal(model.predict(query), ref.predict(query))
    p, expected = model.predict_proba(query), ref.predict_proba(query)
    if ref.n_outputs_ == 1:
        np.testing.assert_allclose(p, expected, rtol=0, atol=1e-14)
    else:
        for a, b in zip(p, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-14)
    return model


@pytest.mark.parametrize("criterion", ["gini", "entropy", "log_loss"])
@pytest.mark.parametrize("weighted", [False, True])
def test_rejected_draws_constant_features_and_pruning(criterion, weighted):
    rng = np.random.default_rng(19)
    X = rng.normal(size=(320, 13)).astype("f")
    X[:, :4] = 0
    X[:, 4] = X[:, 5]
    X[:, 6] = rng.integers(0, 2, len(X))
    y = rng.integers(0, 4, len(X))
    weights = rng.uniform(0.3, 2, len(X)) if weighted else None
    _compare(
        X,
        y,
        X[::5],
        weights,
        criterion=criterion,
        max_features=0.6,
        min_samples_leaf=3,
        min_weight_fraction_leaf=0.01,
        min_impurity_decrease=0.0001,
        ccp_alpha=0.001,
        n_jobs=2,
    )


@pytest.mark.parametrize("bootstrap", [False, True])
def test_byte_bins_use_the_original_feature_range(bootstrap):
    rng = np.random.default_rng(11)
    # Gaps in pixel levels make a draw over bin indices a different split.
    X = rng.choice([0, 1, 7, 171, 254, 255], (384, 12)).astype(np.uint8)
    X[:, 0] = 255
    X[:, 1] = np.arange(len(X)) % 256
    y = rng.integers(0, 6, len(X))
    model = _compare(X, y, X[::3], max_features=25, bootstrap=bootstrap)
    assert model.estimators_[0].max_features_ == 25
    with config_context(device="cpu"):
        serial = clone(model).set_params(n_jobs=1).fit(X, y)
    np.testing.assert_array_equal(model.apply(X), serial.apply(X))


def test_near_constant_features_match_installed_splitter():
    X = np.array([[0], [1e-9]], dtype=np.float32)
    _compare(X, [0, 1], X)


@pytest.mark.parametrize("weighted", [False, True])
def test_sparse_negative_and_implicit_zero_partitions(weighted):
    rng = np.random.default_rng(90)
    X = rng.normal(size=(370, 15)).astype("f")
    X[rng.random(X.shape) < 0.75] = 0
    X[:, 1] = 0
    X[:, 4] = np.abs(X[:, 4])
    X[:, 6] = -np.abs(X[:, 6])
    y = np.column_stack([X[:, 4] > 0, rng.integers(0, 4, len(X))])
    weights = rng.uniform(0.1, 2.0, len(X)) if weighted else None
    model = _compare(
        sparse.csc_matrix(X),
        y,
        sparse.csr_matrix(X[::3]),
        weights,
        criterion="entropy",
        max_features=None,
        min_samples_split=6,
    )
    np.testing.assert_array_equal(model.apply(X), model.apply(sparse.csr_matrix(X)))


@pytest.mark.parametrize("weighted", [False, True])
def test_node_local_nan_draws_and_all_missing_columns(weighted):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 10)).astype("f")
    X[rng.random(X.shape) < 0.15] = np.nan
    X[:, 0] = np.nan
    X[::2, 1] = 3
    y = rng.integers(0, 3, len(X))
    weights = rng.uniform(0.1, 2.0, len(X)) if weighted else None
    if SKLEARN >= (1, 8):
        model = _compare(X, y, X, weights, max_features=None, max_depth=7)
    else:
        # Use the corrected 1.8 partition. In 1.7 the last sample could be
        # assigned to a different child during training than during prediction.
        model = ExtraTreesClassifier(n_estimators=9, random_state=27).fit(X, y, weights)
    for member in model.estimators_:
        path = member.decision_path(X)
        np.testing.assert_array_equal(
            np.asarray(path.sum(axis=0)).ravel(), member.tree_.n_node_samples
        )


def test_refit_cloned_member_draws_from_its_own_seed():
    rng = np.random.default_rng(15)
    X = rng.normal(size=(98, 4))
    y = np.where(X[:, 0] < 0, "west", "east")
    member = ExtraTreesClassifier(n_estimators=1, random_state=9).fit(X, y).estimators_[0]
    detached = clone(member).fit(X, y)
    ref = SkExtraTree(**member.get_params()).fit(X, y)
    np.testing.assert_array_equal(detached.tree_.threshold, ref.tree_.threshold)
    np.testing.assert_array_equal(detached.predict(X), ref.predict(X))
    np.testing.assert_allclose(
        member.cost_complexity_pruning_path(X, y).ccp_alphas,
        ref.cost_complexity_pruning_path(X, y).ccp_alphas,
        atol=1e-14,
    )


def test_explicit_gpu_training_is_rejected():
    with config_context(device="gpu"), pytest.raises(UnsupportedInputError, match="ExtraTrees"):
        ExtraTreesClassifier().fit([[1], [2]], [0, 1])


def test_training_and_inference_do_not_call_sklearn_estimators(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A stock estimator handled the fit or query")

    for cls in (SkExtraTrees, SkExtraTree):
        for method in ("fit", "predict", "predict_proba", "apply"):
            monkeypatch.setattr(cls, method, unexpected)
    X = np.arange(128, dtype=np.float32)[:, None]
    y = (X[:, 0] >= 64).astype(int)
    model = ExtraTreesClassifier(n_estimators=5, random_state=42).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
    np.testing.assert_array_equal(model.predict_proba(X)[:, 1], y)
    np.testing.assert_array_equal(model.apply(X)[:, 0], model.estimators_[0].apply(X))
    np.testing.assert_array_equal(clone(model.estimator_).fit(X, y).predict(X), y)


@pytest.mark.gpu
def test_auto_metal_traversal_of_random_thresholds(monkeypatch):
    metal = pytest.importorskip("mlxlearn._kernels._forest_metal")
    if not gpu_available():
        pytest.skip("Metal unavailable")
    rng = np.random.default_rng(6)
    X = rng.normal(size=(511, 12)).astype("f")
    y = rng.integers(0, 4, len(X))
    with config_context(device="auto"):
        model = ExtraTreesClassifier(n_estimators=11, max_depth=7, random_state=5).fit(X, y)
    ref = SkExtraTrees(**model.get_params()).fit(X, y)
    monkeypatch.setattr(_forest, "_metal_query_eligible", lambda *args: True)
    monkeypatch.setattr(metal, "ready", lambda: True)
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))
    assert get_last_backend_event().backend == "mlx"
    np.testing.assert_allclose(model.predict_proba(X), ref.predict_proba(X), rtol=0, atol=1e-12)
    assert get_last_backend_event().estimator == "ExtraTreesClassifier"
