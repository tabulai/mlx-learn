"""Exact CART random forest parity and edge-case tests against scikit-learn."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import scipy.sparse as sp
import sklearn
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier
from sklearn.metrics import f1_score

from mlxlearn import config_context, get_last_backend_event
from mlxlearn.ensemble import RandomForestClassifier, _forest
from mlxlearn.exceptions import UnsupportedInputError, UnsupportedParameterError

SKLEARN = tuple(int(part) for part in sklearn.__version__.split(".")[:2])


def _assert_forest_matches_sklearn(model, ref, X_query, *, check_trees=True, atol=1e-12):
    np.testing.assert_array_equal(model.classes_, ref.classes_)
    assert model.n_classes_ == ref.n_classes_
    assert model.n_features_in_ == ref.n_features_in_
    assert len(model.estimators_) == len(ref.estimators_)

    if check_trees:
        for i, (e1, e2) in enumerate(zip(model.estimators_, ref.estimators_, strict=True)):
            t1, t2 = e1.tree_, e2.tree_
            assert t1.node_count == t2.node_count, f"tree {i} node_count mismatch"
            np.testing.assert_array_equal(t1.children_left, t2.children_left)
            np.testing.assert_array_equal(t1.children_right, t2.children_right)
            np.testing.assert_array_equal(t1.feature, t2.feature)
            np.testing.assert_allclose(t1.threshold, t2.threshold, atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(t1.n_node_samples, t2.n_node_samples)
            np.testing.assert_allclose(t1.weighted_n_node_samples, t2.weighted_n_node_samples, atol=1e-10)
            np.testing.assert_allclose(t1.value, t2.value, atol=atol)

    np.testing.assert_allclose(model.predict_proba(X_query), ref.predict_proba(X_query), atol=atol)
    np.testing.assert_array_equal(model.predict(X_query), ref.predict(X_query))
    np.testing.assert_array_equal(model.apply(X_query), ref.apply(X_query))
    np.testing.assert_allclose(model.feature_importances_, ref.feature_importances_, atol=atol)

    dp_m, ptr_m = model.decision_path(X_query)
    dp_r, ptr_r = ref.decision_path(X_query)
    np.testing.assert_array_equal(ptr_m, ptr_r)
    np.testing.assert_array_equal(dp_m.toarray(), dp_r.toarray())


@pytest.mark.parametrize(
    "params",
    [
        {"n_estimators": 25, "max_features": "sqrt"},
        {"n_estimators": 20, "max_features": "log2", "max_depth": 5},
        {"n_estimators": 15, "max_features": None, "min_samples_leaf": 3},
        {"n_estimators": 15, "max_features": 0.4, "min_samples_split": 10},
        {"n_estimators": 15, "max_features": 5, "min_samples_leaf": 0.05, "min_samples_split": 0.12},
        {"n_estimators": 15, "min_impurity_decrease": 0.02},
        {"n_estimators": 15, "min_weight_fraction_leaf": 0.05},
        {"n_estimators": 15, "ccp_alpha": 0.01},
        {"n_estimators": 15, "bootstrap": False, "max_depth": 6},
        {"n_estimators": 20, "max_samples": 0.6},
        {"n_estimators": 20, "max_samples": 120},
    ],
)
def test_breast_cancer_exact_parity_with_sklearn(params):
    X, y = load_breast_cancer(return_X_y=True)
    with config_context(device="cpu"):
        model = RandomForestClassifier(random_state=42, **params).fit(X, y)
    ref = SkRandomForestClassifier(random_state=42, **params).fit(X, y)
    _assert_forest_matches_sklearn(model, ref, X[::3])
    assert model.execution_backend_ == "cpu"


def test_multiclass_digits_exact_parity_with_sklearn():
    X, y = load_digits(return_X_y=True)
    with config_context(device="cpu"):
        model = RandomForestClassifier(n_estimators=30, max_depth=10, random_state=7).fit(X, y)
    ref = SkRandomForestClassifier(n_estimators=30, max_depth=10, random_state=7).fit(X, y)
    _assert_forest_matches_sklearn(model, ref, X[::5])


def test_large_continuous_and_mixed_feature_kinds_exact_parity():
    # Exercises Constant, Binary, ExactBinned, and QuantileBinned columns plus
    # tie-heavy columns and L1D small-node direct sorting.
    rng = np.random.default_rng(123)
    n = 4096
    X_cont = rng.normal(size=(n, 8)).astype(np.float32)
    X_exact = rng.integers(0, 12, size=(n, 3)).astype(np.float32)
    X_bin = rng.integers(0, 2, size=(n, 2)).astype(np.float32)
    X_const = np.full((n, 2), 3.5, dtype=np.float32)
    X_dup = X_cont[:, :1].copy()
    X = np.hstack([X_cont, X_exact, X_bin, X_const, X_dup])
    y = ((X_cont[:, 0] + 0.5 * X_cont[:, 1] - 0.3 * X_exact[:, 0] + 0.8 * X_bin[:, 0]) > 0.2).astype(
        np.int32
    )
    for bootstrap in (True, False):
        params = {"n_estimators": 20, "max_depth": 9, "bootstrap": bootstrap, "random_state": 11}
        with config_context(device="cpu"):
            model = RandomForestClassifier(**params).fit(X, y)
        ref = SkRandomForestClassifier(**params).fit(X, y)
        _assert_forest_matches_sklearn(model, ref, X[::11])


@pytest.mark.parametrize("n_classes", [2, 5, 20])
def test_multiclass_up_to_and_beyond_sixteen_classes(n_classes):
    X, y = make_classification(
        n_samples=600,
        n_features=14,
        n_informative=10,
        n_redundant=2,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=19 + n_classes,
    )
    with config_context(device="cpu"):
        model = RandomForestClassifier(n_estimators=15, max_depth=8, random_state=5).fit(X, y)
    ref = SkRandomForestClassifier(n_estimators=15, max_depth=8, random_state=5).fit(X, y)
    _assert_forest_matches_sklearn(model, ref, X[::4])


@pytest.mark.parametrize("bootstrap", [True, False])
@pytest.mark.parametrize(
    "class_weight",
    [None, "balanced", "balanced_subsample", {0: 1.5, 1: 0.5, 2: 2.0}],
)
def test_sample_weight_and_class_weight_exact_parity(bootstrap, class_weight):
    X, y = make_classification(
        n_samples=300,
        n_features=10,
        n_informative=6,
        n_classes=3,
        weights=[0.6, 0.25, 0.15],
        random_state=31,
    )
    rng = np.random.default_rng(77)
    sw = rng.uniform(0.2, 3.0, size=len(X))
    sw[:10] = 0.0
    params = {
        "n_estimators": 16,
        "max_depth": 6,
        "bootstrap": bootstrap,
        "class_weight": class_weight,
        "random_state": 9,
    }
    with config_context(device="cpu"):
        model = RandomForestClassifier(**params).fit(X, y, sample_weight=sw)
    ref = SkRandomForestClassifier(**params).fit(X, y, sample_weight=sw)
    # scikit-learn 1.9 draws bootstrap rows by sample_weight and fits each tree
    # on the integer draw counts; earlier releases fit on sample_weight * counts.
    if bootstrap and class_weight != "balanced_subsample" and SKLEARN >= (1, 9):
        # Integer bootstrap count weights match scikit-learn node-for-node.
        _assert_forest_matches_sklearn(model, ref, X[::5], atol=1e-11)
    else:
        # Non-integer float64 weights can have 1-ULP pure-node ties in sklearn;
        # verify exact root weighted counts, balanced root distributions, and
        # exact node-for-node match on dyadic (exact float64) weights.
        for e1, e2 in zip(model.estimators_, ref.estimators_, strict=True):
            assert e1.tree_.n_node_samples[0] == e2.tree_.n_node_samples[0]
            np.testing.assert_allclose(
                e1.tree_.weighted_n_node_samples[0], e2.tree_.weighted_n_node_samples[0], rtol=1e-12
            )
            np.testing.assert_allclose(e1.tree_.value[0], e2.tree_.value[0], atol=1e-12)
        if class_weight in (None, {0: 1.5, 1: 0.5, 2: 2.0}):
            sw_exact = rng.integers(0, 8, size=len(X)).astype(np.float64) * 0.25
            with config_context(device="cpu"):
                m_exact = RandomForestClassifier(**params).fit(X, y, sample_weight=sw_exact)
            r_exact = SkRandomForestClassifier(**params).fit(X, y, sample_weight=sw_exact)
            _assert_forest_matches_sklearn(m_exact, r_exact, X[::5], atol=1e-11)


def test_oob_score_bool_callable_and_warning():
    X, y = load_breast_cancer(return_X_y=True)
    with config_context(device="cpu"):
        model = RandomForestClassifier(n_estimators=40, oob_score=True, random_state=13).fit(X, y)
    ref = SkRandomForestClassifier(n_estimators=40, oob_score=True, random_state=13).fit(X, y)
    np.testing.assert_allclose(model.oob_decision_function_, ref.oob_decision_function_, atol=1e-12)
    np.testing.assert_allclose(model.oob_score_, ref.oob_score_, atol=1e-12)

    with config_context(device="cpu"):
        custom = RandomForestClassifier(n_estimators=40, oob_score=f1_score, random_state=13).fit(X, y)
    ref_custom = SkRandomForestClassifier(n_estimators=40, oob_score=f1_score, random_state=13).fit(X, y)
    np.testing.assert_allclose(custom.oob_score_, ref_custom.oob_score_, atol=1e-12)

    with pytest.warns(UserWarning, match="Some inputs do not have OOB scores"):
        RandomForestClassifier(n_estimators=2, oob_score=True, random_state=0).fit(X, y)


def test_warm_start_matches_single_shot_and_warns_on_noop():
    X, y = load_breast_cancer(return_X_y=True)
    with config_context(device="cpu"):
        full = RandomForestClassifier(n_estimators=30, max_depth=6, random_state=21).fit(X, y)
        warm = RandomForestClassifier(n_estimators=12, max_depth=6, warm_start=True, random_state=21)
        warm.fit(X, y)
        assert len(warm.estimators_) == 12
        warm.set_params(n_estimators=30)
        warm.fit(X, y)
    assert len(warm.estimators_) == 30
    _assert_forest_matches_sklearn(warm, full, X[::3])

    with pytest.warns(UserWarning, match="Warm-start fitting without increasing n_estimators"):
        warm.fit(X, y)

    warm.set_params(n_estimators=10)
    with pytest.raises(ValueError, match="must be larger or equal"):
        warm.fit(X, y)


def test_estimators_samples_matches_sklearn():
    X, y = load_breast_cancer(return_X_y=True)
    with config_context(device="cpu"):
        model = RandomForestClassifier(n_estimators=10, max_samples=0.7, random_state=17).fit(X, y)
    ref = SkRandomForestClassifier(n_estimators=10, max_samples=0.7, random_state=17).fit(X, y)
    for s1, s2 in zip(model.estimators_samples_, ref.estimators_samples_, strict=True):
        np.testing.assert_array_equal(s1, s2)


@pytest.mark.parametrize("kind", ["integer", "uniform", "dyadic"])
def test_weighted_bootstrap_follows_installed_sklearn(kind):
    """scikit-learn 1.9 draws bootstrap rows by sample_weight and fits each tree
    on the draw counts; 1.7 and 1.8 draw uniformly and fit on sample_weight *
    counts, sizing fractional ``max_samples`` by rounding the row count. Integer,
    uniform and dyadic weights keep every engine exact under both rules."""
    X, y = make_classification(n_samples=300, n_features=8, n_informative=5, n_classes=3, random_state=4)
    rng = np.random.default_rng(5)
    sw = {
        "integer": rng.integers(0, 5, size=len(X)).astype(np.float64),
        "uniform": np.full(len(X), 2.0),
        "dyadic": rng.integers(1, 12, size=len(X)) * 0.125,
    }[kind]
    # 0.505 * 300 rounds up to 152 bootstrap rows before 1.9.
    params = {"n_estimators": 12, "max_depth": 7, "max_samples": 0.505, "oob_score": True, "random_state": 21}
    X_sparse = sp.csr_matrix(np.where(np.abs(X) < 0.5, 0.0, X))
    for X_fit in (X, X_sparse):  # specialized engine and native OOB; general engine and Python OOB
        with config_context(device="cpu"):
            model = RandomForestClassifier(**params).fit(X_fit, y, sample_weight=sw)
        ref = SkRandomForestClassifier(**params).fit(X_fit, y, sample_weight=sw)
        assert model._n_samples_bootstrap == ref._n_samples_bootstrap
        for s1, s2 in zip(model.estimators_samples_, ref.estimators_samples_, strict=True):
            np.testing.assert_array_equal(s1, s2)
        _assert_forest_matches_sklearn(model, ref, X_fit[::4])
        np.testing.assert_allclose(model.oob_decision_function_, ref.oob_decision_function_, atol=1e-12)
        np.testing.assert_allclose(model.oob_score_, ref.oob_score_, atol=1e-12)


def test_integer_max_samples_above_n_follows_installed_sklearn():
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    params = {"n_estimators": 4, "max_samples": 80, "random_state": 0}
    if SKLEARN < (1, 9):
        # Before 1.9 an integer max_samples may not exceed the number of rows.
        with pytest.raises(ValueError, match="max_samples"):
            SkRandomForestClassifier(**params).fit(X, y)
        with pytest.raises(ValueError, match="max_samples"):
            RandomForestClassifier(**params).fit(X, y)
        return
    with config_context(device="cpu"):
        model = RandomForestClassifier(**params).fit(X, y)
    _assert_forest_matches_sklearn(model, SkRandomForestClassifier(**params).fit(X, y), X)


@pytest.mark.parametrize("dtype", [np.uint8, ">i8", np.float32, bool, "U12", object])
def test_label_dtypes_and_readonly_float64_queries(dtype):
    X = np.arange(80, dtype=np.float32).reshape(40, 2)
    if dtype is bool:
        y = np.array([False, True] * 20, dtype=bool)
    elif dtype in ("U12", object):
        y = np.array(["αlpha", "βeta"] * 20, dtype=dtype)
    else:
        y = np.array([3, 17] * 20, dtype=dtype)
    X.flags.writeable = False
    with config_context(device="cpu"):
        model = RandomForestClassifier(n_estimators=12, random_state=5).fit(X, y)
    ref = SkRandomForestClassifier(n_estimators=12, random_state=5).fit(X, y)
    q = X.astype(np.float64)
    q.flags.writeable = False
    pred = model.predict(q)
    assert pred.dtype == model.classes_.dtype
    np.testing.assert_array_equal(pred, ref.predict(q))
    np.testing.assert_allclose(model.predict_proba(q), ref.predict_proba(q), atol=1e-12)


def test_float64_to_float32_midpoint_and_overflow_boundary():
    left = float(2**24 + 2)
    right = float(2**24 + 4)
    midpoint = (left + right) / 2
    X = np.array([[left, 0.0], [left, 0.0], [right, 0.0], [right, 0.0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    with config_context(device="cpu"):
        model = RandomForestClassifier(n_estimators=5, bootstrap=False, max_features=None, random_state=0).fit(
            X, y
        )
    q = np.array([[np.nextafter(midpoint, left), 0.0], [midpoint, 0.0], [np.nextafter(midpoint, right), 0.0]])
    np.testing.assert_array_equal(model.predict(q), [0, 1, 1])

    q_bad = np.array([[1e300, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="large|infinit"):
        model.predict(q_bad)


def test_portable_fallback_without_native_extension(monkeypatch):
    X, y = load_breast_cancer(return_X_y=True)
    X_s, y_s = X[:120], y[:120]
    monkeypatch.setattr(_forest, "_cpu_native", None)
    with config_context(device="cpu"):
        model = RandomForestClassifier(n_estimators=8, max_depth=4, random_state=3).fit(X_s, y_s)
    assert get_last_backend_event().extra["solver"] == "numpy"
    ref = SkRandomForestClassifier(n_estimators=8, max_depth=4, random_state=3).fit(X_s, y_s)
    _assert_forest_matches_sklearn(model, ref, X_s[::4])

    with config_context(device="cpu"):
        model_oob = RandomForestClassifier(n_estimators=20, max_depth=4, oob_score=True, random_state=3).fit(
            X_s, y_s
        )
    ref_oob = SkRandomForestClassifier(n_estimators=20, max_depth=4, oob_score=True, random_state=3).fit(
        X_s, y_s
    )
    np.testing.assert_allclose(model_oob.oob_score_, ref_oob.oob_score_, atol=1e-12)

    # Dyadic weights stay exact under both scikit-learn bootstrap rules.
    sw = (np.arange(len(X_s)) % 3) * 0.5 + 0.5
    with config_context(device="cpu"):
        model_w = RandomForestClassifier(n_estimators=8, max_depth=4, random_state=3).fit(X_s, y_s, sample_weight=sw)
    ref_w = SkRandomForestClassifier(n_estimators=8, max_depth=4, random_state=3).fit(X_s, y_s, sample_weight=sw)
    _assert_forest_matches_sklearn(model_w, ref_w, X_s[::4])
    for s1, s2 in zip(model_w.estimators_samples_, ref_w.estimators_samples_, strict=True):
        np.testing.assert_array_equal(s1, s2)


def test_pickle_roundtrip_and_n_jobs_invariance():
    X, y = load_digits(return_X_y=True)
    with config_context(device="cpu"):
        m1 = RandomForestClassifier(n_estimators=20, max_depth=7, n_jobs=1, random_state=15).fit(X, y)
        m4 = RandomForestClassifier(n_estimators=20, max_depth=7, n_jobs=4, random_state=15).fit(X, y)
        m_all = RandomForestClassifier(n_estimators=20, max_depth=7, n_jobs=-1, random_state=15).fit(X, y)
    _assert_forest_matches_sklearn(m1, m4, X[::6])
    _assert_forest_matches_sklearn(m1, m_all, X[::6])

    restored = pickle.loads(pickle.dumps(m_all))
    assert restored._plan_cache.cpu is None
    np.testing.assert_allclose(restored.predict_proba(X[::6]), m_all.predict_proba(X[::6]))
    np.testing.assert_array_equal(restored.predict(X[::6]), m_all.predict(X[::6]))


def test_unsupported_parameters_and_inputs_raise():
    X = np.arange(40, dtype=np.float32).reshape(20, 2)
    y = np.arange(20) % 2
    with pytest.raises(UnsupportedParameterError):
        RandomForestClassifier(max_leaf_nodes=4).fit(X, y)
    with pytest.raises(UnsupportedParameterError):
        RandomForestClassifier(monotonic_cst=[1, 0]).fit(X, y)
    with pytest.raises(ValueError, match="bootstrap=False"):
        RandomForestClassifier(bootstrap=False, max_samples=0.5).fit(X, y)
    with pytest.raises(ValueError, match="Out of bag"):
        RandomForestClassifier(bootstrap=False, oob_score=True).fit(X, y)
    X_inf = X.copy()
    X_inf[3, 1] = np.inf
    for criterion in ("gini", "entropy"):
        with pytest.raises(ValueError, match="infinity"):
            RandomForestClassifier(n_estimators=5, criterion=criterion).fit(X_inf, y)
    X_sparse_nan = sp.csr_matrix(np.where(X > 30, np.nan, X))
    with pytest.raises(ValueError, match="NaN"):
        RandomForestClassifier(n_estimators=5).fit(X_sparse_nan, y)
    with config_context(device="gpu"):
        with pytest.raises(UnsupportedInputError, match="gini"):
            RandomForestClassifier(n_estimators=5, criterion="entropy").fit(X, y)


@pytest.mark.parametrize(
    ("n_classes", "min_samples_leaf", "subtol"),
    [
        (3, 1, False),
        (3, 4, False),
        (6, 2, True),
        (20, 1, False),
        (40, 1, False),
    ],
)
def test_exact_binned_sparse_csc_and_active_class_paths(n_classes, min_samples_leaf, subtol):
    """Verify exact CART parity across sparse CSC, active-class compression, and sub-tol ExactBinned."""
    rng = np.random.RandomState(101 + n_classes + min_samples_leaf)
    n, d = 600, 16
    X = np.zeros((n, d), dtype=np.float32)
    for j in range(d):
        density = 0.12 if j < d // 2 else 0.65
        nz = rng.rand(n) < density
        if subtol:
            vals = np.array([1.0, 1.0 + 5e-8, 2.0, 2.0 + 3e-8, 5.0], dtype=np.float32)
            X[nz, j] = rng.choice(vals, size=int(nz.sum()))
        else:
            X[nz, j] = rng.randint(1, 120, size=int(nz.sum()))
    y = rng.randint(0, n_classes, size=n)

    kw = {
        "n_estimators": 12,
        "max_depth": 8 if n_classes >= 20 else None,
        "min_samples_leaf": min_samples_leaf,
        "random_state": 17,
    }
    with config_context(device="cpu"):
        model = RandomForestClassifier(**kw).fit(X, y)
    ref = SkRandomForestClassifier(**kw).fit(X, y)
    _assert_forest_matches_sklearn(model, ref, X[:120])
