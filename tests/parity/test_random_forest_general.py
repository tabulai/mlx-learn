"""Exact scikit-learn parity for entropy, missing values, sparse inputs and multi-output forests."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import sklearn
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.ensemble import ExtraTreesClassifier as SkExtraTreesClassifier
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier
from sklearn.exceptions import DataConversionWarning

from mlxlearn import config_context, get_last_backend_event
from mlxlearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from mlxlearn.exceptions import UnsupportedInputError

SKLEARN = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
# scikit-learn 1.7 treated a feature whose non-missing values were all equal as
# constant even when values were missing, and its final partition skipped one
# sample; 1.8 fixed both. The forest follows the fixed behavior. scikit-learn 1.8.0
# can still take a column with missing values for a complete one when several
# columns have them, so its trees can differ then; 1.9 does not.
needs_fixed_missing = pytest.mark.skipif(
    SKLEARN < (1, 8), reason="scikit-learn 1.7 mishandles missing values in trees"
)


def _assert_same_proba(a, b, atol=1e-12):
    if isinstance(b, list):
        assert isinstance(a, list) and len(a) == len(b)
        for pa, pb in zip(a, b, strict=True):
            np.testing.assert_allclose(pa, pb, atol=atol)
    else:
        np.testing.assert_allclose(a, b, atol=atol)


def _assert_forest_matches_sklearn(model, ref, X_query, *, atol=1e-12):
    assert model.n_outputs_ == ref.n_outputs_
    if ref.n_outputs_ == 1:
        np.testing.assert_array_equal(model.classes_, ref.classes_)
    else:
        for a, b in zip(model.classes_, ref.classes_, strict=True):
            np.testing.assert_array_equal(a, b)
        assert list(model.n_classes_) == list(ref.n_classes_)
    assert len(model.estimators_) == len(ref.estimators_)
    for i, (e1, e2) in enumerate(zip(model.estimators_, ref.estimators_, strict=True)):
        t1, t2 = e1.tree_, e2.tree_
        assert t1.node_count == t2.node_count, f"tree {i} node_count mismatch"
        np.testing.assert_array_equal(t1.children_left, t2.children_left)
        np.testing.assert_array_equal(t1.children_right, t2.children_right)
        np.testing.assert_array_equal(t1.feature, t2.feature)
        np.testing.assert_array_equal(t1.threshold, t2.threshold)
        np.testing.assert_array_equal(t1.impurity, t2.impurity)
        np.testing.assert_array_equal(t1.n_node_samples, t2.n_node_samples)
        np.testing.assert_allclose(t1.weighted_n_node_samples, t2.weighted_n_node_samples, atol=1e-10)
        np.testing.assert_allclose(t1.value, t2.value, atol=atol)
        branch = t2.children_left != -1
        np.testing.assert_array_equal(t1.missing_go_to_left[branch], t2.missing_go_to_left[branch])

    _assert_same_proba(model.predict_proba(X_query), ref.predict_proba(X_query), atol)
    np.testing.assert_array_equal(model.predict(X_query), ref.predict(X_query))
    np.testing.assert_array_equal(model.apply(X_query), ref.apply(X_query))
    np.testing.assert_allclose(model.feature_importances_, ref.feature_importances_, atol=1e-10)
    dense_query = not sp.issparse(X_query)
    # scikit-learn 1.7's decision_path ignored where missing values go.
    if SKLEARN >= (1, 8) or not (dense_query and np.isnan(np.asarray(X_query, dtype=float)).any()):
        dp_m, ptr_m = model.decision_path(X_query)
        dp_r, ptr_r = ref.decision_path(X_query)
        np.testing.assert_array_equal(ptr_m, ptr_r)
        assert (dp_m != dp_r).nnz == 0
    if hasattr(ref, "oob_score_"):
        np.testing.assert_allclose(model.oob_score_, ref.oob_score_, atol=1e-12)
        np.testing.assert_allclose(model.oob_decision_function_, ref.oob_decision_function_, atol=1e-12)

    # Member trees answer queries the way sklearn's do.
    m0, r0 = model.estimators_[0], ref.estimators_[0]
    np.testing.assert_array_equal(m0.apply(X_query), r0.apply(X_query))
    _assert_same_proba(m0.predict_proba(X_query), r0.predict_proba(X_query), 1e-12)


def _fit_pair(X, y, sample_weight=None, **params):
    with config_context(device="cpu"):
        model = RandomForestClassifier(**params).fit(X, y, sample_weight=sample_weight)
    ref = SkRandomForestClassifier(**params).fit(X, y, sample_weight=sample_weight)
    return model, ref


def _mixed_data(seed=42, n=900):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 10)).astype(np.float32)
    X[:, 3] = rng.integers(0, 5, n)  # few distinct values: histogram path
    X[:, 4] = rng.integers(0, 2, n)
    X[:, 7] = np.round(X[:, 7], 1)
    y = ((X[:, 0] + 0.4 * X[:, 3] - X[:, 4] + rng.normal(scale=0.5, size=n)) > 0.5).astype(int)
    y += X[:, 1] > 1
    Y = np.column_stack([y, (X[:, 2] > 0).astype(int), rng.integers(0, 4, n)])
    return rng, X, y, Y


def _with_missing(rng, X, rate=0.15):
    X = X.copy()
    X[rng.random(X.shape) < rate] = np.nan
    # A mostly-missing column produces splits that send only missing values right.
    X[:, -1] = np.nan
    X[:5, -1] = 1.0
    return X


PARAMS = [
    {},
    {"max_features": None, "max_depth": 6},
    {"min_samples_leaf": 5, "max_features": 0.5},
    {"min_samples_split": 12, "min_impurity_decrease": 0.01},
    {"min_weight_fraction_leaf": 0.03},
    {"bootstrap": False, "max_depth": 7},
    {"max_samples": 0.5, "oob_score": True},
    {"ccp_alpha": 0.005},
]


def test_perfect_split_keeps_float32_constant_features_in_order():
    # In sklearn >= 1.8 a perfect split in the left child still has to mark
    # column 2 constant there. Its permutation determines the tie on the right.
    group = np.repeat([0, 1], 4)
    bit = np.arange(8) % 2
    near = np.where(group, 2 + bit, 1 + np.finfo(np.float32).eps * bit)
    X = np.column_stack([group, bit, near, bit]).astype(np.float32)
    y = 2 * group + bit
    model, ref = _fit_pair(
        X, y, n_estimators=1, bootstrap=False, max_features=None, random_state=19
    )
    _assert_forest_matches_sklearn(model, ref, X)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("sparse", [False, True])
def test_float32_split_tolerance_matches_sklearn(criterion, sparse):
    # sklearn 1.7 accepts the first gap. Later versions merge the two
    # near-zero values and treat that child as constant.
    X = np.repeat(np.array([0, 1e-30, 1], dtype=np.float32), 64)[:, None]
    y = np.repeat([0, 1, 1], 64)
    if sparse:
        X = sp.csc_matrix(X)
    model, ref = _fit_pair(
        X, y, n_estimators=1, bootstrap=False, criterion=criterion, random_state=1
    )
    _assert_forest_matches_sklearn(model, ref, X)


def test_binning_accepts_finite_features_outside_int32_range():
    X = np.repeat(np.array([-1e30, 0, 1e30], dtype=np.float32), 32)[:, None]
    y = np.repeat(np.arange(3), 32)
    model, ref = _fit_pair(X, y, n_estimators=1, bootstrap=False, random_state=19)
    _assert_forest_matches_sklearn(model, ref, X)


@pytest.mark.parametrize("criterion", ["entropy", "log_loss"])
@pytest.mark.parametrize("params", PARAMS)
def test_entropy_exact_parity(criterion, params):
    _, X, y, _ = _mixed_data()
    model, ref = _fit_pair(X, y, n_estimators=12, random_state=11, criterion=criterion, **params)
    assert get_last_backend_event().extra["solver"] == "exact-native"
    _assert_forest_matches_sklearn(model, ref, X[::7])


def test_ccp_alpha_boundary_matches_sklearn():
    # Tree 8 has a weakest link whose effective alpha is 0.005 before rounding;
    # computing risks as weighted_n * impurity / total, as scikit-learn does,
    # rounds it just above ccp_alpha and keeps the branch.
    _, X, y, _ = _mixed_data()
    model, ref = _fit_pair(X, y, n_estimators=12, random_state=11, ccp_alpha=0.005)
    _assert_forest_matches_sklearn(model, ref, X[::7])


@needs_fixed_missing
@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("params", PARAMS)
def test_missing_values_exact_parity(criterion, params):
    rng, X, y, _ = _mixed_data()
    X = _with_missing(rng, X)
    model, ref = _fit_pair(X, y, n_estimators=12, random_state=11, criterion=criterion, **params)
    _assert_forest_matches_sklearn(model, ref, X[::7])


@needs_fixed_missing
def test_missing_only_split_uses_infinite_threshold():
    rng, X, y, _ = _mixed_data()
    X = _with_missing(rng, X)
    model, ref = _fit_pair(X, y, n_estimators=20, random_state=3, criterion="entropy", max_features=None)
    thresholds = np.concatenate([e.tree_.threshold for e in model.estimators_])
    assert np.isinf(thresholds).any()
    _assert_forest_matches_sklearn(model, ref, X)


@needs_fixed_missing
def test_datasets_exact_parity_with_missing_values():
    for loader, n_estimators in ((load_breast_cancer, 15), (load_digits, 10)):
        X, y = loader(return_X_y=True)
        rng = np.random.default_rng(0)
        X = X.astype(np.float32)
        X[rng.random(X.shape) < 0.1] = np.nan
        for criterion in ("gini", "entropy"):
            model, ref = _fit_pair(X, y, n_estimators=n_estimators, random_state=5, criterion=criterion)
            _assert_forest_matches_sklearn(model, ref, X[::9])


# Fractional weights round, so scikit-learn's class sums depend on the order its
# samples array visits rows, and near-tied splits (common at small nodes) are
# decided by that rounding. Dense fits keep scikit-learn's sample order.
FRACTIONAL_WEIGHTS = ["balanced_subsample", "class_weight_dict", "class_weight_balanced", "sample_weight"]


def _fractional_case(kind, n):
    if kind == "balanced_subsample":
        return {"class_weight": "balanced_subsample"}, None
    if kind == "class_weight_dict":
        return {"bootstrap": False, "class_weight": {0: 1.0, 1: 2.3, 2: 0.7}}, None
    if kind == "class_weight_balanced":
        return {"bootstrap": False, "class_weight": "balanced"}, None
    sample_weight = np.random.default_rng(5).uniform(0.1, 3.0, n)
    sample_weight[:20] = 0.0
    return {"bootstrap": False}, sample_weight


def _assert_same_trees_bitwise(model, ref):
    for i, (e1, e2) in enumerate(zip(model.estimators_, ref.estimators_, strict=True)):
        t1, t2 = e1.tree_, e2.tree_
        assert t1.node_count == t2.node_count, f"tree {i} node_count mismatch"
        np.testing.assert_array_equal(t1.feature, t2.feature)
        assert t1.threshold.tobytes() == t2.threshold.tobytes(), f"tree {i} thresholds differ"
        assert t1.impurity.tobytes() == t2.impurity.tobytes(), f"tree {i} impurities differ"
        np.testing.assert_array_equal(t1.weighted_n_node_samples, t2.weighted_n_node_samples)
        np.testing.assert_array_equal(t1.value, t2.value)


@pytest.mark.parametrize("missing", [False, pytest.param(True, marks=needs_fixed_missing)])
@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("kind", FRACTIONAL_WEIGHTS)
@pytest.mark.parametrize(
    "params",
    [
        {"max_features": 3},
        {"max_features": None, "min_samples_leaf": 4, "max_depth": 9},
        {"min_weight_fraction_leaf": 0.01, "min_impurity_decrease": 0.001},
    ],
)
def test_fractional_weights_exact_parity(params, kind, criterion, missing):
    rng, X, y, _ = _mixed_data()
    if missing:
        X = _with_missing(rng, X)
    weight_params, sample_weight = _fractional_case(kind, len(X))
    model, ref = _fit_pair(
        X, y, sample_weight, n_estimators=10, random_state=3, criterion=criterion, **weight_params, **params
    )
    assert get_last_backend_event().extra["solver"] == "exact-native"
    _assert_same_trees_bitwise(model, ref)
    _assert_forest_matches_sklearn(model, ref, X[::7])


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("weight", [0.1, 3.0, 3.5])
def test_uniform_weights_preserve_node_arithmetic(criterion, weight):
    X = np.random.default_rng(0).normal(size=(200, 4)).astype(np.float32)
    y = np.arange(len(X)) % 2
    model, ref = _fit_pair(
        X, y, np.full(len(y), weight), n_estimators=3, random_state=0, n_jobs=1,
        criterion=criterion, bootstrap=False,
    )
    _assert_same_trees_bitwise(model, ref)
    np.testing.assert_array_equal(model.predict_proba(X), ref.predict_proba(X))


@pytest.mark.parametrize(
    "estimator, reference",
    [(RandomForestClassifier, SkRandomForestClassifier), (ExtraTreesClassifier, SkExtraTreesClassifier)],
)
@pytest.mark.parametrize("bootstrap", [False, True])
def test_min_weight_fraction_uses_numpy_sum(estimator, reference, bootstrap):
    # Linear summation admits a forbidden split for twelve 0.1 weights and
    # rejects a valid split for the balanced draw. Both are one ulp from half.
    y = (np.arange(12) >= 6).astype(int)
    X = y[:, None].astype(np.float32)
    weights = None if bootstrap else np.full(len(y), 0.1)
    params = {
        "n_estimators": 1,
        "bootstrap": bootstrap,
        "class_weight": "balanced_subsample" if bootstrap else None,
        "min_weight_fraction_leaf": 0.5,
        "random_state": 21,
    }
    with config_context(device="cpu"):
        model = estimator(**params).fit(X, y, sample_weight=weights)
    ref = reference(**params).fit(X, y, sample_weight=weights)
    _assert_same_trees_bitwise(model, ref)
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))


def test_min_weight_fraction_matches_numpy_reduction_buffer():
    # Ten active weights lie in the first NumPy buffer and two in the next.
    # NumPy < 2.3 sums the two buffers separately and gets a smaller total.
    rows = [491, 2242, 2543, 2919, 3103, 3440, 3616, 4820, 7179, 7579, 8193, 8196]
    X = np.zeros((8200, 1), dtype=np.float32)
    X[rows[6:], 0] = 1
    y = X[:, 0].astype(int)
    weights = np.zeros(len(y))
    weights[rows] = 0.1
    options = {"n_estimators": 1, "bootstrap": False, "min_weight_fraction_leaf": 0.5, "random_state": 21}
    with config_context(device="cpu"):
        model = RandomForestClassifier(**options).fit(X, y, sample_weight=weights)
    ref = SkRandomForestClassifier(**options).fit(X, y, sample_weight=weights)
    _assert_same_trees_bitwise(model, ref)


def test_workspaces_reused_across_integer_and_fractional_trees():
    # With this seed the first tree draws 100 rows per class. The next tree's
    # unequal counts require a separate sorting buffer in the same workspace.
    X = np.random.default_rng(0).normal(size=(200, 4)).astype(np.float32)
    y = np.arange(len(X)) % 2
    model, ref = _fit_pair(
        X, y, n_estimators=2, n_jobs=1, random_state=0, class_weight="balanced_subsample"
    )
    _assert_same_trees_bitwise(model, ref)
    np.testing.assert_array_equal(model.predict_proba(X), ref.predict_proba(X))


@pytest.mark.parametrize("class_weight", [None, "balanced_subsample"])
@pytest.mark.parametrize("multi_output", [False, True])
def test_float32_bootstrap_weight_products(class_weight, multi_output):
    # Before 1.9 the bootstrap and class factors are applied in place,
    # rounding each product back to float32 before fitting the tree.
    rng = np.random.default_rng(1)
    X = rng.normal(size=(128, 5)).astype(np.float32)
    y = rng.integers(0, 3, len(X))
    if multi_output:
        y = np.column_stack([y, rng.integers(0, 2, len(X))])
    model, ref = _fit_pair(
        X, y, np.full(len(X), 0.7, dtype=np.float32),
        n_estimators=4, random_state=1, n_jobs=1, class_weight=class_weight,
    )
    _assert_same_trees_bitwise(model, ref)
    _assert_forest_matches_sklearn(model, ref, X)


def test_sparse_indptr_range_checked_before_reading_entries():
    X = sp.eye(4, format="csc", dtype=np.float32)
    y = np.arange(4) % 2
    with config_context(device="cpu"):
        model = RandomForestClassifier(n_estimators=2, random_state=42).fit(X, y)
        query = X.tocsr()
        for matrix in (X, query):
            # A cached canonical flag doesn't guarantee the offsets are valid.
            assert matrix.has_canonical_format
            matrix.indptr[1] = matrix.nnz + 1
        with pytest.raises(ValueError, match="CSC"):
            RandomForestClassifier(n_estimators=1).fit(X, y)
        with pytest.raises(ValueError, match="CSR"):
            model.predict(query)


@needs_fixed_missing
@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_fractional_weights_continuous_ties_and_signed_zeros(criterion):
    # Nodes whose values are all distinct sort by radix; any tie, including
    # -0.0 against 0.0, needs scikit-learn's introsort to order the samples.
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 6)).astype(np.float32)
    y = ((X[:, 0] + X[:, 1] * X[:, 2]) > 0.3).astype(int) + (X[:, 3] > 1.2)
    X[rng.random(len(X)) < 0.01, 0] = X[0, 0]
    X[rng.random(len(X)) < 0.05, 1] = 0.0
    X[rng.random(len(X)) < 0.05, 1] = -0.0
    X[:, 2] = np.where(rng.random(len(X)) < 0.5, -0.0, 0.0) + (rng.random(len(X)) < 0.3)
    sample_weight = rng.uniform(0.2, 2.0, len(X))
    for X_case in (X, _with_missing(rng, X, rate=0.05)):
        for params, weights in (({"class_weight": "balanced_subsample"}, None), ({"bootstrap": False}, sample_weight)):
            model, ref = _fit_pair(X_case, y, weights, n_estimators=6, random_state=6, criterion=criterion, **params)
            _assert_same_trees_bitwise(model, ref)
            _assert_forest_matches_sklearn(model, ref, X_case[::11])


@needs_fixed_missing
@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_fractional_weights_multi_output_exact_parity(criterion):
    rng, X, _, Y = _mixed_data()
    X = _with_missing(rng, X)
    for params in ({"class_weight": "balanced_subsample"}, {"bootstrap": False, "class_weight": "balanced"}):
        model, ref = _fit_pair(X, Y, n_estimators=8, random_state=8, criterion=criterion, **params)
        _assert_same_trees_bitwise(model, ref)
        _assert_forest_matches_sklearn(model, ref, X[::5])


@needs_fixed_missing
@pytest.mark.parametrize("params", [{}, {"bootstrap": False, "min_samples_leaf": 3, "max_features": None}])
def test_faithful_order_matches_integer_weight_fits(monkeypatch, params):
    # Integer weights sum exactly in any order; the faithful-order mode must
    # still grow scikit-learn's trees when forced on for them.
    from mlxlearn.ensemble import _forest

    monkeypatch.setattr(_forest, "_FAITHFUL_ORDER", 1)
    rng, X, y, Y = _mixed_data()
    X_nan = _with_missing(rng, X)
    for X_case, y_case, criterion in ((X, y, "entropy"), (X_nan, y, "gini"), (X_nan, y, "entropy"), (X, Y, "gini")):
        model, ref = _fit_pair(X_case, y_case, n_estimators=6, random_state=2, criterion=criterion, **params)
        _assert_same_trees_bitwise(model, ref)
        _assert_forest_matches_sklearn(model, ref, X_case[::7])


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("params", [{}, {"max_features": None, "min_samples_leaf": 3}, {"bootstrap": False}])
def test_sparse_exact_parity(fmt, criterion, params):
    rng, X, y, _ = _mixed_data()
    X[rng.random(X.shape) < 0.7] = 0.0
    X[:, 5] = -np.abs(X[:, 5])  # negative values on both sides of the zero block
    X_sparse = getattr(sp, f"{fmt}_matrix")(X)
    model, ref = _fit_pair(X_sparse, y, n_estimators=10, random_state=4, criterion=criterion, **params)
    _assert_forest_matches_sklearn(model, ref, sp.csr_matrix(X[::5]))
    # Sparse and dense queries agree.
    np.testing.assert_allclose(model.predict_proba(X[::5]), model.predict_proba(sp.csr_matrix(X[::5])))


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("multi_output", [False, True])
def test_sparse_fractional_weights_preserve_sample_order(criterion, multi_output):
    rng, X, y, Y = _mixed_data(n=600)
    X[rng.random(X.shape) < 0.65] = 0
    X[:, 6] = -np.abs(X[:, 6])
    X[:, 9] = 0
    sparse = sp.csc_matrix(X)
    for params, weights in (
        ({"bootstrap": False}, rng.uniform(0.1, 1.9, len(X))),
        ({"class_weight": "balanced_subsample"}, None),
    ):
        model, ref = _fit_pair(
            sparse, Y if multi_output else y, weights, n_estimators=6,
            criterion=criterion, random_state=3, **params,
        )
        _assert_same_trees_bitwise(model, ref)
        _assert_forest_matches_sklearn(model, ref, sparse.tocsr()[::7])


def test_sparse_inputs_are_not_modified_and_reject_missing_values():
    rng, X, y, _ = _mixed_data()
    X[rng.random(X.shape) < 0.6] = 0.0
    X_csr = sp.csr_matrix(X)
    X_csr.indptr = X_csr.indptr.astype(np.int32)
    before = (X_csr.indptr.dtype, X_csr.indices.dtype, X_csr.data.copy())
    with config_context(device="cpu"):
        model = RandomForestClassifier(n_estimators=4, random_state=0).fit(X_csr, y)
    model.predict(X_csr)
    assert (X_csr.indptr.dtype, X_csr.indices.dtype) == before[:2]
    np.testing.assert_array_equal(X_csr.data, before[2])

    X_nan = X_csr.copy()
    X_nan.data[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        RandomForestClassifier(n_estimators=4).fit(X_nan, y)
    with pytest.raises(ValueError, match="NaN"):
        model.predict(X_nan)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"max_depth": 6, "max_features": None},
        {"bootstrap": False, "min_samples_leaf": 4},
        {"class_weight": "balanced"},
        {"class_weight": [{0: 1.0, 1: 2.0, 2: 0.5}, {0: 3.0, 1: 1.0}, {0: 1.0, 1: 1.0, 2: 2.0, 3: 1.0}]},
    ],
)
def test_multi_output_exact_parity(criterion, params):
    rng, X, _, Y = _mixed_data()
    model, ref = _fit_pair(X, Y, n_estimators=10, random_state=6, criterion=criterion, **params)
    _assert_forest_matches_sklearn(model, ref, X[::5])
    if SKLEARN < (1, 8):
        return
    X_nan = _with_missing(rng, X)
    model, ref = _fit_pair(X_nan, Y, n_estimators=10, random_state=6, criterion=criterion, **params)
    _assert_forest_matches_sklearn(model, ref, X_nan[::5])
    log_m, log_r = model.predict_log_proba(X_nan[:20]), ref.predict_log_proba(X_nan[:20])
    for a, b in zip(log_m, log_r, strict=True):
        np.testing.assert_allclose(a, b)


def test_multi_output_string_labels_members_and_oob():
    rng, X, y, _ = _mixed_data()
    labels = np.array(["lo", "mid", "hi"])[y]
    Y = np.column_stack([labels, np.where(X[:, 2] > 0, "a", "b")])
    model, ref = _fit_pair(X, Y, n_estimators=8, random_state=2)
    _assert_forest_matches_sklearn(model, ref, X[::4])
    member = model.estimators_[0]
    proba = member.predict_proba(X[:5])
    assert isinstance(proba, list) and [p.shape[1] for p in proba] == [3, 2]
    assert member.predict(X[:5]).shape == (5, 2)

    # Out-of-bag estimates work for multilabel targets and are refused, as in
    # sklearn, for multiclass-multioutput targets.
    Y_labels = np.column_stack([(X[:, 2] > 0), (X[:, 0] > 0.3)]).astype(int)
    model, ref = _fit_pair(X, Y_labels, n_estimators=12, random_state=8, oob_score=True)
    _assert_forest_matches_sklearn(model, ref, X[::4])
    with pytest.raises(ValueError, match="multiclass-multioutput"):
        with config_context(device="cpu"):
            RandomForestClassifier(n_estimators=4, oob_score=True).fit(X, Y)


def test_sparse_multi_output_and_column_vector_target():
    rng, X, y, Y = _mixed_data()
    X[rng.random(X.shape) < 0.6] = 0.0
    model, ref = _fit_pair(sp.csc_matrix(X), Y, n_estimators=8, random_state=1, criterion="entropy")
    _assert_forest_matches_sklearn(model, ref, sp.csr_matrix(X[::6]))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with config_context(device="cpu"):
            model = RandomForestClassifier(n_estimators=4, criterion="entropy").fit(X, y[:, None])
    assert any(issubclass(w.category, DataConversionWarning) for w in caught)
    assert model.n_outputs_ == 1 and model.classes_.ndim == 1


def test_gini_forest_answers_missing_and_sparse_queries():
    # Trees grown by the specialized Gini engines on finite data send missing
    # values to the child that held more training samples, like sklearn.
    rng, X, y, _ = _mixed_data()
    model, ref = _fit_pair(X, y, n_estimators=10, random_state=9)
    assert get_last_backend_event().extra["solver"] != "exact-native"
    X_nan = _with_missing(rng, X)
    _assert_forest_matches_sklearn(model, ref, X_nan[::3])
    X_sparse = X.copy()
    X_sparse[rng.random(X.shape) < 0.5] = 0.0
    _assert_forest_matches_sklearn(model, ref, sp.csr_matrix(X_sparse[::3]))
    with pytest.raises(ValueError, match="infinity"):
        model.predict(np.where(np.isnan(X_nan), np.inf, X_nan))


@needs_fixed_missing
def test_gini_with_missing_values_falls_back_from_specialized_engine():
    rng, X, y, _ = _mixed_data()
    X = _with_missing(rng, X, rate=0.02)
    for device in ("cpu", "auto"):
        with config_context(device=device):
            model = RandomForestClassifier(n_estimators=8, random_state=12).fit(X, y)
        assert get_last_backend_event().extra["solver"] == "exact-native"
        ref = SkRandomForestClassifier(n_estimators=8, random_state=12).fit(X, y)
        _assert_forest_matches_sklearn(model, ref, X[::5])


@needs_fixed_missing
def test_warm_start_pickle_and_threads_for_general_forests():
    rng, X, _, Y = _mixed_data()
    X = _with_missing(rng, X)
    params = {"n_estimators": 5, "random_state": 3, "criterion": "entropy", "warm_start": True}
    with config_context(device="cpu"):
        model = RandomForestClassifier(**params).fit(X, Y)
        model.set_params(n_estimators=11).fit(X, Y)
    ref = SkRandomForestClassifier(**params).fit(X, Y)
    ref.set_params(n_estimators=11).fit(X, Y)
    _assert_forest_matches_sklearn(model, ref, X[::5])

    restored = pickle.loads(pickle.dumps(model))
    assert restored._plan_cache.cpu is None
    _assert_same_proba(restored.predict_proba(X), model.predict_proba(X), 0)
    np.testing.assert_array_equal(restored.estimators_[0].apply(X), model.estimators_[0].apply(X))

    with config_context(device="cpu"):
        one = RandomForestClassifier(n_estimators=8, random_state=1, criterion="log_loss", n_jobs=1).fit(X, Y)
        many = RandomForestClassifier(n_estimators=8, random_state=1, criterion="log_loss", n_jobs=-1).fit(X, Y)
    _assert_same_proba(one.predict_proba(X), many.predict_proba(X), 0)


def test_explicit_gpu_refuses_general_fits():
    rng, X, y, Y = _mixed_data()
    cases = [
        ({"criterion": "entropy"}, X, y),
        ({}, sp.csr_matrix(X), y),
        ({}, X, Y),
        ({}, _with_missing(rng, X), y),
    ]
    for params, X_case, y_case in cases:
        with config_context(device="gpu"):
            with pytest.raises(UnsupportedInputError):
                RandomForestClassifier(n_estimators=4, **params).fit(X_case, y_case)


@needs_fixed_missing
def test_auto_metal_queries_skip_forests_with_missing_value_splits(monkeypatch):
    from mlxlearn.ensemble import _forest

    rng, X, y, _ = _mixed_data()
    X = _with_missing(rng, X)
    with config_context(device="auto"):
        model = RandomForestClassifier(n_estimators=10, random_state=4, criterion="entropy").fit(X, y)
    ref = SkRandomForestClassifier(n_estimators=10, random_state=4, criterion="entropy").fit(X, y)
    # Force the Metal crossover: the forest must still answer on CPU.
    monkeypatch.setattr(_forest, "_metal_query_eligible", lambda *args: True)
    X_query = np.nan_to_num(X[::3], nan=0.25)
    np.testing.assert_allclose(model.predict_proba(X_query), ref.predict_proba(X_query), atol=1e-12)
    assert get_last_backend_event().backend == "cpu"


def _counts_data(seed=0, n=1500, d=200, density=0.02):
    """Bag-of-words-like counts: deep, lopsided trees whose paths mostly take the zero side."""
    rng = np.random.default_rng(seed)
    X = sp.random(n, d, density=density, format="csr", random_state=seed + 1, dtype=np.float32)
    X.data = np.ceil(X.data * 5).astype(np.float32)
    score = X @ rng.normal(size=d) + rng.normal(0, 0.5, n)
    return rng, X, np.digitize(score, np.quantile(score, [0.33, 0.66]))


def _plan_info(model, sparse=False):
    from mlxlearn.ensemble import _forest

    return _forest._cpu_native.forest_plan_info(model._ensure_cpu_plan(sparse))


@pytest.mark.parametrize("sign", [1, -1])  # -1: the zero side, the hot child, is the right child
@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_deep_forests_answer_dense_queries_with_preorder_plans(sign, criterion):
    rng, X, y = _counts_data()
    X = sign * X
    model, ref = _fit_pair(X, y, n_estimators=8, random_state=2, criterion=criterion, oob_score=True)
    info = _plan_info(model)
    assert info["preorder"] and info["path_depth"] > 32, info
    dense = X.toarray()[::4]
    _assert_forest_matches_sklearn(model, ref, dense)
    _assert_forest_matches_sklearn(model, ref, dense.astype(np.float64))
    dense[rng.random(dense.shape) < 0.05] = np.nan
    _assert_forest_matches_sklearn(model, ref, dense)
    # Multi-output forests use the same plans.
    Y = np.column_stack([y, rng.integers(0, 2, len(y))])
    model, ref = _fit_pair(X, Y, n_estimators=4, random_state=3, criterion=criterion)
    assert _plan_info(model)["preorder"]
    _assert_forest_matches_sklearn(model, ref, X.toarray()[::4])


def test_dense_fits_of_deep_forests_use_preorder_plans_for_oob_and_queries():
    rng, X, y = _counts_data(seed=3)
    dense = X.toarray()
    y = (y > 0).astype(int)
    model, ref = _fit_pair(dense, y, n_estimators=8, random_state=6, oob_score=True)
    assert get_last_backend_event().extra["solver"] != "exact-native"
    assert _plan_info(model)["preorder"]
    _assert_forest_matches_sklearn(model, ref, dense[::3])


def test_moderate_depth_forests_do_not_use_preorder_plans():
    _, X, y, _ = _mixed_data()
    with config_context(device="cpu"):
        model = RandomForestClassifier(n_estimators=5, random_state=0, criterion="entropy").fit(X, y)
    info = _plan_info(model)
    assert not info["preorder"] and info["path_depth"] < 14, info
    assert _plan_info(model, sparse=True)["preorder"]


def test_auto_metal_queries_skip_very_deep_forests(monkeypatch):
    from mlxlearn.ensemble import _forest

    _, X, y = _counts_data(seed=5, n=3000, d=400, density=0.01)
    with config_context(device="auto"):
        model = RandomForestClassifier(n_estimators=6, random_state=1).fit(X, y)
    ref = SkRandomForestClassifier(n_estimators=6, random_state=1).fit(X, y)
    stats = _forest._cpu_native.forest_path_stats([e.tree_._packed for e in model.estimators_], 1)
    assert stats["path_depth"] >= _forest._METAL_MAX_PATH_DEPTH, stats
    # Force the Metal crossover with a ready Metal module that must not be used.
    class ReadyMetal:
        @staticmethod
        def ready():
            return True

    def no_metal(*args, **kwargs):
        raise AssertionError("query routed to Metal")

    monkeypatch.setattr(_forest, "_metal_query_eligible", lambda *args: True)
    monkeypatch.setattr(_forest, "_metal_module", lambda required: ReadyMetal)
    monkeypatch.setattr(RandomForestClassifier, "_query_metal", no_metal)
    dense = X.toarray()
    np.testing.assert_allclose(model.predict_proba(dense), ref.predict_proba(dense), atol=1e-12)
    assert get_last_backend_event().backend == "cpu"
    # With enough rows Metal wins again.
    deepest = max(e.tree_.max_depth for e in model.estimators_)
    assert model._plan_cache.metal_rows == 8_000 + 32 * deepest
    model._plan_cache.metal_rows = len(dense)
    with pytest.raises(AssertionError, match="Metal"):
        model.predict_proba(dense)
    # A moderately deep forest still goes to Metal.
    _, X, y, _ = _mixed_data()
    with config_context(device="auto"):
        model = RandomForestClassifier(n_estimators=4, random_state=1, criterion="entropy").fit(X, y)
    with pytest.raises(AssertionError, match="Metal"):
        model.predict_proba(X)


def test_threads_never_see_a_half_made_routing_decision(monkeypatch):
    from mlxlearn.ensemble import _forest

    X = np.arange(3000, dtype=np.float32)[:, None]
    model = RandomForestClassifier(n_estimators=4, random_state=0).fit(X, np.arange(3000) % 2)
    monkeypatch.setattr(_forest, "_METAL_MAX_PATH_DEPTH", 1)
    native, meanwhile = _forest._cpu_native, []

    class Native:
        def __getattr__(self, name):
            return getattr(native, name)

        def forest_path_stats(self, *args):
            if not meanwhile:  # another thread asks while this one computes
                meanwhile.append(None)
                meanwhile[0] = model._cpu_queries_faster(100)
            return native.forest_path_stats(*args)

    monkeypatch.setattr(_forest, "_cpu_native", Native())
    assert model._cpu_queries_faster(100)
    assert meanwhile == [True]
