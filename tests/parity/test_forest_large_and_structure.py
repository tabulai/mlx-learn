"""Large-node splits, tied Metal cuts, and whole-tree operations against scikit-learn."""

from __future__ import annotations

import subprocess
import sys
import warnings
from functools import partial

import numpy as np
import pytest
import sklearn
from sklearn import ensemble as sk_ensemble
from sklearn import tree as sk_tree
from sklearn.base import clone

from mlxlearn import config_context, ensemble, gpu_available, tree
from mlxlearn.ensemble import RandomForestClassifier, _forest
from mlxlearn.tree import _structure

FORESTS = [
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "RandomForestRegressor",
    "ExtraTreesRegressor",
]


def require_metal():
    pytest.importorskip("mlxlearn._kernels._forest_metal")
    if not gpu_available():
        pytest.skip("Metal device unavailable")


def assert_same_tree(model, ref):
    for name in ("children_left", "children_right", "feature", "threshold", "impurity", "value"):
        np.testing.assert_array_equal(getattr(model.tree_, name), getattr(ref.tree_, name), name)


def assert_same_trees(model, ref):
    for a, b in zip(model.estimators_, ref.estimators_, strict=True):
        assert_same_tree(a, b)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("seed", [1, 5, 6, 13, 14, 17])
def test_refinement_keeps_every_surviving_bin(device, seed):
    # With pure noise more than 128 of the 256 quantile bins survive the screen.
    if device == "gpu":
        require_metal()
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((100_000, 1)).astype(np.float32)
    y = rng.integers(0, 2, len(X))
    params = {
        "n_estimators": 1,
        "bootstrap": False,
        "max_depth": 1,
        "max_features": None,
        "random_state": 0,
    }
    ref = sk_ensemble.RandomForestClassifier(**params).fit(X, y)
    with config_context(device=device):
        assert_same_trees(RandomForestClassifier(**params).fit(X, y), ref)


def test_large_sparse_node_without_zeros():
    # The scan read the value before the first one. From 2 MiB of values on, that
    # address is unmapped and the process died, so fit in a separate process.
    code = """
import numpy as np
from scipy.sparse import csr_matrix
from mlxlearn.tree import DecisionTreeRegressor
X = csr_matrix(np.random.default_rng(0).random((300_000, 1), dtype=np.float32) + 1)
DecisionTreeRegressor(max_depth=1).fit(X, X.data)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


def integer_table(levels, rows, seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, levels, (rows, len(levels))).astype(np.float32)
    return X, np.sin(X[:, 0] / 4) + 0.1 * X[:, -1] + 0.5 * rng.standard_normal(rows)


REGRESSORS = [
    (tree.DecisionTreeRegressor, sk_tree.DecisionTreeRegressor, {}),
    (ensemble.RandomForestRegressor, sk_ensemble.RandomForestRegressor, {"n_estimators": 5}),
]


@pytest.mark.parametrize("ours,reference,params", REGRESSORS)
@pytest.mark.parametrize(
    "levels,rows,max_features",
    [
        ((73, 2, 16, 5, 2, 7), 5_000, 1.0),  # such as age, sex, education, region, ...
        ((200, 10, 3, 2, 2, 2), 5_000, 1.0),
        ((31, 7, 12, 5, 24, 4, 3, 2, 2), 50_000, "sqrt"),
    ],
)
def test_integer_columns_of_mixed_cardinality(ours, reference, params, levels, rows, max_features):
    # A column that is constant in a node can have more levels than the node's
    # bins per column, and its counts must stay out of the other columns' bins.
    for seed in range(4):
        X, y = integer_table(levels, rows, seed)
        params = params | {"max_features": max_features, "random_state": seed}
        a, b = ours(**params).fit(X, y), reference(**params).fit(X, y)
        for model, ref in zip(
            getattr(a, "estimators_", [a]), getattr(b, "estimators_", [b]), strict=True
        ):
            assert_same_tree(model, ref)


def test_large_table_with_a_wide_integer_column():
    # The same defect ran past the end of the sort buffer and ended the process.
    code = """
import numpy as np
from mlxlearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(0)
X = rng.integers(0, [73, 2, 16, 5, 2, 7], (50_000, 6)).astype(np.float32)
DecisionTreeRegressor(random_state=0).fit(X, X[:, 0] + rng.standard_normal(len(X)))
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("ours,reference,params", REGRESSORS)
def test_order_of_equal_values_after_the_depth_limit(ours, reference, params):
    # scikit-learn's introsort switches to heapsort at its depth limit, which
    # reorders equal values too. That order sets the last bits of the sums.
    for seed in range(40):
        X, y = integer_table((32, 25), 2_000, seed)
        a = ours(random_state=seed, **params).fit(X, y)
        b = reference(random_state=seed, **params).fit(X, y)
        for model, ref in zip(
            getattr(a, "estimators_", [a]), getattr(b, "estimators_", [b]), strict=True
        ):
            assert_same_tree(model, ref)


def one_tree_data(kind, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((3000, 5)).astype(np.float32)
    y = X[:, 0] * X[:, 1] + np.sin(2 * X[:, 2]) + 0.3 * rng.standard_normal(len(X))
    if kind == "skewed":
        X = np.exp(2 * X)
    elif kind == "censored":  # one pure node of equal targets, split off below the root
        y = np.where((X[:, 1] < -1.2) & (X[:, 0] < 0), -20.0, 3 * X[:, 0] + y)
    elif kind == "zeros":  # columns that are constant in many large nodes
        X[:, 1:] *= rng.random((len(X), X.shape[1] - 1)) < 0.03
        y += 3 * X[:, 0]
    elif kind == "steps":  # large nodes of equal targets, which no feature splits
        y = 5.0 * (X[:, 0] > 0)
    return X.astype(np.float32), y


@pytest.mark.parametrize("kind", ["normal", "skewed", "censored", "zeros", "steps"])
@pytest.mark.parametrize("max_depth", [4, 5, 6, 8, 12, None])
def test_one_regression_tree_with_several_workers(kind, max_depth):
    # From 1,024 rows on, workers build the lower subtrees of a single tree from
    # predicted random states; a wrong prediction must not reach the result.
    for seed in range(12):
        X, y = one_tree_data(kind, seed)
        # Unequal weights round, so that sums show the order of the rows.
        weight = np.random.default_rng(seed).random(len(y)) + 0.01 if kind == "steps" else None
        params = {"max_depth": max_depth, "random_state": seed}
        ours, ref = tree.DecisionTreeRegressor(**params), sk_tree.DecisionTreeRegressor(**params)
        assert_same_tree(ours.fit(X, y, weight), ref.fit(X, y, weight))
        params |= {"n_estimators": 1, "n_jobs": 4}
        ours, ref = (
            ensemble.ExtraTreesRegressor(**params),
            sk_ensemble.ExtraTreesRegressor(**params),
        )
        assert_same_trees(ours.fit(X, y, weight), ref.fit(X, y, weight))


@pytest.mark.parametrize("noise", [0.0, 0.5, 10.0])
@pytest.mark.parametrize("max_depth", [4, 7])
def test_one_large_regression_tree_with_a_depth_limit(max_depth, noise):
    # The number of splits below a node is predicted here, which fails in noise.
    for seed in range(3):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((41_000, 3)).astype(np.float32)
        y = X[:, 0] + np.sin(3 * X[:, 1]) + noise * rng.standard_normal(len(X))
        if seed == 2:
            y = np.round(y)
        ours = tree.DecisionTreeRegressor(max_depth=max_depth, random_state=seed).fit(X, y)
        ref = sk_tree.DecisionTreeRegressor(max_depth=max_depth, random_state=seed).fit(X, y)
        assert_same_tree(ours, ref)


def test_a_lopsided_regression_tree_needs_little_stack():
    # Every split of an alternating series cuts off one row, so thousands of large nodes lie below each other.
    # 512 KiB is the default stack of a thread on macOS.
    code = """
import threading
import numpy as np
from mlxlearn.tree import DecisionTreeRegressor
n = 6000
y = np.where(np.arange(n) % 2, 1.0, -1.0) + 0.1 * np.random.default_rng(0).normal(size=n)
def fit():
    print(DecisionTreeRegressor(random_state=0).fit(np.arange(n, dtype=np.float32)[:, None], y).get_depth())
threading.stack_size(512 * 1024)
thread = threading.Thread(target=fit)
thread.start()
thread.join()
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and int(done.stdout) > 5000, done


@pytest.mark.gpu
@pytest.mark.parametrize("max_depth", [1, None])
@pytest.mark.parametrize("classes,levels,repeats", [(3, 255, 16), (3, 200, 16), (7, 200, 8)])
def test_metal_resolves_many_tied_cuts(classes, levels, repeats, max_depth):
    # Balanced columns tie far more than 16 cuts exactly. The rounded float64
    # score picks the winner, which can be one of the last.
    require_metal()
    column = np.repeat(np.arange(levels), repeats * classes)
    labels = np.tile(np.repeat(np.arange(classes), repeats), levels)
    order = np.random.default_rng(0).permutation(len(column))
    X, y = column[order, None].astype(np.float32), labels[order]
    params = {
        "n_estimators": 16,
        "bootstrap": False,
        "max_features": None,
        "random_state": 0,
        "max_depth": max_depth,
    }
    ref = sk_ensemble.RandomForestClassifier(**params).fit(X, y)
    with config_context(device="gpu"):
        for _ in range(2):
            assert_same_trees(RandomForestClassifier(**params).fit(X, y), ref)


@pytest.fixture(params=["native", "numpy"])
def structure_kernels(request, monkeypatch):
    if request.param == "numpy":
        for name in ("native_prune", "native_paths", "native_decreases"):
            monkeypatch.setattr(_structure, name, None)
    return request.param


def forest_data(name, n=400, outputs=1):
    rng = np.random.default_rng(5)
    X = rng.standard_normal((n, 6)).astype(np.float32)
    signal = X[:, 0] + X[:, 1] * X[:, 2]
    y = np.stack([signal + rng.standard_normal(n) for _ in range(outputs)], axis=1)
    if "Classifier" in name:
        y = np.digitize(y, [-1, 0, 1])
    return X, y[:, 0] if outputs == 1 else y


@pytest.mark.parametrize("outputs", [1, 2])
@pytest.mark.parametrize("name", FORESTS)
def test_pruning_paths_and_importances(structure_kernels, name, outputs):
    X, y = forest_data(name, outputs=outputs)
    params = {"n_estimators": 5, "random_state": 0}
    model = getattr(ensemble, name)(**params).fit(X, y)
    ref = getattr(sk_ensemble, name)(**params).fit(X, y)
    pairs = [(model, ref), *zip(model.estimators_, ref.estimators_, strict=True)]
    for a, b in pairs:
        # NumPy cannot fuse the products as scikit-learn's arm64 wheels do.
        exact = structure_kernels == "native" and _structure.native_decreases is not None
        limits = {"rtol": 0, "atol": 0} if exact else {"rtol": 1e-12, "atol": 1e-15}
        np.testing.assert_allclose(a.feature_importances_, b.feature_importances_, **limits)
    path, offsets = model.decision_path(X[:50])
    expected, expected_offsets = ref.decision_path(X[:50])
    np.testing.assert_array_equal(offsets, expected_offsets)
    for field in ("indptr", "indices", "data"):
        actual = getattr(path, field)
        np.testing.assert_array_equal(actual, getattr(expected, field))
        assert actual.dtype == getattr(expected, field).dtype
        assert actual.flags.writeable

    links = model.estimators_[0].cost_complexity_pruning_path(X, y)
    expected = ref.estimators_[0].cost_complexity_pruning_path(X, y)
    np.testing.assert_array_equal(links.ccp_alphas, expected.ccp_alphas)
    np.testing.assert_array_equal(links.impurities, expected.impurities)
    for alpha in np.quantile(links.ccp_alphas[1:], [0.1, 0.8, 1.0]):
        model = getattr(ensemble, name)(ccp_alpha=alpha, **params).fit(X, y)
        ref = getattr(sk_ensemble, name)(ccp_alpha=alpha, **params).fit(X, y)
        assert_same_trees(model, ref)
        for a, b in zip(model.estimators_, ref.estimators_, strict=True):
            np.testing.assert_array_equal(a.tree_.value, b.tree_.value)
            assert a.get_depth() == b.get_depth()


@pytest.mark.parametrize(
    "estimator",
    [
        tree.DecisionTreeRegressor,
        partial(ensemble.RandomForestRegressor, 1, bootstrap=False),
        partial(ensemble.ExtraTreesRegressor, 1),
    ],
)
def test_pruning_a_tree_built_from_parallel_subtrees(structure_kernels, estimator):
    # Pruning relies on depth-first node numbers, also without scikit-learn's order.
    for seed in range(4):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((3000, 5)).astype(np.float32)
        y = X[:, 0] * X[:, 1] + 0.1 * rng.standard_normal(len(X))
        with config_context(exact_parity=False):
            model = estimator(random_state=seed, ccp_alpha=0.01).fit(X, y)
        member = getattr(model, "estimators_", [model])[0]
        fitted, leaves = member.tree_, member.apply(X)
        counts = np.bincount(leaves, minlength=fitted.node_count)
        is_leaf = fitted.children_left == -1
        np.testing.assert_array_equal(counts[is_leaf], fitted.n_node_samples[is_leaf])
        means = np.bincount(leaves, y, minlength=fitted.node_count)[is_leaf] / counts[is_leaf]
        np.testing.assert_allclose(fitted.value[is_leaf, 0, 0], means, rtol=1e-9, atol=1e-9)


def test_importances_do_not_materialize_tree_values():
    X, y = forest_data("RandomForestClassifier")
    model = RandomForestClassifier(n_estimators=3, random_state=0).fit(X, y)
    assert model.feature_importances_.sum() == pytest.approx(1)
    if _structure.native_decreases is not None:
        assert all(e.tree_._value_cache is None for e in model.estimators_)


@pytest.mark.parametrize("name", FORESTS)
def test_member_refit_keeps_requests_and_attributes(name):
    X, y = forest_data(name)
    with sklearn.config_context(enable_metadata_routing=True):
        member = clone(getattr(ensemble, name)(2, random_state=0).fit(X, y).estimators_[0])
        member.set_fit_request(sample_weight=True)
        member.note = "kept"
        member.fit(X, y)
        assert member.get_metadata_routing().fit.requests == {"sample_weight": True}
    assert member.note == "kept"


@pytest.mark.parametrize("name", FORESTS)
def test_multi_output_trees_accept_a_column_without_a_warning(name):
    # scikit-learn's forests warn about a column of targets, its trees do not.
    X, y = forest_data(name)
    member = getattr(ensemble, name)(1, random_state=0).fit(X, y).estimators_[0]
    models = [clone(member)]
    if "Regressor" in name:
        models.append(tree.DecisionTreeRegressor())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for model in models:
            model.fit(X, y[:, None])
            assert model.n_outputs_ == 1


@pytest.mark.parametrize("classes", [2, 3, 8, 9, 20])
def test_tied_rows_match_a_full_sort(classes):
    proba = np.random.default_rng(classes).integers(0, 5, (400, classes)) / 4.0
    top = np.sort(proba, axis=1)
    expected = np.flatnonzero(top[:, -1] - top[:, -2] <= 1e-13)
    assert 0 < len(expected) < len(proba)
    np.testing.assert_array_equal(_forest._tied_rows(proba, 1e-13), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("classes", [2, 3, 16])
@pytest.mark.parametrize("min_samples_leaf", [1, 3])
def test_metal_queries_match_the_cpu(classes, min_samples_leaf):
    # Pure leaves have exact sums, so Metal returns labels directly. Other
    # leaves go through the float64 recheck of close decisions.
    require_metal()
    rng = np.random.default_rng(classes)
    X = rng.integers(0, 40, (3000, 5)).astype(np.float32)
    y = np.array([f"c{v:02d}" for v in rng.integers(0, classes, len(X))])
    params = {"n_estimators": 32, "random_state": 0, "min_samples_leaf": min_samples_leaf}
    with config_context(device="cpu"):
        cpu = RandomForestClassifier(**params).fit(X, y)
    with config_context(device="gpu"):
        gpu = RandomForestClassifier(**params).fit(X, y)
    query = rng.integers(0, 40, (2000, 5)).astype(np.float32)
    np.testing.assert_array_equal(gpu.predict(query), cpu.predict(query))
    np.testing.assert_allclose(
        gpu.predict_proba(query), cpu.predict_proba(query), rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(
        gpu.classes_[gpu.predict_proba(query).argmax(axis=1)], gpu.predict(query)
    )


@pytest.mark.parametrize("dtype", [np.longdouble, ">f8", ">f4", np.float16, np.int8, bool])
@pytest.mark.parametrize("name", ["DecisionTreeClassifier", "DecisionTreeRegressor", "RandomForestClassifier",
                                  "ExtraTreesClassifier", "RandomForestRegressor", "ExtraTreesRegressor"])
def test_queries_accept_every_numeric_type(name, dtype):
    # longdouble equals float64 on Apple silicon but has a type code of its own.
    rng = np.random.default_rng(5)
    X = np.round(rng.normal(size=(200, 4)) * 4).astype(dtype)
    y = rng.integers(0, 3, 200)
    options = {"random_state": 0} if "Tree" in name and "Trees" not in name else {"random_state": 0, "n_estimators": 3}
    model = getattr(tree if hasattr(tree, name) else ensemble, name)(**options).fit(X, y)
    expected = model.predict(X.astype(np.float32))
    np.testing.assert_array_equal(model.predict(X), expected)
    np.testing.assert_array_equal(model.apply(X), model.apply(X.astype(np.float32)))
    member = model.estimators_[0] if hasattr(model, "estimators_") else model
    np.testing.assert_array_equal(member.apply(X), member.apply(X.astype(np.float32)))
