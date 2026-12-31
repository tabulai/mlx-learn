"""The forest regressors under ``exact_parity=False``.

The builder then adds ``sample_weight * y`` in any order and uses order-free
dense, histogram, sparse, vertical-SIMD and parallel-subtree searches, so where
candidate splits tie within rounding (or extra trees draw random thresholds in
a different feature order) it can choose another split than scikit-learn, and
the random draws of the rest of the tree follow from that choice. These tests
check what the mode promises: the default ``exact_parity=True`` still produces
scikit-learn's trees bit for bit (including integer targets and sparse inputs),
while ``exact_parity=False`` guarantees the best split at every node up to
rounding for random forests, node values that are the weighted means of their
rows, held-out accuracy equal to scikit-learn's within its own run-to-run
spread across dense, integer-target, sparse, missing, multi-output and weighted
inputs, and deterministic fits. The bit-for-bit tests of the default mode are
in ``test_forest_regressors.py``.
"""

from __future__ import annotations

import pickle
import threading

import numpy as np
import pytest
import scipy.sparse as sp
import sklearn
from sklearn.ensemble import ExtraTreesRegressor as SkExtraTreesRegressor
from sklearn.ensemble import RandomForestRegressor as SkRandomForestRegressor
from sklearn.metrics import r2_score

import mlxlearn
from mlxlearn import config_context, get_last_backend_event
from mlxlearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

SKLEARN = tuple(int(part) for part in sklearn.__version__.split(".")[:2])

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


def _assert_same_trees(model, ref):
    assert len(model.estimators_) == len(ref.estimators_)
    for i, (member, other) in enumerate(zip(model.estimators_, ref.estimators_, strict=True)):
        for name in TREE_ARRAYS:
            np.testing.assert_array_equal(
                getattr(member.tree_, name), getattr(other.tree_, name), err_msg=f"tree {i} {name}"
            )


def _fast_fit(estimator, X, y, sample_weight=None, **params):
    with config_context(exact_parity=False):
        model = estimator(**params).fit(X, y, sample_weight=sample_weight)
    return model, get_last_backend_event()


def _data(kind, seed, n=900, n_query=1500, d=8):
    """Training rows, targets, query rows and query targets of one kind."""
    rng = np.random.default_rng(seed)
    total = n + n_query
    if kind == "sparse":
        X = sp.random(total, 30, density=0.1, format="csr", random_state=seed, dtype=np.float32)
        X.data = np.round(X.data * 4).astype(np.float32)
        y = X @ rng.normal(size=30) + rng.normal(0.0, 0.3, total)
        return X[:n], y[:n], X[n:], y[n:]
    if kind == "tied":
        X = rng.integers(0, 6, size=(total, d)).astype(np.float32)
        y = 1.3 * X[:, 0] - 0.9 * X[:, 1] + 0.1 * X[:, 2] * X[:, 3] + rng.normal(0.0, 1.5, total)
    else:
        X = rng.uniform(0.0, 1.0, size=(total, d)).astype(np.float32)
        # Friedman's first function.
        y = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2
        y = y + 10 * X[:, 3] + 5 * X[:, 4] + rng.normal(0.0, 1.0, total)
        if kind == "missing":
            X[rng.random(X.shape) < 0.12] = np.nan
        if kind == "multi-output":
            second = np.sin(6 * X[:, 5]) + rng.normal(0.0, 0.2, total)
            y = np.column_stack([y, second, X[:, 6] * X[:, 7]])
        if kind == "integer":
            y = np.round(y * 4)
    return X[:n], y[:n], X[n:], y[n:]


def _assert_node_means(model, X, y, sample_weight=None):
    """Every node's sample count, weight and value match the rows reaching it."""
    y2 = y.reshape(len(y), -1)
    bootstrap = model.bootstrap
    for member, drawn in zip(model.estimators_, model.estimators_samples_, strict=True):
        if bootstrap:
            counts = np.bincount(drawn, minlength=len(y)).astype(np.float64)
            weight = counts if sample_weight is None else counts * sample_weight
        else:
            weight = np.ones(len(y), dtype=np.float64) if sample_weight is None else sample_weight
        tree = member.tree_
        reached = _node_rows(member, X) & (weight > 0)[:, None]
        node_weight = weight @ reached
        np.testing.assert_allclose(tree.weighted_n_node_samples, node_weight, rtol=1e-12)
        np.testing.assert_array_equal(tree.n_node_samples, reached.sum(axis=0))
        means = (weight[:, None] * y2).T @ reached / node_weight
        np.testing.assert_allclose(tree.value[:, :, 0], means.T, rtol=1e-9, atol=1e-9)
        inner = np.flatnonzero(tree.children_left != -1)
        np.testing.assert_allclose(
            node_weight[tree.children_left[inner]] + node_weight[tree.children_right[inner]],
            node_weight[inner], rtol=1e-12,
        )


def test_exact_parity_is_the_default_and_leaves_the_parameters_alone():
    assert mlxlearn.get_config().exact_parity is True
    X, y, _, _ = _data("continuous", 0, n=200, n_query=0)
    model = RandomForestRegressor(n_estimators=3, random_state=0).fit(X, y)
    assert get_last_backend_event().extra["solver"] == "exact-native"
    fast, event = _fast_fit(RandomForestRegressor, X, y, n_estimators=3, random_state=0)
    assert event.extra["solver"] == "exact-native-order-free"
    _, event = _fast_fit(ExtraTreesRegressor, X, y, n_estimators=3, random_state=0)
    assert event.extra["solver"] == "random-native-order-free"
    # The setting is mlx-learn's configuration, not an estimator parameter.
    reference = SkRandomForestRegressor(n_estimators=3, random_state=0)
    assert fast.get_params() == model.get_params() == reference.get_params()
    assert mlxlearn.get_config().exact_parity is True
    with pytest.raises(TypeError, match="exact_parity must be a bool"):
        mlxlearn.set_config(exact_parity="no")


@pytest.mark.parametrize("kind", ["continuous", "tied", "missing"])
@pytest.mark.parametrize(
    "params, weights",
    [
        ({}, None),
        ({"bootstrap": False}, "integer"),
        ({"bootstrap": True, "max_features": 0.5, "min_samples_leaf": 2}, None),
    ],
    ids=["default", "integer-weights", "bootstrap"],
)
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_exact_sums_default_exact_and_order_free_invariants(estimator, reference, params, weights, kind):
    """Integer targets + weights stay bit-exact by default and valid/deterministic under order-free."""
    X, y, X_query, _ = _data(kind, 3, n=600, n_query=200)
    y = np.round(y * 4)
    rng = np.random.default_rng(4)
    sample_weight = None if weights is None else rng.integers(1, 4, size=len(y)).astype(np.float64)
    params = {"n_estimators": 5, "random_state": 11, **params}
    exact = estimator(**params).fit(X, y, sample_weight=sample_weight)
    if not (kind == "missing" and SKLEARN < (1, 8)):
        ref = reference(n_jobs=1, **params).fit(X, y, sample_weight=sample_weight)
        _assert_same_trees(exact, ref)
        np.testing.assert_array_equal(exact.predict(X_query), ref.predict(X_query))
    else:
        _assert_node_means(exact, X, y, sample_weight)

    fast, event = _fast_fit(estimator, X, y, sample_weight, **params)
    assert event.extra["solver"].endswith("-order-free")
    _assert_node_means(fast, X, y, sample_weight)
    again, _ = _fast_fit(estimator, X, y, sample_weight, n_jobs=1, **params)
    _assert_same_trees(fast, again)


@pytest.mark.parametrize("outputs", [1, 2])
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_sparse_input_default_exact_and_order_free_invariants(estimator, reference, outputs):
    """Sparse input stays bit-exact by default and accelerates cleanly under exact_parity=False."""
    rng = np.random.default_rng(21)
    X = sp.random(500, 30, density=0.1, format="csr", random_state=21, dtype=np.float32)
    X.data = np.round(X.data * 4).astype(np.float32)
    y = X @ rng.normal(size=(30, outputs)) + rng.normal(0.0, 0.3, (500, outputs))
    y = y[:, 0] if outputs == 1 else y
    exact = estimator(n_estimators=4, random_state=2).fit(X, y)
    ref = reference(n_estimators=4, random_state=2, n_jobs=1).fit(X, y)
    _assert_same_trees(exact, ref)
    np.testing.assert_array_equal(exact.predict(X), ref.predict(X))

    fast, event = _fast_fit(estimator, X, y, n_estimators=4, random_state=2)
    assert event.extra["solver"].endswith("-order-free")
    _assert_node_means(fast, X, y)
    again, _ = _fast_fit(estimator, X, y, n_estimators=4, random_state=2, n_jobs=1)
    _assert_same_trees(fast, again)


@pytest.mark.parametrize("kind", ["continuous", "tied", "missing", "multi-output", "weighted", "integer", "sparse"])
@pytest.mark.parametrize("estimator, reference", PAIRS)
def test_held_out_accuracy_matches_scikit_learn(estimator, reference, kind):
    """Averaged over seeds, R² equals scikit-learn's within its run-to-run spread.

    Where a tie goes the other way, the random draws of the rest of the tree
    follow another path, so a single forest can differ from scikit-learn's as
    much as a forest grown with another seed: compare averages, not trees.
    """
    X, y, X_query, y_query = _data("continuous" if kind == "weighted" else kind, 5)
    rng = np.random.default_rng(6)
    sample_weight = rng.uniform(0.2, 3.0, len(y)) if kind == "weighted" else None
    params = {"n_estimators": 24}
    ours, theirs = [], []
    for seed in range(3):
        model, _ = _fast_fit(estimator, X, y, sample_weight, random_state=seed, **params)
        ref = reference(random_state=seed, **params).fit(X, y, sample_weight=sample_weight)
        ours.append(r2_score(y_query, model.predict(X_query)))
        theirs.append(r2_score(y_query, ref.predict(X_query)))
    assert np.mean(theirs) > 0.3
    assert abs(np.mean(ours) - np.mean(theirs)) < 0.01, (ours, theirs)


def _node_rows(tree, X):
    """Boolean (n_rows, n_nodes) matrix of the nodes each row passes through."""
    return tree.decision_path(X).toarray().astype(bool)


@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("kind", ["tied", "missing", "multi-output"])
@pytest.mark.parametrize("estimator", [RandomForestRegressor, ExtraTreesRegressor])
def test_node_values_are_the_means_of_their_rows(estimator, kind, bootstrap):
    X, y, _, _ = _data(kind, 8, n=400, n_query=0)
    y = y.reshape(len(y), -1)
    rng = np.random.default_rng(9)
    sample_weight = None if bootstrap else rng.uniform(0.5, 2.0, len(y))
    model, _ = _fast_fit(
        estimator, X, y if y.shape[1] > 1 else y[:, 0], sample_weight,
        n_estimators=3, bootstrap=bootstrap, random_state=4,
    )
    for member, drawn in zip(model.estimators_, model.estimators_samples_, strict=True):
        if bootstrap:
            weight = np.bincount(drawn, minlength=len(y)).astype(np.float64)
        else:
            weight = sample_weight
        tree = member.tree_
        reached = _node_rows(member, X) & (weight > 0)[:, None]
        node_weight = weight @ reached
        np.testing.assert_allclose(tree.weighted_n_node_samples, node_weight, rtol=1e-12)
        np.testing.assert_array_equal(tree.n_node_samples, reached.sum(axis=0))
        means = (weight[:, None] * y).T @ reached / node_weight
        np.testing.assert_allclose(tree.value[:, :, 0], means.T, rtol=1e-9, atol=1e-9)
        # Children never share a row, and their weights add up to the parent's.
        inner = np.flatnonzero(tree.children_left != -1)
        np.testing.assert_allclose(
            node_weight[tree.children_left[inner]] + node_weight[tree.children_right[inner]],
            node_weight[inner], rtol=1e-12,
        )


def _best_proxy(values, targets, weights, tolerance):
    """The largest sum over outputs of sl**2 / wl + sr**2 / wr among the splits of one feature."""
    order = np.argsort(values, kind="stable")
    v, t, w = values[order], targets[order], weights[order]
    sums = np.cumsum(w[:, None] * t, axis=0)[:-1]
    left = np.cumsum(w)[:-1]
    valid = v[1:] > v[:-1] + tolerance
    if not valid.any():
        return -np.inf
    total, weight = sums[-1] + w[-1] * t[-1], left[-1] + w[-1]
    proxy = (sums**2).sum(axis=1) / left + ((total - sums) ** 2).sum(axis=1) / (weight - left)
    return proxy[valid].max()


@pytest.mark.parametrize("outputs", [1, 3])
@pytest.mark.parametrize("kind", ["continuous", "tied"])
def test_every_split_is_the_best_up_to_rounding(kind, outputs):
    """The best splitter still finds the best split; only exact ties may go either way."""
    X, y, _, _ = _data(kind if outputs == 1 else "multi-output", 12, n=500, n_query=0)
    if kind == "tied" and outputs > 1:
        X = np.round(X * 5).astype(np.float32)
    y = y.reshape(len(y), -1)
    y = y - y.mean(axis=0)  # centered, so that proxies measure the improvement
    weights = np.random.default_rng(13).uniform(0.5, 2.0, len(y))
    model, _ = _fast_fit(
        RandomForestRegressor, X, y if outputs > 1 else y[:, 0], weights,
        n_estimators=1, bootstrap=False, max_features=None, random_state=0,
    )
    tree = model.estimators_[0].tree_
    reached = _node_rows(model.estimators_[0], X)
    for node in np.flatnonzero(tree.children_left != -1):
        rows = reached[:, node]
        best = max(_best_proxy(X[rows, f], y[rows], weights[rows], 1e-7) for f in range(X.shape[1]))
        goes_left = X[rows, tree.feature[node]] <= tree.threshold[node]
        w, t = weights[rows], y[rows]
        sl = (w[goes_left, None] * t[goes_left]).sum(axis=0)
        sr = (w[~goes_left, None] * t[~goes_left]).sum(axis=0)
        chosen = (sl**2).sum() / w[goes_left].sum() + (sr**2).sum() / w[~goes_left].sum()
        assert chosen >= best - 1e-9 * abs(best), (node, chosen, best)


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("columns", [255, 257, 700])
def test_wide_extra_trees(columns, missing):
    """Beyond 256 features the searches keep their row and column buffers on the heap."""
    ours, reference = [], []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(700, columns)).astype(np.float32)
        y = X[:, 0] + X[:, columns // 2] * X[:, -1] + 0.3 * rng.normal(size=len(X))
        if missing:
            X[rng.random(X.shape) < 0.05] = np.nan
        params = {"n_estimators": 10, "random_state": seed}
        model, _ = _fast_fit(ExtraTreesRegressor, X[:300], y[:300], **params)
        _assert_node_means(model, X[:300], y[:300])
        ours.append(np.mean((model.predict(X[300:]) - y[300:]) ** 2))
        stock = SkExtraTreesRegressor(**params).fit(X[:300], y[:300])
        reference.append(np.mean((stock.predict(X[300:]) - y[300:]) ** 2))
    assert np.mean(ours) < 1.05 * np.mean(reference)


@pytest.mark.parametrize("estimator", [RandomForestRegressor, ExtraTreesRegressor])
def test_order_free_fits_are_deterministic(estimator):
    X, y, _, _ = _data("tied", 14, n=600, n_query=0)
    first, _ = _fast_fit(estimator, X, y, n_estimators=8, random_state=3)
    again, _ = _fast_fit(estimator, X, y, n_estimators=8, random_state=3, n_jobs=1)
    _assert_same_trees(first, again)


def test_the_setting_is_read_when_a_fit_starts():
    X, y, _, _ = _data("tied", 15, n=500, n_query=0)
    params = {"n_estimators": 4, "random_state": 1}
    ref = SkRandomForestRegressor(n_jobs=1, **params).fit(X, y)
    model, _ = _fast_fit(RandomForestRegressor, X, y, **params)
    # Refitting outside the context gives scikit-learn's trees again.
    _assert_same_trees(model.fit(X, y), ref)
    assert get_last_backend_event().extra["solver"] == "exact-native"
    # A warm start adds trees under the setting of its own fit and keeps the others.
    with config_context(exact_parity=False):
        model.set_params(warm_start=True, n_estimators=6).fit(X, y)
    assert get_last_backend_event().extra["solver"] == "exact-native-order-free"
    assert len(model.estimators_) == 6
    for member, other in zip(model.estimators_[:4], ref.estimators_, strict=True):
        for name in TREE_ARRAYS:
            np.testing.assert_array_equal(getattr(member.tree_, name), getattr(other.tree_, name))


def test_the_setting_is_per_thread():
    """Like every mlx-learn setting: a fit in another thread uses the defaults."""
    X, y, _, _ = _data("tied", 16, n=400, n_query=0)
    params = {"n_estimators": 3, "random_state": 2}
    fitted = {}

    def fit():
        fitted["model"] = RandomForestRegressor(**params).fit(X, y)

    with config_context(exact_parity=False):
        worker = threading.Thread(target=fit)
        worker.start()
        worker.join()
    _assert_same_trees(fitted["model"], SkRandomForestRegressor(n_jobs=1, **params).fit(X, y))


@pytest.mark.parametrize("estimator", [RandomForestRegressor, ExtraTreesRegressor])
def test_single_tree_parallel_subtrees_and_lazy_values(estimator):
    """Single-tree order-free fits exercise parallel subtrees, lazy values, pruning, and pickling."""
    X, y, X_query, _ = _data("continuous", 19, n=1000, n_query=200)
    params = {"n_estimators": 1, "bootstrap": False, "random_state": 5}
    first, _ = _fast_fit(estimator, X, y, **params)
    pred_before = first.predict(X_query)
    leaves_before = first.apply(X_query)
    restored_lazy = pickle.loads(pickle.dumps(first))
    np.testing.assert_array_equal(restored_lazy.predict(X_query), pred_before)

    # Materializing tree_.value / weighted_n_node_samples must not alter predictions or leaves.
    _assert_node_means(first, X, y)
    np.testing.assert_array_equal(first.predict(X_query), pred_before)
    np.testing.assert_array_equal(first.apply(X_query), leaves_before)
    restored_mat = pickle.loads(pickle.dumps(first))
    np.testing.assert_array_equal(restored_mat.predict(X_query), pred_before)

    # Repeated multi-threaded single-tree fits are deterministic.
    again, _ = _fast_fit(estimator, X, y, **params)
    _assert_same_trees(first, again)

    # Cost-complexity pruning compacts lazy regression nodes cleanly.
    pruned, _ = _fast_fit(estimator, X, y, ccp_alpha=0.25, **params)
    assert pruned.estimators_[0].tree_.node_count < first.estimators_[0].tree_.node_count
    _assert_node_means(pruned, X, y)
    assert np.isfinite(pruned.predict(X_query)).all()


@pytest.mark.parametrize("n_jobs", [1, -1])
def test_presorted_zero_weights_and_leaf_constraints(n_jobs):
    """Every feature ends with excluded rows, even after its last retained entry."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(2311, 9)).astype(np.float32)
    X[::5] = X[0]
    y = rng.normal(size=len(X))
    w = rng.uniform(0.1, 2, len(X))
    w[::7] = 0
    w[np.argmax(X, axis=0)] = 0
    keep = w > 0
    params = {
        "n_estimators": 1, "bootstrap": False, "random_state": 42, "n_jobs": n_jobs,
        "min_samples_leaf": 7, "min_weight_fraction_leaf": 0.005,
    }
    model, _ = _fast_fit(RandomForestRegressor, X, y, w, **params)
    filtered, _ = _fast_fit(RandomForestRegressor, X[keep], y[keep], w[keep], **params)
    _assert_same_trees(model, filtered)
    tree = model.estimators_[0].tree_
    assert tree.node_count > 1
    assert tree.n_node_samples.min() >= 7
    assert tree.weighted_n_node_samples.min() >= 0.005 * w.sum()


@pytest.mark.parametrize("missing", [False, True])
def test_extra_tree_padded_features_and_missing_routes(missing):
    """Check partial SIMD groups, constant columns and missing-value routing."""
    X, y, _, _ = _data("continuous", 29, n=601, n_query=0, d=13)
    X[:, 4:8] = 0
    if missing:
        X[::5, ::2] = np.nan
    model, _ = _fast_fit(
        ExtraTreesRegressor, X, y, n_estimators=3, min_samples_leaf=3, random_state=11,
    )
    _assert_node_means(model, X, y)
    for member in model.estimators_:
        tree = member.tree_
        inner = np.flatnonzero(tree.children_left != -1)
        assert inner.size > 0
        reached = _node_rows(member, X)
        for node in inner:
            f = tree.feature[node]
            assert 0 <= f < X.shape[1]
            if not np.isnan(X[reached[:, node], f]).any():
                left = tree.n_node_samples[tree.children_left[node]]
                right = tree.n_node_samples[tree.children_right[node]]
                assert tree.missing_go_to_left[node] == (left > right)
