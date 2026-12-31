"""Regression tests for the general forest engine, one per defect found in the December 2026 review.

Every test compares whole trees with scikit-learn bit for bit unless it says otherwise.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import sklearn
from sklearn.ensemble import ExtraTreesClassifier as SkExtraTreesClassifier
from sklearn.ensemble import ExtraTreesRegressor as SkExtraTreesRegressor
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier
from sklearn.ensemble import RandomForestRegressor as SkRandomForestRegressor
from sklearn.tree import DecisionTreeRegressor as SkDecisionTreeRegressor

from mlxlearn import config_context
from mlxlearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from mlxlearn.tree import DecisionTreeRegressor

SKLEARN = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
REFERENCE = {
    RandomForestRegressor: SkRandomForestRegressor,
    ExtraTreesRegressor: SkExtraTreesRegressor,
    RandomForestClassifier: SkRandomForestClassifier,
    ExtraTreesClassifier: SkExtraTreesClassifier,
    DecisionTreeRegressor: SkDecisionTreeRegressor,
}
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


def _assert_parity(estimator, X, y, sample_weight=None, n_jobs=None, **params):
    jobs = {} if estimator is DecisionTreeRegressor else {"n_jobs": n_jobs}
    model = estimator(**params, **jobs).fit(X, y, sample_weight=sample_weight)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = REFERENCE[estimator](**params, **jobs).fit(X, y, sample_weight=sample_weight)
    pairs = zip(
        getattr(model, "estimators_", [model]), getattr(ref, "estimators_", [ref]), strict=True
    )
    for i, (member, other) in enumerate(pairs):
        for name in TREE_ARRAYS:
            np.testing.assert_array_equal(
                getattr(member.tree_, name), getattr(other.tree_, name), err_msg=f"tree {i} {name}"
            )
    return model, ref


@pytest.mark.parametrize("levels", [24, 52, 200])
@pytest.mark.parametrize("n", [1000, 5000])
@pytest.mark.parametrize("max_features", [1.0, "sqrt"])
@pytest.mark.parametrize("estimator", [RandomForestRegressor, DecisionTreeRegressor])
def test_column_with_many_levels_that_becomes_constant(estimator, max_features, n, levels):
    """The all-column histogram has 16 or 32 bins per column. A column with more levels that is constant in a node
    still adds its (large) code there, so it must count when the bins are sized."""
    trees = {} if estimator is DecisionTreeRegressor else {"n_estimators": 4}
    for seed in range(3):
        rng = np.random.default_rng(seed)
        counts = [levels, 5, 12, 16] if max_features == "sqrt" else [levels, 5, 6, 7, 12, 16, 3]
        X = np.column_stack([rng.integers(0, k, n) for k in counts]).astype(np.float32)
        y = 5.0 * X[:, 0] + np.sin(X[:, 1]) + rng.standard_normal(n)
        _assert_parity(
            estimator, X, y, n_jobs=2, random_state=seed, max_features=max_features, **trees
        )


def test_column_with_many_levels_that_becomes_constant_in_a_parallel_tree():
    """One tree and several workers: every worker fills a histogram of its own."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        X = np.column_stack([rng.integers(0, k, 60_000) for k in (255, 6, 7, 12, 16, 3, 5)]).astype(
            np.float32
        )
        # One level holds most rows, so large nodes are constant here. Its code counts in a bin of the next column.
        X[rng.random(len(X)) < 0.9, 0] = 18.0
        y = 5.0 * (X[:, 0] == 18) + np.sin(X[:, 1]) + rng.standard_normal(len(X))
        _assert_parity(
            RandomForestRegressor, X, y, n_jobs=4, n_estimators=1, random_state=seed, max_depth=8
        )


@pytest.mark.parametrize("n", [60, 500_000, 1_100_000])
def test_sparse_column_without_zeros(n):
    """All stored values of the first column are positive, so its first value has no left neighbour to compare with.
    The read before the buffer went unnoticed on small inputs and crashed on large ones."""
    rng = np.random.default_rng(0)
    X = np.zeros((n, 4), np.float32)
    X[:, 0] = rng.random(n) + 0.5
    for j in range(1, 4):
        X[:, j] = np.where(rng.random(n) < 0.05, rng.standard_normal(n), 0.0)
    y = rng.standard_normal(n)
    params = {"n_estimators": 1, "bootstrap": False, "max_features": 1.0, "random_state": 0}
    _assert_parity(
        RandomForestRegressor,
        sp.csr_matrix(X),
        y,
        n_jobs=1,
        max_depth=None if n < 1000 else 2,
        **params,
    )


@pytest.mark.parametrize("outputs", [8, 9, 16])
@pytest.mark.parametrize("estimator", [RandomForestRegressor, ExtraTreesRegressor])
def test_many_outputs(estimator, outputs):
    """More than eight outputs use the general loops: exact sums (integer targets), and any order of summation."""
    rng = np.random.default_rng(outputs)
    X = rng.standard_normal((600, 6)).astype(np.float32)
    signal = 10.0 * np.sin(X) @ rng.standard_normal((6, outputs))
    y = signal + rng.standard_normal(signal.shape)
    params = {"n_estimators": 4, "random_state": 0}
    _assert_parity(estimator, X, np.round(y), n_jobs=2, **params)
    _assert_parity(estimator, X, y, n_jobs=2, **params)
    X_test = rng.standard_normal((400, 6)).astype(np.float32)
    params["n_estimators"] = 40
    with config_context(exact_parity=False):
        fast = estimator(n_jobs=2, **params).fit(X, y)
    exact = estimator(n_jobs=2, **params).fit(X, y)
    np.testing.assert_allclose(
        np.mean((fast.predict(X_test) - exact.predict(X_test)) ** 2)
        / np.var(exact.predict(X_test)),
        0.0,
        atol=0.05,
    )


NARROW = {
    "week of epoch seconds": lambda rng, n: 1.7e9 + rng.uniform(0, 604800, n),
    "month of epoch seconds": lambda rng, n: 1.7e9 + rng.uniform(0, 30 * 86400, n),
    "large ids": lambda rng, n: rng.integers(100_000_000, 100_100_000, n).astype(float),
    "offset": lambda rng, n: rng.standard_normal(n) + 1000.0,
}


@pytest.mark.parametrize("kind", NARROW)
@pytest.mark.parametrize(
    "estimator, params",
    [
        (RandomForestRegressor, {"n_estimators": 5, "max_depth": 3}),
        (RandomForestRegressor, {"n_estimators": 5, "min_samples_leaf": 32}),
        (DecisionTreeRegressor, {"max_depth": 3}),
    ],
)
def test_quantile_bins_of_neighbouring_float32_values(estimator, params, kind):
    """The midpoint of two neighbouring float32 numbers rounds to one of them, which can leave a quantile bin empty."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(280, 640))
        c = NARROW[kind](rng, n)
        X = np.stack([c, rng.standard_normal(n)], 1)
        y = rng.poisson(
            2 + 3 * (c > np.quantile(c, rng.random())) + 2 * (c > np.quantile(c, rng.random()))
        )
        _assert_parity(estimator, X, y.astype(float), n_jobs=1, random_state=seed, **params)


def test_an_empty_quantile_bin_among_256():
    """With 256 bins the code for missing values wraps to that of the first bin; a complete column has none."""
    rng = np.random.default_rng(1)
    pick = rng.integers(0, 340, 20_000)  # pairs of neighbouring float32 values, then a gap
    X = np.stack([1.5e9 + 128.0 * (3 * (pick // 2) + pick % 2), rng.standard_normal(20_000)], 1)
    y = np.where(pick < 3, 60, 0) + pick // 20 + np.round(rng.standard_normal(20_000))
    _assert_parity(RandomForestRegressor, X, y, n_jobs=1, n_estimators=2, max_depth=5, random_state=0)


@pytest.mark.parametrize("seed", [18, 19, 22, 61, 279])
@pytest.mark.parametrize("estimator", [RandomForestRegressor, DecisionTreeRegressor])
def test_sort_depth_limit_on_tied_values(estimator, seed):
    """scikit-learn heap-sorts a segment when its sort runs out of depth, also if all values are equal. That reorders
    the rows, and with them the rounding of later sums."""
    rng = np.random.default_rng(seed)
    n, d = int(rng.choice([1000, 5000, 20000])), int(rng.choice([3, 8]))
    X = np.column_stack([rng.integers(0, k, n) for k in rng.choice([5, 12, 16, 24], d)]).astype(
        np.float32
    )
    y = X[:, 0] * 0.3 + np.sin(X[:, 1]) + rng.standard_normal(n)
    trees = {} if estimator is DecisionTreeRegressor else {"n_estimators": 4}
    _assert_parity(estimator, X, y, n_jobs=2, random_state=seed, **trees)


@pytest.mark.parametrize("container", ["dense", "sparse", "missing"])
@pytest.mark.parametrize("outputs", [2, 4, 6, 8])
@pytest.mark.parametrize("estimator", [RandomForestRegressor, ExtraTreesRegressor])
def test_mirrored_splits_with_several_outputs(estimator, outputs, container):
    """Two groups hold the same targets with neighbouring outputs swapped, so mirrored splits score the same and the
    rounding of the squares decides. scikit-learn's compiler does not fuse the first outputs & ~3 products."""
    if container == "missing" and SKLEARN < (1, 8):
        pytest.skip("scikit-learn 1.7 mishandles missing values in trees")
    for seed in range(12):
        rng = np.random.default_rng(seed)
        k = int(rng.integers(80, 300))
        top = int(np.sqrt(4e15 / (2 * k * outputs)))
        a = rng.integers(top // 2, top, size=outputs) | 1
        y = np.concatenate([np.tile(a, (k, 1)), np.tile(a[np.arange(outputs) ^ 1], (k, 1))]).astype(
            float
        )
        X = np.zeros((2 * k, 6), np.float32)
        for j in range(3):
            rows = rng.permutation(k)[: int(rng.integers(5, k))]
            X[rows, 2 * j] = 1.0
            X[k + rows, 2 * j + 1] = 1.0
        if container == "missing":
            X[X == 1.0] = np.nan
        X = sp.csc_matrix(X) if container == "sparse" else X
        params = {"n_estimators": 2, "random_state": seed, "bootstrap": False, "max_depth": 2}
        _assert_parity(estimator, X, y, n_jobs=1, **params)


@pytest.mark.parametrize("container", ["dense", "sparse"])
@pytest.mark.parametrize("estimator", [RandomForestClassifier, ExtraTreesClassifier])
def test_gini_with_integer_weights_of_very_different_size(estimator, container):
    """Squares of the class weights are not exact in float64 here, so no bound may assume that they are."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        X = rng.integers(0, 20, (200, 8)).astype(np.float32)
        y = rng.integers(0, 2, 200)
        weight = rng.choice([1.0, 2.0, 1000003.0, 2147483647.0], 200)
        X = sp.csc_matrix(X) if container == "sparse" else X
        params = {"n_estimators": 2, "random_state": seed, "bootstrap": False, "max_features": 1.0}
        _assert_parity(estimator, X, y, weight, n_jobs=1, **params)


@pytest.mark.parametrize(
    "missing", [False, pytest.param(True, marks=pytest.mark.skipif(SKLEARN < (1, 8), reason="NaN"))]
)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("levels", [2, 40, 0])
def test_extra_trees_classifier_candidate_search(levels, weighted, missing):
    """Byte columns, gathered values and weights each pick another random-split search; all must agree."""
    rng = np.random.default_rng(levels)
    X = (
        rng.standard_normal((700, 7))
        if levels == 0
        else rng.integers(0, levels, (700, 7)).astype(float)
    )
    y = ((X[:, 0] > np.median(X[:, 0])) ^ (rng.random(700) < 0.2)).astype(int) + 2 * (
        X[:, 1] > np.median(X[:, 1])
    )
    if missing:
        X[rng.random(700) < 0.1, 2] = np.nan
    weight = rng.integers(1, 4, 700).astype(float) if weighted else None
    for container in (np.asarray, sp.csc_matrix) if not missing else (np.asarray,):
        _assert_parity(
            ExtraTreesClassifier, container(X), y, weight, n_jobs=2, n_estimators=5, random_state=3
        )


@pytest.mark.skipif(SKLEARN < (1, 9), reason="the byte-coded splitter follows scikit-learn 1.9")
def test_columns_with_256_levels_next_to_missing_values():
    """Byte codes reserve one value for missing entries, so a full column has no room for it."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 256, (3000, 6)).astype(np.float32)
    X[:, 5] %= 10
    X[rng.random(3000) < 0.05, 5] = np.nan
    assert all(len(np.unique(X[:, j])) == 256 for j in range(5))
    y = 5.0 * (X[:, 0] > 200) + X[:, 1] / 64 + 0.3 * rng.standard_normal(3000)
    _assert_parity(ExtraTreesRegressor, X, y, n_estimators=5, random_state=0)


def test_parallel_sort_depth_limit_on_tied_values():
    """One tree sorts large nodes on several workers, with scikit-learn's order of equal values."""
    for seed in range(8):
        rng = np.random.default_rng([40000, 2, seed])
        X = rng.integers(0, 32, (40000, 2)).astype(np.float32)
        y = rng.standard_normal(40000)
        _assert_parity(RandomForestRegressor, X, y, n_jobs=4, n_estimators=1, random_state=seed)


@pytest.mark.parametrize("seed", [44, 52, 66])
def test_rounding_of_the_squares_of_four_or_more_outputs(seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 16, (150, 8)).astype(np.float32)
    y = np.eye(8)[rng.integers(0, 8, 150)]
    weight = np.full(150, 0.7, np.float32)
    params = {"n_estimators": 20, "random_state": seed, "bootstrap": False}
    _assert_parity(RandomForestRegressor, X, y, weight, **params)


@pytest.mark.parametrize("splitter", ["random", "best"])
@pytest.mark.parametrize("depth", [4, 6])
def test_shallow_tree_does_not_depend_on_the_worker_count(splitter, depth):
    for seed in range(40):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((2000, 2)).astype(np.float32)
        y = rng.standard_normal(2000)
        _assert_parity(
            DecisionTreeRegressor, X, y, splitter=splitter, max_depth=depth, random_state=seed
        )
