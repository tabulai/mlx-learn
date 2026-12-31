"""Regression trees on every width and target the vectorized splitters distinguish.

The native engine chooses among many searches by the number of features, rows and outputs, by the
targets (whole numbers have exact sums) and by ``max_features``. All of them have to grow
scikit-learn's trees bit for bit, so these fits step over each of the limits.
"""

from __future__ import annotations

import numpy as np
import pytest
import sklearn
from sklearn import ensemble as sk_ensemble
from sklearn.tree import DecisionTreeRegressor as SkDecisionTreeRegressor

from mlxlearn import ensemble
from mlxlearn.tree import DecisionTreeRegressor

SKLEARN = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
# Around the limits of the searches (3, 24, 64, 128 and 256 features), and widths that leave zero to
# three features for the last vector.
WIDTHS = [1, 2, 3, 4, 5, 8, 10, 17, 24, 25, 39, 64, 65, 100, 128, 129, 200, 256, 257]
TREE_ARRAYS = ("children_left", "children_right", "feature", "threshold", "impurity", "value")


def assert_same_forest(name, X, y, weight=None, **params):
    ours = getattr(ensemble, name)(**params).fit(X, y, weight)
    reference = getattr(sk_ensemble, name)(**params).fit(X, y, weight)
    for number, (tree, other) in enumerate(zip(ours.estimators_, reference.estimators_, strict=True)):
        for array in TREE_ARRAYS:
            np.testing.assert_array_equal(
                getattr(tree.tree_, array), getattr(other.tree_, array), f"tree {number} {array} {params}"
            )
    return ours, reference


def table(rows, columns, kind="continuous", seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, columns))
    if kind == "rounded":  # ties, and zeros of both signs
        X = np.round(X, 1)
    elif kind == "levels":  # few distinct values, which are coded in bytes
        X = np.round(X * 4)
    elif kind == "missing":
        X[rng.random(X.shape) < 0.05] = np.nan
    first = np.nan_to_num(X[:, [0, columns // 2, columns - 1]])
    return X.astype(np.float32), first @ [1.0, 0.7, -0.5] + 0.3 * rng.normal(size=rows)


def targets(y, kind):
    """The target and the sample weights of one kind."""
    rows = len(y)
    if kind == "whole":
        return np.round(4 * y), None
    if kind == "outputs":
        return np.stack([y, np.abs(y), np.roll(y, 1)], axis=1)[:, : 2 + rows % 2], None
    return y, np.random.default_rng(rows).uniform(0.5, 2, rows) if kind == "weights" else None


@pytest.mark.parametrize("target", ["fractional", "whole", "outputs", "weights"])
@pytest.mark.parametrize("columns", WIDTHS)
@pytest.mark.parametrize("name", ["RandomForestRegressor", "ExtraTreesRegressor"])
def test_every_width_and_share_of_drawn_features(name, columns, target):
    for rows, kind in ((90, "continuous"), (401, "rounded"), (700, "continuous")):
        X, y = table(rows, columns, kind)
        y, weight = targets(y, target)
        for max_features in (1.0, 0.6, 0.3, 0.1, 1):
            assert_same_forest(name, X, y, weight, n_estimators=2, max_features=max_features,
                               random_state=rows, n_jobs=1)


@pytest.mark.parametrize("kind", ["levels", "missing"])
@pytest.mark.parametrize("target", ["fractional", "whole", "outputs", "weights"])
@pytest.mark.parametrize("name", ["RandomForestRegressor", "ExtraTreesRegressor"])
def test_coded_and_missing_values_at_every_width(name, target, kind):
    if kind == "missing" and SKLEARN < (1, 9):
        pytest.skip("earlier trees with missing values differ (docs/support_matrix.md)")
    for columns in WIDTHS:
        X, y = table(500, columns, kind, seed=columns)
        y, weight = targets(y, target)
        for max_features in (1.0, 0.3):
            assert_same_forest(name, X, y, weight, n_estimators=2, max_features=max_features,
                               bootstrap=False, random_state=columns, n_jobs=1)


@pytest.mark.parametrize("target", ["fractional", "whole", "outputs"])
@pytest.mark.parametrize("kind", ["continuous", "rounded", "levels", "missing"])
def test_large_random_nodes_split_by_one_or_several_workers(kind, target):
    if kind == "missing" and SKLEARN < (1, 9):
        pytest.skip("earlier trees with missing values differ (docs/support_matrix.md)")
    # Nodes above 65,536 rows use wider row numbers.
    for rows, columns in ((5000, 4), (5000, 14), (5000, 33), (5000, 70), (70_000, 6), (70_000, 41)):
        X, y = table(rows, columns, kind)
        y, _ = targets(y, target)
        for jobs in (1, 4):
            assert_same_forest("ExtraTreesRegressor", X, y, n_estimators=1, max_depth=5, random_state=rows,
                               n_jobs=jobs)


# Seeds of trees with a threshold of zero that a random draw put onto the smallest value of a
# column with zeros of both signs, which happens once in about a billion draws. scikit-learn
# keeps the sign of the first of them.
RARE_DRAWS = [
    (4, 0.7, False, "fractional", (15885153, 26844367, 31444023)),
    (4, 0.7, False, "outputs", (26844367,)),
    (6, 0.7, True, "fractional", (18976706, 39249595)),
    (6, 0.7, True, "outputs", (25342971, 36597454, 41757851)),
    (6, 0.7, True, "weights", (41470080,)),
    (80, 0.9, False, "weights", (8432153,)),
]


@pytest.mark.parametrize("columns,zeros,levels,target,seeds", RARE_DRAWS)
def test_the_sign_of_a_zero_threshold(columns, zeros, levels, target, seeds):
    for seed in seeds:
        rng = np.random.default_rng(seed)
        shape = (1500, columns)
        X = np.where(rng.uniform(size=shape) < zeros, np.where(rng.uniform(size=shape) < 0.5, -0.0, 0.0),
                     rng.uniform(size=shape))
        if levels:
            X = np.where(X == 0, X, np.ceil(X * 40) / 4)
        X = X.astype(np.float32)
        y = X[:, :4] @ np.arange(1, 5) + 0.3 * rng.normal(size=len(X))
        weight = None
        if target == "outputs":
            y = np.stack([y, X[:, 0] - y], 1)
        elif target == "weights":
            weight = rng.uniform(0.5, 2, len(X))
        ours, reference = assert_same_forest("ExtraTreesRegressor", X, y, weight, n_estimators=1, random_state=seed)
        threshold = reference.estimators_[0].tree_.threshold
        zero = (threshold == 0) & (reference.estimators_[0].tree_.feature >= 0)
        assert zero.any()
        np.testing.assert_array_equal(np.signbit(ours.estimators_[0].tree_.threshold[zero]), np.signbit(threshold[zero]))


def test_a_zero_threshold_from_the_last_draw():
    # From this seed the splitter takes feature 7 of 32 first and then draws 2**31 - 1, which gives the largest value.
    # scikit-learn replaces it by the smallest one, here the first of zeros with both signs.
    class Seed(np.random.RandomState):
        def randint(self, *args, **kwargs):
            return 1543202690

    rng = np.random.default_rng(0)
    zeros = 0
    for _ in range(20):
        X = np.where(rng.random((64, 32)) < 0.4, rng.choice([0.0, -0.0], (64, 32)), rng.uniform(0.1, 1, (64, 32)))
        X = X.astype(np.float32)
        y = np.stack([10 * (X[:, 7] != 0) + 0.01 * rng.normal(size=64), rng.normal(size=64)], 1)
        ours, reference = (
            estimator(splitter="random", max_depth=3, random_state=Seed()).fit(X, y).tree_.threshold
            for estimator in (DecisionTreeRegressor, SkDecisionTreeRegressor)
        )
        zeros += reference[0] == 0
        np.testing.assert_array_equal(ours, reference)
        np.testing.assert_array_equal(np.signbit(ours), np.signbit(reference))
    assert zeros > 5
