"""Trees and forests that are subclassed, edited after a fit, pruned or weighted, against scikit-learn."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import sklearn.ensemble
import sklearn.tree
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import cross_val_score
from sklearn.utils.fixes import parse_version

import mlxlearn.ensemble
import mlxlearn.tree
from mlxlearn import config_context
from mlxlearn.ensemble import _forest

ARRAYS = ("children_left", "children_right", "feature", "threshold", "value", "impurity", "weighted_n_node_samples")
FORESTS = ["RandomForestClassifier", "ExtraTreesClassifier", "RandomForestRegressor", "ExtraTreesRegressor"]


def _data(rows=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, 5)).astype(np.float32)
    signal = X[:, 0] + rng.normal(size=rows)
    return X, signal, (signal > 0).astype(int), rng.uniform(0.1, 3, rows)


def _assert_same_tree(ours, theirs):
    for name in ARRAYS:
        np.testing.assert_array_equal(getattr(ours.tree_, name), getattr(theirs.tree_, name), err_msg=name)


def _subclasses(tree):
    class Tagged(tree.DecisionTreeClassifier):
        """One parameter more, and not all of the others."""

        def __init__(self, tag="a", *, criterion="gini", max_depth=None, class_weight=None, random_state=0):
            super().__init__(criterion=criterion, max_depth=max_depth, class_weight=class_weight,
                             random_state=random_state)
            self.tag = tag

    class Shallow(tree.DecisionTreeClassifier):
        """No parameter under its own name."""

        def __init__(self, depth=3):
            super().__init__(max_depth=depth, random_state=0)
            self.depth = depth

    class Balanced(tree.DecisionTreeClassifier):
        def __init__(self, max_depth=4, random_state=0):
            super().__init__(max_depth=max_depth, random_state=random_state, class_weight="balanced")

    class Scaled(tree.DecisionTreeRegressor):
        def __init__(self, scale=2.0, max_depth=4, random_state=0):
            super().__init__(max_depth=max_depth, random_state=random_state)
            self.scale = scale

        def fit(self, X, y, sample_weight=None):
            return super().fit(X, y * self.scale, sample_weight)

    return {"Tagged": Tagged, "Shallow": Shallow, "Balanced": Balanced, "Scaled": Scaled}


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("name", ["Tagged", "Shallow", "Balanced", "Scaled"])
def test_subclasses_fit_the_trees_of_the_same_subclass_of_scikit_learn(name, weighted):
    X, signal, y, weights = _data()
    target, weights = signal if name == "Scaled" else y, weights if weighted else None
    ours, theirs = _subclasses(mlxlearn.tree)[name](), _subclasses(sklearn.tree)[name]()
    ours, theirs = (clone(model).fit(X, target, sample_weight=weights) for model in (ours, theirs))
    _assert_same_tree(ours, theirs)
    assert ours.get_params() == theirs.get_params()
    np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))


def test_subclasses_work_inside_other_estimators():
    X, _, y, _ = _data()
    scores = []
    for tree in (mlxlearn.tree, sklearn.tree):
        classes = _subclasses(tree)
        boosted = AdaBoostClassifier(classes["Shallow"](1), n_estimators=5, random_state=0).fit(X, y)
        folds = cross_val_score(classes["Balanced"](), X, y, cv=3, error_score="raise")
        scores.append([boosted.score(X, y), *folds])
    assert scores[0] == scores[1]


@pytest.mark.parametrize("edit", ["shorten", "merge", "replace", "array"])
@pytest.mark.parametrize("before", ["query", "out-of-bag score", "nothing"])
@pytest.mark.parametrize("name", FORESTS)
def test_edited_members_are_used(name, before, edit):
    """The compiled form of the trees that a query leaves behind must not outlive them."""
    X, signal, y, _ = _data(300)
    target = y if name.endswith("Classifier") else signal
    options = {"n_estimators": 8, "bootstrap": True, "oob_score": before == "out-of-bag score"}
    results = []
    for library in (mlxlearn.ensemble, sklearn.ensemble):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # few trees for an out-of-bag score
            model, other = (getattr(library, name)(random_state=s, **options).fit(X, target) for s in (0, 1))
        if before == "query":
            model.predict(X)
        if edit == "shorten":
            model.estimators_ = model.estimators_[:3]
        elif edit == "merge":
            model.estimators_ += other.estimators_
        elif edit == "replace":
            model.estimators_[0] = other.estimators_[0]
        else:
            model.estimators_ = np.array(model.estimators_, dtype=object)[[0, 2, 5]]
        model.n_estimators = len(model.estimators_)
        results.append([model.predict(X), model.apply(X), model.decision_path(X)[0].toarray(),
                        model.feature_importances_])
    for ours, theirs in zip(*results, strict=True):
        np.testing.assert_allclose(ours, theirs, rtol=1e-12)


@pytest.mark.parametrize("name", FORESTS)
def test_trees_of_scikit_learn_can_be_members(name):
    X, signal, y, _ = _data(300)
    target = y if name.endswith("Classifier") else signal
    ours, theirs = (getattr(library, name)(n_estimators=4, random_state=0).fit(X, target)
                    for library in (mlxlearn.ensemble, sklearn.ensemble))
    ours.estimators_ = list(theirs.estimators_)
    np.testing.assert_array_equal(ours.feature_importances_, theirs.feature_importances_)


@pytest.mark.parametrize("rows", [2000, 20_000])
@pytest.mark.parametrize("name", ["DecisionTreeRegressor", "RandomForestRegressor", "ExtraTreesRegressor"])
def test_trees_of_the_faster_engine_can_be_pruned(name, rows):
    """Columns of two levels: nodes that cannot be split any further used to have no impurity."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, (rows, 3)).astype(np.float32)
    y = X @ [1.0, 2.0, 0.5] + rng.normal(size=rows)
    kind = getattr(mlxlearn.tree if name.startswith("Decision") else mlxlearn.ensemble, name)
    options = {"random_state": 0} | ({} if name.startswith("Decision") else {"n_estimators": 3})
    found = []
    for exact in (True, False):
        with config_context(exact_parity=exact):
            model = kind(**options).fit(X, y)
            pruned = kind(ccp_alpha=0.05, **options).fit(X, y)
        tree = model if name.startswith("Decision") else model.estimators_[0]
        found.append((tree.cost_complexity_pruning_path(X, y).ccp_alphas, pruned.predict(X[:50])))
    for exact, fast in zip(*found, strict=True):
        np.testing.assert_allclose(fast, exact, rtol=1e-6, atol=1e-9)


@pytest.mark.skipif(parse_version(sklearn.__version__) < parse_version("1.9"), reason="weighted draws are new in 1.9")
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_weighted_bootstrap_draws_the_rows_of_scikit_learn(monkeypatch, dtype, native):
    """The probabilities have to be summed as scikit-learn sums them, or a few of a million draws differ."""
    if not native:
        monkeypatch.setattr(_forest, "_cpu_native", None)
    rows = 1_000_000 if native else 300_000
    X = np.random.default_rng(0).normal(size=(rows, 1)).astype(np.float32)
    y, weights = (X[:, 0] > 0).astype(int), np.full(rows, 0.1, dtype=dtype)
    weights[5] = 0.2
    options = {"n_estimators": 3, "max_depth": 1, "random_state": 0}
    ours, theirs = (library.RandomForestClassifier(**options).fit(X, y, sample_weight=weights)
                    for library in (mlxlearn.ensemble, sklearn.ensemble))
    for a, b in zip(ours.estimators_samples_, theirs.estimators_samples_, strict=True):
        np.testing.assert_array_equal(np.sort(a), np.sort(b))
    for a, b in zip(ours.estimators_, theirs.estimators_, strict=True):
        _assert_same_tree(a, b)


@pytest.mark.parametrize("name", ["RandomForestRegressor", "ExtraTreesRegressor"])
def test_importances_that_only_rounding_makes_nonzero(name):
    """The first splits of XOR tables gain nothing, so sums of importances can be tiny or negative."""
    table = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float32)
    for repeats in (3, 5, 7, 11):
        for low, high in ((0.2, 0.9), (-0.3, 0.3), (0.1, 0.4), (1.1, 1.7)):
            for depth in (1, 2):
                X = np.tile(table, (repeats, 1))
                y = np.where(X[:, 0] != X[:, 1], high, low)
                options = {"n_estimators": 5, "max_depth": depth, "bootstrap": False, "random_state": 0}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # scikit-learn divides by a sum of zero
                    ours, theirs = (getattr(library, name)(**options).fit(X, y).feature_importances_
                                    for library in (mlxlearn.ensemble, sklearn.ensemble))
                np.testing.assert_array_equal(ours, np.nan_to_num(theirs))
