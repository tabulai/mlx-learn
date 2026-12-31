"""Single trees where the native engines used to leave scikit-learn's path.

Weighted fits, minimum leaf weights and the split tolerance decide which nodes
scikit-learn searches, and each search advances its random stream, so one missed
search changes the rest of the tree.
"""

from __future__ import annotations

import os
import subprocess
import sys
from functools import partial
from textwrap import dedent

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.exceptions import DataConversionWarning
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier

from mlxlearn import config_context
from mlxlearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from mlxlearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

FIELDS = (
    "children_left", "children_right", "feature", "threshold",
    "impurity", "n_node_samples", "weighted_n_node_samples", "value",
)  # fmt: skip


def _assert_same_fit(X, y, sample_weight=None, **params):
    ours = DecisionTreeClassifier(**params).fit(X, y, sample_weight=sample_weight)
    stock = SkDecisionTreeClassifier(**params).fit(X, y, sample_weight=sample_weight)
    for name in FIELDS:
        np.testing.assert_array_equal(
            getattr(ours.tree_, name), getattr(stock.tree_, name), err_msg=name
        )


@pytest.mark.parametrize("class_weight", [None, "balanced"])
def test_uneven_weights_match_sklearn(class_weight):
    X, y = load_breast_cancer(return_X_y=True)
    sample_weight = None if class_weight else np.random.default_rng(0).random(len(y))
    _assert_same_fit(
        X.astype(np.float32), y, sample_weight, class_weight=class_weight, random_state=0
    )


def test_min_weight_fraction_leaf_searches_the_same_nodes():
    # Many tied features: a node skipped by mistake shifts every later feature draw.
    for seed in range(150):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(12, 60))
        X = rng.integers(0, 3, (n, 6)).astype(np.float32)
        y = rng.integers(0, 3, n)
        fraction = float(rng.choice([0.03, 0.07, 0.11, 0.17]))
        _assert_same_fit(X, y, min_weight_fraction_leaf=fraction, random_state=seed)


@pytest.mark.parametrize("scale", [1e-3, 1e-6, 1e-40])
def test_split_tolerance_follows_the_installed_sklearn(scale):
    # Before 1.8, scikit-learn splits any two distinct values; later releases need a gap above 1e-7.
    rng = np.random.default_rng(0)
    X = (rng.standard_normal((400, 4)) * scale).astype(np.float32)
    _assert_same_fit(X, (X[:, 0] + X[:, 1] > 0).astype(int), random_state=0)


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(DecisionTreeRegressor, id="tree"),
        pytest.param(partial(RandomForestRegressor, 1, bootstrap=False), id="forest"),
        pytest.param(partial(ExtraTreesRegressor, 1), id="extra"),
    ],
)
@pytest.mark.parametrize("ccp_alpha", [1e-3, 1e-2])
def test_pruning_an_order_free_tree_keeps_it_valid(make, ccp_alpha):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3000, 5)).astype(np.float32)
    y = np.sin(3 * X[:, 0]) + 0.1 * rng.standard_normal(3000)
    with config_context(exact_parity=False, device="cpu"):
        model = make(ccp_alpha=ccp_alpha, random_state=0).fit(X, y)
    tree = getattr(model, "estimators_", [model])[0].tree_
    split = np.flatnonzero(tree.children_left != -1)
    left, right = tree.children_left[split], tree.children_right[split]
    np.testing.assert_array_equal(np.sort(np.append(left, right)), np.arange(1, tree.node_count))
    np.testing.assert_array_equal(
        tree.n_node_samples[split], tree.n_node_samples[left] + tree.n_node_samples[right]
    )
    leaves = tree.apply(X)
    means = np.bincount(leaves, y, tree.node_count) / np.maximum(
        np.bincount(leaves, minlength=tree.node_count), 1
    )
    np.testing.assert_allclose(model.predict(X), means[leaves], rtol=0, atol=1e-9)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("parent", ["tree", "numpy"])
def test_forked_child_can_fit_and_predict(parent):
    # libdispatch cannot be used in a child whose parent used it, also through NumPy's BLAS.
    script = dedent("""
        import os, signal, sys
        import numpy as np
        from mlxlearn import config_context
        from mlxlearn.ensemble import RandomForestRegressor
        from mlxlearn.tree import DecisionTreeClassifier

        rng = np.random.default_rng(0)
        X = rng.standard_normal((40_000, 10)).astype(np.float32)
        y = (X[:, 0] > 0).astype(int)

        def work():
            with config_context(device="cpu"):
                tree = DecisionTreeClassifier(max_depth=5, random_state=0).fit(X, y)
                RandomForestRegressor(2, max_depth=5, random_state=0).fit(X, X[:, 1]).predict(X)
                return tree.predict(X)

        if sys.argv[1] == "tree":
            work()
        else:
            square = rng.standard_normal((1500, 1500))
            square @ square
        child = os.fork()
        if child == 0:
            signal.alarm(20)
            work()
            os._exit(0)
        _, status = os.waitpid(child, 0)
        sys.exit(os.waitstatus_to_exitcode(status) != 0)
    """)
    subprocess.run([sys.executable, "-c", script, parent], check=True, timeout=60)


def test_tree_attributes_and_column_targets_match_sklearn():
    X, y = load_breast_cancer(return_X_y=True)
    ours = DecisionTreeClassifier(random_state=0, ccp_alpha=1e-3)
    stock = SkDecisionTreeClassifier(random_state=0, ccp_alpha=1e-3).fit(X, y[:, None])
    with pytest.warns(DataConversionWarning):  # the class declares a single output
        ours.fit(X, y[:, None])
    for name in ("capacity", "max_n_classes", "n_leaves", "max_depth", "node_count"):
        assert getattr(ours.tree_, name) == getattr(stock.tree_, name), name
    np.testing.assert_array_equal(ours.tree_.missing_go_to_left, stock.tree_.missing_go_to_left)
    np.testing.assert_array_equal(ours.predict(X), stock.predict(X))
