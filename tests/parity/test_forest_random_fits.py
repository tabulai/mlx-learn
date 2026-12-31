"""Random data, parameters and weights: every tree equals scikit-learn's bit for bit.

The hand-written cases elsewhere cover known hazards. These fits combine data kinds,
parameters and weights that nobody thought of together; the seeds are fixed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import sklearn
from sklearn import ensemble as sk_ensemble
from sklearn import tree as sk_tree

from mlxlearn import ensemble, tree

SKLEARN = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
NAMES = ["DecisionTreeClassifier", "DecisionTreeRegressor", "RandomForestClassifier",
         "ExtraTreesClassifier", "RandomForestRegressor", "ExtraTreesRegressor"]
KINDS = ["continuous", "rounded", "binary", "mixed", "scaled", "sparse"]
if SKLEARN >= (1, 9):  # earlier trees with missing values differ (docs/support_matrix.md)
    KINDS.append("missing")


def _features(rng, rows, columns, kinds):
    X = rng.normal(size=(rows, columns))
    kind = rng.choice(kinds)
    if kind == "rounded":
        X = np.round(X * rng.integers(1, 40))
    elif kind == "binary":
        X = (X > 0).astype(float)
    elif kind == "mixed":
        X[:, ::2] = np.round(X[:, ::2])
        X[:, 0] = 1.0
    elif kind == "scaled":
        X = X * 10.0 ** rng.integers(-12, 12, columns)
    elif kind == "missing":
        X[rng.random(X.shape) < 0.1] = np.nan
    elif kind == "sparse":
        X = sp.csr_matrix(np.where(rng.random(X.shape) < 0.7, 0, np.round(X, 1)))
    return kind, X if kind == "sparse" else X.astype(rng.choice([np.float32, np.float64]))


def _targets(rng, X, name):
    first = X[:, 0].toarray().ravel() if sp.issparse(X) else np.nan_to_num(X[:, 0]).astype(float)
    rows, outputs = X.shape[0], 1 if name == "DecisionTreeClassifier" else int(rng.choice([1, 1, 2, 3]))
    if name.endswith("Classifier"):
        classes = int(rng.integers(2, 7))
        y = (rng.integers(0, classes, (rows, outputs)) + (first > 0)[:, None]) % classes
    else:
        y = first[:, None] / (np.abs(first).max() or 1) + rng.normal(size=(rows, outputs))
        y = rng.choice([1, 0]) * y if rng.random() < 0.1 else np.round(y, int(rng.choice([1, 3, 12])))
    return y[:, 0] if outputs == 1 else y


def _weights(rng, rows):
    kind = rng.choice(["none", "integer", "fractional", "zeros"])
    return {"none": None, "integer": rng.integers(1, 5, rows), "fractional": rng.random(rows) + 0.01,
            "zeros": np.where(rng.random(rows) < 0.2, 0.0, rng.random(rows))}[kind]


def _parameters(rng, name):
    values = {
        "max_depth": [None, None, 2, 7],
        "min_samples_split": [2, 2, 5, 0.05],
        "min_samples_leaf": [1, 1, 3, 0.02],
        "min_weight_fraction_leaf": [0.0, 0.0, 0.03],
        "min_impurity_decrease": [0.0, 0.0, 1e-3],
        "ccp_alpha": [0.0, 0.0, 1e-3],
    }
    if name != "DecisionTreeClassifier":  # its owned splitter reads every feature
        values["max_features"] = [None, "sqrt", 0.5]
    if name.endswith("Classifier"):
        values["class_weight"] = [None, None, "balanced"]
        if name != "DecisionTreeClassifier":
            values["criterion"] = ["gini", "entropy"]
    if not name.startswith("DecisionTree"):
        values |= {"n_estimators": [3], "bootstrap": [True, False], "n_jobs": [None, 2]}
    return {key: options[rng.integers(len(options))] for key, options in values.items()}


def _nodes(model):
    for member in getattr(model, "estimators_", [model]):
        nodes = member.tree_
        yield {name: np.asarray(getattr(nodes, name)) for name in (
            "children_left", "children_right", "feature", "threshold", "impurity",
            "n_node_samples", "weighted_n_node_samples", "value")}


@pytest.mark.parametrize("name", NAMES)
def test_random_fits_match_scikit_learn(name):
    ours, theirs = (getattr(a if hasattr(a, name) else b, name)
                    for a, b in ((tree, ensemble), (sk_tree, sk_ensemble)))
    kinds = [k for k in KINDS if name != "DecisionTreeClassifier" or k not in ("missing", "sparse")]
    for seed in range(100):
        rng = np.random.default_rng([seed, NAMES.index(name)])
        kind, X = _features(rng, int(rng.integers(5, 400)), int(rng.integers(1, 9)), kinds)
        y, weights = _targets(rng, X, name), _weights(rng, X.shape[0])
        parameters = _parameters(rng, name) | {"random_state": seed}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = theirs(**parameters).fit(X, y, sample_weight=weights)
            model = ours(**parameters).fit(X, y, sample_weight=weights)
        for a, b in zip(_nodes(model), _nodes(ref), strict=True):
            for field in a:
                np.testing.assert_array_equal(a[field], b[field], f"seed {seed}: {field}, {kind}, {parameters}")
