"""New row counts and new parameter values must not compile new Metal kernels.

Every distinct set of template values of a ``metal_kernel`` is compiled on first
use, which takes about 30 ms, and so is every Python number that reaches a function
under ``mx.compile``. Sizes that change from fit to fit are therefore read from the
arrays' shapes or passed as inputs, and parameters are passed as arrays.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import mlx.core as mx
import pytest

from mlxlearn_common._mlx import mlx_release

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal"),
]

SCRIPT = r"""
import functools, json, warnings
import mlx.core as mx

used, sources, traced = set(), {}, []
create, compile_function = mx.fast.metal_kernel, mx.compile

def recording_kernel(**arguments):
    kernel, name = create(**arguments), arguments["name"]
    text = arguments.get("header", "") + arguments["source"]

    def call(*args, **kwargs):
        key = name + str(sorted((k, str(v)) for k, v in kwargs.get("template") or ()))
        used.add(key)
        sources.setdefault(key, set()).add(text)
        return kernel(*args, **kwargs)

    return call

def recording_compile(function=None, *args, **kwargs):
    if function is None:
        return lambda inner: recording_compile(inner, *args, **kwargs)

    @functools.wraps(function)
    def body(*inputs, **options):
        traced.append(f"{function.__module__}.{function.__qualname__}")
        return function(*inputs, **options)

    return compile_function(body, *args, **kwargs)

# Before mlxlearn creates its kernels and compiled functions.
mx.fast.metal_kernel, mx.compile = recording_kernel, recording_compile

import numpy as np
from mlxlearn import cluster, decomposition, ensemble, linear_model, neighbors, svm
from mlxlearn._common.config import tuning_context
from mlxlearn._kernels.ridge_cg_fast import prepare_cg
from mlxlearn._kernels.ridge_gram import _skinny_cross, _wide_hvp

warnings.simplefilter("ignore")
random = np.random.default_rng(0)

def data(rows, columns):
    X = random.standard_normal((rows, columns)).astype(np.float32)
    return X, (np.abs(X[:, 0]) * 3).astype(int) % 4, X[:, 1] + X[:, 2]

def estimator(model, columns, *methods, regression=False, binary=False):
    def run(rows):
        X, classes, targets = data(rows, columns)
        model.fit(X, targets if regression else classes > 1 if binary else classes)
        for method in methods:
            getattr(model, method)(X[: rows // 3])
    return run

def ridge_kernels(rows):
    X, _, y = data(rows, 512)
    y = mx.array(y[:, None])
    for dual in (False, True):
        mx.eval(prepare_cg(X, y, X.mean(0, dtype=np.float64), None, dual))
    x = mx.array(X)
    mx.eval(_skinny_cross(x[:, :200], y), _wide_hvp(x, x[:1].T, mx.array([[1.0]])))

CASES = {
    "neighbors, narrow": estimator(neighbors.KNeighborsClassifier(), 12, "predict", "predict_proba", "kneighbors"),
    "neighbors, wide": estimator(neighbors.KNeighborsClassifier(20, weights="distance"), 100, "predict", "predict_proba"),
    "neighbors, many": estimator(neighbors.KNeighborsClassifier(70), 40, "predict"),
    "logistic, two classes": estimator(linear_model.LogisticRegression(max_iter=20), 30, "predict_proba", binary=True),
    "logistic, wide": estimator(linear_model.LogisticRegression(max_iter=20), 600, "predict", binary=True),
    "logistic, four classes": estimator(linear_model.LogisticRegression(max_iter=20), 30, "predict"),
    "least squares": estimator(linear_model.LinearRegression(), 256, "predict", regression=True),
    "ridge": estimator(linear_model.Ridge(), 256, "predict", regression=True),
    "ridge, iterative": ridge_kernels,
    "lasso": estimator(linear_model.Lasso(0.1), 256, "predict", regression=True),
    "svc": estimator(svm.SVC(), 40, "predict", "decision_function"),
    "k-means": estimator(cluster.KMeans(8, n_init=1, random_state=0), 20, "predict", "transform"),
    "k-means, many": estimator(cluster.KMeans(150, n_init=1, random_state=0), 20, "predict"),
    "e-means": estimator(cluster.EMeans(64, random_state=0), 20, "predict"),
    "e-means, cost": estimator(cluster.EMeans(64, revival="cost", random_state=0), 20, "predict"),
    "e-means, bfloat16": estimator(cluster.EMeans(256, revival="cost", precision="bfloat16", random_state=0), 64, "predict"),
    "e-means, spherical": estimator(cluster.EMeans(64, revival="cost", spherical=True, random_state=0), 20, "predict"),
    "o-means": estimator(cluster.OMeans(256, random_state=0), 20, "predict"),
    "o-means, cost": estimator(cluster.OMeans(256, revival="cost", precision="bfloat16", random_state=0), 64, "predict"),
    "pca": estimator(decomposition.PCA(5), 40, "transform", "score_samples"),
    "pca, randomized": estimator(decomposition.PCA(5, svd_solver="randomized", random_state=0), 300, "transform"),
    "forest": estimator(ensemble.RandomForestClassifier(8, max_depth=6, random_state=0), 20, "predict", "predict_proba"),
}
PARAMETERS = {  # estimator, columns, parameter, values
    "logistic, C": (linear_model.LogisticRegression(max_iter=20), 30, "C", (1.0, 0.37)),
    "logistic, tol": (linear_model.LogisticRegression(max_iter=20), 30, "tol", (1e-4, 3e-3)),
    "logistic, wide, C": (linear_model.LogisticRegression(max_iter=20), 600, "C", (1.0, 0.37)),
    "ridge, alpha": (linear_model.Ridge(), 256, "alpha", (1.0, 0.37)),
    "svc, C": (svm.SVC(), 40, "C", (1.0, 0.37)),
    "svc, gamma": (svm.SVC(), 40, "gamma", (0.1, 0.037)),
    "k-means, seed": (cluster.KMeans(8, n_init=1), 20, "random_state", (0, 1)),
    "k-means, tol": (cluster.KMeans(8, n_init=1, random_state=0), 20, "tol", (1e-4, 3e-3)),
    "pca, components": (decomposition.PCA(5), 40, "n_components", (5, 6)),
}
report, changed = {}, {}
with tuning_context(force_backend="mlx"):
    for label, run in CASES.items():
        # The first two sizes also collect variants such as a last, shorter block.
        for rows in (3011, 4099):
            run(rows)
        known = set(used)
        run(5003)
        report[label] = sorted(used - known)
    for label, (model, columns, name, (first, second)) in PARAMETERS.items():
        X, classes, targets = data(3011, columns)
        for binary in (True, False):
            y = targets if label.startswith("ridge") else classes > 1 if binary else classes
            model.set_params(**{name: first}).fit(X, y)
            known, traces = set(used), len(traced)
            model.set_params(**{name: second}).fit(X, y)
            changed.setdefault(label, []).extend(sorted(used - known) + traced[traces:])
print(json.dumps({"new": {k: v for k, v in report.items() if v}, "kernels": len(used),
                  "changed": {k: v for k, v in changed.items() if v}, "traced": len(traced),
                  "ambiguous": [key for key, texts in sources.items() if len(texts) > 1]}))
"""


@pytest.fixture(scope="module")
def report():
    result = subprocess.run([sys.executable, "-c", SCRIPT], env=os.environ, text=True,
                            capture_output=True, timeout=300)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def test_a_new_row_count_compiles_no_kernels(report):
    assert report["kernels"] > 20  # the recording works
    assert report["new"] == {}


def test_a_new_parameter_value_compiles_nothing(report):
    if mlx_release() >= (0, 29, 3):  # earlier releases run these functions uncompiled
        assert report["traced"] > 20
    assert report["changed"] == {}


def test_a_kernel_name_has_one_source(report):
    # MLX compiles a name again whenever its source differs from the last one.
    assert report["ambiguous"] == []
