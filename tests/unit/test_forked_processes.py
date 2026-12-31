"""What a process forked from one that had used MLX can still do."""

from __future__ import annotations

import os
import subprocess
import sys
import threading

import pytest

from mlxlearn._common import threads
from mlxlearn.exceptions import DeviceError
from mlxlearn.tree import _structure


def test_the_blas_switch_is_only_used_after_a_fork(monkeypatch):
    calls = []

    class Accelerate:
        def __init__(self, path):
            self.BLASSetThreading = calls.append

    monkeypatch.setattr(threads.ctypes, "CDLL", Accelerate)
    monkeypatch.setattr(threads, "_local", threading.local())
    threads.serialize_blas_after_fork()
    assert calls == []
    monkeypatch.setattr(threads, "dispatch_lost", lambda: True)
    threads.serialize_blas_after_fork()
    threads.serialize_blas_after_fork()
    assert calls == [1]  # single-threaded, once for each thread


def test_forked_children_do_not_load_metal_extensions(monkeypatch):
    monkeypatch.setattr(_structure, "dispatch_lost", lambda: True)
    monkeypatch.setattr(_structure, "check_process", lambda what: (_ for _ in ()).throw(DeviceError(what)))
    monkeypatch.setattr(_structure, "load_extension", None)  # must not be reached
    assert _structure.metal_extension("_forest_metal", False, "forest") is None
    with pytest.raises(DeviceError, match="Metal forest execution"):
        _structure.metal_extension("_forest_metal", True, "forest")


CHILD = """
import contextlib, copy, os, pickle, signal, sys, warnings
import numpy as np
import mlx.core as mx
warnings.simplefilter("ignore")
from mlxlearn._common.config import tuning_context
from mlxlearn.cluster import KMeans
from mlxlearn.decomposition import PCA
from mlxlearn.exceptions import DeviceError
from mlxlearn.linear_model import Lasso, LogisticRegression, Ridge
from mlxlearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from mlxlearn.svm import SVC

rng = np.random.default_rng(0)
X = rng.normal(size=(9000, 40))
y = (X[:, 0] > 0).astype(int)
mx.eval(mx.ones((4,)) + 1)
models = [
    ("default", LogisticRegression()), ("default", Ridge()), ("default", Lasso(0.01)),
    ("default", PCA(3)), ("mlx", PCA(3)), ("default", SVC()), ("mlx", SVC()), ("default", KMeans(3, n_init=1)),
    ("default", KNeighborsClassifier()), ("cpu", KNeighborsClassifier()),
    ("default", RadiusNeighborsClassifier(6.0, outlier_label=0)),
    ("cpu", RadiusNeighborsClassifier(6.0, outlier_label=0)),
]

def scope(backend):
    return contextlib.nullcontext() if backend == "default" else tuning_context(force_backend=backend)

def use(model):
    return (model.transform if isinstance(model, PCA) else model.predict)(X[:300])

for backend, model in models:
    with scope(backend):
        expected = use(model.fit(X, y))
        payload = pickle.dumps(model)
    for action in ("use", "pickle", "unpickle", "copy settings", "refit"):
        read, write = os.pipe()
        child = os.fork()
        if not child:
            signal.alarm(30)
            try:
                with scope(backend):
                    if action == "use":
                        result = "ok" if np.array_equal(use(model), expected) else "WRONG"
                    elif action == "pickle":
                        result = "ok" if pickle.dumps(model) else "EMPTY"
                    elif action == "unpickle":
                        result = "ok" if type(pickle.loads(payload)) is type(model) else "WRONG"
                    elif action == "copy settings":
                        blank = type(model)(**model.get_params())
                        again = pickle.loads(pickle.dumps(copy.deepcopy(blank)))
                        result = "ok" if str(again) == str(blank) else "WRONG"
                    else:
                        again = use(type(model)(**model.get_params()).fit(X, y))
                        result = "ok" if np.allclose(again, expected, atol=1e-4) else "WRONG"
            except DeviceError as error:
                result = "advice" if "'spawn'" in str(error) else f"UNCLEAR {error}"
            except BaseException as error:
                result = f"{type(error).__name__} {error}"
            os.write(write, result.encode())
            os._exit(0)
        os.close(write)
        status = os.waitpid(child, 0)[1]
        result = os.read(read, 1000).decode() if not status else f"STATUS {status}"
        os.close(read)
        print(backend, type(model).__name__, action, result, sep=",")
"""

#: What a child may do with a model of its parent: use, pickle, unpickle, copy (without the fit) and refit it.
AFTER_FORK = {
    ("default", "LogisticRegression"): ("ok", "ok", "ok", "ok", "advice"),
    ("default", "Ridge"): ("advice", "ok", "ok", "ok", "advice"),
    ("default", "Lasso"): ("advice", "ok", "ok", "ok", "advice"),
    ("default", "PCA"): ("ok", "ok", "ok", "ok", "ok"),
    ("mlx", "PCA"): ("ok", "ok", "ok", "ok", "advice"),
    ("default", "SVC"): ("ok", "ok", "ok", "ok", "ok"),
    ("mlx", "SVC"): ("ok", "ok", "ok", "ok", "advice"),
    ("default", "KMeans"): ("advice", "advice", "advice", "ok", "advice"),
    ("default", "KNeighborsClassifier"): ("advice", "advice", "ok", "ok", "ok"),
    ("cpu", "KNeighborsClassifier"): ("ok", "ok", "ok", "ok", "ok"),
    ("default", "RadiusNeighborsClassifier"): ("advice", "advice", "ok", "ok", "ok"),
    ("cpu", "RadiusNeighborsClassifier"): ("ok", "ok", "ok", "ok", "ok"),
}


@pytest.mark.skipif(sys.platform != "darwin" or not hasattr(os, "fork"), reason="macOS forks")
def test_a_forked_child_works_or_gives_advice():
    """MLX, Metal and threaded BLAS crash there. No estimator may take that path."""
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", CHILD],
                            capture_output=True, text=True, timeout=240)
    seen = {}
    for line in result.stdout.splitlines():
        backend, name, action, outcome = line.split(",", 3)
        seen.setdefault((backend, name), []).append(outcome)
    assert {key: tuple(value) for key, value in seen.items()} == AFTER_FORK, result.stderr[-2000:]
