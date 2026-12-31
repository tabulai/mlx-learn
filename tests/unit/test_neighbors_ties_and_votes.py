"""Neighbor searches on tied data, votes with many labels, and queries that leave their own row out."""

import io
import subprocess
import sys
import textwrap
import time
import warnings

import mlx.core as mx
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import neighbors as stock

from mlxlearn import config_context, get_backend_diagnostics, neighbors
from mlxlearn.patching import _estimators as patched

needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


# --- ties, votes and queries for the training rows
@pytest.mark.gpu
@needs_metal
@pytest.mark.parametrize("n_classes,k", [(40, 32), (40, 33), (40, 64), (600, 64), (40, 65), (40, 300)])
def test_tied_labels_go_to_the_lowest_class(n_classes, k):
    from mlxlearn_device._neighbors_votes import class_predictions

    rng = np.random.default_rng(5)
    targets = rng.integers(n_classes, size=1000, dtype=np.int32)
    indices = np.argsort(rng.random((600, 1000)), axis=1)[:, :k].astype(np.int32)
    votes = np.zeros((600, n_classes), int)
    np.add.at(votes, (np.arange(600)[:, None], targets[indices]), 1)
    with mx.stream(mx.gpu):
        winners = np.asarray(class_predictions(mx.array(indices), mx.array(targets), n_classes))
    np.testing.assert_array_equal(winners, votes.argmax(axis=1))


@pytest.mark.parametrize("device", ["auto", "cpu", pytest.param("gpu", marks=[pytest.mark.gpu, needs_metal])])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("n", [150, 600])
def test_predictions_for_the_training_rows_leave_each_row_out(device, weights, n):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(n, 6)).astype(np.float32), rng.integers(0, 3, n)
    for name, target in (("KNeighborsClassifier", y), ("KNeighborsRegressor", X[:, 0] + y)):
        with config_context(device=device):
            ours = getattr(neighbors, name)(n_neighbors=1, weights=weights).fit(X, target)
            actual = ours.predict(None)
        expected = getattr(stock, name)(n_neighbors=1, weights=weights).fit(X, target).predict(None)
        np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_the_twin_keeps_parameters_that_scikit_learn_reads_in_fit():
    rng = np.random.default_rng(0)
    X = (rng.normal(size=(300, 20)) * (rng.random((300, 20)) < 0.5)).astype(np.float32)
    ours, theirs = (module.NearestNeighbors().fit(X) for module in (patched, stock))
    with config_context(fallback_policy="silent"):
        results = [model.set_params(metric="manhattan", p=1).kneighbors(sp.csr_matrix(X[:9] + 1)) for model in (ours, theirs)]
    for actual, expected in zip(*results, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-6)


# --- the search on the host
@pytest.mark.parametrize("kind,k", [("onehot", 20), ("constant", 5), ("lattice", 300)])
def test_tied_data_do_not_leave_vectorized_code_on_the_host(monkeypatch, kind, k):
    from mlxlearn._kernels.neighbors_cpu import CPUIndex

    rng = np.random.default_rng(0)
    X = {"onehot": np.eye(300, dtype=np.float32)[rng.integers(0, 300, 3000)], "constant": np.ones((3000, 40), np.float32),
         "lattice": rng.integers(0, 4, (3000, 5)).astype(np.float32) / 4}[kind]
    Q = X[:20] * (2 if kind == "constant" else 1)

    def fail(*args):
        raise AssertionError("one row at a time")

    monkeypatch.setattr(CPUIndex, "_exact_order", fail)
    with config_context(device="cpu"):
        distances, indices = neighbors.NearestNeighbors(n_neighbors=k).fit(X).kneighbors(Q)
    exact = ((Q[:, None].astype(np.float64) - X[None]) ** 2).sum(axis=2)
    expected = np.argsort(exact, axis=1, kind="stable")[:, :k]
    np.testing.assert_array_equal(indices, expected)
    np.testing.assert_array_equal(distances, np.sqrt(np.take_along_axis(exact, expected, axis=1)))


@pytest.mark.gpu
@needs_metal
def test_tiny_queries_near_zero_rows_keep_their_distance():
    X = np.zeros((40, 3), np.float32)
    X[20:] = 1
    for value in (1e-25, 3e-22, 1e-40):
        Q = np.zeros((5, 3), np.float32)
        Q[1:, 0] = value
        with config_context(device="gpu"):
            distances = neighbors.NearestNeighbors(n_neighbors=2).fit(X).kneighbors(Q)[0]
        np.testing.assert_allclose(distances[1:], np.float64(np.float32(value)), rtol=1e-6)
        assert not distances[0].any()


@pytest.mark.gpu
@needs_metal
def test_votes_over_thousands_of_neighbors_take_linear_time():
    from mlxlearn_device._neighbors_votes import class_predictions, class_probabilities

    rng = np.random.default_rng(0)
    targets, indices = mx.array(rng.integers(0, 40, 8000, dtype=np.int32)), mx.array(np.tile(rng.permutation(8000).astype(np.int32), (32, 1)))
    mx.eval(targets, indices)
    best = {}
    for function in (class_probabilities, class_predictions):
        times = []
        for _ in range(4):
            start = time.perf_counter()
            mx.eval(function(indices, targets, 40))
            times.append(time.perf_counter() - start)
        best[function] = min(times[1:])
    assert best[class_predictions] < 10 * best[class_probabilities], best


def test_half_precision_labels_raise_no_warning():
    X = np.arange(12, dtype=np.float32)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = neighbors.KNeighborsClassifier(n_neighbors=1).fit(X, np.repeat(np.float16([0, 1, 2]), 4))
    np.testing.assert_array_equal(model.classes_, np.float16([0, 1, 2]))


def test_automatic_searches_with_more_than_4096_features_use_the_host():
    X = np.random.default_rng(0).normal(size=(300, 4097)).astype(np.float32)
    model = neighbors.NearestNeighbors(n_neighbors=7).fit(X)
    model.kneighbors(X[:40])
    assert model.last_query_backend_ == "cpu"


def test_saved_models_hold_the_training_matrix_once():
    joblib = pytest.importorskip("joblib")
    X = np.random.default_rng(0).normal(size=(3000, 40)).astype(np.float32)
    model = neighbors.KNeighborsRegressor().fit(X, X[:, 0])
    file = io.BytesIO()
    joblib.dump(model, file)
    assert file.tell() < 1.2 * X.nbytes
    file.seek(0)
    np.testing.assert_array_equal(joblib.load(file).predict(X[:20]), model.predict(X[:20]))


def test_scikit_learn_functions_that_search_neighbors_work_after_patching():
    """Both used float32 distances where they need float64: wrong scores, and a TypeError."""
    code = """
        import numpy as np, mlxlearn, warnings
        from sklearn import neighbors
        from sklearn.datasets import load_iris, make_swiss_roll
        from sklearn.feature_selection import _mutual_info
        from sklearn.manifold import _locally_linear
        warnings.simplefilter("ignore")
        X, y = load_iris(return_X_y=True)
        roll = make_swiss_roll(200, random_state=0)[0]

        def run():
            embedding = _locally_linear.LocallyLinearEmbedding(n_neighbors=12, eigen_solver="dense")
            return _mutual_info.mutual_info_classif(X, y, random_state=0), embedding.fit(roll).reconstruction_error_

        expected = run()
        mlxlearn.patch_sklearn()
        # As if both modules were imported only now.
        _mutual_info.NearestNeighbors = _locally_linear.NearestNeighbors = neighbors.NearestNeighbors
        for ours, theirs in zip(run(), expected):
            np.testing.assert_array_equal(ours, theirs)
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True, timeout=120)


@pytest.mark.parametrize("module, handed_over", [
    ("sklearn.manifold._t_sne", False), ("sklearn.manifold._isomap", False), ("__main__", False),
    ("sklearn.manifold._locally_linear", True), ("sklearn.feature_selection._mutual_info", True),
])
def test_other_callers_keep_the_patched_search(module, handed_over):
    X = np.random.default_rng(0).normal(size=(3000, 20)).astype(np.float32)
    names = {"__name__": module, "NearestNeighbors": patched.NearestNeighbors, "X": X}
    exec("model = NearestNeighbors().fit(X)", names)
    assert (get_backend_diagnostics()[-1].backend == "sklearn") is handed_over
