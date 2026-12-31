"""Patched k-neighbor estimators behave like the scikit-learn classes they replace."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import neighbors as stock

import mlxlearn
from mlxlearn import config_context
from mlxlearn import neighbors as direct
from mlxlearn.exceptions import CapabilityError, MLXLearnFallbackWarning, SparseInputError
from mlxlearn.patching import _estimators as patched

NAMES = ["KNeighborsClassifier", "KNeighborsRegressor", "NearestNeighbors"]


def _data(columns=20):
    rng = np.random.default_rng(3)
    X = (rng.normal(size=(300, columns)) * (rng.random((300, columns)) < 0.5)).astype(np.float32)
    return X, rng.integers(0, 3, 300), X[:40] + np.float32(0.25) * (X[:40] != 0)


def _outputs(model, Q):
    """Every query method the estimator has, as dense arrays."""
    distances, indices = model.kneighbors(Q)
    results = [distances, indices, model.kneighbors(Q, 3, return_distance=False),
               model.kneighbors_graph(Q, mode="distance").toarray()]
    return results + [getattr(model, name)(Q) for name in ("predict", "predict_proba")
                      if hasattr(model, name)]


def _assert_same(ours, theirs):
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs, strict=True):
        assert (a.shape, a.dtype) == (b.shape, b.dtype)
        np.testing.assert_allclose(a, b, rtol=0, atol=2e-6)


@pytest.fixture(autouse=True)
def silent_fallbacks():
    with config_context(fallback_policy="silent"):
        yield


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("params", [{}, {"algorithm": "brute", "n_neighbors": 4}], ids=["default", "brute"])
@pytest.mark.parametrize("form", [sp.csr_matrix, sp.csc_matrix, sp.csr_array])
def test_sparse_queries_work_as_in_scikit_learn(name, params, form):
    X, y, Q = _data()
    ours, theirs = (getattr(module, name)(**params).fit(X, y) for module in (patched, stock))
    dense = _outputs(ours, Q)
    _assert_same(_outputs(ours, form(Q)), _outputs(theirs, form(Q)))
    assert ours.last_query_backend_ == "sklearn"
    _assert_same(_outputs(ours, Q), dense)  # and the owned search is back
    assert ours.last_query_backend_ != "sklearn"


@pytest.mark.parametrize("name", NAMES)
def test_queries_beyond_float32_work_as_in_scikit_learn(name):
    X, y, Q = _data()
    Q = Q.astype(np.float64)
    Q[3, 5] = 1e39
    ours, theirs = (getattr(module, name)().fit(X, y) for module in (patched, stock))
    results = _outputs(ours, Q), _outputs(theirs, Q)
    np.testing.assert_allclose(results[0][0], results[1][0], rtol=1e-6, atol=2e-6)
    for a, b in zip(*results, strict=True):  # every distance of row 3 rounds to 1e39
        np.testing.assert_allclose(np.delete(a, 3, 0), np.delete(b, 3, 0), rtol=1e-6, atol=2e-6)


def test_the_twin_follows_parameters_that_scikit_learn_reads_per_query():
    X, y, Q = _data()

    def weights(distances):
        return 1 / (1 + distances)

    for name in NAMES[:2]:
        ours, theirs = (getattr(module, name)().fit(X, y) for module in (patched, stock))
        ours.kneighbors(sp.csr_matrix(Q))  # builds the twin with the old parameters
        for model in (ours, theirs):
            model.set_params(n_neighbors=9, weights=weights, leaf_size=1)
        for query in (Q, sp.csr_matrix(Q)):
            _assert_same(_outputs(ours, query), _outputs(theirs, query))
        _assert_same(_outputs(pickle.loads(pickle.dumps(ours.set_params(weights="distance"))), sp.csr_matrix(Q)),
                     _outputs(theirs.set_params(weights="distance"), sp.csr_matrix(Q)))


def test_a_tree_fit_rejects_sparse_queries_like_scikit_learn():
    X, y, Q = _data(columns=4)
    for module in (patched, stock):
        with pytest.raises(ValueError, match="does not work with sparse matrices"):
            module.KNeighborsClassifier().fit(X, y).predict(sp.csr_matrix(Q))


def test_the_fallback_policy_applies():
    X, y, Q = _data()
    model = patched.KNeighborsClassifier().fit(X, y)
    with config_context(fallback_policy="raise"), pytest.raises(CapabilityError, match="fallback_policy='raise'"):
        model.predict(sp.csr_matrix(Q))
    mlxlearn.clear_backend_diagnostics()
    with config_context(fallback_policy="warn"), pytest.warns(MLXLearnFallbackWarning, match="sparse"):
        model.predict(sp.csr_matrix(Q))
    (event,) = mlxlearn.get_backend_diagnostics()
    assert (event.estimator, event.operation, event.backend, event.fallback) == (
        "KNeighborsClassifier", "predict", "sklearn", True)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("shape", [(-1,), (-1, 1)], ids=["1d", "column"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
def test_regression_targets_keep_their_shape_and_type(weights, shape, dtype):
    X, y, Q = _data()
    y = (X[:, 0] * 8 + y).astype(dtype).reshape(shape)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # scikit-learn accepts a column silently
        ours, theirs = (module.KNeighborsRegressor(weights=weights).fit(X, y) for module in (patched, stock))
        a, b = ours.predict(Q), theirs.predict(Q)
    assert ours.last_query_backend_ != "sklearn"
    assert (a.shape, a.dtype) == (b.shape, b.dtype)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_direct_estimators_still_raise(name):
    X, y, Q = _data()
    model = getattr(direct, name)().fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(SparseInputError):
            model.kneighbors(sp.csr_matrix(Q))
        with pytest.raises(ValueError, match="1e\\+39"):
            model.kneighbors(np.full((1, 20), 1e39))
        if name != "NearestNeighbors":
            with pytest.raises(ValueError, match="callable weights"):
                model.set_params(weights=np.ones_like).predict(Q)
