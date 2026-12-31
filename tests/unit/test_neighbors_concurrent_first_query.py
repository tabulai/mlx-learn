"""Concurrent first queries must not share unevaluated training preparation."""

import pickle
import threading

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlxlearn.neighbors import KNeighborsClassifier
from mlxlearn_device import fit_neighbors

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal"),
]

# One shape per lazily prepared device route: general, compact and integer.
ROUTES = {"_train": (3000, 100, 64), "_compact": (20000, 20, 300), "_integer": (40000, 32, 128)}


@pytest.mark.parametrize("name", ROUTES)
def test_preparation_is_published_only_after_its_evaluation(name, monkeypatch):
    if name == "_integer":
        from mlxlearn_device._neighbors_integer import is_supported

        if not is_supported():
            pytest.skip("integer tensor preparation requires Metal 4")
    n, features, n_query = ROUTES[name]
    rng = np.random.default_rng(3)
    index = fit_neighbors(mx.array(rng.normal(size=(n, features)).astype(np.float32)))
    queries = mx.array(rng.normal(size=(n_query, features)).astype(np.float32))
    fresh = []
    lazy = index.query(queries, 5, _fresh=fresh)
    assert getattr(index, name) is None, "another thread could use unevaluated arrays"
    assert [names[-1] for names, _ in fresh] == [name]
    evaluated, evaluate = [], mx.eval

    def recorded(*arrays):
        assert getattr(index, name) is None, "published before its evaluation"
        evaluated.extend(id(value) for _, value in tree_flatten(arrays))
        evaluate(*arrays)

    monkeypatch.setattr(mx, "eval", recorded)
    index.publish(fresh, *lazy)
    monkeypatch.undo()
    assert {id(value) for _, value in tree_flatten([values for _, values in fresh])} <= set(evaluated)
    prepared = getattr(index, name)
    assert prepared is not None
    again = index.query(queries, 5)
    mx.eval(*again)
    assert getattr(index, name) is prepared
    for first, second in zip(lazy, again, strict=True):
        np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("name", ROUTES)
@pytest.mark.parametrize("restored", [False, True])
def test_concurrent_first_predictions_match_sequential_ones(name, restored):
    n, features, n_query = ROUTES[name]
    rng = np.random.default_rng(4)
    X = rng.normal(size=(n, features)).astype(np.float32)
    y = rng.integers(0, 50, n)
    queries = [rng.normal(size=(n_query, features)).astype(np.float32) for _ in range(4)]
    reference = KNeighborsClassifier().fit(X, y)
    expected = [reference.predict(Q) for Q in queries]
    payload = pickle.dumps(reference)
    for _ in range(10):
        model = pickle.loads(payload) if restored else KNeighborsClassifier().fit(X, y)
        observed, errors = [None] * len(queries), []
        barrier = threading.Barrier(len(queries))

        def work(slot, model=model, observed=observed, errors=errors, barrier=barrier):
            try:
                barrier.wait()
                observed[slot] = model.predict(queries[slot])
            except BaseException as exc:  # noqa: BLE001 - reported by the main thread
                errors.append(exc)

        threads = [threading.Thread(target=work, args=(slot,)) for slot in range(len(queries))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors, errors
        for actual, wanted in zip(observed, expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)
