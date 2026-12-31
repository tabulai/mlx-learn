"""End-to-end ownership and invalidation of SVC's prepared inference model."""

from __future__ import annotations

import pickle
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlxlearn._common.config import tuning_context
from mlxlearn._kernels import svc_cpu
from mlxlearn._kernels.svc_predict import PreparedKernel
from mlxlearn.patching._estimators import SVC as PatchedSVC
from mlxlearn.svm import SVC, _classes


@pytest.fixture(autouse=True)
def queries_on_the_gpu(monkeypatch):
    """Serve the small queries here on the GPU as well if the model was fitted there."""
    monkeypatch.setattr(_classes, "_HOST_KERNEL_VALUES", -1)


@pytest.fixture
def data():
    rng = np.random.default_rng(847)
    y = np.tile(np.arange(3), 24)
    centers = np.array([[-2, 0, 1, 0, 0], [1, 2, -1, 0, 0], [1, -2, 0, 1, 0]])
    X = (centers[y] + rng.normal(scale=0.7, size=(len(y), 5))).astype(np.float32)
    query = np.vstack([X[:11], rng.normal(size=(8, 5))]).astype(np.float32)
    return X, y, query


def _fit(data, backend, *, estimator=SVC, **kwargs):
    if backend == "mlx" and not mx.metal.is_available():
        pytest.skip("requires Metal")
    X, y, _ = data
    with tuning_context(force_backend=backend):
        return estimator(gamma=0.2, decision_function_shape="ovo", **kwargs).fit(X, y)


def _direct(model, query):
    """Decision values of the model's current public state, without any reuse."""
    supports, weights, bias = model.support_vectors_, model._pair_weights_, model._pair_rho_
    if model.execution_backend_ == "mlx":
        fresh = PreparedKernel(supports, model._kernel_spec_, center=model._kernel_center_)
        return fresh.combine(query, weights, bias)
    return svc_cpu.decision(query, supports, weights, bias, model._kernel_spec_)


def test_fitted_preparation_is_reused_and_predictions_match_direct_expansion(data):
    model = _fit(data, "mlx")
    query = data[2]
    prepared = model._prepared_kernel_
    assert prepared._right is not None  # eager preparation includes the first query
    expected = _direct(model, query)
    for _ in range(2):
        np.testing.assert_allclose(model.decision_function(query), expected,
                                   rtol=2e-12, atol=2e-12)
        prediction = model.predict(query)
        np.testing.assert_array_equal(prediction, model.predict(query.copy()))
        assert model._prepared_kernel_ is prepared


@pytest.mark.parametrize("backend", ["cpu", "mlx"])
def test_later_configuration_does_not_move_a_fitted_model(data, backend):
    model = _fit(data, backend)
    prediction = model.predict(data[2])
    with tuning_context(force_backend="cpu" if backend == "mlx" else "mlx"):
        np.testing.assert_array_equal(model.predict(data[2]), prediction)
    assert model.execution_backend_ == backend
    assert hasattr(model, "_prepared_kernel_") == (backend == "mlx")


@pytest.mark.parametrize("backend,mutation", [
    ("cpu", "supports"), ("cpu", "spec"), ("mlx", "supports"), ("mlx", "spec"), ("mlx", "center"),
])
def test_public_model_mutations_change_the_next_prediction(data, backend, mutation):
    model = _fit(data, backend)
    query = data[2]
    before = model.decision_function(query)
    old_prepared = getattr(model, "_prepared_kernel_", None)
    if mutation == "supports":
        model.support_vectors_[0, :] += 1.5
    elif mutation == "center":
        model._kernel_center_[:] += 0.5
    else:
        model._kernel_spec_ = replace(model._kernel_spec_, gamma=0.3)
    expected = _direct(model, query)
    assert mutation == "center" or not np.allclose(before, expected)
    np.testing.assert_allclose(model.decision_function(query), expected, rtol=2e-12, atol=2e-12)
    if backend == "mlx":
        assert model._prepared_kernel_ is not old_prepared
        assert model._prepared_kernel_.matches(
            model.support_vectors_, model._kernel_spec_, model._kernel_center_,
        )


@pytest.mark.parametrize("backend", ["cpu", "mlx"])
def test_live_weights_and_bias_do_not_require_support_preparation(data, backend):
    model = _fit(data, backend)
    query = data[2]
    before = model.decision_function(query)
    prepared = getattr(model, "_prepared_kernel_", None)
    model._pair_weights_ *= 0.5
    model._pair_rho_ += 0.25
    expected = _direct(model, query)
    assert not np.allclose(before, expected)
    np.testing.assert_allclose(model.decision_function(query), expected, rtol=2e-12, atol=2e-12)
    assert getattr(model, "_prepared_kernel_", None) is prepared


@pytest.mark.parametrize("backend", ["cpu", "mlx"])
def test_estimator_pickle_restores_inference_without_serializing_device_state(data, backend):
    model = _fit(data, backend)
    query = data[2]
    expected = model.decision_function(query)
    expected_prediction = model.predict(query)
    restored = pickle.loads(pickle.dumps(model))
    if backend == "mlx":
        assert restored._prepared_kernel_._right is None
    np.testing.assert_array_equal(restored.decision_function(query), expected)
    np.testing.assert_array_equal(restored.predict(query), expected_prediction)
    if backend == "mlx":
        assert restored._prepared_kernel_._right is not None
        # Models serialized before prepared inference existed must also work.
        del restored._prepared_kernel_
        np.testing.assert_array_equal(restored.decision_function(query), expected)


@pytest.mark.parametrize("backend", ["cpu", "mlx"])
def test_models_saved_by_0_1_12_keep_working(data, backend):
    # Up to 0.1.12 CPU models carried a prepared kernel too, with its backend, and a center.
    model = _fit(data, backend)
    query = data[2]
    expected = model.decision_function(query)
    model._kernel_center_ = data[0].mean(axis=0)
    old = PreparedKernel.__new__(PreparedKernel)
    old.__setstate__({"spec": model._kernel_spec_, "backend": backend,
                      "_snapshot": model.support_vectors_.astype(np.float32),
                      "_center": model._kernel_center_.copy()})
    model._prepared_kernel_ = old
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.decision_function(query), expected, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(restored.predict(query), model.predict(query))


def test_models_saved_now_keep_working_in_0_1_12(data):
    # 0.1.12 reads the backend from the prepared kernel.
    assert _fit(data, "mlx")._prepared_kernel_.__getstate__()["backend"] == "mlx"


@pytest.mark.parametrize("new_backend", ["cpu", "mlx"])
def test_refit_replaces_preparation_and_uses_new_backend(data, new_backend):
    model = _fit(data, "mlx")
    previous = model._prepared_kernel_
    X, y, query = data
    changed = X * 1.5 + 0.25
    with tuning_context(force_backend=new_backend):
        model.fit(changed, y)
        fresh = SVC(gamma=0.2, decision_function_shape="ovo").fit(changed, y)
    assert model.execution_backend_ == new_backend
    assert getattr(model, "_prepared_kernel_", None) is not previous
    assert hasattr(model, "_prepared_kernel_") == (new_backend == "mlx")
    np.testing.assert_array_equal(model.predict(query), fresh.predict(query))
    np.testing.assert_array_equal(model.decision_function(query), fresh.decision_function(query))


def test_refit_to_sklearn_drops_prepared_device_model(data):
    model = _fit(data, "mlx", estimator=PatchedSVC)
    assert hasattr(model, "_prepared_kernel_")
    with tuning_context(force_backend="sklearn"):
        model.fit(data[0], data[1])
    assert model.execution_backend_ == "sklearn"
    assert not hasattr(model, "_prepared_kernel_")
    assert model.predict(data[2]).shape == (len(data[2]),)


@pytest.mark.parametrize("backend", ["cpu", "mlx"])
def test_query_validation_still_precedes_preparation_or_reuse(data, backend):
    model = _fit(data, backend)
    prepared = getattr(model, "_prepared_kernel_", None)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((3, data[0].shape[1] + 1)))
    with pytest.raises(ValueError, match="NaN"):
        model.decision_function(np.full((2, data[0].shape[1]), np.nan))
    assert getattr(model, "_prepared_kernel_", None) is prepared


def test_failed_refit_does_not_leave_prepared_inference_state(data):
    model = _fit(data, "mlx")
    with tuning_context(force_backend="cpu"), pytest.raises(ValueError, match="class"):
        model.fit(data[0], np.zeros_like(data[1]))
    assert not hasattr(model, "_prepared_kernel_")
    assert not hasattr(model, "_execution_backend_")
