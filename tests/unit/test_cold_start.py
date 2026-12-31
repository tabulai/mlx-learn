"""Cold-path contracts. Use fresh interpreters for imports, never time limits."""

from __future__ import annotations

import subprocess
import sys
from functools import lru_cache

import numpy as np
import pytest

from mlxlearn import config_context
from mlxlearn._common.arrays import row_products
from mlxlearn._common.validation import frame_columns, plain_product
from mlxlearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge


def test_linear_model_exports_are_discoverable_without_loading_other_solvers():
    script = """
import sys
import mlxlearn.linear_model as linear
assert set(linear.__all__) <= set(dir(linear))
assert 'mlxlearn.linear_model._linear' not in sys.modules
assert 'mlxlearn.linear_model._logistic' not in sys.modules
assert not hasattr(linear, 'NoSuchRegressor')
from mlxlearn._common.preparation import prepare_float32
import numpy as np
X = np.arange(1024 * 16, dtype=np.float64).reshape(1024, 16)
prepared, finite = prepare_float32(X)
assert finite and prepared.dtype == np.float32
np.testing.assert_array_equal(prepared, X)
assert 'mlxlearn._kernels.ridge_host' not in sys.modules
from mlxlearn.linear_model import *
assert LinearRegression is linear.LinearRegression
assert LogisticRegression is linear.LogisticRegression
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("name", ["Lasso", "ElasticNet", "Ridge", "LinearRegression"])
def test_fresh_fit_loads_only_its_solver(name):
    if name == "Ridge":
        from mlxlearn._kernels.ridge_host import _native

        if _native is None:
            pytest.skip("the streamed Ridge solver needs the native extension")
    script = f"""
import sys
import numpy as np
from mlxlearn.linear_model import {name}
rng = np.random.default_rng(42)
X = rng.normal(size=(8192, 32))
y = X[:, 3] + rng.normal(size=len(X))
model = {name}().fit(X, y)
assert np.isfinite(model.predict(X[:4])).all()
assert model.execution_backend_ == 'cpu'
print(*sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    modules = set(result.stdout.split())
    assert "mlx.core" not in modules
    assert "mlxlearn._kernels.ridge_gram" not in modules
    assert "mlxlearn._solvers.ridge" not in modules
    assert ("mlxlearn._solvers.ols" in modules) == (name == "LinearRegression")
    assert ("mlxlearn._solvers.coordinate_descent" in modules) == (name in {"Lasso", "ElasticNet"})
    assert ("mlxlearn._solvers.ridge_direct" in modules) == (name == "Ridge")


def test_streamed_ridge_defers_rank_deficiency_and_single_active_row(rng):
    from mlxlearn._kernels.ridge_host import fused_primal_moments

    X = rng.normal(size=(4096, 12))
    X[:, -1] = X[:, 0]
    y = X[:, 0] + 3 * X[:, 1]
    weights = np.zeros(len(X))
    weights[87] = 0.25
    if fused_primal_moments(X, y, None, True) is None:
        pytest.skip("requires the streamed Ridge solver")
    with config_context(device="cpu"):
        model = Ridge(alpha=0.0).fit(X, y)
        assert model.ridge_method_ == "svd"
        np.testing.assert_allclose(model.predict(X), y, atol=1e-11)
        np.testing.assert_allclose(model.coef_[[0, -1]], 0.5, atol=1e-11)
        model.fit(X, y, sample_weight=weights)
        np.testing.assert_array_equal(model.coef_, 0)
        assert model.intercept_ == y[87]


@pytest.mark.parametrize("estimator", [LinearRegression, Ridge, Lasso, ElasticNet])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_named_floats_keep_prediction_and_refit_validation(estimator, dtype, rng):
    pd = pytest.importorskip("pandas")
    values = rng.normal(size=(2048, 7)).astype(dtype)
    target = 10 * values[:, 0] - 3 * values[:, -1]
    columns = ["z", "hello", "c", "0", "alpha", "β", ""]
    frame = pd.DataFrame(values, columns=columns)
    with config_context(device="cpu"):
        model = estimator().fit(frame, target)
        assert model.n_features_in_ == len(columns)
        np.testing.assert_array_equal(model.feature_names_in_, columns)
        assert model.feature_names_in_.dtype == object
        query = frame.iloc[:40].copy()
        # The query values and names must be read afresh on every call.
        for delta in (0, 2):
            query.iloc[0, 0] += delta
            scores = plain_product(model, query, model.coef_)
            assert scores is not None
            with np.errstate(all="ignore"):  # Accelerate can set spurious flags on NumPy 2.2.
                expected = query.to_numpy() @ model.coef_.T + model.intercept_
            np.testing.assert_array_equal(model.predict(query), expected)
        with pytest.raises(ValueError, match="feature names"):
            model.predict(query.iloc[:, ::-1])
        with pytest.raises(ValueError, match="feature names"):
            model.predict(query.rename(columns={"alpha": "other"}))
        with pytest.raises(ValueError, match="0 sample"):
            model.predict(query.iloc[:0])
        for value in [np.nan, np.inf, -np.inf]:
            query.iloc[-1, 2] = value
            with pytest.raises(ValueError, match="NaN|infinity"):
                model.predict(query)
        with pytest.warns(UserWarning, match="does not have valid feature names"):
            model.predict(values)
        model.fit(values, target)
        assert not hasattr(model, "feature_names_in_")
        with pytest.warns(UserWarning, match="was fitted without feature names"):
            model.predict(frame)


def test_unusual_frames_keep_stock_validation(rng):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(rng.normal(size=(20, 3)), columns=list("abc"))
    model = LinearRegression().fit(frame, rng.normal(size=20))
    for names in [["a", 1, "c"], ["a", "a", "c"], [0, 1, 2]]:
        changed = frame.set_axis(names, axis=1)
        assert frame_columns(changed) is None
        assert plain_product(model, changed, model.coef_) is None
    for other in [frame.astype({"a": np.float32}), frame.astype("Float64"), frame.astype(str),
                  frame.astype("Sparse[float64]")]:
        assert plain_product(model, other, model.coef_) is None


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_large_query_nonfinite_in_a_zero_coefficient_column_is_rejected(rng, dtype):
    X = rng.normal(size=(33_001, 32)).astype(dtype)
    model = Lasso(alpha=1e5).fit(X[:500], X[:500, 0])
    assert not model.coef_.any()
    good = model.predict(X)
    np.testing.assert_array_equal(good, np.full(len(X), model.intercept_, dtype=dtype))
    for invalid in [np.nan, np.inf]:
        X[-1, -1] = invalid
        with pytest.raises(ValueError, match="NaN|infinity"):
            model.predict(X)


@pytest.mark.parametrize("vector", [True, False])
@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("order", ["C", "F"])
def test_mixed_query_with_partial_last_block(rng, monkeypatch, vector, threads, order):
    from mlxlearn._common import threads as runtime

    monkeypatch.setattr(runtime, "host_threads", lambda: threads)
    X = rng.normal(size=(65_537, 33)).astype(np.float32, order=order)
    w = rng.normal(size=33 if vector else (1, 33))
    X.flags.writeable = w.flags.writeable = False
    with np.errstate(all="ignore"):  # Mirror the caller's guard for older NumPy.
        result = row_products(X, w)
        expected = X @ w.T
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_permutation_prefetch_uses_the_same_optional_loader(monkeypatch):
    from mlxlearn.cluster import _orders as orders

    loads = []

    @lru_cache(maxsize=1)
    def missing():
        loads.append(True)
        return None

    monkeypatch.setattr(orders, "_native_permutation", missing)
    ready = orders.load_orders_in_background()
    assert ready is not None
    assert ready() is None
    assert orders.load_orders_in_background() is None
    for seed in [0, 2**32 - 1]:
        np.testing.assert_array_equal(orders.row_order(seed, 321), np.random.RandomState(seed).permutation(321))
    assert len(loads) == 1
    missing.cache_clear()
    monkeypatch.setattr(orders, "dispatch_lost", lambda: True)
    assert orders.load_orders_in_background() is None
    assert len(loads) == 1
