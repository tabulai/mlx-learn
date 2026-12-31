"""Elastic-net objectives, device paths and public sklearn compatibility."""

import os
import pickle
import subprocess
import sys
import warnings
from textwrap import dedent

import numpy as np
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet as StockElasticNet
from sklearn.linear_model import Lasso as StockLasso

from mlxlearn import config_context, gpu_available, patch_sklearn, unpatch_sklearn
from mlxlearn.exceptions import MLXLearnFallbackWarning, UnsupportedParameterError
from mlxlearn.linear_model import ElasticNet, Lasso


def _objective(x, y, model, weights=None):
    residual = y - model.predict(x)
    loss = np.average(residual.astype(np.float64)**2, weights=weights, axis=0)/2
    b = model.coef_.astype(np.float64)
    return loss + model.alpha * (
        model.l1_ratio*np.abs(b).sum(axis=-1) + .5*(1-model.l1_ratio)*np.square(b).sum(axis=-1)
    )


@pytest.mark.parametrize("estimator,stock,params", [
    (Lasso, StockLasso, {}),
    (ElasticNet, StockElasticNet, {"l1_ratio": .37}),
    (ElasticNet, StockElasticNet, {"l1_ratio": 0.}),
])
@pytest.mark.parametrize("dtype,positive,intercept", [
    (np.float32, False, True),
    (np.float64, True, False),
])
def test_weighted_multi_target_objective_and_state(estimator, stock, params, dtype, positive, intercept):
    r = np.random.default_rng(351)
    x = r.normal(size=(640, 24)).astype(dtype)
    y = (x @ r.normal(size=(24, 3)) + 2 + r.normal(size=(640, 3))*.1).astype(dtype)
    w = r.uniform(.15, 2., len(x)).astype(dtype)
    w[::7] = 0.
    x.flags.writeable = False
    settings = dict(alpha=.12, tol=1e-7 if dtype == np.float32 else 1e-10,
                    positive=positive, fit_intercept=intercept, precompute=True, **params)
    with config_context(device="cpu"):
        model = clone(estimator(**settings)).fit(x, y, sample_weight=w)
    # The sklearn solver warns on the pure L2 endpoint even at its optimum.
    if model.l1_ratio == 0:
        if not positive:
            mean = np.average(x.astype(np.float64), axis=0, weights=w)
            target = np.average(y.astype(np.float64), axis=0, weights=w)
            centered = x.astype(np.float64) - mean
            gram = centered.T @ (centered * w[:, None]) + settings["alpha"]*w.sum()*np.eye(x.shape[1])
            expected = np.linalg.solve(gram, centered.T @ ((y-target)*w[:, None])).T
            np.testing.assert_allclose(model.coef_, expected, rtol=4e-6, atol=1e-7)
        else:
            residual = y - model.predict(x)
            grad = x.T @ (residual*w[:, None]) - settings["alpha"]*w.sum()*model.coef_.T
            np.testing.assert_allclose(np.where(model.coef_.T>0, grad, np.maximum(grad, 0)), 0, atol=1e-5)
    else:
        ref = stock(**(settings | {"tol": 1e-10})).fit(x.astype(np.float64), y.astype(np.float64),
                                                         sample_weight=w.astype(np.float64))
        np.testing.assert_allclose(model.coef_, ref.coef_, rtol=5e-6, atol=2e-7)
        assert np.all(_objective(x, y, model, w) <= _objective(x, y, ref, w) + 2e-6)
    assert model.coef_.dtype == dtype and model.coef_.shape == (3, 24)
    assert np.all(model.dual_gap_ >= 0.) and len(model.n_iter_) == 3
    assert model.execution_backend_ == "cpu"


@pytest.mark.parametrize("estimator,stock", [(Lasso, StockLasso), (ElasticNet, StockElasticNet)])
def test_warm_refit_and_pickle(estimator, stock):
    r = np.random.default_rng(1183)
    x = r.normal(size=(250, 80))
    y = x[:, 0] - .5*x[:, 1] + r.normal(size=len(x))*.03
    model = estimator(alpha=.7, warm_start=True, tol=1e-9).fit(x, y)
    model.set_params(alpha=.05).fit(x, y[:, None])
    expected = stock(alpha=.05, tol=1e-9).fit(x, y)
    np.testing.assert_allclose(model.coef_, expected.coef_, atol=1e-9)
    assert model.coef_.ndim == 1 and model.intercept_.shape == (1,)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(x), model.predict(x))


def test_iteration_limit_reports_independently_measured_gap():
    r = np.random.default_rng(498)
    x = r.normal(size=(190, 60)) + r.normal(size=(190, 1))
    y = x @ r.normal(size=60)
    with pytest.warns(ConvergenceWarning, match="Duality gap"):
        model = Lasso(alpha=.03, max_iter=1, tol=1e-12).fit(x, y)
    ref = StockLasso(alpha=.03, max_iter=1, tol=1e-12)
    with pytest.warns(ConvergenceWarning):
        ref.fit(x, y)
    assert model.n_iter_ == 1 and model.dual_gap_ > 0.
    np.testing.assert_allclose(model.coef_, ref.coef_, atol=2e-12)


@pytest.mark.parametrize("estimator,options", [(Lasso, {}), (ElasticNet, {"l1_ratio": .6})])
def test_precompiled_metal_certifies_rounded_weighted_solution(estimator, options):
    from mlxlearn._kernels.ridge_aot import _runtime

    if not gpu_available() or _runtime() is None or not hasattr(_runtime()[0], "gram"):
        pytest.skip("Precompiled Metal Gram unavailable")
    r = np.random.default_rng(20)
    x = r.standard_normal((32768, 128), dtype=np.float32) + np.float32(1e4)
    y = (x[:, 3]-1e4) - (x[:, 6]-1e4)*.75 + r.standard_normal(len(x), dtype=np.float32)*.04
    w = r.uniform(.2, 2, len(x)).astype(np.float32)
    w[::19] = 0
    options = dict(tol=3e-7, alpha=.09, **options)
    with config_context(device="gpu"):
        model = estimator(**options).fit(x, y, sample_weight=w)
    with config_context(device="cpu"):
        host = estimator(**options).fit(x, y, sample_weight=w)
    assert model.execution_backend_ == "mlx" and model.coordinate_method_ == "metal-gram"
    np.testing.assert_allclose(model.coef_, host.coef_, rtol=2e-6, atol=2e-7)
    centered_y = y-np.average(y.astype(np.float64), weights=w)
    assert 0. <= model.dual_gap_ <= options["tol"]*np.average(centered_y**2, weights=w)


def test_patched_fits_keep_stock_random_and_sparse_support():
    from sklearn import linear_model

    r = np.random.default_rng(19)
    x = sparse.csc_matrix(r.normal(size=(240, 36)))
    y = r.normal(size=x.shape[0])
    args = {"alpha": .07, "selection": "random", "random_state": 42}
    expected = StockLasso(**args).fit(x, y)
    patch_sklearn(["Lasso", "ElasticNet"])
    try:
        with pytest.warns(MLXLearnFallbackWarning):
            fitted = linear_model.Lasso(**args).fit(x, y)
        assert fitted.execution_backend_ == "sklearn"
        np.testing.assert_array_equal(fitted.coef_, expected.coef_)
        with pytest.raises(UnsupportedParameterError):
            Lasso(**args).fit(x.toarray(), y)
    finally:
        unpatch_sklearn(["Lasso", "ElasticNet"])


def test_working_set_adds_a_suppressed_feature():
    r = np.random.default_rng(553)
    x = r.normal(size=(8192, 128))
    x[:, 1] = .8*x[:, 0] + .6*x[:, 1]
    y = 4*x[:, 0] - 3.2*x[:, 1]
    assert abs(x[:, 1] @ y)/len(y) < .4
    with config_context(device="cpu"):
        fit = Lasso(alpha=.4, tol=1e-9).fit(x, y)
    ref = StockLasso(alpha=.4, tol=1e-9).fit(x, y)
    np.testing.assert_allclose(fit.coef_, ref.coef_, atol=1e-8)
    assert fit.coef_[1] < 0.


def test_inaccurate_metal_moments_cannot_hide_an_active_feature(monkeypatch):
    from mlxlearn._kernels import ridge_gram

    if not gpu_available():
        pytest.skip("Metal unavailable")
    r = np.random.default_rng(698)
    x = r.normal(size=(2050, 128))
    y = 1.5*x[:, 12] + .5*x[:, 23]
    monkeypatch.setattr(ridge_gram, "precompiled_primal_gram",
                        lambda *_a, **_kw: (4*len(x)*np.eye(128), np.zeros((128, 1))))
    with config_context(device="gpu"):
        fit = Lasso(alpha=.2, tol=1e-9).fit(x, y)
    ref = StockLasso(alpha=.2, tol=1e-9).fit(x, y)
    assert fit.coef_[12] > 1.
    np.testing.assert_allclose(fit.coef_, ref.coef_, atol=1e-8)


def test_portable_coordinate_descent_without_optional_extension(monkeypatch):
    from mlxlearn._kernels import ridge_host

    monkeypatch.setattr(ridge_host, "_native", None)
    rng = np.random.default_rng(63)
    x = rng.normal(size=(512, 20))[::2]
    y = x[:, 0] - .4*x[:, 1] + .1*rng.normal(size=len(x))
    weights = rng.uniform(.25, 3., len(y))
    with config_context(device="cpu"):
        fit = ElasticNet(alpha=.03, l1_ratio=.43, precompute=True, tol=1e-9).fit(x, y, weights)
    ref = StockElasticNet(alpha=.03, l1_ratio=.43, precompute=True, tol=1e-9).fit(x, y, weights)
    np.testing.assert_allclose(fit.coef_, ref.coef_, atol=1e-9)
    assert fit.execution_backend_ == "cpu"


def test_tall_cpu_reuses_native_gram_above_ridge_cutoff_for_small_designs(monkeypatch):
    from mlxlearn._kernels import ridge_host

    native = ridge_host._native
    if not hasattr(native, "coordinate_moments"):
        pytest.skip("Native tall coordinate moments unavailable")
    called = []
    kernel = native.coordinate_moments

    def record(*args):
        called.append(args[0].shape)
        return kernel(*args)

    monkeypatch.setattr(native, "coordinate_moments", record)
    rng = np.random.default_rng(21)
    x = rng.standard_normal((8192, 288), dtype=np.float32)
    y = x @ rng.normal(size=288).astype(np.float32)
    weights = rng.uniform(.1, 2., len(x)).astype(np.float32)
    args = {"alpha": .15, "l1_ratio": .6, "precompute": True, "tol": 1e-7}
    with config_context(device="cpu"):
        model = ElasticNet(**args).fit(x, y, weights)
    ref = StockElasticNet(**args).fit(x.astype(np.float64), y.astype(np.float64), weights.astype(np.float64))
    assert called == [x.shape] and model.execution_backend_ == "cpu"
    np.testing.assert_allclose(model.coef_, ref.coef_, atol=2e-6, rtol=3e-6)


@pytest.mark.parametrize("device,method", [("auto", "host-gram"), ("cpu", "host-gram"), ("gpu", "metal-hybrid-gram")])
@pytest.mark.parametrize("estimator,stock,options", [
    (Lasso, StockLasso, {}),
    (ElasticNet, StockElasticNet, {"l1_ratio": .55, "fit_intercept": False, "positive": True}),
])
def test_split_float32_gram_certifies_correlated_fit_with_row_tail(device, method, estimator, stock, options):
    from mlxlearn._kernels import ridge_aot, ridge_host

    if device == "gpu":
        runtime = ridge_aot._runtime()
        if runtime is None or not hasattr(runtime[0], "coordinate_hybrid_gram") or not gpu_available():
            pytest.skip("Hybrid Metal Gram unavailable")
    elif not hasattr(ridge_host._native, "coordinate_syrk"):
        pytest.skip("Native host Gram unavailable")

    rng = np.random.default_rng(9317)
    x = rng.standard_normal((32781, 416), dtype=np.float32)
    for start in range(0, x.shape[1], 16):
        x[:, start:start+16] += .32*rng.standard_normal((len(x), 1), dtype=np.float32)
    beta = .4*rng.standard_normal(x.shape[1], dtype=np.float32)
    if options.get("positive"):
        beta = np.abs(beta)
    shift = .025 if options.get("fit_intercept") is False else .35
    x += np.linspace(-shift, shift, x.shape[1], dtype=x.dtype)
    y = x @ beta
    x.flags.writeable = False
    settings = dict(alpha=.055, tol=1e-4, **options)
    with config_context(device=device):
        fit = estimator(**settings).fit(x, y)
    ref = stock(**(settings | {"tol": 1e-10})).fit(x.astype(np.float64), y.astype(np.float64))
    assert fit.coordinate_method_ == method
    assert fit.execution_backend_ == ("mlx" if device == "gpu" else "cpu")
    assert fit.coef_.dtype == np.float32 and fit.n_iter_ <= 24
    np.testing.assert_allclose(fit.coef_, ref.coef_, rtol=2e-4, atol=3e-5)
    target = np.asarray(y, dtype=np.float64)
    if fit.fit_intercept:
        target -= target.mean()
    assert 0 <= fit.dual_gap_ <= fit.tol*np.mean(target**2)


def test_split_float32_gram_rejects_inaccurate_proposal(monkeypatch):
    from mlxlearn._solvers import coordinate_descent

    rng = np.random.default_rng(1709)
    x = rng.standard_normal((32768, 384), dtype=np.float32)
    y = x @ (.4*rng.standard_normal(x.shape[1], dtype=np.float32))
    attempts = []

    def inaccurate(x, _offset):
        attempts.append(x.shape)
        return (4*len(x))*np.eye(x.shape[1])

    monkeypatch.setattr(coordinate_descent, "host_coordinate_gram", inaccurate)
    with config_context(device="cpu"):
        fit = Lasso(alpha=.055).fit(x, y)
    ref = StockLasso(alpha=.055, tol=1e-10).fit(x.astype(np.float64), y.astype(np.float64))
    assert attempts == [x.shape] and fit.coordinate_method_ in ("coordinate-descent", "gram-coordinate-descent")
    np.testing.assert_allclose(fit.coef_, ref.coef_, rtol=2e-4, atol=3e-5)


@pytest.mark.parametrize("estimator,reject", [("Lasso", False), ("ElasticNet", False), ("Lasso", True)])
def test_first_explicit_metal_fit_checks_the_original_data(estimator, reject):
    from mlxlearn._kernels import ridge_aot

    runtime = ridge_aot._runtime()
    if runtime is None or not hasattr(runtime[0], "coordinate_statistics_start") or not gpu_available():
        pytest.skip("Precompiled Metal residual statistics unavailable")

    code = dedent("""
        import sys

        import numpy as np
        from sklearn import linear_model
        from mlxlearn import config_context, patch_sklearn
        from mlxlearn._kernels import ridge_aot

        name, reject = sys.argv[1:]
        stock = getattr(linear_model, name)
        patch_sklearn([name])
        assert not ridge_aot._runtime()[0].coordinate_metal_started()
        attempt = []
        if reject == "True":
            collect = ridge_aot.coordinate_statistics

            def invalidate(*args):
                gradient, _ = collect(*args)
                attempt.append(True)
                return np.zeros_like(gradient), 0.

            ridge_aot.coordinate_statistics = invalidate

        rng = np.random.default_rng(3182)
        x = rng.standard_normal((32781, 416), dtype=np.float32)
        for j in range(0, x.shape[1], 16):
            x[:, j:j+16] += .3*rng.standard_normal((len(x), 1), dtype=np.float32)
        x += np.linspace(-.25, .25, x.shape[1], dtype=x.dtype)
        y = x @ (.4*rng.standard_normal(x.shape[1], dtype=x.dtype)) + 1.5
        x.flags.writeable = False
        settings = {"alpha": .055, "tol": 1e-4}
        if name == "ElasticNet":
            settings["l1_ratio"] = .55
        with config_context(device="gpu"):
            fitted = getattr(linear_model, name)(**settings).fit(x, y)
        assert fitted.execution_backend_ == "mlx"
        assert "mlx.core" not in sys.modules
        if reject == "True":
            assert attempt == [True] and fitted.coordinate_method_ == "metal-hybrid-gram"
        else:
            assert fitted.coordinate_method_ == "metal-verified-gram"

        design, target = x.astype(np.float64), y.astype(np.float64)
        expected = stock(**(settings | {"tol": 1e-10})).fit(design, target)
        np.testing.assert_allclose(fitted.coef_, expected.coef_, atol=3e-5, rtol=2e-4)
        design -= design.mean(axis=0)
        target -= target.mean()
        coef = fitted.coef_.astype(np.float64)
        residual = target - design @ coef
        l1 = len(y) * fitted.alpha * fitted.l1_ratio
        l2 = len(y) * fitted.alpha * (1 - fitted.l1_ratio)
        energy = residual @ residual + l2 * (coef @ coef)
        factor = l1 / max(l1, np.abs(design.T @ residual - l2*coef).max())
        primal = .5*energy + l1*np.abs(coef).sum()
        dual = factor*(target @ residual) - .5*factor**2*energy
        np.testing.assert_allclose(fitted.dual_gap_, (primal-dual)/len(y), atol=1e-7)
    """)
    env = dict(os.environ)
    env.pop("MLXLEARN_FORCE_BACKEND", None)
    subprocess.run([sys.executable, "-c", code, estimator, str(reject)], env=env, check=True, timeout=50)


@pytest.mark.parametrize("estimator,stock,dtype", [
    (Lasso, StockLasso, np.float64),
    (ElasticNet, StockElasticNet, np.float32),
])
def test_metal_proximal_certifies_dense_fit_with_row_and_column_tails(estimator, stock, dtype):
    from mlxlearn._kernels.ridge_aot import _runtime

    runtime = _runtime()
    if runtime is None or not hasattr(runtime[0], "proximal_fit") or not gpu_available():
        pytest.skip("Precompiled proximal Metal solver unavailable")
    rng = np.random.default_rng(93731)
    x = rng.standard_normal((32771, 776), dtype=dtype)
    y = x @ rng.standard_normal(x.shape[1], dtype=dtype) + dtype(1.5)
    x.flags.writeable = False
    with config_context(device="auto"):
        fit = estimator(alpha=.05).fit(x, y)
    ref = stock(alpha=.05).fit(x, y)
    assert fit.execution_backend_ == "mlx" and fit.coordinate_method_ == "metal-proximal"
    assert np.linalg.norm(fit.coef_-ref.coef_) <= 2e-4*np.linalg.norm(ref.coef_)
    assert 0 <= fit.dual_gap_ <= .5*fit.tol*np.var(y, dtype=np.float64)


def test_inaccurate_proximal_fit_retries_the_certified_gram(monkeypatch):
    from mlxlearn._kernels import ridge_aot

    runtime = ridge_aot._runtime()
    if runtime is None or not hasattr(runtime[0], "gram") or not gpu_available():
        pytest.skip("Precompiled Metal Gram unavailable")
    rng = np.random.default_rng(31948)
    x = rng.standard_normal((32768, 768), dtype=np.float32)
    y = x @ rng.standard_normal(x.shape[1], dtype=np.float32)
    attempts = []

    def inaccurate(*args):
        attempts.append(True)
        return np.zeros(x.shape[1], dtype=x.dtype), 1

    monkeypatch.setattr(ridge_aot, "proximal_solution", inaccurate)
    with config_context(device="auto"):
        fit = Lasso(alpha=.05).fit(x, y)
    assert attempts == [True]
    assert fit.execution_backend_ == "mlx" and fit.coordinate_method_ == "metal-gram"
    assert np.linalg.norm(fit.coef_) > 1.
    assert fit.dual_gap_ <= fit.tol*np.var(y, dtype=np.float64)


@pytest.mark.parametrize("alpha", [1e-4, 1e-2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nearly_dependent_columns_do_not_blow_up_the_coefficients(alpha, dtype):
    # An orthant solve on these columns returned coefficients around 1e9.
    for seed in range(12):
        r = np.random.default_rng(seed)
        x = r.normal(size=(300, 3)) @ r.normal(size=(3, 8)) + 1e-6*r.normal(size=(300, 8))
        y = (x[:, 0] - x[:, 1] + .1*r.normal(size=300)).astype(dtype)
        x = x.astype(dtype)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = Lasso(alpha=alpha).fit(x, y)
            ref = StockLasso(alpha=alpha).fit(x.astype(np.float64), y.astype(np.float64))
        model.l1_ratio = ref.l1_ratio = 1.
        assert _objective(x, y, model) <= _objective(x, y, ref)*(1 + 1e-2)
