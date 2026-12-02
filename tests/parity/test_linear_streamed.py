"""OLS can reuse Ridge statistics without changing its rank contract."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as Stock

from mlxlearn import config_context, get_backend_diagnostics, gpu_available
from mlxlearn._kernels.ridge_aot import _runtime
from mlxlearn._kernels.ridge_host import ols_moments
from mlxlearn.linear_model import LinearRegression


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_streamed_host_uses_stock_precision_for_centering(dtype):
    rng = np.random.default_rng(11)
    x = np.ascontiguousarray(rng.normal(size=(8197, 48)).astype(dtype) + dtype(300.125))
    y = (x[:, 4] - x[:, 0] + .13*rng.standard_normal(len(x))).astype(dtype)
    offsets = x.mean(axis=0)
    yoff = y.mean()
    moments = ols_moments(x, y, offsets, yoff)
    if moments is None:
        pytest.skip("Native host moment reduction unavailable")
    centered = np.column_stack((x-offsets, y-yoff)).astype(np.float64)
    np.testing.assert_allclose(moments, centered.T @ centered, rtol=2e-12, atol=4e-10)
    with config_context(device="cpu", diagnostics=True):
        fit = LinearRegression().fit(x, y)
        assert any(event.reason == "ols-gram" for event in get_backend_diagnostics())
    reference = Stock().fit(x, y)
    assert fit.rank_ == reference.rank_ == x.shape[1]
    np.testing.assert_allclose(fit.singular_, reference.singular_, rtol=3e-6)
    np.testing.assert_allclose(fit.coef_, reference.coef_, rtol=5e-4, atol=3e-6)


@pytest.mark.parametrize("near_cutoff", [False, True])
def test_metal_lattice_full_rank_and_small_singular_value_fallback(near_cutoff):
    runtime = _runtime()
    if not gpu_available() or runtime is None or not hasattr(runtime[0], "gram"):
        pytest.skip("Precompiled Metal Gram unavailable")
    rng = np.random.default_rng(296)
    x = rng.integers(-6, 7, size=(32768, 128)).astype(np.float64)
    if near_cutoff:
        # A perturbation on the lattice keeps a tiny singular direction
        # through the GPU proposal but must prevent its full-rank return.
        x[:, -1] = x[:, 0]
        x[1, -1] += 1.
    y = x[:, 2] + rng.normal(size=len(x))*.1
    kwargs = {"tol": .005} if near_cutoff else {}
    with config_context(device="gpu"):
        candidate = LinearRegression(**kwargs).fit(x, y)
    ref = Stock(**kwargs).fit(x, y)
    assert candidate.execution_backend_ == ("cpu" if near_cutoff else "mlx")
    assert candidate.rank_ == ref.rank_
    np.testing.assert_allclose(candidate.singular_, ref.singular_, rtol=1e-8)
    np.testing.assert_allclose(candidate.coef_, ref.coef_, rtol=1e-8, atol=1e-9)
