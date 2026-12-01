"""The streamed verification products use the original precision and weights."""

import numpy as np
import pytest

from mlxlearn._kernels.ridge_host import block_product


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_block_products_match_centered_weighted_equations(dtype):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    rng = np.random.default_rng(740)
    n, d, k = 1049, 257, 7
    shift = np.array([1024, -1024] * (d//2) + [2048], dtype=dtype)
    x = np.asarray(shift + rng.uniform(-4, 4, size=(n, d)), dtype=dtype)
    x.setflags(write=False)
    xoff = x.mean(axis=0, dtype=np.float64)
    xc = x - xoff
    w = rng.uniform(0, 3, n)
    w[::7] = 0
    root = np.sqrt(w)
    b = rng.standard_normal((d, k))
    y = rng.standard_normal((n, k))
    yoff = y.mean(axis=0)
    checks = [
        (block_product(x, b, xoff, root), root[:, None]*(xc @ b)),
        (block_product(x, y, xoff, root, transpose=True), xc.T @ (root[:, None]*y)),
        (block_product(x, b, xoff, w, target=y, yoff=yoff), xc.T @ (w[:, None]*(y-yoff-xc @ b))),
    ]
    for actual, expected in checks:
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=5e-11)


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_fused_input_check_rejects_nonfinite_feature(bad):
    from mlxlearn import config_context, gpu_available
    from mlxlearn.linear_model import Ridge

    if not gpu_available():
        pytest.skip("Metal unavailable")
    x = np.ones((4096, 128))
    x[31, 63] = bad
    with config_context(device="gpu"), pytest.raises(ValueError, match="NaN|infinity"):
        Ridge().fit(x, np.ones(len(x)))


def test_subset_curvature_requires_full_feature_rank_in_the_sample():
    from mlxlearn._solvers.ridge import _subset_certifies

    rng = np.random.default_rng(13)
    n, d = 1024, 32
    x = rng.standard_normal((n, d))
    b = np.eye(d)[:, :1]
    alpha, tol = 1.0, 2e-9
    residual = 1.5 * alpha * tol * b
    for singular in (False, True):
        if singular:
            x[:, 1] = x[:, 0]
        xoff = x.mean(axis=0)
        trace = np.sum((x-xoff)**2)
        good = _subset_certifies(x, xoff, residual, b, alpha, tol, trace)
        assert bool(good) == (not singular)
        if good:
            xc = x-xoff
            error = np.linalg.solve(xc.T @ xc + alpha*np.eye(d), residual)
            assert np.linalg.norm(error) < tol * np.linalg.norm(b)
