"""Checks for the sampled-column preconditioner and its precision fallback."""

import numpy as np
import pytest
from scipy import linalg

from mlxlearn import config_context, gpu_available
from mlxlearn._kernels import ridge_aot
from mlxlearn.linear_model import Ridge


def correlated_design(dtype, n, d):
    rng = np.random.default_rng(4712)
    basis, _ = np.linalg.qr(rng.normal(size=(d, 10)))
    x = 6. / np.sqrt(n) * (rng.normal(size=(n, 10)) @ basis.T)
    x += 0.003 * rng.normal(size=(n, d))
    y = (x @ rng.normal(size=d) + 0.01 * rng.normal(size=n)).astype(dtype)
    return x.astype(dtype), y


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_weighted_sketch_refines_against_original_design(dtype):
    if not ridge_aot.installed() or not gpu_available():
        pytest.skip("Precompiled Ridge Metal library unavailable")
    n, d = 4096, 512
    x, y = correlated_design(dtype, n, d)
    origin = 16 if dtype == np.float32 else 2**28
    x += origin
    center = np.full(d, origin + 0.0001, dtype=np.float64)
    yoff = np.array([0.02])
    root = np.linspace(0.4, 1.5, n)
    root[::13] = 0
    alpha = 1.5
    x.flags.writeable = False
    z, solve = ridge_aot.single_system(x, y, [alpha], False, center, yoff, root, 22, sketch_rank=128)
    design = (x.astype(np.float64) - center) * root[:, None]
    rhs = design.T @ ((y - yoff) * root)
    gram = design.T @ design
    assert solve.gram_trace == pytest.approx(np.trace(gram), rel=4e-6)
    gram.flat[::d+1] += alpha
    for _ in range(2):
        z += solve(rhs[:, None] - gram @ z, iterations=22)
    expected = linalg.solve(gram, rhs, assume_a="pos")
    np.testing.assert_allclose(z[:, 0], expected, rtol=2e-8, atol=5e-10)


def test_sketch_declines_unsupported_tiles_and_half_overflow():
    if not ridge_aot.installed() or not gpu_available():
        pytest.skip("Precompiled Ridge Metal library unavailable")
    x = np.ones((8192, 256), dtype=np.float32)
    y = np.ones(len(x), dtype=np.float32)

    def solve(data, target):
        return ridge_aot.single_system(data, target, [1.], False, None, None, None, 8, sketch_rank=32)

    assert solve(x[:-1], y[:-1]) is None
    assert solve(np.ones((1024, 260), dtype=np.float32), y[:1024]) is None
    # The lone outlier is outside the sampled eight-row blocks. The pack
    # checks every centered, weighted value before exposing the inverse.
    x[8, 0] = 1e6
    assert solve(x, y) is None


def test_public_sketch_fits_without_precompiled_library(monkeypatch):
    if not gpu_available():
        pytest.skip("Metal unavailable")
    x, y = correlated_design(np.float64, 4096, 512)
    monkeypatch.setattr(ridge_aot, "_runtime", lambda: None)
    with config_context(device="gpu"):
        model = Ridge().fit(x, y)
    assert model.ridge_method_ == "metal-nystrom-cg"
    xc = x - x.mean(axis=0)
    gram = xc.T @ xc
    gram.flat[::x.shape[1]+1] += 1.
    expected = linalg.solve(gram, xc.T @ (y-y.mean()), assume_a="pos")
    assert np.linalg.norm(model.coef_ - expected) < 2e-9 * np.linalg.norm(expected)
