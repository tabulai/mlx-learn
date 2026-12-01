"""Fused double-precision Ridge statistics and their validation boundary."""

import numpy as np
import pytest

from mlxlearn._kernels.ridge_host import fused_primal_moments


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("weighted", [False, True])
def test_fused_host_statistics(dtype, weighted):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    rng = np.random.default_rng(345)
    n, d, k = 2057, 19, 3
    x = rng.normal(size=(n, d)).astype(dtype)
    y = rng.normal(size=(n, k)).astype(dtype)
    shift = 2.**(16 if dtype == np.float32 else 46)
    x[:, 0] += shift
    y[:, 1] -= shift
    weights = rng.uniform(0.1, 1.5, size=n) if weighted else None
    if weighted:
        weights[::11] = 0
        x[::11, 2] = 1e20
    gram, cross, xm, ym, xa, ya = fused_primal_moments(x, y, weights, center=True)
    active = np.arange(n) if not weighted else np.flatnonzero(weights)
    xc = x.astype(float) - x[active[0]].astype(float)
    yc = y.astype(float) - y[active[0]].astype(float)
    xc -= np.average(xc, axis=0, weights=weights)
    yc -= np.average(yc, axis=0, weights=weights)
    np.testing.assert_allclose(gram, xc.T @ (xc if not weighted else weights[:, None]*xc),
                               rtol=2e-12, atol=1e-11)
    np.testing.assert_allclose(cross, xc.T @ (yc if not weighted else weights[:, None]*yc),
                               rtol=2e-12, atol=1e-11)
    assert abs((xa[0]-shift)+xm[0]) < 0.1
    assert abs((ya[1]+shift)+ym[1]) < 0.1


@pytest.mark.parametrize("which", ["X", "y"])
def test_fused_host_rejects_nonfinite_zero_weight_row(which):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    rng = np.random.default_rng(426)
    x = rng.normal(size=(2048, 16))
    y = rng.normal(size=(2048, 2))
    weights = np.ones(len(x))
    weights[19] = 0
    (x if which == "X" else y)[19, 0] = np.nan
    assert fused_primal_moments(x, y, weights, center=True) is None


def test_unrepresentative_pivots_fall_back_before_large_cancellation():
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    rng = np.random.default_rng(512)
    # All the pivot probes happen to be atypical. An uncentered Gram would
    # lose precision for this feature after its mean is removed.
    x = rng.normal(size=(2048, 16))
    x[:, 3] += 1e12
    x[np.linspace(0, len(x)-1, 9, dtype=np.intp), 3] = 0
    y = rng.normal(size=(len(x), 1))
    assert fused_primal_moments(x, y, None, center=True) is None


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_fused_host_defers_extreme_single_response_in_mixed_targets(scale):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    rng = np.random.default_rng(74)
    x = rng.normal(size=(2048, 16))
    y = rng.normal(size=(2048, 2))
    y[:, 1] *= scale
    assert fused_primal_moments(x, y, None, center=True) is None


def test_stream_crossover_preserves_small_translated_fit():
    from scipy.linalg import hadamard

    from mlxlearn import config_context
    from mlxlearn.linear_model import Ridge

    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    x = np.tile(hadamard(32)[:, 1:17], (64, 1)).astype(np.float32)
    y = x[:, 0].copy()
    x[:, 0] += 4_200_963
    with config_context(device="cpu"):
        model = Ridge().fit(x, y)
    # The stored float32 slope needs its own compensating intercept at this
    # translation. The existing small solver computes that pair together.
    assert abs(float(model.predict(x).mean()) - float(y.mean())) < 0.01
