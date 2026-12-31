"""Fused double-precision Ridge statistics and their validation boundary."""

from types import SimpleNamespace

import numpy as np
import pytest

from mlxlearn._kernels.ridge_host import fused_primal_moments, primal_moments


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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("d", [1, 2, 6, 7, 8, 9, 23, 30, 31, 32, 33, 40])
def test_moments_of_narrow_designs(d, dtype):
    """Accelerate has two routes for a symmetric product; the widths where they change are here."""
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    rng = np.random.default_rng(d)
    n = 1 + 150_000 // d
    x, y = rng.normal(size=(n, d)).astype(dtype), rng.normal(size=(n, 2)).astype(dtype)
    weights = rng.uniform(0.1, 1.5, size=n)
    X, Y = x.astype(np.float64), y.astype(np.float64)
    offset, target_offset = X.mean(axis=0), Y.mean(axis=0)
    for w in (None, weights):
        W = np.ones(n) if w is None else w
        for center in (False, True):
            gram, cross, *_ = fused_primal_moments(x, y, w, center=center)
            xm, ym = (np.average(X, axis=0, weights=w), np.average(Y, axis=0, weights=w)) if center else (0, 0)
            np.testing.assert_allclose(gram, np.einsum("ij,ik,i->jk", X - xm, X - xm, W), rtol=1e-12, atol=1e-9)
            np.testing.assert_allclose(cross, np.einsum("ij,ik,i->jk", X - xm, Y - ym, W), rtol=1e-12, atol=1e-9)
        gram, cross = primal_moments(x, y, offset, target_offset, w)
        np.testing.assert_allclose(gram, np.einsum("ij,ik,i->jk", X - offset, X - offset, W), rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(cross, np.einsum("ij,ik,i->jk", X - offset, Y - target_offset, W), rtol=1e-12, atol=1e-9)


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


def test_unrepresentative_pivots_are_replaced_by_the_means(monkeypatch):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    from mlxlearn._kernels import ridge_host

    rng = np.random.default_rng(512)
    # All the pivot probes happen to be atypical. An uncentered Gram would
    # lose every digit of these columns after their means are removed.
    x, y = rng.normal(size=(2048, 16)), rng.normal(size=(2048, 1))
    atypical = np.linspace(0, len(x)-1, 9, dtype=np.intp)
    weights = rng.uniform(0.1, 1.5, size=len(x))
    weights[atypical] = 1e-30
    shift = 2.**40
    x[:, 3] += shift
    y[:, 0] -= shift
    X, Y = x.copy(), y.copy()
    X[:, 3] -= shift
    Y[:, 0] += shift
    for table, exact, column, offset in ((x, X, 3, shift), (y, Y, 0, -shift)):
        table[atypical, column] = 0
        exact[atypical, column] = -offset
    passes = []
    native = ridge_host._native
    monkeypatch.setattr(ridge_host, "_native", SimpleNamespace(
        stream_moments=lambda *arguments: passes.append(1) or native.stream_moments(*arguments)))
    gram, cross, xm, ym, xa, ya = fused_primal_moments(x, y, weights, center=True)
    assert len(passes) == 2
    X -= np.average(X, axis=0, weights=weights)
    Y -= np.average(Y, axis=0, weights=weights)
    np.testing.assert_allclose(gram, X.T @ (weights[:, None]*X), rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(cross, X.T @ (weights[:, None]*Y), rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose([xa[3] + xm[3], ya[0] + ym[0]], [shift, -shift], rtol=1e-12)


@pytest.mark.parametrize("kind", ["counts", "indicators", "constant", "nonpositive"])
def test_one_sided_columns_with_zeros_take_one_pass(monkeypatch, kind):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    from mlxlearn._kernels import ridge_host

    rng = np.random.default_rng(7)
    x = {"counts": lambda: rng.integers(0, 90, (3000, 12)), "indicators": lambda: rng.random((3000, 12)) < 0.95,
         "constant": lambda: np.full((3000, 12), 0.1), "nonpositive": lambda: -rng.integers(0, 90, (3000, 12))}[kind]()
    x, y = x.astype(np.float64), rng.normal(size=(3000, 1))
    passes = []
    native = ridge_host._native
    monkeypatch.setattr(ridge_host, "_native", SimpleNamespace(
        stream_moments=lambda *arguments: passes.append(1) or native.stream_moments(*arguments)))
    gram, cross, *_ = fused_primal_moments(x, y, None, center=True)
    assert len(passes) == 1
    if kind == "constant":
        assert not gram.any() and not cross.any()
    centered = x - x.mean(axis=0)
    np.testing.assert_allclose(gram, centered.T @ centered, rtol=1e-11, atol=1e-10)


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
    translation = 1_000_000
    alpha = 22.0
    x[:, 0] += translation
    with config_context(device="cpu"):
        model = Ridge(alpha=alpha).fit(x, y)

    # Orthogonality gives the unrounded Ridge slope exactly as n/(n+alpha).
    # At this translation its intercept rounds one float32 step away from
    # the optimal intercept for the stored slopes that define predict().
    exact_slope = len(x) / (len(x) + alpha)
    expected_slopes = np.zeros(x.shape[1], dtype=np.float32)
    expected_slopes[0] = exact_slope
    np.testing.assert_array_equal(model.coef_, expected_slopes)
    intercept = y.mean(dtype=np.float64) - x.mean(axis=0, dtype=np.float64) @ model.coef_.astype(np.float64)
    expected_intercept = np.float32(intercept)
    assert expected_intercept != np.float32(-translation * exact_slope)
    assert model.intercept_ == expected_intercept
