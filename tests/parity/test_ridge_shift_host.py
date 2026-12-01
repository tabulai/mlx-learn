"""Original-data oracles for certified shared Cholesky fits."""

import numpy as np
import pytest
from scipy import linalg

from mlxlearn import config_context
from mlxlearn.linear_model import Ridge


@pytest.mark.parametrize(("dual", "dtype"), [(False, np.float32), (True, np.float64)])
def test_weighted_shifted_fit_with_translated_features(dual, dtype):
    h = linalg.hadamard(512).astype(dtype)
    if dual:
        x = np.tile(h, (1, 4))
        weight = (np.arange(len(x)) % 4 != 0).astype(dtype)
    else:
        x = np.concatenate([h, h, -h, -h])
        weight = np.repeat(np.array([0, 2, 0.5, 1.5], dtype=dtype), len(h))
    translation = 2**16 if dtype == np.float32 else 2**36
    x[:, 1] += dtype(translation)
    y = np.random.default_rng(81).normal(size=(len(x), 9)).astype(dtype)
    y[:, 0] = 0
    alpha = np.geomspace(0.5, 32, y.shape[1]).astype(dtype)
    with config_context(device="auto"):
        fit = Ridge(alpha=alpha).fit(x, y, sample_weight=weight)

    # Tall: orthogonal weighted columns. Wide: equally long orthogonal active
    # rows, and centering projects onto their mean-zero subspace.
    xmean = np.average(x.astype(np.float64), axis=0, weights=weight)
    ymean = np.average(y.astype(np.float64), axis=0, weights=weight)
    centered = x.astype(np.float64) - xmean
    expected = centered.T @ (weight[:, None] * (y-ymean)) / (2048. + alpha.astype(np.float64))
    assert fit.execution_backend_ == "cpu"
    assert fit.ridge_method_ == "mixed-cholesky"
    assert fit.solver_ == "cholesky"
    tolerance = 3e-6 if dtype == np.float32 else 1e-9
    np.testing.assert_allclose(fit.coef_.T, expected, rtol=tolerance, atol=tolerance*0.05)
    np.testing.assert_allclose(fit.intercept_, ymean - xmean @ expected, rtol=5*tolerance, atol=tolerance)


def test_tiny_shift_nearly_singular_design_preserves_weak_direction():
    h = np.tile(linalg.hadamard(512).astype(np.float64), (2, 1))
    epsilon = 2.**-22
    x = h.copy()
    x[:, 0], x[:, 1] = h[:, 0] + epsilon*h[:, 1], h[:, 0] - epsilon*h[:, 1]
    alpha = np.geomspace(1e-10, 1e-7, 9)
    y = np.broadcast_to(h[:, 1:2], (len(h), len(alpha))).copy()
    with config_context(device="cpu"):
        fit = Ridge(alpha=alpha, fit_intercept=False).fit(x, y)

    # The response is exactly the weak left singular vector, independent of
    # orthogonal columns. Its two opposite coefficient entries are known.
    expected = len(h) * epsilon / (2 * len(h) * epsilon**2 + alpha)
    assert fit.ridge_method_ == "svd"
    np.testing.assert_allclose(fit.coef_[:, 0], expected, rtol=2e-8)
    np.testing.assert_allclose(fit.coef_[:, 1], -expected, rtol=2e-8)
    np.testing.assert_allclose(fit.coef_[:, 2:], 0., atol=2e-8)


def test_uncertified_host_shift_candidate_retries_double(monkeypatch):
    from mlxlearn._kernels import ridge_shift_host

    x = np.tile(linalg.hadamard(512).astype(np.float64), (2, 1))
    alpha = np.arange(1., 10.)
    y = np.random.default_rng(121).normal(size=(len(x), len(alpha)))
    calls = []

    def stalled(x, xoff, root, alpha):
        def solve(rhs):
            calls.append(True)
            return np.zeros_like(rhs)
        return solve, x.size

    monkeypatch.setattr(ridge_shift_host, "shifted_cholesky", stalled)
    with config_context(device="cpu"):
        fit = Ridge(alpha=alpha, fit_intercept=False).fit(x, y)
    assert calls and fit.ridge_method_ == "shared-cholesky"
    np.testing.assert_allclose(fit.coef_.T, (x.T @ y) / (len(x) + alpha), atol=2e-12)
