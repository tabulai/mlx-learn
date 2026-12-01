"""Independent numerical checks for fused, shifted Metal Ridge solves."""

import numpy as np
import pytest
from scipy import linalg

from mlxlearn import config_context, gpu_available
from mlxlearn.linear_model import Ridge


@pytest.mark.parametrize("dual", [False, True])
def test_block_cg_matches_scaled_orthogonal_design(dual):
    if not gpu_available():
        pytest.skip("Metal unavailable")
    # The uncentered design has an exact singular decomposition in either
    # orientation. Odd target count and widely separated penalties exercise
    # the independent shifted recurrences, including an all-zero column.
    h = linalg.hadamard(512).astype(np.float64)
    scales = np.linspace(0.8, 1.3, len(h))
    a = np.tile(h * scales, (4, 1))
    x = np.ascontiguousarray(a.T if dual else a)
    n, d = x.shape
    k = 9
    penalties = np.geomspace(0.125, 200, k)
    rng = np.random.default_rng(81)
    y = rng.normal(size=(n, k))
    y[:, 0] = 0.0
    with config_context(device="gpu"):
        model = Ridge(alpha=penalties, fit_intercept=False).fit(x, y)
    if dual:
        expected = x.T @ (y / (2048 * scales[:, None]**2 + penalties))
    else:
        expected = (x.T @ y) / (2048 * scales[:, None]**2 + penalties)
    assert model.ridge_method_ == "metal-block-cg"
    np.testing.assert_allclose(model.coef_.T, expected, rtol=2e-8, atol=1e-10)


def test_failed_block_candidate_reuses_direct_gram(monkeypatch):
    if not gpu_available():
        pytest.skip("Metal unavailable")
    from mlxlearn._kernels import ridge_gram

    rng = np.random.default_rng(23)
    x = rng.normal(size=(1081, 513)).astype(np.float32)
    y = rng.normal(size=(1081, 8)).astype(np.float32)
    penalty = np.arange(1., 9.)
    orig = ridge_gram.ridge_block_system
    calls = []

    def stalled(*args, **kwargs):
        _, rhs, trace, direct = orig(*args, **kwargs)

        def reuse():
            calls.append(1)
            return direct()
        return lambda r, **kwargs: np.zeros_like(r), rhs, trace, reuse

    monkeypatch.setattr(ridge_gram, "ridge_block_system", stalled)
    with config_context(device="gpu"):
        model = Ridge(alpha=penalty, fit_intercept=False).fit(x, y)
    design = x.astype(np.float64)
    gram = design.T @ design
    cross = design.T @ y
    expected = np.stack([linalg.solve(gram + shift*np.eye(x.shape[1]), col, assume_a="pos")
                         for shift, col in zip(penalty, cross.T, strict=True)])
    assert calls == [1]
    assert model.ridge_method_ == "metal-gram"
    np.testing.assert_allclose(model.coef_, expected, atol=2e-6, rtol=2e-5)


def test_large_split_gram_reduction_has_a_matching_error_budget():
    if not gpu_available():
        pytest.skip("Metal unavailable")
    from mlxlearn._kernels.ridge_gram import _gram_layout, ridge_gram, ridge_gram_depth

    n, d = 32_769, 257
    # Every product and sum is exactly representable even at the edge tiles.
    rng = np.random.default_rng(409)
    x = rng.integers(-2, 3, (n, d), dtype=np.int8).astype(np.float32)
    y = x[:, 0].copy()
    gram, cross = ridge_gram(x, y)
    np.testing.assert_array_equal(gram, x.T @ x)
    np.testing.assert_array_equal(cross[:, 0], gram[:, 0])
    _, depth, _, span, parts = _gram_layout(n, d, False)
    assert ridge_gram_depth(n, d) >= min(depth, span) + parts
