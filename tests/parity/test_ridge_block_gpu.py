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


@pytest.mark.parametrize(("x_scale", "alpha", "mixed_signs"), [
    (1e10, 1e26, False),
    (2e18, 1e38, True),
], ids=["cross-overflow", "opposing-gram-partials"])
def test_overflowing_block_moments_fall_back_to_double(x_scale, alpha, mixed_signs):
    if not gpu_available():
        pytest.skip("Metal unavailable")
    n, d, k = 1024, 512, 9
    y_scale = 1e30
    x = np.full((n, d), x_scale)
    y = np.full((n, k), y_scale)
    active = d
    if mixed_signs:
        # This column is orthogonal to the response and the remaining
        # columns. Its off-diagonal Gram tiles overflow with opposite signs.
        x[n//2:, 0] *= -1
        active -= 1
    with config_context(device="gpu"), np.errstate(all="raise"):
        model = Ridge(alpha=alpha, fit_intercept=False).fit(x, y)
    coef = n * x_scale * y_scale / (alpha + n * active * x_scale**2)
    expected = np.full((k, d), coef)
    if mixed_signs:
        expected[:, 0] = 0
    assert model.execution_backend_ == "cpu"
    np.testing.assert_allclose(model.coef_, expected, rtol=1e-8, atol=1e-10 * coef)


def test_resident_cross_moment_preserves_target_scales():
    if not gpu_available():
        pytest.skip("Metal unavailable")
    import mlx.core as mx

    from mlxlearn._kernels.ridge_gram_fast import shifted_gram_solver

    # Each column is normalized separately. Both the original Metal RHS
    # and double-precision host corrections must preserve its units.
    rng = np.random.default_rng(315)
    diagonal = np.linspace(1, 3, 129, dtype=np.float32)
    shifts = np.geomspace(0.1, 20, 9)
    unit = np.geomspace(1e-28, 1e28, len(shifts))
    rhs = np.ascontiguousarray(rng.normal(size=(129, len(shifts))) * unit, dtype=np.float32)
    rhs[:, 0] = 0
    expected = rhs / (diagonal[:, None] + shifts)
    with mx.stream(mx.gpu):
        solve = shifted_gram_solver(mx.diag(mx.array(diagonal)), shifts, 4)
        from_device = solve(mx.array(rhs))
        from_host = solve(rhs.astype(np.float64))
    for solution in (from_device, from_host):
        np.testing.assert_allclose(solution / unit, expected / unit, rtol=3e-6, atol=1e-7)


def test_block_gram_partial_depth_stays_within_direct_fallback_budget():
    from mlxlearn._kernels.ridge_gram import _gram_layout, ridge_gram_depth

    for n, d, dual in [(8193, 2049, False), (1024, 32769, True), (512, 4095, True)]:
        extent, depth, _, span, parts = _gram_layout(n, d, dual, block_solve=True)
        reduction = parts if depth >= 32768 and extent <= 1024 else 0
        assert min(depth, span) + reduction <= ridge_gram_depth(n, d, dual=dual)
        assert extent**2 * 4 * parts <= 64 * 1024**2
