"""Build-time Metal kernels must preserve the original Ridge equations."""

import numpy as np
import pytest
from scipy import linalg

from mlxlearn import gpu_available
from mlxlearn._kernels import ridge_aot


def test_stale_editable_extension_declines_before_device_setup(monkeypatch):
    from mlxlearn import _kernels
    from mlxlearn._kernels import ridge_host

    monkeypatch.setattr(ridge_host, "_native", None)
    monkeypatch.setattr(_kernels, "_ridge_metal_native", object(), raising=False)
    assert ridge_aot._runtime.__wrapped__() is None


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_precompiled_system_and_reused_rhs(dual, dtype):
    if not ridge_aot.installed() or not gpu_available():
        pytest.skip("Precompiled Ridge Metal library unavailable")
    rng = np.random.default_rng(1039)
    n, d = (256, 4097) if dual else (4097, 256)
    origin = dtype(2**18 if dtype == np.float32 else 2**45)
    x = (origin + rng.normal(size=(n, d))).astype(dtype)
    center = np.full(d, float(origin) + 0.013, dtype=np.float64)
    y = (2.25 + rng.normal(size=n)).astype(dtype)
    yoff = np.array([2.25])
    root = rng.uniform(.6, 1.4, n)
    root[::17] = 0
    x.flags.writeable = False
    alpha = 15.
    z, refine = ridge_aot.single_system(x, y, [alpha], dual, center, yoff, root, 40)
    a = (x.astype(np.float64) - center) * root[:, None]
    yw = (y - yoff.astype(np.float64)) * root
    g = a @ a.T if dual else a.T @ a
    rhs = yw if dual else a.T @ yw
    assert refine.gram_trace == pytest.approx(np.trace(g), rel=3e-6)
    g.flat[::len(g)+1] += alpha
    expected = linalg.solve(g, rhs, assume_a="pos")
    np.testing.assert_allclose(z[:, 0], expected, rtol=2e-4, atol=2e-7)
    # A correction can be much smaller than a representable float32. The
    # normalization crosses the native boundary and restores its units.
    rhs = rng.normal(size=(len(g), 1))
    if dual:
        rhs[root == 0] = 0
    expected = linalg.solve(g, rhs, assume_a="pos")
    out = refine(rhs * 1e-100, iterations=40)
    error = linalg.norm(out * 1e100 - expected) / linalg.norm(expected)
    assert error < 3e-5


def test_public_ridge_refines_native_solution_and_can_decline(monkeypatch):
    if not ridge_aot.installed() or not gpu_available():
        pytest.skip("Precompiled Ridge Metal library unavailable")
    from mlxlearn import config_context
    from mlxlearn.linear_model import Ridge

    rng = np.random.default_rng(611)
    x = rng.normal(size=(4096, 512))
    y = rng.normal(size=len(x))
    xc = x - x.mean(axis=0)
    gram = xc.T @ xc
    gram.flat[::513] += 2.
    expected = linalg.solve(gram, xc.T @ (y-y.mean()), assume_a="pos")
    original = ridge_aot.single_system
    called = []

    def record(*args):
        result = original(*args)
        called.append(result is not None)
        return result

    monkeypatch.setattr(ridge_aot, "single_system", record)
    with config_context(device="gpu"):
        fit = Ridge(alpha=2.).fit(x, y)
        assert called == [True]
        monkeypatch.setattr(ridge_aot, "_runtime", lambda: None)
        fallback = Ridge(alpha=2.).fit(x, y)
        assert called == [True, False]
    for model in (fit, fallback):
        assert model.execution_backend_ == "mlx"
        np.testing.assert_allclose(model.coef_, expected, atol=3e-10, rtol=2e-8)


@pytest.mark.parametrize("dual", [False, True])
def test_compressed_metal_refinement_recovers_within_block_dynamic_range(monkeypatch, dual):
    if not ridge_aot.installed() or not gpu_available():
        pytest.skip("Precompiled Ridge Metal library unavailable")
    from mlxlearn import config_context
    from mlxlearn.linear_model import Ridge

    rng = np.random.default_rng(175)
    side, depth = 516, 4161  # A four-column tail in the final 32-lane group.
    x = rng.normal(size=(side, depth) if dual else (depth, side)).astype(np.float32)
    # In both orientations put a narrow and a wide coordinate in each block.
    # Their amplitudes differ by more than can be represented by one shared scale.
    if dual:
        x[1::32] *= .00003
        x[2::32] *= 4
    else:
        x[:, 1::32] *= .00003
        x[:, 2::32] *= 4
    y = rng.normal(size=len(x)).astype(np.float32)
    alpha = 40.
    seen = []
    original = ridge_aot.single_system

    def check(*args, **kwargs):
        found = original(*args, **kwargs)
        seen.append(found is not None)
        return found

    monkeypatch.setattr(ridge_aot, "single_system", check)
    with config_context(device="gpu"):
        fit = Ridge(alpha=alpha).fit(x, y)
    assert seen == [True]
    a = x.astype(np.float64) - x.mean(axis=0, dtype=np.float64)
    target = y.astype(np.float64) - y.mean(dtype=np.float64)
    g = a @ a.T if dual else a.T @ a
    g.flat[::len(g)+1] += alpha
    expected = linalg.solve(g, target if dual else a.T @ target, assume_a="pos")
    if dual:
        expected = a.T @ expected
    assert np.linalg.norm(fit.coef_ - expected) <= 1.05e-5*np.linalg.norm(expected)


def test_auto_fit_can_use_cpu_when_native_and_mlx_are_unavailable(monkeypatch):
    from mlxlearn._common import device
    from mlxlearn._kernels import ridge_gram
    from mlxlearn._solvers.ridge import solve_ridge

    rng = np.random.default_rng(240)
    x = rng.normal(size=(2048, 256))
    y = rng.normal(size=2048)
    monkeypatch.setattr(ridge_aot, "single_system", lambda *args: None)
    monkeypatch.setattr(device, "gpu_available", lambda: False)

    def unexpected(*args, **kwargs):
        pytest.fail("Attempted an MLX kernel without an available GPU")

    monkeypatch.setattr(ridge_gram, "_cg_system", unexpected)
    monkeypatch.setattr(ridge_gram, "ridge_gram", unexpected)
    solution = solve_ridge(x, y, alpha=[1.], backend="mlx", fit_intercept=False, deferred_device=True)
    expected = linalg.solve(x.T @ x + np.eye(256), x.T @ y, assume_a="pos")
    assert solution.backend == "cpu"
    np.testing.assert_allclose(solution.coef[0], expected, atol=1e-12)


def test_concurrent_native_fits_keep_distinct_designs():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    if not ridge_aot.installed() or not gpu_available():
        pytest.skip("Precompiled Ridge Metal library unavailable")
    together = Barrier(2)

    def check(seed):
        rng = np.random.default_rng(seed)
        # Same allocation size across sessions, different data at a page offset.
        x = rng.normal(size=2048 * 256 + 3).astype(np.float32)[3:].reshape(2048, 256)
        x.flags.writeable = False
        y = rng.normal(size=2048).astype(np.float32)
        a = x.astype(np.float64)
        rhs = rng.normal(size=(256, 1))
        expected = linalg.solve(a.T @ a + 10 * np.eye(256), rhs, assume_a="pos")
        for _ in range(2):
            _, solve = ridge_aot.single_system(x, y, [10.], False, None, None, None, 24)
            together.wait(timeout=20)
            actual = solve(rhs)
            np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=3e-9)
            del solve

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(check, (127, 831)))


@pytest.mark.parametrize("translated", [False, True])
def test_wide_paired_refinement_matches_centered_dual(translated, monkeypatch):
    runtime = ridge_aot._runtime()
    if runtime is None or not hasattr(runtime[0], "cg_start_refined") or not gpu_available():
        pytest.skip("Precompiled dual refinement unavailable")
    from mlxlearn import config_context
    from mlxlearn.linear_model import Ridge

    refined = runtime[0].cg_start_refined
    used = []

    def record(*args):
        state = refined(*args)
        used.append(state is not None)
        return state

    monkeypatch.setattr(runtime[0], "cg_start_refined", record)
    rng = np.random.default_rng(7501)
    n, d = 1028, 3717  # partial tiles in both projections
    x = rng.normal(size=(n, d))
    if translated:
        x += 46912496118442.586
    y = rng.normal(size=n)
    # Center the already-rounded input around an actual row in float64.
    centered = x - x[0]
    centered -= centered.mean(axis=0)
    gram = centered @ centered.T
    gram.flat[::n+1] += 2.5
    expected = centered.T @ linalg.solve(gram, y-y.mean(), assume_a="pos")
    with config_context(device="gpu"):
        model = Ridge(alpha=2.5).fit(x, y)
    assert used == [True]
    assert model.ridge_method_ == "metal-cg"
    assert linalg.norm(model.coef_ - expected) <= 2e-9 * linalg.norm(expected)


@pytest.mark.parametrize("has_refined", [False, True])
def test_dual_refinement_declines_to_existing_native_solver(monkeypatch, has_refined):
    from types import SimpleNamespace

    calls = []
    native = SimpleNamespace(cg_start=lambda *args: calls.append("original"))
    if has_refined:
        native.cg_start_refined = lambda *args: calls.append("refined")
    monkeypatch.setattr(ridge_aot, "_runtime", lambda: (native, "unused"))
    x = np.empty((1024, 3072))
    y = np.zeros((1024, 1))
    assert ridge_aot.single_system(x, y, [1.0], True, np.zeros(3072), np.zeros(1), None, 24) is None
    assert calls == (["refined", "original"] if has_refined else ["original"])


def test_dual_pair_falls_back_for_differences_of_a_few_ulps(monkeypatch):
    runtime = ridge_aot._runtime()
    if runtime is None or not hasattr(runtime[0], "cg_start_refined") or not gpu_available():
        pytest.skip("Precompiled dual refinement unavailable")
    rng = np.random.default_rng(5771)
    n, d = 1024, 3072
    origin = 46912496118442.586
    # The mean has a nonzero low significand. Splitting the absolute doubles
    # separately can be less accurate than one ULP of their difference.
    deviations = rng.integers(-3, 4, size=(n//2, d)) * np.spacing(origin)
    a = np.concatenate((deviations, -deviations))
    x = origin + a
    y = rng.normal(size=n)
    center = np.full(d, origin)
    yoff = np.array([y.mean()])
    alpha = 0.5
    refined = runtime[0].cg_start_refined
    declined = []

    def record(*args):
        state = refined(*args)
        declined.append(state is None)
        return state

    monkeypatch.setattr(runtime[0], "cg_start_refined", record)
    z, _ = ridge_aot.single_system(x, y, [alpha], True, center, yoff, None, 24)
    assert declined == [True]
    rhs = (y-yoff)[:, None]
    defect = rhs - a @ (a.T @ z) - alpha*z
    assert linalg.norm(defect) <= 2e-6 * linalg.norm(rhs)


@pytest.mark.parametrize("n,d,origin", [(6691, 772, 0.), (7307, 1124, 46912496118442.586)])
def test_primal_paired_refinement_certified_on_partial_tiles(n, d, origin, monkeypatch):
    runtime = ridge_aot._runtime()
    if runtime is None or not hasattr(runtime[0], "cg_start_primal_refined") or not gpu_available():
        pytest.skip("Precompiled primal refinement unavailable")
    from mlxlearn import config_context
    from mlxlearn.linear_model import Ridge

    calls = []
    refine = runtime[0].cg_start_primal_refined

    def record(*args):
        state = refine(*args)
        calls.append(state is not None)
        return state

    monkeypatch.setattr(runtime[0], "cg_start_primal_refined", record)
    rng = np.random.default_rng(74499)
    x = origin + rng.normal(size=(n, d))
    y = rng.normal(size=n)
    penalty = 1.37
    with config_context(device="gpu"):
        model = Ridge(alpha=penalty).fit(x, y)
    assert calls == [True]
    assert model.ridge_method_ == "metal-cg"
    centered = x - x[0]
    centered -= centered.mean(axis=0)
    b = model.coef_
    defect = centered.T @ (y-y.mean() - centered @ b) - penalty*b
    assert linalg.norm(defect) <= 2.1e-9 * penalty * linalg.norm(b)


def test_primal_refinement_declines_to_mlx_at_moderate_width(monkeypatch):
    from types import SimpleNamespace

    calls = []
    native = SimpleNamespace(cg_start_primal_refined=lambda *args: calls.append("refined"))
    monkeypatch.setattr(ridge_aot, "_runtime", lambda: (native, "unused"))
    x = np.empty((18432, 768))
    y = np.zeros(len(x))
    assert ridge_aot.single_system(x, y, [1.], False, np.zeros(768), np.zeros(1), None, 10) is None
    assert calls == ["refined"]
