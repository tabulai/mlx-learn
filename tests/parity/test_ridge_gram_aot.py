"""Precompiled tall Ridge sufficient statistics on original array layouts."""

import numpy as np
import pytest

from mlxlearn import gpu_available
from mlxlearn._kernels.ridge_aot import _runtime
from mlxlearn._kernels.ridge_gram import _gram_layout


@pytest.mark.parametrize("dtype,weighted,displaced,center", [
    (np.float32, False, False, True),
    (np.float32, False, False, False),
    (np.float32, False, True, True),
    (np.float32, True, True, True),
    (np.float64, True, False, True),
])
def test_precompiled_gram_centering_weights_and_tail(dtype, weighted, displaced, center):
    runtime = _runtime()
    if runtime is None or not hasattr(runtime[0], "gram") or not gpu_available():
        pytest.skip("Precompiled Ridge Gram unavailable")
    rng = np.random.default_rng(933)
    n, d = 32769, 136
    offset = int(displaced)
    storage = rng.standard_normal(n * d + offset, dtype=dtype)
    x = storage[offset:].reshape(n, d)
    if center:
        x += 2. ** (15 if dtype == np.float32 else 38)
    x.flags.writeable = False
    y = rng.normal(size=n)
    xoff = x.mean(axis=0, dtype=np.float64) if center else None
    yoff = np.array([0.3274]) if center else None
    root = rng.uniform(.3, 1.8, n) if weighted else None
    a = x - xoff if center else x.astype(np.float64)
    z = y - yoff if center else y.copy()
    if weighted:
        root[::7] = 0.
        a *= root[:, None]
        z *= root
    native, path = runtime
    out = native.gram(x, y, xoff, yoff, root, _gram_layout(n, d, False)[3], path)
    assert out is not None
    gram = np.frombuffer(out[0], dtype=np.float32).reshape(d, d)
    cross = np.frombuffer(out[1], dtype=np.float32)
    np.testing.assert_array_equal(gram, gram.T)
    for actual, expected in ((gram, a.T @ a), (cross, a.T @ z)):
        assert np.linalg.norm(actual - expected) <= 2e-6 * np.linalg.norm(expected)


def test_precompiled_gram_declines_unsupported_layout():
    runtime = _runtime()
    if runtime is None or not hasattr(runtime[0], "gram"):
        pytest.skip("Precompiled Ridge Gram unavailable")
    x = np.empty((32768, 131), dtype=np.float32)
    native, path = runtime
    assert native.gram(x, x[:, 0], None, None, None, 256, path) is None


def test_public_gram_can_fall_back_to_mlx(monkeypatch):
    from types import SimpleNamespace

    from mlxlearn import config_context
    from mlxlearn._kernels import ridge_aot, ridge_gram
    from mlxlearn.linear_model import Ridge

    runtime = ridge_aot._runtime()
    if runtime is None or not hasattr(runtime[0], "gram") or not gpu_available():
        pytest.skip("Precompiled Ridge Gram unavailable")
    native, library = runtime
    calls = []

    def gram(*args):
        out = native.gram(*args)
        calls.append(out is not None)
        return out

    rng = np.random.default_rng(645)
    x = rng.normal(size=(32768, 128)).astype(np.float32)
    y = rng.normal(size=len(x)).astype(np.float32)
    mlx_gram = ridge_gram.ridge_gram
    mlx_calls = []

    def fallback(*args, **kwargs):
        mlx_calls.append(True)
        return mlx_gram(*args, **kwargs)

    monkeypatch.setattr(ridge_gram, "ridge_gram", fallback)
    with config_context(device="gpu"):
        monkeypatch.setattr(ridge_aot, "_runtime", lambda: (SimpleNamespace(gram=gram), library))
        precompiled = Ridge().fit(x, y)
        assert calls == [True] and not mlx_calls
        declining = SimpleNamespace(gram=lambda *args: None)
        monkeypatch.setattr(ridge_aot, "_runtime", lambda: (declining, library))
        portable = Ridge().fit(x, y)
        assert mlx_calls == [True]
    assert precompiled.execution_backend_ == portable.execution_backend_ == "mlx"
    np.testing.assert_allclose(precompiled.coef_, portable.coef_, atol=3e-8, rtol=2e-5)
