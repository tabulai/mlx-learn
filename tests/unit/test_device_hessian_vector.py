"""Numerical checks of the one-pass Hessian-vector kernel."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlxlearn_device._hessian_vector import _fused_hvp


def _reference(X, curvature, vector, regularization):
    X, curvature, vector, regularization = (
        np.asarray(value, dtype=np.float64) for value in (X, curvature, vector, regularization))
    d = X.shape[1]
    weighted = curvature * (X @ vector[:d] + (vector[d] if len(vector) > d else 0))
    result = X.T @ weighted
    if len(vector) > d:
        result = np.append(result, weighted.sum())
    return result + regularization * vector


def test_import_does_not_require_numpy_or_sklearn():
    source_path = Path(__file__).resolve().parents[2] / "src"
    source = textwrap.dedent(f"""
        import builtins, sys
        root = {str(source_path)!r}
        sys.path.insert(0, root)
        orig = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split('.')[0] in ('numpy', 'sklearn'):
                raise AssertionError(name)
            return orig(name, *args, **kwargs)
        builtins.__import__ = guarded
        import mlxlearn_device._hessian_vector
        assert 'numpy' not in sys.modules and 'sklearn' not in sys.modules
    """)
    subprocess.run([sys.executable, "-c", source], check=True, timeout=20)


@pytest.mark.gpu
@pytest.mark.parametrize("intercept", [False, True])
@pytest.mark.parametrize("n, d", [(1, 1), (65, 40), (300, 1024), (129, 1025), (90, 4096), (16_400, 70)])
def test_product_matches_float64(n, d, intercept):
    rng = np.random.default_rng(n + d)
    X = rng.normal(size=(n, d)).astype(np.float32)
    curvature = (rng.uniform(0, 0.25 / n, n) * (np.arange(n) % 7 != 3)).astype(np.float32)
    vector = rng.normal(size=d + intercept).astype(np.float32)
    regularization = np.full(d + intercept, 1e-3, np.float32)
    regularization[d:] = 0
    product = _fused_hvp(*map(mx.array, (X, curvature, vector, regularization)))
    expected = _reference(X, curvature, vector, regularization)
    np.testing.assert_allclose(np.asarray(product), expected, atol=2e-6 * np.abs(expected).max() + 1e-7)


@pytest.mark.gpu
def test_a_transposed_view_is_read_in_its_logical_order():
    X = mx.random.normal((80, 65), key=mx.random.key(0)).T[:, ::2]
    curvature, vector = mx.full((65,), 0.01), mx.arange(41, dtype=mx.float32) / 41
    regularization = mx.zeros((41,))
    np.testing.assert_allclose(
        np.asarray(_fused_hvp(X, curvature, vector, regularization)),
        _reference(X, curvature, vector, regularization), rtol=1e-4, atol=1e-6)


@pytest.mark.gpu
def test_zero_curvature_hides_overflow_and_invalid_curvature_does_not_pass():
    X = mx.array([[1e38, -1e38], [0.0, 0.0]], mx.float32)
    vector = mx.array([10.0, -10.0, 2.0], mx.float32)

    def product(curvature):
        return np.asarray(_fused_hvp(X, mx.array(curvature, mx.float32), vector, mx.zeros((3,))))

    assert np.isfinite(product([0.0, 1.0])).all()
    for curvature in ([1.0, 0.0], [0.0, -1.0], [0.0, float("inf")], [0.0, float("nan")]):
        assert not np.isfinite(product(curvature)).all()


@pytest.mark.gpu
def test_three_way_cross_block_nullspace_and_symmetric_action():
    rng = np.random.default_rng(9201)
    # Integer values make col[511] = col[0] + col[256] exact in float32.
    design = rng.integers(-3, 4, (513, 513)).astype(np.float32)
    design[:, 511] = design[:, 0] + design[:, 256]
    null = np.zeros(514, dtype=np.float32)
    null[0], null[256], null[511] = 1.0, 1.0, -1.0
    assert np.array_equal(design.astype(np.float64) @ null[:513].astype(np.float64), np.zeros(513))
    X, null = mx.array(design), mx.array(null)
    curvature = mx.array(rng.uniform(0.0, 0.01, 513).astype(np.float32))
    regularization = mx.concatenate([mx.full((513,), 1e-4), mx.zeros((1,))])
    u, v = (mx.array(rng.standard_normal(514, dtype=np.float32)) for _ in range(2))
    Hu, Hv, Hnull = (_fused_hvp(X, curvature, value, regularization) for value in (u, v, null))
    mx.eval(Hu, Hv, Hnull)
    null_residual = float(mx.max(mx.abs(Hnull - regularization * null)))
    projected_leak = abs(float(mx.sum(null * (Hv - regularization * v))))
    lhs, rhs = float(mx.sum(u * Hv)), float(mx.sum(v * Hu))
    assert null_residual < 1e-4
    assert projected_leak < 1e-3
    assert abs(lhs - rhs) <= 1e-4 * max(abs(lhs), abs(rhs), 1.0)
