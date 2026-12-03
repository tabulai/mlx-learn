"""Check the fused single-target CG uploads on tile boundaries."""

import numpy as np
import pytest

from mlxlearn import gpu_available


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fused_cg_pack_centers_before_narrowing_and_forms_weighted_moments(dual, dtype):
    if not gpu_available():
        pytest.skip("Metal unavailable")
    import mlx.core as mx

    from mlxlearn._kernels.ridge_cg_fast import prepare_cg
    from mlxlearn._kernels.ridge_gram import _on_device, _weights

    rng = np.random.default_rng(8971)
    n, d = (2057, 521) if not dual else (521, 2057)
    # Both tiles have tails. The float32 center has a nonrepresentable low
    # part; a premature binary32 conversion erases the float64 variation.
    origin = dtype(2**18 if dtype == np.float32 else 2**50)
    step = float(np.spacing(origin))
    x = (origin + rng.integers(-16, 16, (n, d)) * step).astype(dtype)
    offset = np.full(d, float(origin) + (step/2 if dtype == np.float32 else step))
    y = rng.standard_normal((n, 1)).astype(dtype)
    root = rng.choice([0., 0.5, 1., 2.], size=n)
    weight = _weights(root)
    target = _on_device(y, None, weight)
    design, diagonal, rhs = prepare_cg(x, target, offset, weight, dual)
    mx.eval(design, diagonal, rhs)
    xc = (x.astype(np.float64) - offset) * root[:, None]
    yc = y.astype(np.float64) * root[:, None]
    np.testing.assert_array_equal(design, xc.T if dual else xc)
    np.testing.assert_allclose(diagonal, np.square(xc).sum(axis=1 if dual else 0), rtol=2e-6)
    expected = yc if dual else xc.T @ yc
    np.testing.assert_allclose(rhs, expected, rtol=2e-5, atol=4e-5)


def test_cg_pack_read_only_array_and_strided_fallback():
    if not gpu_available():
        pytest.skip("Metal unavailable")
    import mlx.core as mx

    from mlxlearn._kernels.ridge_cg_fast import prepare_cg
    from mlxlearn._kernels.ridge_gram import ridge_cg_system

    rng = np.random.default_rng(326)
    # Use a device-readable copy for the non-writeable C-order buffer. The
    # negative stride takes the ordinary upload and reaches the same solution.
    x = rng.standard_normal((2051, 513), dtype=np.float32)
    y = rng.standard_normal((len(x), 1), dtype=np.float32)
    x.flags.writeable = False
    packed = prepare_cg(x, mx.array(y), None, None, False)
    assert packed is not None
    np.testing.assert_array_equal(packed[0], x)
    assert prepare_cg(x[::-1], mx.array(y[::-1].copy()), None, None, False) is None
    forward, _ = ridge_cg_system(x, y, [2.0], iterations=20)
    reversed_rows, _ = ridge_cg_system(x[::-1], y[::-1], [2.0], iterations=20)
    a = x.astype(float)
    expected = np.linalg.solve(a.T @ a + 2.0*np.eye(x.shape[1]), a.T @ y)
    for solution in (forward, reversed_rows):
        np.testing.assert_allclose(solution, expected, rtol=1e-4, atol=2e-6)
