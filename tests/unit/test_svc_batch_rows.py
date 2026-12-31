"""Working-set kernel batches preserve row ordering and precision."""

import mlx.core as mx
import numpy as np
import pytest

from mlxlearn._kernels import svc_cpu
from mlxlearn._kernels.kernels import ROW_BATCH, KernelSpec, build_kernel_rows, kernel_matrix

BACKENDS = ["cpu", pytest.param("mlx", marks=pytest.mark.skipif(
    not mx.metal.is_available(), reason="requires Metal"))]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly", "sigmoid"])
@pytest.mark.parametrize("features", [7, 32, 33, 129])
def test_every_row_source_matches_the_float64_kernel(backend, kernel, features):
    rng = np.random.default_rng(809)
    data = rng.normal(size=(137, features)).astype(np.float32)
    spec = KernelSpec(kernel, gamma=0.04, coef0=-0.1, degree=3)
    center = np.full(features, 0.25, np.float32)
    source = build_kernel_rows(data, spec, backend=backend, center=center)
    ids = [136, 0, 15, 15, 7]
    expected = svc_cpu.kernel(data[ids], data, spec)
    batch = source.rows(ids)
    assert batch.shape == expected.shape and batch.dtype == np.float32
    singles = np.stack([source.row(index) for index in ids])
    gram = kernel_matrix(spec, data, backend=backend, center=center, block_rows=50)[ids]
    for actual in (batch, singles, gram):
        if backend == "cpu":
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, rtol=8e-6, atol=4e-5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("size", [1, 5, ROW_BATCH - 1, ROW_BATCH, ROW_BATCH + 1, 2 * ROW_BATCH])
def test_a_row_does_not_depend_on_the_batch_it_is_computed_in(backend, size):
    # A working-set solver that sees two versions of one row need not converge.
    rng = np.random.default_rng(31)
    data = rng.normal(size=(900, 50)).astype(np.float32)
    source = build_kernel_rows(data, KernelSpec("rbf", gamma=0.02), backend=backend,
                               center=np.zeros(50, np.float32))
    every = np.vstack([source.rows(range(start, min(start + ROW_BATCH, 900)))
                       for start in range(0, 900, ROW_BATCH)])
    ids = rng.choice(900, size, replace=False)
    np.testing.assert_array_equal(source.rows(ids), every[ids])


@pytest.mark.parametrize("backend", BACKENDS)
def test_batch_rows_validate_indices_and_handle_empty_batch(backend):
    data = np.arange(28, dtype=np.float32).reshape(7, 4)
    source = build_kernel_rows(data, KernelSpec("rbf"), backend=backend)
    assert source.rows([]).shape == (0, 7)
    for indices in ([-1], [7], [2, 7]):
        with pytest.raises(IndexError):
            source.rows(indices)
    with pytest.raises(TypeError):
        source.rows([1.5])


@pytest.mark.parametrize("backend", BACKENDS)
def test_rows_own_their_data(backend):
    data = np.random.default_rng(2).normal(size=(40, 6))
    source = build_kernel_rows(data, KernelSpec("rbf", gamma=0.1), backend=backend)
    before = source.rows([3, 9])
    data[:] = 0
    np.testing.assert_array_equal(source.rows([3, 9]), before)


@pytest.mark.parametrize("backend", BACKENDS)
def test_translated_data_keeps_its_rbf_values(backend):
    rng = np.random.default_rng(23)
    data = (rng.normal(size=(43, 35)) + 1e5).astype(np.float32)
    data[7] = data[2]
    center = data.astype(np.float64).mean(axis=0).astype(np.float32)
    source = build_kernel_rows(data, KernelSpec("rbf", gamma=0.2), backend=backend, center=center)
    reference = np.exp(-0.2 * np.sum((data[2].astype(float) - data.astype(float))**2, axis=1))
    for row in (*source.rows([2, 7]), source.row(2), source.row(7)):
        np.testing.assert_allclose(row, reference, rtol=0, atol=1e-5)
