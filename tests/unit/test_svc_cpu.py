"""Independent references for SVC's host arithmetic, compiled and portable."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from mlxlearn._kernels import svc_cpu
from mlxlearn._kernels.kernels import KernelSpec, fits_float32, kernel_diagonal, offset_from_origin

KERNELS = [
    KernelSpec("linear"),
    KernelSpec("rbf", gamma=0.13),
    KernelSpec("sigmoid", gamma=0.13, coef0=-0.4),
    *(KernelSpec("poly", gamma=0.13, coef0=-0.4, degree=degree) for degree in (0, 1, 2, 3, 8, 17)),
]


def _reference(A, B, spec):
    """Kernel values in extended precision where the platform has it."""
    A, B = A.astype(np.longdouble), B.astype(np.longdouble)
    if spec.kernel == "rbf":
        return np.exp(-spec.gamma * ((A[:, None] - B[None]) ** 2).sum(axis=2))
    products = (A[:, None] * B[None]).sum(axis=2)
    if spec.kernel == "linear":
        return products
    values = spec.gamma * products + spec.coef0
    return np.tanh(values) if spec.kernel == "sigmoid" else values ** int(spec.degree)


@pytest.fixture
def native():
    if svc_cpu._native is None:
        pytest.skip("optional native SVC arithmetic extension is not built")
    return svc_cpu._native


@pytest.fixture(params=["compiled", "portable"])
def arithmetic(request, monkeypatch):
    if request.param == "portable":
        monkeypatch.setattr(svc_cpu, "_native", None)
    elif svc_cpu._native is None:
        pytest.skip("optional native SVC arithmetic extension is not built")


@pytest.mark.parametrize("spec", KERNELS, ids=lambda spec: f"{spec.kernel}{spec.degree}")
@pytest.mark.parametrize("shape", [(1, 1, 1), (3, 50, 1), (37, 41, 6), (130, 300, 33)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_kernel_is_the_float64_value_rounded_once(arithmetic, spec, shape, dtype):
    rows, columns, features = shape
    rng = np.random.default_rng(rows)
    A, B = (rng.normal(size=(n, features)).astype(dtype) / np.sqrt(features) for n in (rows, columns))
    B[: min(rows, columns)] = A[: min(rows, columns)]  # exact duplicates
    expected = _reference(A, B, spec)
    actual = svc_cpu.kernel(A, B, spec)
    assert actual.dtype == np.float32 and actual.shape == (rows, columns)
    tolerance = 1.01 * 2**-24 * np.abs(expected) + 1e-15
    assert np.all(np.abs(actual - expected) <= tolerance)
    if spec.kernel == "rbf":
        np.testing.assert_array_equal(actual.diagonal(), 1.0)
    gram = svc_cpu.kernel(A, None, spec)
    np.testing.assert_array_equal(gram, gram.T)
    np.testing.assert_allclose(gram, _reference(A, A, spec), rtol=1.01 * 2**-24, atol=1e-15)


@pytest.mark.parametrize("spec", KERNELS, ids=lambda spec: f"{spec.kernel}{spec.degree}")
def test_decision_matches_the_expansion_in_float64(arithmetic, spec):
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(45, 7)), rng.normal(size=(83, 7))
    weights, bias = rng.normal(size=(83, 3)), rng.normal(size=3)
    expected = (_reference(A, B, spec) @ weights.astype(np.longdouble) - bias).astype(np.float64)
    actual = svc_cpu.decision(A, B, weights, bias, spec)
    assert actual.dtype == np.float64
    scale = float(np.abs(_reference(A, B, spec)).max()) * np.abs(weights).sum(axis=0).max()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14 * max(scale, 1.0))
    # Without support vectors only the bias remains.
    np.testing.assert_array_equal(
        svc_cpu.decision(A, np.empty((0, 7)), np.empty((0, 3)), bias, spec), np.tile(-bias, (45, 1)))
    assert svc_cpu.decision(A[:0], B, weights, bias, spec).shape == (0, 3)


@pytest.mark.parametrize("scale", [1e-150, 1e-20, 1e5, 1e18, 1e150])
def test_rbf_values_do_not_depend_on_the_unit_of_the_data(arithmetic, scale):
    X = np.random.default_rng(8).normal(size=(60, 5))
    expected = svc_cpu.kernel(X, None, KernelSpec("rbf", gamma=0.2))
    actual = svc_cpu.kernel(X * scale, None, KernelSpec("rbf", gamma=0.2 / scale**2))
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=1e-7)


def test_rbf_resolves_close_rows_far_from_the_origin(arithmetic):
    # The expanded squared distance loses every digit here.
    X = 1e8 + np.arange(24, dtype=np.float64).reshape(12, 2) / 8
    spec = KernelSpec("rbf", gamma=0.5)
    expected = _reference(X, X, spec).astype(np.float64)
    np.testing.assert_allclose(svc_cpu.kernel(X, None, spec), expected, rtol=2e-7, atol=0)
    weights = np.ones((12, 1))
    np.testing.assert_allclose(svc_cpu.decision(X, X, weights, np.zeros(1), spec)[:, 0],
                               expected.sum(axis=1), rtol=1e-14)


def test_far_queries_do_not_become_neighbors(arithmetic):
    B = np.random.default_rng(1).normal(size=(9, 3))
    A = np.array([[1e200, 0, 0], [0, -1.7e308, 0], [3e38, 3e38, 3e38]])
    np.testing.assert_array_equal(svc_cpu.kernel(A, B, KernelSpec("rbf")), 0.0)


@pytest.mark.parametrize("degree", [sys.maxsize, sys.maxsize + 1, 2**70, 2**70 + 1])
def test_huge_degrees_keep_their_parity(arithmetic, degree):
    A, B = np.array([[1.0], [-1.0], [0.5], [-0.5], [0.0]]), np.array([[1.0]])
    actual = svc_cpu.kernel(A, B, KernelSpec("poly", gamma=1.0, coef0=0.0, degree=degree))
    np.testing.assert_array_equal(actual[:, 0], [1, 1 if degree % 2 == 0 else -1, 0, 0, 0])


@pytest.mark.parametrize("spec", KERNELS[:4], ids=lambda spec: spec.kernel)
def test_thread_count_does_not_change_kernels_or_decisions(native, monkeypatch, spec):
    rng = np.random.default_rng(12)
    A, B, weights, bias = (rng.normal(size=size) for size in ((900, 20), (1100, 20), (1100, 4), 4))
    results = []
    for threads in (1, 3, 12):
        monkeypatch.setattr(svc_cpu, "host_threads", lambda threads=threads: threads)
        results.append((svc_cpu.kernel(A, None, spec), svc_cpu.kernel(A, B, spec),
                        svc_cpu.decision(A, B, weights, bias, spec)))
    for other in results[1:]:
        for ours, reference in zip(other, results[0], strict=True):
            np.testing.assert_array_equal(ours, reference)


@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly", "sigmoid"])
@pytest.mark.parametrize("shape", [
    (1, 17000, 3, 1), (200, 5000, 30, 2), (260, 17000, 3, 1), (2300, 4500, 6, 1),
    (400, 2500, 5, 300), (300, 2500, 5, 2000),
])
def test_decisions_of_every_shape_agree_with_numpy(native, monkeypatch, kernel, shape):
    """Few and many queries, support vectors and pairs, which are cut into different tiles."""
    rows, support, features, pairs = shape
    rng = np.random.default_rng(rows)
    A, B = rng.normal(size=(rows, features)), rng.normal(size=(support, features))
    weights, bias = rng.normal(size=(support, pairs)), rng.normal(size=pairs)
    spec = KernelSpec(kernel, gamma=0.2, coef0=0.3, degree=3)
    values = svc_cpu._portable_kernel(A, B, spec)
    results = []
    for threads in (1, 5, 12):
        monkeypatch.setattr(svc_cpu, "host_threads", lambda threads=threads: threads)
        results.append(svc_cpu.decision(A, B, weights, bias, spec))
    np.testing.assert_allclose(results[0], values @ weights - bias, rtol=0,
                               atol=1e-14 * np.abs(values).max() * np.abs(weights).sum(axis=0).max())
    np.testing.assert_array_equal(results[1], results[0])
    np.testing.assert_array_equal(results[2], results[0])


@pytest.mark.parametrize("shape", [(7, 19, 1), (13, 21, 6), (0, 19, 3), (5, 0, 3)])
def test_contraction_matches_float64_reference(arithmetic, shape):
    rows, support, pairs = shape
    rng = np.random.default_rng(94)
    tile = rng.normal(size=(rows, support)).astype(np.float32)
    weights = rng.normal(size=(support, pairs))
    bias = rng.normal(size=pairs)
    actual = svc_cpu.contract(tile, weights, bias)
    expected = tile.astype(np.float64) @ weights - bias
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=2e-14)


def test_contraction_accumulates_in_float64(arithmetic):
    tile = np.ones((3, 300), np.float32)
    weights = np.tile([1e12, 1.0, -1e12], 100).reshape(-1, 1)
    np.testing.assert_array_equal(svc_cpu.contract(tile, weights, np.array([0.25])), np.full((3, 1), 99.75))


@pytest.mark.parametrize("support", [1, 15, 16, 33, 2203])
def test_contraction_of_a_row_does_not_depend_on_its_batch(native, support):
    rng = np.random.default_rng(support)
    tile, weights = rng.normal(size=(19, support)).astype(np.float32), rng.normal(size=(support, 1))
    together = svc_cpu.contract(tile, weights, np.zeros(1))
    for size in (1, 2, 5, 8):
        parts = [svc_cpu.contract(tile[top : top + size], weights, np.zeros(1)) for top in range(0, 19, size)]
        np.testing.assert_array_equal(np.concatenate(parts), together)


@pytest.mark.parametrize("shape", [(257, 2203, 1), (257, 2203, 6), (11, 17003, 3)])
def test_contraction_bounded_tiles_cover_row_and_support_tails(native, shape):
    rows, support, pairs = shape
    rng = np.random.default_rng(93)
    tile = rng.normal(size=(rows, support)).astype(np.float32)
    weights = rng.normal(size=(support, pairs))
    bias = rng.normal(size=pairs)
    expected = tile.astype(np.float64) @ weights - bias
    np.testing.assert_allclose(svc_cpu.contract(tile, weights, bias), expected,
                               atol=3e-12, rtol=5e-13)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_variance_and_mean_match_independent_references(arithmetic, dtype):
    rng = np.random.default_rng(12)
    X = rng.normal(size=(231, 13)).astype(dtype)
    assert svc_cpu.variance(X) == pytest.approx(np.var(X, dtype=np.float64), rel=3e-15)
    np.testing.assert_allclose(svc_cpu.column_mean(X), X.mean(axis=0, dtype=np.float64),
                               atol=5e-16, rtol=5e-15)


@pytest.mark.parametrize("offset,scale", [(1e12, 2**-10), (0.0, 1e-10), (1e30, 1e22)])
def test_statistics_preserve_small_variation_around_large_offsets(native, offset, scale):
    X = offset + np.arange(35, dtype=np.float64).reshape(7, 5) * scale
    # Shift the independent oracle before its mean, including on platforms
    # where np.longdouble is the same precision as float64.
    shifted = X - X[0, 0]
    mean = math.fsum(shifted.ravel()) / X.size
    expected = math.fsum((float(x) - mean) ** 2 for x in shifted.ravel()) / X.size
    assert svc_cpu.variance(X) == pytest.approx(expected, rel=3e-15, abs=0)
    expected_mean = [X[0, c] + math.fsum(X[:, c] - X[0, c]) / len(X)
                     for c in range(X.shape[1])]
    np.testing.assert_array_equal(svc_cpu.column_mean(X), expected_mean)
    assert svc_cpu.variance(np.full((4, 3), offset)) == 0.0


@pytest.mark.parametrize("kernel,degree", [
    ("linear", 3), ("rbf", 3), ("sigmoid", 3),
    ("poly", 0), ("poly", 1), ("poly", 2), ("poly", 3), ("poly", 9),
])
def test_kernel_diagonal_uses_float64_arithmetic(kernel, degree):
    X = np.array([[0.0, 0.25, -0.5], [3, 4, 0], [-1e8, 1.25, -1e8]], np.float32)
    spec = KernelSpec(kernel, gamma=0.125, coef0=-3.0, degree=degree)
    squares = np.sum(X.astype(np.float64) ** 2, axis=1)
    if kernel == "linear":
        expected = squares
    elif kernel == "rbf":
        expected = np.ones(len(X))
    elif kernel == "sigmoid":
        expected = np.tanh(spec.gamma * squares + spec.coef0)
    else:
        expected = (spec.gamma * squares + spec.coef0) ** degree
    np.testing.assert_allclose(kernel_diagonal(spec, X), expected, atol=2e-16, rtol=5e-15)


def _aggregate_reference(decision, classes):
    rows = decision.shape[0]
    ovo = np.zeros((rows, classes), np.int64)
    ovr = np.zeros((rows, classes), np.int64)
    confidence = np.zeros((rows, classes), np.float64)
    pair = 0
    for i in range(classes):
        for j in range(i + 1, classes):
            value = decision[:, pair]
            ovo[:, i] += value > 0
            ovo[:, j] += ~(value > 0)
            ovr[:, i] += ~(value < 0)
            ovr[:, j] += value < 0
            confidence[:, i] += value
            confidence[:, j] -= value
            pair += 1
    return ovo.argmax(axis=1), ovr + confidence / (3 * (np.abs(confidence) + 1))


@pytest.mark.parametrize("classes", [2, 3, 5, 10])
def test_multiclass_matches_vote_and_confidence_references(native, classes):
    rng = np.random.default_rng(81)
    decisions = rng.normal(size=(27, classes * (classes - 1) // 2))
    decisions[0] = 0  # exact pair boundary rules differ between OVO and OVR
    decisions[1] = -0.0
    decisions[2, ::2] = 0
    ovo, ovr = _aggregate_reference(decisions, classes)
    np.testing.assert_array_equal(svc_cpu.ovo_vote(decisions, classes), ovo)
    np.testing.assert_array_equal(svc_cpu.ovr_decision(decisions, classes), ovr)
    np.testing.assert_array_equal(svc_cpu.ovo_vote(decisions, classes, break_ties=True),
                                  ovr.argmax(axis=1))
    assert ovo[0] == classes - 1
    assert ovr[0].argmax() == 0


def test_multiclass_empty_rows_and_nonfinite_legacy_argmax(native):
    assert svc_cpu.ovo_vote(np.empty((0, 6)), 4).shape == (0,)
    assert svc_cpu.ovr_decision(np.empty((0, 6)), 4).shape == (0, 4)
    decision = np.array([[1.0, np.nan, 1.0], [np.inf, 0, -np.inf]])
    with np.errstate(invalid="ignore"):
        ovo, ovr = _aggregate_reference(decision, 3)
    np.testing.assert_array_equal(svc_cpu.ovo_vote(decision, 3), ovo)
    np.testing.assert_array_equal(svc_cpu.ovo_vote(decision, 3, break_ties=True),
                                  ovr.argmax(axis=1))


def test_reductions_defer_to_their_callers_without_the_extension(monkeypatch):
    monkeypatch.setattr(svc_cpu, "_native", None)
    assert svc_cpu.ovo_vote(None, 3) is None
    assert svc_cpu.ovr_decision(None, 3) is None
    assert svc_cpu.matches_float32(None, None) is None


def test_native_rejects_bad_shapes_types_aliases_and_outputs(native):
    tile = np.ones((2, 3), np.float32)
    weights = np.ones((3, 2))
    bias, output = np.zeros(2), np.empty((2, 2))
    unaligned = np.ndarray((2, 2), dtype=np.float64, buffer=bytearray(33), offset=1)
    readonly = output.copy()
    readonly.flags.writeable = False
    for arguments in (
        (tile.astype(np.float64), weights, bias, output),
        (tile, weights[:2], bias, output),
        (tile, weights, np.ones(3), output),
        (tile, weights, bias, weights[:2]),
        (tile[:, ::-1], weights, bias, output),
        (tile, weights, bias, unaligned),
        (tile, weights, bias, readonly),
    ):
        with pytest.raises((ValueError, BufferError)):
            native.contract(*arguments)
    with pytest.raises(ValueError):
        native.variance(np.ones((2, 3), dtype=np.int32))
    with pytest.raises(ValueError):
        native.variance(np.empty((0, 3)))
    with pytest.raises(ValueError):
        native.column_mean(np.ones((2, 3)), np.empty(2))
    with pytest.raises(ValueError):
        native.aggregate(np.ones((2, 3)), 4, 0, np.empty(2, np.int64))
    with pytest.raises(ValueError):
        native.aggregate(np.ones((2, 3)), 3, 1, np.empty((2, 2)))


def test_wrappers_copy_unaligned_inputs_before_native_call(native):
    tile = np.ndarray((2, 3), dtype=np.float32, buffer=bytearray(25), offset=1)
    weights = np.ndarray((3, 2), dtype=np.float64, buffer=bytearray(49), offset=1)
    bias = np.ndarray((2,), dtype=np.float64, buffer=bytearray(17), offset=1)
    tile[:] = [[1, 2, 3], [4, 5, 6]]
    weights[:] = [[2, 3], [4, 5], [6, 7]]
    bias[:] = [0.5, -0.5]
    np.testing.assert_array_equal(svc_cpu.contract(tile, weights, bias),
                                  tile.astype(np.float64) @ weights - bias)
    np.testing.assert_array_equal(svc_cpu.column_mean(tile), [2.5, 3.5, 4.5])


@pytest.mark.skipif(sys.platform != "darwin", reason="needs Accelerate")
def test_native_kernels_reject_bad_arguments(native):
    A, B = np.ones((4, 3)), np.ones((5, 3))
    good = {"A": A, "B": B, "norms": None, "kind": 1, "gamma": 0.5, "coef0": 0.0, "degree": 3,
            "threads": 2, "out": np.empty((4, 5), np.float32)}
    native.kernel(*good.values())
    for change in (
        {"A": A.astype(np.float32)}, {"A": A[:, :2].copy()}, {"A": A[:, ::-1]}, {"B": np.ones(5)},
        {"norms": np.ones(4)}, {"norms": np.ones(5, np.float32)}, {"kind": 7}, {"kind": -1}, {"degree": -1},
        {"out": np.empty((4, 5))}, {"out": np.empty((5, 4), np.float32)}, {"out": np.empty((4, 5), np.float32)[:, ::-1]},
    ):
        with pytest.raises((ValueError, BufferError, TypeError)):
            native.kernel(*{**good, **change}.values())
    good = {"A": A, "B": B, "weights": np.ones((5, 2)), "bias": np.zeros(2), "kind": 1, "gamma": 0.5,
            "coef0": 0.0, "degree": 3, "threads": 2, "out": np.empty((4, 2))}
    native.decide(*good.values())
    for change in ({"weights": np.ones((4, 2))}, {"bias": np.zeros(3)}, {"bias": None}, {"out": np.empty((4, 3))},
                   {"out": np.empty((4, 2), np.float32)}, {"B": np.ones((5, 4))}):
        with pytest.raises((ValueError, BufferError, TypeError)):
            native.decide(*{**good, **change}.values())


def test_offsets_lie_near_the_mean_and_keep_integers():
    rng = np.random.default_rng(0)
    X = np.column_stack([
        np.full(200, 1e12),  # a constant is removed completely
        np.zeros(200),
        1.7e9 + rng.integers(0, 86400, 200),
        5.0 + 1e-3 * rng.random(200),
        3e-30 + 1e-30 * rng.random(200),
    ])
    offset = offset_from_origin(X)
    np.testing.assert_array_equal(offset[:2], [1e12, 0.0])
    assert offset[2] == np.rint(offset[2])
    ranged = [2, 3, 4]
    distance = np.abs(offset - X.mean(axis=0))[ranged]
    assert np.all(distance <= (X.max(axis=0) - X.min(axis=0))[ranged] / 16)
    # The subtraction is exact, so translated rows keep their differences.
    np.testing.assert_array_equal((X[:, ranged] - offset[ranged]) + offset[ranged], X[:, ranged])
    assert offset_from_origin(np.zeros((3, 2))) is None
    assert offset_from_origin(np.array([[-1.7e308], [1.7e308]])) is None  # no finite range


def test_a_fraction_in_any_row_makes_a_column_real():
    X = np.random.default_rng(1).integers(0, 2, (300, 700)).astype(np.float64)
    first_fraction = {5: 299, 9: 64, 11: 0}
    for column, row in first_fraction.items():
        X[row, column] = 0.5
    offset = offset_from_origin(X)
    np.testing.assert_array_equal(np.flatnonzero(offset != np.rint(offset)), sorted(first_fraction))


def test_a_large_offset_leaves_the_gpu_path():
    # The GPU centers rows that were rounded to float32 before.
    spec = KernelSpec("rbf", 0.1)
    assert fits_float32(spec, 100.0) and fits_float32(spec, 100.0, np.array([0.0, -1e3]))
    assert not fits_float32(spec, 100.0, np.array([0.0, -1e6]))


def _double_decision(A, B, weights, bias, spec):
    """Decision values in float64, which serves single rows."""
    return np.vstack([svc_cpu.decision(row[None], B, weights, bias, spec) for row in A])


@pytest.mark.parametrize("pairs", [1, 3])
@pytest.mark.parametrize("spec", KERNELS[1:], ids=lambda spec: f"{spec.kernel}{spec.degree}")
@pytest.mark.parametrize("shape", [
    (31, 40, 64), (40, 300, 64), (200, 2100, 800), (300, 2500, 70), (333, 700, 90), (600, 150, 1000),
])
def test_large_queries_agree_with_float64(arithmetic, spec, shape, pairs):
    rows, support, features = shape
    rng = np.random.default_rng(rows)
    A, B = (rng.normal(size=(n, features)) / np.sqrt(features) * 2.5 for n in (rows, support))
    weights, bias = rng.normal(size=(support, pairs)), rng.normal(size=pairs)
    expected = _double_decision(A, B, weights, bias, spec)
    actual = svc_cpu.decision(A, B, weights, bias, spec)
    values = np.abs(_reference(A[:20], B, spec)).astype(np.float64).max()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6 * values * np.sqrt(support))


@pytest.mark.parametrize("case", ["offset", "tiny gamma", "large gamma", "unscaled column", "unit"])
@pytest.mark.parametrize("kernel", ["rbf", "poly", "sigmoid"])
def test_large_queries_keep_float64_where_float32_is_too_coarse(arithmetic, kernel, case):
    rng = np.random.default_rng(5)
    A, B = rng.normal(size=(80, 100)), rng.normal(size=(120, 100))
    gamma = 0.01
    if case == "offset":
        A, B = A + 1e4, B + 1e4
    elif case == "tiny gamma":
        gamma = 1e-9
    elif case == "large gamma":
        gamma = 1e3
    elif case == "unscaled column":
        A[:, 0] *= 1e4
        B[:, 0] *= 1e4
    else:
        A, B, gamma = A * 1e-25, B * 1e-25, gamma * 1e50
    spec = KernelSpec(kernel, gamma=gamma, coef0=1.0, degree=3)
    # Weights of a fitted model sum to zero, so equal parts of the kernel values cancel.
    weights = rng.normal(size=(120, 1))
    weights -= weights.mean()
    expected = _double_decision(A, B, weights, np.zeros(1), spec)
    actual = svc_cpu.decision(A, B, weights, np.zeros(1), spec)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5 * np.abs(expected).max() + 1e-12)


@pytest.mark.parametrize("rows", [100, 400])
@pytest.mark.parametrize("pairs", [1, 3])
@pytest.mark.parametrize("kernel", ["rbf", "poly", "sigmoid"])
def test_large_weights_of_close_rows_keep_float64(arithmetic, kernel, pairs, rows):
    """Two classes close together and a third far away: no offset that all rows share."""
    rng = np.random.default_rng(9)
    center, far = rng.normal(size=(2, 100))
    B = np.vstack([center + 3e-4 * rng.normal(size=(120, 100)), far * 2 + rng.normal(size=(60, 100))])
    A = center + 3e-4 * rng.normal(size=(rows, 100))
    weights = np.zeros((180, pairs))
    weights[:120] = rng.normal(size=(120, pairs))
    weights[:120] -= weights[:120].mean(axis=0)
    spec = KernelSpec(kernel, gamma=0.005, coef0=0.0, degree=3)
    # Margins of a fitted model are at one, which takes large weights here.
    weights /= np.abs(_double_decision(A, B, weights, np.zeros(pairs), spec)).max(axis=0)
    assert np.abs(weights).max() > 1e3
    expected = _double_decision(A, B, weights, np.zeros(pairs), spec)
    actual = svc_cpu.decision(A, B, weights, np.zeros(pairs), spec)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("support", [400, 3000])  # tiles of queries, and of support vectors
@pytest.mark.parametrize("pairs", [1, 3])
@pytest.mark.parametrize("spec,light,heavy", [
    (KernelSpec("poly", gamma=0.01, coef0=0.0, degree=3), 1000, 2400),
    (KernelSpec("poly", gamma=0.01, coef0=1.0, degree=2), 300, 1200),
    (KernelSpec("sigmoid", gamma=0.01, coef0=0.0), 4000, 11000), (KernelSpec("rbf", gamma=0.01), 1000, 2400),
], ids=["poly3", "poly2", "sigmoid", "rbf"])
@pytest.mark.parametrize("load", ["light", "heavy"])  # heavy: near the largest weights that float32 can serve
def test_only_queries_that_are_too_long_need_float64(native, spec, light, heavy, load, pairs, support):
    """Neither a few long support vectors of little weight nor a few long queries slow down the other rows."""
    rng = np.random.default_rng(12)
    A, B = rng.normal(size=(300, 100)), rng.normal(size=(support, 100))
    weights = rng.normal(size=(support, pairs)) / support**0.5 * (light if load == "light" else heavy)
    long, few = rng.random(300) < 0.04, rng.random(support) < 0.02
    A[long] *= 30
    if spec.kernel != "rbf":
        B[few] *= 5
        weights[few] *= 1e-3
    expected = _double_decision(A, B, weights, np.zeros(pairs), spec)
    error = np.abs(svc_cpu.decision(A, B, weights, np.zeros(pairs), spec) - expected)
    size = np.abs(expected).max(axis=1, keepdims=True)
    assert error.max() <= 2.0**-8
    assert np.all(error[long] <= 1e-11 * size[long] + 1e-30)
    assert np.any(error[~long] > 1e-9 * size[~long])  # float32


@pytest.mark.parametrize("support", [400, 3000])
@pytest.mark.parametrize("pairs", [1, 3])
@pytest.mark.parametrize("kernel,weight", [("poly", 5000), ("sigmoid", 16000)])
@pytest.mark.parametrize("features", [1000, 1007])
def test_long_products_stay_accurate_in_float32(native, kernel, weight, pairs, support, features):
    """The errors of 1000 terms of one sign would add up to more than 2^-8, those of blocks of them do not."""
    rng = np.random.default_rng(3)
    A, B = (rng.gamma(2.0, 1.0, (rows, features)).round(2) for rows in (300, support))
    weights = rng.normal(size=(support, pairs)) * weight / support**0.5
    spec = KernelSpec(kernel, gamma=1 / 6000, coef0=0.0, degree=3)
    expected = _double_decision(A, B, weights, np.zeros(pairs), spec)
    error = np.abs(svc_cpu.decision(A, B, weights, np.zeros(pairs), spec) - expected)
    assert 1e-9 * np.abs(expected).max() < error.max() <= 2.0**-8


@pytest.mark.parametrize("support", [400, 3000])
def test_short_rows_with_one_large_column_count_in_full(native, support):
    """Their products have larger errors than the lengths of the rows suggest."""
    rng = np.random.default_rng(4)
    A, B = rng.normal(size=(1000, 2000)), rng.normal(size=(support, 2000))
    short = np.arange(support) % 2 == 0
    B[short] *= 0.1
    B[short, 0] += 23
    A[:, 0] += 45
    weights = rng.normal(size=(support, 1)) * np.where(short, 18000, 18)[:, None] / support**0.5
    spec = KernelSpec("poly", gamma=1 / 2000, coef0=0.0, degree=2)
    expected = _double_decision(A, B, weights, np.zeros(1), spec)
    error = np.abs(svc_cpu.decision(A, B, weights, np.zeros(1), spec) - expected)
    assert error.max() <= 2.0**-8


@pytest.mark.parametrize("rows,support", [(40, 50), (400, 50), (300, 2100)])
def test_queries_beyond_float32_range_are_evaluated_in_float64(native, rows, support):
    rng = np.random.default_rng(6)
    A, B, weights = (rng.normal(size=size) for size in ((rows, 80), (support, 80), (support, 2)))
    A[3] *= 1e25
    A[17] = 1e300
    A[29] *= 1e8
    for spec in (KernelSpec("rbf", gamma=0.01), KernelSpec("sigmoid", gamma=0.01), KernelSpec("poly", gamma=0.01)):
        with np.errstate(all="ignore"):
            expected = _double_decision(A, B, weights, np.zeros(2), spec)
        actual = svc_cpu.decision(A, B, weights, np.zeros(2), spec)
        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
        size = np.abs(expected).max(axis=1, keepdims=True)
        finite = np.isfinite(expected)
        assert np.all((np.abs(actual - expected) <= 1e-5 * np.maximum(size, 1.0))[finite])
