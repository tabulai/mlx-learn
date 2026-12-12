"""Shared regression cases for the two dense byte forest splitters."""

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier as SkExtraTrees
from sklearn.ensemble import RandomForestClassifier as SkRandomForest

from mlxlearn import config_context, get_last_backend_event, gpu_available
from mlxlearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from mlxlearn.exceptions import UnsupportedInputError


def _require_metal():
    pytest.importorskip("mlxlearn._kernels._forest_metal")
    if not gpu_available():
        pytest.skip("Metal unavailable")


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    "estimator, reference",
    [(RandomForestClassifier, SkRandomForest), (ExtraTreesClassifier, SkExtraTrees)],
)
def test_byte_tiles_preserve_gaps_and_validate_fringe(device, estimator, reference):
    if device == "gpu":
        _require_metal()
    else:
        pytest.importorskip("mlxlearn._kernels._forest_cpu_native")
    # Exercise full 16x16 and 32x32 tiles, plus a partial row and column tile.
    rng = np.random.default_rng(91)
    X = rng.choice([7, 19, 121, 248], size=(513, 35)).astype(np.float32)
    X[:, 0] = 19
    X[:, 1] = rng.choice([19, 248], size=len(X))
    X[:, 2] = -0.0
    X[::9, 2] = 255
    y = rng.integers(4, size=len(X))
    params = {"n_estimators": 3, "max_features": None, "max_depth": 8, "random_state": 23}
    expected = reference(**params).fit(X, y)
    with config_context(device=device):
        actual = estimator(**params).fit(X, y)
        for a, b in zip(actual.estimators_, expected.estimators_, strict=True):
            np.testing.assert_array_equal(a.tree_.feature, b.tree_.feature)
            np.testing.assert_array_equal(a.tree_.threshold, b.tree_.threshold)
            np.testing.assert_array_equal(a.tree_.value, b.tree_.value)

        for row, col in [(13, 9), (12, 34), (512, 7)]:
            invalid = X.copy()
            invalid[row, col] = np.inf
            with pytest.raises(ValueError, match="infinit"):
                estimator(**params).fit(invalid, y)
        if device == "gpu":
            X[11, 11] = np.nan
            with pytest.raises(UnsupportedInputError, match="missing values"):
                estimator(**params).fit(X, y)


def test_subnormal_byte_candidate_falls_back_to_float_splitter():
    pytest.importorskip("mlxlearn._kernels._forest_cpu_native")
    X = np.zeros((257, 17), dtype=np.float32)
    X[27, 10] = np.finfo(np.float32).smallest_subnormal
    with config_context(device="cpu"):
        ExtraTreesClassifier(n_estimators=1, random_state=0).fit(X, np.arange(len(X)) % 2)
    assert get_last_backend_event().extra["solver"] == "random-native"


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    "estimator, reference",
    [(RandomForestClassifier, SkRandomForest), (ExtraTreesClassifier, SkExtraTrees)],
)
@pytest.mark.parametrize("n, max_depth", [(96, None), (16384, 3)])
def test_bootstrap_byte_ranges_and_multiplicities(device, estimator, reference, n, max_depth):
    if device == "gpu":
        _require_metal()
    else:
        pytest.importorskip("mlxlearn._kernels._forest_cpu_native")

    rng = np.random.default_rng(42)
    X = rng.integers(23, 211, size=(n, 3), dtype=np.uint8)
    X[[0, -1], 0] = (0, 255)
    X[:, 1] = (np.arange(n) % 2) * 255  # Both extrema appear early even in large nodes.
    X[:, 2] = 255
    y = X[:, 0] // 51 + rng.integers(3, size=n)

    # The four draws include neither, either or both endpoints of column zero.
    # The unbounded trees also split tiny nodes with repeated in-bag samples.
    params = {
        "n_estimators": 4,
        "bootstrap": True,
        "max_features": None,
        "max_depth": max_depth,
        "random_state": 285,
    }
    expected = reference(**params).fit(X, y)
    assert len({(0 in rows, n - 1 in rows) for rows in expected.estimators_samples_}) == 4
    with config_context(device=device):
        model = estimator(**params).fit(X, y)
    event = get_last_backend_event()
    assert event.backend == ("mlx" if device == "gpu" else "cpu")
    if estimator is ExtraTreesClassifier:
        solver = "metal-forest-random" if device == "gpu" else "random-byte-native"
    else:
        solver = "metal-forest-hist" if device == "gpu" else "quantile-native"
    assert event.extra["solver"] == solver

    for member, other in zip(model.estimators_, expected.estimators_, strict=True):
        a, b = member.tree_, other.tree_
        for field in (
            "children_left",
            "children_right",
            "feature",
            "threshold",
            "n_node_samples",
            "weighted_n_node_samples",
            "impurity",
            "value",
        ):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)
        branches = b.children_left >= 0
        np.testing.assert_array_equal(
            a.missing_go_to_left[branches], b.missing_go_to_left[branches]
        )
    np.testing.assert_array_equal(model.apply(X), expected.apply(X))


@pytest.mark.gpu
@pytest.mark.parametrize("estimator", [RandomForestClassifier, ExtraTreesClassifier])
def test_hybrid_deep_forest_matches_cpu_with_subsampled_roots(estimator):
    _require_metal()
    pytest.importorskip("mlxlearn._kernels._forest_cpu_native")
    rng = np.random.default_rng(25)
    X = rng.integers(0, 256, size=(8193, 9), dtype=np.uint8)
    y = rng.integers(3, size=len(X))
    # A small draw fraction gives much smaller roots than the input size.
    # Use enough trees for the scheduler to launch more than two waves.
    params = {
        "n_estimators": 150,
        "bootstrap": True,
        "max_samples": 0.375,
        "random_state": 91,
        "n_jobs": 4,
    }
    with config_context(device="gpu"):
        estimator(n_estimators=1, max_depth=1, random_state=0).fit(X, y)
    with config_context(device="auto"):
        hybrid = estimator(**params).fit(X, y)
    assert hybrid.execution_backend_ == "mlx"
    with config_context(device="cpu"):
        cpu = estimator(**params).fit(X, y)
    for a, b in zip(hybrid.estimators_, cpu.estimators_, strict=True):
        for field in ("_packed", "weighted_n_node_samples", "value", "missing_go_to_left"):
            np.testing.assert_array_equal(getattr(a.tree_, field), getattr(b.tree_, field))


@pytest.mark.gpu
def test_extra_trees_hybrid_class_order_preserves_unlimited_trees():
    _require_metal()
    rng = np.random.default_rng(312)
    # Uneven class runs, sparse features, partial tiles and both GPU waves.
    X = rng.integers(0, 256, size=(8193, 35), dtype=np.uint8).astype(np.float32)
    X[rng.random(X.shape) < 0.83] = 0
    y = rng.integers(12, size=len(X))
    original = X.copy()
    params = {"n_estimators": 100, "max_depth": None, "random_state": 21, "n_jobs": -1}
    expected = SkExtraTrees(**params).fit(X, y)
    with config_context(device="gpu"):
        ExtraTreesClassifier(n_estimators=1, max_depth=1, random_state=0).fit(X, y)
    with config_context(device="auto"):
        actual = ExtraTreesClassifier(**params).fit(X, y)
    assert get_last_backend_event().extra["solver"] == "metal-forest-random"
    np.testing.assert_array_equal(X, original)
    for member, other in zip(actual.estimators_, expected.estimators_, strict=True):
        for field in ("feature", "threshold", "n_node_samples", "value", "impurity"):
            np.testing.assert_array_equal(
                getattr(member.tree_, field), getattr(other.tree_, field), err_msg=field
            )
    np.testing.assert_array_equal(actual.apply(X[::83]), expected.apply(X[::83]))


@pytest.mark.parametrize("estimator", [RandomForestClassifier, ExtraTreesClassifier])
def test_compact_root_squares_use_wide_arithmetic(estimator):
    pytest.importorskip("mlxlearn._kernels._forest_cpu_native")
    X = np.arange(65535, dtype=np.uint16).astype(np.uint8).reshape(-1, 1)
    y = np.zeros(len(X), dtype=np.int32)
    y[-1] = 1
    with config_context(device="cpu"):
        model = estimator(n_estimators=1, bootstrap=False, max_depth=1, random_state=4).fit(X, y)
    tree = model.estimators_[0].tree_
    assert tree.impurity[0] == 1 - (65534**2 + 1) / 65535**2


def test_random_forest_feature_index_above_uint16():
    pytest.importorskip("mlxlearn._kernels._forest_cpu_native")
    # Only the last column carries a signal. A 16-bit feature permutation
    # would silently alias it to the first, constant column.
    X = np.zeros((64, 65537), dtype=np.float32)
    y = np.arange(len(X)) % 2
    X[:, -1] = y
    params = {"n_estimators": 1, "random_state": 23, "bootstrap": False, "max_depth": 1}
    with config_context(device="cpu"):
        actual = RandomForestClassifier(**params).fit(X, y)
    expected = SkRandomForest(**params).fit(X, y)
    np.testing.assert_array_equal(actual.estimators_[0].tree_.feature, [65536, -2, -2])
    np.testing.assert_array_equal(actual.predict(X), expected.predict(X))


@pytest.mark.parametrize("n", [64, 65, 66, 4079, 4080, 4081])
def test_extra_trees_class_run_vector_boundaries(n):
    pytest.importorskip("mlxlearn._kernels._forest_cpu_native")
    # Almost every row goes right. At 4080 rows the busiest byte lanes
    # accumulate exactly 255 hits. Larger nodes use chunked reductions.
    X = np.full((n, 1), 255, dtype=np.float32)
    X[n // 2] = 0
    y = (X[:, 0] != 0).astype(np.int32)
    params = {"n_estimators": 1, "random_state": 7}
    with config_context(device="cpu"):
        actual = ExtraTreesClassifier(**params).fit(X, y)
    assert get_last_backend_event().extra["solver"] == "random-byte-native"
    expected = SkExtraTrees(**params).fit(X, y)
    for field in ("threshold", "n_node_samples", "value", "impurity"):
        np.testing.assert_array_equal(
            getattr(actual.estimators_[0].tree_, field),
            getattr(expected.estimators_[0].tree_, field),
        )
