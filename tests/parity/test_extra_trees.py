"""Random threshold draws, partitions and inference against scikit-learn."""

import numpy as np
import pytest
import sklearn
from scipy import sparse
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier as SkExtraTrees
from sklearn.tree import ExtraTreeClassifier as SkExtraTree

from mlxlearn import config_context, get_last_backend_event, gpu_available
from mlxlearn.ensemble import ExtraTreesClassifier, _forest
from mlxlearn.exceptions import UnsupportedInputError

SKLEARN = tuple(map(int, sklearn.__version__.split(".")[:2]))


def _compare(
    X, y, query, sample_weight=None, *, device="cpu", solver="random-native", n_estimators=9, **options
):
    params = dict(n_estimators=n_estimators, random_state=27, **options)
    with config_context(device=device):
        model = ExtraTreesClassifier(**params).fit(X, y, sample_weight=sample_weight)
    assert get_last_backend_event().extra["solver"] == solver
    ref = SkExtraTrees(**params).fit(X, y, sample_weight=sample_weight)
    for member, other in zip(model.estimators_, ref.estimators_, strict=True):
        assert isinstance(member, SkExtraTree)
        a, b = member.tree_, other.tree_
        for name in (
            "children_left",
            "children_right",
            "feature",
            "threshold",
            "n_node_samples",
            "weighted_n_node_samples",
            "impurity",
            "value",
        ):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
        branches = b.children_left >= 0
        np.testing.assert_array_equal(
            a.missing_go_to_left[branches], b.missing_go_to_left[branches]
        )
    np.testing.assert_array_equal(model.apply(query), ref.apply(query))
    np.testing.assert_array_equal(model.predict(query), ref.predict(query))
    p, expected = model.predict_proba(query), ref.predict_proba(query)
    if ref.n_outputs_ == 1:
        atol = 1e-12 if get_last_backend_event().backend == "mlx" else 1e-14
        np.testing.assert_allclose(p, expected, rtol=0, atol=atol)
    else:
        for a, b in zip(p, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-14)
    return model


@pytest.mark.parametrize("criterion", ["gini", "entropy", "log_loss"])
@pytest.mark.parametrize("weighted", [False, True])
def test_rejected_draws_constant_features_and_pruning(criterion, weighted):
    rng = np.random.default_rng(19)
    X = rng.normal(size=(320, 13)).astype("f")
    X[:, :4] = 0
    X[:, 4] = X[:, 5]
    X[:, 6] = rng.integers(0, 2, len(X))
    y = rng.integers(0, 4, len(X))
    weights = rng.uniform(0.3, 2, len(X)) if weighted else None
    _compare(
        X,
        y,
        X[::5],
        weights,
        criterion=criterion,
        max_features=0.6,
        min_samples_leaf=3,
        min_weight_fraction_leaf=0.01,
        min_impurity_decrease=0.0001,
        ccp_alpha=0.001,
        n_jobs=2,
    )


@pytest.mark.parametrize("bootstrap", [False, True])
def test_byte_bins_use_the_original_feature_range(bootstrap):
    rng = np.random.default_rng(11)
    # Gaps in pixel levels make a draw over bin indices a different split.
    X = rng.choice([0, 1, 7, 171, 254, 255], (384, 12)).astype(np.uint8)
    X[:, 0] = 255
    X[:, 1] = np.arange(len(X)) % 256
    y = rng.integers(0, 6, len(X))
    model = _compare(
        X, y, X[::3], max_features=25, bootstrap=bootstrap, solver="random-byte-native"
    )
    assert model.estimators_[0].max_features_ == 25
    with config_context(device="cpu"):
        serial = clone(model).set_params(n_jobs=1).fit(X, y)
    np.testing.assert_array_equal(model.apply(X), serial.apply(X))


def _sparse_pixels(n, classes):
    rng = np.random.default_rng(113)
    X = rng.choice([0, 1, 34, 255], size=(n, 33), p=[0.85, 0.05, 0.05, 0.05]).astype("f")
    X[:, 0] = 7
    X[:, 1] = 0
    X[:, 2] = X[:, 3]
    X[0, 4] = -0.0
    return X, rng.integers(classes, size=n, dtype=np.int32)


@pytest.mark.parametrize(
    "n, classes", [(511, 2), (512, 3), (513, 12), (1023, 3), (1024, 10), (1025, 12)]
)
def test_sparse_pixels_at_row_and_vector_boundaries(n, classes):
    # Exercise both sides of the row/column switch and partial SIMD blocks.
    X, y = _sparse_pixels(n, classes)
    query = X[::7].copy()
    query[::3, :] = np.nan
    _compare(X, y, query, solver="random-byte-native", n_estimators=4)


def test_tied_byte_splits_keep_first_draw_and_route_missing_right():
    y = np.repeat([0, 1], 32)
    X = np.tile((255 * y)[:, None], (1, 7)).astype("f")
    X[:, 0] = 0
    # Every varying feature makes a perfect split with equally large children.
    query = np.full((1, X.shape[1]), np.nan, dtype=np.float32)
    model = _compare(X, y, query, max_features=None, solver="random-byte-native")
    np.testing.assert_array_equal(model.predict(query), [1])


@pytest.mark.parametrize("n, solver", [(65535, "random-byte-native"), (65537, "random-native")])
def test_byte_row_indices_at_packing_limit(n, solver):
    rng = np.random.default_rng(33)
    X = rng.integers(0, 32, size=(n, 5), dtype=np.uint8)
    X[-1] = 255  # The last row alone extends each feature's range.
    y = rng.integers(4, size=n)
    _compare(X, y, X[-32:], n_estimators=2, max_depth=4, solver=solver)


@pytest.mark.parametrize(
    "options",
    [
        {"bootstrap": True, "max_samples": 0.75, "min_samples_leaf": 3},
        {"min_weight_fraction_leaf": 0.03, "min_impurity_decrease": 0.001},
        {"criterion": "entropy", "bootstrap": True},
    ],
)
def test_constrained_byte_fits_use_general_splitter(options):
    X, y = _sparse_pixels(1025, 4)
    _compare(X, y, X[::9], n_estimators=3, **options)


def test_float_thresholds_with_adjacent_values_and_ordered_classes():
    rng = np.random.default_rng(21)
    X = rng.normal(size=(1025, 7)).astype("f")
    y = np.arange(len(X)) * 3 // len(X)
    # These columns separate classes. An upward-rounded float32 threshold
    # would move the upper endpoint to the wrong child and reject the split.
    for i, value in enumerate([-32, 32]):
        X[:, i] = value
        X[y == i, i] = np.nextafter(np.float32(value), np.float32(np.inf))
    X[:, 2] = np.where(y == 2, -1e-6, 1e-6)
    _compare(X, y, X[::13], n_estimators=3, max_features=None, max_depth=9)


@pytest.mark.parametrize("value", [-1.0, 0.5, 256.0])
def test_non_byte_value_between_precheck_samples_uses_float_splitter(value):
    X, y = _sparse_pixels(513, 3)
    X[17, 1] = value  # The column is otherwise constant.
    _compare(X, y, X[:40], max_features=None, n_estimators=2, max_depth=5)


@pytest.mark.parametrize("value", [-np.inf, np.inf])
def test_nonfinite_value_between_precheck_samples_rejected(value):
    X, y = _sparse_pixels(513, 3)
    X[17, 1] = value
    with config_context(device="cpu"), pytest.raises(ValueError, match="infinity"):
        ExtraTreesClassifier(n_estimators=2, random_state=27).fit(X, y)


def test_grouped_counts_across_simd_accumulator_flushes():
    # Runs longer than 255 vectors must flush before the byte lanes wrap.
    rng = np.random.default_rng(52)
    y = np.repeat(np.arange(3), [8201, 4095, 71])
    X = rng.integers(0, 256, size=(len(y), 7)).astype("f")
    X[:, 0] = y * 100
    order = rng.permutation(len(y))
    _compare(
        X[order], y[order], X[::50], max_features=None, n_estimators=3, max_depth=5,
        solver="random-byte-native",
    )


def test_near_constant_features_match_installed_splitter():
    X = np.array([[0], [1e-9]], dtype=np.float32)
    _compare(X, [0, 1], X)


@pytest.mark.parametrize("weighted", [False, True])
def test_sparse_negative_and_implicit_zero_partitions(weighted):
    rng = np.random.default_rng(90)
    X = rng.normal(size=(370, 15)).astype("f")
    X[rng.random(X.shape) < 0.75] = 0
    X[:, 1] = 0
    X[:, 4] = np.abs(X[:, 4])
    X[:, 6] = -np.abs(X[:, 6])
    y = np.column_stack([X[:, 4] > 0, rng.integers(0, 4, len(X))])
    weights = rng.uniform(0.1, 2.0, len(X)) if weighted else None
    model = _compare(
        sparse.csc_matrix(X),
        y,
        sparse.csr_matrix(X[::3]),
        weights,
        criterion="entropy",
        max_features=None,
        min_samples_split=6,
    )
    np.testing.assert_array_equal(model.apply(X), model.apply(sparse.csr_matrix(X)))


@pytest.mark.parametrize("weighted", [False, True])
def test_node_local_nan_draws_and_all_missing_columns(weighted):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 10)).astype("f")
    X[rng.random(X.shape) < 0.15] = np.nan
    X[:, 0] = np.nan
    X[::2, 1] = 3
    y = rng.integers(0, 3, len(X))
    weights = rng.uniform(0.1, 2.0, len(X)) if weighted else None
    if SKLEARN >= (1, 8):
        model = _compare(X, y, X, weights, max_features=None, max_depth=7)
    else:
        # Use the corrected 1.8 partition. In 1.7 the last sample could be
        # assigned to a different child during training than during prediction.
        model = ExtraTreesClassifier(n_estimators=9, random_state=27).fit(X, y, weights)
    for member in model.estimators_:
        path = member.decision_path(X)
        np.testing.assert_array_equal(
            np.asarray(path.sum(axis=0)).ravel(), member.tree_.n_node_samples
        )


def test_refit_cloned_member_draws_from_its_own_seed():
    rng = np.random.default_rng(15)
    X = rng.normal(size=(98, 4))
    y = np.where(X[:, 0] < 0, "west", "east")
    member = ExtraTreesClassifier(n_estimators=1, random_state=9).fit(X, y).estimators_[0]
    detached = clone(member).fit(X, y)
    ref = SkExtraTree(**member.get_params()).fit(X, y)
    np.testing.assert_array_equal(detached.tree_.threshold, ref.tree_.threshold)
    np.testing.assert_array_equal(detached.predict(X), ref.predict(X))
    np.testing.assert_allclose(
        member.cost_complexity_pruning_path(X, y).ccp_alphas,
        ref.cost_complexity_pruning_path(X, y).ccp_alphas,
        atol=1e-14,
    )


def test_explicit_gpu_training_rejects_unsupported_criterion():
    X, y = _sparse_pixels(128, 3)
    with config_context(device="gpu"), pytest.raises(UnsupportedInputError):
        ExtraTreesClassifier(criterion="entropy").fit(X, y)


def test_training_and_inference_do_not_call_sklearn_estimators(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A stock estimator handled the fit or query")

    for cls in (SkExtraTrees, SkExtraTree):
        for method in ("fit", "predict", "predict_proba", "apply"):
            monkeypatch.setattr(cls, method, unexpected)
    X = np.arange(128, dtype=np.float32)[:, None]
    y = (X[:, 0] >= 64).astype(int)
    model = ExtraTreesClassifier(n_estimators=5, random_state=42).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
    np.testing.assert_array_equal(model.predict_proba(X)[:, 1], y)
    np.testing.assert_array_equal(model.apply(X)[:, 0], model.estimators_[0].apply(X))
    np.testing.assert_array_equal(clone(model.estimator_).fit(X, y).predict(X), y)


@pytest.fixture
def forest_metal():
    metal = pytest.importorskip("mlxlearn._kernels._forest_metal")
    if not gpu_available():
        pytest.skip("Metal unavailable")
    return metal


@pytest.mark.gpu
@pytest.mark.parametrize("bootstrap", [False, True])
def test_metal_and_hybrid_byte_training(forest_metal, monkeypatch, bootstrap):
    X, y = _sparse_pixels(8193, 10)
    # Nonzero lower bounds and gaps distinguish original values from bin ranks.
    X[:, 5:12] = np.maximum(X[:, 5:12], 19)
    query = X[::31].copy()
    query[:, 5:12] += 0.125
    options = {
        "solver": "metal-forest-random",
        "n_estimators": 17,
        "max_depth": 10,
        "bootstrap": bootstrap,
        "max_samples": 0.75 if bootstrap else None,
    }
    # An explicit fit warms the pipelines. Exercise automatic handoff regardless
    # of the performance crossover chosen for this particular shape.
    gpu = _compare(X, y, query, device="gpu", **options)
    assert gpu.execution_backend_ == "mlx"
    assert get_last_backend_event().backend == "mlx"
    monkeypatch.setattr(_forest, "_metal_fit_eligible", lambda *a, **kw: True)
    hybrid = _compare(X, y, query, device="auto", **options)
    assert hybrid.execution_backend_ == "mlx"


@pytest.mark.gpu
def test_metal_validates_interior_coordinate_before_training(forest_metal, monkeypatch):
    X, y = _sparse_pixels(1025, 3)
    X[17, 1] = 0.5
    with config_context(device="gpu"), pytest.raises(UnsupportedInputError):
        ExtraTreesClassifier(n_estimators=2, random_state=27).fit(X, y)
    monkeypatch.setattr(_forest, "_metal_fit_eligible", lambda *a, **kw: True)
    monkeypatch.setattr(forest_metal, "ready", lambda: True)
    _compare(X, y, X[:40], device="auto", max_features=None, n_estimators=2, max_depth=5)


@pytest.mark.gpu
def test_auto_metal_traversal_of_random_thresholds(monkeypatch, forest_metal):
    rng = np.random.default_rng(6)
    X = rng.normal(size=(511, 12)).astype("f")
    y = rng.integers(0, 4, len(X))
    with config_context(device="auto"):
        model = ExtraTreesClassifier(n_estimators=11, max_depth=7, random_state=5).fit(X, y)
    ref = SkExtraTrees(**model.get_params()).fit(X, y)
    monkeypatch.setattr(_forest, "_metal_query_eligible", lambda *args: True)
    monkeypatch.setattr(forest_metal, "ready", lambda: True)
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))
    assert get_last_backend_event().backend == "mlx"
    np.testing.assert_allclose(model.predict_proba(X), ref.predict_proba(X), rtol=0, atol=1e-12)
    assert get_last_backend_event().estimator == "ExtraTreesClassifier"
