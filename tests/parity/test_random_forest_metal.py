"""Metal GPU forest training and inference parity with CPU and scikit-learn."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from mlxlearn import config_context, get_last_backend_event, gpu_available
from mlxlearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from mlxlearn.exceptions import UnsupportedInputError

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module", autouse=True)
def requires_forest_metal():
    pytest.importorskip("mlxlearn._kernels._forest_metal")
    if not gpu_available():
        pytest.skip("Metal device unavailable")


def fit_on(device, X, y, **params):
    with config_context(device=device):
        return RandomForestClassifier(random_state=7, **params).fit(X, y)


@pytest.mark.parametrize(
    ("classes", "levels", "bootstrap"),
    [
        (2, None, True),
        (2, None, False),
        (2, 16, True),
        (5, None, True),
        (8, 64, True),
        (16, None, True),
    ],
)
def test_gpu_fit_matches_cpu_node_for_node(classes, levels, bootstrap):
    rng = np.random.default_rng(974 + classes)
    n = 4096
    X = (
        rng.normal(size=(n, 14)).astype(np.float32)
        if levels is None
        else rng.integers(0, levels, size=(n, 14)).astype(np.float32)
    )
    X[:, -1] = X[:, 1]
    X[:, -2] = 1.0
    y = np.array([f"cls_{i}" for i in rng.integers(classes, size=n)])
    kwargs = {"n_estimators": 16, "max_depth": 8, "min_samples_leaf": 3, "bootstrap": bootstrap}
    cpu = fit_on("cpu", X, y, **kwargs)
    gpu = fit_on("gpu", X, y, **kwargs)

    assert gpu.execution_backend_ == "mlx"
    assert get_last_backend_event().extra["solver"] == "metal-forest-hist"
    assert len(gpu.estimators_) == len(cpu.estimators_)
    for e_g, e_c in zip(gpu.estimators_, cpu.estimators_, strict=True):
        np.testing.assert_array_equal(e_g.tree_.nodes, e_c.tree_.nodes)
        np.testing.assert_allclose(e_g.tree_.value, e_c.tree_.value, atol=1e-12)

    q = X[::7]
    expected_proba = cpu.predict_proba(q)
    actual_proba = gpu.predict_proba(q)
    assert get_last_backend_event().backend == "mlx"
    np.testing.assert_allclose(actual_proba, expected_proba, atol=1e-12)

    expected_pred = cpu.predict(q)
    actual_pred = gpu.predict(q)
    assert get_last_backend_event().backend == "mlx"
    np.testing.assert_array_equal(actual_pred, expected_pred)

    expected_apply = cpu.apply(q)
    actual_apply = gpu.apply(q)
    assert get_last_backend_event().backend == "mlx"
    np.testing.assert_array_equal(actual_apply, expected_apply)

    dp_c, ptr_c = cpu.decision_path(q)
    dp_g, ptr_g = gpu.decision_path(q)
    assert get_last_backend_event().backend == "mlx"
    np.testing.assert_array_equal(ptr_g, ptr_c)
    np.testing.assert_array_equal(dp_g.toarray(), dp_c.toarray())


@pytest.mark.parametrize("estimator", [RandomForestClassifier, ExtraTreesClassifier])
def test_metal_unsplittable_siblings_at_threadgroup_boundary(estimator):
    # Both children have mixed labels but constant features. The first fits
    # one sample per thread and the next requires a second pass.
    X = np.repeat(np.array([[11], [199]], dtype=np.float32), [256, 257], axis=0)
    y = np.arange(len(X)) % 3
    params = {"n_estimators": 8, "random_state": 19, "bootstrap": False}
    with config_context(device="cpu"):
        expected = estimator(**params).fit(X, y)
    with config_context(device="gpu"):
        actual = estimator(**params).fit(X, y)
    assert actual.execution_backend_ == "mlx"
    for tree, ref in zip(actual.estimators_, expected.estimators_, strict=True):
        np.testing.assert_array_equal(tree.tree_.n_node_samples, [513, 256, 257])
        np.testing.assert_array_equal(tree.tree_.threshold, ref.tree_.threshold)
    np.testing.assert_array_equal(actual.apply(X), expected.apply(X))
    np.testing.assert_allclose(actual.predict_proba(X), expected.predict_proba(X), atol=1e-12)


def test_metal_validation_rounding_and_pickle():
    x0, x1 = float(2**24 + 2), float(2**24 + 4)
    X = np.array([[x0, 0.0], [x1, 0.0], [x0, 1.0], [x1, 1.0]], dtype=np.float32)
    y = np.array(["left", "右", "left", "右"])
    model = fit_on("gpu", X, y, n_estimators=6, bootstrap=False, max_features=None)
    q = np.array([[x0, 0.0], [x0 + 1.0, 0.0], [x1, 0.0]], dtype=np.float64)
    pred = model.predict(q)
    np.testing.assert_array_equal(pred, ["left", "右", "右"])

    restored = pickle.loads(pickle.dumps(model))
    assert restored._plan_cache.metal is None
    np.testing.assert_array_equal(restored.predict(q), pred)
    np.testing.assert_allclose(restored.predict_proba(q), model.predict_proba(q), atol=1e-12)

    # Missing values follow sklearn: the child that held more training samples.
    from sklearn.ensemble import RandomForestClassifier as SklearnRF

    sk = SklearnRF(n_estimators=6, bootstrap=False, max_features=None, random_state=7).fit(X, y)
    q_nan = q.copy()
    q_nan[-1, 1] = np.nan
    q_nan[0, 0] = np.nan
    np.testing.assert_array_equal(restored.predict(q_nan), sk.predict(q_nan))
    np.testing.assert_allclose(restored.predict_proba(q_nan), sk.predict_proba(q_nan), atol=1e-12)
    q_inf = q.copy()
    q_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        restored.predict(q_inf)


def test_metal_labels_follow_the_present_classes():
    X = np.random.default_rng(3).normal(size=(500, 6)).astype(np.float32)
    model = fit_on("gpu", X, (X[:, 0] > 0).astype(int) + (X[:, 1] > 0), n_estimators=6)
    codes, expected = model.predict(X), model.predict_proba(X)
    for names in (np.array(["low", "middle", "high"]), np.array([0.5, 1.5, 2.5]), np.arange(3)):
        model.classes_ = names
        np.testing.assert_array_equal(model.predict(X), names[codes])
    assert get_last_backend_event().extra["solver"] == "metal-forest-traversal"
    model.classes_ = ["low", "middle", "high"]  # no array: only the labels need one
    np.testing.assert_array_equal(model.predict_proba(X), expected)
    assert get_last_backend_event().extra["solver"] == "metal-forest-traversal"


def test_metal_uniform_weights_and_pruning_match_cpu():
    rng = np.random.default_rng(771)
    X = rng.normal(size=(2048, 10)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int32)
    sw = np.full(len(X), 2.5)
    kwargs = {
        "n_estimators": 12,
        "max_depth": 7,
        "min_weight_fraction_leaf": 0.02,
        "ccp_alpha": 0.003,
        "bootstrap": False,
    }
    cpu = fit_on("cpu", X, y, **kwargs)
    with config_context(device="cpu"):
        cpu_w = RandomForestClassifier(random_state=7, **kwargs).fit(X, y, sample_weight=sw)
    with config_context(device="gpu"):
        gpu_w = RandomForestClassifier(random_state=7, **kwargs).fit(X, y, sample_weight=sw)

    for e_g, e_c in zip(gpu_w.estimators_, cpu_w.estimators_, strict=True):
        np.testing.assert_array_equal(e_g.tree_.nodes, e_c.tree_.nodes)
        np.testing.assert_allclose(e_g.tree_.weighted_n_node_samples, e_c.tree_.weighted_n_node_samples)
    np.testing.assert_allclose(gpu_w.predict_proba(X[::5]), cpu_w.predict_proba(X[::5]), atol=1e-12)
    assert cpu.n_classes_ == 2


def test_warm_start_on_gpu_keeps_cpu_missing_splits():
    X = np.array([[0], [0], [np.nan], [np.nan]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    model = fit_on("cpu", X, y, n_estimators=1, bootstrap=False, warm_start=True)
    assert np.isinf(model.estimators_[0].tree_.threshold[0])
    finite = np.nan_to_num(X, nan=1.0)
    with config_context(device="gpu"):
        model.set_params(n_estimators=2).fit(finite, y)
    for query in (finite, X):
        leaves = np.column_stack([tree.apply(query) for tree in model.estimators_])
        expected = np.mean([tree.predict_proba(query) for tree in model.estimators_], axis=0)
        np.testing.assert_array_equal(model.apply(query), leaves)
        np.testing.assert_array_equal(model.predict_proba(query), expected)
        np.testing.assert_array_equal(model.predict(query), expected.argmax(axis=1))
        assert get_last_backend_event().backend == "cpu"


def test_auto_metal_retains_small_second_class_probability(monkeypatch):
    from mlxlearn.ensemble import _forest

    X = np.zeros((2, 1), dtype=np.float32)
    with config_context(device="auto"):
        model = RandomForestClassifier(n_estimators=1, random_state=0, bootstrap=False)
        model.fit(X, [0, 1], sample_weight=[1.0, 1e-22])
    expected = model.estimators_[0].predict_proba(X)
    assert expected[0, 0] == 1 and expected[0, 1] > 0
    monkeypatch.setattr(_forest, "_metal_query_eligible", lambda *args: True)
    monkeypatch.setattr(_forest._metal_module(True), "ready", lambda: True)
    result = model.predict_proba(X)
    assert get_last_backend_event().backend == "mlx"
    np.testing.assert_allclose(result, expected, atol=0, rtol=1e-13)


def test_explicit_gpu_errors_and_auto_fallback():
    X = np.arange(160, dtype=np.float32).reshape(40, 4)
    y_20 = np.arange(40) % 20
    auto = fit_on("auto", X, y_20, n_estimators=6)
    assert auto.execution_backend_ == "cpu"

    with pytest.raises(UnsupportedInputError, match="up to 16 classes"):
        fit_on("gpu", X, y_20, n_estimators=6)

    y_2 = np.arange(40) % 2
    with config_context(device="gpu"):
        with pytest.raises(UnsupportedInputError, match="uniform"):
            RandomForestClassifier(n_estimators=6, bootstrap=False).fit(
                X, y_2, sample_weight=np.arange(1, 41, dtype=np.float64)
            )
        X_inf = X.copy()
        X_inf[-1, -1] = np.inf
        with pytest.raises(ValueError, match="infinit"):
            RandomForestClassifier(n_estimators=6).fit(X_inf, y_2)


def test_auto_cold_readiness_guard(monkeypatch):
    from mlxlearn._kernels import _forest_metal as metal
    from mlxlearn.ensemble import _forest

    rng = np.random.default_rng(43)
    X = rng.normal(size=(1024, 16)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32)
    prepared = []

    def prepare():
        prepared.append(True)
        return True

    with monkeypatch.context() as cold:
        cold.setattr(_forest, "_metal_fit_eligible", lambda *a, **kw: True)
        cold.setattr(metal, "ready", lambda: False, raising=False)
        cold.setattr(metal, "prepare", prepare, raising=False)
        cpu = fit_on("auto", X, y, n_estimators=8, max_depth=4)
        assert cpu.execution_backend_ == "cpu"
        assert get_last_backend_event().reason == "preparing-metal"
        assert prepared == [True]
        # Explicit GPU runs synchronously even while cold.
        explicit = fit_on("gpu", X[:128], y[:128], n_estimators=4, max_depth=2)
        assert explicit.execution_backend_ == "mlx"
        cold.setattr(metal, "prepare", lambda: False, raising=False)
        fit_on("auto", X, y, n_estimators=8, max_depth=4)
        assert get_last_backend_event().reason == "device-unavailable"


def _make_sparse_u8(seed: int, n: int, d: int, classes: int):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, d), dtype=np.float32)
    mask = rng.random((n, d)) < 0.25
    X[mask] = rng.integers(1, 256, size=int(mask.sum())).astype(np.float32)
    # Include a constant column, a binary column, a duplicate column, and -0.0f.
    X[:, 0] = 7.0
    X[:, 1] = (rng.random(n) < 0.3).astype(np.float32) * 200.0
    X[:, 2] = X[:, 3]
    X[0, 4] = np.float32(-0.0)
    score = X[:, 3] * 0.03 + X[:, 5] * 0.02 - X[:, 6] * 0.025 + rng.normal(scale=1.5, size=n)
    bins = np.quantile(score, np.linspace(0.0, 1.0, classes + 1)[1:-1])
    y = np.digitize(score, bins).astype(np.int32)
    return X, y


def _assert_matches_sklearn(model, sk_model, X_query):
    assert len(model.estimators_) == len(sk_model.estimators_)
    for e_m, e_s in zip(model.estimators_, sk_model.estimators_, strict=True):
        np.testing.assert_array_equal(e_m.tree_.children_left, e_s.tree_.children_left)
        np.testing.assert_array_equal(e_m.tree_.children_right, e_s.tree_.children_right)
        np.testing.assert_array_equal(e_m.tree_.feature, e_s.tree_.feature)
        np.testing.assert_allclose(e_m.tree_.threshold, e_s.tree_.threshold, atol=1e-12)
        np.testing.assert_allclose(e_m.tree_.impurity, e_s.tree_.impurity, atol=1e-12)
        np.testing.assert_array_equal(e_m.tree_.n_node_samples, e_s.tree_.n_node_samples)
        np.testing.assert_allclose(e_m.tree_.value, e_s.tree_.value, atol=1e-12)
    np.testing.assert_allclose(model.predict_proba(X_query), sk_model.predict_proba(X_query), atol=1e-12)
    np.testing.assert_array_equal(model.predict(X_query), sk_model.predict(X_query))


@pytest.mark.parametrize(
    ("max_depth", "classes", "n_estimators"),
    [
        (4, 2, 20),
        (8, 5, 36),
        (12, 10, 36),
        (None, 12, 20),
    ],
)
def test_persistent_gpu_and_hybrid_auto_u8_parity(max_depth, classes, n_estimators):
    from sklearn.ensemble import RandomForestClassifier as SklearnRF

    X, y = _make_sparse_u8(100 + classes + (max_depth or 99), 8192, 48, classes)
    q = X[::19]
    kwargs = {"n_estimators": n_estimators, "max_depth": max_depth, "random_state": 17}

    # Ensure Metal pipelines are warm so device="auto" uses the hybrid path.
    gpu = fit_on("gpu", X, y, n_estimators=n_estimators, max_depth=max_depth)
    auto = fit_on("auto", X, y, n_estimators=n_estimators, max_depth=max_depth)
    cpu = fit_on("cpu", X, y, n_estimators=n_estimators, max_depth=max_depth)
    sk = SklearnRF(n_estimators=n_estimators, max_depth=max_depth, random_state=7, n_jobs=1).fit(X, y)

    assert gpu.execution_backend_ == "mlx"
    assert auto.execution_backend_ == "mlx"
    assert cpu.execution_backend_ == "cpu"

    for model in (cpu, gpu, auto):
        _assert_matches_sklearn(model, sk, q)
    for e_a, e_c in zip(auto.estimators_, cpu.estimators_, strict=True):
        np.testing.assert_array_equal(e_a.tree_.nodes, e_c.tree_.nodes)
    assert kwargs["n_estimators"] == len(auto.estimators_)


def test_persistent_gpu_chunking_over_64_trees_and_k16():
    from sklearn.ensemble import RandomForestClassifier as SklearnRF

    X, y = _make_sparse_u8(2026, 1024, 32, 16)
    q = X[::11]
    gpu = fit_on("gpu", X, y, n_estimators=80, max_depth=6)
    cpu = fit_on("cpu", X, y, n_estimators=80, max_depth=6)
    sk = SklearnRF(n_estimators=80, max_depth=6, random_state=7, n_jobs=1).fit(X, y)

    assert gpu.execution_backend_ == "mlx"
    _assert_matches_sklearn(gpu, sk, q)
    _assert_matches_sklearn(cpu, sk, q)


def test_u8_exhaustive_interior_validation_nan_inf_and_non_u8_fallback():
    from sklearn.ensemble import RandomForestClassifier as SklearnRF

    X_base, y = _make_sparse_u8(3031, 8192, 32, 4)
    # Warm Metal once.
    fit_on("gpu", X_base[:128], y[:128], n_estimators=4, max_depth=3)

    # Pick an interior cell skipped by the 64-stride precheck.
    bad_r, bad_c = 5123, 17
    for bad_val in (np.inf, -np.inf):
        X_bad = X_base.copy()
        X_bad[bad_r, bad_c] = np.float32(bad_val)
        for dev in ("cpu", "gpu", "auto"):
            with pytest.raises(ValueError, match="infinit"):
                fit_on(dev, X_bad, y, n_estimators=16, max_depth=5)

    # A missing value moves CPU and automatic fits to the exact general engine;
    # explicit Metal training refuses it.
    X_nan = X_base.copy()
    X_nan[bad_r, bad_c] = np.nan
    sk = SklearnRF(n_estimators=16, max_depth=5, random_state=7, n_jobs=1).fit(X_nan, y)
    for dev in ("cpu", "auto"):
        m = fit_on(dev, X_nan, y, n_estimators=16, max_depth=5)
        _assert_matches_sklearn(m, sk, X_nan[::23])
    with pytest.raises(UnsupportedInputError, match="missing values"):
        fit_on("gpu", X_nan, y, n_estimators=16, max_depth=5)

    for non_u8 in (0.5, -1.0, 256.0):
        X_f = X_base.copy()
        X_f[bad_r, bad_c] = np.float32(non_u8)
        sk = SklearnRF(n_estimators=16, max_depth=5, random_state=7, n_jobs=1).fit(X_f, y)
        for dev in ("cpu", "gpu", "auto"):
            m = fit_on(dev, X_f, y, n_estimators=16, max_depth=5)
            _assert_matches_sklearn(m, sk, X_f[::23])


def test_persistent_u8_uniform_weights_min_split_wide_weights_and_pickle():
    from sklearn.ensemble import RandomForestClassifier as SklearnRF

    X, y = _make_sparse_u8(4049, 8192, 32, 6)
    q = X[::29]

    # 1. bootstrap=False + uniform sample_weight + min_samples_split > 2
    # Power-of-two uniform weight avoids 1-ULP float64 tie-break drift inside sklearn.
    sw_u = np.full(len(X), 2.0, dtype=np.float64)
    sk_u = SklearnRF(
        n_estimators=20, max_depth=8, min_samples_split=6, bootstrap=False, random_state=7, n_jobs=1
    ).fit(X, y, sample_weight=sw_u)
    for dev in ("gpu", "auto", "cpu"):
        with config_context(device=dev):
            m = RandomForestClassifier(
                n_estimators=20, max_depth=8, min_samples_split=6, bootstrap=False, random_state=7
            ).fit(X, y, sample_weight=sw_u)
        _assert_matches_sklearn(m, sk_u, q)
        if dev == "auto":
            restored = pickle.loads(pickle.dumps(m))
            np.testing.assert_allclose(restored.predict_proba(q), sk_u.predict_proba(q), atol=1e-12)

    # Non-power-of-two uniform weight scales weighted_n_node_samples identically across devices.
    sw_u35 = np.full(len(X), 3.5, dtype=np.float64)
    with config_context(device="cpu"):
        m_cpu35 = RandomForestClassifier(
            n_estimators=20, max_depth=8, min_samples_split=6, bootstrap=False, random_state=7
        ).fit(X, y, sample_weight=sw_u35)
    for dev in ("gpu", "auto"):
        with config_context(device=dev):
            m_dev35 = RandomForestClassifier(
                n_estimators=20, max_depth=8, min_samples_split=6, bootstrap=False, random_state=7
            ).fit(X, y, sample_weight=sw_u35)
        for e_d, e_c in zip(m_dev35.estimators_, m_cpu35.estimators_, strict=True):
            np.testing.assert_array_equal(e_d.tree_.nodes, e_c.tree_.nodes)
            np.testing.assert_allclose(e_d.tree_.weighted_n_node_samples, e_c.tree_.weighted_n_node_samples)
        np.testing.assert_allclose(m_dev35.predict_proba(q), m_cpu35.predict_proba(q), atol=1e-12)

    # 2. bootstrap=True with concentrated weights producing max_w in (15, 255] (wb=8 path)
    sw_w8 = np.ones(len(X), dtype=np.float64)
    sw_w8[:10] = 40.0
    sk_w8 = SklearnRF(n_estimators=16, max_depth=6, random_state=7, n_jobs=1).fit(X, y, sample_weight=sw_w8)
    for dev in ("gpu", "auto", "cpu"):
        with config_context(device=dev):
            m = RandomForestClassifier(n_estimators=16, max_depth=6, random_state=7).fit(
                X, y, sample_weight=sw_w8
            )
        _assert_matches_sklearn(m, sk_w8, q)

    # 3. bootstrap=True with ultra-concentrated weight producing max_w > 255 (clean fallback)
    sw_over = np.ones(len(X), dtype=np.float64)
    sw_over[0] = 1000.0
    sk_over = SklearnRF(n_estimators=16, max_depth=6, random_state=7, n_jobs=1).fit(X, y, sample_weight=sw_over)
    for dev in ("gpu", "auto", "cpu"):
        with config_context(device=dev):
            m = RandomForestClassifier(n_estimators=16, max_depth=6, random_state=7).fit(
                X, y, sample_weight=sw_over
            )
        _assert_matches_sklearn(m, sk_over, q)
