"""Metal must preserve the fused CPU tree's node IDs, thresholds and output dtypes."""

import pickle

import numpy as np
import pytest

from mlxlearn import config_context, get_last_backend_event, gpu_available
from mlxlearn.tree import DecisionTreeClassifier

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module", autouse=True)
def requires_tree_metal():
    pytest.importorskip("mlxlearn._kernels._tree_fit_metal")
    pytest.importorskip("mlxlearn._kernels._tree_metal_query")
    if not gpu_available():
        pytest.skip("Metal device unavailable")


def fit_on(device, X, y, **params):
    with config_context(device=device):
        return DecisionTreeClassifier(random_state=7, **params).fit(X, y)


@pytest.mark.parametrize(
    ("classes", "levels", "solver"),
    [(2, 16, "metal-histogram"), (3, 64, "metal-histogram"), (8, 256, "metal-histogram"),
     (3, None, "metal-split"), (16, None, "metal-split")],
)
def test_gpu_fit_matches_packed_cpu_nodes(classes, levels, solver):
    rng = np.random.default_rng(974)
    X = rng.normal(size=(4099, 13)).astype(np.float32) if levels is None else (
        rng.integers(0, levels, (4099, 13)).astype(np.float32)
    )
    X[:, -1] = X[:, 1]
    X[:, -2] = 1
    y = np.array([f"class {i}" for i in rng.integers(classes, size=len(X))])
    kwargs = {"max_depth": 9, "min_samples_leaf": 3}
    cpu = fit_on("cpu", X, y, **kwargs)
    gpu = fit_on("gpu", X, y, **kwargs)
    assert gpu.execution_backend_ == "mlx"
    assert get_last_backend_event().extra["solver"] == solver
    np.testing.assert_array_equal(gpu.tree_.nodes, cpu.tree_.nodes)
    np.testing.assert_array_equal(gpu.tree_.value, cpu.tree_.value)
    for op in ("apply", "predict", "predict_proba", "decision_path"):
        expected = getattr(cpu, op)(X[::7])
        actual = getattr(gpu, op)(X[::7])
        assert get_last_backend_event().backend == "mlx"
        if op == "decision_path":
            expected, actual = expected.toarray(), actual.toarray()
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("unsampled", [np.float32(0.25), np.nextafter(np.float32(0), np.float32(1))])
def test_range_probe_does_not_round_unsampled_values(unsampled):
    X = np.zeros((1025, 3), dtype=np.float32)
    X[1, 0] = unsampled  # Outside the sample used to propose a histogram.
    X[4, 2] = 1
    y = X[:, 2] != 0
    gpu = fit_on("gpu", X, y)
    assert get_last_backend_event().extra["solver"] == "metal-split"
    np.testing.assert_array_equal(gpu.predict(X), y)


def test_auto_confirms_all_values_before_using_integer_histograms():
    from mlxlearn._kernels import _tree_fit_metal as metal

    rng = np.random.default_rng(41)
    X = rng.integers(0, 16, size=(65_536, 32), dtype=np.int8).astype(np.float32)
    y = X[:, 1] > 5
    # Warm histogram pipelines so standalone (-k) cold runs still exercise warm auto routing.
    fit_on("gpu", X[:32], y[:32], max_depth=1)
    hist_ready = getattr(metal, "hist_ready", None)
    if hist_ready is not None:
        assert hist_ready()
    model = fit_on("auto", X, y, max_depth=4)
    assert get_last_backend_event().extra["solver"] == "metal-histogram"
    np.testing.assert_array_equal(model.predict(X), y)
    # The sampled rows still look integer-valued after this edit.
    X[1, 3] = 0.125
    model = fit_on("auto", X, y, max_depth=4)
    assert get_last_backend_event().extra["solver"] == "presorted-native"
    np.testing.assert_array_equal(model.predict(X), y)


def test_auto_histogram_cold_readiness_guard(monkeypatch):
    from mlxlearn._kernels import _tree_fit_metal as metal

    rng = np.random.default_rng(43)
    X = rng.integers(0, 16, size=(65_536, 32), dtype=np.int8).astype(np.float32)
    y = X[:, 0] > 7
    prepared = []

    def prepare():
        prepared.append(True)
        return True

    with monkeypatch.context() as cold:
        cold.setattr(metal, "hist_ready", lambda: False, raising=False)
        cold.setattr(metal, "prepare_hist", prepare, raising=False)
        cpu = fit_on("auto", X, y, max_depth=4)
        assert cpu.execution_backend_ == "cpu"
        assert get_last_backend_event().reason == "preparing-metal"
        assert prepared == [True]
        # Explicit GPU always runs fit_hist synchronously even while cold.
        explicit = fit_on("gpu", X[:128], y[:128], max_depth=2)
        assert explicit.execution_backend_ == "mlx"
        assert get_last_backend_event().extra["solver"] == "metal-histogram"
        cold.setattr(metal, "prepare_hist", lambda: False, raising=False)
        fit_on("auto", X, y, max_depth=4)
        assert get_last_backend_event().reason == "device-unavailable"

    hist_ready = getattr(metal, "hist_ready", None)
    if hist_ready is not None:
        assert hist_ready() is True


def test_metal_validation_rounding_and_pickle():
    x0, x1 = 2**24 + 2, 2**24 + 4
    X = np.array([[x0, 0], [x1, 0]], dtype=np.float32)
    y = np.array(["left", "右"])
    model = fit_on("gpu", X, y)
    q = np.array([[x0, 0], [x0 + 1., 0], [x1, 0]])
    pred = model.predict(q)
    np.testing.assert_array_equal(pred, ["left", "右", "右"])
    restored = pickle.loads(pickle.dumps(model))
    assert model.tree_._metal_plan is not None and restored.tree_._metal_plan is None
    np.testing.assert_array_equal(restored.predict(q), pred)
    q[-1, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        restored.predict(q)
    np.testing.assert_array_equal(restored.predict(q, check_input=False), pred)
    with config_context(device="cpu"):
        restored.fit(X, y[::-1])
    np.testing.assert_array_equal(restored.predict(X), y[::-1])
    assert get_last_backend_event().backend == "cpu"
    np.testing.assert_array_equal(pred, ["left", "右", "右"])  # retained shared output


def test_explicit_metal_weights_and_input_validation():
    X = np.arange(30, dtype=np.float32).reshape(10, 3)
    y = X[:, 0] > 10
    with config_context(device="gpu"):
        with pytest.raises(ValueError, match="uniform"):
            DecisionTreeClassifier().fit(X, y, sample_weight=np.arange(1, 11))
        X[-1, -1] = np.inf
        with pytest.raises(ValueError, match="infinit"):
            DecisionTreeClassifier().fit(X, y)


def test_more_than_sixteen_classes_uses_cpu_in_auto():
    X = np.arange(120, dtype=np.float32).reshape(40, 3)
    labels = np.arange(40) % 20
    model = fit_on("auto", X, labels)
    assert model.execution_backend_ == "cpu"
    with pytest.raises(ValueError, match="up to 16 classes"):
        fit_on("gpu", X, labels)


def test_metal_fit_pruning_with_uniform_weights():
    rng = np.random.default_rng(771)
    X = rng.integers(0, 10, size=(4096, 9)).astype(np.float32)
    y = np.where(X[:, 2] > X[:, 3], 1, rng.integers(2, size=len(X)))
    results = []
    for device in ("cpu", "gpu"):
        with config_context(device=device):
            tree = DecisionTreeClassifier(random_state=44, min_weight_fraction_leaf=0.01,
                                          min_samples_split=0.025, ccp_alpha=0.002)
            tree.fit(X, y, sample_weight=np.full(len(X), 2.0))
        results.append((tree.tree_.nodes, tree.tree_.weighted_n_node_samples,
                        tree.predict_proba(X[::3])))
    for cpu, gpu in zip(*results, strict=True):
        np.testing.assert_array_equal(cpu, gpu)


def test_unsplittable_continuous_root_reports_cpu_and_predicts_on_gpu():
    X = np.array([[0.25, 1.0], [0.75, 0.0]], dtype=np.float32)
    model = fit_on("gpu", X, np.array([0, 1]), min_samples_leaf=2)
    assert get_last_backend_event().extra["solver"] == "host-stump"
    assert model.execution_backend_ == "cpu"
    np.testing.assert_array_equal(model.predict(X), [0, 0])
    assert get_last_backend_event().backend == "mlx"


@pytest.mark.parametrize(("classes", "seed"), [(2, 3), (4, 17), (7, 113)])
def test_continuous_frontier_keeps_depth_first_ties(classes, seed):
    # The first feature produces a unique root. Some descendants contain
    # duplicates, nearly equal float32 values and newly constant columns.
    rng = np.random.default_rng(557)
    X = rng.standard_normal((32_773, 65), dtype=np.float32)
    left = X[:, 0] < 0.4
    X[left, 2] = X[left, 1]
    X[left, 3] = 0
    X[~left, 2] = np.round(X[~left, 2], 1)
    tiny = np.nextafter(np.float32(0), np.float32(1))
    X[::2, -1] = -np.float32(1e-7)
    X[1::2, -1] = tiny
    labels = np.where(left, (X[:, 1] > 0).astype(int), classes - 1)
    noise = rng.random(len(X)) < 0.3
    labels[noise] = rng.integers(classes, size=np.count_nonzero(noise))
    params = {"random_state": seed, "max_depth": 13, "min_samples_leaf": 2,
              "min_impurity_decrease": 1e-8}
    with config_context(device="cpu"):
        cpu = DecisionTreeClassifier(**params).fit(X, labels)
    with config_context(device="gpu"):
        metal = DecisionTreeClassifier(**params).fit(X, labels)
    assert get_last_backend_event().extra["solver"] == "metal-split"
    np.testing.assert_array_equal(metal.tree_.nodes, cpu.tree_.nodes)
    np.testing.assert_array_equal(metal.tree_.value, cpu.tree_.value)


def test_continuous_frontier_resumes_seeded_dfs_at_exact_ties():
    rng = np.random.default_rng(19)
    X = rng.normal(size=(6001, 26)).astype(np.float32)
    X = np.repeat(X, 2, axis=1)
    labels = np.logical_xor(X[:, 0] > 0, X[:, 2] > 0)
    for seed in (0, 47):
        with config_context(device="cpu"):
            cpu = DecisionTreeClassifier(random_state=seed, max_depth=8).fit(X, labels)
        with config_context(device="gpu"):
            gpu = DecisionTreeClassifier(random_state=seed, max_depth=8).fit(X, labels)
        assert gpu.tree_._packed == cpu.tree_._packed


def test_auto_continuous_fit_uses_ready_splitter_and_cpu_prediction(monkeypatch):
    from mlxlearn._kernels import _tree_fit_metal as metal
    from mlxlearn.tree import _fit_policy

    monkeypatch.setattr(_fit_policy.HostActivity, "sample", lambda self: (0.2, 0.1, False))

    rng = np.random.default_rng(151)
    X = rng.normal(size=(32_768, 32)).astype(np.float32)
    y = X[:, 0] + X[:, 3] + rng.normal(size=len(X)) > 0
    prepared = []

    def prepare():
        prepared.append(True)
        return True

    with monkeypatch.context() as cold:
        cold.setattr(metal, "split_ready", lambda: False)
        cold.setattr(metal, "prepare_split", prepare)
        cpu = fit_on("auto", X, y, max_depth=8)
        assert cpu.execution_backend_ == "cpu"
        assert get_last_backend_event().reason == "preparing-metal"
        assert prepared == [True]
    explicit = fit_on("gpu", X, y, max_depth=8)
    assert metal.split_ready()
    auto = fit_on("auto", X, y, max_depth=8)
    assert auto.execution_backend_ == "mlx"
    assert get_last_backend_event().reason == "warm-crossover"
    assert auto.tree_._packed == cpu.tree_._packed == explicit.tree_._packed
    pred = auto.predict(X[::7])
    assert get_last_backend_event().backend == "cpu"
    np.testing.assert_array_equal(pred, cpu.predict(X[::7]))


def test_auto_avoids_startup_for_small_and_separable_fits(monkeypatch):
    from mlxlearn.tree import _classification

    def unexpected(*args):
        pytest.fail("Metal was initialized for a CPU workload")

    monkeypatch.setattr(_classification, "_metal_module", unexpected)
    rng = np.random.default_rng(993)
    X = rng.normal(size=(40_000, 32)).astype(np.float32)
    for x, y in [(X, X[:, 1] > 0), (X[:1024], rng.integers(2, size=1024))]:
        model = fit_on("auto", x, y)
        assert model.execution_backend_ == "cpu"
        assert get_last_backend_event().reason == "below-crossover"


def test_auto_large_continuous_fit_chooses_metal_from_cold(monkeypatch):
    from mlxlearn._kernels import _tree_fit_metal as metal

    # Other tests may already have warmed the process-wide pipeline cache.
    monkeypatch.setattr(metal, "split_ready", lambda: False)
    rng = np.random.default_rng(922)
    X = rng.standard_normal((65_536, 128), dtype=np.float32)
    y = X[:, 0] + X[:, 1] > 0
    model = fit_on("auto", X, y, max_depth=16)
    event = get_last_backend_event()
    assert (model.execution_backend_, event.reason, event.extra["solver"]) == (
        "mlx", "cold-crossover", "metal-split"
    )
    cpu = fit_on("cpu", X, y, max_depth=16)
    assert model.tree_._packed == cpu.tree_._packed


def test_auto_changes_warm_route_with_host_pressure(monkeypatch):
    from mlxlearn._kernels import _tree_fit_metal as metal
    from mlxlearn.tree import _fit_policy

    rng = np.random.default_rng(242)
    X = rng.standard_normal((25_000, 32), dtype=np.float32)
    y = X[:, 0] + X[:, 1] > 0
    explicit = fit_on("gpu", X, y, max_depth=8)
    assert metal.split_ready()
    for activity, backend in [((1., 0.9, True), "cpu"), ((0.2, 0.1, False), "mlx")]:
        monkeypatch.setattr(_fit_policy.HostActivity, "sample", lambda self, a=activity: a)
        model = fit_on("auto", X, y, max_depth=8)
        event = get_last_backend_event()
        assert model.execution_backend_ == backend
        assert event.extra["other_cpu_fraction"] == activity[1]
        assert model.tree_._packed == explicit.tree_._packed


def test_auto_native_device_absence_and_unexpected_failure(monkeypatch):
    from mlxlearn._kernels import _tree_fit_metal as metal
    from mlxlearn.exceptions import DeviceError
    from mlxlearn.tree import _fit_policy

    monkeypatch.setattr(_fit_policy.HostActivity, "sample", lambda self: (0.2, 0.1, False))

    rng = np.random.default_rng(211)
    X = rng.normal(size=(32_768, 32)).astype(np.float32)
    y = rng.integers(2, size=len(X))
    monkeypatch.setattr(metal, "split_ready", lambda: False)
    monkeypatch.setattr(metal, "prepare_split", lambda: False)
    assert fit_on("auto", X, y, max_depth=8).execution_backend_ == "cpu"
    assert get_last_backend_event().reason == "device-unavailable"

    monkeypatch.setattr(metal, "split_ready", lambda: True)
    monkeypatch.setattr(metal, "fit", lambda *args: None)
    assert fit_on("auto", X, y, max_depth=8).execution_backend_ == "cpu"
    assert get_last_backend_event().reason == "device-unavailable"
    with pytest.raises(DeviceError, match="unavailable"):
        fit_on("gpu", X, y, max_depth=8)

    def broken(*args):
        raise RuntimeError("command buffer failed")

    monkeypatch.setattr(metal, "fit", broken)
    with pytest.raises(RuntimeError, match="command buffer failed"):
        fit_on("auto", X, y, max_depth=8)


def test_raw_fork_rejects_inherited_metal_startup():
    import subprocess
    import sys
    from textwrap import dedent

    # A separate interpreter provides a cold pipeline. Let the child exit
    # normally so an inherited worker cannot hang interpreter shutdown either.
    script = dedent("""
        import os
        import signal
        import sys

        import numpy as np
        from mlxlearn._kernels import _tree_fit_metal as metal

        X = np.linspace(0, 1, 256, dtype=np.float32).reshape(32, 8)
        y = np.arange(32, dtype=np.int32) % 2
        args = X, y, 2, 3, 2, 1, 7, 0.
        assert metal.prepare_split()
        child = os.fork()
        if child == 0:
            signal.alarm(5)
            for call in (metal.prepare_split, lambda: metal.fit(*args)):
                try:
                    call()
                except RuntimeError as exc:
                    assert "spawn" in str(exc)
                else:
                    raise AssertionError("forked child reused parent Metal training")
            sys.exit(0)
        _, status = os.waitpid(child, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        assert metal.fit(*args) is not None
    """)
    subprocess.run([sys.executable, "-c", script], check=True, timeout=15)


def test_labels_follow_the_present_classes():
    X = np.random.default_rng(3).normal(size=(500, 6)).astype(np.float32)
    model = fit_on("gpu", X, (X[:, 0] > 0).astype(int) + (X[:, 1] > 0))
    codes, expected = model.predict(X), model.predict_proba(X)
    for names in (np.array(["low", "middle", "high"]), np.array([0.5, 1.5, 2.5]), np.arange(3)):
        model.classes_ = names
        np.testing.assert_array_equal(model.predict(X), names[codes])
    assert get_last_backend_event().extra["solver"] == "metal-traversal"
    model.classes_ = ["low", "middle", "high"]  # no array: only the labels need one
    np.testing.assert_array_equal(model.predict_proba(X), expected)
    assert get_last_backend_event().extra["solver"] == "metal-traversal"
