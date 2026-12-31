"""SVC on data, settings and processes that used to break it."""

from __future__ import annotations

import contextlib
import gc
import subprocess
import sys
import textwrap
import time
import tracemalloc
import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_blobs, make_classification
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC as SkSVC

import mlxlearn
from mlxlearn import config_context
from mlxlearn._common.config import tuning_context
from mlxlearn._kernels.svc_predict import PreparedKernel
from mlxlearn._solvers import block_smo
from mlxlearn.exceptions import UnsupportedInputError
from mlxlearn.svm import SVC, _classes


@pytest.fixture(params=["cpu", "mlx"])
def backend(request):
    with tuning_context(force_backend=request.param):
        yield request.param


def _data(n_samples=400, n_features=6, n_classes=2, seed=0):
    return make_classification(n_samples, n_features, n_informative=4, n_redundant=0, n_classes=n_classes,
                               flip_y=0.05, random_state=seed)


def _primal(model, X, y, C):
    """The objective that a binary linear SVC minimizes, from its public attributes."""
    coef = model.dual_coef_ @ model.support_vectors_
    margin = np.where(y == model.classes_[1], 1.0, -1.0) * model.decision_function(X)
    return 0.5 * float(np.sum(coef**2)) + (C * np.maximum(0.0, 1.0 - margin)).sum()


# ------------------------------------------------------------------ units and offsets


@pytest.mark.parametrize("unit", [1e-30, 1e-20, 1e-7, 1e18, 1e30])
def test_rbf_does_not_depend_on_the_unit_of_the_data(backend, unit):
    X, y = _data()
    reference = SVC().fit(X, y)
    model = SVC().fit(X * unit, y)
    np.testing.assert_allclose(model.decision_function(X * unit), reference.decision_function(X), atol=5e-3)
    np.testing.assert_array_equal(model.predict(X * unit), SkSVC().fit(X * unit, y).predict(X * unit))


@pytest.mark.parametrize("constant", [1e3, 7.25e9, 1e30])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_linear_ignores_a_constant_feature(constant, n_classes):
    X, y = _data(n_classes=n_classes)
    wide = np.c_[X, np.full(len(X), constant)]
    expected = SVC(kernel="linear", decision_function_shape="ovo").fit(X, y)
    model = SVC(kernel="linear", decision_function_shape="ovo").fit(wide, y)
    np.testing.assert_allclose(model.decision_function(wide), expected.decision_function(X), atol=5e-3)
    np.testing.assert_array_equal(model.predict(wide[:1]), expected.predict(X[:1]))


def test_linear_objective_does_not_suffer_from_an_offset():
    X, y = _data(600, 8)
    objective = [_primal(SVC(kernel="linear").fit(X + shift, y), X + shift, y, 1.0) for shift in (0, 100, 1000)]
    np.testing.assert_allclose(objective, objective[0], rtol=2e-4)


def _exact_gap(model, X, y, C):
    """Violation of the optimality conditions of a binary linear SVC, in float64 around the mean."""
    signs = np.where(y == model.classes_[1], 1.0, -1.0)
    alpha = np.zeros(len(y))
    alpha[model.support_] = model.dual_coef_[0] * signs[model.support_]
    centred = X - X.mean(axis=0)
    gradient = centred @ ((alpha * signs) @ centred) - signs
    up, low = np.where(signs > 0, [alpha < C, alpha > 0], [alpha > 0, alpha < C])
    return gradient[low].max() - gradient[up].min()


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
@pytest.mark.parametrize("n_samples, cache_size", [(100, 200), (900, 200), (900, 0.5)])
@pytest.mark.parametrize("C", [10.0, 1000.0])
def test_linear_fits_reach_the_optimum_of_the_given_problem(backend, n_samples, cache_size, C):
    """Rounded to float32, the kernel entries have an optimum with another boundary."""
    X, y = _data(n_samples, 4)
    X *= [1.0, 30.0, 1000.0, 0.01]
    model = SVC(kernel="linear", C=C, cache_size=cache_size).fit(X, y)
    assert model.fit_status_ == 0
    assert _exact_gap(model, X, y, C) < 1.1e-3
    dual = np.abs(model.dual_coef_).sum() - 0.5 * np.sum((model.dual_coef_ @ model.support_vectors_) ** 2)
    assert _primal(model, X, y, C) - dual < 1.1e-3 * C * n_samples


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
def test_each_pair_of_a_linear_fit_reaches_its_optimum():
    X, y = _data(700, 5, n_classes=4)
    X *= [1.0, 1e3, 1e-2, 30.0, 1.0]
    model = SVC(kernel="linear", C=100.0, decision_function_shape="ovo").fit(X, y)
    assert model.fit_status_ == 0
    decision, pair = model.decision_function(X), 0
    for i in range(4):
        for j in range(i + 1, 4):
            rows = np.flatnonzero((y == i) | (y == j))
            alone = SVC(kernel="linear", C=100.0).fit(X[rows], y[rows])
            assert _exact_gap(alone, X[rows], y[rows], 100.0) < 1.1e-3
            np.testing.assert_allclose(-decision[rows, pair], alone.decision_function(X[rows]), atol=0.05)
            pair += 1


def test_joint_updates_reach_the_optimum_of_unscaled_data():
    # Pair updates need more than a hundred thousand steps here.
    X, y = load_breast_cancer(return_X_y=True)
    model = SVC(kernel="linear", max_iter=20_000).fit(X, y)
    assert model.fit_status_ == 0
    assert _primal(model, X, y, 1.0) < 48.9  # scikit-learn 49.96; no solution is below 48.87


def test_float32_overflow_is_reported_or_left_to_scikit_learn():
    X, y = _data(2100, 500)
    X *= 1e14
    with pytest.raises(UnsupportedInputError, match="float32 range") as caught:
        SVC(kernel="poly", gamma=1.0).fit(X, y)
    assert caught.value.reason == "float32-overflow"
    with pytest.raises(ValueError, match="not finite") as expected:
        SkSVC(kernel="poly", gamma=1.0).fit(X, y)
    mlxlearn.patch_sklearn()
    from sklearn.svm import SVC as PatchedSVC

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="not finite") as actual:
            PatchedSVC(kernel="poly", gamma=1.0).fit(X, y)
    assert str(actual.value) == str(expected.value)


def test_queries_beyond_float32_get_the_decision_of_scikit_learn(backend):
    X, y = _data()
    queries = np.vstack([X[:3], np.full((1, 6), 3e38), np.full((1, 6), -1e200)])
    for kernel, tolerance in (("rbf", 2e-2), ("sigmoid", 2e-2), ("poly", 0.0)):
        # The cube of the last query leaves even the float64 range.
        rows = queries[:4] if kernel == "poly" else queries
        expected = SkSVC(kernel=kernel, gamma=0.1).fit(X, y).decision_function(rows)
        actual = SVC(kernel=kernel, gamma=0.1).fit(X, y).decision_function(rows)
        np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=tolerance)


def test_the_host_takes_over_where_float32_is_too_coarse():
    # One unscaled column makes the squared distances about 1e9 times 1 / gamma.
    X, y = _data(300)
    X = np.c_[X, np.random.default_rng(0).normal(0, 3e4, len(X))]
    expected = SkSVC(gamma=0.5).fit(X, y)
    with tuning_context(force_backend="mlx"):
        model = SVC(gamma=0.5).fit(X, y)
    assert model.execution_backend_ == "cpu"
    assert mlxlearn.get_last_backend_event().reason == "float32-accuracy"
    np.testing.assert_allclose(model.decision_function(X), expected.decision_function(X), atol=5e-3)


# ----------------------------------------------------------------- convergence and C


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_an_infinite_c_is_a_hard_margin(backend, kernel):
    X, y = make_blobs(120, 3, centers=2, random_state=2)
    weights = np.ones(len(X))
    weights[:5] = 0.0
    expected = SkSVC(kernel=kernel, C=np.inf).fit(X, y, weights)
    model = SVC(kernel=kernel, C=np.inf).fit(X, y, weights)
    assert model.fit_status_ == 0
    np.testing.assert_allclose(model.decision_function(X), expected.decision_function(X), atol=5e-3)


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
def test_an_infinite_c_needs_classes_that_can_be_separated():
    X, y = make_classification(100, 3, n_informative=2, n_redundant=0, n_clusters_per_class=1, flip_y=0.1, random_state=0)
    with pytest.raises(UnsupportedInputError, match="C=inf allows no training errors") as caught:
        SVC(kernel="linear", C=np.inf).fit(X, y)
    assert caught.value.reason == "not-separable"
    mlxlearn.patch_sklearn()
    from sklearn.svm import SVC as PatchedSVC

    settings = {"kernel": "linear", "C": np.inf, "max_iter": 1_000_000}
    with tuning_context(force_backend="cpu"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = PatchedSVC(**settings).fit(X, y)
        expected = SkSVC(**settings).fit(X, y)
    assert mlxlearn.get_last_backend_event().reason == "not-separable"
    np.testing.assert_array_equal(model.dual_coef_, expected.dual_coef_)


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
@pytest.mark.parametrize("kernel, cache_size", [("linear", 200), ("rbf", 200), ("poly", 200), ("sigmoid", 200), ("rbf", 0.001)])
def test_contradicting_rows_end_a_hard_margin_fit(kernel, cache_size):
    """Pair updates, the only ones for a sigmoid kernel or a tiny cache, would use up their ten million steps."""
    X, y = make_blobs(1000, 5, centers=2, cluster_std=1.0, random_state=0)
    X[1], y[:2] = X[0], (0, 1)
    for rows in (60, 1000):
        for values in (X[:rows], np.repeat(X[:1], rows, axis=0)):
            with pytest.raises(UnsupportedInputError) as caught:
                SVC(kernel=kernel, C=np.inf, cache_size=cache_size).fit(values, y[:rows])
            assert caught.value.reason == "not-separable"


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
@pytest.mark.parametrize("rows", [60, 100, 500])
@pytest.mark.parametrize("kernel", ["linear", "poly"])
def test_one_far_row_does_not_prevent_a_hard_margin(kernel, rows):
    """Its kernel entries are huge. With the rounded ones a coefficient can even overflow."""
    for seed in range(8):
        X = np.random.default_rng(seed).normal(size=(20 * rows, 4 if kernel == "linear" else 3))
        # The distance from a surface between the classes
        score = X[:, 0] - X[:, 1] if kernel == "linear" else X.prod(axis=1) / np.linalg.norm(X, axis=1) ** 3
        kept = np.flatnonzero(np.abs(score) > (0.2 if kernel == "linear" else 0.04))[:rows]
        X, sign = X[kept], np.sign(score[kept])
        if kernel == "linear":
            X[0, 3] = 999999.0  # a code for a missing value
        else:
            X[0] *= 30.0
        model = SVC(kernel=kernel, C=np.inf).fit(X, sign)
        assert model.fit_status_ == 0
        assert (sign * model.decision_function(X)).min() > 0.99


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
@pytest.mark.parametrize("rows", [100, 500])
def test_overlapping_classes_with_a_far_row_are_refused_at_once(rows):
    """The far row keeps the coefficients small for millions of updates."""
    for seed in range(3):
        rng = np.random.default_rng((78, seed))
        X = rng.normal(size=(rows, 4))
        y = X @ rng.normal(size=4) / 2 + rng.normal(size=rows) > 0
        X[rng.integers(rows), rng.integers(4)] = 1e5
        with pytest.raises(UnsupportedInputError) as caught:
            SVC(kernel="linear", C=np.inf, max_iter=100_000).fit(X, y)
        assert caught.value.reason == "not-separable"


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
def test_a_tolerance_below_the_rounding_does_not_disprove_a_hard_margin():
    for seed in range(5):
        rng = np.random.default_rng((6, seed, 1500, 10))
        X, slope = rng.normal(size=(9000, 10)), rng.normal(size=10)
        distance = X @ (slope / np.linalg.norm(slope))
        kept = np.flatnonzero(np.abs(distance) > 0.1)[:1500]
        X, y = X[kept] * 10.0 ** rng.integers(-2, 4, 10), distance[kept] > 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = SVC(kernel="linear", C=np.inf, tol=1e-6).fit(X, y)
        np.testing.assert_array_equal(model.predict(X), y)


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
@pytest.mark.parametrize("rows", [60, 100, 127])
def test_a_far_row_in_a_small_table_with_a_small_budget(rows):
    """Pair updates on rounded kernel entries end early, far from the solution of the given data."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(rows, 4))
        y = X[:, 0] - X[:, 1] + rng.normal(size=rows) > 0
        X[0, 3] = 999999.0  # a code for a missing value
        model = SVC(kernel="linear", max_iter=1000).fit(X, y)
        assert model.fit_status_ == 0
        assert _exact_gap(model, X, y, 1.0) < 2e-3
        X[0, 3] = 1e5
        duals = []
        for budget in (1000, 1001, 1100, 1500):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = SVC(kernel="linear", C=100.0, max_iter=budget).fit(X, y)
            coef = model.dual_coef_[0] @ (X - X.mean(axis=0))[model.support_]
            duals.append(np.abs(model.dual_coef_).sum() - 0.5 * coef @ coef)
        assert min(duals) > 0.5 * max(duals)


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
@pytest.mark.parametrize("rows", [300, 1000])
def test_a_small_budget_is_not_spent_on_steps_that_are_dropped(rows):
    """The first steps on such a table only show that the rounded kernel entries are of no use."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        age, rooms = rng.integers(18, 90, rows), rng.integers(1, 8, rows)
        income = np.rint(np.exp(rng.normal(10.5, 0.6, rows)))
        X = np.column_stack([age, income, rooms, rng.random(rows)])
        y = (age - 50) / 20 + (rooms - 4) / 2 + np.log(income) - 10.5 + 0.5 * rng.normal(size=rows) > 0
        with pytest.warns(ConvergenceWarning):
            model = SVC(kernel="linear", max_iter=1000).fit(X, y)
        assert model.n_iter_[0] <= 1000
        coef = model.dual_coef_ @ model.support_vectors_
        assert np.abs(model.dual_coef_).sum() - 0.5 * np.sum(coef**2) > 0.01  # 0 without support vectors


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
@pytest.mark.parametrize("C, changed_rounding", [(1e10, False), (np.inf, False), (np.inf, True)])
def test_a_large_c_separates_columns_in_different_units(C, changed_rounding, monkeypatch):
    """In float32 this kernel matrix has negative eigenvalues, with which the dual problem has no bound."""
    if changed_rounding:
        # Changes of one ULP in the rounded Gram can select a different
        # working set on another BLAS implementation. The public margins
        # must still agree with the solver's reconstructed weights.
        original = _classes.kernel_matrix

        def rounded_gram(spec, X, **kwargs):
            gram = original(spec, X, **kwargs)
            signs = np.random.default_rng(3).choice([-1, 1], size=gram.shape)
            upper = np.triu(signs)
            direction = np.where(upper + upper.T > 0, np.float32(np.inf), np.float32(-np.inf))
            return np.nextafter(gram, direction)

        monkeypatch.setattr(_classes, "kernel_matrix", rounded_gram)

    X, y = load_breast_cancer(return_X_y=True)
    model = SVC(kernel="linear", C=C).fit(X, y)
    assert model.fit_status_ == 0 and model.n_iter_[0] < 100_000
    assert (np.where(y == 1, 1.0, -1.0) * model.decision_function(X)).min() > 0.998


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
@pytest.mark.parametrize("seed, rows, columns, noise, C", [((0, 60, 6), 60, 5, 1e-6, 1e5), ((1, 400, 5), 400, 20, 1e-5, 1e4)])
def test_nearly_repeated_rows_do_not_lead_in_circles(seed, rows, columns, noise, C):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows // 4, columns))[rng.integers(0, rows // 4, rows)] + noise * rng.normal(size=(rows, columns))
    y = (X @ rng.normal(size=columns) / columns**0.5 + 0.3 * rng.normal(size=rows) > 0).astype(int)
    model = SVC(kernel="linear", C=C).fit(X, y)
    assert model.fit_status_ == 0
    coef, sign = model.dual_coef_[0], np.where(y == 1, 1.0, -1.0)
    weight = coef @ model.support_vectors_
    dual = np.abs(coef).sum() - 0.5 * weight @ weight
    # The best intercept puts one of the rows on its margin.
    bias = sign - (X @ weight)
    losses = np.maximum(0.0, 1.0 - sign * (X @ weight + bias[:, None])).sum(axis=1)
    assert 0.5 * weight @ weight + C * losses.min() < 1.001 * dual


@pytest.mark.parametrize("C, tol", [(1000.0, 1e-3), (100.0, 1e-5)])
def test_a_small_cache_converges_at_a_large_c(C, tol):
    X, y = make_classification(1000, 10, n_informative=5, n_redundant=0, flip_y=0.05, random_state=0)
    small, full = (SVC(C=C, tol=tol, cache_size=size).fit(X, y) for size in (1.2, 200))
    assert small.fit_status_ == full.fit_status_ == 0
    assert max(small._pair_kkt_violation_) < tol
    np.testing.assert_allclose(small.decision_function(X), full.decision_function(X), atol=20 * tol)


@pytest.mark.skipif(not block_smo.available(), reason="optional native block solver is not built")
def test_a_small_pair_that_resists_pair_updates_changes_solver():
    X, y = _data(100, 4)
    X *= [1.0, 30.0, 1000.0, 0.01]
    model = SVC(kernel="linear", C=100.0).fit(X, y)
    assert model._pair_solver_ == ("native_working_set",)
    assert model.fit_status_ == 0
    assert _primal(model, X, y, 100.0) < 4551.2  # 103,807 where scikit-learn gives up
    assert _classes._PAIR_STEPS < model.n_iter_[0] < 50_000
    # The scaled data needs no help.
    assert SVC().fit(X / X.std(axis=0), y)._pair_solver_ == ("native_shrinking",)


# --------------------------------------------------------------- threads and processes


def test_small_weighted_fits_survive_the_rounding_of_their_bounds():
    """Pair updates between unequal bounds can end one rounding error beyond a bound."""
    for seed in range(250):
        rng = np.random.default_rng(seed)
        n_samples = int(rng.integers(8, 120))
        X = (rng.random((n_samples, 3)) < 0.3).astype(float)
        y = (rng.random(n_samples) < 0.5).astype(int)
        y[:2] = 0, 1
        weights = rng.choice([0.5, 1.0, 2.0, 3.0], n_samples)
        C = float(rng.uniform(1.0, 50.0))
        ours, stock = (cls(kernel="linear", C=C).fit(X, y, sample_weight=weights) for cls in (SVC, SkSVC))
        assert ours.fit_status_ == 0
        bounds = C * weights
        # A fit that meets tol is within tol times the sum of its bounds of the optimum.
        assert _primal(ours, X, y, bounds) <= _primal(stock, X, y, bounds) + ours.tol * bounds.sum()


def test_pairs_solved_on_threads_equal_serial_ones(monkeypatch):
    X, y = make_classification(1500, 12, n_informative=8, n_classes=12, n_clusters_per_class=1, random_state=0)
    monkeypatch.setattr(_classes, "_PARALLEL_ENTRIES", 1)
    monkeypatch.setattr(_classes, "_PARALLEL_PAIR", 1)
    models = []
    for threads in (1, 8):
        monkeypatch.setattr(_classes, "host_threads", lambda threads=threads: threads)
        models.append(SVC().fit(X, y))
    for name in ("dual_coef_", "intercept_", "support_", "n_iter_"):
        np.testing.assert_array_equal(*(getattr(model, name) for model in models))


def test_a_fit_without_a_solution_releases_its_kernel_matrix():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(1500, 6)), rng.integers(0, 4, 1500)
    gc.collect()
    gc.disable()
    tracemalloc.start()
    try:
        with config_context(device="cpu"):
            for _ in range(2):  # the first fit fills caches
                before = tracemalloc.get_traced_memory()[0]
                with contextlib.suppress(UnsupportedInputError):
                    SVC(kernel="linear", C=np.inf).fit(X, y)
                time.sleep(0.3)  # for the helper threads
        assert tracemalloc.get_traced_memory()[0] - before < 1e6  # the kernel matrix takes 9 MB
    finally:
        tracemalloc.stop()
        gc.enable()


def test_worker_threads_use_the_settings_of_the_caller(monkeypatch):
    X, y = make_classification(600, 12, n_informative=8, n_classes=6, n_clusters_per_class=1, random_state=0)
    monkeypatch.setattr(_classes, "_PARALLEL_ENTRIES", 1)
    monkeypatch.setattr(_classes, "_PARALLEL_PAIR", 1)
    monkeypatch.setattr(_classes, "host_threads", lambda: 4)
    with tuning_context(smo_min_iter_budget=5, smo_max_iter_factor=0), pytest.warns(ConvergenceWarning):
        model = SVC().fit(X, y)
    assert model.fit_status_ == 1
    assert max(model.n_iter_) <= 5


def test_a_forked_child_can_use_a_host_model():
    code = textwrap.dedent("""
        import os
        import numpy as np
        from mlxlearn.svm import SVC
        X = np.random.default_rng(0).normal(size=(1500, 40))
        y = (X[:, 0] > 0).astype(int)
        X.T @ np.tile(X, (1, 30))  # the parent has used libdispatch
        model = SVC().fit(X, y)
        expected = model.predict(X)
        child = os.fork()
        if not child:
            same = np.array_equal(model.predict(X), expected) and np.array_equal(SVC().fit(X, y).predict(X), expected)
            os._exit(0 if same else 3)
        print("status", os.waitpid(child, 0)[1])
    """)
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=120)
    assert result.stdout.strip() == "status 0", result.stderr


INTERRUPTED = """
import os, signal, threading, time, warnings
import numpy as np
from mlxlearn.svm import SVC
warnings.simplefilter("ignore")
rng = np.random.default_rng(0)
X, y = rng.normal(size=(6000, 12)), rng.integers(0, 4, 6000)
{prepare}
signal.signal(signal.SIGINT, signal.default_int_handler)  # a shell's background jobs ignore it
threading.Timer(0.3, os.kill, [os.getpid(), signal.SIGINT]).start()
start = time.perf_counter()
try:
    {call}
    print("not interrupted")
except KeyboardInterrupt:
    waited = time.perf_counter() - start
    time.sleep(0.5)
    busy = time.process_time()
    time.sleep(0.5)
    print("late" if waited > 2.5 else "busy" if time.process_time() - busy > 0.25 else "stopped")
"""


@pytest.mark.parametrize("prepare, call", [
    # Random labels under a large C keep every pair busy for many seconds.
    ("", "SVC(kernel='poly', coef0=1.0, C=1e4, cache_size=2000).fit(X, y)"),
    ("model, Q = SVC(max_iter=2000).fit(X, y), np.tile(X, (400, 1))", "model.predict(Q)"),
], ids=["fit", "predict"])
def test_an_interrupt_ends_all_work(prepare, call):
    code = INTERRUPTED.format(prepare=prepare, call=call)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.stdout.strip() == "stopped", result.stderr


def test_a_thread_can_fit_while_the_interpreter_exits():
    code = textwrap.dedent("""
        import threading, time
        from sklearn.datasets import make_classification
        from mlxlearn.svm import SVC
        X, y = make_classification(2000, 12, n_informative=8, n_classes=5, n_clusters_per_class=1, random_state=0)
        def train():
            time.sleep(0.5)
            print(SVC().fit(X, y).fit_status_)
        threading.Thread(target=train).start()
    """)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.stdout.strip() == "0", result.stderr


def test_the_second_solver_continues_where_the_first_stopped():
    X, y = make_classification(120, 7, n_informative=3, n_redundant=0, flip_y=0.2, random_state=694)
    model = SVC(kernel="linear", max_iter=2000).fit(X, y)
    assert model._pair_solver_ == ("native_working_set",)
    # scikit-learn needs 1,130 updates.
    assert model.fit_status_ == 0 and model.n_iter_[0] < 1500


# ------------------------------------------------------------------ targets and events


@pytest.mark.parametrize("labels", [["no", "yes"], [-1.0, 1.0], [False, True], ["b", "a", "c"]], ids=str)
def test_labels_and_lists_behave_like_scikit_learn(labels):
    X, codes = _data(150, n_classes=len(labels))
    y = np.array(labels)[codes]
    expected = SkSVC(class_weight="balanced").fit(X.tolist(), y.tolist())
    model = SVC(class_weight="balanced").fit(X.tolist(), y.tolist())
    for name in ("classes_", "class_weight_"):
        ours, stock = getattr(model, name), getattr(expected, name)
        assert ours.dtype == stock.dtype
        np.testing.assert_allclose(*(value if value.dtype.kind == "f" else np.arange(value.size)
                                     for value in (ours, stock)))
    np.testing.assert_array_equal(model.classes_, expected.classes_)
    predicted = model.predict(X.tolist())
    assert predicted.dtype == expected.predict(X).dtype
    np.testing.assert_array_equal(predicted, expected.predict(X))


def test_one_event_per_fit(backend):
    X, y = _data(200)
    mlxlearn.clear_backend_diagnostics()
    SVC().fit(X, y)
    assert [(event.operation, event.backend) for event in mlxlearn.get_backend_diagnostics()] == [("fit", backend)]


def test_the_state_of_a_gpu_kernel_keeps_what_older_releases_read():
    X = np.random.default_rng(0).normal(size=(300, 5)).astype(np.float32)
    with tuning_context(force_backend="mlx"):
        model = SVC().fit(X, X[:, 0] > 0)
        model.decision_function(X)
    assert model._prepared_kernel_.__getstate__()["backend"] == "mlx"


def test_small_queries_of_a_gpu_model_skip_the_gpu(monkeypatch):
    X, y = _data(1500, n_classes=3)
    query = np.random.default_rng(1).normal(size=(5000, X.shape[1]))
    with tuning_context(force_backend="mlx"):
        model = SVC().fit(X, y)
    assert model.execution_backend_ == "mlx"
    expected = model.decision_function(query)

    def refuse(*args, **kwargs):
        raise RuntimeError("the GPU was used")

    monkeypatch.setattr(PreparedKernel, "combine", refuse)
    actual = np.vstack([model.decision_function(row[None]) for row in query[:50]])
    np.testing.assert_allclose(actual, expected[:50], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(model.decision_function(query[:50]), actual, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(model.predict(query[:50]), np.argmax(expected[:50], axis=1))
    with pytest.raises(RuntimeError, match="the GPU was used"):
        model.decision_function(query)


@pytest.mark.parametrize("columns", [20, 100])
def test_large_weights_keep_float64(backend, columns):
    """Two classes that lie close together compared with the distance to the third one."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 900)
    X = rng.normal(size=(900, columns)) * np.where(y == 2, 1.0, 1e-3)[:, None] + 3.0 * (y == 2)[:, None]
    X[y == 1, 0] += 2e-3
    model = SVC(C=1e6, decision_function_shape="ovo", max_iter=100_000).fit(X, y)
    assert np.abs(model.dual_coef_).max() > 1e4
    batches = [model.decision_function(X[start:start + 10]) for start in range(0, 900, 10)]
    np.testing.assert_allclose(model.decision_function(X), np.vstack(batches), rtol=1e-6, atol=1e-6)


def test_one_dominating_column_keeps_float64(backend):
    """Inner products round in the same way for all rows when a year is one of the columns."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 350))
    X[:, 0] = rng.integers(1950, 2025, 3000)
    y = X[:, 1:] @ rng.normal(size=349) / 350**0.5 + 2 * rng.normal(size=3000) > 0
    model = SVC(kernel="poly", C=100.0).fit(X[:1700], y[:1700])
    kernel = (model._gamma * (X[1700:] @ model.support_vectors_.T)) ** 3
    expected = kernel @ model.dual_coef_[0] + model.intercept_[0]
    np.testing.assert_allclose(model.decision_function(X[1700:]), expected, rtol=0, atol=2.0**-8)


def test_a_few_long_rows_keep_float64(backend):
    """The rounding errors of a polynomial grow with the length of the query, not only of the support vectors."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        X = rng.gamma(2, 1, (600, 100))
        slope = rng.normal(size=100)
        slope -= slope.mean()
        long = rng.random(600) < 0.05
        X[long] *= 10
        y = X @ slope / np.linalg.norm(slope) / np.where(long, 10, 1) + rng.normal(size=600) > 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = SVC(kernel="poly", degree=5, C=100.0, max_iter=100_000).fit(X, y)
        expected = (model._gamma * (X @ model.support_vectors_.T)) ** 5 @ model.dual_coef_[0] + model.intercept_[0]
        for rows in (slice(0, 200), slice(200, 400), slice(400, 600), slice(0, 600)):
            np.testing.assert_allclose(model.decision_function(X[rows]), expected[rows], rtol=5e-3, atol=2e-2)
