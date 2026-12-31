"""Sharing MLX's one default device between threads."""

from __future__ import annotations

import contextlib
import gc
import signal
import subprocess
import sys
import threading
import time

import mlx.core as mx
import numpy as np
import pytest

from mlxlearn import config_context
from mlxlearn._common.config import tuning_context
from mlxlearn._common.device import use_device
from mlxlearn.linear_model import LogisticRegression
from mlxlearn.neighbors import KNeighborsClassifier
from mlxlearn_common import _mlx
from mlxlearn_common._mlx import default_device

DEVICES = {"cpu": mx.cpu, "gpu": mx.gpu}


@pytest.fixture(autouse=True, params=["cpu", "gpu"])
def users_default(request):
    """Whatever the user chose must survive every scope."""
    before = mx.default_device()
    mx.set_default_device(DEVICES[request.param])
    try:
        yield DEVICES[request.param]
        assert mx.default_device() == DEVICES[request.param]
        assert (_mlx._open, _mlx._waiting) == ({}, {"cpu": 0, "gpu": 0})
    finally:
        _mlx._waiting.update(cpu=0, gpu=0)  # after a failure, so that the next test does not hang
        mx.set_default_device(before)


def _run(*targets):
    """Run the functions in threads and raise what any of them raised."""
    errors = []

    def guarded(target):
        try:
            target()
        except BaseException as error:  # noqa: BLE001 - raised below
            errors.append(error)

    workers = [threading.Thread(target=guarded, args=(target,), daemon=True) for target in targets]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(30)
        assert not worker.is_alive(), "a scope never got its turn"
    if errors:
        raise errors[0]


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_scopes_switch_and_restore_the_default(kind, users_default):
    with use_device(kind):
        assert mx.default_device() == DEVICES[kind]
        with use_device(kind):
            assert mx.default_device() == DEVICES[kind]
        assert mx.default_device() == DEVICES[kind]
    assert mx.default_device() == users_default
    with pytest.raises(ZeroDivisionError), use_device(kind):
        raise ZeroDivisionError


def test_a_nested_scope_can_use_the_other_device():
    with default_device("cpu"), default_device("gpu"):
        assert mx.default_device() == mx.gpu
    with default_device("cpu"):
        with default_device("gpu"):
            pass
        assert mx.default_device() == mx.cpu


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_scopes_for_one_device_overlap(kind, monkeypatch):
    monkeypatch.setattr(_mlx, "mlx_release", lambda: (0, 32, 0))
    both_inside = threading.Barrier(2, timeout=20)

    def body():
        with default_device(kind):
            both_inside.wait()

    _run(body, body)


def test_gpu_scopes_take_turns_where_mlx_is_not_thread_safe(monkeypatch):
    monkeypatch.setattr(_mlx, "mlx_release", lambda: (0, 31, 9))
    inside = []

    def body():
        for _ in range(20):
            with default_device("gpu"):
                inside.append(1)
                time.sleep(1e-4)
                assert len(inside) == 1
                inside.pop()

    _run(body, body, body)


def test_scopes_for_different_devices_take_turns():
    def body(kind):
        for _ in range(200):
            with default_device(kind):
                assert mx.default_device() == DEVICES[kind]
                time.sleep(1e-5)
                assert mx.default_device() == DEVICES[kind]

    _run(*(lambda kind=kind: body(kind) for kind in ("cpu", "gpu") * 4))


def test_no_device_starves_while_the_other_is_busy():
    stop = threading.Event()

    def busy():  # two of these keep a GPU scope open at all times
        while not stop.is_set():
            with default_device("gpu"):
                time.sleep(1e-3)

    def guest():
        try:
            for _ in range(5):
                with default_device("cpu"):
                    pass
        finally:
            stop.set()

    _run(busy, busy, busy, guest)


def test_an_interrupted_wait_leaves_the_queue(monkeypatch):
    entered, leave = threading.Event(), threading.Event()

    def holder():
        with default_device("gpu"):
            entered.set()
            leave.wait(20)

    def waiter():
        entered.wait(20)
        wait = _mlx._changed.wait

        def interrupted(timeout):
            raise KeyboardInterrupt

        monkeypatch.setattr(_mlx._changed, "wait", interrupted)
        with pytest.raises(KeyboardInterrupt), default_device("cpu"):
            pass
        monkeypatch.setattr(_mlx._changed, "wait", wait)
        leave.set()

    def guest():
        with default_device("gpu"):
            pass

    _run(holder, waiter)
    _run(guest)  # a new scope is not kept waiting


def test_no_scope_opens_where_mlx_would_crash(monkeypatch):
    monkeypatch.setattr(_mlx, "_lost", True)
    with pytest.raises(RuntimeError, match="'spawn'"), default_device("cpu"):
        pass


def test_an_interrupt_leaves_no_scope_open(monkeypatch):
    """Ctrl-C can arrive while a scope opens or closes. Other threads must not wait for it afterwards."""
    dropped = []
    monkeypatch.setattr(sys, "unraisablehook", dropped.append)
    armed, interrupts = False, 0

    def interrupt(*_):
        if armed:
            raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        for delay in np.random.default_rng(0).uniform(2e-6, 3e-4, 400):
            try:
                armed = True
                signal.setitimer(signal.ITIMER_REAL, delay, 0.05)
                while True:
                    with default_device("gpu"):
                        pass
            except KeyboardInterrupt:
                armed = False
                interrupts += 1
            signal.setitimer(signal.ITIMER_REAL, 0)
            assert not _mlx._lock._is_owned()
            assert (_mlx._open, _mlx._waiting, _mlx._previous) == ({}, {"cpu": 0, "gpu": 0}, None)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert interrupts == 400
    assert not dropped  # Python drops an exception that is raised in a finalizer


@pytest.mark.parametrize("where", ["scope", "generator"])
def test_a_fit_interrupted_as_its_scope_ends_leaves_none_open(where):
    owner = default_device if where == "scope" else contextlib._GeneratorContextManager
    X = np.random.default_rng(0).normal(size=(3000, 20))
    hits = []

    def interrupt(frame, event, _):
        if event != "call" or frame.f_code is not owner.__exit__.__code__ or not _mlx._open:
            return
        scope = frame.f_locals["self"]
        if scope._thread is not None if where == "scope" else "prepare" in scope.gen.__name__:
            sys.settrace(None)
            hits.append(1)
            raise KeyboardInterrupt

    gc.collect()
    gc.disable()  # a collection would end the scope as well
    try:
        with config_context(device="gpu"), tuning_context(force_backend="mlx"):
            LogisticRegression().fit(X, X[:, 0] > 0)
            sys.settrace(interrupt)
            with contextlib.suppress(KeyboardInterrupt):
                LogisticRegression().fit(X, X[:, 0] > 0)
        assert hits and not _mlx._open
    finally:
        sys.settrace(None)
        gc.enable()


def test_a_scope_left_open_ends_after_the_scopes_inside_it():
    """The traceback of an interrupt can keep a scope alive while the next fit runs."""
    left_open = default_device("cpu")
    left_open.__enter__()
    with default_device("cpu"):
        del left_open
        assert mx.default_device() == mx.cpu and _mlx._open
    gc.collect()
    assert not _mlx._open


def test_a_scope_that_cannot_open_gives_up_its_turn(monkeypatch, users_default):
    """MLX without a GPU raises when a scope selects it. The scopes behind it must still open."""
    if users_default == mx.gpu:
        pytest.skip("a GPU scope has nothing to select")
    select, opened = mx.set_default_device, []

    def missing(device):
        if device == mx.gpu:
            raise ValueError("no GPU")
        select(device)

    def enter(kind):
        with default_device(kind):
            opened.append(kind)

    def fail():
        with pytest.raises(ValueError, match="no GPU"):
            enter("gpu")

    workers = [threading.Thread(target=fail, daemon=True),
               threading.Thread(target=enter, args=("cpu",), daemon=True)]
    with default_device("cpu"):
        for worker, kind in zip(workers, ("gpu", "cpu"), strict=True):
            worker.start()
            while not _mlx._waiting[kind]:
                time.sleep(1e-3)
        monkeypatch.setattr(mx, "set_default_device", missing)
    for worker in workers:
        worker.join(30)
        assert not worker.is_alive(), "a scope never got its turn"
    assert opened == ["cpu"]


def test_estimators_on_both_devices_run_in_threads():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 12)).astype(np.float32)
    y = (X[:, 0] + 0.5 * rng.normal(size=3000) > 0).astype(int)

    def linear(device):
        with config_context(device=device):
            return LogisticRegression().fit(X, y).coef_

    def neighbors(device):
        with config_context(device=device):
            return KNeighborsClassifier(weights="distance").fit(X, y).predict_proba(X[:300])

    jobs = [(function, device) for function in (linear, neighbors) for device in ("cpu", "gpu")]
    expected = {job: job[0](job[1]) for job in jobs}

    def repeat(job):
        for _ in range(5):
            np.testing.assert_array_equal(job[0](job[1]), expected[job])

    _run(*(lambda job=job: repeat(job) for job in jobs))


OUTSIDE = r"""
import pickle, sys, threading, types
import mlx.core as mx
import numpy as np
from mlxlearn_common import _mlx

SETTINGS = {"compile", "default_device", "set_default_device", "stream", "issubdtype"}
outside, calls = set(), []

def watch(name, function):
    def call(*arguments, **keywords):
        calls.append(name)
        if threading.get_ident() not in _mlx._open:
            outside.add(f"{name} in {sys._getframe(1).f_code.co_filename}")
        if name not in ("asarray", "from_dlpack") and any(isinstance(value, (np.ndarray, np.generic)) for value in arguments):
            outside.add(f"{name} borrows from NumPy in {sys._getframe(1).f_code.co_filename}")
        return function(*arguments, **keywords)
    return call

def watch_product(name, factory):
    return lambda *arguments, **keywords: watch(name, factory(*arguments, **keywords))

for name, value in vars(mx).copy().items():
    if callable(value) and not isinstance(value, type) and name[0] != "_" and name not in SETTINGS:
        setattr(mx, name, watch(name, value))
mx.compile = watch_product("a compiled function", mx.compile)
mx.fast.metal_kernel = watch_product("a kernel", mx.fast.metal_kernel)

from mlxlearn import cluster, decomposition, linear_model, neighbors, svm
from mlxlearn._common.config import tuning_context

X = np.random.default_rng(0).normal(size=(3000, 12)).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 1)
MODELS = [
    neighbors.KNeighborsClassifier(), neighbors.KNeighborsClassifier(weights="distance"),
    neighbors.KNeighborsRegressor(20), neighbors.NearestNeighbors(), neighbors.RadiusNeighborsClassifier(3.0),
    linear_model.LogisticRegression(), linear_model.LinearRegression(), linear_model.Ridge(),
    linear_model.Ridge(1e-3, solver="cholesky"), linear_model.Lasso(0.01), svm.SVC(),
    decomposition.PCA(3), decomposition.PCA(3, svd_solver="randomized"),
    cluster.KMeans(5, n_init=1), cluster.EMeans(50), cluster.OMeans(50),
]
for backend in ("mlx", "cpu"):
    with tuning_context(force_backend=backend):
        for model in MODELS:
            model.fit(X, y)
            for fitted in (model, pickle.loads(pickle.dumps(model))):
                for method in ("predict", "predict_proba", "decision_function", "transform", "score_samples"):
                    if hasattr(fitted, method):
                        getattr(fitted, method)(X[:500])
                if isinstance(fitted, neighbors.NearestNeighbors):
                    fitted.kneighbors(X[:500])
                    fitted.radius_neighbors(X[:500], 1.0)
assert len(set(calls)) > 25, sorted(set(calls))
print("\n".join(sorted(outside)))
"""


def test_estimators_use_mlx_only_inside_a_scope(users_default):
    """Work outside a scope lands on whichever device another thread has just chosen.

    A NumPy operand is borrowed until the GPU is done. Python before 3.14 crashes if that
    happens while the process ends.
    """
    if users_default == mx.cpu:
        pytest.skip("runs once, in a process of its own")
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", OUTSIDE], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert not result.stdout.strip()
