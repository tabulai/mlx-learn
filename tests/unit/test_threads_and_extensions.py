"""What host kernels may assume about the process, and how optional extensions load."""

from __future__ import annotations

import contextlib
import gc
import importlib
import os
import signal
import sys
import sysconfig
import threading
import time
import types
import weakref
from pathlib import Path

import numpy as np
import pytest

import mlxlearn
from mlxlearn._common import threads
from mlxlearn._common.native import load_extension


def test_a_poisoned_child_is_refused_with_advice(monkeypatch):
    threads.check_process("Ridge")  # nothing to report in this process
    monkeypatch.setattr(threads, "dispatch_lost", lambda: True)
    with pytest.raises(RuntimeError, match="Ridge: This process was forked.*'spawn'"):
        threads.check_process("Ridge")


@pytest.mark.parametrize("value, expected", [("", 12), ("3", 3), ("3,1", 3), ("99", 12), ("0", 12), ("many", 12)])
@pytest.mark.parametrize("variable", ["OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"])
def test_thread_budget_respects_the_environment(monkeypatch, variable, value, expected):
    for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(threads, "performance_cores", lambda: 12)
    monkeypatch.setenv(variable, value)
    assert threads.host_threads() == expected


@pytest.fixture
def fresh_helpers(monkeypatch):
    monkeypatch.setattr(threads, "_helpers", threads._Helpers())
    return threads._helpers


@pytest.mark.parametrize("budget", [1, 2, 5, 64])
@pytest.mark.parametrize("count", [0, 1, 2, 3, 40])
def test_parallel_map_runs_every_item_once_and_in_order(fresh_helpers, budget, count):
    calls = []
    for _ in range(20):
        assert threads.parallel_map(lambda k: calls.append(k) or k * k, count, budget) == [k * k for k in range(count)]
    assert sorted(calls) == sorted(list(range(count)) * 20)
    assert len(fresh_helpers.started) <= max(4, threads.performance_cores())
    assert (budget > 1 and count > 1) or not fresh_helpers.started


def test_parallel_map_uses_several_threads(fresh_helpers):
    barrier = threading.Barrier(3, timeout=20)
    for _ in range(3):
        names = threads.parallel_map(lambda k: barrier.wait() * 0 + threading.get_ident(), 3, 3)
        assert len(set(names)) == 3 and threading.get_ident() in names


def test_parallel_map_can_be_nested_and_shared_between_threads(fresh_helpers):
    def outer(k):
        return sum(threads.parallel_map(lambda j: j * k, 30, 8))

    results = []
    users = [threading.Thread(target=lambda: results.append(threads.parallel_map(outer, 30, 8))) for _ in range(6)]
    for user in users:
        user.start()
    for user in users:
        user.join(60)
    assert results == [[435 * k for k in range(30)]] * 6


@pytest.mark.parametrize("failing", ["caller", "helper"])
def test_parallel_map_raises_an_error_at_once_and_stops_the_others(fresh_helpers, failing):
    caller, stopped, begun = threading.get_ident(), threading.Event(), threading.Barrier(2, timeout=20)
    calls = []

    def function(k):
        calls.append(k)
        if len(calls) <= 2:
            begun.wait()
        if (threading.get_ident() == caller) == (failing == "caller"):
            raise ZeroDivisionError(k)
        if failing == "caller":
            assert stopped.wait(20)  # a long calculation, ended by ``stop``

    with pytest.raises(ZeroDivisionError):
        threads.parallel_map(function, 1000, 2, stop=stopped.set)
    assert stopped.is_set() and len(calls) < 1000


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs interval timers")
def test_an_interrupt_ends_the_wait_for_helpers(fresh_helpers):
    caller, taken, stopped = threading.get_ident(), threading.Event(), threading.Event()

    def function(k):
        if threading.get_ident() == caller:
            assert taken.wait(60)  # until a helper has the other item
        else:
            taken.set()
            signal.setitimer(signal.ITIMER_REAL, 0.1)
            stopped.wait(60)
        return k

    previous = signal.signal(signal.SIGALRM, signal.default_int_handler)
    try:
        start = time.perf_counter()
        with pytest.raises(KeyboardInterrupt):
            threads.parallel_map(function, 2, 2, stop=stopped.set)
        assert time.perf_counter() - start < 30 and stopped.is_set()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert threads.parallel_map(lambda k: k, 5, 4) == [0, 1, 2, 3, 4]


def test_work_is_done_without_helpers_when_no_thread_can_start(fresh_helpers, monkeypatch):
    def refuse(*_):
        raise RuntimeError("can't create new thread at interpreter shutdown")

    monkeypatch.setattr(threads._thread, "start_new_thread", refuse)
    assert threads.parallel_map(lambda k: k * k, 5, 4) == [0, 1, 4, 9, 16]
    assert threads.in_background(pow, 2, 5)() == 32
    assert fresh_helpers.jobs.empty()


def test_background_work_returns_its_value_or_error(fresh_helpers):
    assert [threads.in_background(pow, 2, k)() for k in range(50)] == [2**k for k in range(50)]
    waiting = threads.in_background(int, "none")
    with pytest.raises(ValueError, match="invalid literal"):
        waiting()


def test_helpers_keep_no_reference_to_finished_work(fresh_helpers):
    data = np.ones(10)
    gone = weakref.ref(data)
    threads.parallel_map(lambda k, data=data: data[k], 10, 4)
    threads.in_background(data.sum)()
    del data
    deadline = time.monotonic() + 10
    while gone() is not None and time.monotonic() < deadline:
        time.sleep(0.01)
        gc.collect()
    assert gone() is None


@pytest.mark.parametrize("failing", ["caller", "helper", "background"])
def test_failed_work_releases_its_data(fresh_helpers, failing):
    """The traceback of an error refers to the arrays of a fit. Nothing that it refers to may refer to it."""
    caller, both = threading.get_ident(), threading.Barrier(2, timeout=20)

    def fit():
        data = np.zeros(1000)
        fit.data = weakref.ref(data)

        def function(k):
            both.wait()
            if (threading.get_ident() == caller) == (failing == "caller"):
                raise ZeroDivisionError(data.sum())

        def fail():
            raise ZeroDivisionError(data.sum())

        threads.in_background(fail)() if failing == "background" else threads.parallel_map(function, 2, 2)

    gc.collect()
    gc.disable()
    try:
        with contextlib.suppress(ZeroDivisionError):
            fit()
        for _ in range(500):  # until the helper has dropped its job
            if fit.data() is None:
                break
            time.sleep(0.01)
        assert fit.data() is None
    finally:
        gc.enable()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_child_starts_its_own_helpers():
    barrier = threading.Barrier(2, timeout=20)
    threads.parallel_map(lambda k: barrier.wait(), 2, 2)  # a helper now waits in this process
    pid = os.fork()
    if pid == 0:
        try:
            signal.alarm(20)
            barrier = threading.Barrier(2, timeout=10)
            threads.parallel_map(lambda k: barrier.wait(), 2, 2)
            os._exit(0)
        except BaseException:
            os._exit(1)
    assert os.waitpid(pid, 0)[1] == 0


def _install(monkeypatch, **attributes):
    module = types.ModuleType("mlxlearn_test_extension")
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def test_every_extension_carries_the_version_that_python_expects():
    """A module that is built but refused would leave its family on slower code."""
    source = Path(mlxlearn.__file__).parent
    built = sorted(p for p in source.rglob("*.so") if p.name.split(".")[1] in ("abi3", sysconfig.get_config_var("SOABI")))
    if not built:
        pytest.skip("the extensions were not built")
    for path in built:
        name = ".".join(("mlxlearn", *path.relative_to(source).parent.parts, path.name.split(".")[0]))
        assert importlib.import_module(name).INTERFACE == 2, name


def test_an_extension_of_the_expected_interface_is_used(monkeypatch):
    module = _install(monkeypatch, INTERFACE=3)
    assert load_extension(module.__name__, 3) is module


@pytest.mark.parametrize("attributes", [{}, {"INTERFACE": 2}])
def test_an_extension_from_other_sources_counts_as_missing(monkeypatch, attributes):
    module = _install(monkeypatch, **attributes)
    with pytest.warns(RuntimeWarning, match="built from a different version of mlx-learn"):
        assert load_extension(module.__name__, 3) is None


def test_only_a_missing_extension_is_optional(monkeypatch, tmp_path):
    assert load_extension("mlxlearn_no_such_extension", 1) is None
    # One that exists but cannot be loaded is a broken installation.
    (tmp_path / "mlxlearn_broken_extension.py").write_text("import mlxlearn_no_such_dependency")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(ModuleNotFoundError, match="mlxlearn_no_such_dependency"):
        load_extension("mlxlearn_broken_extension", 1)
