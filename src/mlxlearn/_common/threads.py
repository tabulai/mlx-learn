"""How many threads host kernels may use, helper threads, and what a forked child may still run."""

from __future__ import annotations

import _thread
import ctypes
import functools
import os
import threading
from queue import Empty, SimpleQueue

from mlxlearn_common._mlx import FORKED, dispatch_lost

from ..exceptions import DeviceError
from .config import get_tuning

__all__ = [
    "check_process",
    "dispatch_lost",
    "host_threads",
    "in_background",
    "parallel_map",
    "performance_cores",
    "radius_threads",
    "serialize_blas_after_fork",
]

_ACCELERATE = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
_local = threading.local()


def serialize_blas_after_fork() -> None:
    """Keep Accelerate on the calling thread where its thread pool was lost.

    In a process forked from one that had used it, larger matrix products and
    factorizations crash otherwise. macOS offers the switch since version 15.
    """
    if dispatch_lost() and not getattr(_local, "serial", False):
        _local.serial = True
        try:
            ctypes.CDLL(_ACCELERATE).BLASSetThreading(1)
        except (OSError, AttributeError):  # an earlier macOS
            pass


def check_process(estimator: str) -> None:
    """Raise where the inherited numerical runtime would crash the process."""
    if dispatch_lost():
        raise DeviceError(f"{estimator}: {FORKED}")


def _sysctl(name: str) -> str | None:
    try:
        libc = ctypes.CDLL(None)
        size = ctypes.c_size_t(0)
        if libc.sysctlbyname(name.encode(), None, ctypes.byref(size), None, 0) != 0 or not size.value:
            return None
        buf = ctypes.create_string_buffer(size.value)
        if libc.sysctlbyname(name.encode(), buf, ctypes.byref(size), None, 0) != 0:
            return None
    except (OSError, AttributeError, ValueError, TypeError):  # not macOS, or no such key
        return None
    raw = buf.raw[: size.value]
    if name.endswith(".name"):
        return raw.rstrip(b"\0").decode(errors="ignore")
    return str(int.from_bytes(raw, "little"))


@functools.lru_cache(maxsize=1)
def performance_cores() -> int:
    """At most 32 cores that are not efficiency cores, else ``os.cpu_count()``."""
    total = 0
    for level in range(4):
        count = _sysctl(f"hw.perflevel{level}.physicalcpu")
        if count is None:
            break
        name = (_sysctl(f"hw.perflevel{level}.name") or "").lower()
        if level > 0 and "efficiency" in name:
            continue
        total += int(count)
    return max(1, min(32, total or (os.cpu_count() or 1)))


def host_threads() -> int:
    """Performance cores, capped by ``OMP_NUM_THREADS``/``VECLIB_MAXIMUM_THREADS`` when set.

    joblib's loky workers set ``OMP_NUM_THREADS`` to their share of the
    machine, so nested parallelism (e.g. cross-validation with ``n_jobs``) does
    not oversubscribe the cores.
    """
    if dispatch_lost():
        return 1
    budget = performance_cores()
    for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        raw = os.environ.get(key, "")
        try:
            cap = int(raw.split(",")[0]) if raw else 0
        except ValueError:
            cap = 0
        if cap > 0:
            budget = min(budget, cap)
    return budget


def radius_threads(n_jobs: int | None = None) -> int:
    """Worker threads for the host radius engines.

    ``Tuning.radius_threads`` when positive, else ``n_jobs`` with joblib's
    semantics (``None`` and ``-1`` mean all cores, ``-2`` all but one, ...).
    Workers pull tasks from a shared counter, so P and E cores stay balanced.
    """
    if dispatch_lost():
        return 1
    configured = get_tuning().radius_threads
    if configured > 0:
        return int(configured)
    cores = os.cpu_count() or 1
    if n_jobs is None or n_jobs == 0:
        return cores
    return max(1, cores + 1 + int(n_jobs)) if n_jobs < 0 else int(n_jobs)


# ---------------------------------------------------------------------------- helper threads
#
# ``concurrent.futures`` takes a lock of the whole process for every job. On Python 3.14 an
# interrupt can leave it locked, and then every later pool hangs. The queues below are atomic.


class _Helpers:
    """Threads that run jobs for any caller and wait for more of them between calls."""

    def __init__(self):
        self.jobs, self.idle, self.started = SimpleQueue(), SimpleQueue(), []

    def assist(self, job, count: int) -> None:
        """Let up to ``count`` helpers call ``job``, which must be harmless when it comes late."""
        for _ in range(count):
            try:
                self.idle.get_nowait()
            except Empty:
                if len(self.started) < max(4, performance_cores()):
                    try:
                        _thread.start_new_thread(self._serve, ())  # arguments would live as long as it
                    except RuntimeError:  # no more threads, or the interpreter is exiting
                        return
                    self.started.append(True)
            self.jobs.put(job)

    def _serve(self):
        job = self.jobs.get()
        while True:
            job()
            del job  # and with it the caller's arrays
            try:
                job = self.jobs.get_nowait()
            except Empty:
                self.idle.put(True)
                job = self.jobs.get()


_helpers = _Helpers()


def _forget_helpers() -> None:
    global _helpers
    _helpers = _Helpers()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_helpers)


def parallel_map(function, count: int, threads: int, *, stop=None) -> list:
    """``[function(k) for k in range(count)]`` on up to ``threads`` threads, this one included.

    An error or interrupt is raised at once. ``stop()`` then tells calls that still run that
    nobody waits for them.
    """
    if threads <= 1 or count <= 1:
        return [function(k) for k in range(count)]
    results, unfinished, failed = [None] * count, list(range(count)), []
    items, done = iter(range(count)), SimpleQueue()

    def work():
        for k in items:
            if failed:
                return
            try:
                results[k] = function(k)
            except BaseException as error:
                if not failed:
                    failed.append(error)
                done.put(True)
                return
            if unfinished.pop() == 0:
                done.put(True)

    try:
        _helpers.assist(work, min(threads, count) - 1)
        work()
        done.get()
        if failed:
            raise failed[0]
        return results
    except BaseException:
        failed[:] = [True]  # ends the helpers; the error itself would keep this frame, and the caller's arrays, alive
        if stop is not None:
            stop()
        raise


def in_background(function, *args):
    """Begin ``function(*args)`` on a helper; the returned function waits for its value.

    If no helper has begun by then, the waiting thread does the work itself.
    """
    ticket, answers = iter((True,)), SimpleQueue()

    def work():
        for _ in ticket:
            try:
                answers.put((function(*args), None))
            except BaseException as error:
                answers.put((None, error))

    def result():
        work()
        value, error = answers.get()
        try:
            if error is not None:
                raise error
            return value
        finally:
            del error  # its traceback refers to this frame

    _helpers.assist(work, 1)
    return result
