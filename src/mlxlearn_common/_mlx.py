"""What threads and forked processes may expect of MLX.

MLX operations without an explicit stream run on the default device, which is one
setting for the whole process. ``mx.stream`` restores whatever it found, so two
threads with overlapping scopes can run each other's work on the wrong device and
leave the default changed for good. :class:`default_device` replaces it here.
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import threading
import weakref
from functools import lru_cache

__all__ = ["FORKED", "default_device", "dispatch_lost", "mlx_release"]

FORKED = ("This process was forked from one that had already used MLX, Metal or a threaded "
          "numerical library, and macOS cannot run them after a fork. Use multiprocessing's "
          "'spawn' start method for this operation.")

try:
    _is_fork_of_dispatch_user = ctypes.CDLL(None)._dispatch_is_fork_of_multithreaded_parent
    _is_fork_of_dispatch_user.restype = ctypes.c_bool
except (OSError, AttributeError, TypeError):  # not macOS
    _is_fork_of_dispatch_user = None

_lost = False


def _inspect_process():
    global _lost
    _lost = _is_fork_of_dispatch_user is not None and _is_fork_of_dispatch_user()


_inspect_process()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_inspect_process)


def dispatch_lost() -> bool:
    """Whether this process was forked from one that had used Grand Central Dispatch.

    Importing ``mlx.core`` or one large NumPy matrix product in the parent is enough.
    libdispatch does not work in such a child, so anything parallel in Accelerate, Metal
    or this library crashes there, and memory that MLX allocated in the parent cannot be
    read. A fork of a process that never used it is not affected.
    """
    return _lost


def mlx_release() -> tuple[float, ...]:
    """The MLX release as a tuple. Versions of another form count as the newest."""
    import mlx.core as mx

    return _parsed(str(getattr(mx, "__version__", "")))


@lru_cache(maxsize=1)
def _parsed(version):
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    return (math.inf,) if match is None else tuple(map(int, match.groups()))


_lock = threading.RLock()
_changed = threading.Condition(_lock)
_open = {}  # thread -> weak reference to its outermost scope
_kind = None  # the device of all open scopes
_waiting = {"cpu": 0, "gpu": 0}
_previous = None  # the default to restore, until the last open scope has done so
_turn, _admitted = None, 0  # the device whose queue goes next, and its length


class default_device:
    """Context manager that makes ``kind``, "gpu" or "cpu", MLX's default device.

    Scopes for the same device overlap, scopes for different devices take turns, and
    the last one to end restores the default that the first one found. MLX before 0.32
    aborts, or frees kernels that are still running, when several threads use the GPU;
    there, GPU scopes take turns as well.

    Scopes can be nested. A lock that is taken inside a scope must not be held by a
    thread that enters its outermost one.
    """

    __slots__ = ("__weakref__", "_inner", "_outer", "_thread", "kind")

    def __init__(self, kind):
        self.kind = kind
        self._inner = None
        self._outer = None
        self._thread = None  # set while this is the outermost scope of a thread

    def __enter__(self):
        if _lost:
            raise RuntimeError(FORKED)
        thread = threading.get_ident()
        outer = _open.get(thread)
        # A scope that Ctrl-C left open must not be dropped, which ends it, before this one.
        outer = self._outer = outer and outer()
        if outer is None:
            self._thread = thread
            try:
                _begin(self)
            except BaseException:
                _abandon(self)
                raise
        elif outer.kind != self.kind:  # not used by this library: switch for the length of the block
            import mlx.core as mx

            self._inner = mx.stream(mx.gpu if self.kind == "gpu" else mx.cpu)
            self._inner.__enter__()
        return self.kind

    def __exit__(self, *error):
        self._outer = None
        if self._thread is not None:
            try:
                _end(self)
            except BaseException:
                _abandon(self)
                raise
        elif self._inner is not None:
            self._inner.__exit__(None, None, None)


class _Entry(weakref.ref):
    """A thread's outermost scope. Its callback ends a scope that is dropped while open.

    Ctrl-C between ``__enter__`` and the block skips ``__exit__``, and other threads would
    wait for the scope forever. A ``__del__`` would run for every scope, also for those that
    ended as they should, and Python drops an interrupt that arrives while it runs.
    """

    __slots__ = ("_thread", "kind")


# Ctrl-C can raise KeyboardInterrupt after any call below, even one that just took the
# lock. `_end` therefore also completes what an interrupted `_begin` or `_end` left.


def _abandon(scope):
    while _lock._is_owned():
        _lock.release()
    _end(scope)


def _dropped(entry):
    try:
        _end(entry)
    except BaseException:
        _abandon(entry)
        raise


def _begin(scope):
    global _kind, _previous, _admitted
    import mlx.core as mx

    kind = scope.kind
    with _lock:
        _open.pop(scope._thread, None)  # left over if an interrupt hit ``_dropped``
        if _open or _waiting["cpu"] or _waiting["gpu"]:
            _wait_for_turn(kind)
        else:
            _admitted = 0
        if not _open:
            target, current = mx.gpu if kind == "gpu" else mx.cpu, mx.default_device()
            if current != target:
                if _previous is None:
                    _previous = current
                mx.set_default_device(target)
            _kind = kind
        entry = _Entry(scope, _dropped)
        entry._thread, entry.kind = scope._thread, kind
        _open[scope._thread] = entry


def _wait_for_turn(kind):
    global _admitted
    other = "cpu" if kind == "gpu" else "gpu"
    overlap = kind == "cpu" or mlx_release() >= (0, 32)
    _waiting[kind] += 1
    try:
        while not (overlap and _kind == kind and (_admitted or not _waiting[other]) if _open
                   else _turn != other or not _waiting[other]):
            _changed.wait(1.0)  # the time limit only matters if an interrupt lost a notification
    except BaseException:  # an interrupted wait gives up its turn
        _changed.notify_all()
        raise
    finally:
        _waiting[kind] -= 1
    if _admitted:
        _admitted -= 1


def _end(scope):
    global _previous, _turn, _admitted
    with _lock:
        _open.pop(scope._thread, None)
        scope._thread = None
        if _open:
            return
        if _previous is not None:
            import mlx.core as mx

            mx.set_default_device(_previous)
            _previous = None
        if _waiting["cpu"] or _waiting["gpu"]:
            other = "cpu" if scope.kind == "gpu" else "gpu"
            if not (_admitted and _waiting[scope.kind]):
                _turn, _admitted = other, _waiting[other]
            _changed.notify_all()
