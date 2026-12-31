"""Process-local feedback for continuous fits near the CPU/Metal crossover."""

import os
from collections import deque
from functools import lru_cache
from statistics import median
from threading import RLock
from time import monotonic_ns, process_time_ns

from ._structure import host_cpu_ticks


class HostActivity:
    def __init__(self):
        self.lock = RLock()
        self.previous = None
        self.busy = None
        self.external = None
        self.heavy = False
        self.cpus = os.cpu_count() or 1

    def sample(self):
        if host_cpu_ticks is None:
            return None, None, False
        with self.lock:
            ticks = host_cpu_ticks()
            if ticks is None:
                self.previous = None
                self.busy = self.external = None
                self.heavy = False
                return None, None, False
            now, cpu = monotonic_ns(), process_time_ns()
            previous = self.previous
            if previous is None or now - previous[0] > 2_000_000_000:
                self.previous = now, cpu, ticks
                self.busy = self.external = None
                self.heavy = False
            elif now - previous[0] >= 12_000_000:
                old_time, old_cpu, (old_busy, old_idle) = previous
                busy = (ticks[0] - old_busy) & 0xffffffff
                idle = (ticks[1] - old_idle) & 0xffffffff
                if busy + idle:
                    self.previous = now, cpu, ticks
                    self.busy = busy / (busy + idle)
                    own = (cpu - old_cpu) / ((now - old_time) * self.cpus)
                    self.external = max(0., self.busy - own)
                    self.heavy = self.external >= (0.55 if self.heavy else 0.70)
            return self.busy, self.external, self.heavy


class FitHistory:
    def __init__(self):
        self.lock = RLock()
        self.times = {False: deque(maxlen=5), True: deque(maxlen=5)}
        self.last_gpu = None
        self.steady_fits = 0
        self.last_winner = None
        self.confirmations = 0
        self.last_used = 0

    def choose(self, ready, prefer_gpu):
        with self.lock:
            now = monotonic_ns()
            if now - self.last_used > 30_000_000_000:
                for times in self.times.values():
                    times.clear()
                self.last_gpu = None
                self.steady_fits = 0
                self.last_winner = None
                self.confirmations = 0
            self.last_used = now
            if not ready:
                return False, "preparing-metal"
            # Get a robust timing for both backends from separate, useful fits.
            # A warmed process with no history starts with the load-based prior.
            if len(self.times[prefer_gpu]) < 3:
                return prefer_gpu, "warm-crossover" if prefer_gpu else "host-load"
            if len(self.times[not prefer_gpu]) < 3:
                return not prefer_gpu, "timing-probe"
            cpu, gpu = median(self.times[False]), median(self.times[True])
            # A small deadband avoids chasing timer noise near a tie.
            margin = abs(cpu - gpu) / max(1, min(cpu, gpu))
            use_gpu = prefer_gpu if margin <= 0.03 else gpu < cpu
            if self.last_winner is None:
                self.last_winner = use_gpu
            elif use_gpu != self.last_winner:
                self.last_winner = use_gpu
                self.confirmations = 0
                self.steady_fits = 0
            elif self.steady_fits == 0:
                self.confirmations = min(self.confirmations + 1, 4)
            self.steady_fits += 1
            base = 16 if margin <= 0.15 else 36
            interval = min(144, base << self.confirmations)
            if self.steady_fits >= interval:
                # Refresh the alternative in a consecutive block. An isolated
                # dispatch measures switching costs instead of sustained speed.
                self.times[not use_gpu].clear()
                self.steady_fits = 0
                return not use_gpu, "timing-probe"
            return use_gpu, "measured-crossover"

    def record(self, gpu, elapsed):
        with self.lock:
            # The first call after switching can initialize a GPU pipeline
            # or wake CPU workers. Both trees are useful; compare steady fits.
            if self.last_gpu == gpu:
                self.times[gpu].append(elapsed)
            self.last_gpu = gpu


# Include the PID so a child cannot inherit an in-use lock or timing evidence.
@lru_cache(maxsize=1)
def _host(pid):
    return HostActivity()


@lru_cache(maxsize=64)
def _history(pid, workload, heavy):
    return FitHistory()


def intermediate_choice(args, work, ready):
    X, y, classes, depth, min_split, min_leaf, _, min_gain = args
    rows, cols = X.shape
    # Same-sized datasets can have very different tree growth. Keep a short
    # fingerprint, so copies of one dataset share history without retaining X/y.
    step = max(1, rows // 8)
    fingerprint = hash((X[::step, ::max(1, cols // 4)][:8, :4].tobytes(), y[::step][:8].tobytes()))
    workload = (rows, cols, classes, depth, min_split, min_leaf, min_gain, work, fingerprint)
    pid = os.getpid()
    busy, external, heavy = _host(pid).sample()
    history = _history(pid, workload, heavy)
    # At the lower edge of the warm crossover, contention can erase Metal's
    # advantage. Larger intermediate trees generally benefit from Metal.
    gpu, reason = history.choose(ready, prefer_gpu=not heavy or work >= 12_000_000)
    detail = {"host_busy_fraction": busy, "other_cpu_fraction": external,
              "host_load": "unknown" if busy is None else ("heavy" if heavy else "light")}
    return history, gpu, reason, detail
