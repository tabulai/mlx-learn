"""Deterministic checks for the intermediate tree routing policy."""

import numpy as np
import pytest

from mlxlearn.tree import _fit_policy as policy


def test_host_activity_excludes_own_workers_and_expires(monkeypatch):
    wall = 0
    cpu = 0
    ticks = (0xfffffff0, 0xfffffff0)
    monkeypatch.setattr(policy, "host_cpu_ticks", lambda: ticks)
    monkeypatch.setattr(policy, "monotonic_ns", lambda: wall)
    monkeypatch.setattr(policy, "process_time_ns", lambda: cpu)
    host = policy.HostActivity()
    host.cpus = 4
    assert host.sample() == (None, None, False)
    # All four cores busy, but three cores of work came from this process.
    wall, cpu, ticks = 20_000_000, 60_000_000, (24, 0xfffffff0)
    assert host.sample() == (1., 0.25, False)
    wall, ticks = 40_000_000, (64, 0xfffffff0)
    assert host.sample() == (1., 1., True)
    # A brief gap below the entry threshold stays in the heavy regime.
    wall, ticks = 60_000_000, (88, 0)
    assert host.sample() == (0.6, 0.6, True)
    wall, ticks = 80_000_000, (88, 40)
    assert host.sample() == (0., 0., False)
    wall += 3_000_000_000
    assert host.sample() == (None, None, False)
    ticks = None
    assert host.sample() == (None, None, False)


@pytest.mark.parametrize("prefer_gpu", [True, False])
def test_measured_timings_can_reverse_either_load_prior(prefer_gpu):
    h = policy.FitHistory()
    assert h.choose(ready=False, prefer_gpu=prefer_gpu) == (False, "preparing-metal")
    choices = []
    for _ in range(55):
        use_gpu, reason = h.choose(ready=True, prefer_gpu=prefer_gpu)
        choices.append((use_gpu, reason))
        h.record(use_gpu, 100 if use_gpu == prefer_gpu else 75)
    assert choices[0][0] == prefer_gpu
    assert "timing-probe" in {r for _, r in choices}
    assert choices[-1] == (not prefer_gpu, "measured-crossover")
    # The occasional new measurement can detect changes within one load band.
    assert (prefer_gpu, "timing-probe") in choices[8:]


def test_history_follows_dataset_and_load_across_estimators(monkeypatch):
    heavy = False
    monkeypatch.setattr(policy.HostActivity, "sample", lambda self: (0.9, 0.8, heavy))
    X = np.arange(128, dtype=np.float32).reshape(16, 8)
    y = np.arange(len(X), dtype=np.int32) % 2

    def route(features):
        return policy.intermediate_choice((features, y, 2, 8, 2, 1, 42, 0.), 6_400_000, True)

    light, gpu, _, _ = route(X)
    assert gpu
    heavy = True
    loaded, gpu, _, detail = route(X)
    assert loaded is not light and not gpu
    assert detail["host_load"] == "heavy"
    heavy = False
    assert route(X.copy())[0] is light
    assert route(X + 1)[0] is not light


def test_switching_cost_does_not_choose_the_steady_backend():
    h = policy.FitHistory()
    last = None
    for _ in range(14):
        gpu, reason = h.choose(True, prefer_gpu=False)
        elapsed = (2_000 if gpu else 200) if last != gpu else (70 if gpu else 100)
        h.record(gpu, elapsed)
        last = gpu
    assert (gpu, reason) == (True, "measured-crossover")
    assert max(h.times[True]) == 70


def test_fit_history_probe_backoff_and_flip_reset(monkeypatch):
    def probe_windows(cpu_ms, gpu_ms, count):
        h = policy.FitHistory()
        windows = []
        steady = 0
        while len(windows) < count:
            use_gpu, reason = h.choose(True, prefer_gpu=True)
            if reason == "measured-crossover":
                steady += 1
            elif reason == "timing-probe" and steady > 0:
                windows.append(steady + 1)
                steady = 0
            h.record(use_gpu, gpu_ms if use_gpu else cpu_ms)
        return windows

    assert probe_windows(110, 100, 6) == [16, 32, 64, 128, 144, 144]
    assert probe_windows(150, 100, 4) == [36, 72, 144, 144]

    # Winner flip after a re-probe resets backoff to the base interval.
    h = policy.FitHistory()
    cpu_ms, gpu_ms = 150, 100
    windows, steady = [], 0
    while len(windows) < 4:
        use_gpu, reason = h.choose(True, prefer_gpu=True)
        if reason == "measured-crossover":
            steady += 1
        elif reason == "timing-probe" and steady > 0:
            windows.append(steady + 1)
            steady = 0
            if len(windows) == 2:
                cpu_ms, gpu_ms = 60, 150
        h.record(use_gpu, gpu_ms if use_gpu else cpu_ms)
    assert windows == [36, 72, 36, 72]

    # Mid-window winner flip switches immediately and resets confirmations/steady_fits.
    while h.steady_fits < 50:
        use_gpu, _ = h.choose(True, prefer_gpu=True)
        h.record(use_gpu, 150 if use_gpu else 60)
    for _ in range(3):
        use_gpu, _ = h.choose(True, prefer_gpu=True)
        h.record(use_gpu, 200)
    assert h.choose(True, prefer_gpu=True) == (True, "measured-crossover")
    assert h.confirmations == 0 and h.steady_fits == 1

    # 30s idle expiration clears backoff state.
    wall = 1_000_000_000
    monkeypatch.setattr(policy, "monotonic_ns", lambda: wall)
    h = policy.FitHistory()
    for _ in range(60):
        use_gpu, _ = h.choose(True, prefer_gpu=True)
        h.record(use_gpu, 100 if use_gpu else 150)
    assert h.confirmations == 1
    wall += 31_000_000_000
    assert h.choose(True, prefer_gpu=True) == (True, "warm-crossover")
    assert h.confirmations == 0 and h.last_winner is None and h.steady_fits == 0
