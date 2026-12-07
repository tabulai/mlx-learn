"""Benchmark continuous-tree routing at two controlled levels of CPU contention.

    python -m benchmarks.decision_tree_host_load --output results.json

The light condition adds no load. Heavy adds a scalar integer thread per logical
CPU with the same implementation as the standalone calibration. Fresh Python interpreters time cold and back-to-back
public fits. Every automatic fit uses natural pipeline and policy state. Host
activity is observed independently before and during each benchmark worker.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, perf_counter_ns, sleep

from benchmarks.decision_tree_startup import (
    HERE,
    candidate_hashes,
    fingerprints,
    prepare_data,
    sha,
    write_json,
)

CASES = ("medium", "binary")
VARIANTS = ("auto", "cpu", "gpu", "sklearn")
LOADS = ("light", "heavy")
PRIOR = HERE / "results/decision-tree-startup-intermediate-m5-ultra-2026-12-02.json"


def host_sample():
    # Sample only in the controller, never in the fresh estimator process.
    from mlxlearn._kernels._tree_cpu_native import host_cpu_ticks

    counts = host_cpu_ticks()
    if counts is None:
        raise RuntimeError("Darwin per-CPU tick counters unavailable")
    return {"utc": datetime.now(timezone.utc).isoformat(), "busy_idle_ticks": counts}


def busy_fraction(start, end):
    busy, idle = ((b - a) % 2**32 for a, b in zip(
        start["busy_idle_ticks"], end["busy_idle_ticks"], strict=True))
    return busy / (busy + idle) if busy + idle else None


def admit_load(mode, timeout):
    # Take two consecutive *untimed* windows with the target ambient pressure;
    # keep every subsequent timed fit, including any later load drift.
    entered = monotonic()
    consecutive = []
    windows = 0
    while monotonic() - entered < timeout:
        start = host_sample()
        sleep(0.25)
        end = host_sample()
        busy = busy_fraction(start, end)
        windows += 1
        if busy is None or (mode == "light" and busy > .35) or (mode == "heavy" and busy < .90):
            consecutive.clear()
            continue
        consecutive.append({"start": start, "end": end, "busy_fraction": busy})
        if len(consecutive) == 2:
            return {"windows": consecutive, "windows_observed": windows,
                    "wait_s": monotonic() - entered,
                    "busy_fraction": busy_fraction(consecutive[0]["start"], end)}
    raise TimeoutError(f"{mode} admission failed after {timeout:g}s; last ambient fraction {busy}")


def build_burner(directory):
    # Use a private integer working set per thread, without GPU or memory traffic
    # competing with the tree. Both calibration and evaluation use this loop.
    source = directory / "cpu_contention.c"
    source.write_text("""
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

static void *burn(void *seed) {
    volatile uint64_t value = (uintptr_t)seed + 1;
    for (;;) value = value * 6364136223846793005ULL + 1;
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const int workers = atoi(argv[1]);
    const pid_t parent = (pid_t)atoi(argv[2]);
    for (int i = 0; i < workers; ++i) {
        pthread_t thread;
        if (pthread_create(&thread, NULL, burn, (void *)(uintptr_t)i)) return 1;
    }
    while (getppid() == parent) sleep(1);
    return 0;
}
""")
    binary = directory / "cpu_contention"
    subprocess.run(["cc", "-O2", "-pthread", str(source), "-o", str(binary)], check=True)
    return binary


@contextmanager
def cpu_load(binary, count):
    child = subprocess.Popen([str(binary), str(count), str(os.getpid())]) if count else None
    try:
        sleep(1)
        if child and child.poll() is not None:
            raise RuntimeError("CPU contention generator exited before measurement")
        yield
        if child and child.poll() is not None:
            raise RuntimeError("CPU contention generator exited during measurement")
    finally:
        if child is not None:
            child.terminate()
            child.wait()


def order_for(round_index, seed):
    # Four successive rows balance every position and first-order carryover.
    rng = random.Random(seed + round_index // 4)
    base = list(VARIANTS)
    rng.shuffle(base)
    offsets = [0, 1, 3, 2]
    return [base[(x + round_index) % 4] for x in offsets]


def worker(variant, directory, fits):
    import numpy as np

    if variant == "sklearn":
        from sklearn.tree import DecisionTreeClassifier
    else:
        from mlxlearn import config_context, get_last_backend_event
        from mlxlearn.tree import DecisionTreeClassifier

    params = json.loads((directory / "case.json").read_text())["params"]
    X, y = (np.load(directory / (name + ".npy")) for name in ("train", "y"))
    if "mlx.core" in sys.modules or "mlxlearn._kernels._tree_fit_metal" in sys.modules:
        raise RuntimeError("Benchmark imported the GPU runtime before cold fit")
    models = []

    def fit():
        m = DecisionTreeClassifier(**params)
        with nullcontext() if variant == "sklearn" else config_context(device=variant):
            start = perf_counter_ns()
            m.fit(X, y)
            ms = (perf_counter_ns() - start) / 1e6
        if variant == "sklearn":
            route = {"backend": "sklearn", "solver": "best"}
        else:
            event = get_last_backend_event()
            route = {"backend": event.backend, "reason": event.reason, **event.extra}
            if event.operation != "fit" or m.execution_backend_ != event.backend:
                raise RuntimeError(f"Inconsistent fit diagnostic: {event}")
            if variant == "cpu" and route["solver"] != "presorted-native":
                raise RuntimeError(f"Forced fused CPU fit did not run: {route}")
            if variant == "gpu" and route["solver"] != "metal-split":
                raise RuntimeError(f"Forced GPU fit did not run: {route}")
        models.append(m)
        return {"ms": ms, "route": route}

    sequence = [fit() for _ in range(fits)]
    query = np.load(directory / "query.npy")
    truth = np.load(directory / "target.npy")
    signature = fingerprints(models[0], query)
    for model in models[1:]:
        if fingerprints(model, query) != signature:
            raise RuntimeError("Changed tree, leaves, probabilities or predictions across fits")
    return {"pid": os.getpid(), "natural": sequence,
            "fingerprints": signature,
            "heldout_correct": int(np.sum(models[0].predict(query) == truth))}


def describe(values):
    from numpy import percentile

    return {"median": statistics.median(values),
            "q25": float(percentile(values, 25)), "q75": float(percentile(values, 75))}


def summarize(samples):
    def phases(sample):
        fits = sample["natural"]
        return {"cold": fits[:1], "immediate_repeat": fits[1:2],
                "third": fits[2:3], "fourth": fits[3:4], "steady_last_six": fits[-6:]}

    groups = {}
    for variant, workers in samples.items():
        sig = workers[0]["fingerprints"]
        if any(w["fingerprints"] != sig for w in workers):
            raise RuntimeError(f"Fitted outputs changed between {variant} workers")
        if variant == "sklearn":
            if sig["labels"] != samples["cpu"][0]["fingerprints"]["labels"]:
                raise RuntimeError("sklearn disagrees on held-out predictions")
        elif sig != samples["cpu"][0]["fingerprints"]:
            raise RuntimeError("Trees or outputs differ between native backends")
        groups.setdefault("cumulative_first_eight", {})[variant] = describe([
            sum(x["ms"] for x in w["natural"][:8]) for w in workers])
        for label in phases(workers[0]):
            fits = [phases(w)[label] for w in workers]
            times = [statistics.median(x["ms"] for x in group) for group in fits]
            groups.setdefault(label, {})[variant] = {
                "ms": describe(times), "per_process_median_ms": times,
                "routes": dict(Counter(x["route"]["solver"] for group in fits for x in group)),
            }
    rows = [w for workers in samples.values() for w in workers]
    groups["ambient_cpu_busy_fraction"] = describe(
        [w["ambient"]["busy_fraction"] for w in rows if w["ambient"]["busy_fraction"] is not None])
    groups["during_worker_cpu_busy_fraction"] = describe(
        [w["host"]["busy_fraction"] for w in rows if w["host"]["busy_fraction"] is not None])
    return groups


def collect_round(args, report, cache, mode, r, other_pending, burner):
    samples = report["samples"][mode]
    block = None
    if mode == "heavy":
        block = len(report["heavy_baselines"])
        report["heavy_baselines"].append({"round": r, **admit_load("any", args.load_timeout)})
    with cpu_load(burner, args.heavy_workers if mode == "heavy" else 0):
        for name in CASES if r % 2 == 0 else reversed(CASES):
            order = order_for(r, 42 + CASES.index(name))
            for variant in order:
                if len(samples[name][variant]) > r:
                    continue
                # Collect other outstanding heavy work if a quiet window closes.
                flexible = mode == "light" and other_pending
                try:
                    ambient = admit_load(mode, 2. if flexible else args.load_timeout)
                except TimeoutError:
                    if flexible:
                        return
                    raise
                cmd = [sys.executable, "-m", __spec__.name, "--worker", variant,
                       "--case-dir", str(cache / name), "--native-fits", str(args.native_fits),
                       "--sklearn-fits", str(args.sklearn_fits)]
                start = host_sample()
                child = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
                end = host_sample()
                rec = json.loads(child.stdout)
                rec.update(round=r, ambient=ambient, driver_sha256=report["driver_sha256"],
                           heavy_block=block, host={"start": start, "end": end,
                           "busy_fraction": busy_fraction(start, end)})
                samples[name][variant].append(rec)
                report["actual_order"].append([r, mode, name, variant, rec["pid"]])
                if args.checkpoint:
                    scratch = args.checkpoint.with_suffix(".tmp")
                    write_json(scratch, report)
                    scratch.replace(args.checkpoint)
            latest = {v: round(statistics.median(
                x["ms"] for x in samples[name][v][r]["natural"][-6:]), 2) for v in order}
            print(f"Round {r+1}/{args.rounds} {mode} {name} steady ms {latest}", flush=True)


def run(args):
    from benchmarks._harness import environment

    cases = json.loads(PRIOR.read_text())["cases"]
    expected = {c["name"]: c for c in cases}
    with tempfile.TemporaryDirectory() as temp:
        cache = args.cache or Path(temp)
        burner = build_burner(Path(temp))
        data = {k: prepare_data(cache, k, 42, expected) for k in CASES}
        samples = {mode: {case: {v: [] for v in VARIANTS} for case in CASES} for mode in LOADS}
        report = {
            "environment": environment(), "rounds": args.rounds, "data": data,
            "native_fits_per_worker": args.native_fits, "sklearn_fits_per_worker": args.sklearn_fits,
            "heavy_compute_workers": args.heavy_workers, "seed": 42, "samples": samples,
            "source_sha256": candidate_hashes(), "driver_sha256": sha(Path(__file__)),
            "startup_driver_sha256": sha(HERE / "decision_tree_startup.py"),
            "contention_binary_sha256": sha(burner),
            "admission": {"windows": 2, "window_seconds": .25, "light_max_busy": .35,
                          "heavy_min_busy": .9, "timeout_seconds": args.load_timeout},
            "heavy_baselines": [], "actual_order": [],
            "worker_function_sha256": hashlib.sha256(inspect.getsource(worker).encode()).hexdigest(),
            "protocol": (
                "Independent process per backend, input, round and load. Estimator imported and inputs "
                "resident before cold fit. Each fit uses a fresh estimator. The first sequence is "
                "uninterrupted, without external GPU preparation or queries between fits. Steady is the "
                "last six consecutive fits, summarized with a median for each process. The timer covers public fit "
                "through the fitted model's return. Persistent OS and driver caches. CPU is the shipping "
                "forced presorted-native splitter. Light adds no load. Heavy workers continuously run "
                "a scalar integer recurrence in one pthread per logical processor. External Darwin per-CPU counters "
                "cover a worker-free interval and the "
                "whole worker. Before adding controlled heavy load, two ambient windows are recorded. Each worker "
                "requires two consecutive qualifying ambient samples before launch; all timed fits are "
                "retained. Backend positions follow a randomized Williams design per four rounds; "
                "dataset order alternates by round. Quiet windows are prioritized for light work. "
                "Saturated windows can launch an unfinished heavy block independently. Summary statistics "
                "weight workers equally."),
            "schedule": [[r, mode, name, order_for(r, 42 + CASES.index(name))]
                         for r in range(args.rounds)
                         for mode in (LOADS if r % 2 == 0 else LOADS[::-1])
                         for name in (CASES if r % 2 == 0 else CASES[::-1])], "start": host_sample(),
        }
        if args.checkpoint and args.checkpoint.exists():
            previous = json.loads(args.checkpoint.read_text())
            for key in ("rounds", "native_fits_per_worker", "sklearn_fits_per_worker", "data",
                        "seed", "heavy_compute_workers", "driver_sha256", "source_sha256", "admission",
                        "startup_driver_sha256", "schedule", "environment", "contention_binary_sha256",
                        "worker_function_sha256"):
                if previous[key] != report[key]:
                    raise ValueError(f"Checkpoint differs in {key}")
            report, samples = previous, previous["samples"]
        while True:
            pending = {mode: min(len(rows) for case in samples[mode].values() for rows in case.values())
                       for mode in LOADS}
            remaining = [mode for mode in LOADS if pending[mode] < args.rounds]
            if not remaining:
                break
            mode = remaining[0]
            if len(remaining) == 2:
                recent = admit_load("any", args.load_timeout)
                mode = "light" if all(w["busy_fraction"] <= .35 for w in recent["windows"]) else "heavy"
            collect_round(args, report, cache, mode, pending[mode], len(remaining) == 2, burner)
            if candidate_hashes() != report["source_sha256"]:
                raise RuntimeError("Candidate changed during timing")
        report["end"] = host_sample()
        pids = [w["pid"] for d in samples.values() for s in d.values() for ws in s.values() for w in ws]
        if len(set(pids)) != len(pids):
            raise RuntimeError("Timed workers did not have unique PIDs")
        report["summary"] = {mode: {name: summarize(samples[mode][name]) for name in CASES}
                             for mode in LOADS}
        for mode in LOADS:
            for name in CASES:
                for v in VARIANTS:
                    if samples[mode][name][v][0]["fingerprints"] != expected[name]["samples"][v][0]["fingerprints"]:
                        raise RuntimeError("Model or predictions changed from the startup benchmark")
        write_json(args.output, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--native-fits", type=int, default=24)
    p.add_argument("--sklearn-fits", type=int, default=8)
    p.add_argument("--heavy-workers", type=int, default=os.cpu_count())
    p.add_argument("--load-timeout", type=float, default=300.)
    p.add_argument("--checkpoint", type=Path, help="Optional resumable working JSON")
    p.add_argument("--cache", type=Path)
    p.add_argument("--output", type=Path, default=Path("decision-tree-host-load.json"))
    p.add_argument("--worker", choices=VARIANTS, help=argparse.SUPPRESS)
    p.add_argument("--case-dir", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.case_dir,
                                args.sklearn_fits if args.worker == "sklearn" else args.native_fits)))
    else:
        if args.rounds < 1 or min(args.native_fits, args.sklearn_fits) < 8 or args.heavy_workers < 1 or args.load_timeout < 1:
            p.error("Use at least eight consecutive fits and positive round/worker counts")
        run(args)


if __name__ == "__main__":
    main()
