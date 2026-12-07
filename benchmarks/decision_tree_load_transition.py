"""Exercise continuous-tree routing through light, heavy and recovered light load in one process.

    python -m benchmarks.decision_tree_load_transition --output results.json
"""

import argparse
import json
import os
import statistics
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks._harness import environment
from benchmarks.decision_tree_host_load import (
    CASES,
    PRIOR,
    admit_load,
    build_burner,
    busy_fraction,
    cpu_load,
    host_sample,
)
from benchmarks.decision_tree_startup import (
    HERE,
    candidate_hashes,
    fingerprints,
    prepare_data,
    sha,
    write_json,
)
from mlxlearn import config_context, get_last_backend_event
from mlxlearn.tree import DecisionTreeClassifier


def fit_block(device, count, X, y, params, models):
    samples = []
    start = host_sample()
    for _ in range(count):
        model = DecisionTreeClassifier(**params)
        with config_context(device=device):
            t0 = perf_counter_ns()
            model.fit(X, y)
            ms = (perf_counter_ns() - t0) / 1e6
        event = get_last_backend_event()
        if event.operation != "fit" or model.execution_backend_ != event.backend:
            raise RuntimeError(f"Inconsistent fit diagnostic: {event}")
        if device != "auto" and event.extra["solver"] != {"cpu": "presorted-native", "gpu": "metal-split"}[device]:
            raise RuntimeError(f"Forced backend did not run: {event}")
        samples.append({"ms": ms, "backend": event.backend, "reason": event.reason, **event.extra})
        models.append(model)
    end = host_sample()
    return {"device": device, "fits": samples, "host_start": start, "host_end": end,
            "host_busy_fraction": busy_fraction(start, end)}


def prepare_inputs(cache, expected):
    return {k: prepare_data(cache, k, 42, expected) for k in CASES}, candidate_hashes()


def run(cache, directory, timeout):
    expected = {c["name"]: c for c in json.loads(PRIOR.read_text())["cases"]}
    # The fixture and fingerprint helpers import MLX. Keep the estimator's
    # interpreter cold until its first natural fit.
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        data, sources = pool.submit(prepare_inputs, cache, expected).result()
    datasets = {k: (np.load(cache / k / "train.npy"), np.load(cache / k / "y.npy"), data[k]["params"])
                for k in CASES}
    burner = build_burner(directory)
    workers = os.cpu_count() or 1
    report = {
        "pid": os.getpid(), "data": data, "heavy_compute_workers": workers,
        "source_sha256": sources, "driver_sha256": sha(Path(__file__)),
        "host_load_driver_sha256": sha(HERE / "decision_tree_host_load.py"),
        "startup_driver_sha256": sha(HERE / "decision_tree_startup.py"),
        "reference_sha256": sha(PRIOR), "contention_binary_sha256": sha(burner),
        "admission": {"window_seconds": .25, "windows": 2, "light_max_busy": .35,
                      "heavy_min_busy": .9, "timeout_seconds": timeout},
        "protocol": (
            "One PID and continuous automatic routing history across light, heavy and recovered light load. "
            "Each phase has 24 back-to-back public auto fits per dataset in fixed small-then-large order. "
            "Forced CPU and Metal follow in four blocks of four fits per dataset, with block order ABBA "
            "or BAAB alternating by phase and dataset. The reference median includes the last three fits "
            "of each block. All estimators are fresh; pipelines and history persist. No queries until "
            "all three phases finish. Admission and load generation match the fresh-process benchmark."),
        "phases": [],
    }
    if "mlx.core" in sys.modules or "mlxlearn._kernels._tree_fit_metal" in sys.modules:
        raise RuntimeError("The GPU runtime was initialized before the first fit")
    models = {k: [] for k in CASES}
    for i, label in enumerate(("light", "heavy", "recovered_light")):
        mode = "heavy" if label == "heavy" else "light"
        phase = {"phase": label}
        if mode == "heavy":
            phase["quiet_before_heavy"] = admit_load("light", timeout)
        with cpu_load(burner, workers if mode == "heavy" else 0):
            phase["admission"] = admit_load(mode, timeout)
            phase["auto"] = {k: fit_block("auto", 24, *datasets[k], models[k]) for k in CASES}
            phase["controls"] = {}
            phase["summary"] = {}
            for j, k in enumerate(CASES):
                a, b = ("cpu", "gpu") if (i+j) % 2 == 0 else ("gpu", "cpu")
                blocks = [fit_block(device, 4, *datasets[k], models[k]) for device in (a, b, b, a)]
                phase["controls"][k] = blocks
                medians = {d: statistics.median(s["ms"] for block in blocks if block["device"] == d
                                                for s in block["fits"][1:]) for d in (a, b)}
                tail = phase["auto"][k]["fits"][-6:]
                phase["summary"][k] = {
                    "steady_control_ms": medians,
                    "last_six_auto_ms": statistics.median(s["ms"] for s in tail),
                    "last_six_auto_solvers": dict(Counter(s["solver"] for s in tail)),
                }
        report["phases"].append(phase)
        print(label, phase["summary"], flush=True)
    report["fingerprints"] = {}
    for k in CASES:
        query = np.load(cache / k / "query.npy")
        signature = expected[k]["samples"]["cpu"][0]["fingerprints"]
        if any(fingerprints(model, query) != signature for model in models[k]):
            raise RuntimeError(f"{k} tree or held-out outputs differed from the frozen fused CPU control")
        report["fingerprints"][k] = {"verified_models": len(models[k]), **signature}
    if report["source_sha256"] != candidate_hashes():
        raise RuntimeError("Candidate changed during timing")
    report["environment"] = environment()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--load-timeout", type=float, default=300.)
    parser.add_argument("--output", type=Path, default=Path("decision-tree-load-transition.json"))
    args = parser.parse_args()
    if args.load_timeout < 1:
        parser.error("--load-timeout must be at least one second")
    with tempfile.TemporaryDirectory() as tmp:
        write_json(args.output, run(args.cache or Path(tmp), Path(tmp), args.load_timeout))
