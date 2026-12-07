"""Measure warm continuous-tree crossover across data shapes and stopping rules.

    python -m benchmarks.decision_tree_routing --output routing.json

For each data set, time fresh estimators with explicit CPU and GPU policies in
alternating order, then record where auto sends the already-warm workload.
Five held-out shapes and a separate seed exercise crossovers after calibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks._harness import environment
from benchmarks.decision_tree_continuous_profile import PRIOR_RESULTS, native_inputs
from benchmarks.decision_tree_fusion import sha
from benchmarks.decision_tree_metal import assert_same_tree, source_hashes
from mlxlearn import config_context, get_last_backend_event
from mlxlearn.tree import DecisionTreeClassifier

# (source, rows, features, max_depth, min_samples_leaf, target)
CALIBRATION = [
    ("binary", 2_000, 16, 8, 1, "original"),
    ("multiclass", 5_000, 32, None, 1, "original"),
    ("binary", 12_000, 32, 8, 1, "original"),
    ("binary", 24_000, 32, 8, 1, "original"),
    ("binary", 48_000, 32, 8, 1, "original"),
    ("binary", 80_000, 32, 8, 1, "original"),
    ("wide", 80_000, 4, 10, 1, "original"),
    ("wide", 80_000, 8, 10, 1, "original"),
    ("wide", 80_000, 16, 10, 1, "original"),
    ("wide", 80_000, 64, 10, 1, "original"),
    ("multiclass", 32_000, 32, None, 1, "original"),
    ("multiclass", 96_000, 32, None, 1, "original"),
    ("wide", 96_000, 96, 1, 1, "original"),
    ("wide", 96_000, 96, 3, 1, "original"),
    ("wide", 96_000, 96, 8, 1, "original"),
    ("wide", 96_000, 96, 15, 100, "original"),
    ("wide", 96_000, 96, 15, 4_000, "original"),
    ("covertype", 170_000, 54, 13, 1, "original"),
    ("covertype", 240_000, 12, 13, 1, "original"),
    ("binary", 80_000, 32, 8, 1, "stump"),
    ("wide", 96_000, 96, 8, 1, "stump"),
    ("wide", 80_000, 8, 10, 1, "random"),
    ("wide", 80_000, 64, 10, 1, "random"),
]
HOLDOUT = [
    ("synthetic", 9_000, 13, 6, 1, "original"),
    ("synthetic", 31_000, 27, 8, 1, "original"),
    ("synthetic", 88_000, 15, 9, 1, "original"),
    ("synthetic", 88_000, 43, 9, 1, "original"),
    ("synthetic", 133_000, 91, 13, 1, "original"),
]


def run(X, y, depth, leaf, seed, rounds):
    records = {"cpu": [], "gpu": []}
    models = {}
    params = {"max_depth": depth, "min_samples_leaf": leaf, "random_state": seed}
    for i in range(-1, rounds):
        for device in (("cpu", "gpu") if i % 2 == 0 else ("gpu", "cpu")):
            with config_context(device=device):
                model = DecisionTreeClassifier(**params)
                start = perf_counter_ns()
                model.fit(X, y)
                dt = (perf_counter_ns() - start) / 1e6
            models[device] = model
            if i >= 0:
                records[device].append(dt)
    with config_context(device="auto"):
        auto = DecisionTreeClassifier(**params).fit(X, y)
    event = get_last_backend_event()
    for other in (models["gpu"], auto):
        assert_same_tree(models["cpu"], other)
    medians = {k: statistics.median(v) for k, v in records.items()}
    return {
        "n_classes": len(auto.classes_), "nodes": auto.tree_.node_count,
        "median_ms": medians, "samples_ms": records, "cpu_over_gpu": medians["cpu"] / medians["gpu"],
        "auto_backend": event.backend, "auto_solver": event.extra["solver"], "identical_trees": True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cached-fixtures", type=Path, help="Optional checksummed previous-panel NPZs.")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.rounds < 1:
        p.error("rounds must be positive")
    priors = {rec["case"]: rec for rec in json.loads(PRIOR_RESULTS.read_text())["cases"]}

    @lru_cache(maxsize=4)
    def load(name):
        return native_inputs(name, priors[name], args.cached_fixtures)[:2]

    fingerprints = source_hashes()
    report = {
        "environment": environment(), "rounds": args.rounds, "driver_sha256": sha(Path(__file__)),
        "source_sha256": fingerprints, "cases": [],
        "method": "Alternate explicit public CPU/GPU fits after warmup, then fit auto and check exact trees.",
    }
    for kind, specs, seed in (("calibration", CALIBRATION, 42), ("holdout", HOLDOUT, 20327)):
        for source, n, d, depth, leaf, target in specs:
            if source == "synthetic":
                rng = np.random.default_rng(seed)
                X = rng.standard_normal((n, d), dtype=np.float32)
                y = (X[:, 0] * X[:, 2] + X[:, 1] > .4 * X[:, 3] + rng.standard_normal(n)).astype("i")
            else:
                X, y = load(source)
                X = np.ascontiguousarray(X[-n:, :d])
                y = np.ascontiguousarray(y[-n:])
            if target == "stump":
                y = X[:, 0] > np.median(X[:, 0])
            elif target == "random":
                y = np.random.default_rng(53).integers(0, 4, size=n)
            result = run(X, y, depth, leaf, seed, args.rounds)
            rec = {
                "group": kind, "source": source, "shape": X.shape, "max_depth": depth,
                "min_samples_leaf": leaf, "target": target, "seed": seed,
                "x_sha256": hashlib.sha256(X).hexdigest(), "y_sha256": hashlib.sha256(y).hexdigest(),
                **result,
            }
            report["cases"].append(rec)
            print(source, X.shape, depth, leaf, target, f"{result['cpu_over_gpu']:.2f}x", rec["auto_solver"],
                  flush=True)
    if fingerprints != source_hashes():
        raise RuntimeError("Candidate changed during the benchmark")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
