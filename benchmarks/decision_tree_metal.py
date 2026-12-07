"""Compare synchronous public Metal CART fits and predictions with fused CPU and sklearn.

Run from the repository root on Apple Silicon:
    python -m benchmarks.decision_tree_metal --output results.json

The source-frozen CPU implementation is compiled before measurement. Covertype
is fetched once through sklearn's checksummed dataset loader and cached locally.
One initial round is recorded separately. Each subsequent group of six rounds
runs the three estimators in every possible order.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import statistics
import sys
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from sklearn.datasets import fetch_covtype, make_classification
from sklearn.tree import DecisionTreeClassifier as SklearnTree

from benchmarks._harness import environment
from benchmarks.decision_tree_fusion import before_estimator, identity, sha
from mlxlearn import config_context, get_backend_diagnostics
from mlxlearn.tree import DecisionTreeClassifier

REFERENCE = Path(__file__).parent / "reference/decision-tree-fused-cpu-2026-12-01.zip"
VARIANTS = ("cpu", "metal", "sklearn")
ORDERS = list(itertools.permutations(VARIANTS))
OPERATIONS = ("fit", "first_predict", "warm_predict")


@dataclass(frozen=True)
class Case:
    train_rows: int
    features: int
    query_rows: int
    classes: int
    depth: int | None


CASES = {
    "binary": Case(100_000, 32, 65_536, 2, 8),
    "wide": Case(100_000, 128, 131_072, 2, 12),
    "multiclass": Case(250_000, 32, 262_144, 4, None),
    "covertype": Case(400_000, 54, 181_012, 7, 16),
    "quantized": Case(100_000, 64, 131_072, 2, 10),
}


def fixture(name, seed=42):
    case = CASES[name]
    n = case.train_rows + case.query_rows
    if name == "covertype":
        data, classes = fetch_covtype(return_X_y=True)
        order = np.random.default_rng(seed).permutation(len(classes))
        X = data.astype(np.float32)[order]
        y = classes[order]
    elif name == "quantized":
        rng = np.random.default_rng(seed)
        X = rng.integers(0, 16, (n, case.features), dtype=np.uint8).astype(np.float32)
        # A noisy branching signal; all input values are discrete coordinates.
        signal = np.where(X[:, 0] < 7, X[:, 1] - X[:, 3], X[:, 2] - X[:, 4])
        signal += 0.5 * (X[:, 5] - X[:, 6])
        y = (signal + rng.normal(scale=3, size=n) > 0).astype(np.int64)
    else:
        X, y = make_classification(
            n_samples=n, n_features=case.features, n_informative=min(24, case.features // 2),
            n_redundant=4, n_classes=case.classes, random_state=seed,
        )
        X = np.ascontiguousarray(X, dtype=np.float32)
    if X.shape != (n, case.features) or len(y) != n:
        raise ValueError(f"Unexpected input shape for {name}")
    split = case.train_rows
    return X[:split], X[split:], y[:split], y[split:]


def benchmark_once(estimator, train, query, y, params, batches):
    model = estimator(**params)
    start = perf_counter_ns()
    model.fit(train, y)
    fitted = perf_counter_ns()
    pred = model.predict(query)
    predicted = perf_counter_ns()
    for _ in range(batches):
        model.predict(query)
    finished = perf_counter_ns()
    return model, pred, {
        "fit": (fitted - start) / 1e6,
        "first_predict": (predicted - fitted) / 1e6,
        "warm_predict": (finished - predicted) / (batches * 1e6),
    }


def metal_event(operation):
    for event in reversed(get_backend_diagnostics()):
        if event.estimator == "DecisionTreeClassifier" and event.operation == operation:
            if event.backend == "mlx":
                return {"backend": event.backend, "extra": event.extra}
            break
    raise RuntimeError(f"Explicit Metal execution was not confirmed for {operation}")


def assert_same_tree(left, right):
    np.testing.assert_array_equal(left.classes_, right.classes_)
    for attr in ("children_left", "children_right", "feature", "threshold", "impurity",
                 "n_node_samples", "weighted_n_node_samples", "value"):
        np.testing.assert_array_equal(getattr(left.tree_, attr), getattr(right.tree_, attr))


def histogram_ablation(train, query, labels, params, rounds):
    """Measure the dispatcher-selected histogram against the generic Metal fit."""
    variants = ("metal-split", "metal-histogram")
    models, first, times = {}, {}, {v: [] for v in variants}
    for i in range(-1, rounds):
        for variant in variants if i % 2 == 0 else reversed(variants):
            override = (patch("mlxlearn.tree._classification._histogram_bins", return_value=0)
                        if variant == "metal-split" else nullcontext())
            with config_context(device="gpu"), override:
                model = DecisionTreeClassifier(**params)
                start = perf_counter_ns()
                model.fit(train, labels)
                end = perf_counter_ns()
            if metal_event("fit")["extra"].get("solver") != variant:
                raise RuntimeError(f"Metal ablation did not select {variant}")
            models[variant] = model
            milliseconds = (end - start) / 1e6
            if i < 0:
                first[variant] = milliseconds
            else:
                times[variant].append(milliseconds)
        assert_same_tree(models[variants[0]], models[variants[1]])
    np.testing.assert_array_equal(models[variants[0]].predict(query), models[variants[1]].predict(query))
    medians = {k: statistics.median(v) for k, v in times.items()}
    return {"rounds": rounds, "identical_trees_and_labels": True, "initial_ms": first,
            "samples_ms": times, "median_ms": medians,
            "histogram_speedup_vs_metal_split": medians[variants[0]] / medians[variants[1]]}


def summary(times):
    medians = {variant: statistics.median(values) for variant, values in times.items()}
    return {
        "median_ms": medians,
        "iqr_ms": {k: float(np.diff(np.percentile(v, (25, 75)))[0]) for k, v in times.items()},
        "metal_speedup_vs_cpu": medians["cpu"] / medians["metal"],
        "metal_speedup_vs_sklearn": medians["sklearn"] / medians["metal"],
        "rounds_faster_than_cpu": int(np.sum(np.array(times["metal"]) < times["cpu"])),
    }


def run_case(name, estimators, seed, rounds, batches, ablation_rounds):
    train, query, labels, target = fixture(name, seed)
    params = {"max_depth": CASES[name].depth, "random_state": seed}
    models, predictions, initial, events = {}, {}, {}, {}
    first_labels = None
    times = {op: {key: [] for key in VARIANTS} for op in OPERATIONS}
    for i in range(-1, rounds):
        for key in ORDERS[i % len(ORDERS)]:
            policy = config_context(device="gpu") if key == "metal" else nullcontext()
            with policy:
                model, pred, elapsed = benchmark_once(
                    estimators[key], train, query, labels, params, batches
                )
            if key == "metal":
                events = {op: metal_event(op) for op in ("fit", "predict")}
            if key != "sklearn" and model.execution_backend_ != {"cpu": "cpu", "metal": "mlx"}[key]:
                raise RuntimeError(f"Unexpected {key} fit backend: {model.execution_backend_}")
            if i == -1:
                initial[key] = elapsed
            else:
                for op in OPERATIONS:
                    times[op][key].append(elapsed[op])
            models[key], predictions[key] = model, pred
        if first_labels is None:
            first_labels = predictions["cpu"]
        for key in ("cpu", "metal"):
            np.testing.assert_array_equal(predictions[key], first_labels)

    cpu, gpu = models["cpu"], models["metal"]
    assert_same_tree(cpu, gpu)
    np.testing.assert_array_equal(cpu.apply(query), gpu.apply(query))
    np.testing.assert_array_equal(cpu.predict_proba(query), gpu.predict_proba(query))
    record = {
        "case": name, "train_shape": list(train.shape), "query_shape": list(query.shape),
        "dtype": str(train.dtype), "classes": len(cpu.classes_), "params": params,
        "train_input_sha256": hashlib.sha256(train).hexdigest(),
        "query_input_sha256": hashlib.sha256(query).hexdigest(),
        "train_labels_sha256": hashlib.sha256(labels).hexdigest(),
        "test_labels_sha256": hashlib.sha256(target).hexdigest(),
        "node_count": gpu.tree_.node_count, "tree_depth": gpu.get_depth(),
        "exact_cpu_metal_nodes_probabilities_leaves_and_labels": True,
        "sklearn_prediction_agreement": float(np.mean(predictions["sklearn"] == predictions["metal"])),
        "test_accuracy": {key: float(np.mean(target == prediction))
                          for key, prediction in predictions.items()},
        "metal_events": events, "initial_ms": initial, "samples_ms": times,
        "summary": {op: summary(timings) for op, timings in times.items()},
    }
    if name == "quantized" and ablation_rounds:
        record["metal_fit_ablation"] = histogram_ablation(train, query, labels, params, ablation_rounds)
    return record


def source_hashes():
    directory = Path(importlib.import_module("mlxlearn").__file__).parent
    files = sorted((directory / "_kernels").glob("_tree*"))
    files += sorted((directory / "tree").glob("*.py"))
    return {str(file.relative_to(directory)): sha(file) for file in files if file.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--prediction-batches", type=int, default=4)
    parser.add_argument("--ablation-rounds", type=int, default=4,
                        help="Alternate generic and histogram GPU fits on the 16-level case; 0 skips.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frozen-cpu-package", type=Path,
                        help="Use a previously compiled package from the frozen CPU snapshot.")
    args = parser.parse_args()
    if args.rounds < 1 or args.prediction_batches < 1 or args.ablation_rounds < 0:
        parser.error("Rounds and batches must be positive; ablation rounds must be nonnegative.")
    with tempfile.TemporaryDirectory() as directory:
        baseline = before_estimator(directory, args.frozen_cpu_package, reference=REFERENCE)
        estimators = {"cpu": baseline, "metal": DecisionTreeClassifier, "sklearn": SklearnTree}
        report = {
            "environment": environment(), "metal_device": mx.device_info(),
            "seed": args.seed, "rounds": args.rounds,
            "prediction_batches": args.prediction_batches, "round_orders": ORDERS,
            "benchmark_sha256": sha(Path(__file__)),
            "cpu_reference_sha256": sha(REFERENCE), "cpu_build": identity(baseline),
            "cpu_build_mode": "prebuilt" if args.frozen_cpu_package else "source-rebuilt",
            "current_build_sha256": source_hashes(),
            "timing": "Synchronous public fit, first predict after fit, and repeated NumPy-in/out predict",
            "selected_cases": list(args.case or CASES), "cases": [],
        }
        manifest = json.loads(REFERENCE.with_suffix(".manifest.json").read_text())
        report["cpu_matches_original_binary"] = (
            report["cpu_build"]["extension_sha256"] == manifest["captured_extension"]["sha256"]
        )
        for case in args.case or CASES:
            record = run_case(case, estimators, args.seed, args.rounds, args.prediction_batches,
                              args.ablation_rounds)
            report["cases"].append(record)
            print(case, {op: round(r["metal_speedup_vs_cpu"], 2)
                         for op, r in record["summary"].items()}, flush=True)
            if source_hashes() != report["current_build_sha256"]:
                raise RuntimeError("The candidate build changed during benchmark execution")
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
