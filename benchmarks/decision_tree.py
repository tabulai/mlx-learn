"""Benchmark public DecisionTreeClassifier.fit and .predict against stock sklearn.

Run on an idle machine with `python -m benchmarks.decision_tree`. Use
`--output results.json` to save hardware metadata and every timed sample.
`--require-speedup` checks both warm medians on every selected case.
The accuracy check permits up to two percentage points of loss on held-out rows.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier as SklearnTree

from benchmarks._harness import environment

SYNTHETIC = {
    # training rows, features, classes, max depth
    "binary": (20_000, 16, 2, 8),
    "multiclass": (20_000, 32, 4, None),
    "wide": (8_000, 128, 2, 10),
}
CASES = ("digits", "breast-cancer", *SYNTHETIC)


def fixture(case, seed):
    if case in ("digits", "breast-cancer"):
        if case == "digits":
            X, y = load_digits(return_X_y=True)
            X = X.astype(np.float32)
        else:
            X, y = load_breast_cancer(return_X_y=True)
        train, query, labels, target = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=seed
        )
        return train, query, labels, target, None

    rows, features, classes, depth = SYNTHETIC[case]
    X, y = make_classification(
        n_samples=rows + 8192,
        n_features=features,
        n_informative=min(features // 2, 24),
        n_redundant=4,
        n_classes=classes,
        random_state=seed,
    )
    X = np.ascontiguousarray(X, dtype=np.float32)
    return X[:rows], X[rows:], y[:rows], y[rows:], depth


def run_case(case, seed, repeats):
    from mlxlearn import get_backend_diagnostics
    from mlxlearn.tree import DecisionTreeClassifier

    train, query, labels, target, depth = fixture(case, seed)
    params = {"criterion": "gini", "splitter": "best", "max_depth": depth, "random_state": seed}
    variants = (("mlxlearn", DecisionTreeClassifier), ("sklearn", SklearnTree))
    timings = {name: {"fit": [], "predict": []} for name, _ in variants}
    warmup, quality, predictions = {}, {}, {}
    for round_id in range(repeats + 1):
        for name, estimator in variants if round_id % 2 == 0 else reversed(variants):
            model = estimator(**params)
            start = perf_counter_ns()
            model.fit(train, labels)
            fitted = perf_counter_ns()
            pred = np.asarray(model.predict(query))
            predicted = perf_counter_ns()
            times = {"fit": (fitted - start) / 1e6, "predict": (predicted - fitted) / 1e6}
            if round_id == 0:
                warmup[name] = times
            else:
                for operation, milliseconds in times.items():
                    timings[name][operation].append(milliseconds)
            if round_id == repeats:
                if pred.shape != target.shape:
                    raise ValueError(f"{name}: unexpected prediction shape {pred.shape}")
                predictions[name] = pred
                quality[name] = {
                    "test_accuracy": float(np.mean(target == pred)),
                    "depth": int(model.get_depth()),
                    "leaves": int(model.get_n_leaves()),
                    "backend": getattr(model, "execution_backend_", name),
                }
                if name == "mlxlearn":
                    fit_event = next(
                        event
                        for event in reversed(get_backend_diagnostics())
                        if event.estimator == "DecisionTreeClassifier" and event.operation == "fit"
                    )
                    quality[name]["solver"] = fit_event.extra["solver"]

    summary = {}
    for operation in ("fit", "predict"):
        medians = {name: statistics.median(timings[name][operation]) for name, _ in variants}
        summary[operation] = {
            "median_ms": medians,
            "speedup": medians["sklearn"] / medians["mlxlearn"],
        }
    quality["prediction_agreement"] = float(
        np.mean(predictions["sklearn"] == predictions["mlxlearn"])
    )
    # Equal-gain CART splits can create distinct trees with different test predictions.
    quality["within_two_accuracy_points"] = (
        quality["mlxlearn"]["test_accuracy"] >= quality["sklearn"]["test_accuracy"] - 0.02
    )
    return {
        "case": case,
        "train_shape": list(train.shape),
        "query_rows": len(query),
        "dtype": str(train.dtype),
        "classes": len(np.unique(labels)),
        "params": params,
        "warmup_ms": warmup,
        "samples_ms": timings,
        "summary": summary,
        "quality": quality,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=CASES, action="append", help="Repeat to select cases.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-speedup", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    report = {"environment": environment(), "seed": args.seed, "repeats": args.repeats, "cases": []}
    success = True
    for case in args.case or CASES:
        result = run_case(case, args.seed, args.repeats)
        report["cases"].append(result)
        perf, quality = result["summary"], result["quality"]
        print(
            f"{case}: fit {perf['fit']['speedup']:.2f}x, predict {perf['predict']['speedup']:.2f}x, "
            f"test accuracy mlxlearn/sklearn {quality['mlxlearn']['test_accuracy']:.4f}/"
            f"{quality['sklearn']['test_accuracy']:.4f}, agreement "
            f"{quality['prediction_agreement']:.4f}",
            flush=True,
        )
        success &= quality["within_two_accuracy_points"]
        if args.require_speedup:
            success &= all(perf[op]["speedup"] > 1.0 for op in ("fit", "predict"))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
