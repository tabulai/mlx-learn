"""Compare both forest classifiers on the same arrays, including matched bootstrap controls."""

import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from benchmarks._harness import environment
from benchmarks.random_forest import fixture
from benchmarks.random_forest_mnist import load_mnist
from sklearn import ensemble as sk

from mlxlearn import config_context, ensemble, get_last_backend_event


def work(model):
    stats = {"nodes": 0, "roots": 0, "visits": 0, "leaves": 0}
    for e in model.estimators_:
        tree = e.tree_
        n = tree.n_node_samples
        internal = tree.children_left >= 0
        stats["nodes"] += int(len(n))
        stats["roots"] += int(n[0])
        stats["visits"] += int(n[internal].sum())
        stats["leaves"] += int((~internal).sum())
    stats["mean_depth"] = stats["visits"] / stats["roots"]
    return stats


def run(X, y, query, target, depth, repeats, controls=False):
    variants = {}
    for family, name, default in [
        ("rf", "RandomForestClassifier", True),
        ("et", "ExtraTreesClassifier", False),
    ]:
        for bootstrap in [default, not default] if controls else [default]:
            key = family + ("-boot" if bootstrap else "-full")
            for mode in ["auto", "cpu", "sk"] if family == "rf" else ["auto", "sk"]:
                params = {
                    "n_estimators": 100,
                    "max_depth": depth,
                    "random_state": 42,
                    "bootstrap": bootstrap,
                    "max_features": "sqrt",
                    "n_jobs": -1,
                }
                variants[key + "-" + mode] = (
                    getattr(sk if mode == "sk" else ensemble, name),
                    params,
                    mode,
                )

    def fit(key):
        ctor, params, mode = variants[key]
        with config_context(device="cpu" if mode == "cpu" else "auto"):
            tic = perf_counter_ns()
            model = ctor(**params).fit(X, y)
            elapsed = (perf_counter_ns() - tic) * 1e-6
            solver = "sklearn" if mode == "sk" else get_last_backend_event().extra["solver"]
        return model, elapsed, solver

    # Warm every variant before measuring. Predict and inspect trees outside timed calls.
    results = {}
    preds = {}
    for key in variants:
        model, elapsed, solver = fit(key)
        preds[key] = model.predict(query)
        results[key] = {
            "work": work(model),
            "accuracy": float(np.mean(preds[key] == target)),
            "fit_ms": [],
            "solvers": [],
        }
        del model
    for key, result in results.items():
        ref = key.rsplit("-", 1)[0] + "-sk"
        result["disagreements"] = int(np.count_nonzero(preds[key] != preds[ref]))

    keys = list(variants)
    for i in range(repeats):
        order = keys if i % 2 == 0 else keys[::-1]
        for key in order:
            model, elapsed, solver = fit(key)
            results[key]["fit_ms"].append(elapsed)
            results[key]["solvers"].append(solver)
            del model
        print(
            "depth",
            depth,
            "repeat",
            i + 1,
            [round(results[k]["fit_ms"][-1]) for k in keys],
            flush=True,
        )
    for key, result in results.items():
        result["median_ms"] = median(result["fit_ms"])
        print(
            key, round(result["median_ms"], 2), set(result["solvers"]), result["work"], flush=True
        )
    return results


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if "--tabular" in sys.argv:
        report = {"environment": environment(), "results": {}}
        for case in ("digits", "binary", "multiclass", "wide", "quantized"):
            train, query, y, target, depth = fixture(case, 42)
            print(case, train.shape, flush=True)
            report["results"][case] = run(train, y, query, target, depth, 4)
            path.write_text(json.dumps(report, indent=2) + "\n")
    else:
        train, query, y, target = load_mnist()
        report = {"environment": environment(), "split": [len(train), len(query)], "results": {}}
        for depth in (None, 8, 12):
            report["results"][str(depth)] = run(
                train, y, query, target, depth, 4, controls=depth is None
            )
            path.write_text(json.dumps(report, indent=2) + "\n")
