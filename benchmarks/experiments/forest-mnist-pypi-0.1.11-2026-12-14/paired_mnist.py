"""Benchmark the installed PyPI wheel, with alternating fit and query order."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter_ns
from urllib.parse import urlparse

import mlxlearn
import numpy as np
from mlxlearn import config_context, get_last_backend_event
from mlxlearn._kernels import _forest_cpu_native, _forest_metal
from mlxlearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier as SKExtraTrees
from sklearn.ensemble import RandomForestClassifier as SKRandomForest

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))
from benchmarks._harness import environment
from benchmarks.random_forest_mnist import load_mnist
from verify_trees import verify

ENGINES = ("scikit-learn", "mlx-learn")


def provenance():
    assert sys.version_info[:2] == (3, 13) and sys.prefix != sys.base_prefix
    for mod in (mlxlearn, _forest_cpu_native, _forest_metal):
        assert Path(mod.__file__).resolve().is_relative_to(Path(sys.prefix)), mod.__file__
    assert mlxlearn.__version__ == importlib.metadata.version("mlx-learn") == "0.1.11"
    installs = json.loads((ROOT / "pypi-install.json").read_text())["install"]
    wheel = next(row["download_info"] for row in installs if row["metadata"]["name"].lower() == "mlx-learn")
    url = urlparse(wheel["url"])
    assert url.scheme == "https" and url.hostname == "files.pythonhosted.org"
    assert url.path.endswith("_arm64.whl") and "cp313-cp313" in url.path
    return {"module": mlxlearn.__file__, "wheel": wheel, "executable": sys.executable, "prefix": sys.prefix}


def alternating(i):
    return ENGINES if i % 2 == 0 else ENGINES[::-1]


def evaluate(name, estimators, bootstrap, X, y, Q, labels, pairs, first, query_rounds):
    params = dict(n_estimators=100, max_depth=None, bootstrap=bootstrap, random_state=42, n_jobs=-1)
    times = {k: [] for k in ENGINES}
    routes = Counter()
    for j in range(2):
        for k in alternating(j):
            estimators[k](**params).fit(X, y)
    for i in range(pairs):
        models = {}
        for k in alternating(i + first):
            model = estimators[k](**params)
            start = perf_counter_ns()
            model.fit(X, y)
            times[k].append((perf_counter_ns() - start) / 1e6)
            if k == "mlx-learn":
                routes[get_last_backend_event().extra["solver"]] += 1
            models[k] = model
            del model
        if i != pairs - 1:
            del models
        if (i + 1) % 6 == 0 or i == pairs - 1:
            current = {k: round(statistics.median(v), 2) for k, v in times.items()}
            print(f"{name} pair {i + 1}/{pairs}, running fit medians in ms {current}", flush=True)

    medians = {k: statistics.median(v) for k, v in times.items()}
    paired = [s / m for s, m in zip(times["scikit-learn"], times["mlx-learn"], strict=True)]
    expected = models["scikit-learn"].predict(Q)
    actual = models["mlx-learn"].predict(Q)
    sk_proba = models["scikit-learn"].predict_proba(Q)
    mlx_proba = models["mlx-learn"].predict_proba(Q)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(mlx_proba, sk_proba)

    quality = {
        "accuracy": float(np.mean(actual == labels)),
        "identical_predictions": True,
        "identical_probabilities": True,
        "node_counts": {k: sum(tree.tree_.node_count for tree in models[k].estimators_) for k in ENGINES},
    }
    try:
        quality["identical_nodes"] = verify(models["scikit-learn"], models["mlx-learn"], Q, labels)["identical_nodes"]
    except AssertionError as exc:
        quality["tree_comparison_difference"] = str(exc)
        if name == "ExtraTreesClassifier":
            raise

    queries = {}
    for method in ("predict", "predict_proba"):
        measure = {k: getattr(models[k], method) for k in ENGINES}
        qtimes = {k: [] for k in ENGINES}
        for k in ENGINES:
            measure[k](Q)
        for i in range(query_rounds):
            for k in alternating(i):
                start = perf_counter_ns()
                measure[k](Q)
                qtimes[k].append((perf_counter_ns() - start) / 1e6)
        queries[method] = {"samples_ms": qtimes, "medians_ms": {k: statistics.median(v) for k,v in qtimes.items()}}

    return {
        "params": params, "fit_ms": times, "fit_median_ms": medians,
        "fit_speedup": medians["scikit-learn"] / medians["mlx-learn"],
        "fit_pair_ratios": paired, "fit_median_pair_ratio": statistics.median(paired),
        "fit_pairs_at_least_10x": sum(r >= 10 for r in paired), "fit_routes": dict(routes),
        "quality": quality, "queries": queries,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--output", type=Path, default=ROOT / "mnist-pypi-0.1.11.json")
    args = parser.parse_args()
    results = {"package": provenance(), "environment": environment(), "results": {}}
    print(json.dumps({"package": results["package"], "environment": results["environment"]}), flush=True)
    X, Q, y, labels = load_mnist()
    assert X.shape == (60000, 784) and Q.shape == (10000, 784)
    assert X.dtype == Q.dtype == np.float32
    results["dataset"] = {"name": "mnist_784", "train_shape": X.shape, "test_shape": Q.shape, "input_dtype": "float32"}
    classifiers = [
        ("ExtraTreesClassifier", SKExtraTrees, ExtraTreesClassifier, False, "metal-forest-random"),
        ("RandomForestClassifier", SKRandomForest, RandomForestClassifier, True, "metal-forest-hist"),
    ]
    with config_context(device="auto"):
        for i, (name, stock, mlx, bootstrap, solver) in enumerate(classifiers):
            row = evaluate(name, dict(zip(ENGINES, (stock, mlx), strict=True)), bootstrap, X, y, Q, labels, args.pairs, i, 15)
            results["results"][name] = row
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            print(json.dumps({
                "classifier": name,
                "fit_median_ms": row["fit_median_ms"],
                "fit_speedup": row["fit_speedup"],
                "median_pair_ratio": row["fit_median_pair_ratio"],
                "pairs_at_least_10x": row["fit_pairs_at_least_10x"],
                "fit_routes": row["fit_routes"],
                "query_medians_ms": {m: v["medians_ms"] for m, v in row["queries"].items()},
                "quality": row["quality"],
            }), flush=True)
            assert row["fit_routes"] == {solver: args.pairs}, row["fit_routes"]


if __name__ == "__main__":
    main()
