"""Compare native CPU query plans on the same fitted MNIST trees."""

import argparse
import importlib.util
import json
import statistics
import sysconfig
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from benchmarks._harness import environment
from benchmarks.random_forest_mnist import load_mnist

from mlxlearn import config_context
from mlxlearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, _forest


def baseline_module(directory):
    name = "_forest_cpu_native"
    spec = importlib.util.spec_from_file_location(
        "before." + name, directory / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(model, Q, modules, repeats):
    trees = [e.tree_ for e in model.estimators_]
    threads = _forest._resolve_threads(-1)
    result = {"classifier": type(model).__name__, "nodes": sum(t.node_count for t in trees)}
    times = {}
    plans = {}
    packed = [t._packed for t in trees]
    counts = [t._raw_counts for t in trees]
    flags = [t._is_f64 for t in trees]
    for i in range(repeats + 1):
        for key in modules if i % 2 == 0 else reversed(modules):
            plans.pop(key, None)
            start = perf_counter_ns()
            plans[key] = modules[key].prepare_query(
                packed,
                counts,
                Q.shape[1],
                model.n_classes_,
                True,
                flags,
                threads,
                None,
                _forest._LAYOUT_AUTO,
            )
            elapsed = (perf_counter_ns() - start) / 1e6
            if i:
                times.setdefault("prepare", {}).setdefault(key, []).append(elapsed)

    for dtype in (np.float32, np.float64):
        query = Q.astype(dtype, copy=False)
        for mode, method in enumerate(("predict_proba", "predict", "apply")):
            label = f"{method}_{query.dtype}"
            for i in range(repeats + 1):
                outputs = {}
                for key in modules if i % 2 == 0 else reversed(modules):
                    start = perf_counter_ns()
                    outputs[key] = modules[key].predict_forest(
                        plans[key], query, mode, None, True, dtype == np.float64, threads
                    )
                    elapsed = (perf_counter_ns() - start) / 1e6
                    if i:
                        times.setdefault(label, {}).setdefault(key, []).append(elapsed)
                if outputs["before"] is None or outputs["before"] != outputs["after"]:
                    raise AssertionError(label)
    result["samples_ms"] = times
    result["medians_ms"] = {
        case: {k: statistics.median(v) for k, v in values.items()} for case, values in times.items()
    }
    print(result["classifier"], result["medians_ms"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    modules = {"before": baseline_module(args.baseline), "after": _forest._cpu_native}
    X, Q, y, _ = load_mnist()
    report = {"environment": environment(), "repeats": args.repeats, "results": []}
    with config_context(device="cpu"):
        for cls in (ExtraTreesClassifier, RandomForestClassifier):
            model = cls(n_estimators=100, n_jobs=-1, random_state=42).fit(X, y)
            report["results"].append(measure(model, Q, modules, args.repeats))
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
