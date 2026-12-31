"""Time full MNIST ExtraTrees fits in alternating order and verify each tree."""

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from benchmarks._harness import environment
from benchmarks.random_forest_mnist import load_mnist
from sklearn.ensemble import ExtraTreesClassifier as SkExtraTrees

from mlxlearn import config_context, get_last_backend_event
from mlxlearn.ensemble import ExtraTreesClassifier


def verify(reference, candidate, X_test, y_test):
    fields = (
        "children_left",
        "children_right",
        "feature",
        "threshold",
        "impurity",
        "n_node_samples",
        "weighted_n_node_samples",
        "value",
    )
    nodes = 0
    for i, (ref, tree) in enumerate(zip(reference.estimators_, candidate.estimators_, strict=True)):
        a, b = ref.tree_, tree.tree_
        for field in fields:
            np.testing.assert_array_equal(
                getattr(a, field), getattr(b, field), err_msg=f"{i} {field}"
            )
        split = a.children_left >= 0
        np.testing.assert_array_equal(a.missing_go_to_left[split], b.missing_go_to_left[split])
        nodes += a.node_count
    expected = reference.predict(X_test)
    np.testing.assert_array_equal(expected, candidate.predict(X_test))
    np.testing.assert_array_equal(reference.predict_proba(X_test), candidate.predict_proba(X_test))
    return {"identical_nodes": nodes, "accuracy": float(np.mean(expected == y_test))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    X, Q, y, labels = load_mnist()
    params = {
        "n_estimators": 100,
        "max_depth": None,
        "random_state": 42,
        "bootstrap": False,
        "n_jobs": -1,
    }
    classifiers = {"sk-all": SkExtraTrees, "mlx-auto": ExtraTreesClassifier}
    samples = {key: [] for key in classifiers}
    with config_context(device="auto"):
        for cls in classifiers.values():
            cls(**params).fit(X, y)
        for i in range(args.pairs):
            models = {}
            for key in classifiers if i % 2 == 0 else reversed(classifiers):
                model = classifiers[key](**params)
                start = perf_counter_ns()
                model.fit(X, y)
                samples[key].append((perf_counter_ns() - start) / 1e6)
                if key == "mlx-auto":
                    solver = get_last_backend_event().extra["solver"]
                    assert solver == "metal-forest-random", solver
                models[key] = model
                del model
            if i == args.pairs - 1:
                quality = verify(models["sk-all"], models["mlx-auto"], Q, labels)
            del models
    medians = {key: statistics.median(values) for key, values in samples.items()}
    speedups = [a / b for a, b in zip(samples["sk-all"], samples["mlx-auto"], strict=True)]
    result = {
        "environment": environment(),
        "params": params,
        "solver": solver,
        "quality": quality,
        "fit_ms": samples,
        "fit_median_ms": medians,
        "ratios": speedups,
        "median_ratio": statistics.median(speedups),
        "speedup": medians["sk-all"] / medians["mlx-auto"],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(medians, result["speedup"], quality)


if __name__ == "__main__":
    main()
