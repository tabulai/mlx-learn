"""Benchmark public DecisionTreeClassifier on MNIST (mnist_784) against sklearn.

Run on an idle machine with `python -m benchmarks.decision_tree_mnist`.
Use `--output results.json` to save hardware metadata, parity flags, accuracy,
and every timed sample. Standard 60,000 train / 10,000 test float32 split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.tree import DecisionTreeClassifier as SklearnTree

from benchmarks._harness import environment

DEFAULT_DEPTHS = ("8", "12", "none")
DEVICES = ("cpu", "gpu", "auto")


def _parse_depth(raw: str) -> int | None:
    if raw.lower() == "none":
        return None
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("depth must be a positive integer or 'none'")
    return value


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def load_mnist(train_rows: int = 60_000):
    X, y = fetch_openml(
        "mnist_784", version=1, return_X_y=True, as_frame=False, parser="liac-arff"
    )
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y.astype(np.int32))
    return X[:train_rows], X[train_rows:], y[:train_rows], y[train_rows:]


def _time_predict(model, query: np.ndarray, warmup: int, repeats: int):
    pred = None
    for _ in range(warmup):
        pred = np.asarray(model.predict(query))
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        pred = np.asarray(model.predict(query))
        samples.append((perf_counter_ns() - start) / 1e6)
    return samples, pred


def run_depth(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    max_depth: int | None,
    seed: int,
    native_repeats: int,
    sklearn_repeats: int,
    predict_repeats: int,
):
    from mlxlearn import config_context, get_last_backend_event
    from mlxlearn.tree import DecisionTreeClassifier

    params = {
        "criterion": "gini",
        "splitter": "best",
        "max_depth": max_depth,
        "random_state": seed,
    }
    fit_samples: dict[str, list[float]] = {}
    predict_samples: dict[str, list[float]] = {}
    warmup_fit_ms: dict[str, float] = {}
    quality: dict[str, dict] = {}
    predictions: dict[str, np.ndarray] = {}
    native_models: dict[str, DecisionTreeClassifier] = {}

    t0 = perf_counter_ns()
    sk_model = SklearnTree(**params).fit(X_train, y_train)
    warmup_fit_ms["sklearn"] = (perf_counter_ns() - t0) / 1e6
    sk_fits = []
    for _ in range(sklearn_repeats):
        t0 = perf_counter_ns()
        sk_model = SklearnTree(**params).fit(X_train, y_train)
        sk_fits.append((perf_counter_ns() - t0) / 1e6)
    fit_samples["sklearn"] = sk_fits
    predict_samples["sklearn"], sk_pred = _time_predict(
        sk_model, X_test, warmup=3, repeats=predict_repeats
    )
    predictions["sklearn"] = sk_pred
    quality["sklearn"] = {
        "test_accuracy": float(np.mean(sk_pred == y_test)),
        "correct": int(np.sum(sk_pred == y_test)),
        "node_count": int(sk_model.tree_.node_count),
        "depth": int(sk_model.get_depth()),
        "leaves": int(sk_model.get_n_leaves()),
        "backend": "sklearn",
    }

    for device in DEVICES:
        with config_context(device=device):
            t0 = perf_counter_ns()
            model = DecisionTreeClassifier(**params).fit(X_train, y_train)
            warmup_fit_ms[device] = (perf_counter_ns() - t0) / 1e6
            fits = []
            fit_event = None
            for _ in range(native_repeats):
                t0 = perf_counter_ns()
                model = DecisionTreeClassifier(**params).fit(X_train, y_train)
                fits.append((perf_counter_ns() - t0) / 1e6)
                fit_event = get_last_backend_event()
            pred_times, pred = _time_predict(
                model, X_test, warmup=3, repeats=predict_repeats
            )
            pred_event = get_last_backend_event()

        fit_samples[device] = fits
        predict_samples[device] = pred_times
        predictions[device] = pred
        native_models[device] = model
        quality[device] = {
            "test_accuracy": float(np.mean(pred == y_test)),
            "correct": int(np.sum(pred == y_test)),
            "node_count": int(model.tree_.node_count),
            "depth": int(model.get_depth()),
            "leaves": int(model.get_n_leaves()),
            "backend": getattr(model, "execution_backend_", device),
            "solver": fit_event.extra.get("solver") if fit_event is not None else None,
            "reason": fit_event.reason if fit_event is not None else None,
            "predict_backend": pred_event.backend if pred_event is not None else None,
            "prediction_agreement_with_sklearn": float(np.mean(pred == sk_pred)),
            "disagreements_with_sklearn": int(np.sum(pred != sk_pred)),
        }

    fit_medians = {k: statistics.median(v) for k, v in fit_samples.items()}
    pred_medians = {k: statistics.median(v) for k, v in predict_samples.items()}
    cpu_model, gpu_model = native_models["cpu"], native_models["gpu"]
    cpu_gpu_exact = bool(
        cpu_model.tree_._packed == gpu_model.tree_._packed
        and np.array_equal(cpu_model.tree_.value, gpu_model.tree_.value)
        and np.array_equal(predictions["cpu"], predictions["gpu"])
    )
    all_agree_sklearn = all(
        np.array_equal(predictions[dev], sk_pred) for dev in DEVICES
    )
    return {
        "case": f"mnist_depth_{'none' if max_depth is None else max_depth}",
        "max_depth": max_depth,
        "params": params,
        "warmup_fit_ms": warmup_fit_ms,
        "samples_ms": {"fit": fit_samples, "predict": predict_samples},
        "summary": {
            "fit": {
                "median_ms": fit_medians,
                "speedup_vs_sklearn": {
                    dev: fit_medians["sklearn"] / fit_medians[dev] for dev in DEVICES
                },
            },
            "predict": {
                "median_ms": pred_medians,
                "speedup_vs_sklearn": {
                    dev: pred_medians["sklearn"] / pred_medians[dev] for dev in DEVICES
                },
            },
        },
        "quality": quality,
        "exact_cpu_gpu_nodes_probabilities_and_labels": cpu_gpu_exact,
        "all_predictions_match_sklearn": bool(all_agree_sklearn),
        "exact_node_count_and_depth_vs_sklearn": all(
            quality[dev]["node_count"] == quality["sklearn"]["node_count"]
            and quality[dev]["depth"] == quality["sklearn"]["depth"]
            for dev in DEVICES
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--depth",
        action="append",
        help="Repeat to select max_depth values (positive int or 'none'). Default: 8, 12, none.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--sklearn-repeats", type=int, default=3)
    parser.add_argument("--predict-repeats", type=int, default=15)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.repeats, args.sklearn_repeats, args.predict_repeats) < 1:
        parser.error("repeat counts must be positive")

    depths = [_parse_depth(raw) for raw in (args.depth or DEFAULT_DEPTHS)]
    X_train, X_test, y_train, y_test = load_mnist()
    const_cols = int(np.sum(X_train.max(axis=0) == X_train.min(axis=0)))
    report = {
        "environment": environment(),
        "dataset": {
            "name": "mnist_784",
            "version": 1,
            "train_shape": list(X_train.shape),
            "test_shape": list(X_test.shape),
            "dtype": str(X_train.dtype),
            "classes": int(len(np.unique(y_train))),
            "value_range": [float(X_train.min()), float(X_train.max())],
            "constant_train_columns": const_cols,
            "train_x_sha256": _sha256_array(X_train),
            "test_x_sha256": _sha256_array(X_test),
            "train_y_sha256": _sha256_array(y_train),
            "test_y_sha256": _sha256_array(y_test),
        },
        "seed": args.seed,
        "repeats": args.repeats,
        "sklearn_repeats": args.sklearn_repeats,
        "predict_repeats": args.predict_repeats,
        "cases": [],
    }

    for depth in depths:
        result = run_depth(
            X_train,
            X_test,
            y_train,
            y_test,
            depth,
            args.seed,
            args.repeats,
            args.sklearn_repeats,
            args.predict_repeats,
        )
        report["cases"].append(result)
        fit_sp = result["summary"]["fit"]["speedup_vs_sklearn"]
        pred_sp = result["summary"]["predict"]["speedup_vs_sklearn"]
        acc_sk = result["quality"]["sklearn"]["test_accuracy"]
        acc_auto = result["quality"]["auto"]["test_accuracy"]
        print(
            f"{result['case']}: fit vs sklearn cpu={fit_sp['cpu']:.2f}x "
            f"gpu={fit_sp['gpu']:.2f}x auto={fit_sp['auto']:.2f}x | "
            f"pred cpu={pred_sp['cpu']:.2f}x gpu={pred_sp['gpu']:.2f}x "
            f"auto={pred_sp['auto']:.2f}x | acc={acc_auto:.4f}/{acc_sk:.4f} | "
            f"exact_cpu_gpu={result['exact_cpu_gpu_nodes_probabilities_and_labels']} "
            f"agree_sk={result['all_predictions_match_sklearn']}",
            flush=True,
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
