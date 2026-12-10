"""Benchmark RandomForestClassifier on MNIST (mnist_784) against scikit-learn.

Run on an idle machine with `python -m benchmarks.random_forest_mnist`.
Uses the standard 60,000 train / 10,000 test float32 split matching
`benchmarks/decision_tree_mnist.py`.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier as SklearnRF

from benchmarks._harness import environment

DEFAULT_DEPTHS = ("8", "12", "none")
DEVICES = ("auto", "cpu", "gpu")


def _parse_depth(raw: str) -> int | None:
    if raw.lower() == "none":
        return None
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("depth must be a positive integer or 'none'")
    return value


def load_mnist(train_rows: int = 60_000):
    X, y = fetch_openml(
        "mnist_784", version=1, return_X_y=True, as_frame=False, parser="liac-arff"
    )
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y.astype(np.int32))
    return X[:train_rows], X[train_rows:], y[:train_rows], y[train_rows:]


def _time_inference(model, query: np.ndarray, warmup: int, repeats: int):
    pred = None
    proba = None
    for _ in range(warmup):
        pred = np.asarray(model.predict(query))
        proba = np.asarray(model.predict_proba(query))
    pred_ms, proba_ms = [], []
    for _ in range(repeats):
        t0 = perf_counter_ns()
        pred = np.asarray(model.predict(query))
        t1 = perf_counter_ns()
        proba = np.asarray(model.predict_proba(query))
        t2 = perf_counter_ns()
        pred_ms.append((t1 - t0) / 1e6)
        proba_ms.append((t2 - t1) / 1e6)
    return pred_ms, proba_ms, pred, proba


def run_depth(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    n_estimators: int,
    max_depth: int | None,
    seed: int,
    repeats: int,
    predict_repeats: int,
    include_sk1: bool,
):
    from mlxlearn import config_context, get_last_backend_event
    from mlxlearn.ensemble import RandomForestClassifier

    base_params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "random_state": seed,
    }
    fit_samples: dict[str, list[float]] = {}
    pred_samples: dict[str, list[float]] = {}
    proba_samples: dict[str, list[float]] = {}
    quality: dict[str, dict] = {}
    preds: dict[str, np.ndarray] = {}
    probas: dict[str, np.ndarray] = {}

    sk_variants = [("sk-all", {**base_params, "n_jobs": -1})]
    if include_sk1:
        sk_variants.append(("sk-1", {**base_params, "n_jobs": None}))

    for name, params in sk_variants:
        # 1 warmup + measured repeats (for sk-1 use 1 repeat to keep wall time reasonable)
        n_rep = repeats if name == "sk-all" else 1
        sk_model = SklearnRF(**params).fit(X_train, y_train)
        times = []
        for _ in range(n_rep):
            t0 = perf_counter_ns()
            sk_model = SklearnRF(**params).fit(X_train, y_train)
            times.append((perf_counter_ns() - t0) / 1e6)
        fit_samples[name] = times
        p_ms, prb_ms, pred, proba = _time_inference(
            sk_model, X_test, warmup=1, repeats=predict_repeats
        )
        pred_samples[name] = p_ms
        proba_samples[name] = prb_ms
        preds[name] = pred
        probas[name] = proba
        quality[name] = {
            "test_accuracy": float(np.mean(pred == y_test)),
            "total_nodes": int(sum(e.tree_.node_count for e in sk_model.estimators_)),
        }

    ref_pred = preds["sk-all"]
    ref_proba = probas["sk-all"]

    for dev in DEVICES:
        name = f"mlx-{dev}"
        with config_context(device=dev):
            model = RandomForestClassifier(**base_params).fit(X_train, y_train)
            times = []
            fit_event = None
            for _ in range(repeats):
                t0 = perf_counter_ns()
                model = RandomForestClassifier(**base_params).fit(X_train, y_train)
                times.append((perf_counter_ns() - t0) / 1e6)
                fit_event = get_last_backend_event()
            p_ms, prb_ms, pred, proba = _time_inference(
                model, X_test, warmup=1, repeats=predict_repeats
            )
            pred_event = get_last_backend_event()
        fit_samples[name] = times
        pred_samples[name] = p_ms
        proba_samples[name] = prb_ms
        preds[name] = pred
        probas[name] = proba
        quality[name] = {
            "test_accuracy": float(np.mean(pred == y_test)),
            "total_nodes": int(sum(e.tree_.node_count for e in model.estimators_)),
            "fit_backend": fit_event.backend if fit_event else None,
            "fit_solver": fit_event.extra.get("solver") if fit_event else None,
            "predict_backend": pred_event.backend if pred_event else None,
            "prediction_agreement": float(np.mean(pred == ref_pred)),
            "max_proba_diff": float(np.max(np.abs(proba - ref_proba))),
        }

    fit_med = {k: statistics.median(v) for k, v in fit_samples.items()}
    pred_med = {k: statistics.median(v) for k, v in pred_samples.items()}
    proba_med = {k: statistics.median(v) for k, v in proba_samples.items()}
    return {
        "case": f"mnist_depth_{'none' if max_depth is None else max_depth}",
        "max_depth": max_depth,
        "n_estimators": n_estimators,
        "fit_median_ms": fit_med,
        "predict_median_ms": pred_med,
        "predict_proba_median_ms": proba_med,
        "quality": quality,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth", action="append", help="Repeat for depths, e.g. --depth 8 --depth none")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--predict-repeats", type=int, default=5)
    parser.add_argument("--skip-sk1", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    depths = [_parse_depth(d) for d in (args.depth or DEFAULT_DEPTHS)]
    print("Loading MNIST (60,000 train / 10,000 test x 784)...", flush=True)
    X_train, X_test, y_train, y_test = load_mnist()

    hdr = (
        f"{'depth':6s} | {'mlx-auto':>8s} {'mlx-cpu':>8s} {'mlx-gpu':>8s} {'sk-all':>8s} {'sk-1':>9s} "
        f"| {'fit/all':>7s} {'fit/1':>7s} | {'pred_mx':>7s} {'pred_sk':>7s} {'prd/sk':>6s} "
        f"| {'acc':>6s} {'pdiff':>7s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    results = []
    for d in depths:
        res = run_depth(
            X_train,
            X_test,
            y_train,
            y_test,
            args.n_estimators,
            d,
            args.seed,
            args.repeats,
            args.predict_repeats,
            not args.skip_sk1,
        )
        results.append(res)
        fm = res["fit_median_ms"]
        pm = res["predict_median_ms"]
        q = res["quality"]["mlx-auto"]
        sk1_f = fm.get("sk-1", float("nan"))
        sk_p = min(pm["sk-all"], pm["sk-1"]) if "sk-1" in pm else pm["sk-all"]
        d_str = "none" if d is None else str(d)
        print(
            f"{d_str:6s} | {fm['mlx-auto']:7.1f}m {fm['mlx-cpu']:7.1f}m {fm['mlx-gpu']:7.1f}m "
            f"{fm['sk-all']:7.1f}m {sk1_f:8.1f}m | {fm['sk-all']/fm['mlx-auto']:6.2f}x "
            f"{sk1_f/fm['mlx-auto']:6.1f}x | {pm['mlx-auto']:6.2f}m {sk_p:6.2f}m {sk_p/pm['mlx-auto']:5.2f}x "
            f"| {q['test_accuracy']*100:5.2f}% {q['max_proba_diff']:.1e}",
            flush=True,
        )

    if args.output:
        report = {"environment": environment(), "results": results}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
