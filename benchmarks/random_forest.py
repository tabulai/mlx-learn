"""Benchmark RandomForestClassifier or ExtraTreesClassifier against scikit-learn.

Run with:
    python -m benchmarks.random_forest
    python -m benchmarks.random_forest --case large-binary --case quantized --repeats 3
    python -m benchmarks.random_forest --estimator extra-trees --skip-sk1
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split

from benchmarks._harness import environment

ESTIMATORS = {"random-forest": RandomForestClassifier, "extra-trees": ExtraTreesClassifier}

SYNTHETIC = {
    # (train_rows, query_rows, features, classes, max_depth, levels)
    "binary": (20_000, 10_000, 16, 2, 8, None),
    "multiclass": (20_000, 10_000, 32, 4, None, None),
    "wide": (10_000, 10_000, 128, 2, 10, None),
    "large-binary": (100_000, 20_000, 32, 2, 12, None),
    "large-full": (100_000, 20_000, 32, 2, None, None),
    "large-wide": (100_000, 20_000, 128, 2, 12, None),
    "quantized": (100_000, 20_000, 64, 4, 10, 16),
    "huge-multi": (400_000, 50_000, 54, 7, 14, None),
}
CASES = ("breast-cancer", "digits", *SYNTHETIC)


def fixture(case: str, seed: int):
    if case == "digits":
        X, y = load_digits(return_X_y=True)
        X = np.ascontiguousarray(X, dtype=np.float32)
        tr, te, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
        return np.ascontiguousarray(tr), np.ascontiguousarray(te), ytr, yte, None
    if case == "breast-cancer":
        X, y = load_breast_cancer(return_X_y=True)
        X = np.ascontiguousarray(X, dtype=np.float32)
        tr, te, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
        return np.ascontiguousarray(tr), np.ascontiguousarray(te), ytr, yte, None

    rows, qrows, features, classes, depth, levels = SYNTHETIC[case]
    if levels is not None:
        rng = np.random.default_rng(seed)
        total = rows + qrows
        X = rng.integers(0, levels, size=(total, features), dtype=np.int16).astype(np.float32)
        score = (
            X[:, 0] * 1.3
            - X[:, 1] * 0.9
            + X[:, 2] * 0.7
            - X[:, 3] * 1.1
            + rng.normal(0.0, 2.5, size=total)
        )
        qs = np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1])
        y = np.digitize(score, qs).astype(np.int32)
        return X[:rows], X[rows:], y[:rows], y[rows:], depth

    X, y = make_classification(
        n_samples=rows + qrows,
        n_features=features,
        n_informative=min(max(classes * 2, features // 2), 24),
        n_redundant=min(4, max(0, features - max(classes * 2, features // 2) - 2)),
        n_classes=classes,
        n_clusters_per_class=1 if classes > 4 else 2,
        random_state=seed,
    )
    X = np.ascontiguousarray(X, dtype=np.float32)
    return X[:rows], X[rows:], y[:rows], y[rows:], depth


def _bench_variant(name, ctor, dev, params, train, labels, query, repeats):
    import mlxlearn

    timings = {"fit": [], "predict": [], "predict_proba": []}
    last_pred = None
    last_proba = None
    solver = name
    for r in range(repeats + 1):
        model = ctor(**params)
        ctx = mlxlearn.config_context(device=dev) if dev is not None else None
        if ctx is not None:
            ctx.__enter__()
        try:
            t0 = perf_counter_ns()
            model.fit(train, labels)
            t1 = perf_counter_ns()
            pred = np.asarray(model.predict(query))
            t2 = perf_counter_ns()
            proba = np.asarray(model.predict_proba(query))
            t3 = perf_counter_ns()
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)

        if r > 0:
            timings["fit"].append((t1 - t0) / 1e6)
            timings["predict"].append((t2 - t1) / 1e6)
            timings["predict_proba"].append((t3 - t2) / 1e6)
        if r == repeats:
            last_pred = pred
            last_proba = proba
            if dev is not None:
                ev = next(
                    (
                        e
                        for e in reversed(mlxlearn.get_backend_diagnostics())
                        if e.estimator == ctor.__name__ and e.operation == "fit"
                    ),
                    None,
                )
                solver = ev.extra.get("solver", model.execution_backend_) if ev else model.execution_backend_

    return {
        "median_ms": {k: statistics.median(v) for k, v in timings.items()},
        "samples_ms": timings,
        "solver": solver,
        "pred": last_pred,
        "proba": last_proba,
    }


def run_case(
    case: str, n_estimators: int, seed: int, repeats: int, include_gpu: bool, skip_sk1: bool,
    estimator: str = "random-forest",
):
    from mlxlearn import ensemble
    from mlxlearn.exceptions import UnsupportedInputError

    reference = ESTIMATORS[estimator]
    classifier = getattr(ensemble, reference.__name__)
    train, query, labels, target, depth = fixture(case, seed)
    base_params = {"n_estimators": n_estimators, "max_depth": depth, "random_state": seed}
    variants = [
        ("mlx-auto", classifier, "auto", base_params),
        ("mlx-cpu", classifier, "cpu", base_params),
    ]
    if include_gpu:
        variants.append(("mlx-gpu", classifier, "gpu", base_params))
    variants.append(("sk-all", reference, None, {**base_params, "n_jobs": -1}))
    if not skip_sk1:
        variants.append(("sk-1", reference, None, {**base_params, "n_jobs": None}))

    results = {}
    for name, ctor, dev, params in variants:
        try:
            results[name] = _bench_variant(name, ctor, dev, params, train, labels, query, repeats)
        except UnsupportedInputError:
            # Explicit Metal training accepts only a subset of ExtraTrees inputs.
            if estimator != "extra-trees" or dev != "gpu":
                raise

    ref_proba = results["sk-all"]["proba"]
    ref_pred = results["sk-all"]["pred"]
    max_pdiff = float(np.max(np.abs(results["mlx-auto"]["proba"] - ref_proba)))
    agree = float(np.mean(results["mlx-auto"]["pred"] == ref_pred))

    summary = {
        "case": case,
        "train_shape": list(train.shape),
        "query_rows": len(query),
        "classes": int(len(np.unique(labels))),
        "max_depth": depth,
        "n_estimators": n_estimators,
        "medians_ms": {k: v["median_ms"] for k, v in results.items()},
        "solvers": {k: v["solver"] for k, v in results.items()},
        "max_proba_diff": max_pdiff,
        "prediction_agreement": agree,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--estimator", choices=ESTIMATORS, default="random-forest")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--skip-sk1", action="store_true", help="Skip slow single-thread sklearn.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    cases = args.case or list(CASES)
    report = {
        "environment": environment(),
        "n_estimators": args.n_estimators,
        "seed": args.seed,
        "repeats": args.repeats,
        "cases": [],
    }
    if args.estimator != "random-forest":
        report["estimator"] = ESTIMATORS[args.estimator].__name__
        print(report["estimator"], flush=True)
    hdr = (
        f"{'case':14s} {'shape':14s} | {'mlx-cpu':>8s} {'mlx-gpu':>8s} {'sk-all':>8s} {'sk-1':>9s} "
        f"| {'fit/all':>7s} {'fit/1':>7s} | {'prb_mx':>7s} {'prb_sk':>7s} {'prb/sk':>7s} | {'pdiff':>7s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for case in cases:
        res = run_case(
            case, args.n_estimators, args.seed, args.repeats, not args.no_gpu, args.skip_sk1,
            estimator=args.estimator,
        )
        report["cases"].append(res)
        m = res["medians_ms"]
        cpu_f = m["mlx-cpu"]["fit"]
        gpu_f = m["mlx-gpu"]["fit"] if "mlx-gpu" in m else float("nan")
        auto_f = m["mlx-auto"]["fit"]
        sk_all_f = m["sk-all"]["fit"]
        sk_1_f = m["sk-1"]["fit"] if "sk-1" in m else float("nan")
        prb_mx = m["mlx-auto"]["predict_proba"]
        prb_sk = min(m["sk-all"]["predict_proba"], m["sk-1"]["predict_proba"]) if "sk-1" in m else m["sk-all"]["predict_proba"]
        shape_s = f"{res['train_shape'][0]}x{res['train_shape'][1]}"
        print(
            f"{case:14s} {shape_s:14s} | {cpu_f:7.1f}m {gpu_f:7.1f}m {sk_all_f:7.1f}m {sk_1_f:8.1f}m "
            f"| {sk_all_f/auto_f:6.2f}x {sk_1_f/auto_f:6.1f}x | {prb_mx:6.2f}m {prb_sk:6.2f}m {prb_sk/prb_mx:6.2f}x | {res['max_proba_diff']:.1e}",
            flush=True,
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
