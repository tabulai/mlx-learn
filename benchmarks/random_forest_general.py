"""Benchmark RandomForestClassifier entropy, missing-value, sparse and multi-output fits.

Every case trains the same forest with mlx-learn and scikit-learn and checks that
both produce the same class probabilities. The sparse case also times dense
queries (the CSR query rows densified), which walk its deep trees on the CPU.

Run with:
    python -m benchmarks.random_forest_general
    python -m benchmarks.random_forest_general --case sparse --case multi-output --repeats 3
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy.sparse as sp
from sklearn.datasets import load_digits, make_classification
from sklearn.ensemble import RandomForestClassifier as SklearnRF

from benchmarks._harness import environment

# name: (rows, query_rows, features, classes, max_depth, criterion, kind)
CASES = {
    "entropy-binary": (20_000, 10_000, 16, 2, 8, "entropy", "continuous"),
    "entropy-multiclass": (20_000, 10_000, 32, 4, None, "entropy", "continuous"),
    "entropy-digits": (None, None, None, None, None, "entropy", "digits"),
    "entropy-quantized": (100_000, 20_000, 64, 4, 10, "entropy", "quantized"),
    "missing-gini": (20_000, 10_000, 16, 2, None, "gini", "missing"),
    "missing-entropy": (20_000, 10_000, 32, 4, None, "entropy", "missing"),
    "sparse": (20_000, 10_000, 2_000, 2, None, "gini", "sparse"),
    "multi-output": (20_000, 10_000, 32, 4, None, "gini", "multi-output"),
}


def fixture(case: str, seed: int):
    rows, qrows, features, classes, depth, criterion, kind = CASES[case]
    rng = np.random.default_rng(seed)
    if kind == "digits":
        X, y = load_digits(return_X_y=True)
        X = X.astype(np.float32)
        return X[:1350], X[1350:], y[:1350], depth, criterion
    total = rows + qrows
    if kind == "quantized":
        X = rng.integers(0, 16, size=(total, features)).astype(np.float32)
        score = X[:, 0] * 1.3 - X[:, 1] * 0.9 + X[:, 2] * 0.7 - X[:, 3] * 1.1 + rng.normal(0, 2.5, total)
        y = np.digitize(score, np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1]))
        return X[:rows], X[rows:], y[:rows], depth, criterion
    if kind == "sparse":
        # Bag-of-words-like counts at 1% density.
        X = sp.random(total, features, density=0.01, format="csr", random_state=seed, dtype=np.float32)
        X.data = np.ceil(X.data * 5).astype(np.float32)
        weights = rng.normal(size=features)
        score = X @ weights + rng.normal(0, 0.5, total)
        y = (score > np.median(score)).astype(int)
        return X[:rows], X[rows:], y[:rows], depth, criterion
    X, y = make_classification(
        n_samples=total,
        n_features=features,
        n_informative=min(max(classes * 2, features // 2), 24),
        n_classes=classes,
        random_state=seed,
    )
    X = X.astype(np.float32)
    if kind == "missing":
        X[rng.random(X.shape) < 0.1] = np.nan
    if kind == "multi-output":
        y = np.column_stack([y, (X[:, 0] > 0).astype(int), np.digitize(X[:, 1], [-1.0, 0.0, 1.0])])
    return X[:rows], X[rows:], y[:rows], depth, criterion


def _time_dense_queries(model, query, repeats):
    """Median predict_proba time of an already fitted forest on dense rows."""
    times = []
    for r in range(repeats + 1):
        t0 = perf_counter_ns()
        model.predict_proba(query)
        t1 = perf_counter_ns()
        if r:
            times.append((t1 - t0) / 1e6)
    return statistics.median(times)


def _time(ctor, params, train, labels, query, repeats, device=None):
    import mlxlearn

    fits, probas = [], []
    model = None
    for r in range(repeats + 1):
        model = ctor(**params)
        if device is not None:
            with mlxlearn.config_context(device=device):
                t0 = perf_counter_ns()
                model.fit(train, labels)
                t1 = perf_counter_ns()
                proba = model.predict_proba(query)
                t2 = perf_counter_ns()
        else:
            t0 = perf_counter_ns()
            model.fit(train, labels)
            t1 = perf_counter_ns()
            proba = model.predict_proba(query)
            t2 = perf_counter_ns()
        if r:
            fits.append((t1 - t0) / 1e6)
            probas.append((t2 - t1) / 1e6)
    return statistics.median(fits), statistics.median(probas), proba, model


def run_case(case, n_estimators, seed, repeats, skip_sk1):
    from mlxlearn.ensemble import RandomForestClassifier as MlxRF

    train, query, labels, depth, criterion = fixture(case, seed)
    params = {"n_estimators": n_estimators, "max_depth": depth, "random_state": seed, "criterion": criterion}
    mlx_fit, mlx_proba, p_mlx, mlx_model = _time(MlxRF, params, train, labels, query, repeats, "auto")
    sk_fit, sk_proba, p_sk, sk_model = _time(SklearnRF, {**params, "n_jobs": -1}, train, labels, query, repeats)
    sk1_fit = float("nan")
    if not skip_sk1:
        sk1_fit, _, _, _ = _time(SklearnRF, {**params, "n_jobs": None}, train, labels, query, max(1, repeats - 1))
    dense_ms = None
    if sp.issparse(query):
        dense = query.toarray()
        dense_ms = {"mlx-auto": _time_dense_queries(mlx_model, dense, repeats),
                    "sk-all": _time_dense_queries(sk_model, dense, repeats)}
        np.testing.assert_allclose(mlx_model.predict_proba(dense), sk_model.predict_proba(dense), atol=1e-12)
    if isinstance(p_sk, list):
        diff = max(float(np.max(np.abs(a - b))) for a, b in zip(p_mlx, p_sk, strict=True))
    else:
        diff = float(np.max(np.abs(p_mlx - p_sk)))
    return {
        "case": case,
        "train_shape": list(train.shape),
        "criterion": criterion,
        "max_depth": depth,
        "n_estimators": n_estimators,
        "fit_ms": {"mlx-auto": mlx_fit, "sk-all": sk_fit, "sk-1": sk1_fit},
        "predict_proba_ms": {"mlx-auto": mlx_proba, "sk-all": sk_proba},
        **({"predict_proba_dense_ms": dense_ms} if dense_ms else {}),
        "max_proba_diff": diff,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=tuple(CASES), action="append")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-sk1", action="store_true", help="Skip slow single-thread sklearn.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = {"environment": environment(), "n_estimators": args.n_estimators, "seed": args.seed,
              "repeats": args.repeats, "cases": []}
    header = (f"{'case':19s} {'shape':12s} | {'mlx':>8s} {'sk-all':>8s} {'sk-1':>9s} | {'fit/all':>7s} "
              f"{'fit/1':>6s} | {'prb mlx':>8s} {'prb sk':>8s} {'prb/sk':>6s} | {'pdiff':>7s}")
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for case in args.case or list(CASES):
        res = run_case(case, args.n_estimators, args.seed, args.repeats, args.skip_sk1)
        report["cases"].append(res)
        f, p = res["fit_ms"], res["predict_proba_ms"]
        shape = f"{res['train_shape'][0]}x{res['train_shape'][1]}"
        print(
            f"{case:19s} {shape:12s} | {f['mlx-auto']:7.1f}m {f['sk-all']:7.1f}m {f['sk-1']:8.1f}m | "
            f"{f['sk-all'] / f['mlx-auto']:6.2f}x {f['sk-1'] / f['mlx-auto']:5.1f}x | "
            f"{p['mlx-auto']:7.1f}m {p['sk-all']:7.1f}m {p['sk-all'] / p['mlx-auto']:5.1f}x | "
            f"{res['max_proba_diff']:.1e}",
            flush=True,
        )
        if "predict_proba_dense_ms" in res:
            d = res["predict_proba_dense_ms"]
            print(f"{'':19s} dense queries: mlx {d['mlx-auto']:.1f}m sk {d['sk-all']:.1f}m "
                  f"{d['sk-all'] / d['mlx-auto']:.1f}x", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
