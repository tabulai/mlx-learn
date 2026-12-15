"""Benchmark RandomForestRegressor and ExtraTreesRegressor against scikit-learn.

Every case trains the same forest with mlx-learn and scikit-learn, checks that
the trees are identical node for node (structure, thresholds, impurities and
node means, bit for bit), and that predictions equal scikit-learn's at one job,
where it adds the trees in order. The two libraries are timed in turn, one fit
and one prediction each per round, so that a warming machine slows both alike.

Run with:
    python -m benchmarks.forest_regression
    python -m benchmarks.forest_regression --estimator extra-trees --case sparse --repeats 3
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy.sparse as sp
from sklearn.datasets import load_diabetes, make_friedman1
from sklearn.ensemble import ExtraTreesRegressor as SklearnExtraTrees
from sklearn.ensemble import RandomForestRegressor as SklearnRandomForest

from benchmarks._harness import environment

# name: (rows, query_rows, features, max_depth, kind)
CASES = {
    "continuous": (20_000, 10_000, 16, None, "continuous"),
    "continuous-wide": (20_000, 10_000, 64, None, "continuous"),
    "depth-8": (100_000, 20_000, 16, 8, "continuous"),
    "quantized": (100_000, 20_000, 32, 10, "quantized"),
    "integer-target": (20_000, 10_000, 16, None, "integer-target"),
    "missing": (20_000, 10_000, 16, None, "missing"),
    "sparse": (20_000, 10_000, 500, None, "sparse"),
    "multi-output": (20_000, 10_000, 16, None, "multi-output"),
    "diabetes": (None, None, None, None, "diabetes"),
}
TREE_ARRAYS = (
    "children_left", "children_right", "feature", "threshold", "impurity",
    "n_node_samples", "weighted_n_node_samples", "value",
)


def fixture(case: str, seed: int):
    rows, qrows, features, depth, kind = CASES[case]
    rng = np.random.default_rng(seed)
    if kind == "diabetes":
        data = load_diabetes()
        return data.data[:342].astype(np.float32), data.data[342:], data.target[:342], depth
    total = rows + qrows
    if kind == "quantized":
        X = rng.integers(0, 16, size=(total, features)).astype(np.float32)
        y = X[:, 0] * 1.3 - X[:, 1] * 0.9 + X[:, 2] * X[:, 3] * 0.1 + rng.normal(0, 2.5, total)
        return X[:rows], X[rows:], y[:rows], depth
    if kind == "sparse":
        # Bag-of-words-like counts at 2% density. Regression forests try every
        # feature at every split by default, so this stays narrower than the
        # classifiers' sparse benchmark.
        X = sp.random(total, features, density=0.02, format="csr", random_state=seed, dtype=np.float32)
        X.data = np.ceil(X.data * 5).astype(np.float32)
        y = X @ rng.normal(size=features) + rng.normal(0, 0.5, total)
        return X[:rows], X[rows:], y[:rows], depth
    X, y = make_friedman1(n_samples=total, n_features=features, noise=1.0, random_state=seed)
    X = X.astype(np.float32)
    if kind == "integer-target":
        y = np.round(y * 10)
    if kind == "missing":
        X[rng.random(X.shape) < 0.1] = np.nan
    if kind == "multi-output":
        y = np.column_stack([y, np.sin(6 * X[:, 5]) + rng.normal(0, 0.2, total), X[:, 6] * X[:, 7]])
    return X[:rows], X[rows:], y[:rows], depth


def _fit_predict(ctor, params, train, target, query):
    model = ctor(**params)
    t0 = perf_counter_ns()
    model.fit(train, target)
    t1 = perf_counter_ns()
    prediction = model.predict(query)
    t2 = perf_counter_ns()
    return (t1 - t0) / 1e6, (t2 - t1) / 1e6, prediction, model


def _time_in_turn(variants, train, target, query, repeats):
    """Median fit and predict times of each ``(ctor, params)``, timed round robin after a warm-up round."""
    fits = [[] for _ in variants]
    predicts = [[] for _ in variants]
    last = [None] * len(variants)
    for r in range(repeats + 1):
        for i, (ctor, params) in enumerate(variants):
            fit_ms, predict_ms, prediction, model = _fit_predict(ctor, params, train, target, query)
            last[i] = (prediction, model)
            if r:
                fits[i].append(fit_ms)
                predicts[i].append(predict_ms)
    return [
        (statistics.median(fits[i]), statistics.median(predicts[i]), *last[i])
        for i in range(len(variants))
    ]


def _check(model, reference, query, prediction):
    """Return the node count after comparing every tree and the predictions."""
    nodes = 0
    for member, other in zip(model.estimators_, reference.estimators_, strict=True):
        for name in TREE_ARRAYS:
            np.testing.assert_array_equal(getattr(member.tree_, name), getattr(other.tree_, name), err_msg=name)
        nodes += member.tree_.node_count
    # scikit-learn adds the trees in order only when it uses one job.
    np.testing.assert_array_equal(prediction, reference.set_params(n_jobs=1).predict(query))
    return nodes


def run_case(estimator, case, n_estimators, seed, repeats, skip_sk1):
    from mlxlearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

    ours, theirs = {
        "random-forest": (RandomForestRegressor, SklearnRandomForest),
        "extra-trees": (ExtraTreesRegressor, SklearnExtraTrees),
    }[estimator]
    train, query, target, depth = fixture(case, seed)
    params = {"n_estimators": n_estimators, "max_depth": depth, "random_state": seed}
    (mlx_fit, mlx_predict, prediction, model), (sk_fit, sk_predict, _, reference) = _time_in_turn(
        [(ours, params), (theirs, {**params, "n_jobs": -1})], train, target, query, repeats
    )
    sk1_fit = float("nan")
    if not skip_sk1:
        sk1_fit = statistics.median(
            _fit_predict(theirs, {**params, "n_jobs": None}, train, target, query[:1])[0]
            for _ in range(max(1, repeats - 1))
        )
    nodes = _check(model, reference, query, prediction)
    return {
        "estimator": estimator,
        "case": case,
        "train_shape": list(train.shape),
        "max_depth": depth,
        "n_estimators": n_estimators,
        "nodes": nodes,
        "fit_ms": {"mlx": mlx_fit, "sk-all": sk_fit, "sk-1": sk1_fit},
        "predict_ms": {"mlx": mlx_predict, "sk-all": sk_predict},
        "trees_identical": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--estimator", choices=("random-forest", "extra-trees"), action="append")
    parser.add_argument("--case", choices=tuple(CASES), action="append")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-sk1", action="store_true", help="Skip slow single-thread sklearn.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = {"environment": environment(), "n_estimators": args.n_estimators, "seed": args.seed,
              "repeats": args.repeats, "cases": []}
    header = (f"{'estimator':13s} {'case':15s} {'shape':12s} | {'mlx':>8s} {'sk-all':>8s} {'sk-1':>9s} | "
              f"{'fit/all':>7s} {'fit/1':>6s} | {'prd mlx':>8s} {'prd sk':>8s} {'prd/sk':>6s} | {'nodes':>9s}")
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for estimator in args.estimator or ["random-forest", "extra-trees"]:
        for case in args.case or list(CASES):
            res = run_case(estimator, case, args.n_estimators, args.seed, args.repeats, args.skip_sk1)
            report["cases"].append(res)
            f, p = res["fit_ms"], res["predict_ms"]
            shape = f"{res['train_shape'][0]}x{res['train_shape'][1]}"
            print(
                f"{estimator:13s} {case:15s} {shape:12s} | {f['mlx']:7.1f}m {f['sk-all']:7.1f}m "
                f"{f['sk-1']:8.1f}m | {f['sk-all'] / f['mlx']:6.2f}x {f['sk-1'] / f['mlx']:5.1f}x | "
                f"{p['mlx']:7.1f}m {p['sk-all']:7.1f}m {p['sk-all'] / p['mlx']:5.1f}x | {res['nodes']:9d}",
                flush=True,
            )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
