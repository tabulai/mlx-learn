"""Calibrate RandomForestClassifier's dense query layouts: sibling pairs vs preorder.

For each forest, both CPU plan layouts answer the same dense queries; outputs must
agree bit for bit. The script prints the forest's path statistics (the inputs of
the automatic layout rule in `_forest_query.h`), the layout the rule picks,
and both timings. With --metal it also times Metal against the CPU's automatic
layout, which sets `_METAL_MAX_PATH_DEPTH` and the row limit of
`_cpu_queries_faster` in `mlxlearn/ensemble/_forest.py`.

Run with:
    python -m benchmarks.random_forest_layout
    python -m benchmarks.random_forest_layout --case sparse-d5 --case md10:noisy-full --rows 1000
    python -m benchmarks.random_forest_layout --metal --case g:sparse --case onehot

Case names: "g:<case>" and "b:<case>" take the fixtures of random_forest_general
and random_forest; "md<depth>:<case>" caps max_depth of another case.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy.sparse as sp

from benchmarks import random_forest as rf_bench
from benchmarks import random_forest_general as rf_general
from benchmarks._harness import environment

DEFAULT_CASES = (
    # Deep, lopsided: sparse counts, one-hot categoricals.
    "g:sparse",
    "sparse-pos",
    "sparse-neg",
    "sparse-multi",
    "sparse-d3",
    "sparse-d5",
    "sparse-d10",
    "sparse-d20",
    "sparse-d30",
    "onehot",
    # Deep dense continuous data with uneven paths.
    "imbalanced",
    "imbalanced20",
    "noisy-full",
    "noisy-big",
    "b:large-full",
    "g:missing-gini",
    # Depth caps: even path lengths.
    "md6:g:sparse",
    "md10:g:sparse",
    "md16:g:sparse",
    "md8:sparse-neg",
    "md10:sparse-multi",
    "md8:sparse-d5",
    "md12:sparse-d20",
    "md14:sparse-d30",
    "md8:onehot",
    "md12:onehot",
    "md16:onehot",
    "md10:imbalanced",
    "md15:imbalanced",
    "md14:noisy-big",
    "md15:noisy-big",
    "md14:b:large-full",
    # Benchmark forests of moderate depth.
    "b:breast-cancer",
    "b:digits",
    "b:binary",
    "b:multiclass",
    "b:wide",
    "b:large-binary",
    "b:quantized",
    "g:entropy-binary",
    "g:entropy-multiclass",
    "g:entropy-digits",
    "g:entropy-quantized",
    "g:multi-output",
)


def _counts(rng, rows, features, density, seed, scale=5):
    X = sp.random(
        rows, features, density=density, format="csr", random_state=seed, dtype=np.float32
    )
    X.data = np.ceil(X.data * scale).astype(np.float32)
    return X


def fixture(case: str, seed: int = 42):
    """Return (train, dense query, labels, params) for a layout case."""
    if case.startswith("md"):
        cap, inner = case[2:].split(":", 1)
        train, query, labels, params = fixture(inner, seed)
        return train, query, labels, {**params, "max_depth": int(cap)}
    if case.startswith("g:"):
        train, query, labels, depth, criterion = rf_general.fixture(case[2:], seed)
        query = query.toarray() if sp.issparse(query) else query
        return train, query, labels, {"max_depth": depth, "criterion": criterion}
    if case.startswith("b:"):
        train, query, labels, _, depth = rf_bench.fixture(case[2:], seed)
        return train, query, labels, {"max_depth": depth}

    rng = np.random.default_rng(seed)
    if case in ("sparse-pos", "sparse-neg"):
        # Lopsided trees whose hot (zero) side is the left or the right child.
        X = _counts(rng, 30_000, 1000, 0.01, seed)
        y = ((X @ rng.normal(size=1000) + rng.normal(0, 0.5, 30_000)) > 0).astype(int)
        X = -X if case == "sparse-neg" else X
    elif case == "sparse-multi":
        X = _counts(rng, 30_000, 1000, 0.02, seed, scale=3)
        y = np.argmax(X @ rng.normal(size=(1000, 3)) + rng.normal(0, 0.5, (30_000, 3)), axis=1)
    elif case.startswith("sparse-d"):  # sparse counts at the given density in percent
        X = _counts(rng, 30_000, 500, float(case[8:]) / 100, seed)
        score = X @ rng.normal(size=500)
        y = ((score + rng.normal(0, 0.5, 30_000)) > np.median(score)).astype(int)
    elif case == "onehot":
        cats = rng.integers(0, 12, size=(30_000, 25))
        dense = np.zeros((30_000, 300), dtype=np.float32)
        for j in range(25):
            dense[np.arange(30_000), j * 12 + cats[:, j]] = 1
        logits = sum(rng.normal(size=12)[cats[:, j]] for j in range(25))
        y = (logits + rng.normal(0, 1, 30_000) > 0).astype(int)
        return dense[:20_000], dense[20_000:], y[:20_000], {"max_depth": None}
    elif case.startswith("imbalanced"):  # rare positive class, percent after the name
        from sklearn.datasets import make_classification

        share = float(case[10:] or 5) / 100
        X, y = make_classification(
            60_000, 20, n_informative=8, weights=[1 - share], flip_y=0.01, random_state=seed
        )
        X = X.astype(np.float32)
        return X[:40_000], X[40_000:], y[:40_000], {"max_depth": None}
    elif case in ("noisy-full", "noisy-big"):
        from sklearn.datasets import make_classification

        rows, train_rows = (60_000, 40_000) if case == "noisy-full" else (220_000, 200_000)
        X, y = make_classification(
            rows,
            20,
            n_informative=10,
            flip_y=0.3 if case == "noisy-full" else 0.4,
            random_state=seed,
        )
        X = X.astype(np.float32)
        return X[:train_rows], X[train_rows:], y[:train_rows], {"max_depth": None}
    else:
        raise SystemExit(f"unknown case {case}")
    dense = X.toarray()
    return sp.csr_matrix(dense[:20_000]), dense[20_000:], y[:20_000], {"max_depth": None}


def _median_ms(fn, repeats):
    fn()
    fn()
    times = []
    for _ in range(repeats):
        t0 = perf_counter_ns()
        fn()
        times.append((perf_counter_ns() - t0) / 1e6)
    return statistics.median(times)


def _plan(forest, layout):
    from mlxlearn.ensemble import _forest

    saved = _forest._LAYOUT_AUTO
    _forest._LAYOUT_AUTO = layout
    try:
        return _forest._query_plan(
            [e.tree_ for e in forest.estimators_],
            forest.n_features_in_,
            forest.n_outputs_,
            _forest._resolve_threads(forest.n_jobs),
            False,
        )
    finally:
        _forest._LAYOUT_AUTO = saved


def run_case(case, n_estimators, rows, repeats, metal):
    from mlxlearn.ensemble import RandomForestClassifier, _forest

    native = _forest._cpu_native
    train, query, labels, params = fixture(case)
    if rows:
        query = np.resize(query, (rows, query.shape[1]))
    query = np.ascontiguousarray(query, dtype=np.float32)
    forest = RandomForestClassifier(n_estimators=n_estimators, random_state=42, **params).fit(
        train, labels
    )
    threads = _forest._resolve_threads(forest.n_jobs)
    check = not np.isnan(query).any()
    siblings, pre = _plan(forest, 0), _plan(forest, 1)
    info = native.forest_plan_info(_plan(forest, 2))
    outputs = [
        [
            bytes(native.predict_forest(plan, query, mode, None, check, False, threads))
            for mode in (0, 1, 2)
        ]
        for plan in (siblings, pre)
    ]
    if outputs[0] != outputs[1]:
        raise AssertionError(f"{case}: layouts disagree")
    result = {
        "case": case,
        "query_shape": list(query.shape),
        "total_nodes": int(sum(e.tree_.node_count for e in forest.estimators_)),
        "path_depth": info["path_depth"],
        "minority_share": info["minority_share"],
        "depth_cv": info["depth_cv"],
        "auto": "preorder" if info["preorder"] else "siblings",
        "siblings_ms": _median_ms(
            lambda: native.predict_forest(siblings, query, 0, None, check, False, threads),
            repeats,
        ),
        "preorder_ms": _median_ms(
            lambda: native.predict_forest(pre, query, 0, None, check, False, threads), repeats
        ),
    }
    if metal:
        forest._forest_device = "gpu"
        result["metal_ms"] = _median_ms(lambda: forest.predict_proba(query), repeats)
        forest._forest_device = "cpu"
        result["cpu_auto_ms"] = _median_ms(lambda: forest.predict_proba(query), repeats)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", action="append")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--rows", type=int, default=0, help="Resize every query to this many rows.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--metal", action="store_true", help="Also time Metal against the CPU's choice."
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = {
        "environment": environment(),
        "n_estimators": args.n_estimators,
        "repeats": args.repeats,
        "rows": args.rows,
        "cases": [],
    }
    for case in args.case or DEFAULT_CASES:
        res = run_case(case, args.n_estimators, args.rows, args.repeats, args.metal)
        report["cases"].append(res)
        line = (
            f"{case:22s} q={res['query_shape'][0]:6d}x{res['query_shape'][1]:<5d} "
            f"depth={res['path_depth']:6.1f} minority={res['minority_share']:.2f} cv={res['depth_cv']:.2f} "
            f"auto={res['auto']:8s} siblings={res['siblings_ms']:8.2f}ms pre={res['preorder_ms']:8.2f}ms "
            f"siblings/pre={res['siblings_ms'] / res['preorder_ms']:5.2f}"
        )
        if args.metal:
            line += f" metal={res['metal_ms']:7.2f}ms cpu={res['cpu_auto_ms']:7.2f}ms"
        print(line, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
