"""Compare exact and fast regression-tree fits and predictions with sklearn.

Run from the repo root with each checkout's native extensions built in place.
    python -m benchmarks.tree_regression --baseline-src ../main/src --output timings.json
Use --prior-src for a third build, for example a branch before a rebase.
Use --paired to repeat with only the two local builds, alternating their order.
"""

import argparse
import hashlib
import itertools
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

NAMES = [
    "DecisionTreeRegressor",
    "ExtraTreeRegressor",
    "RandomForestRegressor",
    "ExtraTreesRegressor",
]
FIELDS = [
    "children_left",
    "children_right",
    "feature",
    "threshold",
    "impurity",
    "n_node_samples",
    "weighted_n_node_samples",
    "value",
    "missing_go_to_left",
]


def data(name, seed):
    import numpy as np
    from sklearn.datasets import make_regression

    if name in ("make_regression", "float64", "repeated"):
        x, y, coef = make_regression(
            n_samples=20000,
            n_features=16,
            n_informative=10,
            noise=0.0,
            coef=True,
            random_state=seed,
        )
        q = np.random.default_rng(seed + 1).normal(size=(10000, 16))
        yq = q @ coef
        if name == "repeated":
            y[:8000] = 0.0
        if name != "float64":
            x, q = x.astype(np.float32), q.astype(np.float32)
        return x, q, y, yq, None
    from benchmarks.forest_regression import fixture

    return fixture(name, seed)


def fingerprint(model, prediction):
    import numpy as np

    h = hashlib.sha256()
    count = 0
    for est in getattr(model, "estimators_", (model,)):
        t = est.tree_
        count += t.node_count
        for field in FIELDS:
            a = getattr(t, field)
            if field == "missing_go_to_left":
                a = a[t.children_left != -1]
            h.update(np.ascontiguousarray(a, dtype=np.float64 if a.dtype.kind == "f" else np.int64))
    return {
        "nodes": count,
        "tree_hash": h.hexdigest(),
        "prediction_hash": hashlib.sha256(np.ascontiguousarray(prediction)).hexdigest(),
    }


def worker():
    from contextlib import nullcontext

    import numpy as np
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.metrics import r2_score
    from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

    src = os.environ.get("TREE_BENCH_SRC")
    if src:
        import mlxlearn
        from mlxlearn._kernels import _forest_cpu_native
        from mlxlearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
        from mlxlearn.ensemble._forest_regression import (
            _ForestExtraRegressionTree,
            _ForestRegressionTree,
        )

        DecisionTreeRegressor, ExtraTreeRegressor = (
            _ForestRegressionTree,
            _ForestExtraRegressionTree,
        )
        assert Path(_forest_cpu_native.__file__).resolve().is_relative_to(Path(src).resolve())
    constructors = [
        DecisionTreeRegressor,
        ExtraTreeRegressor,
        RandomForestRegressor,
        ExtraTreesRegressor,
    ]
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "sklearn": sklearn.__version__,
                "cpus": os.cpu_count(),
            }
        ),
        flush=True,
    )
    prev = None
    for line in sys.stdin:
        name, i, mode, seed, trees, verify = json.loads(line)
        if prev != (name, seed):
            x, q, y, yq, depth = data(name, seed)
            prev = (name, seed)
        kwargs = {"random_state": seed, "max_depth": depth}
        if i > 1:
            kwargs.update(n_estimators=trees, n_jobs=-1)
        context = mlxlearn.config_context(exact_parity=mode == "exact") if src else nullcontext()
        with context:
            est = constructors[i](**kwargs)
            t = perf_counter_ns()
            est.fit(x, y)
            fit = perf_counter_ns() - t
            solver = mlxlearn.get_last_backend_event().extra["solver"] if src else "sklearn"
            if src and mode == "fast":
                assert solver.endswith("-order-free")
            t = perf_counter_ns()
            pred = est.predict(q)
            first = perf_counter_ns() - t
            t = perf_counter_ns()
            pred2 = est.predict(q)
            warm = perf_counter_ns() - t
        row = {"fit_ms": fit / 1e6, "first_ms": first / 1e6, "warm_ms": warm / 1e6}
        if verify:
            # sklearn sums parallel forest predictions in completion order.
            # Compare with its serial reduction outside the timed region.
            ordered = est.set_params(n_jobs=1).predict(q) if i > 1 and not src else pred
            np.testing.assert_allclose(pred, ordered, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(pred2, ordered, rtol=1e-12, atol=1e-12)
            row.update(
                fingerprint(est, ordered),
                r2=float(r2_score(yq, ordered)),
                solver=solver,
                shape=list(x.shape),
                dtype=str(x.dtype),
                query_rows=q.shape[0],
                params=kwargs,
            )
        print(json.dumps(row), flush=True)
        del est


def round_order(builds, index, paired=False):
    """Balance build order within each mode over two or six measured rounds."""
    orders = list(itertools.permutations(builds))
    order = orders[index % len(orders)]
    exact = [key + "_exact" for key in order]
    fast = [key + "_fast" for key in reversed(order)]
    if paired:
        # Alternate the builds on each round and flip the two modes every
        # other round. Four rounds give every configuration every position.
        return exact + fast if (index // 2) % 2 == 0 else fast + exact
    # Keep comparable fits adjacent. Rotate the three groups so each gets
    # the same number of first, middle and last positions over six rounds.
    groups = [exact, fast, ["sklearn"]]
    start = index % len(groups)
    return list(itertools.chain.from_iterable(groups[start:] + groups[:start]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-src", type=Path, required=True)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--prior-src", type=Path)
    comparison.add_argument(
        "--paired", action="store_true", help="compare both modes to baseline without sklearn"
    )
    parser.add_argument("--src", type=Path, default=Path("src"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--cases", nargs="+", default=["make_regression"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--single-only", action="store_true")
    args = parser.parse_args()
    if min(args.repeats, args.trees) < 1:
        parser.error("repeats and trees must be positive")
    workers = {}
    report = {
        "repeats": args.repeats,
        "seed": args.seed,
        "trees": args.trees,
        "warmups": 1,
        "verification": "warmup",
        "results": [],
    }
    try:
        for key, src in [
            ("sklearn", None),
            ("main", args.baseline_src),
            ("prior", args.prior_src),
            ("combined", args.src),
        ]:
            if (key == "prior" and src is None) or (key == "sklearn" and args.paired):
                continue
            env = os.environ.copy()
            env.pop("TREE_BENCH_SRC", None)
            env["PYTHONPATH"] = str(Path.cwd())
            if src:
                env["TREE_BENCH_SRC"] = str(src.resolve())
                env["PYTHONPATH"] = str(src.resolve()) + os.pathsep + env["PYTHONPATH"]
            p = subprocess.Popen(
                [sys.executable, "-u", __file__, "--worker"],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            workers[key] = p
            report["environment"] = json.loads(p.stdout.readline())
        builds = [key for key in workers if key != "sklearn"]
        labels = round_order(builds, 0, args.paired)
        exact_reference = "main_exact" if args.paired else "sklearn"
        if args.paired:
            report["exact_reference"] = exact_reference
        for case in args.cases:
            for i, est in enumerate(NAMES[:2] if args.single_only else NAMES):
                samples = {k: [] for k in labels}
                checks = {}
                for rnd in range(args.repeats + 1):
                    for k in round_order(builds, rnd - 1 + i, args.paired):
                        key, _, mode = k.partition("_")
                        p = workers[key]
                        print(
                            json.dumps([case, i, mode, args.seed, args.trees, rnd == 0]),
                            file=p.stdin,
                            flush=True,
                        )
                        line = p.stdout.readline()
                        if not line:
                            raise RuntimeError(f"Worker {k} exited on {case} {est}")
                        res = json.loads(line)
                        if rnd:
                            samples[k].append(
                                {f: res.pop(f) for f in ("fit_ms", "first_ms", "warm_ms")}
                            )
                        else:
                            # Hash a complete warm-up fit. Expanding all the tree
                            # arrays between timed fits would perturb the next build.
                            checks[k] = res
                med = {
                    k: {m: statistics.median(v[m] for v in group) for m in group[0]}
                    for k, group in samples.items()
                }
                match = {
                    k: all(
                        checks[k][m]
                        == checks["main_fast" if k.endswith("_fast") else exact_reference][m]
                        for m in ("prediction_hash", "tree_hash")
                    )
                    for k in labels
                }
                print(
                    case,
                    est,
                    {k: round(d["fit_ms"], 3) for k, d in med.items()},
                    [k for k in match if not match[k]],
                    flush=True,
                )
                report["results"].append(
                    {
                        "case": case,
                        "estimator": est,
                        "median": med,
                        "match": match,
                        "checks": checks,
                        "samples": samples,
                    }
                )
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        for p in workers.values():
            p.stdin.close()
            p.wait()
            p.stdout.close()
    if any(
        not r["match"][k] for r in report["results"] for k in ("combined_exact", "combined_fast")
    ):
        raise SystemExit("Tree state or predictions differed from the reference. See the report.")


if __name__ == "__main__":
    worker() if "--worker" in sys.argv else main()
