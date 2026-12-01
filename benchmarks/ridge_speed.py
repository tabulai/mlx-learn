"""Time public Ridge.fit on matching inputs. Run with python -m benchmarks.ridge_speed."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np


@dataclass(frozen=True)
class Case:
    rows: int
    features: int
    targets: int = 1
    per_target: bool = False
    weighted: bool = False
    correlated: bool = False
    dataset: str = ""


CASES = {
    "diabetes": Case(350, 10, dataset="diabetes"),
    "small": Case(256, 16),
    "mid": Case(8_192, 64),
    "tall": Case(256_000, 128),
    "large": Case(65_536, 512),
    "highdim": Case(32_768, 1_024),
    "wide": Case(512, 4_096),
    "tall2048": Case(16_384, 2_048),
    "tall4096": Case(16_384, 4_096),
    "tall8192": Case(32_768, 8_192),
    "wide32768": Case(8_192, 32_768),
    "wide8192": Case(2_048, 8_192),
    "wide16384": Case(4_096, 16_384),
    "square": Case(2_048, 2_048),
    "weighted": Case(32_768, 128, 8, weighted=True),
    "correlated": Case(8_192, 512, correlated=True),
    "shared": Case(4_096, 1_024, 32),
    "penalties": Case(4_096, 1_024, 32, per_target=True),
    "penalties64": Case(8_192, 2_048, 64, per_target=True),
    "penalties-wide": Case(1_024, 4_096, 32, per_target=True),
}


# Housing uses the standard sklearn cache. Keep these workloads opt-in so a
# clean benchmark installation can run the default panel without a download.
OPTIONAL_CASES = {
    "fashion-inpainting": Case(60_000, 720, dataset="fashion-inpainting"),
    "housing": Case(16_384, 8, dataset="housing"),
    "housing-rff": Case(16_384, 4_096, dataset="housing-rff"),
}


def real_inputs(case, dtype, seed):
    from sklearn.datasets import fetch_california_housing, load_diabetes

    if case.dataset == "fashion-inpainting":
        # The optional input is the standard 70,000 Fashion-MNIST images in
        # OpenML order, uint8, shape (70000, 784) or (70000, 28, 28).
        images = np.load(os.environ["RIDGE_FASHION_NPY"], mmap_mode="r").reshape(-1, 784)
        mask = np.ones((28, 28), dtype=bool)
        mask[10:18, 10:18] = False
        order = np.random.default_rng(seed).permutation(len(images))
        train, test = order[:case.rows], order[case.rows:case.rows + 64]
        def features(rows):
            values = images[rows]
            x = np.ascontiguousarray(values[:, mask.ravel()], dtype=dtype) / 255
            y = values[:, ~mask.ravel()].mean(axis=1).astype(dtype) / 255
            return x, y
        x, y = features(train)
        q, _ = features(test)
        return x, y, q, None, 1.0
    if case.dataset == "diabetes":
        x, y = load_diabetes(return_X_y=True)
    else:
        x, y = fetch_california_housing(return_X_y=True, download_if_missing=False)
    order = np.random.default_rng(seed).permutation(len(x))
    train, test = order[:case.rows], order[case.rows:case.rows + 64]
    x_train, x_test = x[train], x[test]
    if case.dataset == "housing-rff":
        from sklearn.kernel_approximation import RBFSampler
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(x_train)
        model = RBFSampler(gamma=1/x.shape[1], n_components=case.features, random_state=seed)
        x_train = model.fit_transform(scaler.transform(x_train))
        x_test = model.transform(scaler.transform(x_test))
    return (np.ascontiguousarray(x_train, dtype=dtype), y[train].astype(dtype),
            np.ascontiguousarray(x_test, dtype=dtype), None, 1.0)


def inputs(case, dtype, seed):
    if case.dataset:
        return real_inputs(case, dtype, seed)
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    x = rng.standard_normal((case.rows, case.features), dtype=dtype)
    q = rng.standard_normal((64, case.features), dtype=dtype)
    if case.correlated:
        for a in (x, q):
            a[:, 1::2] = 0.98 * a[:, ::2] + 0.02 * a[:, 1::2]
    y = x[:, :case.targets] - 0.5*x[:, -case.targets:] + 0.3*rng.standard_normal((case.rows, case.targets), dtype=dtype)
    y = y[:, 0].copy() if case.targets == 1 else y
    weights = None
    if case.weighted:
        weights = rng.uniform(0.2, 2.0, case.rows).astype(dtype)
        weights[::11] = 0
    alpha = np.geomspace(0.05, 50, case.targets).astype(dtype) if case.per_target else 1.0
    return x, y, q, weights, alpha


def prediction_gap(stock, candidate, key, dtype):
    a, b = (np.asarray(values, dtype=np.float64) for values in (stock, candidate))
    gap = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30))
    tolerance = 2e-3 if dtype == "float32" else 1e-7
    if not gap <= tolerance:
        raise ValueError(f"{key}/{dtype}: held-out relative prediction gap {gap:.3g} > {tolerance}")
    return gap


def classes(provider):
    from sklearn.linear_model import Ridge as Stock

    if provider == "stock":
        return {"stock": Stock}
    from mlxlearn import patch_sklearn

    patch_sklearn(["Ridge"])
    from sklearn.linear_model import Ridge as Candidate

    return {"candidate": Candidate} if provider == "candidate" else {"stock": Stock, "candidate": Candidate}


def measure_case(key, dtype, seed, providers, pairs):
    x, y, q, weights, alpha = inputs((CASES | OPTIONAL_CASES)[key], dtype, seed)
    order = list(providers)
    if seed % 2:
        order.reverse()
    samples = []
    models = {}
    # A single-provider worker is a fresh first fit. A paired worker warms both.
    warmup = 1 if len(providers) == 2 else 0
    for i in range(pairs + warmup):
        times = {}
        for name in (order if i % 2 == 0 else order[::-1]):
            model = providers[name](alpha=alpha)
            start = perf_counter_ns()
            model.fit(x, y, sample_weight=weights)
            times[name] = (perf_counter_ns() - start) / 1e6
            models[name] = model
        if i >= warmup:
            samples.append(times)
    row = {"case": key, "dtype": dtype, "seed": seed, "samples_ms": samples}
    predictions = {name: model.predict(q) for name, model in models.items()}
    if "candidate" in models:
        model = models["candidate"]
        row.update(backend=model.execution_backend_, method=getattr(model, "ridge_method_", "sklearn"))
    if len(models) == 2:
        row["relative_prediction_gap"] = prediction_gap(predictions["stock"], predictions["candidate"], key, dtype)
    else:
        row["predictions"] = next(iter(predictions.values())).tolist()
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cases", nargs="+", choices=CASES | OPTIONAL_CASES, default=list(CASES))
    cli.add_argument("--dtypes", nargs="+", choices=["float32", "float64"], default=["float32", "float64"])
    cli.add_argument("--rounds", type=int, default=5)
    cli.add_argument("--pairs", type=int, default=3)
    cli.add_argument("--cold", action="store_true", help="Each provider gets a fresh process per fit.")
    cli.add_argument("--output", type=Path, default=Path("ridge-results.json"))
    cli.add_argument("--worker", choices=["both", "stock", "candidate"], help=argparse.SUPPRESS)
    cli.add_argument("--seed", type=int, default=92400)
    args = cli.parse_args()
    if args.rounds < 1 or args.pairs < 1:
        cli.error("--rounds and --pairs must be positive")
    tasks = [(key, dtype) for key in args.cases for dtype in args.dtypes]
    if args.worker:
        start = perf_counter_ns()
        providers = classes(args.worker)
        setup_ms = (perf_counter_ns() - start) / 1e6
        random.Random(args.seed).shuffle(tasks)
        rows = [measure_case(k, dt, args.seed, providers, args.pairs) for k, dt in tasks]
        if len(providers) == 1:
            for row in rows:
                row["setup_ms"] = {args.worker: setup_ms}
        print(json.dumps(rows, allow_nan=False))
        return
    chip = (subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if sys.platform == "darwin" else platform.processor())
    runs = []
    for trial in range(args.rounds):
        seed = args.seed + trial
        cmd = [sys.executable, "-m", "benchmarks.ridge_speed", "--seed", str(seed)]
        if args.cold:
            random.Random(seed).shuffle(tasks)
            for i, (key, dtype) in enumerate(tasks):
                cold = {}
                for name in (("stock", "candidate") if (trial+i) % 2 else ("candidate", "stock")):
                    cold[name], = json.loads(subprocess.check_output(
                        cmd + ["--worker", name, "--pairs", "1", "--cases", key, "--dtypes", dtype]))
                row = cold["candidate"]
                a, b = (np.array(cold[name].pop("predictions")) for name in ("stock", "candidate"))
                row["relative_prediction_gap"] = prediction_gap(a, b, key, dtype)
                row["samples_ms"][0].update(cold["stock"]["samples_ms"][0])
                row["setup_ms"].update(cold["stock"]["setup_ms"])
                runs.append(row)
        else:
            runs.extend(json.loads(subprocess.check_output(
                cmd + ["--worker", "both", "--pairs", str(args.pairs), "--cases", *args.cases, "--dtypes", *args.dtypes])))
        data = {"hardware": platform.platform(), "chip": chip, "python": platform.python_version(),
                "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "mlx")},
                "cold": args.cold, "shapes": {k: asdict((CASES | OPTIONAL_CASES)[k]) for k in args.cases}, "runs": runs}
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False))
        print(f"{trial+1}/{args.rounds} rounds complete", flush=True)
    for key, dtype in sorted(tasks):
        selected = [r for r in runs if r["case"] == key and r["dtype"] == dtype]
        ratios = [statistics.median(p["stock"]/p["candidate"] for p in r["samples_ms"]) for r in selected]
        print(key, dtype, f"{statistics.median(ratios):.2f}x",
              sorted({r["method"] for r in selected}), f"prediction gap {max(r['relative_prediction_gap'] for r in selected):.2g}")


if __name__ == "__main__":
    main()
