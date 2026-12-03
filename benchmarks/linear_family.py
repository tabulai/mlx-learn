"""Compare public OLS, Lasso and ElasticNet fits with unpatched scikit-learn."""

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .ridge_compare import balanced_orders


@dataclass(frozen=True)
class Case:
    rows: int
    columns: int
    dtype: str
    kind: str = "gaussian"


OLS = {
    "tall": Case(65536, 256, "float64"),
    "large": Case(65536, 512, "float32"),
    "lattice": Case(32768, 1024, "float32", "lattice"),
    "lattice-double": Case(65536, 512, "float64", "lattice"),
    "near-rank": Case(16384, 128, "float64", "near-rank"),
}
PENALIZED = {
    "compact": Case(1024, 32, "float64"),
    "sparse-signal": Case(65536, 512, "float32", "sparse"),
    "correlated": Case(65536, 512, "float32", "correlated"),
    "dense": Case(32768, 1024, "float64"),
    "wide": Case(2048, 8192, "float64", "sparse"),
    "weighted": Case(32768, 256, "float32", "weighted"),
}
CASES = {"LinearRegression": OLS, "Lasso": PENALIZED, "ElasticNet": PENALIZED}


def data(name, key, seed):
    case = CASES[name][key]
    rng = np.random.default_rng(seed)
    n, d = case.rows, case.columns
    x = (rng.integers(-7, 8, (n, d)).astype(case.dtype) if case.kind == "lattice"
         else rng.standard_normal((n, d), dtype=np.dtype(case.dtype)))
    if case.kind == "correlated":
        for start in range(0, d, 16):
            x[:, start:start+16] += .35 * rng.standard_normal((n, 1), dtype=x.dtype)
    if case.kind == "near-rank":
        x[:, -1] = x[:, 0] + 1e-7*rng.standard_normal(n)
    beta = .4*rng.standard_normal(d, dtype=x.dtype)
    if case.kind in ("sparse", "weighted"):
        beta[8:] = 0
        beta[:4] += [1.5, -1.1, .8, -.7]
    y = x @ beta + .04*rng.standard_normal(n, dtype=x.dtype) + 1.5
    w = None
    if case.kind == "weighted":
        w = rng.uniform(.25, 2., n).astype(x.dtype)
        w[::11] = 0.
    kwargs = {}
    if name != "LinearRegression":
        kwargs["alpha"] = .13 if case.kind in ("sparse", "weighted") else .055
        if name == "ElasticNet":
            kwargs["l1_ratio"] = .55
    return x, y, w, kwargs


def objective(name, kwargs, model, design, y, weights):
    residual = y - model.predict(design)
    loss = float(.5*np.average(np.square(residual, dtype=np.float64), weights=weights))
    if name != "LinearRegression":
        coef = model.coef_.astype(np.float64)
        ratio = kwargs.get("l1_ratio", 1.)
        loss += kwargs["alpha"]*(ratio*np.abs(coef).sum() + .5*(1-ratio)*(coef@coef))
    return loss


def worker(name, provider, device=None):
    start = perf_counter_ns()
    ctx = nullcontext()
    if provider != "stock":
        from mlxlearn import config_context, patch_sklearn

        patch_sklearn([name])
        ctx = config_context(device=device or ("cpu" if provider == "cpu" else "auto"))
    from sklearn import linear_model

    estimator = getattr(linear_model, name)
    print(json.dumps((perf_counter_ns()-start)/1e6), flush=True)
    training = model = None
    with ctx:
        for line in sys.stdin:
            case, seed = json.loads(line)
            if case == "fit":
                x, y, w, kwargs = training
                model = estimator(**kwargs)
                start = perf_counter_ns()
                model.fit(x, y, sample_weight=w)
                elapsed = (perf_counter_ns()-start)/1e6
                method = getattr(model, "coordinate_method_", None)
                result = [elapsed, getattr(model, "execution_backend_", "sklearn"), method]
            elif case == "score":
                x, y, w, kwargs = training
                rank = getattr(model, "rank_", None)
                result = [objective(name, kwargs, model, x, y, w),
                          model.predict(x[:64]).tolist(), None if rank is None else int(rank)]
            else:
                training = data(name, case, seed)
                result = True
            print(json.dumps(result, allow_nan=False), flush=True)


class Worker:
    def __init__(self, name, provider, source, force_metal=False, explicit_gpu=False):
        env = {**os.environ, "PYTHONPATH": str(source)}
        if force_metal:
            env["MLXLEARN_FORCE_BACKEND"] = "mlx"
        args = ["--worker", provider, "--estimator", name]
        if explicit_gpu:
            args += ["--worker-device", "gpu"]
        self.process = subprocess.Popen(
            [sys.executable, "-m", "benchmarks.linear_family", *args],
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        self.setup = self.read()

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Benchmark worker exited before returning a result")
        return json.loads(line)

    def close(self):
        self.process.stdin.close()
        self.process.wait()
        self.process.stdout.close()

    def call(self, case, seed=None):
        print(json.dumps([case, seed]), file=self.process.stdin, flush=True)
        return self.read()


def panel(name, case, seed, sources, rng, forced=(), explicit_gpu=False):
    order = list(sources)
    rng.shuffle(order)
    cold, warm, setup = [], [], []
    for index, providers in enumerate((order, order[::-1])):
        with ExitStack() as stack:
            workers = {}
            for provider in providers:
                work = Worker(name, provider, sources[provider], provider in forced,
                              explicit_gpu and provider == "current")
                stack.callback(work.close)
                workers[provider] = work
            for work in workers.values():
                work.call(case, seed)
            setup.append({p: w.setup for p, w in workers.items()})
            cold.append({p: w.call("fit") for p, w in workers.items()})
            if index:
                for p in workers:
                    workers[p].call("fit")
                for row in balanced_orders(providers, 6, rng):
                    workers[row[0]].call("fit")
                    warm.append({p: workers[p].call("fit") for p in row})
            scores = {p: w.call("score") for p, w in workers.items()}
            stock_loss, reference, stock_rank = scores["stock"]
            for p, (loss, query, rank) in scores.items():
                prediction_gap = np.linalg.norm(np.subtract(query, reference))/max(1., np.linalg.norm(reference))
                if rank != stock_rank or prediction_gap > .002 or loss > 1.001*stock_loss + 1e-10:
                    raise RuntimeError(f"{name}/{case}/{seed}/{p} failed stock parity: {prediction_gap=}, {loss=}")
    return {"seed": seed, "estimator": name, "case": case, "cold": cold, "warm": warm,
            "setup_ms": setup, "objectives": {p: row[0] for p, row in scores.items()}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--estimator", choices=CASES)
    cli.add_argument("--worker", choices=["stock", "cpu", "previous", "current"], help=argparse.SUPPRESS)
    cli.add_argument("--worker-device", choices=["gpu"], help=argparse.SUPPRESS)
    cli.add_argument("--previous-src", type=Path, help="Built OLS baseline, if available")
    cli.add_argument("--previous-penalized-src", type=Path, help="Built Lasso and ElasticNet baseline")
    cli.add_argument("--cases", nargs="+", choices=sorted(OLS.keys() | PENALIZED.keys()))
    cli.add_argument("--output", type=Path, default=Path("linear-family.json"))
    cli.add_argument("--rounds", type=int, default=3)
    cli.add_argument("--seed", type=int, default=97630)
    device = cli.add_mutually_exclusive_group()
    device.add_argument("--force-current-metal", action="store_true", help="Force the native GPU route for the current build")
    device.add_argument("--current-gpu", action="store_true", help="Request device='gpu' for the current build")
    cli.add_argument("--force-previous-metal", action="store_true", help="Force the native GPU route for the previous build")
    args = cli.parse_args()
    if args.worker:
        worker(args.estimator, args.worker, args.worker_device)
        return
    source = Path(__file__).resolve().parents[1]/"src"
    force = tuple(p for p, selected in (("current", args.force_current_metal), ("previous", args.force_previous_metal))
                  if selected)
    result = {"versions": {p: version(p) for p in ("numpy", "scipy", "mlx", "scikit-learn")},
              "force_current_metal": args.force_current_metal, "force_previous_metal": args.force_previous_metal,
              "current_gpu": args.current_gpu, "runs": []}
    for seed in range(args.seed, args.seed+args.rounds):
        rng = random.Random(seed)
        todo = [(name, case) for name, cases in CASES.items() if args.estimator in (None, name)
                for case in cases if args.cases is None or case in args.cases]
        if not todo:
            cli.error("No cases match the selected estimator.")
        rng.shuffle(todo)
        for name, case in todo:
            sources = {"stock": source, "current": source}
            baseline = args.previous_src if name == "LinearRegression" else args.previous_penalized_src
            if baseline is not None:
                sources["previous"] = baseline.resolve()
            else:
                sources["cpu"] = source
            row = panel(name, case, seed, sources, rng, force, args.current_gpu)
            result["runs"].append(row)
            args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
            cold = sum(s["stock"][0] for s in row["cold"])/sum(s["current"][0] for s in row["cold"])
            warm = statistics.median(s["stock"][0]/s["current"][0] for s in row["warm"])
            print(seed, name, case, row["cold"][0]["current"][1], f"{cold:.2f}× cold, {warm:.2f}× warm", flush=True)


if __name__ == "__main__":
    main()
