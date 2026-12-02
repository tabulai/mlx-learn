"""Matched old/new/stock Ridge.fit timings in separate Python processes."""

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from .ridge_speed import CASES, OPTIONAL_CASES, classes, inputs, prediction_gap

PROVIDERS = ("stock", "previous", "current")
WORKLOADS = CASES | OPTIONAL_CASES


def worker(provider, source):
    name = "stock" if provider == "stock" else "candidate"
    start = perf_counter_ns()
    estimator = classes(name)[name]
    setup_ms = (perf_counter_ns() - start) / 1e6
    if provider != "stock":
        import mlxlearn
        if not Path(mlxlearn.__file__).resolve().is_relative_to(source):
            raise RuntimeError(f"Unexpected {provider} source: {mlxlearn.__file__}")
    print(json.dumps(setup_ms), flush=True)
    for line in sys.stdin:
        command = json.loads(line)
        if command[0] == "load":
            _, key, dtype, seed = command
            x, y, query, weights, alpha = inputs(WORKLOADS[key], dtype, seed)
            routes = []
            response = True
        elif command[0] in ("fit", "prime"):
            model = estimator(alpha=alpha)
            start = perf_counter_ns()
            model.fit(x, y, sample_weight=weights)
            response = (perf_counter_ns() - start) / 1e6
            if command[0] == "fit":
                routes.append((getattr(model, "execution_backend_", "sklearn"),
                               getattr(model, "ridge_method_", "sklearn")))
        elif command[0] == "routes":
            response = routes
        else:
            pred = model.predict(query)
            response = [getattr(model, "ridge_method_", "sklearn"), pred.tolist()]
        print(json.dumps(response, allow_nan=False), flush=True)


class Worker:
    def __init__(self, provider, source):
        cmd = [sys.executable, "-m", "benchmarks.ridge_compare", "--worker", provider, "--source", str(source)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     env={**os.environ, "PYTHONPATH": str(source)})
        self.setup_ms = self.read()

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Ridge worker exited with status {self.proc.wait()}")
        return json.loads(line)

    def call(self, *request):
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        return self.read()


def balanced_orders(names, pairs, rng):
    """Williams rows balance timing position and the immediately preceding fit."""
    size = len(names)
    offsets = [0]
    for i in range(1, size):
        offsets.append((i+1)//2 if i % 2 else size-i//2)
    rows = [[names[(offset+shift) % size] for offset in offsets] for shift in range(size)]
    if size % 2:
        rows.extend([row[::-1] for row in rows])
    if pairs % len(rows):
        raise ValueError(f"Balanced warm timing requires a multiple of {len(rows)} pairs.")
    for _ in range(pairs // len(rows)):
        rng.shuffle(rows)
        yield from rows


def measure(workers, key, dtype, seed, pairs, cold, rng, names=None, balanced=False):
    if names is None:
        names = list(workers)
        rng.shuffle(names)
    for name in names:
        workers[name].call("load", key, dtype, seed)
    if not cold:
        for name in names:
            workers[name].call("prime")
    samples = []
    # Rotate within the block so every provider occupies each timing position
    # once per full rotation. The leading provider changes across seeds/cases.
    orders = (balanced_orders(names, pairs, rng) if balanced else
              (names[i % len(names):] + names[:i % len(names)] for i in range(1 if cold else pairs)))
    for order in orders:
        if balanced:
            # The immediately preceding fit for the first timing position is
            # its own provider. All other predecessor pairs occur inside rows.
            workers[order[0]].call("prime")
        samples.append({name: workers[name].call("fit") for name in order})
    methods, predictions, routes = {}, {}, {}
    for name in names:
        methods[name], predictions[name] = workers[name].call("predict")
        routes[name] = workers[name].call("routes")
    gaps = {name: prediction_gap(predictions["stock"], predictions[name], key, dtype)
            for name in names if name != "stock"}
    gaps["current_vs_previous"] = prediction_gap(predictions["previous"], predictions["current"], key, dtype)
    row = {"case": key, "dtype": dtype, "seed": seed, "samples_ms": samples,
           "method": methods, "routes": routes, "prediction_gap": gaps}
    if cold:
        row["setup_ms"] = {name: w.setup_ms for name, w in workers.items()}
    return row


def start_workers(stack, sources, rng, names=None):
    if names is None:
        names = list(sources)
        rng.shuffle(names)
    workers = {}
    for name in names:
        workers[name] = Worker(name, sources[name])
        stack.callback(workers[name].close)
    return workers


def cold_orders(content, reverse, providers=PROVIDERS):
    panel = json.loads(content)
    if panel.get("cold") is not True:
        raise ValueError("Expected a cold first-fit timing panel.")
    orders = {}
    for row in panel["runs"]:
        key = (row["case"], row["dtype"], row["seed"])
        if key in orders or len(row["samples_ms"]) != 1:
            raise ValueError(f"Expected one first-fit sample per case, dtype and seed: {key}")
        creation, fit = list(row["setup_ms"]), list(row["samples_ms"][0])
        if set(creation) != set(providers) or set(fit) != set(providers):
            raise ValueError(f"Incomplete provider order for {key}")
        orders[key] = (creation[::-1], fit[::-1]) if reverse else (creation, fit)
    return orders


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--previous-src", type=Path, help="Built baseline src/ or installed wheel directory")
    cli.add_argument("--anchor-src", type=Path, help="Optional second historical build for regression comparisons")
    cli.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1] / "src")
    cli.add_argument("--cases", nargs="+", choices=WORKLOADS, default=list(CASES))
    cli.add_argument("--dtypes", nargs="+", choices=["float32", "float64"], default=["float32", "float64"])
    cli.add_argument("--seed", type=int, default=826100)
    cli.add_argument("--rounds", type=int, default=3)
    cli.add_argument("--pairs", type=int, help="Timed fits per provider and seed (default 3, or one balanced block)")
    cli.add_argument("--balanced-warm", action="store_true", help="Balance both timing position and previous provider within each seed.")
    cli.add_argument("--cold", action="store_true", help="Use fresh workers and their first public fit for every case.")
    cli.add_argument("--cold-order-from", type=Path, help="Replay worker creation and load/fit order from a saved cold panel.")
    cli.add_argument("--reverse-order", action="store_true", help="Reverse both orders from --cold-order-from.")
    cli.add_argument("--output", type=Path, default=Path("ridge-comparison.json"))
    cli.add_argument("--worker", choices=(*PROVIDERS, "anchor"), help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        worker(args.worker, args.source.resolve())
        return
    provider_count = len(PROVIDERS) + int(args.anchor_src is not None)
    block_size = provider_count * (2 if provider_count % 2 else 1)
    if args.pairs is None:
        args.pairs = block_size if args.balanced_warm else 3
    if args.balanced_warm and (args.cold or args.pairs % block_size):
        cli.error(f"--balanced-warm requires warm timing and a multiple of {block_size} pairs.")
    if not args.previous_src or args.rounds < 1 or args.pairs < 1:
        cli.error("Provide --previous-src and positive --rounds and --pairs.")
    if args.reverse_order and not args.cold_order_from:
        cli.error("--reverse-order requires --cold-order-from.")
    previous, current = args.previous_src.resolve(), args.source.resolve()
    if previous == current or not all((p/"mlxlearn").is_dir() for p in (previous, current)):
        cli.error("Source roots must be distinct and each must contain the mlxlearn package.")
    sources = {"stock": current, "previous": previous, "current": current}
    if args.anchor_src is not None:
        anchor = args.anchor_src.resolve()
        if anchor in (previous, current) or not (anchor/"mlxlearn").is_dir():
            cli.error("The anchor must be a separate built package.")
        sources["anchor"] = anchor
    rows = []
    data = {"platform": platform.platform(), "python": sys.version.split()[0], "cold": args.cold,
                "versions": {p: version(p) for p in ("numpy", "scipy", "mlx", "scikit-learn")}, "runs": rows}
    if args.balanced_warm:
        data["warm_order"] = "Williams design with own-provider priming before each row"
    orders = {}
    if args.cold_order_from is not None:
        if not args.cold or args.cold_order_from.resolve() == args.output.resolve():
            cli.error("Cold order replay requires --cold and an output distinct from the source panel.")
        try:
            content = args.cold_order_from.read_bytes()
            orders = cold_orders(content, args.reverse_order, sources)
            for seed in range(args.seed, args.seed + args.rounds):
                for key in args.cases:
                    for dtype in args.dtypes:
                        if (key, dtype, seed) not in orders:
                            raise ValueError(f"Missing cold order for {key}/{dtype}/seed {seed}")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            cli.error(str(exc))
        data["cold_order_from"] = {"file": args.cold_order_from.name, "sha256": hashlib.sha256(content).hexdigest(),
                                   "reversed": args.reverse_order}
    for seed in range(args.seed, args.seed + args.rounds):
        rng = random.Random(seed)
        cases = [(k, dt) for k in args.cases for dt in args.dtypes]
        rng.shuffle(cases)
        with ExitStack() as stack:
            warm = None if args.cold else start_workers(stack, sources, rng)
            for key, dtype in cases:
                with ExitStack() as first:
                    creation, fit = orders.get((key, dtype, seed), (None, None))
                    workers = warm if warm is not None else start_workers(first, sources, rng, creation)
                    rows.append(measure(workers, key, dtype, seed, args.pairs, args.cold, rng, fit, args.balanced_warm))
        args.output.write_text(json.dumps(data, allow_nan=False))
        print(f"Finished seed {seed}", flush=True)
    for key in args.cases:
        for dtype in args.dtypes:
            groups = [r["samples_ms"] for r in rows if r["case"] == key and r["dtype"] == dtype]
            ratios = [statistics.median(statistics.median(s[p]/s["current"] for s in g) for g in groups)
                      for p in ("previous", "stock")]
            print(key, dtype, f"{ratios[0]:.2f}x previous, {ratios[1]:.2f}x stock")


if __name__ == "__main__":
    main()
