"""Cost-based revival in o-means where most centroids move: more centroids than separated clusters.

Rows are drawn around Gaussian modes with unit noise, as in ``surplus.py`` of
the e-means experiment (the same mixtures and seeds). With more centroids
than well-separated modes the surplus centroids pair up inside modes, a
paired centroid is cheap to remove, and many centroids move at every check,
up to the end of training. The embedding datasets do not show that regime.

``OMeans`` under ``assignment="auto"`` searches every centroid on mixtures of
up to 4,096 centroids, so each of those is run with the full search and with
a two-level search whose cells and probes are set by hand. The mixture with
16,384 centroids is the one on which ``auto`` selects the two-level search;
it runs with the default cells and probes.

With ``--rules`` the script trains the loop of ``closing_study.py`` once per
revival rule and scores every closing rule on that one trajectory. Without
it, it fits ``OMeans`` with both revival rules.

    .venv/bin/python benchmarks/experiments/omeans-cost-revival-2026-11-24/surplus.py \
        --rules --output results/surplus_rules.jsonl
    .venv/bin/python benchmarks/experiments/omeans-cost-revival-2026-11-24/surplus.py \
        --summarize results/surplus_rules.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import closing_study  # noqa: E402

from mlxlearn.cluster import OMeans  # noqa: E402

# Modes, centroids, features, training rows, spread of the mode centres in units of the noise.
CASES = [
    (3000, 4096, 32, 200_000, 3.0),
    (1500, 2048, 32, 100_000, 3.0),
    (300, 410, 16, 40_000, 3.0),
    (200, 273, 24, 30_000, 3.0),
    (150, 205, 16, 20_000, 3.0),
    (3000, 4096, 32, 200_000, 1.0),
    (8192, 4096, 32, 200_000, 3.0),
    (12000, 16384, 32, 800_000, 3.0),
]
HELD_OUT = 20_000
RULES = ("ema", "plain", "halve", "shift", "clear", "first", "search", "reroute", "reroute/2level",
         "reroute/refiled", "reroute/uniform", "lineage", "lineage/2level", "lineage/refiled", "lineage/uniform",
         "lineage/all", "lineage/all/refiled", "again", "again/uniform")
# What the study loop records about the rows that follow splits (cost rule only).
WALKS = ("splits_followed", "lineage_rounds", "lineage_host_differs", "lineage_moved", "first_moved",
         "all_visited", "all_differs")


def mixture(modes, d, n, spread):
    rng = np.random.default_rng(1)
    means = rng.normal(size=(modes, d)).astype(np.float32) * spread
    x = means[rng.integers(0, modes, n + HELD_OUT)] + rng.normal(size=(n + HELD_OUT, d)).astype(np.float32)
    return x[:n], x[n:]


def held_out(centers, test):
    """Mean squared distance to the nearest centroid, in float64."""
    c, x = np.asarray(centers, dtype=np.float64), np.asarray(test, dtype=np.float64)
    norms, best = (c * c).sum(axis=1), np.empty(len(x))
    for start in range(0, len(x), 4096):
        part = x[start:start + 4096]
        best[start:start + 4096] = ((part * part).sum(axis=1)[:, None] - 2.0 * part @ c.T + norms[None]).min(axis=1)
    return float(np.maximum(best, 0.0).mean())


def searches(k):
    """The full search, and a two-level search: the default one where ``auto`` would select it,
    else one with about 64 centroids per cell (16 cells at least)."""
    if k > 4096:
        return {"dense": {}, "two_level": {}}
    cells = max(16, 1 << round(np.log2(k / 64)))
    return {"dense": {}, "two_level": {"n_cells": cells, "n_probe": 8 if k >= 2048 else 4}}


def run(args):
    done = set()
    if Path(args.output).exists():
        with open(args.output) as handle:
            for line in handle:
                r = json.loads(line)
                done.add((r["modes"], r["k"], r["spread"], r["epochs"], r["seed"], r["assignment"]))
    with mx.stream(mx.gpu):
        for modes, k, d, n, spread in CASES:
            if args.cases and (modes, k) not in {tuple(case) for case in args.cases}:
                continue
            train, test = mixture(modes, d, n, spread)
            for assignment, options in searches(k).items():
                if assignment not in args.assignments:
                    continue
                for epochs in args.epochs:
                    for seed in args.seeds:
                        if (modes, k, spread, epochs, seed, assignment) in done:
                            continue
                        record = {"modes": modes, "k": k, "d": d, "n": n, "spread": spread, "epochs": epochs,
                                  "seed": seed, "assignment": assignment, "options": options,
                                  "device": mx.device_info()["device_name"], "mlx": mx.__version__}
                        if args.rules:
                            for revival in ("mass", "cost"):
                                closings, detail = closing_study.fit(train, k, epochs, seed, revival,
                                                                     assignment=assignment, options=options,
                                                                     misses=args.misses, refile=args.refile)
                                record[revival] = {
                                    "rules": {rule: held_out(centers, test) for rule, centers in closings.items()},
                                    **{key: detail[key] for key in (
                                        "moves", "closing_moves", "moves_by_check", "involved", "stale", "twins",
                                        "window_rows", "steps", "batch_size", "closing", "evaluated_fraction",
                                        "missed_by_pass", "refile")},
                                    **{key: detail[key] for key in WALKS if key in detail}}
                            own = "halve" if record["mass"]["closing"] == "recency_weighted" else "plain"
                            base = record["mass"]["rules"][own]
                            shown = " ".join(f"{rule}={100 * (record['cost']['rules'][rule] / base - 1):+.1f}"
                                             for rule in RULES if rule in record["cost"]["rules"])
                        else:
                            for revival in ("mass", "cost"):
                                model = OMeans(k, max_iter=epochs, random_state=seed, revival=revival,
                                               assignment=assignment, compute_labels=False, **options).fit(train)
                                record[revival] = {"closing": held_out(model.cluster_centers_, test),
                                                   "ema": held_out(model.ema_centers_, test),
                                                   "moves": model.n_splits_, "steps": model.n_steps_,
                                                   "batch_size": model.recipe_["batch_size"],
                                                   "seconds": model.optimization_time_}
                            shown = (f"cost against mass "
                                     f"{100 * (record['cost']['closing'] / record['mass']['closing'] - 1):+.2f}% "
                                     f"({record['cost']['moves']} moves)")
                        with open(args.output, "a") as handle:
                            handle.write(json.dumps(record) + "\n")
                        print(f"{modes} modes, {k} centroids, spread {spread:g}, {assignment}, {epochs:g} epochs, "
                              f"seed {seed}: {shown}", flush=True)


def summarize(path):
    with open(path) as handle:
        rows = [json.loads(line) for line in handle]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["modes"], r["k"], r["d"], r["n"], r["spread"], r["assignment"], r["epochs"])].append(r)
    for (modes, k, d, n, spread, assignment, epochs), group in groups.items():
        head = (f"{modes} modes, {k} centroids, d={d}, n={n}, spread {spread:g}, {assignment}, "
                f"{epochs:g} epochs, {len(group)} seeds")
        if "rules" not in group[0]["cost"]:
            change = np.array([100 * (r["cost"]["closing"] / r["mass"]["closing"] - 1) for r in group])
            ema = np.array([100 * (r["cost"]["ema"] / r["mass"]["closing"] - 1) for r in group])
            print(f"{head}: closing means {change.mean():+.2f}% (best {change.min():+.2f}%, worst "
                  f"{change.max():+.2f}%, {int((change < 0).sum())} of {len(change)} seeds favour the cost rule); "
                  f"EMA centroids {ema.mean():+.2f}%; {np.mean([r['cost']['moves'] for r in group]):.0f} moves")
            continue
        own = "halve" if group[0]["mass"]["closing"] == "recency_weighted" else "plain"
        cost = [r["cost"] for r in group]
        print(f"{head}, batch {cost[0]['batch_size']}, {np.mean([c['moves'] for c in cost]):.0f} moves, "
              f"{np.mean([c['involved'] for c in cost]) / k:.0%} of centroids in a move of the closing rows, "
              f"{np.mean([c['stale'] / c['window_rows'] for c in cost]):.1%} stale rows, "
              f"{np.mean([c['twins'] / c['window_rows'] for c in cost]):.1%} twin rows")
        parts = []
        for rule in RULES:
            values = np.array([100 * (r["cost"]["rules"][rule] / r["mass"]["rules"][own] - 1) for r in group
                               if rule in r["cost"]["rules"]])
            if len(values):
                parts.append(f"{rule} {values.mean():+.2f} ({int((values < 0).sum())}/{len(values)}, "
                             f"worst {values.max():+.1f})")
        bound = np.mean([100 * (r["mass"]["rules"]["again"] / r["mass"]["rules"][own] - 1) for r in group])
        print("    against the mass rule's closing: " + ", ".join(parts) + f"; mass rule, again {bound:+.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--epochs", nargs="+", type=float, default=[1.0, 1.5, 2.0, 3.0])
    parser.add_argument("--assignments", nargs="+", default=["dense", "two_level"])
    parser.add_argument("--cases", nargs="+", type=lambda text: tuple(int(v) for v in text.split("/")),
                        help="modes/centroids pairs to run, all by default")
    parser.add_argument("--rules", action="store_true", help="score every closing rule on one trajectory")
    parser.add_argument("--refile", default="schedule", choices=["schedule", "check"],
                        help="with --rules: 'check' files the centroids again after every check of the later passes")
    parser.add_argument("--misses", action="store_true",
                        help="with --rules: also count rows that miss their nearest centroid")
    parser.add_argument("--output")
    parser.add_argument("--summarize", metavar="RESULTS", help="tabulate a results file and stop")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
    elif not args.output:
        parser.error("--output is required")
    else:
        run(args)


if __name__ == "__main__":
    main()
