"""Tabulate ``closing_study.py`` results.

Held-out error of cost-based revival under each closing rule, in percent
against the mass rule with its own closing (``halve`` below two epochs,
``plain`` from two epochs up, of the mass-rule fit with the same dataset,
seed and budget), averaged over seeds and then over datasets. The last
columns give the share of the closing rows whose centroid moved afterwards
(stale) or was split afterwards (twins).

    .venv/bin/python benchmarks/experiments/omeans-cost-revival-2026-11-24/closing_summary.py \
        results/closing_study.jsonl --datasets
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

RULES = ["ema", "plain", "halve", "shift", "clear", "mover", "first", "search", "reroute",
         "reroute/2level", "reroute/refiled", "reroute/uniform", "lineage", "again", "again/uniform"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("path")
    parser.add_argument("--rules", nargs="+", default=RULES)
    parser.add_argument("--datasets", action="store_true", help="also print one line per dataset")
    args = parser.parse_args()
    with open(args.path) as handle:
        rows = [json.loads(line) for line in handle]
    own = {(r["dataset"], r["seed"], r["epochs"]):
           r["rules"]["halve" if r["closing"] == "recency_weighted" else "plain"]["test_mse"]
           for r in rows if r["mode"] == "mass"}
    table = defaultdict(lambda: defaultdict(list))
    for r in rows:
        reference = own.get((r["dataset"], r["seed"], r["epochs"]))
        if r["mode"] != "cost" or reference is None:
            continue
        cell = table[(r["epochs"], r["dataset"])]
        for rule in args.rules:
            if rule in r["rules"]:
                cell[rule].append(100 * (r["rules"][rule]["test_mse"] / reference - 1))
        cell["stale"].append(100 * r["stale"] / r["window_rows"])
        cell["twins"].append(100 * r["twins"] / r["window_rows"])
    columns = [rule for rule in args.rules if any(rule in cell for cell in table.values())] + ["stale", "twins"]
    width = max(len(rule) for rule in columns) + 1

    def line(label, epochs, values):
        """One row of the table from lists of values keyed by column."""
        return f"{label:30s} {epochs:6g} " + " ".join(
            f"{np.mean(values[rule]):+{width}.2f}" if values.get(rule) else " " * width for rule in columns)

    print(f"{'dataset':30s} {'epochs':>6s} " + " ".join(f"{rule:>{width}s}" for rule in columns))
    overall = defaultdict(lambda: defaultdict(list))
    for (epochs, dataset), cell in sorted(table.items()):
        if args.datasets:
            print(line(dataset, epochs, cell))
        for rule in columns:
            if cell[rule]:
                overall[epochs][rule].append(np.mean(cell[rule]))
    for epochs, values in sorted(overall.items()):
        print(line("mean over datasets", epochs, values))


if __name__ == "__main__":
    main()
