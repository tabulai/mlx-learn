"""Tabulate the records of ``repeat.py fits``.

One line per configuration: how many of its fits were distinct bit for bit,
how many outcomes they had (fits whose held-out errors agree to nine digits
count as one), the spread of the held-out error, the moves of the last pass
and the smallest share of centroids a fit had in common with the first one.
Then one line per estimator, rule and kind of rows. With ``--grid`` each
configuration is also compared with the single fit that a ``library_grid``
file of the e-means or o-means experiment holds for it.

    .venv/bin/python benchmarks/experiments/cost-revival-repeat-fits-2026-12-25/summary.py \
        benchmarks/experiments/cost-revival-repeat-fits-2026-12-25/results/fits_m4_max.jsonl \
        --grid emeans=benchmarks/experiments/emeans-cost-revival-2026-11-24/results/library_grid.jsonl \
               omeans=benchmarks/experiments/omeans-cost-revival-2026-11-24/results/library_grid.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

# Fits whose held-out errors differ by less than this share differ in rounding only.
ROUNDING = 1e-9
# Datasets whose rows are integers: their batch sums are exact in float32.
INTEGER_ROWS = {"spacev-1M", "fb-ssnpp-1M"}


def outcomes(values):
    """Number of groups of fits whose errors agree within rounding."""
    groups = []
    for value in sorted(values):
        if not groups or value / groups[-1] - 1 >= ROUNDING:
            groups.append(value)
    return len(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("path")
    parser.add_argument("--grid", nargs="*", default=[], metavar="ESTIMATOR=PATH")
    args = parser.parse_args()
    with open(args.path) as handle:
        rows = [json.loads(line) for line in handle]
    grid = {}
    for item in args.grid:
        kind, path = item.split("=", 1)
        with open(path) as handle:
            for line in handle:
                r = json.loads(line)
                if not r.get("options"):
                    revival = "cost" if r["mode"].endswith("cost") else "mass"
                    grid[(kind, r["dataset"], r["seed"], r["epochs"], revival)] = r["test_mse"]
    totals = defaultdict(lambda: defaultdict(int))
    largest = defaultdict(float)
    print(f"{'dataset':30s} {'estimator':9s} {'rule':4s} {'epochs':>6s} {'seed':>4s} {'fits':>4s} {'distinct':>8s} "
          f"{'outcomes':>8s} {'spread':>10s} {'shared centroids':>16s}  moves of the last pass; against the grid's fit")
    for r in sorted(rows, key=lambda r: (r["estimator"], r["revival"], r["dataset"], r["epochs"], r["seed"])):
        values = r["test_mse"]
        spread = max(values) / min(values) - 1
        shared = min(r["centroids_equal_to_first_fit"]) / r["k"]
        patterns = {tuple(moves) for moves in r["moves_by_pass"]}
        key = (r["estimator"], r["revival"], "integer" if r["dataset"] in INTEGER_ROWS else "real-valued")
        totals[key]["configurations"] += 1
        totals[key]["bitwise"] += len(set(r["digest"])) == 1
        totals[key]["rounding"] += spread < ROUNDING
        totals[key]["apart"] += spread >= ROUNDING
        totals[key]["moves"] += spread >= ROUNDING and len(patterns) > 1
        totals[key]["outcomes"] = max(totals[key]["outcomes"], outcomes(values))
        largest[key] = max(largest[key], spread)
        note = ", ".join(str(moves) for moves in sorted({moves[-1] for moves in patterns}))
        recorded = grid.get((r["estimator"], r["dataset"], r["seed"], r["epochs"], r["revival"]))
        if recorded is not None:
            nearest = min(abs(value / recorded - 1) for value in values)
            totals[key]["grid"] += 1
            totals[key]["grid_rounding"] += nearest < ROUNDING
            note += f"; nearest fit {100 * nearest:.5f}% away"
        print(f"{r['dataset']:30s} {r['estimator']:9s} {r['revival']:4s} {r['epochs']:6g} {r['seed']:4d} "
              f"{len(values):4d} {len(set(r['digest'])):8d} {outcomes(values):8d} {100 * spread:9.5f}% "
              f"{100 * shared:15.1f}%  {note}")
    print()
    for key, total in sorted(totals.items()):
        line = (f"{key[0]} {key[1]}, {key[2]} rows: {total['configurations']} configurations, {total['bitwise']} with "
                f"every fit equal bit for bit, {total['rounding']} within rounding ({ROUNDING:g}), {total['apart']} "
                f"apart ({total['moves']} of them with other moves), at most {total['outcomes']} outcomes, largest "
                f"spread {100 * largest[key]:.4f}%")
        if total["grid"]:
            line += f"; {total['grid_rounding']} of {total['grid']} within rounding of the grid's fit"
        print(line)


if __name__ == "__main__":
    main()
