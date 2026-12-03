"""Why cost-based revival needs two probes under the two-level search.

A row that searches one cell can meet a single centroid. It then has no
margin, the centroid's removal cost is not measured, and the centroid counts
as free to remove. ``OMeans`` therefore rejects ``revival="cost"`` with
``n_probe=1``; this script switches that check off and compares the two rules
on a synthetic mixture with few centroids per cell.

    .venv/bin/python benchmarks/experiments/omeans-cost-revival-2026-11-24/single_probe.py \
        --output results/single_probe.jsonl
"""

from __future__ import annotations

import argparse
import json

import mlx.core as mx
import numpy as np

from mlxlearn.cluster import OMeans
from mlxlearn.cluster._e_means import REMOVAL_THRESHOLD


class Unchecked(OMeans):
    """``OMeans`` without the two-probe requirement of cost-based revival."""

    def _resolve_recipe(self, n, d):
        revival, self.revival = self.revival, "mass"
        try:
            recipe = super()._resolve_recipe(n, d)
        finally:
            self.revival = revival
        if revival == "cost":
            recipe.update(unused_threshold=None, split_epsilon=None,
                          removal_threshold=REMOVAL_THRESHOLD)
        return recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--output")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    n, d, k = 60_000, 32, 1024
    modes = rng.normal(size=(4096, d)).astype(np.float32)
    x = modes[rng.integers(0, 4096, n + 5000)] + rng.normal(size=(n + 5000, d)).astype(np.float32) * 0.3
    train, test = x[:n], x[n:]
    for cells, probes in ((16, 1), (256, 1), (512, 1), (16, 2), (256, 2), (512, 2), (512, 8)):
        changes, moves = [], []
        for seed in args.seeds:
            error = {}
            for revival in ("mass", "cost"):
                model = Unchecked(k, max_iter=2, n_cells=cells, n_probe=probes, assignment="two_level",
                                  revival=revival, compute_labels=False, random_state=seed).fit(train)
                error[revival] = -model.score(test) / len(test)
                record = {"n": n, "d": d, "k": k, "n_cells": cells, "n_probe": probes, "seed": seed,
                          "revival": revival, "epochs": 2, "test_mse": error[revival],
                          "splits": model.n_splits_, "device": mx.device_info()["device_name"]}
                if args.output:
                    with open(args.output, "a") as handle:
                        handle.write(json.dumps(record) + "\n")
                if revival == "cost":
                    moves.append(model.n_splits_)
            changes.append(100 * (error["cost"] / error["mass"] - 1))
        print(f"{cells:4d} cells, {probes} probes: cost rule against mass rule {np.mean(changes):+.2f}% "
              f"(seeds {', '.join(f'{c:+.2f}%' for c in changes)}), {np.mean(moves):.0f} moves", flush=True)


if __name__ == "__main__":
    main()
