"""How exact are the closing means of ``OMeans(revival="cost")``?

The closing keeps the float32 sums built during training and corrects them for
the rows whose centroid changed, where ``EMeans`` forms the sums again. Two
checks:

``fits``    a centroid with over a million closing rows. A tight blob far from
            the origin holds 60% of the rows. Every closing mean is compared
            with the float64 weighted mean of the rows under the captured
            final labels, which are the labels the closing means are taken
            over.
``leaving`` a centroid that keeps a small share of the rows it was counted
            with. Training's sums, the kernel's corrections and the batch
            counts are formed as the library forms them, for rows that all
            leave a centroid but a few.

    .venv/bin/python benchmarks/experiments/omeans-cost-revival-2026-11-24/exactness.py
"""

from __future__ import annotations

import argparse
import math

import mlx.core as mx
import numpy as np

from mlxlearn._kernels.e_means import batch_stats, split_table
from mlxlearn._kernels.o_means import histogram, reroute_stats
from mlxlearn.cluster import EMeans, OMeans
from mlxlearn.cluster._e_means import epoch_seed


def fit_error(model, x):
    """Largest difference between a closing mean and the float64 mean of its rows."""
    n, k = len(x), int(model.n_clusters)
    prepared = model.prepare_device(x)
    result = model.train_device(prepared, capture_assignments=True)
    recipe = model.recipe_
    batch, passes = recipe["batch_size"], recipe["epoch_rows"]
    if len(passes) > 1 and recipe.get("closing") == "recency_weighted":
        raise ValueError("the captured labels cover the last pass only; use one epoch, or two and more")
    labels, closing = np.asarray(result.assignments), np.asarray(result.centers).astype(np.float64)
    order = np.random.RandomState(epoch_seed(prepared.seed, len(passes) - 1, distinct=True)).permutation(n)
    weight = np.ones(n)
    if recipe.get("closing") == "recency_weighted":
        for start in range(0, n, batch):
            rows = order[start:start + batch]
            weight[rows] = math.exp(-(n - (start + len(rows))) / n)
    held = np.bincount(labels, weights=weight, minlength=k)
    worst = 0.0
    for centroid in np.flatnonzero(held > 1e-3):
        members = labels == centroid
        mean = np.average(x[members].astype(np.float64), axis=0, weights=weight[members])
        worst = max(worst, float(np.abs(closing[centroid] - mean).max()))
    return worst, int(result.split_count.item()), int(np.bincount(labels, minlength=k).max())


def fits():
    rng = np.random.default_rng(0)
    for n, k in ((2_000_000, 16), (4_000_000, 8)):
        tight = rng.random(n) < 0.6
        x = np.where(tight[:, None], 100.0 + 0.05 * rng.normal(size=(n, 2)),
                     60.0 + 5.0 * rng.normal(size=(n, 2))).astype(np.float32)
        for epochs in (1, 2):
            options = {"max_iter": epochs, "random_state": 3, "revival": "cost", "compute_labels": False}
            worst, moves, largest = fit_error(OMeans(k, assignment="dense", **options), x)
            line = (f"{n:,} rows, {k} centroids, {epochs} epoch(s): {moves} moves, largest centroid {largest:,} rows, "
                    f"largest error of a closing mean {worst:.1e}")
            if epochs >= 2:
                worst, _, _ = fit_error(EMeans(k, recipe="faiss", batch_law="throughput", **options), x)
                line += f" (EMeans, sums formed again: {worst:.1e})"
            print(line, flush=True)


def leaving():
    d, batch = 4, 1000
    for rows, kept, scale in ((10_000, 1, 100.0), (10_000, 100, 100.0), (1_000_000, 1000, 100.0), (10_000, 1, 1.0)):
        worst = np.zeros(2)
        for draw in range(5):
            rng = np.random.default_rng(draw)
            x = (scale + rng.normal(size=(rows, d))).astype(np.float32)
            centers = np.stack([x.mean(0) + 0.5, x.mean(0) - 0.5]).astype(np.float32)
            counted, final = np.zeros(rows, np.uint32), np.ones(rows, np.uint32)
            final[rng.permutation(rows)[:kept]] = 0
            weight = np.exp(-(rows - (np.arange(rows) // batch + 1) * batch) / rows).astype(np.float32)
            sums, weights = mx.zeros((2, d), mx.float32), mx.zeros((2,), mx.float32)
            for start in range(0, rows, batch):
                part_sums, part_counts = batch_stats(mx.array(x[start:start + batch]),
                                                     mx.array(counted[start:start + batch]), 2)
                sums, weights = sums + float(weight[start]) * part_sums, weights + float(weight[start]) * part_counts
            # No split to follow: the rows are moved between the sums as they stand.
            moved, routed = reroute_stats(mx.array(x), mx.arange(rows).astype(mx.int32), mx.array(counted),
                                          mx.array(final), mx.full((rows,), rows, mx.int32),
                                          split_table(2, [], [], []), mx.array(centers), mx.array(weight))
            held = mx.zeros((2,), mx.float32)
            for start in range(0, rows, batch):
                held = held + float(weight[start]) * histogram(routed[start:start + batch], 2).astype(mx.float32)
            closing = np.asarray((sums + moved + mx.array(centers) * (held - weights)[:, None]) / held[:, None])
            truth = np.stack([np.average(x[final == c].astype(np.float64), axis=0,
                                         weights=weight[final == c].astype(np.float64)) for c in (0, 1)])
            worst = np.maximum(worst, np.abs(closing.astype(np.float64) - truth).max(axis=1))
        print(f"{rows:,} rows with unit spread around {scale:g}, {kept:,} stay, five draws: largest error of the "
              f"centroid they stay with {worst[0]:.1e}, of the one that takes the others {worst[1]:.1e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checks", nargs="*", default=["fits", "leaving"], choices=["fits", "leaving"])
    args = parser.parse_args()
    print(f"{mx.device_info()['device_name']}, MLX {mx.__version__}")
    with mx.stream(mx.gpu):
        for check in args.checks:
            {"fits": fits, "leaving": leaving}[check]()


if __name__ == "__main__":
    main()
