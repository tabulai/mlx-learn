"""Where the time of the closing of ``OMeans(revival="cost")`` goes.

A fit whose centroids moved while its closing rows were assigned ends in
``OMeans._sort_out_closing``. This script runs fits with a copy of that method
that synchronizes after each of its parts, and prints their times next to the
untimed fit and a fit under the mass rule. The copy follows the method at the
commit that added it; compare the two before trusting it after a change there.

    .venv/bin/python benchmarks/experiments/omeans-cost-revival-2026-11-24/closing_profile.py \
        --datasets deep1b-1M spacev-1M --epochs 1 2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "emeans-cost-revival-2026-11-24"))

import assess  # noqa: E402
from benchmarks.e_means.omeans_compare import settle  # noqa: E402

import mlxlearn.cluster._o_means as module  # noqa: E402
from mlxlearn._kernels.e_means import gather_bf16  # noqa: E402
from mlxlearn._kernels.o_means import UNCOUNTED, histogram, reroute_stats  # noqa: E402
from mlxlearn.cluster import OMeans  # noqa: E402

PARTS = ("labels, mask and splits", "stale rows assigned again", "rows moved between sums", "rows counted")
measured = {}


def following(labels, since, splits, k):
    """Rows that have a later split of their centroid to follow."""
    offsets, times = np.array(splits.offsets).astype(np.int64), np.array(splits.times)
    last = np.where(offsets[1:k + 1] > offsets[:k], times[np.maximum(offsets[1:k + 1] - 1, 0)], -1)
    return int((np.array(since) < last[np.array(labels)]).sum())


def timed_closing(self, data, order, log, centers, batches, search, padded):
    mx.eval(centers, log.moved_at, log.moves, order)
    mx.synchronize()
    clock = [time.perf_counter()]

    def lap(name):
        mx.synchronize()
        clock.append(time.perf_counter())
        measured[name] = clock[-1] - clock[-2]

    bf16, k = self.precision == "bfloat16", int(self.n_clusters)
    labels, stale, since, splits = log.finish()
    counted = current = labels
    positions = np.flatnonzero(np.asarray(stale))
    mx.eval(labels, since, *splits)
    lap(PARTS[0])
    measured.update(rows=log.done, stale=int(positions.size), following=following(labels, since, splits, k),
                    splits=int(np.array(splits.offsets)[k]))
    clock[-1] = time.perf_counter()
    if positions.size:
        batch_size = self.recipe_["batch_size"]
        chunks = (module._search_chunks(positions.size, batch_size) if padded else
                  [(min(batch_size, positions.size - start),) * 2
                   for start in range(0, positions.size, batch_size)])
        found, start = [], 0
        for taken, size in chunks:
            rows = order[mx.array(np.resize(positions[start:start + taken], size).astype(np.int32))]
            batch = data[rows].astype(mx.bfloat16) if bf16 and not padded else (
                gather_bf16(data, rows) if bf16 else data[rows])
            found.append(search(batch)[:taken])
            mx.eval(found[-1])
            start += taken
        found = (found[0] if len(found) == 1 else mx.concatenate(found)).astype(mx.uint32)
        rank = mx.cumsum(stale.astype(mx.int32)) - 1
        current = mx.where(stale, found[mx.maximum(rank, 0)], labels)
        counted = mx.where(stale, mx.array(UNCOUNTED, mx.uint32), labels)
        mx.eval(current, counted)
    lap(PARTS[1])
    weights = None if batches is None else mx.array(np.repeat(
        np.array([weight for weight, _ in batches], np.float32), [rows for _, rows in batches]))
    moved, routed = reroute_stats(data, order, counted, current, since, splits, centers, weights, half=bf16)
    mx.eval(moved, routed)
    lap(PARTS[2])
    measured["left"] = int(mx.sum(routed != current).item())
    clock[-1] = time.perf_counter()
    if batches is None:
        held = histogram(routed, k).astype(mx.float32)
    else:
        held, start = mx.zeros((k,), mx.float32), 0
        for index, (weight, rows) in enumerate(batches):
            held = held + weight * histogram(routed[start:start + rows], k).astype(mx.float32)
            start += rows
            if index % 32 == 31:
                mx.async_eval(held)
    mx.eval(held)
    lap(PARTS[3])
    return moved, held, routed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["deep1b-1M"])
    parser.add_argument("--k", type=int, default=16384)
    parser.add_argument("--epochs", nargs="+", type=float, default=[1.0, 2.0])
    parser.add_argument("--precision", nargs="+", default=["float32", "bfloat16"])
    parser.add_argument("--assignment", default="auto")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--settle", type=float, default=120.0,
                        help="longest wait for nominal thermal pressure before the timed fits")
    parser.add_argument("--faiss-source", type=Path, default=assess.FAISS_SOURCE)
    parser.add_argument("--cache", type=Path, default=assess.CACHE)
    args = parser.parse_args()
    assess.FAISS_SOURCE, assess.CACHE = args.faiss_source, args.cache
    original = OMeans._sort_out_closing
    print(f"{mx.device_info()['device_name']}, MLX {mx.__version__}, {args.k} centroids, seed {args.seed}")
    with mx.stream(mx.gpu):
        for name in args.datasets:
            x, _ = assess.load(name)
            label = Path(str(name)).name.removesuffix("-train.npy")
            for precision in args.precision:
                for epochs in args.epochs:
                    options = {"max_iter": epochs, "random_state": args.seed, "precision": precision,
                               "assignment": args.assignment, "compute_labels": False}
                    seconds = {}
                    for revival in ("mass", "cost"):
                        model = OMeans(args.k, revival=revival, **options)
                        prepared = model.prepare_device(x)
                        model.train_device(prepared)
                        settle(args.settle)
                        seconds[revival] = float(np.median(
                            [model.train_device(prepared).seconds for _ in range(args.repeats)]))
                    OMeans._sort_out_closing = timed_closing
                    try:
                        model.train_device(prepared)
                        measured.clear()
                        model.train_device(prepared)
                    finally:
                        OMeans._sort_out_closing = original
                    if not measured:
                        print(f"{label} {precision} epochs={epochs:g}: no centroid moved under the closing rows")
                        continue
                    closing = sum(measured[part] for part in PARTS)
                    print(f"{label} {precision} epochs={epochs:g} ({model.recipe_['search']} search): "
                          f"mass {seconds['mass']:.3f} s, cost {seconds['cost']:.3f} s; "
                          f"closing {1e3 * closing:.1f} ms ({closing / seconds['cost']:.1%} of the fit): "
                          + ", ".join(f"{part} {1e3 * measured[part]:.1f} ms" for part in PARTS)
                          + f"; {measured['stale'] / measured['rows']:.2%} of rows stale, "
                          f"{measured['following'] / measured['rows']:.1%} follow a split "
                          f"({measured['splits']} splits listed) and {measured['left'] / measured['rows']:.1%} "
                          "leave their centroid for another half", flush=True)


if __name__ == "__main__":
    main()
