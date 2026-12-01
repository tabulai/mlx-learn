"""What cost-based revival adds to one o-means training batch, stage by stage.

Takes the centroids of a one-epoch ``OMeans`` fit, builds the cells and times
each stage of a training batch with and without the margin, the two variants
taking turns so that both see the same machine state. Every timed block starts
at nominal thermal pressure where the machine reaches it within a minute.

    .venv/bin/python benchmarks/experiments/omeans-cost-revival-2026-11-24/stage_bench.py \
        --dataset spacev-1M --output results/stages_spacev.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "emeans-cost-revival-2026-11-24"))

import assess  # noqa: E402
from benchmarks.e_means.omeans_compare import settle, thermal_pressure, worst_pressure  # noqa: E402

from mlxlearn._kernels.e_means import (  # noqa: E402
    assign,
    batch_stats,
    ema_update,
    gather_bf16,
    removal_stats,
    removal_update,
    selected_distances,
)
from mlxlearn._kernels.o_means import (  # noqa: E402
    build_cells,
    probe_cells,
    reduce_links,
    sorted_mirror,
    tiled_scan,
    two_level_assign,
)
from mlxlearn.cluster import OMeans  # noqa: E402
from mlxlearn.cluster._e_means import (  # noqa: E402
    ClosingLog,
    _normalize,
    removal_plan,
    revive,
    revive_by_cost,
    split_plan,
)
from mlxlearn.cluster._o_means import split_closing  # noqa: E402

PRESSURES = []


def once(function):
    start = time.perf_counter()
    outputs = function()
    mx.eval(*outputs)
    mx.synchronize()
    return (time.perf_counter() - start) * 1e3


def paired(first, second, rounds=6, repeats=5):
    """Median milliseconds of two functions measured in alternating blocks."""
    a, b = [], []
    for function in (first, second):
        once(function)
        once(function)
    for index in range(rounds):
        pair = ((first, a), (second, b)) if index % 2 == 0 else ((second, b), (first, a))
        for function, times in pair:
            _, before = settle(60.0)
            times += [once(function) for _ in range(repeats)]
            PRESSURES.append(worst_pressure(before, thermal_pressure()))
    return round(float(np.median(a)), 3), round(float(np.median(b)), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", default="spacev-1M")
    parser.add_argument("--k", type=int, default=16384)
    parser.add_argument("--rows", type=int, default=32768)
    parser.add_argument("--precision", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--faiss-source", type=Path, default=assess.FAISS_SOURCE)
    parser.add_argument("--cache", type=Path, default=assess.CACHE)
    parser.add_argument("--output")
    args = parser.parse_args()
    assess.FAISS_SOURCE, assess.CACHE = args.faiss_source, args.cache
    with mx.stream(mx.gpu):
        x, _ = assess.load(args.dataset)
        n, d = x.shape
        k, bf16 = args.k, args.precision == "bfloat16"
        model = OMeans(k, max_iter=1.0, random_state=args.seed, precision=args.precision,
                       assignment="two_level", compute_labels=False).fit(x)
        recipe = model.recipe_
        centers, offset = mx.array(model.ema_centers_), mx.array(model.offset_)
        cells = build_cells(centers if bf16 else centers - offset, recipe["n_cells"], 4,
                            rng=np.random.RandomState(args.seed))
        order = mx.array(np.sort(np.random.RandomState(args.seed).permutation(n)[:args.rows]), dtype=mx.int32)
        data = mx.array(x)
        batch = gather_bf16(data, order) if bf16 else data[order]
        search_batch = batch if bf16 else batch - offset
        child = mx.full((k,), -1, dtype=mx.int32)
        n_probe = recipe["n_probe"]

        def mirror():
            return sorted_mirror(centers, cells, offset=None if bf16 else offset, precision=args.precision)

        table, norms = mirror()
        probes = probe_cells(search_batch, cells, n_probe)
        scores, positions, seconds = tiled_scan(search_batch, table, norms, probes, cells, second=True)
        labels, _, _, margins = two_level_assign(search_batch, table, norms, cells, n_probe, child, second=True)
        axes = _normalize(mx.random.normal((k, d), key=mx.random.key(args.seed)))
        sums, counts = batch_stats(batch, labels, k)
        axis_sums, costs = removal_stats(batch, labels, margins, centers, axes)
        mass = counts + 1.0
        long_axis, removal, axes, lengths = removal_update(
            mx.zeros((k, d), mx.float32), mx.zeros((k,), mx.float32), axis_sums, costs, axes, 0.5)
        bounds = (mx.min(data, axis=0), mx.max(data, axis=0))
        mx.eval(centers, offset, data, batch, search_batch, table, norms, probes, scores, positions, seconds,
                labels, margins, axes, sums, counts, axis_sums, costs, mass, long_axis, removal, lengths,
                *bounds, *cells.arrays())
        dense_labels, _, dense_margins = assign(search_batch, centers if bf16 else centers - offset,
                                                precision=args.precision, second=True)
        # How the margins of the probed cells compare with those of a full search.
        scale = mx.max(norms)
        same = mx.abs(margins - dense_margins) <= 1e-5 * scale
        # A dataset given as ``<name>-train.npy`` is recorded by its name.
        record = {"dataset": Path(args.dataset).name.removesuffix("-train.npy"), "n": n, "d": d, "k": k,
                  "rows": args.rows,
                  "precision": args.precision, "cells": recipe["n_cells"], "probes": n_probe,
                  "device": mx.device_info()["device_name"], "mlx": mx.__version__,
                  "labels_equal_dense": float(mx.mean((dense_labels == labels).astype(mx.float32)).item()),
                  "finite_margins": float(mx.mean(mx.isfinite(margins).astype(mx.float32)).item()),
                  "margins_equal_dense": float(mx.mean(same.astype(mx.float32)).item()),
                  "margin_sum_over_dense": float((mx.sum(margins) / mx.sum(dense_margins)).item())}
        print(json.dumps(record), flush=True)

        def batch_step(cost):
            # One training batch as ``OMeans.train_device`` runs it, without the revival check.
            table, norms = mirror()
            if cost:
                found, _, evaluated, margin = two_level_assign(
                    search_batch, table, norms, cells, n_probe, child, second=True)
                extra = removal_stats(batch, found, margin, centers, axes)
            else:
                found, _, evaluated = two_level_assign(search_batch, table, norms, cells, n_probe, child)
            distances = selected_distances(batch, centers.astype(mx.bfloat16) if bf16 else centers, found)
            s, c = batch_stats(batch, found, k)
            new_centers, new_mass = ema_update(centers, mass, s, c, 0.07)
            outputs = [new_centers, new_mass, mx.sum(distances), evaluated]
            if cost:
                outputs.extend(removal_update(long_axis, removal, *extra, axes, 0.07))
            return outputs

        uniform = mx.random.uniform(shape=(k,), key=mx.random.key(args.seed))
        mx.eval(uniform)

        def mass_check(closing):
            # A revival check of either rule, with what it does to the closing sums: the mass
            # rule halves a donor's sums in a recency-weighted mean, the cost rule drops the
            # sums of the moved centroids and records the check for the end of training.
            plan = split_plan(mass, uniform, recipe["unused_threshold"])
            outputs = list(revive(centers, mass, uniform, recipe["unused_threshold"],
                                  recipe["split_epsilon"], precision=args.precision, plan=plan)[:3])
            return outputs + (list(split_closing(sums, counts, plan)) if closing else [])

        def cost_check(closing):
            plan = removal_plan(removal, mass, lengths)
            outputs = list(revive_by_cost(centers, mass, long_axis, removal, axes, lengths, plan, bounds,
                                          precision=args.precision)[:6])
            if closing:
                log = ClosingLog(k)
                log.rows(labels)
                outputs += log.check(plan) + [mx.where(plan[0][:, None], 0.0, sums), mx.where(plan[0], 0.0, counts)]
            return outputs

        pairs = {
            "training batch": (lambda: batch_step(False), lambda: batch_step(True)),
            "two-level assignment": (
                lambda: two_level_assign(search_batch, table, norms, cells, n_probe, child)[:2],
                lambda: two_level_assign(search_batch, table, norms, cells, n_probe, child, second=True)[::3]),
            "scan": (lambda: tiled_scan(search_batch, table, norms, probes, cells),
                     lambda: tiled_scan(search_batch, table, norms, probes, cells, second=True)),
            "reduce": (lambda: reduce_links(search_batch, table, norms, scores, positions, cells, child),
                       lambda: reduce_links(search_batch, table, norms, scores, positions, cells, child,
                                            seconds=seconds)),
            "statistics: sums and counts | removal cost and axis sums": (
                lambda: batch_stats(batch, labels, k),
                lambda: removal_stats(batch, labels, margins, centers, axes)),
            "EMA: centroids | revival statistics and axes": (
                lambda: ema_update(centers, mass, sums, counts, 0.07),
                lambda: removal_update(long_axis, removal, axis_sums, costs, axes, 0.07)),
            "revival check, every fifth batch": (lambda: mass_check(False), lambda: cost_check(False)),
            "revival check with its part in the closing mean": (
                lambda: mass_check(True), lambda: cost_check(True)),
            "full search without | with the margin": (
                lambda: assign(search_batch, centers if bf16 else centers - offset,
                               precision=args.precision),
                lambda: assign(search_batch, centers if bf16 else centers - offset,
                               precision=args.precision, second=True)),
        }
        for name, (plain, cost) in pairs.items():
            first, second = paired(plain, cost)
            record[name] = [first, second]
            print(f"{name:58s} {first:8.3f} ms | {second:8.3f} ms  ({100 * (second / first - 1):+.1f}%)",
                  flush=True)
        record["thermal_pressure"] = worst_pressure(*PRESSURES)
        print(f"worst thermal pressure level during timed blocks: {record['thermal_pressure']}")
        if args.output:
            Path(args.output).write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
