"""How far two fits with one seed agree, under either revival rule.

``fits`` repeats whole fits of ``EMeans(recipe="faiss")`` and ``OMeans`` in
one process. For every fit it records the held-out error, the revival moves
of each pass, a hash of the centroids and the number of centroids that equal
those of the configuration's first fit bit for bit. ``kernels`` calls the
searches, the cell build of the two-level search and the statistics kernels
again and again on one training batch and counts the distinct results.

    .venv/bin/python benchmarks/experiments/cost-revival-repeat-fits-2026-12-25/repeat.py fits \
        --output benchmarks/experiments/cost-revival-repeat-fits-2026-12-25/results/fits_m4_max.jsonl
    .venv/bin/python benchmarks/experiments/cost-revival-repeat-fits-2026-12-25/repeat.py kernels \
        --output benchmarks/experiments/cost-revival-repeat-fits-2026-12-25/results/kernels_m4_max.jsonl

Both append to ``--output``: the recorded fits are three runs, one per
``--seed`` (10, 11 and 12). In a git worktree pass ``--faiss-source`` with
the faiss checkout of the main checkout, as for the e-means experiment whose
loader this reuses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "emeans-cost-revival-2026-11-24"))

import assess  # noqa: E402
from assess import base  # noqa: E402

from mlxlearn._kernels.e_means import assign, batch_stats, removal_stats  # noqa: E402
from mlxlearn._kernels.o_means import build_cells, sorted_mirror, two_level_assign  # noqa: E402
from mlxlearn.cluster import EMeans, OMeans  # noqa: E402
from mlxlearn.cluster._o_schedule import num_cells, num_probes  # noqa: E402

# Distinct results of one kernel that are kept apart; further ones count as "other".
KEPT = 16


def model_for(kind, k, epochs, seed, revival):
    """The estimators of the ``lib`` and ``libcost`` arms of the two experiments."""
    options = {"max_iter": epochs, "random_state": seed, "compute_labels": False, "revival": revival}
    return EMeans(k, recipe="faiss", **options) if kind == "emeans" else OMeans(k, **options)


def append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def fits(args):
    for name in args.datasets:
        x, test = assess.load(name)
        label = Path(str(name)).name.removesuffix("-train.npy")
        for kind in args.estimators:
            for epochs in args.epochs:
                for revival in args.revival:
                    scores, first = {}, None
                    record = {"dataset": label, "n": len(x), "d": x.shape[1], "k": args.k, "seed": args.seed,
                              "epochs": epochs, "estimator": kind, "revival": revival, "process": os.getpid(),
                              "device": mx.device_info()["device_name"], "mlx": mx.__version__,
                              "test_mse": [], "moves": [], "moves_by_pass": [], "digest": [],
                              "centroids_equal_to_first_fit": []}
                    for _ in range(args.repeats):
                        model = model_for(kind, args.k, epochs, args.seed, revival).fit(x)
                        centers = np.ascontiguousarray(model.cluster_centers_)
                        digest = hashlib.sha256(centers.tobytes()).hexdigest()[:16]
                        if digest not in scores:
                            # Equal centroids have one score.
                            scores[digest] = base.mse(centers, test)
                        first = centers if first is None else first
                        record["test_mse"].append(scores[digest])
                        record["moves"].append(int(model.n_splits_))
                        record["moves_by_pass"].append([int(s["splits"]) for s in model.iteration_stats_])
                        record["digest"].append(digest)
                        record["centroids_equal_to_first_fit"].append(int((centers == first).all(axis=1).sum()))
                    record.update(search=model.recipe_.get("search", "dense"), batch_size=model.recipe_["batch_size"],
                                  steps=int(model.n_steps_), distinct=len(scores))
                    append(Path(args.output), record)
                    values = record["test_mse"]
                    print(f"{label} {kind} {revival} epochs={epochs:g}: {len(scores)} distinct of {args.repeats}, "
                          f"held-out error {min(values):.9g} to {max(values):.9g} "
                          f"({100 * (max(values) / min(values) - 1):.4f}%), moves {min(record['moves'])} to "
                          f"{max(record['moves'])}", flush=True)


def same(outputs, kept):
    """Whether every array of ``outputs`` equals its counterpart, one flag per kept result."""
    return [mx.all(mx.stack([mx.all(a == b) for a, b in zip(outputs, result, strict=True)])) for result in kept]


def spread(outputs, reference):
    """Per array: how many elements differ from the reference and by how much at most."""
    found = []
    for a, b in zip(outputs, reference, strict=True):
        differs = a != b
        if a.dtype == mx.float32:
            finite = differs & mx.isfinite(a) & mx.isfinite(b)
            found.append((mx.sum(differs), mx.max(mx.where(finite, mx.abs(a - b), 0.0))))
        else:
            found.append((mx.sum(differs), mx.array(0.0)))
    return found


def kernels(args):
    for name in args.datasets:
        x, _ = assess.load(name)
        probe(x, Path(str(name)).name.removesuffix("-train.npy"), args)


def probe(x, label, args):
    """Call each kernel ``args.calls`` times on one batch of ``x`` and record its results."""
    n, d = x.shape
    k, seed = args.k, args.seed
    # The centroids of a one-epoch fit and one batch of training rows.
    model = model_for("emeans", k, 1.0, seed, "cost").fit(x)
    centers, offset = mx.array(model.cluster_centers_), mx.array(model.offset_)
    batch = mx.array(x[np.sort(np.random.RandomState(seed).permutation(n)[:args.rows])])
    axes = mx.random.normal((k, d), key=mx.random.key(seed))
    axes = axes / mx.linalg.norm(axes, axis=1, keepdims=True)
    searched, search_centers = batch - offset, centers - offset
    labels, _, margins = assign(searched, search_centers, second=True)
    cell_count = num_cells(k)
    n_probe = num_probes(k, d, cell_count)
    cells = build_cells(search_centers, cell_count, 4, rng=np.random.RandomState(seed))
    mirror, norms = sorted_mirror(centers, cells, offset=offset, precision="float32")
    child = mx.full((k,), -1, dtype=mx.int32)
    mx.eval(centers, offset, batch, axes, searched, search_centers, labels, margins, mirror, norms, child,
            *cells.arrays())

    def two_level():
        found = two_level_assign(searched, mirror, norms, cells, n_probe, child, second=True)
        return found[0], found[1], found[3]

    def cell_build():
        # k-means over the centroids, as before the first two-level search of a fit.
        built = build_cells(search_centers, cell_count, 4, rng=np.random.RandomState(seed))
        return built.centres, built.order

    calls = {
        "full search": (("labels", "distances", "margins"),
                        lambda: assign(searched, search_centers, second=True)),
        "two-level search": (("labels", "scores", "margins"), two_level),
        "cell build": (("cell centres", "centroid order"), cell_build),
        "batch sums": (("sums", "counts"), lambda: batch_stats(batch, labels, k)),
        "removal statistics": (("axis sums", "costs"),
                               lambda: removal_stats(batch, labels, margins, centers, axes)),
    }
    for title, (names, call) in calls.items():
        kept = [tuple(call())]
        mx.eval(*kept[0])
        counts, other = [1], 0
        differing = [0] * len(names)
        largest = [0.0] * len(names)
        for _ in range(args.calls - 1):
            outputs = tuple(call())
            flags = same(outputs, kept)
            gaps = spread(outputs, kept[0])
            mx.eval(*outputs, *flags, *(part for pair in gaps for part in pair))
            match = next((index for index, flag in enumerate(flags) if flag.item()), None)
            if match is not None:
                counts[match] += 1
            elif len(kept) < KEPT:
                kept.append(outputs)
                counts.append(1)
            else:
                other += 1
            for index, (count, gap) in enumerate(gaps):
                differing[index] = max(differing[index], int(count.item()))
                largest[index] = max(largest[index], float(gap.item()))
        scale = [float(mx.max(mx.where(mx.isfinite(a), mx.abs(a), 0.0)).item())
                 if a.dtype == mx.float32 else None for a in kept[0]]
        record = {"dataset": label, "n": n, "d": d, "k": k, "seed": seed, "rows": args.rows,
                  "kernel": title, "calls": args.calls, "results": counts, "further_results": other,
                  "outputs": list(names), "most_elements_differing_from_first": differing,
                  "largest_difference_from_first": largest, "largest_magnitude": scale,
                  "process": os.getpid(), "device": mx.device_info()["device_name"], "mlx": mx.__version__}
        append(Path(args.output), record)
        print(f"{label} {title}: {args.calls} calls gave {len(counts) + (other > 0)} result(s) "
              f"{counts}{' and more' if other else ''}; "
              + ", ".join(f"{n_} differ in up to {c} elements by up to {g:.3g}"
                          for n_, c, g in zip(names, differing, largest, strict=True)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["fits", "kernels"])
    parser.add_argument("--datasets", nargs="+",
                        default=["deep1b-1M", "spacev-1M", "fb-ssnpp-1M", "imagenet-clip-512-normalized",
                                 "vibe-glove"])
    parser.add_argument("--k", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--estimators", nargs="+", default=["emeans", "omeans"], choices=["emeans", "omeans"])
    parser.add_argument("--revival", nargs="+", default=["mass", "cost"], choices=["mass", "cost"])
    parser.add_argument("--epochs", nargs="+", type=float, default=[1.0, 2.0])
    parser.add_argument("--repeats", type=int, default=6, help="fits per configuration")
    parser.add_argument("--rows", type=int, default=32768, help="rows of the batch the kernels see")
    parser.add_argument("--calls", type=int, default=1000, help="calls of each kernel")
    parser.add_argument("--faiss-source", type=Path, default=assess.FAISS_SOURCE)
    parser.add_argument("--cache", type=Path, default=assess.CACHE)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    assess.FAISS_SOURCE, assess.CACHE = args.faiss_source, args.cache
    with mx.stream(mx.gpu):
        (fits if args.command == "fits" else kernels)(args)


if __name__ == "__main__":
    main()
