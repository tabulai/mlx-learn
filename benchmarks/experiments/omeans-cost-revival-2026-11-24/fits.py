"""Held-out error of ``OMeans`` with either revival rule.

Fits one configuration per mode and scores it on the dataset's test split
with ``benchmarks.e_means.run.mse``. Modes: ``lib`` (``OMeans``, the mass
rule) and ``libcost`` (``OMeans(revival="cost")``); ``elib`` and ``elibcost``
are the same two rules of ``EMeans(recipe="faiss")`` with o-means' batch law,
for reference. The records have the fields ``analyze.py`` of the e-means
experiment reads.

    .venv/bin/python benchmarks/experiments/omeans-cost-revival-2026-11-24/fits.py \
        --datasets deep1b-1M spacev-1M --seeds 10 11 12 --epochs 1 2 --output results/library_grid.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "emeans-cost-revival-2026-11-24"))

import assess  # noqa: E402
from assess import base, train_mse  # noqa: E402

from mlxlearn.cluster import EMeans, OMeans  # noqa: E402


def model_for(mode, k, epochs, seed, options):
    revival = {"revival": "cost"} if mode.endswith("cost") else {}
    if mode.startswith("e"):
        return EMeans(k, max_iter=epochs, recipe="faiss", batch_law="throughput", random_state=seed,
                      compute_labels=False, **revival, **options)
    return OMeans(k, max_iter=epochs, random_state=seed, compute_labels=False, **revival, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["deep1b-1M"])
    parser.add_argument("--k", nargs="+", type=int, default=[16384])
    parser.add_argument("--seeds", nargs="+", type=int, default=[10])
    parser.add_argument("--epochs", nargs="+", type=float, default=[1.0, 2.0])
    parser.add_argument("--modes", nargs="+", default=["lib", "libcost"],
                        choices=["lib", "libcost", "elib", "elibcost"])
    parser.add_argument("--option", type=json.loads, default={},
                        help="JSON dictionary of further estimator options")
    parser.add_argument("--faiss-source", type=Path, default=assess.FAISS_SOURCE)
    parser.add_argument("--cache", type=Path, default=assess.CACHE)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    assess.FAISS_SOURCE, assess.CACHE = args.faiss_source, args.cache
    done = set()
    if Path(args.output).exists():
        # A run resumes by key: finished configurations are not repeated.
        with open(args.output) as handle:
            for line in handle:
                r = json.loads(line)
                done.add((r["dataset"], r["k"], r["seed"], r["epochs"], r["mode"]))
    with mx.stream(mx.gpu):
        for name in args.datasets:
            x, test = assess.load(name)
            # A dataset given as ``<name>-train.npy`` is recorded by its name.
            name = Path(name).name.removesuffix("-train.npy")
            for k in args.k:
                for seed in args.seeds:
                    for epochs in args.epochs:
                        for mode in args.modes:
                            if (name, k, seed, epochs, mode) in done:
                                continue
                            model = model_for(mode, k, epochs, seed, args.option).fit(x)
                            centers = model.cluster_centers_
                            stats = model.iteration_stats_
                            record = {
                                "dataset": name, "n": len(x), "d": x.shape[1], "k": k, "seed": seed,
                                "epochs": epochs, "mode": mode, "options": args.option,
                                "test_mse": base.mse(centers, test), "train_mse": train_mse(x, centers),
                                "seconds": model.optimization_time_, "splits": model.n_splits_,
                                "steps": model.n_steps_, "batch_size": model.recipe_["batch_size"],
                                "search": model.recipe_.get("search"),
                                "search_fallback_step": model.recipe_.get("search_fallback_step"),
                                "closing": model.recipe_.get("closing"),
                                "closing_moves": model.recipe_.get("closing_moves"),
                                "evaluated_fraction": [s.get("evaluated_fraction") for s in stats],
                                "splits_by_pass": [s["splits"] for s in stats],
                                "device": mx.device_info()["device_name"], "mlx": mx.__version__,
                            }
                            with open(args.output, "a") as handle:
                                handle.write(json.dumps(record) + "\n")
                            print(f"{name} k={k} seed={seed} epochs={epochs:g} {mode:8s} "
                                  f"test={record['test_mse']:.6g} train={record['train_mse']:.6g} "
                                  f"t={record['seconds']:.2f}s splits={record['splits']} "
                                  f"search={record['search']}", flush=True)


if __name__ == "__main__":
    main()
