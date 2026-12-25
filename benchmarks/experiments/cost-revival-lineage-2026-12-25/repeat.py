"""Fit one configuration several times and print the distinct held-out errors.

Batch sums are float32 atomics, so two fits of one configuration can differ
in the last bits, and a rounding difference can change which centroids move.
This fits ``OMeans`` and ``EMeans(recipe="faiss")`` with both revival rules
at one and two epochs and reports the spread of the held-out error.

    .venv/bin/python benchmarks/experiments/cost-revival-lineage-2026-12-25/repeat.py \
        --datasets deep1b-1M spacev-1M
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "emeans-cost-revival-2026-11-24"))

import assess  # noqa: E402
from assess import base  # noqa: E402

from mlxlearn.cluster import EMeans, OMeans  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["deep1b-1M"])
    parser.add_argument("--k", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--fits", type=int, default=6)
    args = parser.parse_args()
    for dataset in args.datasets:
        x, test = assess.load(dataset)
        name = Path(dataset).name.removesuffix("-train.npy")
        for label in ("OMeans", "EMeans"):
            for epochs in (1, 2):
                for revival in ("mass", "cost"):
                    errors = []
                    for _ in range(args.fits):
                        options = {"max_iter": epochs, "random_state": args.seed, "revival": revival,
                                   "compute_labels": False}
                        model = (OMeans(args.k, **options) if label == "OMeans"
                                 else EMeans(args.k, recipe="faiss", **options))
                        errors.append(base.mse(model.fit(x).cluster_centers_, test))
                    spread = 100 * (max(errors) - min(errors)) / min(errors)
                    print(f"{name} {label} {epochs} epoch(s) {revival}: {len(set(errors))} distinct results in "
                          f"{args.fits} fits, spread {spread:.4f}%: "
                          + " ".join(f"{error:.7g}" for error in sorted(set(errors))), flush=True)


if __name__ == "__main__":
    main()
