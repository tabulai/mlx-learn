"""Peak GPU memory of an ``OMeans`` fit with cost-based revival over one with the mass rule.

The closing of the cost rule keeps the labels and the order of its closing
rows on the GPU and sorts the rows out when training ends. This prints the
peak of a ``revival="cost"`` fit over the peak of a ``revival="mass"`` fit
with the same seed and budget, in bytes per closing row, for the two-level
search on a synthetic mixture. Below two epochs the closing rows are those
of the whole fit; from two epochs up they are those of the last pass, and
the mass rule's own last pass can hold the peak.

    .venv/bin/python benchmarks/experiments/cost-revival-lineage-2026-12-25/closing_memory.py
"""

from __future__ import annotations

import argparse

import mlx.core as mx
import numpy as np

from mlxlearn.cluster import OMeans


def peak(model, x):
    """Peak memory of one fit from resident inputs over the memory held before it, after a first fit."""
    prepared = model.prepare_device(x)
    model.train_device(prepared)
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    result = model.train_device(prepared)
    mx.synchronize()
    return mx.get_peak_memory() - before, int(result.split_count.item())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", type=int, nargs="+", default=[4_000_000, 8_000_000])
    parser.add_argument("--epochs", type=float, nargs="+", default=[1, 1.5, 2])
    parser.add_argument("--features", type=int, default=8)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    print(f"{mx.device_info()['device_name']}, MLX {mx.__version__}, {args.k} centroids, {args.features} features, "
          f"seed {args.seed}", flush=True)
    for n in args.rows:
        rng = np.random.default_rng(0)
        modes = rng.normal(size=(args.k // 2, args.features)).astype(np.float32) * 4
        x = modes[rng.integers(0, len(modes), n)] + rng.normal(size=(n, args.features)).astype(np.float32)
        for epochs in args.epochs:
            peaks = {}
            for revival in ("mass", "cost"):
                model = OMeans(args.k, max_iter=epochs, random_state=args.seed, revival=revival,
                               assignment="two_level", n_cells=16, n_probe=4, compute_labels=False)
                peaks[revival] = peak(model, x)
            rows = n if epochs >= 2 else int(n * epochs)
            print(f"{n} rows, {epochs:g} epochs: mass rule {peaks['mass'][0] / 2**20:.0f} MiB, cost rule "
                  f"{peaks['cost'][0] / 2**20:.0f} MiB, {(peaks['cost'][0] - peaks['mass'][0]) / rows:+.1f} bytes "
                  f"per closing row ({peaks['cost'][1]} moves)", flush=True)


if __name__ == "__main__":
    main()
