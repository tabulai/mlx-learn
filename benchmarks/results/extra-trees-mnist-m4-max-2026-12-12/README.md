# ExtraTrees fit on full MNIST

Unlimited-depth ExtraTrees fit took **16.0% less time** than the previous
mlx-learn build in a direct comparison. Relative to all-core scikit-learn,
the final build measured **10.07×** in alternating fits and **10.04×** in
the 21-fit run. The two shorter checks came in just below 10×.

We trained 100 unlimited-depth trees on the standard 60,000 training images
and evaluated the 10,000 test images. The input was contiguous float32 with
784 unscaled pixel values per row. Both classifiers used Gini, the default
square-root feature count, all rows in every tree and seed 42.

The M4 Max has 16 CPU cores and 128 GiB of memory. These runs used Python
3.14.2, scikit-learn 1.9.1 with `n_jobs=-1`, and mlx-learn in automatic
mode with Metal and CPU workers. Fit times include input conversion and
model construction. Dataset loading, warmup, inference and correctness
checks were outside the fit timer.

## Unlimited-depth fit times

Each speedup divides the median scikit-learn time by the median mlx-learn
time from the same run. Times are milliseconds.

| Run | scikit-learn | mlx-learn | Speedup |
|---|---:|---:|---:|
| [Previous build, 7 fits](before.json) | 1,265.45 | 141.82 | 8.92× |
| [Updated build, 7 fits](after.json) | 1,265.66 | 126.84 | 9.98× |
| [Updated build, 12 alternating pairs](paired.json) | 1,359.82 | 135.04 | 10.07× |
| [Updated build, 5 fits per depth](all-depths.json) | 2,153.63 | 216.14 | 9.96× |
| [Updated build, 21 fits](sustained.json) | 2,282.20 | 227.28 | 10.04× |

Both implementations took substantially longer in the last two runs.
Compare times within a row. The estimates support roughly 10× on this
machine, with little margin for run-to-run variation.

The [alternating benchmark](../../experiments/extra-trees-mnist-2026-12-12/paired.py)
warmed both classifiers, then reversed their execution order in each successive
pair. Individual speedups ranged from 9.70× to 10.29×. Six of 12 pairs
reached 10×. The median of those individual ratios was 9.994×.

The last pair matched exactly on **2,050,662 nodes**. The comparison checked
child indices, features, thresholds, impurities, sample counts, weighted counts,
values and missing-value directions on split nodes. Both models returned
identical test labels and probabilities with **97.23% accuracy**.

## Effect of the implementation changes

The [before/after comparison](matrix.json) alternated the saved native
extensions and Python wrapper with the updated build for six measured fits
per version. Tree hashes matched on all 26 workloads. This isolates changes
to mlx-learn from variation in the scikit-learn reference.

| MNIST, 100 trees in automatic mode | Before (ms) | After (ms) |
|---|---:|---:|
| ExtraTrees, unlimited depth | 153.38 | 128.85 |
| ExtraTrees, unlimited depth with bootstrap | 107.36 | 100.46 |
| ExtraTrees, depth 8 | 41.62 | 34.27 |
| ExtraTrees, depth 12 | 101.77 | 82.84 |
| RandomForest, unlimited depth with default bootstrap | 146.09 | 145.77 |

The difference on default RandomForest was small. RandomForest on the much smaller digits
workload went from 1.68 to 1.72 ms.

- For unbootstrapped hybrid ExtraTrees, Metal gathers rows in class order
  while creating both byte layouts. Stable partitions preserve that order
  across the handoff to the CPU. Caller-owned input stays unchanged.
- The CPU reuses class boundaries and NEON masks across candidate features.
  It computes the integer split for scoring and reconstructs the double
  threshold for each new winner. Sparse scans compact matches without a
  branch per nonzero entry.
- Compact tree frames store class counts in the output format. Products
  still use 64-bit arithmetic.
- Deep, two-wave hybrid fits give the first GPU batch less work so CPU
  workers can resume trees earlier.

## Reproduction

From the repository root with the native extensions built, run the following
commands on an otherwise idle machine. The seven-fit command also produced
`before.json` on the pre-change build.

```sh
export PYTHONPATH=src:.
python -m benchmarks.random_forest_mnist --estimator extra-trees --depth none --skip-sk1 --repeats 7 --predict-repeats 9 --output after.json
python benchmarks/experiments/extra-trees-mnist-2026-12-12/paired.py paired.json
python -m benchmarks.random_forest_mnist --estimator extra-trees --include-gpu --skip-sk1 --repeats 5 --predict-repeats 9 --output all-depths.json
python -m benchmarks.random_forest_mnist --estimator extra-trees --depth none --skip-sk1 --repeats 21 --predict-repeats 9 --output sustained.json
```

For the native comparison, save the pre-change `_forest.py` and both
`_forest_cpu_native` and `_forest_metal` extension modules in the same
directory before rebuilding. With `BASE` set to that directory, run

```sh
python benchmarks/experiments/forest-training-2026-12-12/compare.py "$BASE" --baseline-wrapper "$BASE/_forest.py" --suite main --repeats 6 matrix.json
```
