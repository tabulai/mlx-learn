# Forest review on Apple M4 Max · December 12, 2026

## Full MNIST against scikit-learn

Both classifiers used 100 trees, unlimited depth, Gini, square-root feature
sampling and seed 42. ExtraTrees used all rows and RandomForest used its
default bootstrap. We fit on 60,000 unscaled float32 images and evaluated
10,000 test images. The machine had 16 CPU cores and 128 GiB of memory,
with Python 3.14.2, scikit-learn 1.9.1 and MLX 0.32.4.

| Classifier | scikit-learn, all cores | mlx-learn, automatic | Fit speedup | Test accuracy |
|---|---:|---:|---:|---:|
| [ExtraTrees](extra-trees-mnist.json) | 1,317.51 ms | 129.60 ms | 10.17× | 97.23% |
| [RandomForest](random-forest-mnist.json) | 1,699.46 ms | 147.66 ms | 11.51× | 96.91% |

Speedup divides the two median fit times. Timing includes input preparation
inside `fit` and model construction. Data loading, warmup and prediction
are outside the fit timer. Both automatic fits used Metal and CPU workers.

ExtraTrees ran 12 alternating pairs after warmup. The median of the
individual ratios was 10.03×, with seven pairs reaching 10×. The last
pair matched on all 2,050,662 nodes, including thresholds, counts, impurity,
values and missing-value directions at splits. RandomForest ran seven
timed fits per implementation and produced 997,878 nodes in each.
Both classifiers exactly matched scikit-learn's test labels and probabilities.

## Changes from the previous mlx-learn build

The [training comparison](matrix.json) used the Python wrapper and native
extensions saved just before this review. It alternated build order for six
timed fits after warmup. All 26 workloads used the same solver across builds
and matched on hashes of packed nodes, class values, weighted sample counts
and missing-value directions in the warmup fits. Times below are medians
from this separate comparison, in milliseconds.

| MNIST, 100 unlimited-depth trees | ExtraTrees before | After | RandomForest before | After |
|---|---:|---:|---:|---:|
| Automatic, default sampling | 124.10 | 124.24 | 140.73 | 139.68 |
| CPU, default sampling | 171.91 | 158.92 | 168.74 | 168.51 |
| Automatic, bootstrap for both | 98.36 | 97.61 | 140.73 | 139.68 |
| CPU, all rows for both | 171.91 | 158.92 | 248.10 | 247.39 |

CPU ExtraTrees now groups rows by class once for all unbootstrapped trees.
Default CPU fit time fell 7.6%. Default automatic times changed by less
than 1%. At 32 trees the automatic fits took 3.0% longer for ExtraTrees
and 3.8% longer for RandomForest.

The six-fit digits run showed a 0.24 ms slowdown for RandomForest. In
[100 alternating fits per build](digits.json), median time rose from
1.628 to 1.648 ms for RandomForest and from 1.743 to 1.758 ms for
ExtraTrees. Both differences were smaller than the variation within a run.

## CPU prediction

The [query comparison](queries.json) used the same fitted trees in both
CPU extensions, with one warmup and ten timed rounds in alternating order.
Both forests selected the preorder layout. Native output bytes matched
on all 10,000 queries for each operation and dtype. The table gives median
milliseconds, separating plan creation from calls with the plan cached.

| Operation | ExtraTrees before | After | RandomForest before | After |
|---|---:|---:|---:|---:|
| Prepare plan | 8.025 | 4.018 | 3.077 | 1.693 |
| Float32 predict | 6.985 | 6.975 | 5.222 | 5.239 |
| Float32 predict_proba | 6.988 | 7.022 | 5.241 | 5.238 |
| Float32 apply | 6.123 | 6.094 | 4.499 | 4.562 |
| Float64 predict | 8.083 | 7.912 | 5.800 | 5.612 |
| Float64 predict_proba | 8.158 | 7.833 | 5.826 | 5.700 |
| Float64 apply | 7.035 | 6.733 | 4.952 | 4.838 |

Choosing the layout before copying leaf values avoids building deep plans
twice. The CPU stores one 16-byte node record for both input types, saving
31.3 MiB for ExtraTrees and 15.2 MiB for RandomForest in these plans.
This saving excludes leaf probabilities, offsets and the fitted trees.
Cached float32 timings changed by at most 1.5%. Cached float64 queries took
2–4% less time with batch conversion for frequently revisited features.

## Reproduction

From the repository root, use a Python environment with the native
extensions built and MNIST available. For the last two commands, set
`BASE` to a directory containing the earlier `_forest.py`,
`_forest_cpu_native` and `_forest_metal` extensions for the same Python ABI.
The baseline was a local working copy. Its binaries are excluded from this report.

```sh
export PYTHONPATH=src:.
python benchmarks/experiments/extra-trees-mnist-2026-12-12/paired.py extra-trees-mnist.json
python -m benchmarks.random_forest_mnist --estimator random-forest --depth none \
    --skip-sk1 --repeats 7 --predict-repeats 9 --output random-forest-mnist.json
python benchmarks/experiments/forest-training-2026-12-12/compare.py "$BASE" \
    --baseline-wrapper "$BASE/_forest.py" --suite main --repeats 6 matrix.json
python benchmarks/experiments/forest-training-2026-12-12/compare.py "$BASE" \
    --baseline-wrapper "$BASE/_forest.py" --suite digits --repeats 100 digits.json
python benchmarks/experiments/forest-review-2026-12-12/queries.py "$BASE" queries.json
```
