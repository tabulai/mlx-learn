# RandomForestClassifier on the M4 Max · December 12, 2026

The best MNIST accuracy was **96.91%** with unlimited depth. In automatic mode,
100 trees trained in **135.0 ms** and classified the 10,000 test images in
**2.76 ms** after warmup. That is **12.40× faster to fit** and **9.67× faster
to predict** than scikit-learn with all 16 CPU cores available.

Across ten standard workloads, auto trained **9.26× to 56.82× faster**
than all-core scikit-learn. The eight general workloads ranged from
**2.23× to 11.74× faster**.

In [paired MNIST runs](#same-environment-mnist-comparison), the review fixes
eliminated three label disagreements with scikit-learn. At unlimited depth
the fixes increased warm prediction time by 1.15 ms per 10,000 images.
Five [binary CPU workloads](#changes-in-cpu-query-time) also took longer
to return probabilities.

## MNIST

The OpenML `mnist_784` version 1 split uses the first 60,000 images for
training and the final 10,000 for testing, with 784 unscaled float32 pixels
per image. All three mlx-learn modes returned exactly the same labels as
all-core scikit-learn at each depth. Both implementations built the same
number of nodes. Times below are milliseconds for the full split.

### Fit times

| Depth | Auto | CPU | GPU | sklearn all | sklearn one | Auto vs all | Auto vs one | Accuracy | Nodes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 37.2 | 59.6 | 73.6 | 863.7 | 8,921.4 | 23.22× | 239.86× | 92.85% | 49,484 |
| 12 | 85.9 | 104.7 | 263.3 | 1,177.0 | 12,355.7 | 13.70× | 143.81× | 95.87% | 398,150 |
| Unlimited | 135.0 | 161.7 | 489.2 | 1,674.0 | 16,534.5 | 12.40× | 122.45× | 96.91% | 997,878 |

Auto used the hybrid Metal and CPU trainer at every depth. It trained faster
than either forced mode. Increasing the depth limit from 12 to unlimited
gained 1.04 percentage points of accuracy and cost about 49 ms per fit.

### Warm inference times

| Depth | Method | Auto | CPU | GPU | sklearn all | sklearn one | Auto vs all |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | Labels | 1.103 | 1.108 | 1.594 | 15.011 | 58.696 | 13.61× |
| 8 | Probabilities | 1.113 | 1.118 | 1.544 | 13.905 | 58.575 | 12.49× |
| 12 | Labels | 2.840 | 2.704 | 1.976 | 14.898 | 86.887 | 5.24× |
| 12 | Probabilities | 2.889 | 2.736 | 1.846 | 14.841 | 86.706 | 5.14× |
| Unlimited | Labels | 2.761 | 5.589 | 2.793 | 26.700 | 125.596 | 9.67× |
| Unlimited | Probabilities | 2.736 | 5.609 | 2.656 | 26.612 | 125.464 | 9.73× |

Auto used CPU probability queries at depths 8 and 12 and Metal at unlimited
depth. The depth-12 forest has 398,150 nodes, just below the automatic
crossover of 400,000 nodes for this batch size. Forced GPU inference was
faster there, but forced GPU training took over three times as long as auto.
The maximum absolute probability difference from all-core scikit-learn was
5.6e-16 in auto mode and 2.43e-14 in forced GPU mode.

### Comparison with the original pull request

The [original MNIST table in PR #46](https://github.com/tabulai/mlx-learn/pull/46)
reported three repeats. This run measured five fits, except for a single
timed fit of one-worker scikit-learn, and nine repeats per inference method.
The earlier timings provide context. The two runs were on different dates.

| Depth | PR #46 auto fit | Current auto fit | Time change | PR #46 vs all | Current vs all |
|---|---:|---:|---:|---:|---:|
| 8 | 36.6 | 37.2 | +1.6% | 23.27× | 23.22× |
| 12 | 86.8 | 85.9 | -1.0% | 13.68× | 13.70× |
| Unlimited | 131.9 | 135.0 | +2.4% | 12.27× | 12.40× |

[MNIST results, including all backends and quality checks](../benchmarks/results/random-forest-m4-max-2026-12-12/mnist.json)

## Standard workloads

All ten cases used automatic, CPU and GPU modes and both scikit-learn
baselines. The table compares automatic mode with all-core scikit-learn.
The first label query includes compiling the plan. The following
probability query reuses that plan. All times are in milliseconds.

| Case | Train shape | Query rows | Auto fit | sklearn fit | Fit speedup | Auto labels | sklearn labels | Auto proba | sklearn proba |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| breast-cancer | 426 × 30 | 143 | 0.88 | 49.9 | 56.82× | 0.28 | 12.8 | 0.12 | 15.2 |
| digits | 1,347 × 64 | 450 | 2.01 | 65.0 | 32.31× | 0.77 | 15.9 | 0.96 | 13.8 |
| binary | 20,000 × 16 | 10,000 | 9.86 | 213.4 | 21.65× | 1.03 | 16.7 | 0.84 | 13.5 |
| multiclass | 20,000 × 32 | 10,000 | 47.7 | 441.6 | 9.26× | 4.55 | 12.1 | 1.88 | 13.8 |
| wide | 10,000 × 128 | 10,000 | 17.6 | 292.5 | 16.62× | 1.88 | 16.4 | 1.28 | 15.7 |
| large-binary | 100,000 × 32 | 20,000 | 74.2 | 2,010.9 | 27.11× | 1.83 | 16.9 | 0.64 | 13.6 |
| large-full | 100,000 × 32 | 20,000 | 135.3 | 2,577.8 | 19.06× | 6.70 | 28.9 | 1.31 | 27.6 |
| large-wide | 100,000 × 128 | 20,000 | 156.8 | 4,535.3 | 28.92× | 1.75 | 26.1 | 0.87 | 23.7 |
| quantized | 100,000 × 64 | 20,000 | 45.5 | 904.0 | 19.86× | 2.77 | 26.1 | 2.57 | 13.7 |
| huge-multi | 400,000 × 54 | 50,000 | 932.7 | 18,892.6 | 20.26× | 10.1 | 57.8 | 4.72 | 47.9 |

All auto predictions agreed with scikit-learn. The largest absolute
probability difference was 2.71e-14.
[All standard timings and solvers](../benchmarks/results/random-forest-m4-max-2026-12-12/standard.json)

## Entropy, missing values, sparse inputs and multiple outputs

The general suite measures the first probability call on each model, including
plan compilation. Times are in milliseconds. Both speedups use all-core
scikit-learn as the baseline.

| Case | Auto fit | sklearn fit | Fit speedup | Auto proba | sklearn proba | Query speedup | Max abs. difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| entropy-binary | 58.4 | 321.9 | 5.51× | 1.68 | 14.0 | 8.32× | 5.6e-16 |
| entropy-multiclass | 150.1 | 632.4 | 4.21× | 4.51 | 14.2 | 3.15× | 0 |
| entropy-digits | 5.00 | 58.7 | 11.74× | 0.42 | 13.1 | 31.42× | 0 |
| entropy-quantized | 127.9 | 1,021.0 | 7.98× | 3.06 | 14.4 | 4.71× | 3.3e-16 |
| missing-gini | 128.1 | 385.7 | 3.01× | 6.06 | 13.9 | 2.29× | 0 |
| missing-entropy | 168.0 | 808.5 | 4.81× | 5.95 | 12.7 | 2.14× | 0 |
| sparse | 223.0 | 496.8 | 2.23× | 8.96 | 27.7 | 3.09× | 0 |
| multi-output | 186.0 | 572.1 | 3.08× | 18.0 | 26.3 | 1.46× | 0 |

For the model trained on sparse data, querying the same 10,000 rows as
dense input after warmup took 7.84 ms in auto mode and 42.5 ms in
scikit-learn, a 5.43× speedup for mlx-learn.
[General workload results](../benchmarks/results/random-forest-m4-max-2026-12-12/general.json)

## Tree traversal

The CPU benchmark checked probabilities, labels and leaf indices for
bitwise equality between breadth-first and preorder layouts across all 44
cases. Timings measure probability queries on compiled plans.

The automatic CPU rule picked the faster layout in 37 of 44 cases.
Preorder won all 19 times the rule selected it. On the deep sparse
case, preorder cut query time from 102.8 ms to 8.01 ms
(12.83×).
[All 44 CPU layouts](../benchmarks/results/random-forest-m4-max-2026-12-12/layout.json)

### CPU versus Metal on 10,000 dense queries

The CPU column uses the automatically selected CPU layout. Times measure
warm probability queries in milliseconds. Depth is the average number of
splits along training paths.

| Case | Mean depth | CPU | Metal | Faster device | Speedup |
|---|---:|---:|---:|---:|---:|
| g:sparse | 145.1 | 8.10 | 28.0 | CPU | 3.46× |
| sparse-neg | 136.0 | 7.63 | 22.7 | CPU | 2.97× |
| sparse-multi | 84.1 | 7.24 | 15.5 | CPU | 2.15× |
| sparse-d3 | 61.9 | 4.79 | 8.29 | CPU | 1.73× |
| sparse-d5 | 46.1 | 4.35 | 5.89 | CPU | 1.35× |
| sparse-d7 | 37.2 | 4.13 | 4.61 | CPU | 1.11× |
| sparse-d10 | 29.6 | 4.09 | 3.90 | Metal | 1.05× |
| onehot | 25.0 | 4.47 | 2.44 | Metal | 1.83× |
| noisy-big | 23.4 | 9.07 | 1.55 | Metal | 5.83× |
| b:large-full | 16.6 | 5.64 | 0.94 | Metal | 6.00× |
| imbalanced | 17.2 | 3.90 | 0.85 | Metal | 4.57× |

CPU won all five cases above 40 average splits. It also narrowly won the
37-split case. Metal won every case below 30 splits in this sample.
[CPU and Metal comparisons](../benchmarks/results/random-forest-m4-max-2026-12-12/layout-metal.json)

### Changes in CPU query time

The median change across 44 cases was +14.9% in query time for the
selected layout compared with the [December 10 results](../benchmarks/results/random-forest-layout-m4-max-2026-12-10.json).
Those results used Python 3.13.3, scikit-learn 1.9.0 and MLX 0.32.2.
All 44 node counts matched across runs.

To isolate code changes, I rebuilt `2b9e675`, the combined forest code
immediately before the review fixes, and ran ten cases against `c5dd960`
with the same packages and hardware. I ran the builds in this order —
before, after, after, before. Each time below is the mean of two process
medians of 11 warm probability calls, in milliseconds. Positive changes
mean more time. Layout choices, query shapes, node counts and average
path depths agreed for every comparison.

| Workload | CPU layout | Query rows | Before | After | Time change |
|---|---:|---:|---:|---:|---:|
| g:entropy-binary | breadth-first | 10,000 | 0.555 | 0.967 | +74.3% |
| b:binary | breadth-first | 10,000 | 0.518 | 0.801 | +54.8% |
| b:wide | breadth-first | 10,000 | 0.831 | 1.299 | +56.3% |
| b:large-binary | breadth-first | 20,000 | 2.550 | 3.752 | +47.2% |
| md12:onehot | breadth-first | 10,000 | 1.131 | 1.637 | +44.8% |
| b:large-full | preorder | 20,000 | 9.496 | 9.907 | +4.3% |
| g:sparse | preorder | 10,000 | 8.679 | 9.245 | +6.5% |
| b:multiclass | breadth-first | 10,000 | 4.793 | 4.451 | -7.1% |
| b:quantized | breadth-first | 20,000 | 2.643 | 2.646 | +0.1% |
| g:multi-output | breadth-first | 10,000 | 5.964 | 5.617 | -5.8% |

The first five workloads in the table all use breadth-first traversal
with two classes. In each case, both reviewed runs took longer than both
pre-fix runs. The mean time increased by 44.8% to 74.3%, or 0.28 to 1.20 ms
per batch. For example, 10,000 binary queries went from 0.518 ms to 0.801 ms.
The change coincides with preserving both class probabilities independently
in the [CPU traversal](../src/mlxlearn/_kernels/_forest_cpu_native.cpp).
The comparison covers the complete review commit, so the cost of that
individual change remains unmeasured.

[Before 1](../benchmarks/results/random-forest-m4-max-2026-12-12/control/before-1.json) · [After 1](../benchmarks/results/random-forest-m4-max-2026-12-12/control/after-1.json) · [After 2](../benchmarks/results/random-forest-m4-max-2026-12-12/control/after-2.json) · [Before 2](../benchmarks/results/random-forest-m4-max-2026-12-12/control/before-2.json)

### Same-environment MNIST comparison

I repeated the comparison in the same order as the CPU runs, with two
processes per revision and the single-worker baseline omitted. The table
shows the mean of the two medians in milliseconds for automatic mode.
These measurements are separate from the main run above.

| Depth | Fit before | Fit after | Change | Labels before | Labels after | Change | Proba before | Proba after | Change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 39.8 | 39.8 | -0.1% | 1.28 | 1.29 | +0.2% | 1.28 | 1.30 | +1.0% |
| 12 | 98.5 | 96.3 | -2.3% | 3.45 | 3.75 | +8.6% | 3.51 | 3.56 | +1.5% |
| Unlimited | 154.0 | 159.1 | +3.3% | 2.18 | 3.34 | +52.8% | 2.28 | 3.17 | +38.7% |

At unlimited depth, the pre-fix build disagreed with scikit-learn on
3 of 10,000 labels in both auto and GPU modes in each pass, despite the
same 96.91% accuracy. The maximum probability difference was 1.11 × 10⁻¹⁶.
The reviewed build matched every label in all three modes at all depths,
and its unlimited-depth probabilities agreed exactly with scikit-learn.

Unlimited-depth inference ran on Metal. The two pre-fix runs took 2.11 and
2.26 ms for labels, compared with 3.28 and 3.40 ms after the fixes. The
reviewed [Metal query path](../src/mlxlearn/ensemble/_forest.py) computes
probabilities for both methods, checks for close decisions and rechecks
those rows on the CPU. The timings cover the full operation. Training time
changed by at most 3.3% across the three depths.

[MNIST before 1](../benchmarks/results/random-forest-m4-max-2026-12-12/control/mnist-before.json) · [MNIST after 1](../benchmarks/results/random-forest-m4-max-2026-12-12/control/mnist-after.json) · [MNIST after 2](../benchmarks/results/random-forest-m4-max-2026-12-12/control/mnist-after-2.json) · [MNIST before 2](../benchmarks/results/random-forest-m4-max-2026-12-12/control/mnist-before-2.json)

## Measurement details

- Reviewed source at `c5dd960` on an Apple M4 Max with 16 CPU cores and
  128 GiB of memory. macOS 26.6.2, Python 3.14.2, NumPy 2.5.4, SciPy 1.18.1,
  MLX 0.32.4 and scikit-learn 1.9.1.
- Runs were sequential. All main workloads used 100 trees and seed 42.
  The standard suite ran three measured repeats per variant. The general
  suite ran five repeats and four for one-worker scikit-learn. Both suites
  used one warmup. The layout suites used two warmups and five queries.
- Speedup is scikit-learn time divided by mlx-learn time, with the same
  operation and rows. The all-core baseline uses `n_jobs=-1` and the
  one-worker baseline uses `n_jobs=None`. The report uses the recorded
  timings for each baseline even when the benchmark terminal display
  chooses the faster of the two for an inference comparison.

### Reproduce the five main runs

```sh
export PYTHONPATH=src
out=benchmarks/results/random-forest-local-rerun
python -m benchmarks.random_forest_mnist --repeats 5 --predict-repeats 9 --output "$out/mnist.json"
python -m benchmarks.random_forest_layout --repeats 5 --output "$out/layout.json"
python -m benchmarks.random_forest_layout --metal --rows 10000 \
  --case g:sparse --case sparse-neg --case sparse-multi --case sparse-d3 \
  --case sparse-d5 --case sparse-d7 --case sparse-d10 --case onehot \
  --case noisy-big --case b:large-full --case imbalanced --output "$out/layout-metal.json"
python -m benchmarks.random_forest_general --repeats 5 --output "$out/general.json"
python -m benchmarks.random_forest --repeats 3 --output "$out/standard.json"
```

For the controlled comparison, build each revision separately and run
`benchmarks.random_forest_layout --repeats 11` with one `--case` per workload
in the comparison table. Use the MNIST command above with `--skip-sk1`.
Choose distinct output paths for each pass.
