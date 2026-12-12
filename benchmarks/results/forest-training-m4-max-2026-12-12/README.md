# Forest training on Apple M4 Max · December 12, 2026

On full MNIST with 100 trees and no depth limit, median ExtraTrees fit
time fell **22% with default sampling** and **38% with bootstrap**.
RandomForest took essentially the same time at its defaults. The largest
RandomForest improvements came with smaller forests and subsampled roots.

## Paired measurements

The [main run](paired.json) alternated the native extensions from the
[shared builder rebuild](../extra-trees-training-m4-max-2026-12-12/README.md)
with the optimized extensions in one Python process. The baseline predates
the [vector experiment](../../experiments/extra-trees-followup-2026-12-12/README.md).
Both builds used the same Python wrapper, seed 42, all cores, default
feature sampling and the same 60,000 unscaled float32 training images.
Each pair had one warmup and six timed fits per build, reversing order
each round. The medians below are milliseconds spent in `fit`. The
warmup SHA-256 hashes of packed nodes, class values, weighted sample
counts and missing-value directions matched in all 26 comparisons.

Automatic mode overlapped Metal and CPU training. ExtraTrees uses all
rows by default and RandomForest bootstraps. At full depth they produced
2,050,662 and 997,878 nodes respectively.

| Trees | Depth | ExtraTrees before | After | RandomForest before | After |
|---:|---|---:|---:|---:|---:|
| 100 | 8 | 47.07 | 41.66 | 40.55 | 40.74 |
| 100 | 12 | 103.60 | 82.82 | 95.05 | 95.34 |
| 16 | Unlimited | 60.75 | 41.85 | 53.25 | 38.46 |
| 32 | Unlimited | 93.16 | 64.40 | 75.50 | 59.53 |
| 100 | Unlimited | 182.62 | 142.88 | 138.17 | 137.33 |
| 200 | Unlimited | 435.50 | 321.27 | 329.19 | 300.30 |

Fixing the sampling scheme for both classifiers changes the comparison.
The last two rows use [additional paired runs](shapes.json) with
`bootstrap=True` and the indicated `max_samples` fraction. Each pair
retained the same draws across builds.

| Sampling, 100 trees and unlimited depth | ExtraTrees before | After | RandomForest before | After |
|---|---:|---:|---:|---:|
| All rows | 182.62 | 142.88 | 221.26 | 208.95 |
| Bootstrap, 100% | 159.79 | 99.55 | 138.17 | 137.33 |
| Bootstrap, 50% | 91.79 | 62.67 | 103.87 | 80.97 |
| Bootstrap, 20% | 67.61 | 32.58 | 90.80 | 42.74 |

On the dense 60,000-row quantized fixture, 100 unlimited-depth trees
went from 101.54 to 80.59 ms for ExtraTrees and 71.05 to 68.53 ms for
RandomForest. With the full 100,000-row fixture at depth 10, both used
CPU training. ExtraTrees went from 51.87 to 39.11 ms and RandomForest
from 56.63 to 55.76 ms. The initial six Digits fits showed a 0.12 ms
RandomForest slowdown. A [100-pair retest](digits.json) measured
1.65 to 1.66 ms for RandomForest and 2.14 to 1.90 ms for ExtraTrees.

## Which changes helped?

- **Small nodes.** The Metal kernels write both pure leaves directly
  for perfect splits of 32 rows or fewer. ExtraTrees also uses the
  two-row shortcut and retains the original threshold draw. A similar
  CPU shortcut had no consistent benefit and was left out.
- **Ranges.** ExtraTrees reuses exact column extrema at full roots.
  For large descendants each SIMD group stops its range scan as soon
  as both extrema are present. RandomForest must count every histogram
  entry. Both kernels can skip a redundant full-root variation test
  after finding a perfect split. With the CPU and scheduler held fixed,
  the Metal changes together reduced 32-tree forced GPU fits at depth 8
  from 45.58 to 38.00 ms for ExtraTrees and 38.83 to 38.53 ms for
  RandomForest.
- **Bootstrap.** Both builders validate and pack repeated draws in a
  single pass. ExtraTrees groups distinct rows by class and sums masked
  multiplicities with NEON. On CPU alone, this grouping reduced a
  100-tree bootstrapped MNIST fit from 160.4 to 115.0 ms in isolation.
  The earlier vectorized gather and tail handling are also integrated.
- **Scheduling.** Small forests leave work for CPU threads at launch.
  Larger deep forests can issue additional waves. Budgets depend on
  tree depth and mean distinct root size. A blanket increase in GPU
  work slowed bootstrapped RandomForest, so the scheduler uses the
  actual root sizes after sampling. These settings were measured on
  one M4 Max. Other chip configurations may have different optima.

The [isolated trials](../../experiments/forest-training-2026-12-12/trials.json)
use `Ex` for ExtraTrees and `Ra` for RandomForest. CPU `ctrl` includes the
vector experiment, `pure` skips terminal partitions, `two` shares the
two-row path, and `weighted` groups bootstrap counts. Metal `trees`
trials vary the schedule before the kernel changes. The `gpu` and `auto`
trials compare `old_shader` and `tuned` with the updated CPU code.
Numeric keys give the first and later wave widths, first and later work
budgets, reserved trees and wave limit. Each trial compares medians
within its own run.

## Comparison with scikit-learn

Separate [ExtraTrees](extra-trees-mnist.json) and
[RandomForest](random-forest-mnist.json) benchmarks used scikit-learn
1.9.1 on all 16 cores. Each implementation ran five timed fits after
warmup. Absolute times vary between runs. Use the alternating pairs
above to evaluate changes between library builds.

| Classifier | Depth | Auto ms | CPU ms | GPU ms | sklearn ms | Auto speedup | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| ExtraTrees | 8 | 38.99 | 58.22 | 76.04 | 757.29 | 19.42× | 92.18% |
| ExtraTrees | 12 | 82.16 | 104.51 | 226.40 | 981.20 | 11.94× | 95.51% |
| ExtraTrees | Unlimited | 161.73 | 190.11 | 525.93 | 1,338.45 | 8.28× | 97.23% |
| RandomForest | 8 | 38.98 | 82.58 | 76.95 | 1,042.68 | 26.75× | 92.85% |
| RandomForest | 12 | 110.55 | 148.86 | 263.30 | 1,476.34 | 13.35× | 95.87% |
| RandomForest | Unlimited | 196.63 | 221.88 | 490.67 | 1,994.61 | 10.14× | 96.91% |

All three device settings agreed with scikit-learn on all 10,000 test
labels at each depth. The focused suite passed 310 tests on both Python
3.14.2 and 3.13. Additional randomized CPU and GPU checks against
scikit-learn covered 434,976 ExtraTrees nodes and 329,952 RandomForest
nodes, including concurrent fits.

## Reproduce

Run from the checkout with the CPU and Metal extensions built and MNIST
cached. For the [paired driver](../../experiments/forest-training-2026-12-12/compare.py),
set `BASELINE` to a directory containing the earlier
`_forest_cpu_native` and `_forest_metal` extension files built for the
same Python ABI and forest interface. The recorded baseline was the
working tree immediately before this round of optimizations.

```sh
export PYTHONPATH=src:.
driver=benchmarks/experiments/forest-training-2026-12-12/compare.py
python "$driver" "$BASELINE" paired.json
python "$driver" "$BASELINE" shapes.json --suite shapes
python "$driver" "$BASELINE" digits.json --suite digits --repeats 100
python -m benchmarks.random_forest_mnist --estimator extra-trees --include-gpu --skip-sk1 --repeats 5 --predict-repeats 9 --output extra-trees-mnist.json
python -m benchmarks.random_forest_mnist --skip-sk1 --repeats 5 --predict-repeats 9 --output random-forest-mnist.json
```
