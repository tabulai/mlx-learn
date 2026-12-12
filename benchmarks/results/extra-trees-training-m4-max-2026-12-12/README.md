# ExtraTrees training on Apple M4 Max · December 12, 2026

With 100 trees and no depth limit, automatic ExtraTrees training took
**181 ms after the rebuild and 746 ms before** in paired MNIST runs.
The new implementation uses the compact RandomForest builder and the
hybrid Metal scheduler for eligible inputs. It draws one threshold per
varying feature and preserves the sequence of random draws.

## Before and after

[Paired measurements](paired.json) used the original Python and native
modules from revision `3ae2c475` and their replacements in one process.
Each classifier used its default bootstrap setting, seed 42, all cores and
the same 60,000 unscaled float32 training images. Each pair ran twice for
warmup and six times for timing, reversing order on alternate runs. The
median measures `fit` in milliseconds and excludes prediction and hashing.
After warmup, the SHA-256 digests of packed nodes, class values, weighted
sample counts and missing-value directions matched across revisions for
both classifiers at every depth.

| Depth | ExtraTrees before | After | Speedup | RandomForest before | After |
|---|---:|---:|---:|---:|---:|
| 8 | 193.46 | 44.57 | 4.34× | 37.29 | 37.42 |
| 12 | 395.68 | 91.14 | 4.34× | 85.06 | 83.69 |
| Unlimited | 746.18 | 181.05 | 4.12× | 132.41 | 133.07 |

## Comparison with scikit-learn

These separate [ExtraTrees](mnist.json) and [RandomForest](random-forest-mnist.json)
benchmarks ran each implementation in turn. Times are medians of five
fits in milliseconds after a warmup fit. Speedup compares automatic mode
with the same scikit-learn 1.9.1 classifier using all 16 cores. The test
set contains the remaining 10,000 OpenML MNIST version 1 images.

| Classifier | Depth | Auto | CPU | GPU | sklearn | Speedup | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| ExtraTrees | 8 | 44.9 | 65.4 | 93.9 | 767.7 | 17.11× | 92.18% |
| ExtraTrees | 12 | 97.1 | 119.1 | 244.8 | 978.9 | 10.08× | 95.51% |
| ExtraTrees | Unlimited | 198.4 | 222.5 | 561.9 | 1,286.5 | 6.48× | 97.23% |
| RandomForest | 8 | 38.5 | 64.5 | 74.4 | 863.0 | 22.42× | 92.85% |
| RandomForest | 12 | 90.8 | 112.3 | 266.5 | 1,209.6 | 13.32× | 95.87% |
| RandomForest | Unlimited | 144.0 | 169.3 | 488.0 | 1,636.5 | 11.36× | 96.91% |

All modes matched every test label and the total node count from the
corresponding scikit-learn fit. The largest absolute probability difference
was 2.8e-14. Automatic mode used hybrid training throughout. Forced GPU
training was slower than automatic mode at every tested depth. The CPU
can finish pending subtrees when the GPU reaches a node or stack limit.

## Other workloads

[Standard benchmarks](standard.json) used 100 ExtraTrees, seed 42, the
repository fixture depths and three measured repetitions. All times below
are median fit times in milliseconds. The 100,000-row quantized case uses
the general builder with byte columns and 32-bit row indices. The compact
builder uses 16-bit row indices.

| Fixture | Shape | Auto | sklearn | Speedup | Label agreement |
|---|---:|---:|---:|---:|---:|
| breast-cancer | 426 × 30 | 1.32 | 42.54 | 32.16× | 100.00% |
| digits | 1,347 × 64 | 2.64 | 48.83 | 18.46× | 100.00% |
| binary | 20,000 × 16 | 3.59 | 63.43 | 17.69× | 100.00% |
| multiclass | 20,000 × 32 | 39.03 | 143.58 | 3.68× | 100.00% |
| wide | 10,000 × 128 | 5.94 | 74.52 | 12.55× | 100.00% |
| large-binary | 100,000 × 32 | 34.62 | 275.91 | 7.97× | 100.00% |
| large-full | 100,000 × 32 | 142.25 | 625.38 | 4.40× | 100.00% |
| large-wide | 100,000 × 128 | 162.31 | 688.61 | 4.24× | 100.00% |
| quantized | 100,000 × 64 | 52.99 | 536.97 | 10.13× | 100.00% |
| huge-multi | 400,000 × 54 | 982.18 | 2877.80 | 2.93× | 100.00% |

## Reproducing the sklearn comparisons

Run from the repository root after building the native extensions. These
measurements used Python 3.14.2, NumPy 2.5.4 and MLX 0.32.4. Hardware,
thermal state and pipeline warmup affect absolute times.

```sh
python -m benchmarks.random_forest_mnist --estimator extra-trees --include-gpu --skip-sk1 --repeats 5 --predict-repeats 9
python -m benchmarks.random_forest_mnist --skip-sk1 --repeats 5 --predict-repeats 9
python -m benchmarks.random_forest --estimator extra-trees --skip-sk1 --repeats 3
```
