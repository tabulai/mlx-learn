# Faster byte preparation for both forests · Apple M4 Max

The largest gains were for shallow trees. For 16 trees at depth 5, median
MNIST fit time in automatic mode fell **37.6% for ExtraTrees** and **13.4%
for RandomForest**. At 100 trees with no depth limit, the changes were
3.0% and 0.6% respectively. The latter is small enough to be timing noise.

## Paired results

The [main comparisons](paired.json) and [shallow comparisons](shallow.json)
alternate the build immediately after the [previous optimizations](../forest-training-m4-max-2026-12-12/README.md)
with the new build. Both the Python wrapper and the native extensions came
from the corresponding snapshot. Each pair ran one warmup and six timed
fits per build, reversing the order each round. Hashing was outside the
timer. Each fit used the same 60,000 unscaled float32 images with 784
features, all 16 cores, seed 42 and the classifier's default sampling
unless stated otherwise. Times are medians in milliseconds.

| Device | Trees | Depth | ExtraTrees before | After | RandomForest before | After |
|---|---:|---|---:|---:|---:|---:|
| Auto | 16 | 5 | 17.78 | 11.09 | 12.45 | 10.78 |
| Auto | 100 | 8 | 39.19 | 37.47 | 38.04 | 36.36 |
| Auto | 100 | 12 | 77.29 | 74.22 | 90.25 | 88.18 |
| Auto | 16 | Unlimited | 40.14 | 36.23 | 37.93 | 36.35 |
| Auto | 32 | Unlimited | 63.77 | 57.66 | 58.01 | 55.87 |
| Auto | 100 | Unlimited | 137.99 | 133.84 | 128.46 | 127.68 |
| Auto | 200 | Unlimited | 300.41 | 299.80 | 282.95 | 281.25 |
| CPU | 16 | 5 | 14.32 | 7.81 | 14.70 | 7.67 |
| CPU | 100 | 8 | 61.19 | 52.37 | 65.13 | 56.88 |
| CPU | 100 | Unlimited | 195.75 | 184.86 | 178.26 | 169.26 |
| GPU | 16 | 5 | 19.61 | 10.17 | 14.76 | 9.89 |
| GPU | 32 | 8 | 37.88 | 27.37 | 38.63 | 33.74 |
| GPU | 32 | Unlimited | 253.93 | 241.96 | 224.32 | 219.10 |

With bootstrap enabled for both models, automatic 100-tree fits at
unlimited depth took 93.54 ms for ExtraTrees and 127.68 ms for
RandomForest. With all rows, they took 133.84 and 193.83 ms respectively.
ExtraTrees still uses all rows by default.

The [other shapes](shapes.json) include 20% and 50% bootstrap draws and
dense quantized data. On the full 100,000-row quantized fixture at depth
10, the main run measured 39.42 to 37.82 ms for ExtraTrees and 57.28 to
55.56 ms for RandomForest. The six-run Digits result was noisy, including
an apparent 11.7% slowdown for RandomForest. A [100-pair retest](digits.json)
measured 1.63 to 1.62 ms for RandomForest and 1.88 to 1.90 ms for
ExtraTrees. Neither small difference establishes a speedup.

## What changed

- Both builders validate and convert floats while writing the row and
  column layouts. Subsequent passes over each feature read contiguous
  bytes. This removes a second read of the full 188 MB MNIST input.
- The CPU transposes 16-by-16 tiles using NEON and uses bit masks to
  enumerate nonzero entries when building sparse columns. Scalar code
  covers partial tiles. Metal uses a 32-by-32 tiled transpose.
- Raw bytes preserve the order of values. RandomForest computes midpoints
  from consecutive occupied values, including gaps. ExtraTrees keeps the
  true feature endpoints and checks four loads at a time when counting
  large right children on Metal. Both skip inactive classes in small-node
  Metal reductions.
- Ordinary forced GPU fits rely on native coordinate validation. The
  Python wrapper retains the missing-value check for warm-start no-ops
  and special weight paths.

The [prototype measurements](trials.json) compare variants within each
run. In the pilot, reducing histogram banks, changing the row-access
cutoff and expanding the tiny RandomForest sorter showed no consistent
gain. In the scheduling sweep, front-loading work on the GPU did not help
both classifiers. In the preparation and combined trials, `ctrl` is the
recompiled control, `raw` uses the new byte layout, `csc` adds vectorized
sparse extraction and `raw2` adds the split-counting changes. The separate
larger node reservation experiment was left out.

## Accuracy and comparison with scikit-learn

The standard [ExtraTrees](extra-trees-mnist.json) and
[RandomForest](random-forest-mnist.json) runs each used 100 trees, five
timed fits after warmup and nine timed predictions per depth on 10,000
held-out images. These timings are from separate runs. Use the alternating
pairs above to estimate improvements between builds.

| Classifier | Depth | Auto ms | CPU ms | GPU ms | sklearn 1.9.1 ms | Auto speedup | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| ExtraTrees | 8 | 36.78 | 49.79 | 56.16 | 796.81 | 21.67× | 92.18% |
| ExtraTrees | 12 | 78.26 | 95.89 | 206.59 | 1,013.09 | 12.94× | 95.51% |
| ExtraTrees | Unlimited | 156.58 | 181.47 | 500.65 | 1,374.31 | 8.78× | 97.23% |
| RandomForest | 8 | 37.25 | 57.29 | 68.65 | 888.25 | 23.84× | 92.85% |
| RandomForest | 12 | 91.22 | 124.21 | 273.83 | 1,248.58 | 13.69× | 95.87% |
| RandomForest | Unlimited | 145.67 | 195.49 | 487.03 | 1,875.73 | 12.88× | 96.91% |

Every device setting matched all scikit-learn labels at each depth.
The maximum probability difference was below 3 × 10⁻¹⁴. All 50 paired
cases had matching warmup hashes for the packed nodes, values, weighted
counts and missing-value directions. Randomized CPU and GPU checks
against scikit-learn covered another 764,928 nodes.

## Reproduce

Use the same interpreter and forest interface for both builds. Before
rebuilding, save the baseline `_forest_cpu_native` and `_forest_metal`
extensions and `ensemble/_forest.py` together in `BASELINE`. These commands
run the [paired driver](../../experiments/forest-training-2026-12-12/compare.py)
and the standard benchmark from the repository root.

```sh
export PYTHONPATH=src:.
driver=benchmarks/experiments/forest-training-2026-12-12/compare.py
for suite in main shallow shapes digits; do
    repeats=6
    if [ "$suite" = digits ]; then repeats=100; fi
    python "$driver" "$BASELINE" --baseline-wrapper "$BASELINE/_forest.py" \
        --suite "$suite" --repeats "$repeats" "$suite.json"
done
python -m benchmarks.random_forest_mnist --estimator extra-trees --include-gpu --skip-sk1 --repeats 5 --predict-repeats 9 --output extra-trees-mnist.json
python -m benchmarks.random_forest_mnist --skip-sk1 --repeats 5 --predict-repeats 9 --output random-forest-mnist.json
```
