# Why ExtraTrees training trails RandomForest on the M4 Max

On full MNIST, **ExtraTrees took 3.07× as long as RandomForest even with both
on CPU and both training on every row**. The largest opportunity is in
ExtraTrees' repeated scans of feature values. Two changes to that loop in a
temporary build cut unrestricted fit time by **34%**. No changes to the
installed estimators or sampling defaults are part of this experiment.

## What the speedup ratio measures

These [paired runs](mnist.json) used the same 60,000 training images, 10,000
test images, 100 trees, seed 42, Gini, 28 features per split and all cores.
Each speedup divides the corresponding scikit-learn fit time by the mlx-learn
fit time. Times are median milliseconds, with default bootstrap settings.

| Depth | RF auto | RF sklearn | RF speedup | ExtraTrees auto | ExtraTrees sklearn | ExtraTrees speedup |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 44.6 | 976.1 | 21.89× | 221.0 | 808.3 | 3.66× |
| 12 | 101.5 | 1,342.9 | 13.23× | 432.1 | 1,037.1 | 2.40× |
| Unlimited | 143.6 | 1,671.8 | 11.65× | 770.8 | 1,325.1 | 1.72× |

At unlimited depth the ratio between the two speedups is 6.77×. Two factors
multiply together. The mlx-learn ExtraTrees fit took 5.37× as long as RF,
and the scikit-learn RF fit took 1.26× as long as ExtraTrees. These fresh
runs reproduce the gap in the earlier [RF](../../results/random-forest-m4-max-2026-12-12/mnist.json)
and [ExtraTrees](../../results/extra-trees-mnist-m4-max-2026-12-12.json)
benchmarks. The controls below use only the new paired runs.

## Separating the backend and the sample count

| Unlimited depth | Auto ms | CPU ms | sklearn ms | Mean distinct rows per tree | Internal row visits | Nodes | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF, bootstrap (default) | 143.6 | 167.2 | 1,671.8 | 37,917 | 64,294,816 | 997,878 | 96.91% |
| ExtraTrees, bootstrap | 509.3 | 509.3 | 826.6 | 37,917 | 65,482,473 | 1,455,290 | 96.87% |
| RF, all rows | 225.2 | 251.1 | 2,621.7 | 60,000 | 107,829,329 | 1,380,544 | 97.14% |
| ExtraTrees, all rows (default) | 770.8 | 770.8 | 1,325.1 | 60,000 | 110,722,835 | 2,050,662 | 97.23% |

- **Backend.** [Automatic dispatch](../../../src/mlxlearn/ensemble/_forest.py)
  used the hybrid Metal and CPU trainer for RF. Forcing CPU cost RF 23.6 ms
  out of the 627.3 ms default fit gap. ExtraTrees auto already trains on CPU
  (`random-native`), so both columns show that same measurement. This control
  measures RF's hybrid benefit. It cannot predict the speed of a future
  ExtraTrees Metal kernel.
- **Sampling.** RF folds duplicate bootstrap draws into weights. Enabling
  bootstrap for ExtraTrees reduced training time by 34% but changed the trees
  and lowered accuracy in this run. Its speedup against the matching sklearn
  model actually fell to 1.62×. Changing the default would change the model.
- **Remaining work.** The CPU time ratio was 3.05× with bootstrap and 3.07×
  without. With all rows, ExtraTrees visited just 2.7% more rows across
  internal nodes, but built 49% more nodes. A visit counts a distinct sample
  at one internal node. It does not count the number of feature reads there.
  Both tree shape and split implementation contribute to the remaining gap.

## Where ExtraTrees spends time

The [byte path](../../../src/mlxlearn/_kernels/_forest_cpu_native.cpp#L823)
reuses RF's exact bin encoding. The two estimators then use different split
searches. [RF's specialized CPU builder](../../../src/mlxlearn/_kernels/_forest_fast_cpu.h#L1149)
can read by row on small nodes and exploit sparse columns and compact samples.
[ExtraTrees](../../../src/mlxlearn/_kernels/_forest_general.h#L995) gathers
one column at scattered row indices, saving the values while finding their
range. For a varying feature, it draws a threshold in the original value
range, finds its bin, and scans the saved values again to count the right
child. The general code tests one value at a time. The random draws for
features and thresholds are interleaved, so replacing this search with RF's
best-threshold search would change the estimator.

A four-second [macOS `sample` profile](sample.json) of repeated unrestricted fits at 1 ms
intervals attributed 37,408 of 40,509 reported native-extension top frames
to `evaluate_random_bins` (92.3%, counting entries with at least five samples).
A separate [instrumented build](profile.json) measured median wall times of
9.8 ms for native setup, 717.7 ms for growing trees, and 3.5 ms for packing
results in a 740.9 ms fit. Python work and native cleanup are outside those
three intervals. The bottleneck is inside tree growth.

| Depth | Split searches | Values scanned for range | Values retested for scoring | Split time in nodes ≤512 rows |
|---|---:|---:|---:|---:|
| 8 | 24,832 | 1.222 billion | 1.094 billion | 15.4% |
| 12 | 229,218 | 1.793 billion | 1.506 billion | 49.0% |
| Unlimited | 1,025,281 | 2.696 billion | 2.113 billion | 64.6% |

At unlimited depth those small nodes accounted for 30.8% of range values
and 96.6% of range scans. This helps explain why the relative speedup
shrinks with depth. Split time shares use the sum of median per-bucket
worker intervals. Worker intervals overlap and include instrumentation.
They cannot be added to wall time.

## Testing two changes in isolation

[Temporary native builds](variants.json) changed only the byte splitter.
The [row patch](row.patch) reads the existing row-major copy for nodes of at
most 512 rows. The [SIMD patch](simd.patch) compares 16 values at once with
ARM NEON and visits matching rows in order. The control was recompiled
from untouched sources with the same flags. Each column is a separate
build, timed in the same process. All values are milliseconds.

| Workload | Control | Row only | SIMD only | Both | Control / both |
|---|---:|---:|---:|---:|---:|
| MNIST, depth 8 | 233.2 | 210.6 | 176.4 | 170.5 | 1.37× |
| MNIST, depth 12 | 429.5 | 361.2 | 374.0 | 304.5 | 1.41× |
| MNIST, unlimited | 741.6 | 563.8 | 691.1 | 490.8 | 1.51× |
| Digits, unlimited | 4.32 | 4.39 | 3.83 | 3.64 | 1.19× |
| Quantized, first 60,000 rows, depth 10 | 113.3 | 105.0 | 75.5 | 75.2 | 1.51× |

A [second run](repeat.json) reproduced the 1.51× unrestricted speedup
(717.9 ms to 475.3 ms). The largest single gain on deep MNIST came from
the data layout. The vector comparison helped more on shallow MNIST. [Additional probes](other.json)
show why both changes merit testing separately. Row access alone was slightly
slower on Digits. Warmup tree hashes matched the installed build for every
variant on these inputs. The hashes cover packed nodes, weighted sample
counts, class values and missing-value directions.

**Recommendation.** Start with the CPU byte splitter. Tune the crossover
on more shapes and validate bootstrap weights, entropy, boundary sizes,
other seeds and supported architectures before enabling either patch. The
experiment does not establish an optimal cutoff or identify exact hardware
cache-miss rates. Even the combined prototype leaves a substantial gap.

## How far this generalizes

The [standard fixtures](tabular.json) also have a speedup gap. These runs
use each classifier's defaults and the repository fixture depths.

| Fixture | RF auto / sklearn ms | RF speedup | ExtraTrees auto / sklearn ms | ExtraTrees speedup |
|---|---:|---:|---:|---:|
| Digits | 1.65 / 67.11 | 40.63× | 4.42 / 53.20 | 12.04× |
| Binary | 10.68 / 218.35 | 20.44× | 18.00 / 64.95 | 3.61× |
| Multiclass | 51.86 / 469.35 | 9.05× | 71.62 / 144.56 | 2.02× |
| Wide | 17.87 / 309.88 | 17.34× | 28.83 / 66.20 | 2.30× |
| Quantized, 100,000 rows | 54.87 / 998.51 | 18.20× | 292.73 / 515.77 | 1.76× |

The continuous fixtures have much faster sklearn ExtraTrees baselines.
On Wide, sklearn RF takes 4.68× as long as sklearn ExtraTrees. The full
quantized fixture exceeds the 65,535-row limit for the ExtraTrees byte
path and uses the general dense float splitter. Neither patch addresses
that case or continuous features. Those paths warrant separate profiling.

## Reproduction

Source revision `3ae2c475`, Apple M4 Max, 16 cores, Python 3.14.2,
scikit-learn 1.9.1 and MLX 0.32.4. Run from the repository root with a
native build, Metal available and the OpenML MNIST cache populated.

```sh
export PYTHONPATH=src:.
exp=benchmarks/experiments/extra-trees-training-2026-12-12
out=$(mktemp -d)
.venv/bin/python "$exp/compare.py" "$out/mnist.json"
.venv/bin/python "$exp/compare.py" "$out/tabular.json" --tabular
.venv/bin/python "$exp/probe.py" profile "$out/profile.json"
.venv/bin/python "$exp/probe.py" variants "$out/variants.json"
.venv/bin/python "$exp/probe.py" other "$out/other.json"
```

Each comparison times construction and fit after one warmup per variant.
Order reverses on alternate repeats. Comparisons and profiles use four
repeats, patch experiments use six. Prediction and inspection are outside
the timer. Warmup labels and aggregate tree statistics matched the
corresponding sklearn estimator in all paired runs. The JSON field
`mean_depth` is internal visits divided by distinct root rows across trees.
[The probe](probe.py) applies patches to temporary source copies and loads
the resulting extensions only in its own process. Absolute timings vary
across sessions, so compare variants within each run.
