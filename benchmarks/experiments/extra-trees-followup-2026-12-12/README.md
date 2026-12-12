# ExtraTrees training after the shared builder rebuild

On an M4 Max, the [isolated patch](vector.patch) reduced full-depth MNIST
training time by **19%** in automatic mode. The
[subsequent forest optimizations](../../results/forest-training-m4-max-2026-12-12/README.md)
integrated these changes. The patch and reproduction steps below target
the earlier shared builder rebuild.

## What explains the remaining gap?

The [paired comparison](comparison.json) trained 100 trees with seed 42,
all cores, default feature sampling and no depth limit. Fit times are
medians of six measurements in milliseconds after one warmup per variant.
The order reversed on alternate rounds.

| Sampling | RandomForest | ExtraTrees | ExtraTrees with patch | Time saved by patch |
|---|---:|---:|---:|---:|
| All rows | 198.30 | 179.49 | 145.33 | 19.0% |
| Bootstrap | 133.52 | 157.46 | 139.63 | 11.3% |

The default comparison is diagonal. ExtraTrees uses all 60,000 images
and RandomForest bootstraps. RF draws 60,000 times but represents duplicate
rows with weights, averaging 37,917 distinct images at the root. With
both models using all rows, ExtraTrees already trained faster. With
bootstrap enabled for both, ExtraTrees built 1.46 million nodes versus
1.00 million for RF. The class-count optimization for unit weights
does not apply to repeated draws. The [matched workload measurements](matched.json)
also show that enabling bootstrap lowered ExtraTrees accuracy from 97.23%
to 96.87% for this seed.

## What helped?

A four-second macOS sample of repeated full-depth automatic fits put 21,256
of 38,945 reported native Metal-extension CPU top frames in the two byte
gather functions. This measures CPU activity in the hybrid process, not
GPU execution time.

1. Gather scattered values into scratch first, then reduce the contiguous
   buffer with NEON. Cover an incomplete vector with an overlapping load.
   Reading some values twice preserves the minimum and maximum.
2. For grouped unit-weight rows, count the final partial vector of each
   class with a lane mask. Pad the workspace to keep every load in bounds.
3. Independently test larger GPU work budgets for deep trees. Keep the two
   40-tree waves, but raise the budgets from 25,000 and 45,000 to 40,000
   and 70,000 for this workload.

[Hybrid experiments](hybrid.json) measured the changes separately. All
numbers are median fit times in milliseconds. The control was recompiled
with the same settings as the prototypes. Runs differ in absolute speed,
so comparisons should stay within a row.

| Full-depth seed, all rows | Control | GPU budgets only | Gather only | Both vector changes | Vectors and GPU budgets |
|---|---:|---:|---:|---:|---:|
| 42 | 194.8 | 184.4 | 167.1 | 157.7 | 154.3 |
| 7 | 219.7 | 209.6 | 184.7 | 175.4 | 172.4 |
| 123 | 226.9 | 216.5 | 189.1 | 184.1 | 177.2 |

The vector changes saved 19–20% at full depth, 13.5% at depth 8 and 15.4%
at depth 12. The GPU settings added a further 2–4% at full depth. The
patch contains only the vector changes. Tuning the GPU scheduler needs
measurements across tree counts and devices before choosing a default.

In the final comparison, the patch also reduced fit time from 24.62 to
18.57 ms for 60,000 quantized rows and from 48.64 to 37.31 ms for the full
100,000-row quantized fixture. Digits moved from 2.20 to 2.14 ms. These
changes target byte-valued features. Continuous features use a separate path.

## Checks and experimental records

The patch passed 300 forest parity, state and sklearn compliance tests on
Python 3.14.2 with sklearn 1.9.1. Warmup tree hashes matched within each
ExtraTrees comparison, including packed nodes, values, weighted sample
counts and missing-value directions. The tests used isolated native modules.

- [CPU trials](cpu.json) compare independently compiled variants within each
  block. In A, `tail` masks partial class vectors, `split` separates gather
  and reduction, `skip` skips terminal partitions, and `strict` tightens the
  sparse-column cutoff. In B, `overlap` adds the last overlapping load.
  In C, `mask` tests per-row nonzero bitmaps. Skipping partitions, tightening
  the cutoff and building bitmaps showed no consistent gain.
- [Scheduling trials](schedule.json) encode first and second wave widths,
  first and later budgets, reserved trees, and maximum waves in that order.
  The sorted-data probe excludes 23 ms to reorder the input.
- [Hybrid trials](hybrid.json) use `vector` for the two CPU changes and
  `both` for their combination with larger GPU budgets. `installed` is the
  original rebuilt extension. The scheduler setting was varied only in
  scratch copies.

## Reproduce the paired comparison

Start in the rebuilt repository with the existing extensions built and the
MNIST dataset cached. These commands use a temporary copy of the source,
preserving the installed extensions. Both builds need Metal support.

```sh
exp=benchmarks/experiments/extra-trees-followup-2026-12-12
work=$(mktemp -d)
cp -R src setup.py pyproject.toml README.md LICENSE "$work/"
patch -s -d "$work" -p1 -i "$PWD/$exp/vector.patch"
py="$PWD/.venv/bin/python"
(cd "$work" && "$py" setup.py build_ext --inplace -j 3)
ext=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
kernels="$work/src/mlxlearn/_kernels"
PYTHONPATH=src:. "$py" "$exp/compare.py" "$kernels/_forest_cpu_native$ext" "$kernels/_forest_metal$ext" "$work/comparison.json"
```
