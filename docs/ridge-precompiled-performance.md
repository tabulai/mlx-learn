# Precompiled Ridge on Apple M4 Max

Five seeds and 23 dense workloads in float32 and float64 compare the public patched Ridge at `cb4196c3a3`, the fused implementation at `cbb2bc9f4a`, and unmodified scikit-learn 1.9.1. The M4 Max has 128 GB of unified memory.

A subsequent driver-error fix at `0732d352ba` releases NumPy buffers when Metal fails before enqueueing a command. The library-only A/B, accuracy checks, and package installation checks used that revision. Both revisions used the same shader source and fit algorithms.

| Measurement | New vs previous | Previous vs stock | New vs stock | Previous ≥5× stock | New ≥5× stock |
|---|---:|---:|---:|---:|---:|
| First fit, after import | 1.28× | 2.30× | 2.96× | 10/46 | 15/46 |
| Warm fit | 1.00× | 4.33× | 4.32× | 23/46 | 23/46 |
| Provider setup plus first fit | 1.01× | 1.16× | 1.17× | 2/46 | 2/46 |

**New cold 5× cases.** penalties (float32, 2.04× → 6.72×), penalties (float64, 3.54× → 12.72×), penalties-wide (float32, 1.88× → 7.12×), penalties-wide (float64, 3.13× → 11.73×), weighted (float64, 4.94× → 5.36×).

**Cases falling below 5× cold.** None.

## What changed

The arm64 wheel carries 15 single-target Metal kernels as portable AIR plus GPU-specific pipeline binaries. A compatible driver can load the compiled pipeline for its GPU family. Other drivers can compile the portable AIR, and installations without the library retain the existing MLX solver. Device creation still happens on the first GPU fit.

The native solver submits data preparation and the initial conjugate-gradient iterations in one command buffer. It reads contiguous NumPy designs from unified memory when Metal can register their pages, reduces the panel products in parallel, and reuses one purgeable scratch allocation for repeated fits of the same size. The solver checks coefficients or residuals against the original design in double precision and can refine or switch methods.

Compact problems with many distinct target penalties can use a certified CPU solve. The larger 64-target problem continues to use the existing GPU solver. The smallest CPU fits also import less solver code on their first call.

## Where the speedups came from

An untimed replay on seed 912340 recorded the backend and numerical method that produced the final coefficients. The table groups the matched timing measurements by that replay. Ratios are geometric means within each group.

| Final fit route | Cases | Cold vs previous | Cold vs stock | Previous ≥5× cold | Current ≥5× cold | Warm vs previous | Warm vs stock |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU with shared Cholesky preconditioner | 4 | 3.62× | 9.19× | 0 | 4 | 1.20× | 10.75× |
| Other CPU | 12 | 1.42× | 2.84× | 1 | 2 | 1.00× | 4.21× |
| Other Metal | 7 | 0.97× | 3.32× | 3 | 3 | 0.94× | 6.52× |
| Precompiled single-target Metal | 15 | 1.12× | 3.83× | 6 | 6 | 1.00× | 6.26× |
| Stock dispatch | 8 | 1.07× | 1.00× | 0 | 0 | 1.00× | 0.99× |

Across all five seeds, 22 of 46 warm workloads stayed at or above 5× stock on every seed.

Across all five seeds, 12 of 46 cold workloads stayed at or above 5× stock on every seed.

The three largest warm slowdowns versus the predecessor were penalties64 (float32, 0.79×), highdim (float64, 0.79×), housing-rff (float32, 0.79×). Each table row below includes the corresponding times for both builds.

## Isolating the precompiled pipelines

We compared two otherwise identical builds using the very same portable AIR bytes. One also carried GPU machine code. The driver loaded all 15 pipelines in 0.54 ms with a binary archive, versus 12.12 ms from AIR. Each number is the median of five fresh processes. The archive probe requested failure on any binary miss. Creating the Metal device itself took 24.17 ms with the archive and 24.81 ms with AIR. These measurements preserve normal OS and driver disk caches.

The next table isolates the library swap inside the public estimator on four combinations. It reports median time per variant and the median paired ratio over three seeds. Each process measured its first fit and one repeat.

| Workload | AIR first fit (ms) | Archive first fit (ms) | Cold speedup | Warm speedup |
|---|---:|---:|---:|---:|
| highdim/float32 | 56.24 | 41.70 | 1.34× | 0.85× |
| highdim/float64 | 66.79 | 55.74 | 1.23× | 0.99× |
| tall4096/float32 | 85.74 | 72.69 | 1.22× | 1.00× |
| tall4096/float64 | 102.49 | 91.68 | 1.12× | 1.01× |

## Complete fit timings

Each row reports a training shape as rows × features × targets. Times are in milliseconds. Warm and cold ratios use paired observations. Separately reported median times may give a slightly different ratio.

### Cold

| Workload | Shape | Type | New (ms) | Previous (ms) | Stock (ms) | New vs previous | New vs stock |
|---|---:|---|---:|---:|---:|---:|---:|
| diabetes | 350 × 10 × 1 | float32 | 0.36 | 0.74 | 0.59 | 2.23× | 1.69× |
| diabetes | 350 × 10 × 1 | float64 | 0.35 | 0.77 | 0.57 | 2.20× | 1.61× |
| small | 256 × 16 × 1 | float32 | 0.40 | 0.83 | 1.59 | 2.15× | 3.97× |
| small | 256 × 16 × 1 | float64 | 0.36 | 0.83 | 1.55 | 2.36× | 4.29× |
| mid | 8,192 × 64 × 1 | float32 | 1.24 | 1.47 | 1.97 | 1.18× | 1.59× |
| mid | 8,192 × 64 × 1 | float64 | 1.26 | 1.57 | 2.39 | 1.20× | 1.93× |
| tall | 256,000 × 128 × 1 | float32 | 8.24 | 8.05 | 31.14 | 1.00× | 3.73× |
| tall | 256,000 × 128 × 1 | float64 | 8.54 | 9.47 | 54.99 | 1.03× | 6.39× |
| large | 65,536 × 512 × 1 | float32 | 43.76 | 42.88 | 38.55 | 0.96× | 0.88× |
| large | 65,536 × 512 × 1 | float64 | 51.28 | 54.44 | 73.26 | 1.10× | 1.48× |
| highdim | 32,768 × 1,024 × 1 | float32 | 46.58 | 54.74 | 46.72 | 1.17× | 1.01× |
| highdim | 32,768 × 1,024 × 1 | float64 | 52.57 | 56.99 | 106.80 | 1.15× | 2.09× |
| wide | 512 × 4,096 × 1 | float32 | 4.96 | 5.68 | 5.00 | 1.13× | 1.01× |
| wide | 512 × 4,096 × 1 | float64 | 7.69 | 8.73 | 7.98 | 1.11× | 1.01× |
| tall2048 | 16,384 × 2,048 × 1 | float32 | 46.81 | 57.45 | 80.19 | 1.21× | 1.66× |
| tall2048 | 16,384 × 2,048 × 1 | float64 | 60.03 | 70.26 | 182.72 | 1.14× | 2.90× |
| tall4096 | 16,384 × 4,096 × 1 | float32 | 74.39 | 86.13 | 284.21 | 1.14× | 3.86× |
| tall4096 | 16,384 × 4,096 × 1 | float64 | 90.78 | 106.99 | 633.97 | 1.14× | 6.82× |
| tall8192 | 32,768 × 8,192 × 1 | float32 | 192.16 | 199.37 | 1,547.81 | 1.02× | 8.15× |
| tall8192 | 32,768 × 8,192 × 1 | float64 | 266.51 | 270.87 | 4,220.87 | 1.05× | 16.19× |
| wide32768 | 8,192 × 32,768 × 1 | float32 | 174.58 | 177.69 | 1,499.25 | 1.03× | 8.65× |
| wide32768 | 8,192 × 32,768 × 1 | float64 | 241.40 | 248.69 | 4,161.89 | 1.00× | 17.52× |
| wide8192 | 2,048 × 8,192 × 1 | float32 | 42.34 | 52.33 | 47.59 | 1.26× | 1.17× |
| wide8192 | 2,048 × 8,192 × 1 | float64 | 49.55 | 59.72 | 105.44 | 1.21× | 2.20× |
| wide16384 | 4,096 × 16,384 × 1 | float32 | 71.26 | 83.79 | 275.98 | 1.11× | 3.86× |
| wide16384 | 4,096 × 16,384 × 1 | float64 | 89.00 | 97.60 | 615.09 | 1.14× | 7.23× |
| square | 2,048 × 2,048 × 1 | float32 | 33.78 | 34.57 | 33.93 | 1.02× | 1.00× |
| square | 2,048 × 2,048 × 1 | float64 | 58.24 | 58.47 | 56.93 | 1.00× | 0.98× |
| weighted | 32,768 × 128 × 8 | float32 | 2.69 | 2.88 | 8.58 | 1.05× | 3.20× |
| weighted | 32,768 × 128 × 8 | float64 | 2.71 | 2.91 | 14.38 | 1.10× | 5.36× |
| correlated | 8,192 × 512 × 1 | float32 | 7.01 | 7.95 | 7.21 | 1.13× | 1.04× |
| correlated | 8,192 × 512 × 1 | float64 | 12.68 | 13.44 | 12.37 | 1.07× | 1.00× |
| shared | 4,096 × 1,024 × 32 | float32 | 13.43 | 14.26 | 13.28 | 1.05× | 1.00× |
| shared | 4,096 × 1,024 × 32 | float64 | 22.59 | 23.70 | 22.68 | 1.05× | 0.99× |
| penalties | 4,096 × 1,024 × 32 | float32 | 15.54 | 51.33 | 104.59 | 3.30× | 6.72× |
| penalties | 4,096 × 1,024 × 32 | float64 | 15.14 | 54.86 | 193.92 | 3.63× | 12.72× |
| penalties64 | 8,192 × 2,048 × 64 | float32 | 73.14 | 74.74 | 884.73 | 0.98× | 11.97× |
| penalties64 | 8,192 × 2,048 × 64 | float64 | 87.21 | 81.76 | 1,623.45 | 0.99× | 19.00× |
| penalties-wide | 1,024 × 4,096 × 32 | float32 | 13.57 | 51.65 | 96.74 | 3.80× | 7.12× |
| penalties-wide | 1,024 × 4,096 × 32 | float64 | 15.31 | 56.99 | 179.49 | 3.77× | 11.73× |
| fashion-inpainting | 60,000 × 720 × 1 | float32 | 58.54 | 53.93 | 55.47 | 0.94× | 0.92× |
| fashion-inpainting | 60,000 × 720 × 1 | float64 | 74.08 | 74.87 | 103.26 | 1.01× | 1.36× |
| housing | 16,384 × 8 × 1 | float32 | 0.90 | 1.14 | 2.25 | 1.28× | 2.39× |
| housing | 16,384 × 8 × 1 | float64 | 0.88 | 1.09 | 1.72 | 1.23× | 1.97× |
| housing-rff | 16,384 × 4,096 × 1 | float32 | 93.27 | 88.54 | 289.34 | 0.95× | 3.16× |
| housing-rff | 16,384 × 4,096 × 1 | float64 | 113.69 | 111.42 | 655.05 | 1.00× | 5.62× |

### Warm

| Workload | Shape | Type | New (ms) | Previous (ms) | Stock (ms) | New vs previous | New vs stock |
|---|---:|---|---:|---:|---:|---:|---:|
| diabetes | 350 × 10 × 1 | float32 | 0.04 | 0.03 | 0.25 | 1.00× | 7.10× |
| diabetes | 350 × 10 × 1 | float64 | 0.03 | 0.03 | 0.23 | 0.99× | 7.17× |
| small | 256 × 16 × 1 | float32 | 0.04 | 0.03 | 0.24 | 0.98× | 6.35× |
| small | 256 × 16 × 1 | float64 | 0.04 | 0.04 | 0.27 | 0.98× | 6.35× |
| mid | 8,192 × 64 × 1 | float32 | 0.32 | 0.30 | 0.65 | 0.96× | 2.10× |
| mid | 8,192 × 64 × 1 | float64 | 0.34 | 0.35 | 0.89 | 0.99× | 2.62× |
| tall | 256,000 × 128 × 1 | float32 | 6.51 | 6.44 | 22.55 | 0.99× | 3.48× |
| tall | 256,000 × 128 × 1 | float64 | 6.53 | 6.67 | 39.68 | 1.00× | 6.09× |
| large | 65,536 × 512 × 1 | float32 | 11.68 | 11.72 | 28.93 | 0.94× | 2.47× |
| large | 65,536 × 512 × 1 | float64 | 20.39 | 17.47 | 56.83 | 0.86× | 2.79× |
| highdim | 32,768 × 1,024 × 1 | float32 | 17.08 | 14.84 | 37.18 | 0.96× | 2.29× |
| highdim | 32,768 × 1,024 × 1 | float64 | 24.11 | 19.02 | 85.64 | 0.79× | 3.99× |
| wide | 512 × 4,096 × 1 | float32 | 2.91 | 2.94 | 2.89 | 1.00× | 0.98× |
| wide | 512 × 4,096 × 1 | float64 | 5.37 | 5.39 | 5.32 | 1.00× | 0.99× |
| tall2048 | 16,384 × 2,048 × 1 | float32 | 18.62 | 20.64 | 61.94 | 1.06× | 3.33× |
| tall2048 | 16,384 × 2,048 × 1 | float64 | 26.94 | 24.09 | 152.13 | 1.05× | 5.82× |
| tall4096 | 16,384 × 4,096 × 1 | float32 | 36.79 | 42.97 | 241.32 | 1.23× | 6.57× |
| tall4096 | 16,384 × 4,096 × 1 | float64 | 63.22 | 55.79 | 585.17 | 0.97× | 9.80× |
| tall8192 | 32,768 × 8,192 × 1 | float32 | 158.25 | 150.75 | 1,480.51 | 0.97× | 9.40× |
| tall8192 | 32,768 × 8,192 × 1 | float64 | 225.38 | 222.15 | 3,845.50 | 0.98× | 17.26× |
| wide32768 | 8,192 × 32,768 × 1 | float32 | 141.42 | 129.29 | 1,366.29 | 0.94× | 9.67× |
| wide32768 | 8,192 × 32,768 × 1 | float64 | 198.36 | 194.77 | 3,873.10 | 0.97× | 19.19× |
| wide8192 | 2,048 × 8,192 × 1 | float32 | 12.78 | 13.48 | 38.95 | 1.08× | 3.04× |
| wide8192 | 2,048 × 8,192 × 1 | float64 | 15.52 | 19.41 | 85.71 | 1.13× | 5.50× |
| wide16384 | 4,096 × 16,384 × 1 | float32 | 42.55 | 33.01 | 237.66 | 0.94× | 5.47× |
| wide16384 | 4,096 × 16,384 × 1 | float64 | 53.13 | 58.72 | 536.76 | 1.07× | 10.18× |
| square | 2,048 × 2,048 × 1 | float32 | 28.85 | 28.85 | 29.20 | 1.00× | 1.00× |
| square | 2,048 × 2,048 × 1 | float64 | 48.77 | 49.20 | 48.28 | 1.00× | 0.99× |
| weighted | 32,768 × 128 × 8 | float32 | 1.63 | 1.64 | 5.28 | 1.00× | 3.23× |
| weighted | 32,768 × 128 × 8 | float64 | 1.55 | 1.68 | 9.19 | 0.99× | 5.86× |
| correlated | 8,192 × 512 × 1 | float32 | 4.82 | 4.80 | 4.81 | 1.00× | 1.00× |
| correlated | 8,192 × 512 × 1 | float64 | 8.87 | 8.82 | 8.70 | 0.99× | 0.98× |
| shared | 4,096 × 1,024 × 32 | float32 | 10.54 | 10.53 | 10.57 | 1.00× | 1.00× |
| shared | 4,096 × 1,024 × 32 | float64 | 18.00 | 17.96 | 18.20 | 1.00× | 1.00× |
| penalties | 4,096 × 1,024 × 32 | float32 | 13.32 | 11.99 | 99.65 | 0.91× | 7.59× |
| penalties | 4,096 × 1,024 × 32 | float64 | 12.81 | 16.39 | 184.44 | 1.28× | 14.41× |
| penalties64 | 8,192 × 2,048 × 64 | float32 | 37.51 | 28.80 | 861.28 | 0.79× | 23.02× |
| penalties64 | 8,192 × 2,048 × 64 | float64 | 41.92 | 50.90 | 1,602.42 | 1.26× | 38.69× |
| penalties-wide | 1,024 × 4,096 × 32 | float32 | 10.43 | 12.73 | 91.73 | 1.22× | 8.77× |
| penalties-wide | 1,024 × 4,096 × 32 | float64 | 12.39 | 18.25 | 172.37 | 1.46× | 13.94× |
| fashion-inpainting | 60,000 × 720 × 1 | float32 | 21.51 | 20.77 | 42.12 | 0.97× | 1.96× |
| fashion-inpainting | 60,000 × 720 × 1 | float64 | 31.33 | 28.91 | 73.88 | 0.95× | 2.42× |
| housing | 16,384 × 8 × 1 | float32 | 0.22 | 0.22 | 0.56 | 1.01× | 2.79× |
| housing | 16,384 × 8 × 1 | float64 | 0.23 | 0.25 | 0.54 | 1.09× | 2.49× |
| housing-rff | 16,384 × 4,096 × 1 | float32 | 51.87 | 40.44 | 255.69 | 0.79× | 4.99× |
| housing-rff | 16,384 × 4,096 × 1 | float64 | 64.86 | 61.76 | 618.86 | 0.97× | 9.64× |

## Protocol and accuracy

The non-slow suite passed 6,112 tests with 9 skips. All 106 Ridge tests passed separately on Python 3.10, 3.11 and 3.14, exercising both CPU and physical Metal. Six isolated driver-failure checks exercised buffer lifetime and refused reuse of an indeterminate session.

A local arm64 wheel built from the source distribution passed all 15 strict archive hits after installation. Installed wheels containing native binaries, only portable AIR, or no precompiled library all matched a float64 Cholesky reference on CPU and Metal. The largest relative coefficient error in those installation checks was 3.61 × 10⁻¹³.

All three implementations use the same inputs, penalties and sample weights. Stock uses its ordinary solver and thread settings. Each fit starts with a new estimator and finishes with host coefficients available. Input generation, estimator construction, and prediction are outside the fit timer. The cold workers also measure the provider import and patch setup after Python and NumPy startup. Metal and OS caches remain in their normal state.

Each warm worker warms up once per workload, then times three fits in rotating provider order. For every cold case and seed, fresh processes run in both forward and reversed creation and fit orders. We sum each provider’s times in the two orders before taking a ratio. Reported workload speedups are medians across five seeds. Overall speedups are equal-weight geometric means across 46 workload/dtype combinations.

The five seeds were 912340–912344. Each of the 46 combinations received 10 fresh-process fits per provider and 15 warmed timed fits per provider. Stock and the patched providers used their default thread settings.

A sampler recorded load roughly every 18 seconds. An unrelated CPython 3.13 worker pool had at least one process using half a CPU or more in 28 of 96 samples, with a peak of 14 busy workers. Raw readings are in the archive.

| Seed | Previous ≥5× cold | Current ≥5× cold | Cold vs previous | Cold vs stock | Current ≥5× warm | Warm vs stock |
|---|---:|---:|---:|---:|---:|---:|
| 912340 | 10 | 14 | 1.35× | 2.97× | 24 | 4.40× |
| 912341 | 9 | 13 | 1.29× | 2.86× | 22 | 4.38× |
| 912342 | 11 | 15 | 1.26× | 2.96× | 24 | 4.34× |
| 912343 | 11 | 16 | 1.29× | 2.96× | 22 | 4.32× |
| 912344 | 11 | 15 | 1.28× | 2.99× | 23 | 4.32× |

Predictions on 64 held-out rows were checked on every workload and seed. The largest relative L2 differences against same-dtype stock were 0.000862 in float32 and 7.5e-11 in float64. Independent double-precision references use a full centered-design SVD for the 64-target workload and augmented column-pivoted QR for the two real-data problems.

| Independent reference | Dtype | New prediction error | Stock prediction error |
|---|---|---:|---:|
| fashion-inpainting | float32 | 6.53e-08 | 0.00071 |
| housing-rff | float32 | 5.94e-08 | 2.04e-06 |
| penalties64 | float32 | 9.97e-07 | 3.31e-06 |
| penalties64 | float64 | 9.77e-15 | 1.17e-14 |

Two additional seeds (925811–925812) checked the final driver-error fix against the same predecessor and stock on four workloads, again with reversed cold order and three warm pairs. These checks are separate from the full-panel estimates.

| Final-revision workload | Cold vs stock | Warm vs stock |
|---|---:|---:|
| highdim/float32 | 0.96× | 2.53× |
| highdim/float64 | 1.84× | 4.21× |
| penalties-wide/float32 | 7.37× | 8.58× |
| penalties-wide/float64 | 11.87× | 14.19× |
| penalties/float32 | 6.83× | 7.62× |
| penalties/float64 | 12.47× | 13.86× |
| tall4096/float32 | 3.93× | 6.29× |
| tall4096/float64 | 6.96× | 9.48× |

## Reproduce the comparison

From the candidate checkout, set `PREVIOUS_SRC` to the package directory containing the predecessor’s wheel-installed `mlxlearn`. Build the candidate in place first. Cache California Housing and set `RIDGE_FASHION_NPY` to the Fashion-MNIST pixel file as described in the dataset notes.

```bash
export PYTHONPATH="$PWD/src"
python setup.py build_ext --inplace
cases=(diabetes small mid tall large highdim wide tall2048 tall4096 tall8192 wide32768 wide8192 wide16384 square weighted correlated shared penalties penalties64 penalties-wide housing housing-rff fashion-inpainting)
python -m benchmarks.ridge_compare --previous-src "$PREVIOUS_SRC" --rounds 5 --seed 912340 --cases "${cases[@]}" --cold --output forward.json
python -m benchmarks.ridge_compare --previous-src "$PREVIOUS_SRC" --rounds 5 --seed 912340 --cases "${cases[@]}" --cold --cold-order-from forward.json --reverse-order --output reverse.json
python -m benchmarks.ridge_compare --previous-src "$PREVIOUS_SRC" --rounds 5 --seed 912340 --cases "${cases[@]}" --pairs 3 --output warm.json
```

[Paired timings and validation data](../benchmarks/results/ridge-precompiled-m4-max-2026-12-01.json.gz) · [Benchmark harness](../benchmarks/ridge_compare.py) · [Datasets and input generation](ridge-performance.md#benchmark-protocol)
