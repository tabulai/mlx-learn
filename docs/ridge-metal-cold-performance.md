# Ridge fit timings on Apple M4 Max

Stock scikit-learn 1.9.1 and the public patched estimator were timed on the same machine with 128 GB of unified memory. The candidate is `8f0a692ec4`, the immediate baseline is `58690d2`, and the warm regression comparison also includes the earlier fused build `cbb2bc9`.

| Fits | Baseline vs stock | Candidate vs stock | Baseline ≥5× | Candidate ≥5× |
|---|---:|---:|---:|---:|
| Cold, Metal | 3.57× | 4.85× | 9/22 | 13/22 |
| Warm, Metal | 7.16× | 7.86× | 14/22 | 15/22 |
| Cold, all | 2.94× | 3.39× | 15/46 | 19/46 |
| Warm, all | 4.62× | 4.83× | 24/46 | 25/46 |
| Setup plus first fit, all | 1.18× | 1.20× | 2/46 | 2/46 |

## What changed

The first eligible Ridge fit opens Metal while the host validates and centers the design. On a Mac with a single unified-memory GPU it selects that device directly from the enumerated list. On other configurations it asks Metal for the system default.

Across eight pairs of fresh processes, median device-open latency was 6.52 ms with enumeration and 25.13 ms with the default-device lookup. From first lookup through completion of a GPU buffer fill, the times were 21.97 and 41.10 ms. This component test is separate from the public fit timings.

Eligible float32 solves pack each group of 32 design values into signed 16-bit integers with a shared scale. GPU products accumulate in float32. For correlated designs, the GPU computes sampled Gram columns for the Nyström preconditioner. Larger multi-target fits keep the initial cross moment on the GPU. The solver verifies candidate coefficients against the original design in float64 and can refine them or change methods.

## Cold Metal fits

All four new crossings also cleared 5× by median on three additional seeds, 948219–948221, with fresh processes in both orders. The two rightmost columns use those independent seeds.

| New cold crossing | Baseline vs stock | Candidate vs stock | Seeds ≥5× | Independent repeat vs stock | Repeat seeds ≥5× |
|---|---:|---:|---:|---:|---:|
| housing-rff/float32 | 3.20× | 5.12× | 4/5 | 6.30× | 3/3 |
| tall2048/float64 | 3.02× | 5.10× | 3/5 | 5.08× | 2/3 |
| tall4096/float32 | 3.54× | 5.49× | 5/5 | 6.35× | 3/3 |
| wide16384/float32 | 3.52× | 5.58× | 5/5 | 6.01× | 3/3 |

Every Metal case that previously reached 5× also reached it in the new run. 11 of 22 GPU cases beat stock by 5× on every paired seed in the main panel.

Stock had the faster cold fit on fashion-inpainting/float32 (0.95×) and large/float32 (0.86×).

## Previously reported warm regressions

This separate five-seed panel balances both timing position and the preceding fit across stock and all three patched revisions. Times are median milliseconds. A ratio above 1 means the candidate was faster.

| Workload | Fused | Immediate baseline | Candidate | Stock | vs fused | vs immediate | vs stock |
|---|---:|---:|---:|---:|---:|---:|---:|
| highdim/float64 | 17.28 | 20.80 | 16.74 | 87.32 | 1.01× | 1.23× | 5.25× |
| housing-rff/float32 | 39.91 | 40.57 | 32.44 | 260.59 | 1.26× | 1.21× | 7.78× |
| penalties64/float32 | 27.36 | 27.77 | 26.20 | 863.87 | 1.08× | 1.04× | 32.27× |

The earlier rotating order balanced timing position but could put the same GPU build immediately after stock for most fits on a given seed. In the initial 64-target run, the candidate took about 38 ms immediately after stock and 24–25 ms after another GPU fit. That order gave the candidate 0.84× versus the fused build on this case. The table uses the predecessor-balanced repeat on the same seeds. Both sets of observations are archived.

The following median times in milliseconds isolate two of the four equally represented preceding providers.

| Workload | Fused after own fit | Candidate after own fit | Fused after stock | Candidate after stock |
|---|---:|---:|---:|---:|
| highdim/float64 | 15.00 | 15.81 | 19.95 | 19.92 |
| housing-rff/float32 | 37.19 | 29.43 | 50.95 | 48.69 |
| penalties64/float32 | 25.47 | 24.19 | 41.98 | 40.36 |

## Method and accuracy

Each of the 23 workloads ran in float32 and float64. The 46 combinations have equal weight in geometric means. The public fit includes validation, native device initialization where needed, computation, and host coefficient materialization. Dataset generation, estimator construction, prediction, and the provider import are outside the fit timer. The setup-inclusive row adds provider import and patch setup after Python and NumPy startup. OS and driver caches retain their normal state.

Seeds 947360–947364 each ran once per cold order using fresh processes. We reversed both process creation and fit order, summed the two times per provider, and took the median paired speedup across seeds. Warm workers ran six timed fits per provider and seed in a Williams design. At the start of each row the first provider ran one extra untimed fit. Every provider occupied every timing position equally often and followed each provider, including itself, equally often. Warm regression checks used independent seeds 946830–946834 and four balanced fits per provider per seed. A Metal case requires the fitted estimator to report the GPU on every timed fit for that workload and dtype. The archive includes every measured backend, solver and timing.

Held-out predictions were checked after every panel. The largest relative L2 differences from same-dtype stock were 0.00087 for float32 and 5.89e-12 for float64. The following independent references use float64 column-pivoted augmented QR or centered-design SVD.

| Independent reference | Candidate prediction error | Stock prediction error |
|---|---:|---:|
| fashion-inpainting/float32 | 5.5e-08 | 0.000499 |
| housing-rff/float32 | 7.46e-08 | 1.75e-06 |
| penalties64/float32 | 1.02e-06 | 3.77e-06 |
| penalties64/float64 | 1e-14 | 1.14e-14 |

### Verification

- Full non-slow suite — 6125 passed, 9 skipped, 213 warnings in 124.21s (0:02:04).
- Ridge on Python 3.10 — 117 passed, 556 warnings in 2.64s.
- Ridge on Python 3.11 — 117 passed, 4 warnings in 2.62s.
- Ridge on Python 3.14 — 117 passed, 4 warnings in 1.14s.
- Ridge from the installed wheel — 117 passed, 4 warnings in 1.72s.

The arm64 wheel was built from the source distribution and its CPU and GPU estimates were checked against an independent float64 Cholesky solve. All 33 compute pipelines loaded with the driver configured to reject binary archive misses.

The load sampler saw at least one unrelated CPython 3.13 worker using half a CPU in 0 of 154 observations.

## Complete fit timings

Times are median milliseconds. Speedups use paired measurements, so ratios can differ slightly from dividing the displayed median times.

| Case | Dtype | Backend | Cold baseline | Cold candidate | Cold stock | Cold vs stock | Warm baseline | Warm candidate | Warm stock | Warm vs stock |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| diabetes | float32 | cpu | 0.33 | 0.33 | 0.57 | 1.67× | 0.03 | 0.03 | 0.23 | 7.42× |
| diabetes | float64 | cpu | 0.31 | 0.34 | 0.55 | 1.67× | 0.03 | 0.03 | 0.22 | 6.91× |
| small | float32 | cpu | 0.34 | 0.37 | 1.46 | 3.99× | 0.03 | 0.03 | 0.22 | 6.81× |
| small | float64 | cpu | 0.35 | 0.36 | 1.46 | 4.10× | 0.03 | 0.03 | 0.22 | 7.08× |
| mid | float32 | cpu | 1.28 | 1.24 | 2.01 | 1.60× | 0.32 | 0.32 | 0.62 | 1.89× |
| mid | float64 | cpu | 1.30 | 1.24 | 2.39 | 1.93× | 0.33 | 0.33 | 0.90 | 2.78× |
| tall | float32 | cpu | 8.17 | 8.08 | 31.10 | 3.83× | 6.38 | 6.40 | 22.87 | 3.54× |
| tall | float64 | cpu | 8.37 | 8.42 | 55.03 | 6.53× | 6.57 | 6.61 | 39.92 | 6.05× |
| large | float32 | mlx | 44.29 | 47.39 | 39.09 | 0.86× | 12.85 | 10.75 | 29.10 | 2.86× |
| large | float64 | mlx | 49.43 | 30.75 | 80.38 | 2.61× | 17.30 | 17.66 | 64.16 | 3.49× |
| highdim | float32 | mlx | 51.34 | 25.52 | 50.50 | 1.88× | 16.15 | 13.01 | 36.12 | 2.93× |
| highdim | float64 | mlx | 53.89 | 59.46 | 103.47 | 1.73× | 19.66 | 17.05 | 92.43 | 5.32× |
| wide | float32 | sklearn | 4.98 | 5.01 | 4.94 | 0.98× | 2.98 | 2.95 | 2.95 | 0.99× |
| wide | float64 | sklearn | 7.96 | 7.90 | 7.93 | 1.01× | 5.43 | 5.42 | 5.46 | 1.01× |
| tall2048 | float32 | mlx | 47.76 | 29.23 | 77.24 | 2.66× | 15.48 | 14.63 | 62.80 | 4.31× |
| tall2048 | float64 | mlx | 64.73 | 38.30 | 191.01 | 5.10× | 22.82 | 22.46 | 155.50 | 6.91× |
| tall4096 | float32 | mlx | 80.98 | 50.93 | 280.95 | 5.49× | 34.75 | 28.64 | 266.84 | 8.96× |
| tall4096 | float64 | mlx | 99.47 | 78.98 | 650.22 | 8.25× | 58.63 | 57.05 | 605.12 | 10.59× |
| tall8192 | float32 | mlx | 195.66 | 158.74 | 1623.49 | 10.34× | 146.49 | 133.38 | 1481.67 | 11.12× |
| tall8192 | float64 | mlx | 271.78 | 231.78 | 4206.64 | 17.87× | 217.70 | 194.98 | 4111.72 | 21.02× |
| wide32768 | float32 | mlx | 184.32 | 148.80 | 1549.61 | 10.66× | 134.64 | 118.18 | 1404.52 | 11.81× |
| wide32768 | float64 | mlx | 250.63 | 212.84 | 4277.04 | 19.21× | 185.75 | 194.66 | 3959.68 | 20.54× |
| wide8192 | float32 | mlx | 43.80 | 21.53 | 48.79 | 2.27× | 11.64 | 10.57 | 39.26 | 4.02× |
| wide8192 | float64 | mlx | 49.00 | 24.73 | 102.53 | 4.22× | 14.03 | 13.20 | 87.10 | 6.64× |
| wide16384 | float32 | mlx | 78.93 | 47.65 | 269.85 | 5.58× | 34.87 | 25.87 | 244.01 | 9.10× |
| wide16384 | float64 | mlx | 98.72 | 73.92 | 628.07 | 8.69× | 50.72 | 49.05 | 529.13 | 10.75× |
| square | float32 | sklearn | 33.92 | 33.30 | 33.25 | 1.01× | 29.62 | 29.70 | 29.67 | 1.00× |
| square | float64 | sklearn | 56.31 | 57.02 | 57.57 | 1.00× | 49.81 | 49.57 | 49.17 | 1.00× |
| weighted | float32 | cpu | 2.72 | 2.65 | 8.70 | 3.26× | 1.59 | 1.36 | 5.36 | 3.93× |
| weighted | float64 | cpu | 2.73 | 2.75 | 14.63 | 5.33× | 1.50 | 1.41 | 9.26 | 6.59× |
| correlated | float32 | sklearn | 7.18 | 6.99 | 7.05 | 1.01× | 4.91 | 4.89 | 4.88 | 1.00× |
| correlated | float64 | sklearn | 12.52 | 12.54 | 12.79 | 1.00× | 9.25 | 8.94 | 9.13 | 1.02× |
| shared | float32 | sklearn | 13.35 | 13.35 | 13.28 | 0.99× | 10.91 | 10.94 | 11.01 | 0.99× |
| shared | float64 | sklearn | 22.85 | 22.90 | 23.08 | 1.02× | 18.31 | 18.22 | 18.17 | 1.00× |
| penalties | float32 | cpu | 15.21 | 15.14 | 101.58 | 6.65× | 13.52 | 13.62 | 100.43 | 7.52× |
| penalties | float64 | cpu | 15.07 | 15.32 | 191.18 | 12.41× | 12.93 | 12.76 | 188.61 | 14.57× |
| penalties64 | float32 | mlx | 75.05 | 68.67 | 878.52 | 12.65× | 27.73 | 26.37 | 874.50 | 33.45× |
| penalties64 | float64 | mlx | 81.76 | 77.68 | 1612.19 | 21.23× | 39.26 | 39.78 | 1632.59 | 41.37× |
| penalties-wide | float32 | cpu | 13.38 | 13.05 | 94.86 | 7.15× | 10.88 | 10.72 | 93.55 | 8.79× |
| penalties-wide | float64 | cpu | 15.05 | 15.10 | 177.82 | 11.82× | 12.65 | 12.56 | 175.22 | 13.87× |
| fashion-inpainting | float32 | mlx | 60.76 | 57.30 | 52.44 | 0.95× | 20.55 | 18.83 | 42.70 | 2.28× |
| fashion-inpainting | float64 | mlx | 74.63 | 75.25 | 100.51 | 1.29× | 30.08 | 30.00 | 79.30 | 2.66× |
| housing | float32 | cpu | 0.82 | 0.85 | 2.00 | 2.32× | 0.20 | 0.23 | 0.52 | 2.64× |
| housing | float64 | cpu | 0.85 | 0.80 | 1.67 | 2.07× | 0.21 | 0.22 | 0.52 | 2.33× |
| housing-rff | float32 | mlx | 93.12 | 58.74 | 298.32 | 5.12× | 38.06 | 30.44 | 267.22 | 8.42× |
| housing-rff | float64 | mlx | 122.14 | 70.26 | 649.86 | 9.23× | 68.52 | 55.56 | 626.08 | 10.91× |

## Reproducing the timing panels

Use the candidate checkout, a built package for each historical revision, and the cached datasets described in the dataset definitions. Set `PREVIOUS_SRC` and `ANCHOR_SRC` to the directories containing the two historical `mlxlearn` packages. Each command uses independent provider processes.

```bash
export PYTHONPATH="$PWD/src"
python setup.py build_ext --inplace
cases=(diabetes small mid tall large highdim wide tall2048 tall4096 tall8192 wide32768 wide8192 wide16384 square weighted correlated shared penalties penalties64 penalties-wide housing housing-rff fashion-inpainting)
base=(python -m benchmarks.ridge_compare --previous-src "$PREVIOUS_SRC" --seed 947360 --rounds 5 --cases "${cases[@]}")
"${base[@]}" --cold --output forward.json
"${base[@]}" --cold --cold-order-from forward.json --reverse-order --output reverse.json
"${base[@]}" --balanced-warm --output balanced-warm.json
check=(python -m benchmarks.ridge_compare --previous-src "$PREVIOUS_SRC" --anchor-src "$ANCHOR_SRC" --seed 946830 --rounds 5 --balanced-warm)
"${check[@]}" --cases highdim --dtypes float64 --output balanced-float64.json
"${check[@]}" --cases housing-rff penalties64 --dtypes float32 --output balanced-float32.json
```

[Raw observations and validation data](../benchmarks/results/ridge-metal-cold-m4-max-2026-12-02.json.gz) · [Benchmark harness](../benchmarks/ridge_compare.py) · [Dataset definitions](ridge-performance.md#benchmark-protocol)
