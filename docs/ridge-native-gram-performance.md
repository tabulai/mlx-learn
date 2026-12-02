# Cold and warm Ridge fits with precompiled Metal Gram kernels

Public `Ridge.fit` timings on Apple M4 Max with 128 GB of unified memory, scikit-learn 1.9.1, and Python 3.14.2. The candidate is `92ccf8cd44`. The immediate baseline is `8132a674d8`.

| Fits | Baseline vs stock | Candidate vs stock | Baseline ≥5× | Candidate ≥5× | Candidate faster than stock |
|---|---:|---:|---:|---:|---:|
| Cold, Metal | 4.88× | 5.55× | 13/22 | 12/22 | 22/22 |
| Warm, Metal | 7.51× | 7.77× | 15/22 | 16/22 | 22/22 |
| Cold, all | 3.42× | 3.61× | 19/46 | 18/46 | 41/46 |
| Warm, all | 4.73× | 4.81× | 25/46 | 26/46 | 42/46 |
| Setup + cold fit, Metal | 1.62× | 1.64× | 2/22 | 2/22 | 15/22 |

## The two float32 fits

| Workload | Cold baseline | Cold candidate | Cold sklearn | Cold speedup | Repeat speedup | Warm candidate | Warm sklearn | Warm speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion-MNIST inpainting, 60,000 × 720 | 62.74 ms | 33.88 ms | 56.57 ms | 1.65× | 1.42× | 16.34 ms | 42.37 ms | 2.61× |
| 65,536 × 512 | 54.45 ms | 21.35 ms | 40.45 ms | 1.89× | 1.76× | 10.25 ms | 28.98 ms | 2.89× |

Both float32 fits beat stock on all eight paired seeds across the main panel and independent repeat.

Including the provider import and sklearn patch, the ratios versus stock were 0.91× for Fashion and 0.89× for the 65,536 × 512 design.

The Metal kernels compute a symmetric Gram matrix and the design–target cross product on the GPU. Aligned unweighted float32 inputs are read directly from their original storage. Weighted, unaligned and double inputs use the existing centering and packing routines. The solver certifies the result on the original training data in double precision.

Eligible centered, unweighted float64 fits compute a two-word residual and a CG correction in the same Metal command buffer. The tall kernel keeps each row in registers while forming both the prediction and its gradient contribution. The wide kernel projects the residual into the centered dual space. The host sums both contributions in double precision and checks the result on the original design. Large shifts can select the original solver.

## Cold threshold checks

The rightmost columns use three fresh seeds, separate from the five in the main comparison. Each ratio compares a public first fit with stock sklearn.

| Workload | Main baseline | Main candidate | Candidate seeds ≥5× | Repeat baseline | Repeat candidate | Repeat seeds ≥5× |
|---|---:|---:|---:|---:|---:|---:|
| fashion-inpainting/float32 | 0.90× | 1.65× | 0/5 | 0.79× | 1.42× | 0/3 |
| highdim/float64 | 1.92× | 3.48× | 0/5 | 1.75× | 3.08× | 0/3 |
| housing-rff/float32 | 5.92× | 6.29× | 5/5 | 5.22× | 5.54× | 3/3 |
| large/float32 | 0.75× | 1.89× | 0/5 | 0.74× | 1.76× | 0/3 |
| large/float64 | 2.58× | 2.54× | 0/5 | 2.41× | 2.51× | 0/3 |
| tall2048/float64 | 5.03× | 4.86× | 2/5 | 4.89× | 5.46× | 2/3 |
| tall4096/float32 | 5.92× | 6.22× | 5/5 | 5.96× | 6.06× | 3/3 |
| wide16384/float32 | 6.17× | 6.13× | 5/5 | 5.68× | 6.27× | 3/3 |
| wide8192/float64 | 3.89× | 4.14× | 0/5 | 4.16× | 4.48× | 0/3 |

The cold Metal count was 12/22 at 5× for the candidate and 13/22 for the baseline on the same panel. The candidate fell below 5× on tall2048/float64, where the baseline crossed the threshold. The 16,384 × 2,048 float64 fit reached 4.86× in the main panel and 5.46× in the independent repeat. It exceeded 5× on 4 of the eight paired seeds.

## Previously tracked warm fits

| Workload | Baseline | Candidate | Candidate vs baseline | Candidate vs stock |
|---|---:|---:|---:|---:|
| highdim/float64 | 17.09 ms | 17.95 ms | 0.96× | 5.07× |
| housing-rff/float32 | 30.52 ms | 31.83 ms | 0.99× | 8.06× |
| penalties64/float32 | 26.67 ms | 27.13 ms | 0.98× | 32.51× |

## Accuracy and measurement

Each of 23 workloads ran in float32 and float64. Each cold fit used a fresh Python process, preloaded input data and the first public fit after provider import. The timer includes lazy Metal setup, training and the return of materialized coefficients. Normal OS and driver caches were available. The setup-inclusive row adds import and patch setup. Python startup and data generation are outside both timers.

Seeds 967510–967514 ran in both forward and reversed process-creation and fitting orders. For each seed, the cold ratio divides the sum of both stock times by the sum of both candidate times. Tables give the median of these paired ratios. Cold replication used seeds 970821–970823. Warm workers ran six timed fits per provider and seed, with equally balanced positions and preceding providers, including same-provider priming. Warm speedups are medians of per-seed paired medians. Aggregate speedups are equal-weight geometric means. Every Metal entry used the GPU on all its timed fits.

All panels checked held-out predictions. Maximum relative L2 differences from same-dtype stock were 0.000878 in float32 and 1.95e-11 in float64.

| Fit vs float64 augmented QR | CPU prediction error | GPU prediction error | Stock prediction error |
|---|---:|---:|---:|
| large/float32 | 8.47e-08 | 2.43e-07 | 7.66e-06 |
| fashion-inpainting/float32 | 4.59e-08 | 4.71e-08 | 0.000672 |
| wide8192/float64 | 6.16e-15 | 1.7e-11 | 6.9e-15 |
| tall2048/float64 | 8.24e-15 | 5.59e-14 | 7.98e-15 |
| highdim/float64 | 6.04e-15 | 6.02e-14 | 5.97e-15 |

### Verification

- Full non-slow suite — 6140 passed, 9 skipped, 213 warnings in 125.46s (0:02:05).
- Ridge, Python 3.10 — 132 passed, 613 warnings in 2.76s.
- Ridge, Python 3.11 — 132 passed, 4 warnings in 2.92s.
- Ridge, Python 3.14 — 132 passed, 4 warnings in 1.44s.
- Ridge from the installed wheel — 132 passed, 4 warnings in 2.06s.

The arm64 wheel was built from the source distribution. All 44 Metal pipelines loaded from the wheel with the driver set to reject a binary archive miss. The machine load sampler saw unrelated CPython 3.13 workers using at least half a CPU in 0 of 127 observations.

## All fit timings

All times are milliseconds. Dividing the displayed median times can differ from the paired speedup. The backend column gives the candidate’s actual fit backend.

| Workload | Dtype | Backend | Cold baseline | Cold candidate | Cold stock | Cold speedup | Warm baseline | Warm candidate | Warm stock | Warm speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| correlated | float32 | sklearn | 7.10 | 6.99 | 7.02 | 1.01× | 4.81 | 4.85 | 4.84 | 1.00× |
| correlated | float64 | sklearn | 12.35 | 12.31 | 12.26 | 0.99× | 8.98 | 8.83 | 8.93 | 1.00× |
| diabetes | float32 | cpu | 0.31 | 0.34 | 0.55 | 1.68× | 0.03 | 0.03 | 0.23 | 7.35× |
| diabetes | float64 | cpu | 0.31 | 0.32 | 0.51 | 1.59× | 0.03 | 0.03 | 0.23 | 7.04× |
| fashion-inpainting | float32 | mlx | 62.74 | 33.88 | 56.57 | 1.65× | 17.93 | 16.34 | 42.37 | 2.61× |
| fashion-inpainting | float64 | mlx | 89.37 | 52.56 | 83.93 | 1.80× | 31.36 | 26.73 | 74.63 | 2.86× |
| highdim | float32 | mlx | 23.56 | 22.95 | 47.04 | 2.11× | 12.76 | 14.97 | 36.03 | 2.54× |
| highdim | float64 | mlx | 56.30 | 29.92 | 106.45 | 3.48× | 17.09 | 17.95 | 85.62 | 5.07× |
| housing | float32 | cpu | 0.83 | 0.87 | 2.02 | 2.34× | 0.20 | 0.22 | 0.51 | 2.46× |
| housing | float64 | cpu | 0.83 | 0.85 | 1.66 | 1.97× | 0.20 | 0.20 | 0.49 | 2.51× |
| housing-rff | float32 | mlx | 50.22 | 48.52 | 299.95 | 6.29× | 30.52 | 31.83 | 263.33 | 8.06× |
| housing-rff | float64 | mlx | 72.51 | 69.88 | 648.71 | 9.26× | 55.90 | 54.19 | 577.44 | 10.48× |
| large | float32 | mlx | 54.45 | 21.35 | 40.45 | 1.89× | 11.26 | 10.25 | 28.98 | 2.89× |
| large | float64 | mlx | 28.96 | 29.60 | 74.74 | 2.54× | 16.80 | 18.16 | 59.83 | 3.34× |
| mid | float32 | cpu | 1.27 | 1.25 | 1.87 | 1.52× | 0.32 | 0.31 | 0.64 | 1.95× |
| mid | float64 | cpu | 1.19 | 1.20 | 2.29 | 1.94× | 0.32 | 0.31 | 0.91 | 2.94× |
| penalties | float32 | cpu | 14.95 | 14.98 | 102.30 | 6.83× | 13.53 | 13.34 | 99.72 | 7.45× |
| penalties | float64 | cpu | 14.93 | 15.00 | 191.52 | 12.80× | 13.01 | 12.78 | 186.94 | 14.96× |
| penalties-wide | float32 | cpu | 13.19 | 13.04 | 95.07 | 7.27× | 10.34 | 10.36 | 91.97 | 8.91× |
| penalties-wide | float64 | cpu | 15.00 | 15.28 | 178.11 | 11.76× | 12.39 | 12.42 | 174.52 | 13.92× |
| penalties64 | float32 | mlx | 63.87 | 67.51 | 868.83 | 12.74× | 26.67 | 27.13 | 875.50 | 32.51× |
| penalties64 | float64 | mlx | 75.68 | 72.96 | 1600.48 | 21.75× | 38.94 | 40.16 | 1604.88 | 40.11× |
| shared | float32 | sklearn | 12.98 | 13.13 | 13.19 | 0.99× | 10.58 | 10.75 | 10.77 | 1.00× |
| shared | float64 | sklearn | 22.61 | 22.58 | 22.31 | 0.99× | 17.96 | 18.12 | 17.90 | 1.01× |
| small | float32 | cpu | 0.37 | 0.35 | 1.51 | 4.29× | 0.03 | 0.03 | 0.23 | 6.71× |
| small | float64 | cpu | 0.33 | 0.33 | 1.49 | 4.43× | 0.03 | 0.03 | 0.22 | 7.14× |
| square | float32 | sklearn | 33.13 | 33.19 | 33.30 | 1.01× | 29.20 | 28.96 | 29.00 | 1.01× |
| square | float64 | sklearn | 55.96 | 56.64 | 56.16 | 0.99× | 49.07 | 49.35 | 49.39 | 1.00× |
| tall | float32 | cpu | 8.17 | 7.84 | 30.48 | 3.89× | 6.43 | 6.44 | 22.61 | 3.53× |
| tall | float64 | cpu | 8.50 | 8.60 | 55.12 | 6.31× | 6.68 | 6.54 | 39.95 | 6.10× |
| tall2048 | float32 | mlx | 24.92 | 25.00 | 77.39 | 2.99× | 16.26 | 12.49 | 62.54 | 5.02× |
| tall2048 | float64 | mlx | 35.37 | 36.41 | 176.81 | 4.86× | 23.22 | 18.82 | 153.90 | 8.20× |
| tall4096 | float32 | mlx | 46.40 | 43.21 | 268.52 | 6.22× | 29.00 | 29.97 | 254.01 | 8.54× |
| tall4096 | float64 | mlx | 71.35 | 71.26 | 654.95 | 9.23× | 56.65 | 54.55 | 578.01 | 10.43× |
| tall8192 | float32 | mlx | 155.72 | 161.51 | 1452.39 | 9.26× | 134.45 | 142.63 | 1488.44 | 10.68× |
| tall8192 | float64 | mlx | 226.93 | 229.54 | 4177.62 | 17.96× | 207.02 | 194.99 | 3989.78 | 20.32× |
| weighted | float32 | cpu | 2.69 | 2.70 | 8.34 | 3.09× | 1.56 | 1.56 | 5.27 | 3.63× |
| weighted | float64 | cpu | 2.69 | 2.79 | 14.47 | 5.15× | 1.46 | 1.41 | 9.23 | 6.74× |
| wide | float32 | sklearn | 4.73 | 4.79 | 4.74 | 1.00× | 3.00 | 3.02 | 3.03 | 1.01× |
| wide | float64 | sklearn | 7.53 | 7.54 | 7.61 | 1.01× | 5.29 | 5.27 | 5.31 | 1.00× |
| wide16384 | float32 | mlx | 43.26 | 42.33 | 266.92 | 6.13× | 27.74 | 26.68 | 237.94 | 8.97× |
| wide16384 | float64 | mlx | 67.20 | 65.55 | 595.34 | 8.92× | 50.90 | 50.44 | 527.91 | 10.56× |
| wide32768 | float32 | mlx | 142.58 | 144.72 | 1502.02 | 10.51× | 124.69 | 122.08 | 1371.29 | 11.35× |
| wide32768 | float64 | mlx | 217.27 | 214.23 | 4073.09 | 18.77× | 184.47 | 186.75 | 3897.80 | 21.18× |
| wide8192 | float32 | mlx | 21.46 | 20.90 | 46.43 | 2.23× | 12.31 | 13.05 | 39.17 | 3.09× |
| wide8192 | float64 | mlx | 26.09 | 24.83 | 101.57 | 4.14× | 15.95 | 13.08 | 86.15 | 6.83× |

## Reproduction

Build the candidate extension in place and set `PREVIOUS_SRC` to the extracted immediate baseline wheel. Set `RIDGE_FASHION_NPY` to the Fashion-MNIST image array in OpenML order and cache the California housing dataset locally before timing. The following commands use the benchmark harness in this checkout.

```bash
export PYTHONPATH="$PWD/src"
python setup.py build_ext --inplace
cases=(diabetes small mid tall large highdim wide tall2048 tall4096 tall8192 wide32768 wide8192 wide16384 square weighted correlated shared penalties penalties64 penalties-wide housing housing-rff fashion-inpainting)
bench=(python -m benchmarks.ridge_compare --previous-src "$PREVIOUS_SRC")
main=(--cases "${cases[@]}" --seed 967510 --rounds 5)
"${bench[@]}" "${main[@]}" --cold --output forward.json
"${bench[@]}" "${main[@]}" --cold --cold-order-from forward.json --reverse-order --output reverse.json
"${bench[@]}" "${main[@]}" --balanced-warm --output warm.json

for dtype in float32 float64; do
  if [[ $dtype == float32 ]]; then
    subset=(large fashion-inpainting tall4096 housing-rff wide16384)
  else
    subset=(wide8192 highdim large tall2048)
  fi
  repeat=(--rounds 3 --seed 970821 --dtypes "$dtype" --cases "${subset[@]}" --cold)
  "${bench[@]}" "${repeat[@]}" --output "repeat-$dtype-forward.json"
  "${bench[@]}" "${repeat[@]}" --cold-order-from "repeat-$dtype-forward.json" \
    --reverse-order --output "repeat-$dtype-reverse.json"
done
```

[Raw timings, backends, build hashes and validation](../benchmarks/results/ridge-native-gram-m4-max-2026-12-02.json.gz) · [Dataset definitions](ridge-performance.md#benchmark-protocol) · [Previous benchmark](ridge-metal-cold-performance.md)
