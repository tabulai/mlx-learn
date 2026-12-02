# Correlated float32 Lasso and ElasticNet first fits

Public patched fits on Apple M4 Max with 128 GB and stock scikit-learn 1.9.1. The candidate is `2d8b058d49` and the previous build is `6e21ede05c`.

For eligible tall, moderate-width float32 designs, the automatic route builds the Gram matrix in parallel with Accelerate. The panels read the original rows, so the solver can skip a centered copy of the matrix. The original-data cross product supplies the right-hand side. Direct coordinate sweeps propose a solution, then the original training data and the stored coefficient dtype determine the dual gap. A rejected proposal goes through the general solver. Wider dense float64 fits use the precompiled Metal proximal solver.

| Estimator | Case | Backend | Cold sklearn | Cold previous | Cold current | Cold speedup | Warm speedup | Repeat cold speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Lasso | correlated | cpu | 96.55 ms | 36.37 ms | 16.88 ms | 5.72× | 8.40× | 5.63× |
| Lasso | dense | Metal | 166.56 ms | 31.28 ms | 30.77 ms | 5.36× | 11.27× | 5.29× |
| ElasticNet | correlated | cpu | 98.35 ms | 36.00 ms | 15.79 ms | 6.32× | 8.44× | 5.62× |
| ElasticNet | dense | Metal | 169.31 ms | 32.20 ms | 31.63 ms | 5.25× | 10.98× | 5.45× |

Both correlated fits reached 5× on all eight paired cold seeds. Dense Lasso reached 5× on eight seeds and dense ElasticNet on seven.

## Forced Metal fits

Metal and Accelerate multiply disjoint row panels concurrently. The GPU reads a shorter prefix on its first submission. The host combines the partial products in float64 and verifies the fitted coefficients. The forced panel uses fresh processes and starts device initialization within the fit timer.

| Correlated float32 fit | Cold sklearn | Cold previous | Cold hybrid | Cold speedup | Warm speedup |
|---|---:|---:|---:|---:|---:|
| Lasso | 98.49 ms | 36.42 ms | 22.12 ms | 4.46× | 9.42× |
| ElasticNet | 99.02 ms | 36.83 ms | 22.49 ms | 4.46× | 9.47× |

## Full suite

| Estimator | Case | Shape | Dtype | Current backend | Previous cold | Current cold | Previous warm | Current warm |
|---|---|---|---|---|---:|---:|---:|---:|
| LinearRegression | tall | 65,536 × 256 | float64 | cpu | 17.49× | 17.03× | 18.11× | 18.19× |
| LinearRegression | large | 65,536 × 512 | float32 | cpu | 10.00× | 9.95× | 10.21× | 10.31× |
| LinearRegression | lattice | 32,768 × 1,024 | float32 | Metal | 5.11× | 5.07× | 6.64× | 6.59× |
| LinearRegression | lattice-double | 65,536 × 512 | float64 | Metal | 9.64× | 9.66× | 13.25× | 13.60× |
| LinearRegression | near-rank | 16,384 × 128 | float64 | cpu | 5.84× | 5.90× | 8.42× | 8.44× |
| Lasso | compact | 1,024 × 32 | float64 | sklearn | 0.99× | 0.98× | 0.90× | 0.88× |
| Lasso | sparse-signal | 65,536 × 512 | float32 | cpu | 11.43× | 11.52× | 14.83× | 15.68× |
| Lasso | correlated | 65,536 × 512 | float32 | cpu | 2.65× | 5.72× | 4.23× | 8.40× |
| Lasso | dense | 32,768 × 1,024 | float64 | Metal | 5.21× | 5.36× | 11.16× | 11.27× |
| Lasso | wide | 2,048 × 8,192 | float64 | cpu | 14.87× | 14.34× | 24.10× | 24.09× |
| Lasso | weighted | 32,768 × 256 | float32 | cpu | 4.46× | 4.43× | 6.56× | 6.57× |
| ElasticNet | compact | 1,024 × 32 | float64 | sklearn | 1.00× | 0.95× | 0.88× | 0.87× |
| ElasticNet | sparse-signal | 65,536 × 512 | float32 | cpu | 11.46× | 11.44× | 15.65× | 15.74× |
| ElasticNet | correlated | 65,536 × 512 | float32 | cpu | 2.78× | 6.32× | 4.34× | 8.44× |
| ElasticNet | dense | 32,768 × 1,024 | float64 | Metal | 5.23× | 5.25× | 11.08× | 10.98× |
| ElasticNet | wide | 2,048 × 8,192 | float64 | cpu | 12.27× | 12.09× | 17.47× | 17.12× |
| ElasticNet | weighted | 32,768 × 256 | float32 | cpu | 4.18× | 4.16× | 5.98× | 6.02× |

## Setup and first fit

Setup measures the estimator's import and patch after Python and NumPy load. The last column compares the sum of setup and first fit with stock scikit-learn.

| Estimator | Case | Stock setup | Current setup | Setup plus fit speedup |
|---|---|---:|---:|---:|
| Lasso | correlated | 384.33 ms | 421.08 ms | 1.09× |
| Lasso | dense | 382.00 ms | 419.53 ms | 1.21× |
| ElasticNet | correlated | 386.41 ms | 420.52 ms | 1.11× |
| ElasticNet | dense | 378.99 ms | 425.32 ms | 1.21× |

## Verification

- Coordinate-descent parity — 26 passed in 1.76s.
- Full non-slow test suite — 6172 passed, 9 skipped, 213 warnings in 128.79s (0:02:08).
- Python 3.10 parity — 376 passed, 12 skipped, 1342 warnings in 8.05s.
- Python 3.11 parity — 376 passed, 12 skipped, 7 warnings in 8.45s.
- Python 3.14 parity — 388 passed, 21 warnings in 7.14s.
- Installed wheel parity — 388 passed, 21 warnings in 8.35s.

Six fresh fits covered the automatic CPU path, the physical hybrid path and the dense Metal path. The largest relative coefficient difference from a tighter float64 stock fit was 7e-06. The largest absolute difference between the reported and independently computed dual gaps was 2.3e-11. All 46 pipelines in the installed wheel loaded with Metal configured to reject binary archive misses.

## Benchmark protocol

The correlated dataset uses 65,536 rows and 512 float32 columns with shared factors within feature groups. The dense control uses 32,768 rows and 1,024 float64 columns. Each main seed runs the three providers in fresh processes twice with reversed order. The cold ratio divides the sum of both stock times by the sum of both current times. After a discarded warm fit the harness alternates all three providers in balanced orders, with six measured warm fits per provider and seed. Results report medians of paired ratios. The fit timer includes first-use device and pipeline initialization, with data generation and scoring outside it. Every row checks prediction and objective parity, and LinearRegression also checks rank.

Build each revision separately and run from the current checkout.

```sh
export PYTHONPATH="$PWD/src"
python -m benchmarks.linear_family --previous-src "$PREVIOUS_SRC" --previous-penalized-src "$PREVIOUS_SRC" \
  --seed 993600 --rounds 5 --output main.json
python -m benchmarks.linear_family --previous-penalized-src "$PREVIOUS_SRC" --cases correlated dense \
  --seed 993900 --rounds 3 --output repeat.json
python -m benchmarks.linear_family --previous-penalized-src "$PREVIOUS_SRC" --cases correlated \
  --force-current-metal --seed 994200 --rounds 5 --output hybrid.json
```

[Raw paired timings and verification](../benchmarks/results/linear-family-correlated-m4-max-2026-12-02.json.gz) · [Previous cold and warm results](linear-family-cold-performance.md)
