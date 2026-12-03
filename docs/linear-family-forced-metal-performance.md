# Cold and warm Lasso and ElasticNet with Metal requested

Public patched fits on Apple M4 Max with 128 GB and stock scikit-learn 1.9.1. The candidate is `cafafe1bdb` and the previous build is `c67be2ba70`.

The cold path overlaps native device startup with the Accelerate Gram calculation. On the first fit, Metal computes compensated original-data residual statistics for 4,096 rows while the CPU checks the remaining rows. The combined dual gap determines whether to accept the rounded coefficients. Warm fits split the Gram product between the CPU and Metal. The linked native extension loads during estimator setup. Device opening, pipeline creation and all selected calculations occur inside the fit timer.

## Correlated float32 with Metal requested

Both panels use the 65,536 × 512 correlated design. The previous build uses its forced CPU and Metal Gram path in both panels.

| Estimator | Current request | Cold sklearn | Cold previous | Cold current | Cold speedup | Warm speedup | Seeds at 5× cold |
|---|---|---:|---:|---:|---:|---:|---:|
| Lasso | Forced backend | 95.10 ms | 21.92 ms | 17.53 ms | 5.34× | 9.10× | 5 of 5 |
| Lasso | `device='gpu'` | 94.00 ms | 21.88 ms | 17.84 ms | 5.39× | 9.10× | 5 of 5 |
| ElasticNet | Forced backend | 94.50 ms | 21.89 ms | 17.64 ms | 5.37× | 9.18× | 5 of 5 |
| ElasticNet | `device='gpu'` | 96.67 ms | 21.96 ms | 17.86 ms | 5.27× | 9.28× | 5 of 5 |

## Automatic backend controls

| Estimator | Case | Backend | Cold previous | Cold current | Previous cold speedup | Current cold speedup | Previous warm speedup | Current warm speedup | Repeat cold speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Lasso | correlated | CPU | 15.49 ms | 16.84 ms | 6.23× | 5.89× | 8.31× | 8.37× | 5.88× |
| Lasso | dense | Metal | 32.75 ms | 29.84 ms | 5.07× | 5.54× | 10.79× | 10.93× | 5.59× |
| ElasticNet | correlated | CPU | 16.39 ms | 16.25 ms | 5.98× | 6.14× | 8.34× | 8.38× | 5.95× |
| ElasticNet | dense | Metal | 32.03 ms | 29.50 ms | 5.35× | 5.80× | 11.11× | 12.30× | 5.77× |

## Full automatic panel

| Estimator | Case | Shape | Dtype | Backend | Previous cold | Current cold | Previous warm | Current warm |
|---|---|---|---|---|---:|---:|---:|---:|
| LinearRegression | tall | 65,536 × 256 | float64 | CPU | 16.99× | 17.10× | 18.15× | 17.97× |
| LinearRegression | large | 65,536 × 512 | float32 | CPU | 9.94× | 10.01× | 10.13× | 10.15× |
| LinearRegression | lattice | 32,768 × 1,024 | float32 | Metal | 5.41× | 5.35× | 6.37× | 6.32× |
| LinearRegression | lattice-double | 65,536 × 512 | float64 | Metal | 9.54× | 9.57× | 13.40× | 13.24× |
| LinearRegression | near-rank | 16,384 × 128 | float64 | CPU | 5.82× | 5.92× | 8.49× | 8.57× |
| Lasso | compact | 1,024 × 32 | float64 | sklearn | 1.03× | 0.98× | 0.89× | 0.91× |
| Lasso | sparse-signal | 65,536 × 512 | float32 | CPU | 11.29× | 11.69× | 15.94× | 15.89× |
| Lasso | correlated | 65,536 × 512 | float32 | CPU | 6.23× | 5.89× | 8.31× | 8.37× |
| Lasso | dense | 32,768 × 1,024 | float64 | Metal | 5.07× | 5.54× | 10.79× | 10.93× |
| Lasso | wide | 2,048 × 8,192 | float64 | CPU | 12.67× | 12.35× | 18.78× | 18.68× |
| Lasso | weighted | 32,768 × 256 | float32 | CPU | 3.98× | 4.05× | 6.79× | 6.98× |
| ElasticNet | compact | 1,024 × 32 | float64 | sklearn | 0.96× | 0.96× | 0.89× | 0.86× |
| ElasticNet | sparse-signal | 65,536 × 512 | float32 | CPU | 11.30× | 10.98× | 15.06× | 15.15× |
| ElasticNet | correlated | 65,536 × 512 | float32 | CPU | 5.98× | 6.14× | 8.34× | 8.38× |
| ElasticNet | dense | 32,768 × 1,024 | float64 | Metal | 5.35× | 5.80× | 11.11× | 12.30× |
| ElasticNet | wide | 2,048 × 8,192 | float64 | CPU | 11.88× | 11.69× | 17.43× | 16.91× |
| ElasticNet | weighted | 32,768 × 256 | float32 | CPU | 4.26× | 4.37× | 6.84× | 6.71× |

## Setup plus first fit

Setup starts after Python and NumPy load. The final two columns compare setup plus first fit with stock.

| Estimator | Request | Stock setup | Previous setup | Current setup | Previous total speedup | Current total speedup |
|---|---|---:|---:|---:|---:|---:|
| Lasso | Forced correlated | 368.04 ms | 408.71 ms | 407.71 ms | 1.09× | 1.10× |
| Lasso | Explicit GPU | 377.52 ms | 414.88 ms | 416.39 ms | 1.08× | 1.09× |
| Lasso | Automatic correlated | 378.61 ms | 420.49 ms | 417.49 ms | 1.08× | 1.08× |
| Lasso | Automatic dense | 386.31 ms | 423.58 ms | 422.43 ms | 1.21× | 1.22× |
| ElasticNet | Forced correlated | 367.91 ms | 410.05 ms | 406.04 ms | 1.06× | 1.09× |
| ElasticNet | Explicit GPU | 375.99 ms | 414.63 ms | 417.12 ms | 1.09× | 1.08× |
| ElasticNet | Automatic correlated | 377.79 ms | 419.29 ms | 425.75 ms | 1.10× | 1.09× |
| ElasticNet | Automatic dense | 380.83 ms | 421.64 ms | 420.71 ms | 1.22× | 1.22× |

## Verification

- Focused coordinate and Metal parity — 47 passed in 4.17s.
- Full non-slow test suite — 6175 passed, 9 skipped, 213 warnings in 130.50s (0:02:10).
- Python 3.10 parity — 379 passed, 12 skipped, 1342 warnings in 10.11s.
- Python 3.11 parity — 379 passed, 12 skipped, 7 warnings in 10.28s.
- Python 3.14 parity — 391 passed, 21 warnings in 9.15s.
- Installed arm64 wheel parity — 391 passed, 21 warnings in 10.39s.

Eight fresh-process checks covered automatic CPU, cold and warm explicit Metal, and dense Metal. The largest relative coefficient difference from a tighter float64 stock fit was 7.5e-06. The largest absolute difference from independent float64 dual gaps was 2.8e-11. All 47 pipelines in the installed wheel loaded with Metal configured to reject binary archive misses.

## Benchmark protocol

Each seed ran three providers in fresh processes twice with reversed order. The cold ratio divides the sum of both stock fit times by the sum of both current fit times. Warm runs use six measured fits per provider and seed with balanced positions and preceding providers. Tables report medians of paired ratios. Dataset generation and scoring fall outside the fit timer. Each row checks prediction and objective parity, and LinearRegression also checks rank.

Build each revision separately and run from the current checkout.

```sh
export PYTHONPATH="$PWD/src"
python -m benchmarks.linear_family --previous-penalized-src "$PREVIOUS_SRC" --cases correlated \
  --force-current-metal --force-previous-metal --seed 993310 --rounds 5 --output forced.json
python -m benchmarks.linear_family --previous-penalized-src "$PREVIOUS_SRC" --cases correlated \
  --current-gpu --force-previous-metal --seed 995117 --rounds 5 --output explicit.json
python -m benchmarks.linear_family --previous-src "$PREVIOUS_SRC" --previous-penalized-src "$PREVIOUS_SRC" \
  --seed 995500 --rounds 5 --output main.json
python -m benchmarks.linear_family --previous-penalized-src "$PREVIOUS_SRC" --cases correlated dense \
  --seed 995900 --rounds 3 --output repeat.json
```

[Raw timings and verification](../benchmarks/results/linear-family-forced-metal-m4-max-2026-12-03.json.gz) · [Previous correlated and dense results](linear-family-correlated-performance.md)
