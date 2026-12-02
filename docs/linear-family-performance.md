# LinearRegression, Lasso and ElasticNet on Apple M4 Max

Public fits on Apple M4 Max with 128 GB, scikit-learn 1.9.1, SciPy 1.18.1, and MLX 0.32.4. The candidate is `8d1a4fbb35`. The previous LinearRegression implementation is `d3c7a3514b`.

| Estimator | Workloads | Geometric mean cold | Geometric mean warm | Cold ≥5× | Warm ≥5× |
|---|---:|---:|---:|---:|---:|
| LinearRegression | 5 | 9.26× | 10.76× | 5/5 | 5/5 |
| Lasso | 6 | 4.36× | 5.93× | 2/6 | 4/6 |
| ElasticNet | 6 | 4.44× | 5.88× | 2/6 | 4/6 |

The geometric-mean cold speedups including import and patch setup were 1.39× for LinearRegression, 0.92× for Lasso, 0.92× for ElasticNet.

## Fit timings

Times are in milliseconds. Speedups are paired medians. The last column compares the previous LinearRegression build or the current CPU configuration for Lasso and ElasticNet.

| Estimator | Workload | Shape | Dtype | Backend | Cold sklearn | Cold mlxlearn | Cold speedup | Warm sklearn | Warm mlxlearn | Warm speedup | Warm vs baseline |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| LinearRegression | tall | 65,536 × 256 | float64 | cpu | 256.98 | 15.07 | 17.18× | 249.33 | 13.61 | 18.02× | 1.35× |
| LinearRegression | large | 65,536 × 512 | float32 | cpu | 404.19 | 39.90 | 10.13× | 387.43 | 37.94 | 10.23× | 1.20× |
| LinearRegression | lattice | 32,768 × 1,024 | float32 | Metal | 531.46 | 93.32 | 5.64× | 521.42 | 82.70 | 6.42× | 1.35× |
| LinearRegression | lattice-double | 65,536 × 512 | float64 | Metal | 594.08 | 53.13 | 11.37× | 584.05 | 41.33 | 14.08× | 1.16× |
| LinearRegression | near-rank | 16,384 × 128 | float64 | cpu | 41.50 | 6.82 | 6.11× | 37.94 | 4.48 | 8.67× | 0.95× |
| Lasso | compact | 1,024 × 32 | float64 | sklearn | 1.35 | 1.41 | 0.96× | 0.25 | 0.29 | 0.90× | 1.28× |
| Lasso | sparse-signal | 65,536 × 512 | float32 | cpu | 81.96 | 7.47 | 10.79× | 72.70 | 5.10 | 14.24× | 1.01× |
| Lasso | correlated | 65,536 × 512 | float32 | Metal | 94.20 | 30.23 | 3.09× | 85.49 | 20.68 | 4.17× | 1.49× |
| Lasso | dense | 32,768 × 1,024 | float64 | Metal | 164.11 | 40.56 | 4.00× | 147.45 | 25.91 | 5.74× | 2.19× |
| Lasso | wide | 2,048 × 8,192 | float64 | cpu | 80.36 | 6.06 | 13.41× | 71.60 | 3.49 | 20.52× | 1.00× |
| Lasso | weighted | 32,768 × 256 | float32 | cpu | 21.26 | 5.08 | 4.04× | 16.08 | 2.33 | 6.92× | 1.01× |
| ElasticNet | compact | 1,024 × 32 | float64 | sklearn | 1.39 | 1.44 | 0.96× | 0.26 | 0.29 | 0.90× | 1.30× |
| ElasticNet | sparse-signal | 65,536 × 512 | float32 | cpu | 82.66 | 8.00 | 10.75× | 72.18 | 5.44 | 13.30× | 0.99× |
| ElasticNet | correlated | 65,536 × 512 | float32 | Metal | 97.91 | 29.77 | 3.19× | 86.54 | 20.12 | 4.32× | 1.47× |
| ElasticNet | dense | 32,768 × 1,024 | float64 | Metal | 165.54 | 40.35 | 4.08× | 149.82 | 27.44 | 5.62× | 2.15× |
| ElasticNet | wide | 2,048 × 8,192 | float64 | cpu | 82.46 | 6.22 | 13.45× | 71.92 | 3.41 | 20.97× | 1.01× |
| ElasticNet | weighted | 32,768 × 256 | float32 | cpu | 21.66 | 5.08 | 4.26× | 16.43 | 2.42 | 6.81× | 1.01× |

The nearly collinear case retained stock's rank. Its cold fit measured 6.11× versus stock and 0.88× versus the previous mlxlearn fit. The compact Lasso and ElasticNet cases used stock sklearn through the patch wrapper.

## Solver and validation

LinearRegression reuses Ridge's streaming host moments and original-data gradient. The precompiled Metal path checks the input lies on a bounded binary lattice. The scaled integer products and every partial sum then fit exactly in the binary32 significand. The host checks the singular-value bounds and the installed scikit-learn rank cutoff and refines the coefficients on the training data. Designs with small or ambiguous singular values use the existing rank-sensitive solver.

Lasso and ElasticNet use the same cyclic coordinate solver with different L1 and L2 penalties. The dense CPU path uses Ridge's original-precision tiled Gram product without materializing a centered design. Small supports can use a CPU working set that expands whenever features outside the active set violate the optimality conditions. Eligible dense single-target fits share Ridge's precompiled symmetric Gram and cross product. Each Metal solution must pass a dual-gap test on the original data at the returned coefficient dtype. Inaccurate Gram proposals can be corrected using that gradient or retried on the host.

- Full non-slow suite — 6160 passed, 9 skipped, 213 warnings in 123.95s (0:02:03).
- Python 3.10 parity — 364 passed, 12 skipped, 1310 warnings in 6.73s.
- Python 3.11 parity — 364 passed, 12 skipped, 7 warnings in 6.23s.
- Python 3.14 parity — 376 passed, 21 warnings in 5.30s.
- Installed wheel parity — 376 passed, 21 warnings in 6.48s.

## Benchmark method

The benchmark uses three data seeds. Each cold measurement is the first public fit in a fresh provider process with input arrays already loaded. Each seed runs in both provider orders. Six warm fits per provider use balanced timing positions and preceding providers. The fit timer includes device setup and host coefficients. It excludes process startup, imports, estimator construction and data generation. Import and patch timing are recorded with the raw data. Every panel checks the fitted objective and predictions against stock sklearn. LinearRegression also checks rank.

Build the candidate and its previous OLS baseline in place. Pass the path to the baseline package directory when running the benchmark.

```sh
python setup.py build_ext --inplace
PYTHONPATH="$PWD/src" python -m benchmarks.linear_family --previous-src "$PREVIOUS_SRC" \
  --seed 97680 --rounds 3 --output linear-family.json
```

[Raw paired timings and validation](../benchmarks/results/linear-family-m4-max-2026-12-02.json.gz)
