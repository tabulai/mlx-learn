# Regression trees after PR #57 on Apple M4 Max

The rebased [PR #56](https://github.com/tabulai/mlx-learn/pull/56) keeps [#57](https://github.com/tabulai/mlx-learn/pull/57)'s dense exact-mode training improvements. On 20,000 rows and 16 features, warm prediction on 10,000 queries was **2.42× faster for Decision Tree** and **2.35× faster for Extra Tree** than on merged main. In fast mode, fit time fell by **7.1% for Random Forest** and **9.7% for Extra Trees**. The timing differences for exact forest fits were smaller and the interquartile ranges overlapped.

The benchmark compares main [`59de33b`](https://github.com/tabulai/mlx-learn/commit/59de33b1bf270f61a0e3e2fe77d77e1ec7d17154) with the combined implementation [`3984021`](https://github.com/tabulai/mlx-learn/commit/3984021eb97d4a341129431cda49a374a14a0ab6). The first workload also includes the earlier PR #56 [`ce64b69`](https://github.com/tabulai/mlx-learn/commit/ce64b69819ca2922e710c64cf08bfb68b33ff3b9). All timings below are fresh, interleaved medians in milliseconds. A negative time change means a shorter fit. Speed ratios above 1× favor the rebased code.

## 20,000 × 16 synthetic regression

The training data come from `make_regression` with seed 42, 10 informative features and zero noise. The feature matrix is float32 and the target is float64. An independent normal sample of 10,000 rows uses seed 43 and the same generating coefficients. Each ensemble has 100 trees with `n_jobs=-1` in both libraries.

### Default exact fit

| Estimator | sklearn | Earlier #56 | Main (#57) | Rebased #56 | Time vs main | Speed vs sklearn |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DecisionTreeRegressor | 166.57 | 18.95 | 8.216 | **7.875** | -4.1% | 21.15× |
| ExtraTreeRegressor | 37.31 | 19.47 | 6.911 | **6.645** | -3.9% | 5.61× |
| RandomForestRegressor | 1170.82 | 126.41 | 82.88 | **80.05** | -3.4% | 14.63× |
| ExtraTreesRegressor | 650.73 | 198.83 | 119.67 | **120.50** | +0.7% | 5.40× |

### Fast fit

| Estimator | sklearn | Earlier #56 | Main (#57) | Rebased #56 | Time vs main | Speed vs sklearn |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DecisionTreeRegressor | 166.57 | 5.302 | 5.402 | **5.364** | -0.7% | 31.05× |
| ExtraTreeRegressor | 37.31 | 2.223 | 2.398 | **2.217** | -7.6% | 16.83× |
| RandomForestRegressor | 1170.82 | 78.08 | 86.35 | **80.21** | -7.1% | 14.60× |
| ExtraTreesRegressor | 650.73 | 38.22 | 42.63 | **38.50** | -9.7% | 16.90× |

The mode names describe the numerical contract. On this workload, exact and fast Random Forest took almost the same time after the rebase. Fast Extra Trees trained in roughly one third of its exact-mode time.

### Fit variability

Each interval shows the 25th to 75th percentile over seven timed rounds, with linear interpolation. Changes of a few percent can reflect ordinary timing variation, especially in the all-core runs.

| Estimator | Main exact | Rebased exact | Main fast | Rebased fast |
| :--- | ---: | ---: | ---: | ---: |
| Decision Tree | 8.059–8.440 | 7.688–8.197 | 5.380–5.550 | 5.297–5.598 |
| Extra Tree | 6.773–6.998 | 6.542–6.704 | 2.273–2.620 | 2.166–2.476 |
| Random Forest | 79.19–84.93 | 78.43–81.99 | 83.90–88.66 | 76.39–80.87 |
| Extra Trees | 117.57–120.73 | 118.88–121.47 | 41.03–43.00 | 37.92–38.62 |

### Prediction after exact fit

The first call includes any lazy traversal setup. Warm prediction is the next call with the same query rows.

| Estimator | Main first | Rebased first | sklearn warm | Main warm | Rebased warm | Warm vs main |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.958 | 0.182 | 1.330 | 0.352 | 0.145 | 2.42× |
| Extra Tree | 1.089 | 0.189 | 1.322 | 0.386 | 0.164 | 2.35× |
| Random Forest | 8.350 | 7.793 | 26.53 | 4.343 | 4.200 | 1.03× |
| Extra Trees | 10.90 | 10.84 | 25.45 | 7.278 | 5.494 | 1.32× |

### Prediction after fast fit

| Estimator | Main first | Rebased first | sklearn warm | Main warm | Rebased warm | Warm vs main |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.979 | 0.171 | 1.330 | 0.377 | 0.148 | 2.55× |
| Extra Tree | 1.103 | 0.197 | 1.322 | 0.415 | 0.180 | 2.31× |
| Random Forest | 8.102 | 8.137 | 26.53 | 4.893 | 4.429 | 1.10× |
| Extra Trees | 11.21 | 13.31 | 25.45 | 7.658 | 5.994 | 1.28× |

### Held-out R²

The exact models matched sklearn. Fast mode permits different split choices and its scores here match main. The single Extra Tree has the largest R² difference between modes on this seed.

| Estimator | Exact R² | Fast R² | Fast minus exact |
| :--- | ---: | ---: | ---: |
| Decision Tree | 0.65332 | 0.65179 | -0.00153 |
| Extra Tree | 0.62779 | 0.61529 | -0.01251 |
| Random Forest | 0.89481 | 0.89429 | -0.00052 |
| Extra Trees | 0.91696 | 0.91710 | +0.00015 |

## Nine additional workloads

The [forest fixtures](../benchmarks/forest_regression.py) use 100 trees per ensemble, one warm-up and five measured rounds per configuration. The first four speed columns compare the rebased build with main. Each entry is the geometric mean of the nine ratios of per-workload medians. The final two columns use sklearn as the reference.

| Estimator | Exact fit | Fast fit | Exact warm | Fast warm | Exact fit vs sklearn | Fast fit vs sklearn |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 1.03× | 1.00× | 2.28× | 2.33× | 6.81× | 27.19× |
| Extra Tree | 1.01× | 1.03× | 2.38× | 2.36× | 3.38× | 14.36× |
| Random Forest | 0.94× | 1.05× | 0.93× | 0.95× | 7.93× | 17.64× |
| Extra Trees | 0.95× | 1.09× | 0.98× | 1.00× | 4.29× | 15.98× |

On 64-feature data, fast fit time fell by 11.4% for Random Forest and 19.8% for Extra Trees. Across all nine workloads, exact fit times increased by 6.3% for Random Forest and 5.4% for Extra Trees on a geometric-mean basis. Warm Random Forest prediction also took 7.2% longer in exact mode and 5.5% longer in fast mode.

I repeated all 13 fits that initially took at least 5% longer. In ten alternating rounds, the depth-8 Random Forest difference narrowed from +42.0% to +1.2%. **Exact Random Forest on integer targets remained 6.4% slower** (121.44 → 129.26 ms). Exact Extra Trees on wide data measured 5.3% slower by the ratio of medians, but 0.7% faster by the median of the within-round changes. Those were the only two repeat comparisons with a slowdown of at least 5% by the ratio of medians.

### Fit times in exact mode

Each cell shows main → rebased in ms.

| Workload | Decision Tree | Extra Tree | Random Forest | Extra Trees |
| :--- | ---: | ---: | ---: | ---: |
| continuous | 9.554 → 9.362 | 5.794 → 5.869 | 99.59 → 96.16 | 116.61 → 117.06 |
| continuous-wide | 28.90 → 25.66 | 21.98 → 21.13 | 297.78 → 298.17 | 700.04 → 742.89 |
| integer-target | 15.98 → 16.15 | 13.56 → 13.38 | 102.12 → 108.30 | 145.85 → 150.29 |
| missing | 54.88 → 54.93 | 20.21 → 21.07 | 339.22 → 368.33 | 225.29 → 235.49 |
| multi-output | 24.20 → 23.10 | 21.26 → 21.86 | 169.59 → 164.32 | 250.79 → 280.48 |
| diabetes | 0.659 → 0.660 | 0.483 → 0.472 | 2.230 → 2.253 | 2.082 → 2.010 |
| depth-8 | 69.60 → 63.95 | 15.56 → 15.25 | 451.32 → 640.67 | 175.33 → 189.65 |
| quantized | 194.23 → 196.21 | 38.63 → 36.06 | 1617.00 → 1737.34 | 378.44 → 441.90 |
| sparse | 301.72 → 300.84 | 296.51 → 293.47 | 2103.14 → 2191.83 | 3232.07 → 3308.38 |

### Fit times in fast mode

| Workload | Decision Tree | Extra Tree | Random Forest | Extra Trees |
| :--- | ---: | ---: | ---: | ---: |
| continuous | 5.609 → 5.705 | 2.495 → 2.082 | 94.72 → 85.26 | 42.02 → 35.75 |
| continuous-wide | 12.13 → 11.37 | 3.814 → 3.621 | 305.57 → 270.76 | 82.90 → 66.45 |
| integer-target | 5.256 → 5.239 | 2.451 → 2.283 | 91.35 → 82.01 | 44.53 → 39.96 |
| missing | 6.740 → 6.482 | 2.361 → 2.510 | 132.40 → 126.72 | 52.29 → 47.50 |
| multi-output | 6.475 → 6.632 | 2.563 → 2.388 | 120.90 → 129.28 | 66.15 → 58.12 |
| diabetes | 0.626 → 0.670 | 0.524 → 0.497 | 2.093 → 2.202 | 1.932 → 2.009 |
| depth-8 | 13.04 → 12.79 | 4.395 → 4.650 | 249.75 → 244.77 | 67.53 → 68.46 |
| quantized | 10.98 → 10.81 | 9.389 → 9.643 | 155.64 → 153.48 | 127.81 → 123.04 |
| sparse | 35.36 → 35.00 | 56.07 → 55.48 | 335.79 → 300.79 | 857.43 → 781.30 |

### Warm prediction in exact mode

| Workload | Decision Tree | Extra Tree | Random Forest | Extra Trees |
| :--- | ---: | ---: | ---: | ---: |
| continuous | 0.384 → 0.167 | 0.376 → 0.166 | 4.320 → 4.482 | 5.916 → 5.199 |
| continuous-wide | 0.457 → 0.182 | 0.437 → 0.171 | 5.296 → 5.071 | 5.953 → 7.001 |
| integer-target | 0.372 → 0.168 | 0.369 → 0.151 | 4.401 → 5.538 | 6.799 → 7.348 |
| missing | 0.491 → 0.234 | 0.363 → 0.226 | 5.419 → 5.804 | 6.633 → 7.361 |
| multi-output | 0.441 → 0.211 | 0.411 → 0.208 | 6.982 → 8.134 | 9.842 → 10.92 |
| diabetes | 0.042 → 0.008 | 0.040 → 0.007 | 0.189 → 0.176 | 0.235 → 0.220 |
| depth-8 | 0.210 → 0.117 | 0.207 → 0.075 | 1.321 → 1.448 | 1.369 → 1.283 |
| quantized | 0.277 → 0.083 | 0.283 → 0.080 | 2.417 → 2.712 | 2.940 → 3.101 |
| sparse | 1.019 → 1.061 | 1.012 → 1.003 | 8.118 → 8.506 | 10.60 → 10.03 |

### Warm prediction in fast mode

| Workload | Decision Tree | Extra Tree | Random Forest | Extra Trees |
| :--- | ---: | ---: | ---: | ---: |
| continuous | 0.396 → 0.168 | 0.351 → 0.159 | 5.261 → 4.333 | 6.893 → 6.048 |
| continuous-wide | 0.455 → 0.182 | 0.427 → 0.161 | 4.852 → 5.267 | 6.148 → 6.661 |
| integer-target | 0.394 → 0.164 | 0.367 → 0.156 | 4.600 → 6.604 | 6.097 → 5.457 |
| missing | 0.405 → 0.251 | 0.365 → 0.235 | 5.496 → 6.791 | 7.656 → 8.405 |
| multi-output | 0.429 → 0.217 | 0.429 → 0.204 | 7.448 → 6.044 | 8.708 → 7.191 |
| diabetes | 0.043 → 0.008 | 0.043 → 0.008 | 0.179 → 0.181 | 0.216 → 0.218 |
| depth-8 | 0.213 → 0.076 | 0.208 → 0.072 | 1.371 → 1.442 | 1.250 → 1.374 |
| quantized | 0.278 → 0.085 | 0.270 → 0.085 | 2.312 → 2.994 | 2.636 → 2.733 |
| sparse | 1.011 → 1.049 | 1.008 → 1.028 | 9.964 → 9.149 | 11.89 → 12.91 |

### Repeating the slower fits

For every fit that took at least 5% longer in the nine-workload comparison, I repeated just that estimator, workload and mode with main and the rebased build. The original rotation balances timing positions, but a given configuration often follows the same predecessor. The two-build run removes that difference.

To reproduce, use the same benchmark workers and dataset parameters. Warm up the rebased build first and main second. Time main first on odd rounds and the rebased build first on even rounds. Each turn fits a fresh model and predicts twice. Record the median fit over ten rounds. On round ten the model and prediction hashes matched the first run.

These [paired samples](../benchmarks/results/tree-regression-paired-m4-max-2026-12-16.json) are a check on timing variation. The summary above uses all original measurements. The first and repeat changes compare medians across five and ten rounds respectively. The final column takes the median of the ten within-round percentage changes. These can differ when both builds speed up or slow down over the run.

| Workload | Estimator | Mode | First change | Main ms | Rebased ms | Repeat change | Paired change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| continuous-wide | Extra Trees | exact | +6.1% | 710.85 | 748.38 | +5.3% | -0.7% |
| integer-target | Random Forest | exact | +6.1% | 121.44 | 129.26 | +6.4% | +6.4% |
| missing | Extra Tree | fast | +6.3% | 2.600 | 2.466 | -5.2% | -5.0% |
| missing | Random Forest | exact | +8.6% | 367.74 | 376.87 | +2.5% | +1.7% |
| multi-output | Random Forest | fast | +6.9% | 128.52 | 126.02 | -1.9% | +0.1% |
| multi-output | Extra Trees | exact | +11.8% | 242.05 | 250.17 | +3.4% | +3.0% |
| diabetes | Decision Tree | fast | +7.0% | 0.656 | 0.639 | -2.6% | -1.2% |
| diabetes | Random Forest | fast | +5.2% | 2.065 | 2.114 | +2.4% | +2.8% |
| depth-8 | Extra Tree | fast | +5.8% | 4.430 | 4.516 | +1.9% | -1.3% |
| depth-8 | Random Forest | exact | +42.0% | 610.60 | 618.16 | +1.2% | +1.8% |
| depth-8 | Extra Trees | exact | +8.2% | 183.44 | 182.59 | -0.5% | -0.5% |
| quantized | Random Forest | exact | +7.4% | 1579.94 | 1598.25 | +1.2% | +0.7% |
| quantized | Extra Trees | exact | +16.8% | 420.86 | 391.55 | -7.0% | -7.3% |

## Method and correctness

- Apple M4 Max with 16 CPU cores and 128 GiB RAM, macOS 26.6.2, Python 3.14.2, NumPy 2.5.4 and scikit-learn 1.9.1. CPU forest extensions used the same optimized arm64 flags, including `-O3 -fno-fast-math -ffp-contract=off -mcpu=apple-m1`.
- The single-tree measurements fit the internal forest member classes directly. They can use multiple cores. sklearn's standalone trees train serially. Public exports are unchanged.
- A separate interpreter loaded each build. Only one worker ran at a time. Each round rotated the order of configurations, with one warm-up per configuration. The first workload used seven measured rounds and each remaining workload used five. Construction, data generation, scoring and model comparisons were outside the timers.
- On the last measured round, all 40 exact estimator and workload pairs matched sklearn for tree state and ordered predictions. All 40 fast pairs matched main in fast mode. The tree hashes include children, feature IDs, thresholds, impurities, sample counts, weighted counts, values and internal missing-value routes, with integer widths normalized.
- On that last round, sklearn's two timed parallel forest predictions were checked against its serial sum with relative and absolute tolerances of `1e-12`. The prediction hashes compare sklearn's serial sum with the first timed exact mlx-learn prediction. The forest query algorithm itself is unchanged. Its timings include scheduling noise.
- [Regression tests](../tests/parity/test_regression_tree.py) cover near-constant columns, an upper-endpoint draw that rounds a random threshold above the maximum, overflow in sums of squares and split scoring with four or more outputs. The [fast-mode tests](../tests/parity/test_forest_regressors_order_free.py) also cover excluded rows, leaf constraints and missing-value routes.

## Reproduce

Build each revision's native extensions in its own checkout using the same Python environment and `python setup.py build_ext --inplace`. Run the following from the combined checkout with paths to the other two built source trees.

```sh
python -m benchmarks.tree_regression --baseline-src ../main/src --prior-src ../prior/src \
    --repeats 7 --trees 100 --output headline.json
python -m benchmarks.tree_regression --baseline-src ../main/src --repeats 5 --trees 100 \
    --cases continuous continuous-wide integer-target missing multi-output diabetes depth-8 quantized sparse \
    --output matrix.json
```

The [headline samples](../benchmarks/results/tree-regression-headline-m4-max-2026-12-16.json) and [nine-workload samples](../benchmarks/results/tree-regression-matrix-m4-max-2026-12-16.json) include all timed rounds, model hashes, solver names, workload parameters and R² values. The [benchmark](../benchmarks/tree_regression.py) exits with a failure if either combined mode differs from its reference.
