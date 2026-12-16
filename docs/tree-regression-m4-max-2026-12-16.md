# Regression trees on Apple M4 Max after PR #57

Against main over nine workloads, exact fit time fell **4.9% for Random Forest** and **12.1% for Extra Trees**. Against the previous PR revision it fell **5.0%** and **10.9%**, respectively. Fast fit time fell **5.2%** and **10.6%** versus main. All 40 exact results matched sklearn’s tree and ordered prediction hashes.

The comparison uses main [`59de33b`](https://github.com/tabulai/mlx-learn/commit/59de33b1bf270f61a0e3e2fe77d77e1ec7d17154) (including [#57](https://github.com/tabulai/mlx-learn/pull/57)), the previous revision of [#56](https://github.com/tabulai/mlx-learn/pull/56) at [`ce89fe4`](https://github.com/tabulai/mlx-learn/commit/ce89fe491b83e0a516b8a8749eeb5b56c3a38520) and the revised native code at [`4097612`](https://github.com/tabulai/mlx-learn/commit/40976125eb5aa2f6d4713a1bbced7cb7b32f641f). All versions ran on the same Apple M4 Max with 16 CPU cores and 128 GiB RAM, macOS 26.6.2, Python 3.14.2, NumPy 2.5.4 and scikit-learn 1.9.1.

The benchmark uses seed 42, 100 trees per forest and `n_jobs=-1` in both libraries. For single trees the benchmark fits mlx-learn’s internal forest member classes, which can use multiple cores. sklearn trains standalone trees serially. Times are medians in milliseconds. A negative change means less time.

## Selected exact forest fits (ms)

| Workload | Forest | Main | Prior PR | Revised | vs main | vs prior PR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| integer-target | Random Forest | 102.65 | 104.97 | 88.35 | -13.9% | -15.8% |
| integer-target | Extra Trees | 130.97 | 131.60 | 110.84 | -15.4% | -15.8% |
| continuous-wide | Extra Trees | 845.24 | 807.15 | 484.77 | -42.6% | -39.9% |
| missing | Random Forest | 402.74 | 408.26 | 358.28 | -11.0% | -12.2% |
| multi-output | Extra Trees | 254.88 | 259.37 | 226.26 | -11.2% | -12.8% |
| depth-8 | Random Forest | 647.60 | 640.68 | 644.38 | -0.5% | +0.6% |
| quantized | Extra Trees | 433.49 | 399.20 | 392.16 | -9.5% | -1.8% |

Exact fit time improved in 18 of the 20 forest comparisons with main, including the separate synthetic case. The two longer medians were Random Forest on continuous (+1.5%) and quantized (+0.1%) data. Comparing the same measurements within rounds gave −0.1% and −1.5%. The largest reduction was **42.6%** for Extra Trees on 64 continuous features.

Warm exact predictions over the nine workloads were **2.24×** as fast for Decision Tree and **2.34×** for Extra Tree. Forest predictions varied more. Warm fast-mode Extra Trees took 4.4% longer than main and 0.1% longer than the prior PR. The forest prediction algorithm is unchanged.

The eight-round comparison with main also favored the revised code. Across the same nine workloads, exact fit time fell 1.9% for Random Forest and 9.9% for Extra Trees. The repeat showed a 2.5% slowdown for exact quantized Random Forest. In 48 paired rounds on diabetes, exact fits took 1.1% longer for Random Forest and 5.8% longer for Extra Trees. Both median times were within 0.1 ms of main. Against the prior PR, the direct repeat for quantized Extra Trees showed a 1.2% reduction in exact fit time.

Single-tree fit times varied across runs. The synthetic fast Decision Tree fit took 11.2% longer in the first comparison. In 48 paired rounds of just the standalone trees, fast fit time changed by −2.3% for Decision Tree and +2.2% for Extra Tree.

## Nine-workload summary

The table gives geometric means of per-workload ratios of median times. The synthetic case is separate. Speed ratios above 1× favor this revision. Warm prediction measures the second call on the same query rows.

| Estimator | Exact fit vs main | vs prior PR | Fast fit vs main | vs prior PR | Exact warm vs main | Fast warm vs main |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 1.04× | 1.01× | 1.02× | 1.00× | 2.24× | 2.44× |
| Extra Tree | 1.04× | 1.03× | 1.02× | 0.99× | 2.34× | 2.19× |
| Random Forest | 1.05× | 1.05× | 1.06× | 1.02× | 1.03× | 1.03× |
| Extra Trees | 1.14× | 1.12× | 1.12× | 1.04× | 1.01× | 0.96× |

### Exact training

For each workload, the first two percentages compare median fit times over six rounds. The paired column takes the median of the six within-round percentage changes against main. A large gap between the two estimates indicates sensitivity to timing variation.

| Workload | Forest | Main | Prior PR | Revised | vs main | vs prior PR | Paired vs main |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| integer-target | Random Forest | 102.65 | 104.97 | 88.35 | -13.9% | -15.8% | -13.5% |
| integer-target | Extra Trees | 130.97 | 131.60 | 110.84 | -15.4% | -15.8% | -15.7% |
| continuous-wide | Random Forest | 297.64 | 306.51 | 288.57 | -3.0% | -5.9% | -2.3% |
| continuous-wide | Extra Trees | 845.24 | 807.15 | 484.77 | -42.6% | -39.9% | -43.2% |
| missing | Random Forest | 402.74 | 408.26 | 358.28 | -11.0% | -12.2% | -11.9% |
| missing | Extra Trees | 237.04 | 240.89 | 226.49 | -4.4% | -6.0% | -5.2% |
| multi-output | Random Forest | 170.53 | 171.37 | 163.52 | -4.1% | -4.6% | -3.2% |
| multi-output | Extra Trees | 254.88 | 259.37 | 226.26 | -11.2% | -12.8% | -12.3% |
| continuous | Random Forest | 106.16 | 110.37 | 107.78 | +1.5% | -2.3% | -0.1% |
| continuous | Extra Trees | 125.16 | 127.90 | 117.64 | -6.0% | -8.0% | -1.5% |
| diabetes | Random Forest | 2.539 | 2.289 | 2.265 | -10.8% | -1.0% | -12.6% |
| diabetes | Extra Trees | 2.212 | 2.084 | 2.043 | -7.6% | -2.0% | -10.7% |
| depth-8 | Random Forest | 647.60 | 640.68 | 644.38 | -0.5% | +0.6% | +0.9% |
| depth-8 | Extra Trees | 177.42 | 178.52 | 175.13 | -1.3% | -1.9% | -2.2% |
| quantized | Random Forest | 1612.69 | 1637.50 | 1614.41 | +0.1% | -1.4% | -1.5% |
| quantized | Extra Trees | 433.49 | 399.20 | 392.16 | -9.5% | -1.8% | -12.3% |
| sparse | Random Forest | 2099.03 | 2102.69 | 2077.07 | -1.0% | -1.2% | -1.5% |
| sparse | Extra Trees | 3368.86 | 3367.18 | 3321.73 | -1.4% | -1.3% | -1.5% |

### Fast training

| Workload | Forest | Main | Prior PR | Revised | vs main | vs prior PR | Paired vs main |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| integer-target | Random Forest | 88.07 | 79.40 | 77.86 | -11.6% | -1.9% | -11.6% |
| integer-target | Extra Trees | 38.30 | 33.94 | 32.20 | -15.9% | -5.1% | -15.1% |
| continuous-wide | Random Forest | 330.51 | 261.28 | 272.49 | -17.6% | +4.3% | -14.0% |
| continuous-wide | Extra Trees | 88.87 | 73.02 | 69.67 | -21.6% | -4.6% | -23.5% |
| missing | Random Forest | 131.82 | 141.00 | 138.91 | +5.4% | -1.5% | +0.4% |
| missing | Extra Trees | 55.72 | 48.95 | 47.91 | -14.0% | -2.1% | -11.5% |
| multi-output | Random Forest | 132.33 | 132.85 | 128.03 | -3.2% | -3.6% | -4.8% |
| multi-output | Extra Trees | 63.84 | 59.62 | 54.94 | -14.0% | -7.9% | -15.2% |
| continuous | Random Forest | 111.09 | 103.36 | 102.69 | -7.6% | -0.6% | -10.1% |
| continuous | Extra Trees | 45.21 | 40.73 | 39.33 | -13.0% | -3.4% | -12.0% |
| diabetes | Random Forest | 2.462 | 2.296 | 2.245 | -8.8% | -2.2% | -9.5% |
| diabetes | Extra Trees | 2.152 | 2.031 | 1.927 | -10.5% | -5.1% | -10.8% |
| depth-8 | Random Forest | 235.21 | 231.50 | 235.51 | +0.1% | +1.7% | -1.6% |
| depth-8 | Extra Trees | 65.43 | 66.09 | 65.25 | -0.3% | -1.3% | -0.1% |
| quantized | Random Forest | 144.20 | 147.47 | 141.66 | -1.8% | -3.9% | -1.7% |
| quantized | Extra Trees | 121.07 | 122.53 | 117.97 | -2.6% | -3.7% | -2.0% |
| sparse | Random Forest | 314.13 | 337.63 | 314.05 | -0.0% | -7.0% | +0.2% |
| sparse | Extra Trees | 873.20 | 867.89 | 866.93 | -0.7% | -0.1% | +2.0% |

## Independent two-build repeat

The repeat covers all ten workloads in both modes. Each estimator and workload had one warm-up and eight timed rounds. Main and the revised build ran back to back with their order reversed on alternate rounds. The two modes swapped places every two rounds. Each configuration occupied each position twice. Warm-up hashes were checked against the original run.

The summary below takes the geometric mean across the same nine workloads as above. Each workload contributes the median of the eight within-round time ratios. The synthetic case is separate. None of the repeat measurements replaces an original result.

| Estimator | Exact fit | Fast fit | Exact warm | Fast warm |
| :--- | ---: | ---: | ---: | ---: |
| Decision Tree | 1.05× | 1.01× | 2.43× | 2.50× |
| Extra Tree | 1.04× | 1.02× | 2.47× | 2.44× |
| Random Forest | 1.02× | 1.04× | 0.98× | 0.98× |
| Extra Trees | 1.11× | 1.10× | 1.01× | 0.99× |

The two times below are medians in milliseconds. Percentages use the within-round ratios, so they can differ from the percent change between the two medians. Warm timings include scheduling variation.

| Case | Estimator | Main exact | Revised exact | Exact vs main | Fast vs main | Warm exact vs main | Warm fast vs main |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| make_regression | Decision Tree | 8.106 | 8.059 | -2.1% | +6.0% | -60.3% | -60.4% |
| make_regression | Extra Tree | 6.548 | 6.597 | +0.2% | +13.7% | -57.1% | -57.3% |
| make_regression | Random Forest | 73.11 | 71.40 | -1.3% | -12.0% | +1.0% | +3.4% |
| make_regression | Extra Trees | 109.98 | 108.10 | -1.9% | -15.1% | -3.1% | +6.5% |
| integer-target | Random Forest | 128.38 | 114.05 | -11.8% | -8.2% | -1.4% | +5.7% |
| integer-target | Extra Trees | 165.41 | 138.16 | -15.7% | -15.0% | +1.7% | +0.1% |
| continuous-wide | Random Forest | 372.46 | 366.50 | -0.2% | -15.3% | -0.8% | -8.3% |
| continuous-wide | Extra Trees | 819.22 | 474.85 | -40.3% | -23.3% | +2.9% | +0.8% |
| missing | Random Forest | 377.37 | 352.34 | -6.7% | -3.2% | -3.4% | +2.1% |
| missing | Extra Trees | 238.77 | 241.71 | -0.1% | -14.5% | -6.0% | +1.5% |
| multi-output | Random Forest | 184.46 | 176.78 | -3.4% | -2.9% | +28.2% | +12.2% |
| multi-output | Extra Trees | 259.93 | 230.41 | -11.4% | -14.1% | -0.9% | -2.0% |
| continuous | Random Forest | 115.90 | 115.33 | -0.9% | -10.4% | +13.2% | +3.5% |
| continuous | Extra Trees | 141.85 | 137.24 | -3.2% | -15.9% | -2.8% | +4.2% |
| diabetes | Random Forest | 2.596 | 2.681 | +5.4% | +3.9% | -5.0% | +0.3% |
| diabetes | Extra Trees | 2.219 | 2.263 | -1.5% | +2.6% | -3.0% | -3.1% |
| depth-8 | Random Forest | 632.40 | 618.52 | -1.7% | +2.2% | +1.4% | +0.9% |
| depth-8 | Extra Trees | 187.35 | 185.98 | +0.1% | -0.6% | +0.8% | +0.5% |
| quantized | Random Forest | 1621.30 | 1648.76 | +2.5% | +1.2% | -10.4% | -2.7% |
| quantized | Extra Trees | 440.65 | 406.47 | -7.7% | -0.6% | -0.7% | +1.9% |
| sparse | Random Forest | 2262.55 | 2282.21 | +0.4% | +4.0% | -0.2% | +3.0% |
| sparse | Extra Trees | 3437.04 | 3422.99 | -0.5% | +5.3% | +0.5% | +1.8% |

### Small-data check

The diabetes fixture has 342 training rows. For Random Forest and Extra Trees, the first run gave exact fit time changes of -10.8% and -7.6% versus main. Within-round changes were +5.4% and -1.5% in the eight-round repeat. In [48 paired rounds](../benchmarks/results/tree-regression-small-m4-max-2026-12-16.json) on this fixture alone, the changes were +1.1% and +5.8% with median fit times of 2.095 ms and 1.999 ms. The 48-round check is separate from both aggregates.

### Standalone trees on the synthetic workload

In fast mode, the six-round run showed 11.2% longer fit time for Decision Tree and 13.0% shorter fit time for Extra Tree versus main. The eight-round repeat showed increases of 6.0% and 13.7%. In [48 paired rounds of just the standalone trees](../benchmarks/results/tree-regression-singles48-m4-max-2026-12-16.json), fit time changed by −4.3% for Decision Tree and +1.0% for Extra Tree in exact mode, and by −2.3% and +2.2% in fast mode. Warm prediction was 2.39× and 2.36× as fast in exact mode and 2.52× and 2.42× as fast in fast mode. These ratios use the median of within-round comparisons.

## Checking for lost speedups against the previous PR

I timed the two PR builds directly for every fit over 5% slower than the previous PR in the six-round run. I also included exact quantized Extra Trees because that case prompted the last change to the splitter. I used the same benchmark workers with only the indicated estimator, case and mode. After warming up the revision first and the previous PR second, I ran the previous PR first in odd rounds and the revision first in even rounds. Each turn used a new fit and two prediction calls. The twelfth round verified the model and predictions against the first comparison.

The first and repeat changes compare median fit times over six and twelve rounds respectively. The last column uses the median of the twelve within-round changes. All [repeat samples](../benchmarks/results/tree-regression-prior-checks-m4-max-2026-12-16.json) are retained.

| Workload | Estimator | Mode | First change | Prior PR | Revised | Repeat change | Paired change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| make_regression | Decision Tree | fast | +15.9% | 5.415 | 5.462 | +0.9% | +5.6% |
| make_regression | Extra Tree | exact | +9.9% | 6.676 | 6.717 | +0.6% | -0.9% |
| make_regression | Random Forest | fast | +10.3% | 76.63 | 75.15 | -1.9% | -0.8% |
| integer-target | Decision Tree | fast | +6.6% | 5.371 | 5.479 | +2.0% | +2.9% |
| missing | Extra Tree | fast | +9.8% | 2.424 | 2.403 | -0.9% | -10.2% |
| multi-output | Extra Tree | fast | +14.7% | 2.478 | 2.619 | +5.7% | +1.5% |
| diabetes | Decision Tree | fast | +5.2% | 0.577 | 0.544 | -5.8% | -5.6% |
| quantized | Extra Trees | exact | -1.8% | 403.61 | 400.13 | -0.9% | -1.2% |

## Synthetic regression with 20,000 rows and 16 features

`make_regression` uses 10 informative features, zero noise, float32 inputs and float64 targets. The 10,000 independent normal query rows use seed 43 with the same generating coefficients.

### Exact fit

| Estimator | sklearn | Main | Prior PR | Revised | Time vs main | Time vs prior PR | Speed vs sklearn |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DecisionTreeRegressor | 217.84 | 11.45 | 11.39 | **10.96** | -4.2% | -3.8% | 19.87× |
| ExtraTreeRegressor | 46.58 | 10.21 | 8.782 | **9.655** | -5.4% | +9.9% | 4.82× |
| RandomForestRegressor | 1703.15 | 99.49 | 95.33 | **96.28** | -3.2% | +1.0% | 17.69× |
| ExtraTreesRegressor | 486.61 | 113.05 | 109.78 | **110.87** | -1.9% | +1.0% | 4.39× |

### Fast fit

| Estimator | sklearn | Main | Prior PR | Revised | Time vs main | Time vs prior PR | Speed vs sklearn |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DecisionTreeRegressor | 217.84 | 7.439 | 7.140 | **8.273** | +11.2% | +15.9% | 26.33× |
| ExtraTreeRegressor | 46.58 | 3.250 | 3.202 | **2.827** | -13.0% | -11.7% | 16.48× |
| RandomForestRegressor | 1703.15 | 111.88 | 97.40 | **107.41** | -4.0% | +10.3% | 15.86× |
| ExtraTreesRegressor | 486.61 | 40.23 | 36.36 | **33.43** | -16.9% | -8.1% | 14.56× |

### Fit variability

The intervals show the 25th to 75th percentile across timed rounds, with linear interpolation.

| Estimator | Main exact | Revised exact | Main fast | Revised fast |
| :--- | ---: | ---: | ---: | ---: |
| Decision Tree | 11.01–11.59 | 10.70–11.64 | 6.396–8.945 | 6.807–8.671 |
| Extra Tree | 9.503–14.91 | 8.791–12.73 | 2.766–4.149 | 2.596–3.955 |
| Random Forest | 95.54–104.63 | 91.41–105.74 | 108.07–119.05 | 96.68–116.72 |
| Extra Trees | 111.97–113.61 | 109.09–112.96 | 39.97–40.63 | 33.25–34.14 |

### First and warm prediction after exact fit

| Estimator | Main first | Revised first | sklearn warm | Main warm | Revised warm | Warm vs main |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 1.286 | 0.384 | 1.659 | 0.469 | 0.245 | 1.92× |
| Extra Tree | 1.412 | 0.348 | 1.706 | 0.503 | 0.474 | 1.06× |
| Random Forest | 12.12 | 11.10 | 34.20 | 7.215 | 5.962 | 1.21× |
| Extra Trees | 10.63 | 10.50 | 25.98 | 6.016 | 6.036 | 1.00× |

### First and warm prediction after fast fit

| Estimator | Main first | Revised first | sklearn warm | Main warm | Revised warm | Warm vs main |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 1.191 | 0.344 | 1.659 | 0.444 | 0.243 | 1.83× |
| Extra Tree | 1.337 | 0.808 | 1.706 | 0.552 | 0.397 | 1.39× |
| Random Forest | 12.95 | 13.58 | 34.20 | 7.110 | 8.776 | 0.81× |
| Extra Trees | 9.951 | 10.33 | 25.98 | 5.756 | 5.776 | 1.00× |

### Held-out R²

| Estimator | Exact R² | Fast R² | Fast minus exact |
| :--- | ---: | ---: | ---: |
| Decision Tree | 0.65332 | 0.65179 | -0.00153 |
| Extra Tree | 0.62779 | 0.61529 | -0.01251 |
| Random Forest | 0.89481 | 0.89429 | -0.00052 |
| Extra Trees | 0.91696 | 0.91710 | +0.00015 |

## Per-workload medians

Each cell shows main → revised in milliseconds. All figures use the [same fixtures](../benchmarks/forest_regression.py) as the [prior PR report](https://github.com/tabulai/mlx-learn/blob/ce89fe491b83e0a516b8a8749eeb5b56c3a38520/docs/tree-regression-m4-max-2026-12-16.md).

### Exact fit

| Workload | Decision Tree | Extra Tree | Random Forest | Extra Trees |
| :--- | ---: | ---: | ---: | ---: |
| integer-target | 15.51 → 15.88 | 13.46 → 13.23 | 102.65 → 88.35 | 130.97 → 110.84 |
| continuous-wide | 28.56 → 26.17 | 21.49 → 18.64 | 297.64 → 288.57 | 845.24 → 484.77 |
| missing | 55.00 → 48.76 | 21.11 → 21.04 | 402.74 → 358.28 | 237.04 → 226.49 |
| multi-output | 24.43 → 22.98 | 22.01 → 20.05 | 170.53 → 163.52 | 254.88 → 226.26 |
| continuous | 9.626 → 9.481 | 5.781 → 5.761 | 106.16 → 107.78 | 125.16 → 117.64 |
| diabetes | 1.075 → 1.097 | 0.717 → 0.745 | 2.539 → 2.265 | 2.212 → 2.043 |
| depth-8 | 69.57 → 64.72 | 15.91 → 15.53 | 647.60 → 644.38 | 177.42 → 175.13 |
| quantized | 195.20 → 195.92 | 38.81 → 35.47 | 1612.69 → 1614.41 | 433.49 → 392.16 |
| sparse | 299.25 → 298.90 | 294.34 → 291.55 | 2099.03 → 2077.07 | 3368.86 → 3321.73 |

### Fast fit

| Workload | Decision Tree | Extra Tree | Random Forest | Extra Trees |
| :--- | ---: | ---: | ---: | ---: |
| integer-target | 5.242 → 5.679 | 2.424 → 2.208 | 88.07 → 77.86 | 38.30 → 32.20 |
| continuous-wide | 12.56 → 11.95 | 3.771 → 3.582 | 330.51 → 272.49 | 88.87 → 69.67 |
| missing | 6.723 → 6.482 | 2.417 → 2.636 | 131.82 → 138.91 | 55.72 → 47.91 |
| multi-output | 6.872 → 6.578 | 2.497 → 2.745 | 132.33 → 128.03 | 63.84 → 54.94 |
| continuous | 5.799 → 5.428 | 2.332 → 2.226 | 111.09 → 102.69 | 45.21 → 39.33 |
| diabetes | 1.048 → 1.059 | 0.727 → 0.688 | 2.462 → 2.245 | 2.152 → 1.927 |
| depth-8 | 12.91 → 12.55 | 4.783 → 4.483 | 235.21 → 235.51 | 65.43 → 65.25 |
| quantized | 12.09 → 11.91 | 9.703 → 9.547 | 144.20 → 141.66 | 121.07 → 117.97 |
| sparse | 34.55 → 34.69 | 55.26 → 55.08 | 314.13 → 314.05 | 873.20 → 866.93 |

### Warm prediction in exact mode

| Workload | Decision Tree | Extra Tree | Random Forest | Extra Trees |
| :--- | ---: | ---: | ---: | ---: |
| integer-target | 0.387 → 0.169 | 0.363 → 0.150 | 4.360 → 3.971 | 5.565 → 5.748 |
| continuous-wide | 0.465 → 0.177 | 0.435 → 0.165 | 5.368 → 5.017 | 6.260 → 6.803 |
| missing | 0.406 → 0.239 | 0.371 → 0.226 | 7.038 → 6.133 | 6.719 → 6.297 |
| multi-output | 0.457 → 0.216 | 0.419 → 0.210 | 6.485 → 6.355 | 8.825 → 7.914 |
| continuous | 0.406 → 0.175 | 0.356 → 0.154 | 5.224 → 5.672 | 5.913 → 5.817 |
| diabetes | 0.068 → 0.013 | 0.060 → 0.011 | 0.188 → 0.190 | 0.219 → 0.229 |
| depth-8 | 0.213 → 0.143 | 0.210 → 0.090 | 1.479 → 1.429 | 1.295 → 1.197 |
| quantized | 0.287 → 0.080 | 0.281 → 0.079 | 2.330 → 2.300 | 2.313 → 2.349 |
| sparse | 1.040 → 1.035 | 1.011 → 1.031 | 8.874 → 9.164 | 10.70 → 10.98 |

### Warm prediction in fast mode

| Workload | Decision Tree | Extra Tree | Random Forest | Extra Trees |
| :--- | ---: | ---: | ---: | ---: |
| integer-target | 0.397 → 0.164 | 0.361 → 0.158 | 4.208 → 4.052 | 5.183 → 5.357 |
| continuous-wide | 0.460 → 0.180 | 0.432 → 0.167 | 5.857 → 4.693 | 6.152 → 6.405 |
| missing | 0.394 → 0.252 | 0.366 → 0.391 | 5.596 → 7.102 | 6.737 → 8.861 |
| multi-output | 0.434 → 0.216 | 0.401 → 0.212 | 6.904 → 6.106 | 7.664 → 7.815 |
| continuous | 0.397 → 0.171 | 0.363 → 0.153 | 5.373 → 5.112 | 5.808 → 5.816 |
| diabetes | 0.069 → 0.013 | 0.059 → 0.011 | 0.193 → 0.191 | 0.223 → 0.232 |
| depth-8 | 0.210 → 0.059 | 0.205 → 0.080 | 1.401 → 1.323 | 1.321 → 1.269 |
| quantized | 0.274 → 0.075 | 0.272 → 0.084 | 2.261 → 2.447 | 2.426 → 2.509 |
| sparse | 1.015 → 1.029 | 1.014 → 1.023 | 10.46 → 10.06 | 13.49 → 13.25 |

## Implementation

- Preserve sklearn's split order for nearly constant columns, random thresholds at the upper endpoint, overflowing sums of squares and multi-output score ties on arm64.
- In fast mode, defer split checks in Random Forest and reduce Extra Trees candidates across NEON lanes. Use the packed traversal for single-tree predictions while retaining lazy node values and missing-value routing.
- Use ordered vector scans for multi-tree fits on dense single-output data when the sums are exact. Keep histograms for low-cardinality features. With a single tree, preserve the previous path so repeated integer targets can stop nodes early without triggering a second build.
- Process Extra Trees thresholds in blocks of up to 32 draws for large nodes and 24 for small nodes. Preserve the sample permutation between blocks and restore the winning split even when it came from an earlier block. This extends the optimized path from 24 to 64 features. When all columns of a wide matrix have byte codes, use those codes at large nodes to avoid gathering the full float rows twice.
- Reuse row IDs for unit-weight Extra Trees splits with two or three outputs. Rebuild the missing-value tail directly for presorted features. Accumulate singleton leaf values from positive zero to preserve sklearn’s bit pattern for a negative-zero target.
- Reserve space after a tree shows enough growth and copy large regression outputs into Python-owned buffers in parallel. Keep the forest prediction traversal and its scheduling unchanged.

The [forest parity tests](../tests/parity/test_forest_regressors.py) exercise the block boundaries, sample weights, signed zeros and missing rows. The [single-tree tests](../tests/parity/test_regression_tree.py) cover near-constant columns, random thresholds, overflow and multi-output rounding. [Fast mode](../tests/parity/test_forest_regressors_order_free.py) also covers excluded rows, leaf constraints and missing-value routes.

## Measurement and checks

Each configuration had one warm-up and six timed rounds. Within a mode, each of the three builds occupied each position twice. The exact, fast and sklearn groups also rotated. A separate eight-round repeat compared only main and the revision. CPU load varied during the runs, so compare builds within each run. The machine was shared, and changes of a few percent can be sensitive to scheduling.

Each build ran in a separate Python interpreter with its native extension path checked at startup. The same optimization flags included `-O3 -fno-fast-math -ffp-contract=off -mcpu=apple-m1`. Data generation, model construction, scoring and verification were outside the timers.

Verification used the warm-up fit so that extracting full model arrays would not affect subsequent timed configurations within a round. Tree hashes include children, split features, thresholds, impurities, raw and weighted sample counts, node values and internal missing-value routes, normalizing integer widths. During warm-up, both parallel sklearn forest predictions were checked against its serial reduction at relative and absolute tolerances of `1e-12`. The ordered prediction hash uses that serial result.

- Full local suite passed 7,221 tests with 3 skips and 244 warnings. Two skips cover version-specific bootstrap behavior and one requires a macOS framework build of Python. All 65 additional k-nearest neighbors benchmark tests passed.
- All 40 estimator and workload combinations matched sklearn in exact mode for tree state and ordered predictions. In fast mode all 40 matched both the prior PR and main. Fast mode can choose different splits from sklearn.
- In separate stress checks, 1,113 exact fits matched sklearn and 288 fast fits matched main. Ruff, compliance and whitespace checks passed.

## Reproduction

Build the three revisions in separate checkouts with `python setup.py build_ext --inplace` in the same Python environment. Run the following from the revised checkout with paths to the two other source directories.

```sh
python -m benchmarks.tree_regression --baseline-src ../main/src --prior-src ../prior/src \
    --trees 100 --repeats 6 --output headline.json
python -m benchmarks.tree_regression --baseline-src ../main/src --prior-src ../prior/src \
    --trees 100 --repeats 6 --cases integer-target continuous-wide missing multi-output continuous diabetes depth-8 quantized sparse \
    --output matrix.json
python -m benchmarks.tree_regression --baseline-src ../main/src --paired \
    --trees 100 --repeats 8 --cases make_regression integer-target continuous-wide missing multi-output continuous diabetes depth-8 quantized sparse \
    --output paired.json
python -m benchmarks.tree_regression --baseline-src ../main/src --paired \
    --trees 100 --repeats 48 --cases diabetes --output small.json
python -m benchmarks.tree_regression --baseline-src ../main/src --paired --single-only \
    --trees 100 --repeats 48 --cases make_regression --output singles48.json
```

[Benchmark driver](../benchmarks/tree_regression.py) · [Synthetic samples](../benchmarks/results/tree-regression-headline-m4-max-2026-12-16.json) · [Nine-workload samples](../benchmarks/results/tree-regression-matrix-m4-max-2026-12-16.json) · [Paired repeat](../benchmarks/results/tree-regression-paired-m4-max-2026-12-16.json)
