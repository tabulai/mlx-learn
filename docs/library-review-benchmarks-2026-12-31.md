# mlxlearn large-scale benchmarks

Apple M4 Max · December 31, 2026 · 321 workloads · 959 operation comparisons

Speedup is the baseline time divided by the review time. **Above 1× favors the review build.** Each time is the median of the recorded samples unless marked otherwise. Timing units are milliseconds. Quality values follow review, 0.1.12, then stock order.

[All comparisons](../benchmarks/results/library-review-2026-12-31/comparisons.csv) · [Grouped results](../benchmarks/results/library-review-2026-12-31/summary.csv) · [Dataset and parameter manifest](../benchmarks/results/library-review-2026-12-31/plan.json) · [Build hashes](../benchmarks/results/library-review-2026-12-31/builds.json) · [Raw timing samples and quality checks](../benchmarks/results/library-review-2026-12-31/measurements.jsonl.gz)

## Final results after the fixes

The targeted reruns cover wide ElasticNet, the nine original DecisionTreeRegressor workloads, and sparse predictions for two forests and their fitted trees. The overview and full tables below describe the original replay snapshot.

### Wide ElasticNet

The 2,048 × 8,192 float64 workload used the original five seeds. The fixed build, the build before the fix, mlxlearn 0.1.12, and stock scikit-learn 1.9.1 were timed in the same alternating run. All five seeds passed the original accuracy checks.

| Operation | Before fix (ms) | Fixed (ms) | Stock (ms) | 0.1.12 (ms) | Speedup vs stock | Speedup vs 0.1.12 |
|---|---:|---:|---:|---:|---:|---:|
| Warm fit | 10.44 | **3.50** | 71.52 | 4.03 | 20.41× | 1.15× |
| First fit | 19.10 | **4.65** | 78.15 | 6.54 | 16.81× | 1.41× |

[Wide ElasticNet samples and solver routes](../benchmarks/results/library-review-2026-12-31/ElasticNet.json)

### DecisionTreeRegressor

The fixed build, the build before the fix, and mlxlearn 0.1.12 alternated for 24 fresh fits per workload. The stock column uses the saved scikit-learn 1.9.1 timings from the original replay on the same inputs and settings, so comparisons with stock span two sessions. The original warm measurement is the second prediction after fit.

| Workload | Before fix (µs) | Fixed (µs) | Stock (µs) | 0.1.12 (µs) | Speedup vs stock | Speedup vs 0.1.12 |
|---|---:|---:|---:|---:|---:|---:|
| make_regression | 364.1 | **123.4** | 1,349.2 | 141.8 | 10.94× | 1.15× |
| continuous | 367.7 | **120.9** | 1,300.4 | 154.6 | 10.75× | 1.28× |
| continuous-wide | 371.1 | **122.5** | 1,419.6 | 168.8 | 11.59× | 1.38× |
| depth-8 | 49.8 | **49.9** | 840.1 | 67.2 | 16.84× | 1.35× |
| quantized | 67.0 | **71.3** | 1,366.7 | 79.3 | 19.17× | 1.11× |
| integer-target | 314.0 | **110.4** | 1,316.3 | 145.7 | 11.92× | 1.32× |
| missing | 485.7 | **186.8** | 1,487.6 | 234.8 | 7.96× | 1.26× |
| sparse | 1,052.4 | **1,041.5** | 2,785.5 | 1,013.3 | 2.67× | 0.97× |
| multi-output | 404.0 | **171.4** | 1,352.2 | 197.0 | 7.89× | 1.15× |

Speedups below are geometric means of the nine per-workload ratios. The stock run timed two predictions per fit.

| Operation | Speedup vs stock | Speedup vs 0.1.12 |
|---|---:|---:|
| Fit | 15.56× | 1.15× |
| First prediction | 7.70× | 1.15× |
| Second prediction | 9.86× | 1.21× |
| Predictions 3–12 | — | 1.73× |

With the dense query-plan fix, the second prediction beat stock on all nine workloads and 0.1.12 on eight. The sparse workload took 1,041.5 µs versus 1,013.3 µs on 0.1.12. All nine reproduced the archived stock tree and prediction hashes, and 234 focused parity tests passed.

[DecisionTreeRegressor samples](../benchmarks/results/library-review-2026-12-31/final-tree.json) · [Tree controls](../benchmarks/results/library-review-2026-12-31/controls.json) · [Forest probability controls](../benchmarks/results/library-review-2026-12-31/proba-controls.json) · [Original replay samples, including stock](../benchmarks/results/library-review-2026-12-31/measurements.jsonl.gz)

### Sparse DecisionTreeRegressor follow-up

In two targeted retests the original 3% gap narrowed to about 0.5–1.1% by the median paired second-prediction ratio. Later predictions were effectively tied. The sparse path now passes the regression tree’s thread count to the existing query scheduler. These medians use 36 new alternating fits per build on the original 10,000-row sparse query.

| Operation | Before sparse fix (µs) | Fixed (µs) | 0.1.12 (µs) | Speedup vs 0.1.12 |
|---|---:|---:|---:|---:|
| First prediction | 1,620.5 | **925.2** | 1,608.1 | 1.74× |
| Second prediction | 1,027.6 | **336.4** | 1,018.4 | 3.03× |
| Predictions 3–12 | 944.4 | **320.9** | 941.4 | 2.93× |

The 32-row sparse control stayed close to its previous timings. In a separate 96-pair check, the two dense controls kept their second-prediction latency within 1.3% of their pre-change medians. Prediction hashes matched, and 234 focused parity tests passed.

[Sparse fix measurements](../benchmarks/results/library-review-2026-12-31/sparse-fixed.json) · [64-pair sparse retest](../benchmarks/results/library-review-2026-12-31/sparse-confirm-paired.json) · [Dense controls](../benchmarks/results/library-review-2026-12-31/sparse-dense-control.json)

### Sparse RandomForestRegressor and ExtraTreesRegressor

The before and after builds used the original sparse fixture with 20,000 training rows, 10,000 query rows, and 500 features at 2% density. Eight alternating pairs covered each whole forest and all 100 of its fitted trees. Individual-tree medians pool the 800 measurements per build and estimator at each phase. Warm times use calls 3–9 for whole forests and calls 3–5 for individual trees.

| Estimator and scope | First call, before → after (ms) | Second call, before → after (ms) | Warm calls, before → after (ms) | Warm speedup |
|---|---:|---:|---:|---:|
| RandomForestRegressor, whole forest | 11.788 → 11.865 | 8.979 → 8.824 | 8.957 → 8.843 | 1.01× |
| RandomForestRegressor, individual tree | 1.243 → 0.589 | 0.920 → 0.276 | 0.899 → 0.273 | 3.30× |
| ExtraTreesRegressor, whole forest | 16.385 → 16.218 | 11.237 → 11.111 | 11.062 → 10.969 | 1.01× |
| ExtraTreesRegressor, individual tree | 1.569 → 0.862 | 0.988 → 0.287 | 0.959 → 0.284 | 3.38× |

Whole-forest prediction already used the configured worker count. Its medians stayed within 2% of the pre-fix build. The fix passes a worker count through when callers predict directly with a fitted member tree. Every individual-tree timing pair improved for all three phases. Whole-forest predictions matched the archived scikit-learn hashes, and all member predictions matched between builds.

[Sparse forest and member samples](../benchmarks/results/library-review-2026-12-31/sparse-forest-members.json)

## SVC on 60,000 training images

The family driver uses default decision output and automatic routing. The November 17 driver forces MLX, returns all 45 one-vs-one margins and alternates full fits. Each uses one stock fit per case and three measured mlxlearn fits after warmup. These ratios have limited precision.

| Dataset, cache and protocol | Review fit | 0.1.12 fit | Stock fit | vs stock | vs 0.1.12 | Prediction vs stock | Quality |
|---|---:|---:|---:|---:|---:|---:|---|
| MNIST-200 MiB | 1,655.70 | 3,194.75 | 114,718.37 | 69.29× | 1.93× | 334.40× | Accuracy 97.920% / 97.920% / 97.920%. Review differs from release on 0 labels and stock on 0 of 10,000. |
| MNIST-2000 MiB | 3,028.00 | 4,698.38 | 113,879.28 | 37.61× | 1.55× | 329.38× | Accuracy 97.920% / 97.920% / 97.920%. Review differs from release on 0 labels and stock on 0 of 10,000. |
| Fashion-MNIST-200 MiB | 1,878.09 | 4,076.21 | 165,241.71 | 87.98× | 2.17× | 323.71× | Accuracy 89.210% / 89.210% / 89.210%. Review differs from release on 0 labels and stock on 0 of 10,000. |
| Fashion-MNIST-2000 MiB | 2,792.61 | 4,625.10 | 164,382.55 | 58.86× | 1.66× | 311.69× | Accuracy 89.210% / 89.210% / 89.210%. Review differs from release on 0 labels and stock on 0 of 10,000. |
| Kannada-MNIST-200 MiB | 1,534.87 | 2,821.33 | 113,654.04 | 74.05× | 1.84× | 340.30× | Accuracy 67.998% / 68.008% / 67.998%. Review differs from release on 3 labels and stock on 1 of 10,240. |
| Kannada-MNIST-2000 MiB | 2,699.60 | 4,360.42 | 114,054.44 | 42.25× | 1.62× | 342.76× | Accuracy 67.998% / 67.998% / 67.998%. Review differs from release on 1 labels and stock on 1 of 10,240. |
| Nov 17 OVO · MNIST-200 MiB | 1,613.57 | 3,129.96 | 109,744.60 | 68.01× | 1.94× | 333.65× | Accuracy 97.92% / 97.92% / 97.92%. 0 label differences vs stock. Max absolute margin gap 0.00083369. |
| Nov 17 OVO · MNIST-2000 MiB | 2,848.83 | 4,679.76 | 109,309.92 | 38.37× | 1.64× | 335.85× | Accuracy 97.92% / 97.92% / 97.92%. 0 label differences vs stock. Max absolute margin gap 0.00083369. |

## Original replay overview

This overview gives one published workload family per estimator, or all fit cases for PCA and the forest estimators. Speedups are geometric means of individual baseline-to-review time ratios. The detailed tables below separate first use, warm calls, input precision and other settings. There is no combined score across estimators.

| Estimator | Workload and operation | Cases | vs stock | vs 0.1.12 |
|---|---|---:|---:|---:|
| SVC | Image-family RBF fit, both caches | 6 | 59.01× | 1.78× |
| LogisticRegression | Image fit to convergence, f32/f64 | 3 | 10.74× | 1.04× |
| PCA | Fit on images and scale tests | 36 | 7.27× | 1.35× |
| KMeans | Default initialization, fit | 12 | 31.27× | 1.21× |
| DecisionTreeClassifier | MNIST automatic fit | 3 | 44.90× | 1.01× |
| DecisionTreeRegressor | Fit | 9 | 15.83× | 1.15× |
| ExtraTreesClassifier | Fit | 11 | 8.75× | 1.05× |
| ExtraTreesRegressor | Fit | 9 | 10.14× | 1.03× |
| RandomForestClassifier | Fit | 18 | 11.71× | 1.13× |
| RandomForestRegressor | Fit | 9 | 12.02× | 0.99× |
| LinearRegression | Automatic warm fit | 5 | 11.84× | 1.00× |
| Ridge | Automatic warm fit | 46 | 5.19× | 1.01× |
| Lasso | Automatic warm fit | 6 | 8.96× | 1.15× |
| ElasticNet | Automatic warm fit | 6 | 7.55× | 0.97× |
| KNeighborsClassifier | 50k–100k predictions, both weights | 36 | 8.15× | 0.99× |
| KNeighborsRegressor | 50k–100k predictions, both weights | 36 | 8.10× | 1.00× |
| NearestNeighbors | 50k–100k kneighbors | 18 | 8.50× | 0.99× |
| RadiusNeighborsClassifier | Warm predict | 14 | 9.30× | 1.10× |
| RadiusNeighborsRegressor | Warm predict | 12 | 10.22× | 1.09× |

## Accuracy and performance notes

- **SVC** on the three image datasets gives a 59.0× geometric mean fit speedup over stock and 1.78× over 0.1.12 across the six dataset and cache combinations. The separate November 17 campaign is excluded from those means to avoid counting MNIST twice. Prediction speeds of the two mlxlearn builds were within 1% of each other on average. At each cache size, the review and stock models agreed on every label for MNIST and Fashion-MNIST and differed on one Dig-MNIST label.
- **Trees and forests** beat stock on all 64 fits. The predictions matched in all 64 cases and the regression tree hashes matched in all 27. In the original snapshot, DecisionTreeRegressor training improved by a geometric mean of 1.15× over 0.1.12 and the second prediction fell to 0.62× over nine workloads. The final results above include the query-plan fix.
- **PCA** beat stock in all 36 fits and beat 0.1.12 in 35. All 36 full-training transforms were faster than stock. Six test transforms were slower. On the 1,000,000 × 1,024 float32 case, fitting took 247 ms vs 3,196 ms on stock, while transforming a 10,000-row test batch took 7.33 ms vs 1.97 ms.
- **Wide ElasticNet** originally took 10.68 ms vs 4.04 ms on 0.1.12 and 74.41 ms on stock. The initial review build chose coordinate descent on all five seeds. The final results above use the restored working-set route. [Original review measurements](../benchmarks/results/library-review-2026-12-31/elasticnet-wide-original-current.json) · [Original 0.1.12 measurements](../benchmarks/results/library-review-2026-12-31/elasticnet-wide-original-release.json)
- **Ridge** warm fits beat stock in 40 of 46 cases. All six slower cases delegated to sklearn and were within 1.4% of it. Two more Ridge cases and the compact ElasticNet and Lasso controls also delegated to sklearn. The CSV includes the recorded routes. The full linear panel includes these controls.
- **Image kNN** selected exact nearest neighbors for every validation row according to the integer-pixel distance audit. One Fashion-MNIST query used a different valid neighbor set because of a tie. All predictions agreed. Both mlxlearn versions passed all large synthetic kNN audits. Stock had a small reported distance error on one unequal-scale fixture and a weighted probability difference on one clustered fixture. The original timings are retained.
- **Logistic regression** hit the 100-iteration limit on MNIST and Fashion-MNIST. For the 5,000-iteration cap, all three datasets converged, and maximum accuracy differences between the review build and stock were below 0.06 percentage points. The two mlxlearn builds agreed on all validation labels for this comparison.
- **Clustering** depends strongly on initialization. Geometric mean speedups over stock KMeans were 31.27× with k-means++ and 3.73× with random initialization. Across all 24 KMeans cases, held-out mean squared error differed from the matched stock configuration by less than 0.63%. EMeans and OMeans held-out error stayed within 0.91% of the separate default KMeans reference.

## Checks on timing variation and accuracy

Before the ElasticNet fix, all five wide designs initially selected 697–2,135 features, beyond the 256-feature limit. The original review build narrowed that set to the 32 strongest features only when the L1-weighted maximum correlation exceeded the L2-weighted target energy. The measured ratios were 0.28–0.42, so none qualified. Version 0.1.12 used the 32 strongest features on these designs. The fix also tries the small working set when the strongest predictors stand out and the L1 penalty screens enough columns. [Current solver](../src/mlxlearn/_solvers/coordinate_descent.py) · [Measured ratios](../benchmarks/results/library-review-2026-12-31/validation.json) · [0.1.12 condition](https://github.com/tabulai/mlx-learn/blob/v0.1.12/src/mlxlearn/_solvers/coordinate_descent.py#L235)

The original panels above retain every sample. The following follow-up checks are separate.

| Measurement | Original speedup vs 0.1.12 | Alternating-order median vs 0.1.12 |
|---|---:|---:|
| MNIST float32 kNN prediction | 1.005× | 0.9999× |
| Fashion-MNIST float32 kNN prediction | 0.851× | 1.0008× |
| Kannada-MNIST float32 kNN prediction | 0.808× | 0.9999× |
| RandomForestRegressor continuous-wide fit | 0.871× | 1.0031× |

The timing gaps in the original provider blocks did not persist under balanced measurement. The [kNN check](../benchmarks/results/library-review-2026-12-31/knn_pairs.json) alternated the two fitted models for 28 pairs of calls per dataset after four priming pairs. The [forest check](../benchmarks/results/library-review-2026-12-31/forest_pairs.json) used ten alternating pairs of the original three-fit blocks. The paired metric is the median of the individual release-to-review ratios. Queries and estimator parameters stayed fixed.

Four classifier cases had mismatched probability digests after rounding to ten decimal places. In [targeted checks](../benchmarks/results/library-review-2026-12-31/proba_check.json), the two mlxlearn builds agreed exactly. Stock probabilities differed by at most 4.45 × 10⁻¹⁶ with parallel reduction and matched exactly with serial reduction. All headline stock forest timings used all cores.

The original SPACEV derived array was missing. Five radius searches were retried after reading the first million 100-dimensional signed-byte vectors from the local source file and converting them to float32. The array matched the archived [1,000-row training fingerprint and full test-set hash](../benchmarks/e_means/datasets.json). The driver verified provider input fingerprints before timing.

The [November 17 SVC comparison](svc-row-cache-2026-11-17.md) originally measured 32.1× on MNIST at 200 MiB. The same workload measured 68.0× here. The replay adapter selects both rebuilt source trees and accounts for the fact that both now support row caching. It retains the thread limits, warmup, cache sizes, repeated predictions and original margin checks.

## Direct comparisons from the original replay

Each row shows the geometric mean of the case speedups and the range. Counts give the number of cases faster than each baseline. Close results can move with system load. The detailed table includes each sample count, first calls, other operations and quality flags.

| Estimator | Workloads | Operation | Cases | vs stock (range) | Wins | vs 0.1.12 (range) | Wins | Flagged |
|---|---|---|---:|---:|---:|---:|---:|---:|
| DecisionTreeClassifier | Trees · auto | fit | 3 | 44.90× (41.86×–47.06×) | 3 | 1.01× (0.99×–1.03×) | 2 | 0 |
| DecisionTreeClassifier | Trees · auto | predict | 3 | 10.25× (8.48×–12.02×) | 3 | 1.92× (1.51×–2.23×) | 3 | 0 |
| DecisionTreeClassifier | Trees · gpu | first_predict | 5 | 15.79× (7.35×–30.33×) | 5 | 1.03× (1.01×–1.05×) | 5 | 0 |
| DecisionTreeClassifier | Trees · gpu | fit | 5 | 197.59× (67.98×–386.88×) | 5 | 1.06× (0.95×–1.12×) | 4 | 0 |
| DecisionTreeClassifier | Trees · gpu | warm_predict | 5 | 23.35× (10.65×–74.76×) | 5 | 1.01× (0.97×–1.05×) | 3 | 0 |
| DecisionTreeRegressor | Trees · auto | first_predict | 9 | 7.99× (1.83×–15.39×) | 9 | 1.20× (0.82×–1.47×) | 7 | 0 |
| DecisionTreeRegressor | Trees · auto | fit | 9 | 15.83× (4.18×–49.49×) | 9 | 1.15× (0.99×–1.45×) | 8 | 0 |
| DecisionTreeRegressor | Trees · auto | warm_predict | 9 | 4.91× (2.68×–20.12×) | 9 | 0.62× (0.38×–1.50×) | 2 | 0 |
| ElasticNet | Linear · auto | cold_fit | 6 | 4.09× (0.97×–12.43×) | 5 | 1.08× (0.49×–1.85×) | 5 | 0 |
| ElasticNet | Linear · auto | fit | 6 | 7.55× (0.95×–24.05×) | 5 | 0.97× (0.38×–1.56×) | 4 | 0 |
| ElasticNet | Linear · forced | cold_fit | 1 | 5.40× (5.40×–5.40×) | 1 | 1.03× (1.03×–1.03×) | 1 | 0 |
| ElasticNet | Linear · forced | fit | 1 | 8.71× (8.71×–8.71×) | 1 | 0.91× (0.91×–0.91×) | 0 | 0 |
| ElasticNet | Linear · gpu | cold_fit | 1 | 5.29× (5.29×–5.29×) | 1 | 1.02× (1.02×–1.02×) | 1 | 0 |
| ElasticNet | Linear · gpu | fit | 1 | 8.74× (8.74×–8.74×) | 1 | 0.91× (0.91×–0.91×) | 0 | 0 |
| ExtraTreesClassifier | Trees · auto | fit | 11 | 8.75× (2.97×–25.01×) | 11 | 1.05× (0.95×–1.35×) | 6 | 0 |
| ExtraTreesClassifier | Trees · auto | predict | 11 | 10.13× (2.63×–33.88×) | 11 | 2.04× (1.17×–4.02×) | 11 | 0 |
| ExtraTreesClassifier | Trees · auto | predict_proba | 11 | 16.74× (8.15×–39.59×) | 11 | 1.92× (1.19×–4.30×) | 11 | 0 |
| ExtraTreesRegressor | Trees · auto | first_predict | 1 | 3.87× (3.87×–3.87×) | 1 | 1.39× (1.39×–1.39×) | 1 | 0 |
| ExtraTreesRegressor | Trees · auto | fit | 9 | 10.14× (7.08×–15.90×) | 9 | 1.03× (0.99×–1.17×) | 5 | 0 |
| ExtraTreesRegressor | Trees · auto | predict | 8 | 4.89× (2.15×–20.50×) | 8 | 1.44× (0.89×–1.90×) | 7 | 0 |
| ExtraTreesRegressor | Trees · auto | warm_predict | 1 | 7.91× (7.91×–7.91×) | 1 | 1.74× (1.74×–1.74×) | 1 | 0 |
| KMeans | Images · k-means++ | fit | 12 | 31.27× (24.46×–37.27×) | 12 | 1.21× (1.13×–1.33×) | 12 | 0 |
| KMeans | Images · random | fit | 12 | 3.73× (3.38×–3.94×) | 12 | 1.08× (1.00×–1.16×) | 12 | 0 |
| KNeighborsClassifier | 50k–100k · GPU | predict_distance | 18 | 8.38× (5.11×–12.03×) | 18 | 0.98× (0.89×–1.01×) | 2 | 0 |
| KNeighborsClassifier | 50k–100k · GPU | predict_uniform | 18 | 7.93× (4.73×–11.27×) | 18 | 1.01× (0.93×–1.06×) | 12 | 0 |
| KNeighborsClassifier | Images · k = 5 | predict | 3 | 8.88× (7.27×–11.19×) | 3 | 0.88× (0.81×–1.00×) | 1 | 0 |
| KNeighborsRegressor | 50k–100k · GPU | regress_distance | 18 | 8.21× (4.94×–11.55×) | 18 | 0.99× (0.90×–1.06×) | 7 | 0 |
| KNeighborsRegressor | 50k–100k · GPU | regress_uniform | 18 | 7.99× (4.80×–11.43×) | 18 | 1.01× (0.93×–1.04×) | 12 | 0 |
| Lasso | Linear · auto | cold_fit | 6 | 4.91× (0.97×–12.47×) | 5 | 1.30× (0.99×–1.80×) | 5 | 0 |
| Lasso | Linear · auto | fit | 6 | 8.96× (0.97×–24.29×) | 5 | 1.15× (0.87×–1.50×) | 5 | 0 |
| Lasso | Linear · forced | cold_fit | 1 | 5.25× (5.25×–5.25×) | 1 | 1.02× (1.02×–1.02×) | 1 | 0 |
| Lasso | Linear · forced | fit | 1 | 8.84× (8.84×–8.84×) | 1 | 0.92× (0.92×–0.92×) | 0 | 0 |
| Lasso | Linear · gpu | cold_fit | 1 | 5.27× (5.27×–5.27×) | 1 | 1.02× (1.02×–1.02×) | 1 | 0 |
| Lasso | Linear · gpu | fit | 1 | 8.91× (8.91×–8.91×) | 1 | 0.94× (0.94×–0.94×) | 0 | 0 |
| LinearRegression | Linear · auto | cold_fit | 5 | 10.02× (6.14×–18.46×) | 5 | 1.19× (1.02×–1.64×) | 5 | 0 |
| LinearRegression | Linear · auto | fit | 5 | 11.84× (7.58×–18.63×) | 5 | 1.00× (0.96×–1.04×) | 4 | 0 |
| LogisticRegression | Binary · GPU | fit | 3 | 6.11× (2.93×–12.44×) | 3 | 1.00× (0.98×–1.01×) | 2 | 0 |
| LogisticRegression | Images · 100 iterations allowed | fit | 3 | 5.78× (4.79×–8.35×) | 3 | 1.00× (0.98×–1.03×) | 2 | 2 |
| LogisticRegression | Images · 5000 iterations allowed | fit | 3 | 10.74× (8.15×–12.84×) | 3 | 1.04× (1.00×–1.10×) | 3 | 0 |
| NearestNeighbors | 50k–100k · GPU | kneighbors | 18 | 8.50× (5.17×–11.95×) | 18 | 0.99× (0.92×–1.05×) | 6 | 1 |
| NearestNeighbors | Radius · ops | radius_neighbors_graph | 6 | 6.58× (4.92×–8.27×) | 6 | 1.03× (0.91×–1.26×) | 3 | 0 |
| NearestNeighbors | Radius · ops | self_radius_neighbors | 6 | 6.52× (4.56×–10.78×) | 6 | 1.17× (1.00×–1.39×) | 6 | 0 |
| NearestNeighbors | Radius · ops | sorted_radius_neighbors | 6 | 6.44× (4.76×–9.00×) | 6 | 1.36× (1.27×–1.44×) | 6 | 0 |
| NearestNeighbors | Radius · real | radius_neighbors | 24 | 7.60× (2.02×–15.58×) | 24 | 0.99× (0.88×–1.06×) | 11 | 0 |
| PCA | Images · auto · float32 | fit | 6 | 2.51× (2.28×–2.81×) | 6 | 1.30× (1.19×–1.43×) | 6 | 0 |
| PCA | Images · auto · float64 | fit | 6 | 3.86× (3.61×–4.15×) | 6 | 1.33× (1.26×–1.43×) | 6 | 0 |
| PCA | Images · float32 | transform_dig_holdout | 4 | 1.44× (1.29×–1.57×) | 4 | 0.93× (0.67×–1.08×) | 3 | 0 |
| PCA | Images · float32 | transform_test | 12 | 1.48× (0.84×–1.83×) | 10 | 1.16× (0.90×–2.17×) | 10 | 0 |
| PCA | Images · float32 | transform_train | 12 | 2.72× (2.52×–3.10×) | 12 | 0.98× (0.83×–1.05×) | 4 | 0 |
| PCA | Images · float64 | transform_dig_holdout | 4 | 1.28× (1.13×–1.46×) | 4 | 1.14× (1.01×–1.33×) | 4 | 0 |
| PCA | Images · float64 | transform_test | 12 | 1.23× (1.14×–1.44×) | 12 | 1.04× (1.00×–1.08×) | 12 | 0 |
| PCA | Images · float64 | transform_train | 12 | 1.36× (1.13×–2.46×) | 12 | 1.05× (1.00×–1.27×) | 12 | 0 |
| PCA | Images · randomized · float32 | fit | 6 | 11.67× (10.77×–12.49×) | 6 | 1.37× (1.22×–1.57×) | 6 | 0 |
| PCA | Images · randomized · float64 | fit | 6 | 17.34× (15.16×–20.02×) | 6 | 1.39× (1.23×–1.57×) | 6 | 0 |
| PCA | Scale · auto · float32 | fit | 6 | 6.94× (2.63×–13.49×) | 6 | 1.37× (0.96×–1.68×) | 5 | 0 |
| PCA | Scale · auto · float64 | fit | 6 | 10.86× (4.33×–21.94×) | 6 | 1.37× (1.21×–1.51×) | 6 | 0 |
| PCA | Scale · float32 | transform_test | 6 | 1.00× (0.27×–1.82×) | 4 | 1.65× (0.99×–4.90×) | 5 | 0 |
| PCA | Scale · float32 | transform_train | 6 | 3.69× (3.28×–3.91×) | 6 | 0.99× (0.92×–1.13×) | 1 | 0 |
| PCA | Scale · float64 | transform_test | 6 | 0.90× (0.31×–1.38×) | 4 | 1.11× (1.06×–1.24×) | 6 | 0 |
| PCA | Scale · float64 | transform_train | 6 | 2.44× (2.27×–2.55×) | 6 | 1.14× (1.09×–1.27×) | 6 | 0 |
| RadiusNeighborsClassifier | Radius · ops | predict | 14 | 9.30× (7.00×–13.02×) | 14 | 1.10× (0.97×–1.32×) | 9 | 0 |
| RadiusNeighborsRegressor | Radius · ops | predict | 12 | 10.22× (6.94×–17.42×) | 12 | 1.09× (0.98×–1.29×) | 9 | 0 |
| RandomForestClassifier | Trees · auto | fit | 18 | 11.71× (2.30×–27.54×) | 18 | 1.13× (0.95×–1.51×) | 15 | 0 |
| RandomForestClassifier | Trees · auto | predict | 11 | 11.35× (5.82×–29.65×) | 11 | 1.67× (1.05×–3.21×) | 11 | 0 |
| RandomForestClassifier | Trees · auto | predict_proba | 18 | 13.44× (2.40×–47.81×) | 18 | 1.67× (0.95×–3.36×) | 15 | 0 |
| RandomForestRegressor | Trees · auto | first_predict | 1 | 5.80× (5.80×–5.80×) | 1 | 1.43× (1.43×–1.43×) | 1 | 0 |
| RandomForestRegressor | Trees · auto | fit | 9 | 12.02× (3.79×–25.91×) | 9 | 0.99× (0.87×–1.03×) | 5 | 0 |
| RandomForestRegressor | Trees · auto | predict | 8 | 6.07× (2.04×–19.23×) | 8 | 1.50× (0.91×–2.25×) | 7 | 0 |
| RandomForestRegressor | Trees · auto | warm_predict | 1 | 9.83× (9.83×–9.83×) | 1 | 1.74× (1.74×–1.74×) | 1 | 0 |
| Ridge | Linear · auto | cold_fit | 46 | 3.58× (0.96×–18.57×) | 41 | 1.33× (0.96×–5.76×) | 35 | 0 |
| Ridge | Linear · auto | fit | 46 | 5.19× (0.99×–45.47×) | 40 | 1.01× (0.97×–1.12×) | 25 | 0 |
| SVC | Images · 200 MiB | fit | 3 | 76.71× (69.29×–87.98×) | 3 | 1.97× (1.84×–2.17×) | 3 | 0 |
| SVC | Images · 2000 MiB | fit | 3 | 45.39× (37.61×–58.86×) | 3 | 1.61× (1.55×–1.66×) | 3 | 0 |
| SVC | MNIST · November 17 · GPU | fit | 2 | 51.09× (38.37×–68.01×) | 2 | 1.79× (1.64×–1.94×) | 2 | 0 |

## Different algorithms using stock KMeans as a reference

Each row shows the geometric mean of the case speedups and the range. Counts give the number of cases faster than each baseline. Close results can move with system load. The detailed table includes each sample count, first calls, other operations and quality flags.

| Estimator | Workloads | Operation | Cases | vs stock (range) | Wins | vs 0.1.12 (range) | Wins | Flagged |
|---|---|---|---:|---:|---:|---:|---:|---:|
| EMeans | Images · KMeans reference | fit | 12 | 530.97× (466.68×–612.40×) | 12 | 1.03× (0.96×–1.05×) | 10 | 0 |
| OMeans | Images · KMeans reference | fit | 12 | 651.72× (460.73×–1,001.51×) | 12 | 1.02× (0.97×–1.05×) | 9 | 0 |

## Interpretation and reproducibility

- Apple M4 Max with 128 GiB unified memory, macOS 26.6.2, Python 3.14.2, scikit-learn 1.9.1, NumPy 2.5.4, SciPy 1.18.1 and MLX 0.32.4. The November image runs used the same core versions. Some earlier panels, including October kNN, used older dependencies.
- The original review snapshot was built from the library-review changes based on `12efdb678c8e`. The control uses v0.1.12 at `59ade67b06f6`. Both were rebuilt with the same compiler and interpreter. File hashes identify the snapshots.
- These are the main large-scale public estimator comparisons. The full linear panels include their small controls. The replay omits private device kernels, compiler and solver ablations, small tree and neighbor controls, and secondary stock thread counts. Timed workloads ran sequentially. Some original panels interleaved implementations within a process. Separate provider processes here prevent module leakage and rotate order by case. The linear, November 17 SVC and radius drivers interleave calls.
- Image classification uses MNIST, Fashion-MNIST and Kannada-MNIST with pixels divided by 255 and 10,000, 10,000 and 10,240 labeled validation rows respectively. Image PCA also uses the separate 5,000-row Kannada test set.
- The original image logistic and kNN headlines pair float32 mlxlearn with float64 stock, labeled f32/f64 in the CSV. Matched input precision is also available. The table uses median predictions. Best-call times are in separate columns. Interpret logistic runs that reached the iteration cap separately.
- Tree and forest fits use the archived shapes, seeds and depth settings. Stock forests use 100 trees and n_jobs=-1. Large continuous classification trees select GPU explicitly. Regression uses exact parity mode. Digests can differ even for tiny floating point differences.
- The linear panels use the original stock checks, five seeds and separate first-fit and warm samples. Warm Ridge workers are fresh per workload. The binary logistic panel uses the original three tall inputs and independent objective and gradient checks.
- Large kNN uses the original six families of 50,000 or 100,000 rows, 256 queries, k=5, forced GPU and default-thread brute stock. Radius uses the full ops and real grids, default stock against the public mlxlearn estimators, a separate 0.1.12 control, and the original pauses and warmup.
- KMeans uses 1,024 to 8,192 clusters. EMeans and OMeans have no matching stock estimator. Their reference is the same dataset and cluster count with default sklearn KMeans. Review and 0.1.12 are compared directly. Each online result is the median of three seed medians with seven timed fits per seed. Compare held-out error along with time.
- Grouped timings retain flagged cases to avoid selectively dropping results. A flag calls for inspecting the corresponding quality measurement. Raw timing samples, routing details and independent checks are in the linked results. Checkout paths in the published samples and build manifest are relative to the repository or home directory.

### Workload sources

The [workload manifest](../benchmarks/results/library-review-2026-12-31/plan.json) identifies the original fixture generators, seeds and parameters. The [raw timing archive](../benchmarks/results/library-review-2026-12-31/measurements.jsonl.gz) stores one JSON record per provider and workload, with times in seconds. The targeted follow-ups above include their own samples.
