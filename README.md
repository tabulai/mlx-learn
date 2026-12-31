# mlxlearn

**Classical machine learning on Apple silicon, accelerated with [MLX](https://github.com/ml-explore/mlx), with a scikit-learn compatible API.**

> mlxlearn is not officially associated with scikit-learn or PROBABL, nor with Apple.

`mlxlearn` has two layers.

**Layer 1 — the library.** Explicit imports, typed solver configuration and state, strict
errors, eager `fit`, no mutation of scikit-learn, no data-keyed caches:

```python
from mlxlearn.neighbors import KNeighborsClassifier

clf = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
y_pred = clf.predict(X_test)
```

**Layer 2 — the patching shell.** A thin adapter that points scikit-learn's own names at
Layer 1 estimators, so existing code — including code an LLM generated against the
scikit-learn API — runs accelerated without being edited:

```python
from mlxlearn import patch_sklearn
patch_sklearn()

from sklearn.svm import SVC          # now resolves to the accelerated class
```

The numerical library is fully usable and fully tested with the patching mechanism absent.

Direct KNN classes use sklearn's public estimator interface without inheriting
its concrete neighbor classes, avoiding those imports during ordinary startup.
`isinstance` against a stock neighbor class is therefore false for direct KNN
objects. Use their own graph methods; sklearn's standalone graph helpers do not
accept these objects as fitted-estimator inputs. Patched KNN classes retain
stock inheritance. See the [compatibility details](docs/support_matrix.md).

## Status

**`0.1.13` — alpha.** The API may change. See [CHANGELOG.md](CHANGELOG.md).

| Estimator | Status |
|---|---|
| `mlxlearn.neighbors.NearestNeighbors` | 0.1.0 |
| `mlxlearn.neighbors.KNeighborsClassifier` | 0.1.0 |
| `mlxlearn.neighbors.KNeighborsRegressor` | 0.1.0 |
| `mlxlearn.neighbors.RadiusNeighborsClassifier` | 0.1.7 |
| `mlxlearn.neighbors.RadiusNeighborsRegressor` | 0.1.7 |
| `mlxlearn.linear_model.LogisticRegression` | 0.1.0 |
| `mlxlearn.linear_model.LinearRegression` | 0.1.7, certified dense OLS. Streaming CPU and exact Metal paths since 0.1.9 |
| `mlxlearn.linear_model.Ridge` | 0.1.9, [dense CPU and Metal solvers](docs/ridge-performance.md) |
| `mlxlearn.linear_model.Lasso`, `mlxlearn.linear_model.ElasticNet` | 0.1.9, dense CPU and Metal fits with dual-gap checks |
| `mlxlearn.svm.SVC` (exact) | 0.1.0 |
| `mlxlearn.tree.DecisionTreeClassifier` | 0.1.10, exact dense Gini trees on CPU and Metal |
| `mlxlearn.tree.DecisionTreeRegressor` | 0.1.12, [squared-error trees](#decision-tree-regression) with native CPU training and prediction |
| `mlxlearn.ensemble.RandomForestClassifier` | 0.1.11, exact CART forests with Gini, entropy and log loss, missing values, sparse inputs and multi-output targets |
| `mlxlearn.ensemble.ExtraTreesClassifier` | 0.1.11, randomized thresholds with multithreaded CPU and hybrid Metal training |
| `mlxlearn.ensemble.RandomForestRegressor`, `mlxlearn.ensemble.ExtraTreesRegressor` | 0.1.12, [squared-error forests](#forest-regression) identical to scikit-learn's node for node, with missing values, sparse inputs and multi-output targets. [Faster fits with `exact_parity=False`](#faster-trees-for-float-targets) |
| `mlxlearn.decomposition.PCA` | 0.1.2 |
| `mlxlearn.cluster.EMeans` | 0.1.3; Metal GPU, paper/Faiss recipes |
| `mlxlearn.cluster.KMeans` | 0.1.3; Metal GPU, Lloyd clustering; Metal k-means++ seeding since 0.1.6 |
| `mlxlearn.cluster.OMeans` | 0.1.5; Metal GPU, e-means with a two-level centroid search |
| `DBSCAN`, `TSNE` | planned, 0.2.x |
| `SVR`, `NuSVR`, `NuSVC` | deferred — will not ship until they implement the true objective |

## Decision tree classification

```python
from mlxlearn.tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
labels = tree.predict(X_test)
```

### Apple M4 Max benchmarks and MNIST

Measured on an idle Apple M4 Max (16 CPU cores, 40-core Metal 4 GPU, 128 GB
unified memory) with scikit-learn 1.9.1. Every case produces exact CART trees
matching scikit-learn on **100.0%** of held-out test labels (**826,005 /
826,005** predictions across MNIST and all ten suite datasets; exact `Δ = 0.0`
test accuracy).

**Small and medium fixtures (CPU, warm medians):**

| Dataset (train rows × features, classes, dtype) | Fit mlxlearn / sklearn (ms) | Fit speedup | Warm predict mlxlearn / sklearn (ms) | Predict speedup | Test accuracy |
|---|---:|---:|---:|---:|---:|
| Breast cancer (`426 × 30`, 2, float64) | 0.397 / 2.187 | **5.50×** | 0.0030 / 0.0319 | **10.68×** | 0.9231 |
| Digits (`1,347 × 64`, 10, float32) | 1.028 / 7.506 | **7.30×** | 0.0069 / 0.0399 | **5.82×** | 0.8244 |
| Multiclass (`20,000 × 32`, 4, float32) | 10.012 / 464.199 | **46.36×** | 0.0712 / 0.5283 | **7.42×** | 0.6726 |
| Binary, depth 8 (`20,000 × 16`, 2, float32) | 2.427 / 129.565 | **53.39×** | 0.0313 / 0.1724 | **5.50×** | 0.8494 |
| Wide binary, depth 10 (`8,000 × 128`, 2, float32) | 3.816 / 409.741 | **107.37×** | 0.0551 / 0.3357 | **6.10×** | 0.7850 |

**Large fixtures (Metal fit vs sklearn 1.9.1, warm medians):**

| Dataset (train rows × features, classes, depth) | Fit Metal / sklearn (ms) | Fit speedup (interleaved / warm `startup`) | Metal warm predict (ms / vs sklearn) | Test accuracy |
|---|---:|---:|---:|---:|
| Covertype (`400,000 × 54`, 7, depth 16) | 43.06 / 2,508.8 | **58.3×** / **64.1×** | 0.863 (**18.3×**) | 0.8625 |
| Four classes (`250,000 × 32`, 4, depth 42) | 78.13 / 10,211.9 | **130.7×** / **141.0×** | 0.970 (**38.9×**) | 0.7868 |
| 16 integer levels (`100,000 × 64`, 2, depth 10) | 5.89 / 1,151.4 | **195.6×** / **224.2×** | 0.658 (**13.9×**) | 0.8488 |
| Binary (`100,000 × 32`, 2, depth 8) | 7.14 / 1,558.3 | **218.3×** / **202.7×** | 0.382 (**6.7×**) | 0.8913 |
| Wide binary (`100,000 × 128`, 2, depth 12) | 33.94 / 8,100.4 | **238.6×** / **294.5×** | 1.248 (**8.4×**) | 0.8528 |

**MNIST (`mnist_784`, 60,000 train / 10,000 test, 784 float32 pixels in `[0, 255]`, 10 classes, `random_state=42`):**

| `max_depth` | Nodes / Depth | Fit sklearn (ms) | Fit CPU / GPU / auto (ms) | Fit speedup vs sklearn (`cpu` / `gpu` / `auto`) | Predict 10k `auto` (ms / vs sklearn) | Test accuracy (correct / 10k) |
|---|---:|---:|---:|---:|---:|---:|
| `8` | 505 / 8 | 3,157.00 | 76.06 / 80.21 / 80.14 | **41.51×** / 39.36× / 39.39× | 0.203 (**5.44×**) | 0.8185 (8,185, 0 diffs) |
| `12` | 3,725 / 12 | 4,563.73 | 125.02 / 119.85 / 119.44 | 36.50× / 38.08× / **38.21×** | 0.218 (**5.88×**) | 0.8777 (8,777, 0 diffs) |
| `None` | 7,871 / 50 | 8,353.19 | 253.35 / 228.81 / 228.04 | 32.97× / 36.51× / **36.63×** | 0.323 (**4.77×**) | 0.8759 (8,759, 0 diffs) |

Reproduce MNIST with
`python -m benchmarks.decision_tree_mnist --output results.json`.
Raw M4 Max JSONs:
[small/medium](benchmarks/results/decision-tree-m4-max-2026-12-07.json) ·
[fusion](benchmarks/results/decision-tree-fusion-m4-max-2026-12-07.json) ·
[continuous](benchmarks/results/decision-tree-continuous-m4-max-2026-12-07.json) ·
[metal](benchmarks/results/decision-tree-metal-m4-max-2026-12-07.json) ·
[ablation](benchmarks/results/decision-tree-continuous-ablation-m4-max-2026-12-07.json) ·
[profile](benchmarks/results/decision-tree-continuous-profile-m4-max-2026-12-07.json) ·
[metal query](benchmarks/results/decision-tree-metal-query-tuning-m4-max-2026-12-07.json) ·
[routing](benchmarks/results/decision-tree-routing-m4-max-2026-12-07.json) ·
[startup](benchmarks/results/decision-tree-startup-m4-max-2026-12-07.json) ·
[host load](benchmarks/results/decision-tree-host-load-m4-max-2026-12-07.json) ·
[load transition](benchmarks/results/decision-tree-load-transition-m4-max-2026-12-07.json) ·
[MNIST](benchmarks/results/decision-tree-mnist-m4-max-2026-12-07.json).

### Automatic training under CPU load

For intermediate continuous datasets, `device="auto"` uses recent CPU
activity and the time spent in each native splitter. It samples macOS CPU
counters and subtracts this process's CPU use so its own parallel training
doesn't look like competing work. The first fit can run on CPU while Metal
starts. When Metal is ready, later fits supply timings for both backends.
The policy keeps separate light- and heavy-load histories, compares rolling
medians, and occasionally tries the other backend again. Each call fits
one tree. The process-local history is shared across estimator instances.

After an intermediate fit, `mlxlearn.get_last_backend_event()` reports the
chosen solver, the reason, and the estimated host and external CPU activity.
The timing history excludes CPU fits during Metal startup and the first fit
after a switch, when CPU workers or GPU pipelines may still be warming up.

The host-load benchmark measures the first fit in a fresh process, the
immediate second fit, and a steady median over the last six fits. The
native backends run 24 consecutive fits and sklearn runs eight. Light
workers start after two 250 ms windows at or below 35% host CPU activity.
Heavy workers run alongside 36 scalar compute threads and start after two
windows at or above 90%. All timed fits count, including exploratory fits
and any subsequent changes in ambient load.

Median milliseconds on the M5 Ultra, ordered **cold / immediate repeat /
steady**, with sklearn 1.9.1.

| Load and training shape | Auto | Fused CPU | Forced Metal | sklearn |
|---|---:|---:|---:|---:|
| Light, 25k × 32 | 13.17 / 8.87 / 6.61 | 10.89 / 8.57 / 8.93 | 54.44 / 7.20 / 6.73 | 290.65 / 288.83 / 288.46 |
| Light, 100k × 32 | 25.11 / 19.63 / 12.51 | 23.36 / 17.76 / 19.27 | 59.52 / 13.00 / 12.81 | 1,450.65 / 1,436.63 / 1,430.79 |
| Heavy, 25k × 32 | 66.90 / 9.23 / 10.85 | 14.71 / 9.00 / 11.77 | 88.52 / 9.55 / 10.31 | 888.45 / 853.08 / 882.64 |
| Heavy, 100k × 32 | 47.83 / 26.34 / 43.10 | 52.08 / 27.60 / 56.42 | 89.95 / 28.88 / 50.11 | 4,718.92 / 4,527.66 / 4,555.33 |

In all 19 auto workers, both the cold fit and the immediate repeat used CPU. In the steady
window, all 54 light-load fits used Metal. Under saturation, Metal handled
16 of 30 fits at 25k and 26 of 30 at 100k. Cold auto at 25k under saturation
was much slower than forced CPU. Cold auto includes Metal startup alongside
the CPU split, and the individual forced CPU times there ranged from 14 to
81 ms. Four heavy rounds already had a saturated host before the additional
workers started.

The benchmark retained 1,520 fits across 76 fresh processes. Each backend
had five rounds per condition, except 100k under light load, which had four
when the host stayed above the admission threshold. All 73,728 held-out
labels matched sklearn. All mlxlearn trees, probabilities and leaf IDs
matched the fused CPU reference.
[Raw timings, routes and CPU activity](benchmarks/results/decision-tree-host-load-m5-ultra-2026-12-02.json)

In a single-process check, ambient CPU activity moved from 29% to 100% and
back to 34%. On 25k × 32, the last automatic fit in each phase used Metal,
CPU and Metal, respectively. On 100k × 32, it used Metal in all three
phases. These six decisions matched the faster forced backend. While the
policy rechecked CPU speed, the last six 100k fits under saturation
included four CPU fits and took 36.95 ms at the median, versus 26.82 ms
on forced Metal. The four-minute wait for light conditions expired the old
timings, so the same process learned the recovery choice again.
[Load changes within one process](benchmarks/results/decision-tree-load-transition-m5-ultra-2026-12-02.json)

Reproduce the cold and repeated fits with
`python -m benchmarks.decision_tree_host_load --output results.json`.
Each backend starts in a fresh interpreter. The harness checks CPU activity
before timing and records the selected backend on every fit. To exercise
load changes within one interpreter, run
`python -m benchmarks.decision_tree_load_transition --output transitions.json`.

### Cold and warm training

The default `device="auto"` can train continuous trees on Metal. It estimates
split work from the input shape, tree limits, and a small sample of features
and labels. Large fits can use the GPU immediately. Intermediate fits use the
fused CPU splitter while Metal prepares in the background. Subsequent fits
can switch to Metal as soon as its root pipelines are ready. Small fits stay
on CPU. Automatic prediction uses the fused CPU traversal.

The Metal splitter now discovers the device directly and overlaps pipeline
preparation with the CPU radix presort. Builds with the Xcode Metal compiler
embed a precompiled shader library. Other builds compile the same shaders at
runtime. Each process reuses its pipelines across estimator instances. When
an intermediate CPU fit returns, its model is ready to use, and process
shutdown will wait for any remaining Metal preparation.

The startup benchmark below measured the preceding size- and readiness-based
policy on an Apple M5 Ultra with sklearn 1.9.1. Each pair gives median public
**first fit / immediate second fit** times in milliseconds on fresh
estimators. Five independent interpreter launches per backend and dataset
give 175 processes. Each worker loads its inputs and imports the estimator
before timing. Cold fits include lazy runtime initialization. The macOS and
driver caches persist across processes.

| Training data (rows × features) | Auto | Explicit Metal | Fused CPU | sklearn | Previous Metal, cold |
|---|---:|---:|---:|---:|---:|
| Binary 2k × 16 | 3.3 / 1.5 | 88.0 / 2.7 | 7.3 / 2.2 | 11.6 / 8.5 | 147.5 |
| Binary 25k × 32 | 22.7 / 9.8 | 95.1 / 10.3 | 21.7 / 9.5 | 426.8 / 428.9 | 153.4 |
| Binary 100k × 32 | 39.7 / 35.8 | 103.6 / 26.3 | 37.4 / 33.7 | 2,453.6 / 2,482.9 | 150.8 |
| Wide binary 100k × 128 | 162.1 / 74.4 | 159.7 / 69.5 | 200.4 / 187.4 | 11,505.5 / 11,530.1 | 215.9 |
| Four classes 250k × 32 | 219.3 / 150.1 | 210.8 / 146.7 | 308.6 / 299.6 | 9,858.1 / 9,619.3 | 232.7 |
| Covertype 400k × 54 | 146.8 / 78.4 | 146.8 / 77.6 | 164.3 / 141.8 | 2,385.4 / 2,375.7 | 177.2 |
| 16 integer levels 100k × 64 | 57.5 / 17.1 | 57.4 / 16.8 | 60.9 / 55.3 | 1,101.8 / 1,102.7 | 81.3 |

Explicit Metal cut first-fit time by **9.4–40.4%** against the preceding Metal
version. Cold `auto` chose the backend with the faster explicit median for
each dataset. All mlxlearn implementations produced identical trees, leaf
IDs, probabilities and labels. All 781,076 held-out labels matched sklearn.
The JSON includes raw times, fit routes, CPU utilization and fingerprints.
[Cold and warm benchmark results](benchmarks/results/decision-tree-startup-m5-ultra-2026-12-02.json)

On both intermediate shapes (25k × 32 and 100k × 32), all five runs still
used CPU for their immediate second and third fits. After GPU preparation,
the 100k-row fit took **25.50 ms** against **33.65 ms** for warm CPU.
At 25k rows, GPU-ready auto took **11.17 ms** against **9.51 ms** for CPU.
The host reported full CPU utilization during that case.

A separate five-round repeat on the same two datasets measured median host
CPU utilization of 20% and 55%, respectively. GPU-ready auto took **6.63 ms**
against **7.95 ms** on CPU at 25k rows, and **14.81 ms** against **22.11 ms**
at 100k. All five 100k-row runs switched to Metal on the third fit. The
25k-row result shows how close the crossover can be on a shared machine.
[Intermediate-size repeat, including fit routes](benchmarks/results/decision-tree-startup-intermediate-m5-ultra-2026-12-02.json)

Run `python -m benchmarks.decision_tree_startup --output results.json` to
repeat the comparison. In the separate warm routing sweep used to develop
the policy, auto selected the faster median backend on 25 of 28 workloads,
including all five held-out configurations.
[Warm routing measurements](benchmarks/results/decision-tree-routing-m5-ultra-2026-12-01.json)

### Metal on larger datasets

To use the Metal kernels for both fitting and prediction, set the device when
fitting the estimator. The fitted tree remembers the policy.

```python
from mlxlearn import config_context
from mlxlearn.tree import DecisionTreeClassifier

with config_context(device="gpu"):
    tree = DecisionTreeClassifier(max_depth=10, random_state=42).fit(X_train, y_train)
labels = tree.predict(X_test)
```

On the three continuous datasets below, the original Metal splitter spent
**72–89%** of native fit time on the CPU partitioning and scoring one pair of
children at a time. On the 250,000-row multiclass case that took **223 ms** of
a **251 ms** fit. The GPU was active for **5.44 ms**.
[Native phase profile](benchmarks/results/decision-tree-continuous-profile-m5-ultra-2026-12-01.json)

The splitter collects independent nodes at each depth. A fused Metal kernel
partitions sorted columns, computes class counts, and scores thresholds for
both children. The CPU partitions larger branches concurrently and checks
competitive scores in double precision. A node with tied winners waits for
the original seeded depth-first traversal. Large feature matrices use a
blocked presort that reads contiguous chunks from the training rows.

For small integer domains, a separate Metal kernel verifies and packs feature
values while accumulating exact class histograms. Prediction on an explicitly
GPU-fitted tree validates the inputs, traverses the tree and writes a shared
output in one synchronized call.

The earlier splitter benchmark measured median public `fit` times on an Apple
M5 Ultra with float32 inputs and sklearn 1.9.1. Eight timed rounds rotated
the four implementations after a separate initialization round. Every fit used
a fresh estimator and included validation, GPU dispatch and synchronization.

| Dataset | Train rows × features | Tuned Metal (ms) | Previous Metal (ms) | Fused CPU (ms) | sklearn (ms) | Tuned vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| Binary, depth 8 | 100,000 × 32 | 13.17 | 17.49 | 16.08 | 1,419.49 | 1.22× |
| Wide binary, depth 12 | 100,000 × 128 | 37.72 | 119.01 | 112.19 | 7,090.02 | 2.97× |
| Four classes, depth 42 | 250,000 × 32 | 126.38 | 255.35 | 248.85 | 8,863.92 | 1.97× |
| Covertype, depth 16 | 400,000 × 54 | 70.34 | 145.53 | 127.50 | 2,362.90 | 1.81× |
| 16 integer levels, depth 10 | 100,000 × 64 | 21.50 | 19.71 | 50.39 | 1,104.87 | 2.34× |

Metal won all eight rounds against fused CPU on each of the three continuous
datasets. Repeating those comparisons with a second data seed gave speedups
of **1.67×**, **2.88×**, and **2.05×** respectively. The CPU and both
Metal versions produced identical trees, class
probabilities and leaf IDs. All four classifiers agreed on **770,836**
held-out predictions.
[Full timings, accuracy and second seed](benchmarks/results/decision-tree-continuous-m5-ultra-2026-12-01.json)

A paired native test kept the new scheduling and presort in both builds and
changed only where the eligible descendant batches ran. Moving those batches
to Metal sped up the wide fit **1.26×**, multiclass **1.13×**, and Covertype
**1.11×**. The shallow binary fit took **9.95 ms** with Metal descendants
and **9.80 ms** with CPU descendants.
[Descendant kernel comparison](benchmarks/results/decision-tree-continuous-ablation-m5-ultra-2026-12-01.json)

Run `python -m benchmarks.decision_tree_continuous --output results.json` to
reproduce the earlier splitter comparison. Use `config_context(device="gpu")`
at fit time to select both the Metal splitter and Metal prediction.
[Supported options](docs/support_matrix.md#decision-trees) ·
[Metal prediction benchmarks](benchmarks/results/decision-tree-metal-m5-ultra-2026-12-01.json)

### Fused CPU kernels

On an Apple M5 Ultra, fused CPU kernels sped up training **1.31–1.86×**
and the first batch prediction **1.57–4.31×** over the previous mlxlearn
tree. Both builds produced identical fitted trees and class probabilities.
All three classifiers agreed on every one of the 25,169 held-out labels.

| Dataset (train rows × features) | Test rows | Fit vs previous | Predict vs previous | Fit vs sklearn 1.9.1 | Predict vs sklearn 1.9.1 |
|---|---:|---:|---:|---:|---:|
| Digits (1,347 × 64) | 450 | 1.31× | 1.63× | 4.44× | 4.15× |
| Breast cancer, float64 input (426 × 30) | 143 | 1.33× | 1.57× | 4.50× | 5.70× |
| Binary, depth 8 (20,000 × 16) | 8,192 | 1.86× | 4.31× | 29.47× | 9.20× |
| Four-class, unrestricted depth (20,000 × 32) | 8,192 | 1.44× | 1.85× | 20.83× | 6.41× |
| Binary, depth 10 (8,000 × 128) | 8,192 | 1.80× | 2.99× | 28.52× | 7.61× |

Each speedup is a ratio of median wall times over 12 rounds, rotating all six
execution orders on the same data. Prediction measures the first public call
after each fit. Repeated predictions on the same batches sped up **1.41–4.90×**
over the previous build. Reproduce the comparison from the repository root
with `python -m benchmarks.decision_tree_fusion`.
[Raw timings and accuracy](benchmarks/results/decision-tree-fusion-m5-ultra-2026-12-01.json)

During training, each worker sorts a feature and scores its root splits.
At deeper nodes, it partitions the sorted column and scores the resulting
children while their data is still in cache. The two working buffers use
16 bytes per training row per feature. During prediction, a native kernel
validates each block of coordinates, walks up to eight independent rows
together, and writes fixed-width labels directly to the output.

The fit benchmark covers dense, finite, unweighted, single-output data and
the best Gini split over all features. Nonuniform sample or class weights
train on the native forest splitter, which follows scikit-learn's rounding,
and can use fused prediction.
[Supported options](docs/support_matrix.md#decision-trees)

## Random forest classification

```python
from mlxlearn.ensemble import RandomForestClassifier

forest = RandomForestClassifier(n_estimators=100, criterion="entropy", random_state=42)
forest.fit(X_train, y_train)          # dense with NaN, SciPy sparse, or multi-output y
proba = forest.predict_proba(X_test)  # one array per output when y has several
```

Bootstrap sampling and split selection follow the installed scikit-learn
version. Dense, finite, single-output Gini forests can use specialized CPU
and Metal engines. Entropy, log loss, missing values, sparse inputs,
multi-output targets and fractional tree weights use a multithreaded native
CPU splitter. See the [support matrix](docs/support_matrix.md#random-forests)
for weight handling, warm starts and version differences.

On MNIST with unlimited depth, [hybrid scheduling and training changes](benchmarks/results/forest-training-m4-max-2026-12-12/README.md)
reduced median RandomForest fit time by 28% for 16 trees, 21% for 32 trees
and 9% for 200 trees on an M4 Max. At 100 trees the change was under 1%.

**Entropy, missing values, sparse inputs and multi-output targets** (idle Apple
M4 Max, 16 CPU cores; scikit-learn 1.9.0; 100 trees; median of five warm runs;
mlx-learn `predict_proba` includes compiling the query plan). Probabilities match
scikit-learn's to within `1e-15` in every case.

| Case (train rows × features) | Fit mlx-learn / sklearn all cores / sklearn 1 core (ms) | Fit speedup (all cores / 1 core) | `predict_proba` 10k rows mlx-learn / sklearn (ms) |
|---|---:|---:|---:|
| Entropy, binary, depth 8 (`20,000 × 16`) | 45.7 / 272.2 / 2,627.4 | **6.0×** / 57.5× | 0.7 / 15.9 |
| Entropy, 4 classes (`20,000 × 32`) | 129.5 / 539.3 / 5,476.6 | **4.2×** / 42.3× | 2.5 / 15.7 |
| Entropy, digits (`1,350 × 64`) | 4.8 / 65.8 / 138.7 | **13.6×** / 28.6× | 0.4 / 13.9 |
| Entropy, 16 integer levels, depth 10 (`100,000 × 64`) | 107.0 / 911.3 / 10,465.8 | **8.5×** / 97.8× | 2.8 / 13.4 |
| Gini, 10% missing (`20,000 × 16`) | 116.3 / 365.9 / 3,700.3 | **3.1×** / 31.8× | 5.8 / 16.5 |
| Entropy, 10% missing, 4 classes (`20,000 × 32`) | 160.8 / 763.8 / 7,626.4 | **4.7×** / 47.4× | 5.9 / 13.2 |
| Gini, sparse CSR at 1% density (`20,000 × 2,000`) | 194.1 / 466.9 / 5,094.3 | **2.4×** / 26.2× | 8.8 / 34.0 |
| Gini, three outputs (`20,000 × 32`) | 174.3 / 552.0 / 5,433.9 | **3.2×** / 31.2× | 17.0 / 28.5 |

The sparse forest's trees are deep (training paths average 145 splits) and
lopsided. Its CSR queries, and dense queries on the same rows (7.7 ms against
scikit-learn's 42.7 ms), walk a preorder copy of each tree that stores the
child most rows take right after its parent.

Reproduce with `python -m benchmarks.random_forest_general --repeats 5 --output results.json`.
[Raw M4 Max JSON](benchmarks/results/random-forest-general-m4-max-2026-12-10.json) ·
[deep-tree speedups](docs/random-forest-deep-trees-2026-12-10.md).

## Extremely randomized trees

```python
from mlxlearn.ensemble import ExtraTreesClassifier

forest = ExtraTreesClassifier(n_estimators=100, random_state=42)
forest.fit(X_train, y_train)
labels = forest.predict(X_test)
probabilities = forest.predict_proba(X_test)
```

Each tree uses the full training set by default. At each node, the splitter
draws a threshold for each sampled nonconstant feature and keeps the best
valid split. Set `bootstrap=True` to sample rows with replacement or use
out-of-bag scoring. Both classifiers share [forest options and prediction
kernels](docs/support_matrix.md#random-forests). On eligible dense data with
integer feature values in [0, 255], automatic mode can train trees on Metal
and the CPU together. Other supported inputs use the multithreaded CPU
splitter. Both classifiers can use Metal for large dense prediction batches.

**MNIST, 100 trees on an Apple M4 Max.** Automatic mode matched every
scikit-learn 1.9.1 label on the 10,000 test images at each depth. Times
are medians of five fits on 60,000 images and nine warm predictions, in
milliseconds. The scikit-learn baseline used all 16 cores.

| Depth | Accuracy | Fit mlx-learn / sklearn | Fit speedup | Predict mlx-learn / sklearn | Predict speedup |
|---|---:|---:|---:|---:|---:|
| 8 | 92.18% | 32.3 / 779.8 | 24.12× | 1.21 / 16.63 | 13.69× |
| 12 | 95.51% | 84.0 / 1,517.1 | 18.06× | 2.64 / 32.94 | 12.49× |
| Unlimited | 97.23% | 216.1 / 2,153.6 | 9.96× | 4.33 / 34.61 | 7.99× |

Automatic mode trained with Metal and CPU workers at all three depths.
Prediction used the CPU at depth 8 and Metal at the two deeper settings.
In a separate [unlimited-depth comparison](benchmarks/results/extra-trees-mnist-m4-max-2026-12-12/README.md),
12 alternating pairs measured 135.04 ms for mlx-learn and 1,359.82 ms
for scikit-learn, a **10.07×** speedup. A 21-fit run measured **10.04×**.
Across four runs the speedup ranged from 9.96× to 10.07×. All 2,050,662
nodes matched scikit-learn in the tree-by-tree check.

The [forest review benchmarks](benchmarks/results/forest-review-m4-max-2026-12-12/README.md)
compare both classifiers on the same MNIST trees. CPU query setup took
50% less time for ExtraTrees and 45% less time for RandomForest.

Earlier measurements cover the [initial rebuild](benchmarks/results/extra-trees-training-m4-max-2026-12-12/README.md),
[hybrid scheduling](benchmarks/results/forest-training-m4-max-2026-12-12/README.md)
and [byte conversion for both forests](benchmarks/results/forest-byte-training-m4-max-2026-12-12/README.md).

```sh
python -m benchmarks.random_forest_mnist --estimator extra-trees --include-gpu --skip-sk1 --repeats 5 --predict-repeats 9
```

## Decision tree regression

```python
from mlxlearn.tree import DecisionTreeRegressor

tree = DecisionTreeRegressor(random_state=42).fit(X_train, y_train)
predictions = tree.predict(X_test)
```

The standalone regressor uses the native CPU splitter and packed prediction
engine. It supports dense inputs with missing values, finite SciPy sparse
inputs, sample weights, and single- or multi-output targets.
[Support matrix](docs/support_matrix.md#decision-tree-regression)

## Forest regression

```python
from mlxlearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

forest = RandomForestRegressor(n_estimators=100, random_state=42)
forest.fit(X_train, y_train)          # dense with NaN, SciPy sparse, or multi-output y
predictions = forest.predict(X_test)  # the mean of the trees' leaf values
```

Both regressors train with `criterion="squared_error"` and build the same
trees as the installed scikit-learn, node for node: structure, thresholds,
impurities, node weights and node means are equal bit for bit. A regression
tree sums `sample_weight * y`, which rounds, so scikit-learn's splits and leaf
means depend on the order in which it visits samples. The native builder keeps
that order, unless every sum is exact, and the fused multiply-adds of
scikit-learn's compiled criterion.
`predict` equals scikit-learn's result bit for bit when scikit-learn runs one
job. Training and prediction run on the CPU, with one thread per tree. See the
[support matrix](docs/support_matrix.md#forest-regressors) for options, version
differences and what is unsupported.

**100 trees on an idle Apple M4 Max** (16 CPU cores; scikit-learn 1.9.1; median
of three rounds, with the two libraries timed in turn; `predict` on 10,000 rows,
20,000 for the 100,000-row cases and 100 for diabetes, including compiling the
mlx-learn query plan). Every tree matched scikit-learn's in every case.
All-core ratios vary by about 10% from run to run.

| RandomForestRegressor (train rows × features) | Fit mlx-learn / sklearn all cores / sklearn 1 core (ms) | Fit speedup (all cores / 1 core) | `predict` mlx-learn / sklearn (ms) |
|---|---:|---:|---:|
| Continuous features (`20,000 × 16`) | 140.5 / 1,097.0 / 10,741.3 | **7.81×** / 76.4× | 12.1 / 29.4 |
| Continuous features (`20,000 × 64`) | 546.5 / 4,413.4 / 41,354.7 | **8.08×** / 75.7× | 10.3 / 16.7 |
| Depth 8 (`100,000 × 16`) | 683.0 / 4,184.8 / 43,225.8 | **6.13×** / 63.3× | 1.7 / 15.8 |
| 16 integer levels, depth 10 (`100,000 × 32`) | 1,213.1 / 3,210.2 / 36,938.0 | **2.65×** / 30.4× | 2.6 / 27.8 |
| Integer targets (`20,000 × 16`) | 114.3 / 948.9 / 10,656.2 | **8.31×** / 93.3× | 10.0 / 24.3 |
| 10% missing (`20,000 × 16`) | 272.2 / 1,131.0 / 11,692.3 | **4.15×** / 43.0× | 11.2 / 25.0 |
| Sparse CSR at 2% density (`20,000 × 500`) | 2,328.3 / 7,269.2 / 70,307.6 | **3.12×** / 30.2× | 11.1 / 28.1 |
| Three outputs (`20,000 × 16`) | 156.5 / 959.8 / 11,177.4 | **6.13×** / 71.4× | 10.1 / 16.6 |
| Diabetes (`342 × 10`) | 2.3 / 35.1 / 69.7 | **14.93×** / 29.7× | 0.8 / 12.8 |

| ExtraTreesRegressor (train rows × features) | Fit mlx-learn / sklearn all cores / sklearn 1 core (ms) | Fit speedup (all cores / 1 core) | `predict` mlx-learn / sklearn (ms) |
|---|---:|---:|---:|
| Continuous features (`20,000 × 16`) | 194.0 / 429.1 / 4,226.9 | **2.21×** / 21.8× | 13.9 / 28.6 |
| Continuous features (`20,000 × 64`) | 687.0 / 1,814.3 / 15,174.3 | **2.64×** / 22.1× | 13.8 / 31.6 |
| Depth 8 (`100,000 × 16`) | 177.8 / 571.0 / 6,238.3 | **3.21×** / 35.1× | 1.7 / 16.8 |
| 16 integer levels, depth 10 (`100,000 × 32`) | 456.9 / 1,499.8 / 15,961.5 | **3.28×** / 34.9× | 3.0 / 14.3 |
| Integer targets (`20,000 × 16`) | 144.7 / 455.1 / 4,146.8 | **3.14×** / 28.7× | 12.2 / 31.6 |
| 10% missing (`20,000 × 16`) | 203.1 / 502.2 / 4,720.5 | **2.47×** / 23.2× | 13.7 / 32.1 |
| Sparse CSR at 2% density (`20,000 × 500`) | 3,110.3 / 12,032.6 / 102,393.4 | **3.87×** / 32.9× | 15.3 / 36.8 |
| Three outputs (`20,000 × 16`) | 208.1 / 427.9 / 4,569.0 | **2.06×** / 22.0× | 14.6 / 28.1 |
| Diabetes (`342 × 10`) | 2.5 / 20.8 / 47.3 | **8.20×** / 18.6× | 0.6 / 16.3 |

Keeping scikit-learn's order does not mean repeating its work. A feature whose
values in a node are all distinct has only one ascending order, so random
forests read it from lists sorted once per fit. Integer targets with integer
weights sum exactly in any order, so those fits skip the order and use
histograms. Where the order does matter, exact replicas of scikit-learn's
introsort (for tied values) and of its partition (for extra trees) run faster
than the originals. Extra trees on float targets, which replay scikit-learn's
partition for every candidate split, and random forests on features with few
distinct values, which replay its sort at every node, gain the least.

Reproduce with `python -m benchmarks.forest_regression --repeats 3 --output results.json`.
[Raw M4 Max JSON](benchmarks/results/forest-regression-m4-max-2026-12-15.json).

### Faster trees for float targets

Those two cases can trade the bit-identical trees for speed. With
`exact_parity=False` the builder adds `sample_weight * y` in any order, as it
adds class counts for the classifiers:

```python
import mlxlearn
from mlxlearn.ensemble import ExtraTreesRegressor

with mlxlearn.config_context(exact_parity=False):
    forest = ExtraTreesRegressor(n_estimators=100).fit(X_train, y_train)
```

Random forests then use histograms for features with few distinct values and
read presorted lists without replaying scikit-learn's sort of tied values.
Extra trees score each random threshold with comparison masks instead of
replaying scikit-learn's partition. The trees match scikit-learn's
statistically rather than bit for bit: where two candidate splits score the
same to within rounding, either may win, and the random draws in the rest of
the tree follow from that choice. Every split is still the best of its
candidates up to rounding, and held-out R² stays within scikit-learn's own
seed-to-seed spread. No input is guaranteed to give scikit-learn's trees in
this mode, integer targets and sparse input included; keep the default for
that. A fit of a single tree also depends on the number of threads (`n_jobs`,
or the core count), because each thread's subtrees get their own random draws.
The setting is read when a fit starts and, like every mlx-learn setting,
belongs to the current thread: fits that joblib runs in other threads or
processes use the default. `patch_sklearn()` does not replace scikit-learn's
forests, so the setting applies to the classes imported from
`mlxlearn.ensemble`.

**100 trees on the same M4 Max, both modes.** Each case ran in its own process
after 45 seconds idle; within a case the exact mode, `exact_parity=False` and
scikit-learn 1.9.1 on all 16 cores were timed in turn (median of three rounds).
R² is on the held-out query rows.

| RandomForestRegressor (train rows × features) | Fit exact / order-free / sklearn all cores (ms) | Speedup over sklearn, exact → order-free | Held-out R² order-free / sklearn |
|---|---:|---:|---:|
| Continuous features (`20,000 × 16`) | 132.7 / 116.2 / 970.4 | 7.31× → **8.35×** | 0.9215 / 0.9215 |
| Continuous features (`20,000 × 64`) | 455.7 / 379.2 / 3,819.9 | 8.38× → **10.07×** | 0.9038 / 0.9038 |
| Depth 8 (`100,000 × 16`) | 597.3 / 280.7 / 3,742.7 | 6.27× → **13.34×** | 0.8591 / 0.8591 |
| 16 integer levels, depth 10 (`100,000 × 32`) | 1,218.8 / 436.9 / 3,197.8 | 2.62× → **7.32×** | 0.9181 / 0.9181 |
| 10% missing (`20,000 × 16`) | 275.9 / 224.9 / 1,231.0 | 4.46× → **5.47×** | 0.8097 / 0.8094 |
| Three outputs (`20,000 × 16`) | 168.0 / 143.3 / 985.8 | 5.87× → **6.88×** | 0.6294 / 0.6294 |

| ExtraTreesRegressor (train rows × features) | Fit exact / order-free / sklearn all cores (ms) | Speedup over sklearn, exact → order-free | Held-out R² order-free / sklearn |
|---|---:|---:|---:|
| Continuous features (`20,000 × 16`) | 175.2 / 124.2 / 413.8 | 2.36× → **3.33×** | 0.9302 / 0.9302 |
| Continuous features (`20,000 × 64`) | 652.2 / 438.3 / 1,683.4 | 2.58× → **3.84×** | 0.9167 / 0.9167 |
| Depth 8 (`100,000 × 16`) | 167.3 / 110.4 / 527.5 | 3.15× → **4.78×** | 0.8482 / 0.8482 |
| 16 integer levels, depth 10 (`100,000 × 32`) | 414.6 / 278.4 / 1,381.9 | 3.33× → **4.96×** | 0.9213 / 0.9213 |
| 10% missing (`20,000 × 16`) | 221.1 / 189.1 / 504.6 | 2.28× → **2.67×** | 0.8082 / 0.8082 |
| Three outputs (`20,000 × 16`) | 229.9 / 170.7 / 453.6 | 1.97× → **2.66×** | 0.5957 / 0.5957 |

The integer-target, sparse and diabetes cases (diabetes targets are integers)
built scikit-learn's trees in both modes, in about the same time. The
benchmark reports both modes; reproduce one case with
`python -m benchmarks.forest_regression --estimator extra-trees --case continuous --repeats 3 --skip-sk1`.
(Run back to back, the later cases slowed down as the laptop warmed up, hence
one process per case.) [Raw JSON](benchmarks/results/forest-regression-order-free-m4-max-2026-12-15.json).

## Recent benchmark highlights

- **Dense regression (0.1.9).** On an M4 Max, cold `LinearRegression` fits ran
  5.35–17.10× as fast across five workloads. On a 65,536 × 512 correlated
  float32 design with `device="gpu"`, cold `Lasso` and `ElasticNet` fits ran
  5.39× and 5.27× as fast, respectively, and warm fits ran about 9× as fast.
  These ratios compare fit times with stock scikit-learn 1.9.1. The reports
  include setup time and results for smaller workloads.
  [LinearRegression and coordinate-descent timings](docs/linear-family-forced-metal-performance.md) ·
  [Ridge timings](docs/ridge-native-gram-performance.md)
- **Cost-based revival (0.1.8).** Set `revival="cost"` on `EMeans` or `OMeans` to
  move centroids that contribute little to the fit and split elongated clusters.
  The default is `revival="mass"`. Across five embedding datasets at 16,384
  centroids on an M4 Max, cost-based revival reduced held-out mean squared error
  in 45 of 45 `EMeans` comparisons and 55 of 60 `OMeans` comparisons. One-epoch
  fits took 6–11% longer for `EMeans` (M4 Max and M5 Ultra) and 14–18% longer
  for `OMeans` (M5 Ultra).
  [E-means measurements](benchmarks/experiments/emeans-cost-revival-2026-11-24/README.md) ·
  [O-means measurements](benchmarks/experiments/omeans-cost-revival-2026-11-24/README.md)
- **Radius neighbors (0.1.7).** On an M4 Max, repeated radius searches were
  4.42× faster than scikit-learn across 28 workloads, and repeated radius
  predictions were 3.51× faster across 12 workloads (geometric means).
  Including fit and the first call, the speedups were 1.07× for search and
  0.54× for prediction. [Benchmark results](docs/radius-neighbors-2026-11-22.md#8-reusing-the-knn-and-clustering-optimizations)
- **K-means++ seeding on the GPU (0.1.6).** `KMeans(init="k-means++")` now
  chooses its starting centers with a Metal screen, and for a given
  `random_state` it selects the same rows as `sklearn.cluster.kmeans_plusplus`.
  On MNIST (60,000 × 784, M4 Max) seeding 8,192 centers takes **5.4 s instead
  of 217 s**, and the default fit at 1,024 to 8,192 centers takes **1.4–7.0 s
  instead of 27–219 s**, with the same iterations and inertia.
  [K-means++ initialization](docs/k-means.md#k-means-initialization)
- **O-means against e-means (0.1.5).** Over 18 datasets and three seeds, `OMeans`
  reached `EMeans`' held-out error **4.44× faster in float32 and 3.55× in
  BF16** on an M5 Ultra, and **4.13× and 3.96×** on an M4 Max, as geometric
  means. At ten million rows and 65,536 centroids it was **8.8×** faster in
  float32 on the M5 Ultra. It compares each row with a median 11% of the
  centroids, and its held-out error at the same epochs stays within −1.14%
  to +0.36% of `EMeans`'.
  [M5 Ultra report](docs/o-means-benchmarks-2026-11-18.md) ·
  [M4 Max report](docs/o-means-benchmarks-m4-max-2026-11-19.md)
- **O-means on the MNIST family (0.1.5).** On three 60,000 × 784 datasets, an
  `OMeans` fit at 4,096 to 8,192 centroids takes **150–242 ms** on an M4 Max,
  against 107–223 s for scikit-learn's `KMeans`, with held-out error within
  1% of it. Against `EMeans` this small data gains 1.4× in training at 4,096
  centroids and 2.0–2.3× at 8,192.
  [MNIST-family results](#mnist-fashion-mnist-and-kannada-mnist)

## 0.1.4 benchmark highlights

- **E-means against Lloyd at 25 iterations.** The 0.1.3 benchmark gave both
  methods the same two or three passes. The new comparison adopts the paper's
  25-iteration Lloyd reference for held-out mean squared error. On four
  datasets with 10 million vectors and 65,536 centers each, e-means ran
  **6.58–9.49× as fast** in two or three epochs, with test MSE within 0.28%
  of Lloyd. Both methods started from identical centers and timed final
  labeling and inertia. The results use one seed and preset whole epochs on
  M4 Max. [E-means paper](https://arxiv.org/abs/2611.09501) ·
  [Full Lloyd-25 benchmark](docs/k-means-lloyd25-streaming-assignment-2026-11-17.md)
- **Faster Metal clustering.** Streaming FP32 assignment on M4 Max cut
  fixed-center assignment on 10 million DEEP vectors from **22.88 to 14.77 s**.
  A two-update Lloyd fit with final labeling fell from **115.56 to 55.67 s**,
  with identical labels and inertia. In the four-dataset comparison run in the
  same session, e-means fits were **1.06–1.53× as fast** as with the previous
  assignment kernel. Lloyd can also reuse labels that its center-separation
  bound certifies. [Full clustering benchmark](docs/clustering-assignment-2026-11-17.md) ·
  [Four-dataset kernel comparison](docs/k-means-lloyd25-streaming-assignment-2026-11-17.md#change-from-the-earlier-campaign)
- **Faster RBF SVC fitting.** The native solver caches kernel rows across
  working sets when the full Gram matrix exceeds `cache_size`. At **200 MiB**
  on M4 Max, standard MNIST fit time fell from **9.09 to 3.59 s (2.53×)** and
  Fashion-MNIST from **10.29 to 4.59 s (2.24×)** against the previous solver.
  On standard MNIST, accuracy was **97.92%** and all 450,000 decision scores
  matched the previous build. [Full SVC benchmark](docs/svc-row-cache-2026-11-17.md)

## E-means clustering

Version 0.1.3 includes [e-means](https://arxiv.org/abs/2611.09501),
with Metal assignment and update kernels for Apple Silicon:

```python
from mlxlearn.cluster import EMeans

model = EMeans(n_clusters=4096, max_iter=3, random_state=10).fit(X_train)
labels = model.predict(X_test)
```

It supports the published recipe, a separately specified Faiss recipe,
last-epoch means, slow EMA, and spherical clustering. See the
[implementation guide](docs/e-means.md) and [reproducible paper-data benchmarks](benchmarks/e_means/README.md).
Measured results are in the [M4 Max benchmark report](docs/e-means-benchmarks-2026-11-14.md).
The [direct Faiss e-means comparison](docs/e-means-faiss-comparison-2026-11-14.md)
measures runtime, process memory, and held-out quality with matched Faiss recipes.
`precision="bfloat16"` enables native BF16 Metal assignment with float32
accumulation and state, plus the Faiss BF16 statistics semantics. The
[optimization and H100 protocol report](docs/e-means-h100-protocol-2026-11-14.md)
compares it with a matched Metal GEMM baseline and documents the limits of
comparison with published H100 times.
The subsequent [hardware-gap investigation](docs/e-means-gap-investigation-2026-11-14.md)
separates arithmetic throughput from implementation overhead and compares further
optimizations against a frozen native-BF16 implementation in fresh paired runs.
The [five-dataset 10M-vector comparison](docs/e-means-10m-comparison-2026-11-14.md)
measures matched FP32 Metal and original Faiss CPU runs: Metal is 3.98–18.95×
faster, with test-MSE differences within 0.061% in this single-seed campaign.
`EMeans` is an explicit estimator; it does not replace sklearn's `KMeans` through patching.

For full-batch Lloyd clustering, [Metal `KMeans`](docs/k-means.md) is available
through `from mlxlearn.cluster import KMeans`. It supports dense FP32 training,
explicit, random or k-means++ initialization, multiple restarts, and final
nearest-centroid labels and inertia. Use the direct estimator; it is not part
of `patch_sklearn()`. Since 0.1.6 its k-means++ initialization runs on the
GPU and selects the same centers as scikit-learn's helper for a given
`random_state`; see [K-means++ initialization](docs/k-means.md#k-means-initialization).

The [0.1.3 equal-pass comparison](docs/k-means-10m-comparison-2026-11-15.md)
reports runtime, peak fit memory, and test MSE for four methods on five
10M-vector datasets.

## O-means clustering

Version 0.1.5 adds [`OMeans`](docs/o-means.md) for clustering with many
centroids. During two-level training, each row is compared with the
centroids of a few nearby coarse cells, covering 6–25% of the centroids on
the measured embedding datasets. The estimator follows the
[o-means post](https://owlgebra.ai/blog/o-means/) with separate Metal kernels.

```python
from mlxlearn.cluster import OMeans

model = OMeans(n_clusters=16384, max_iter=2, random_state=10).fit(X_train)
```

Against `EMeans(recipe="faiss")` with the same batch law, seed and starting
centroids, over 18 datasets and three seeds. Each entry is a geometric mean of
e-means' fit time divided by o-means'.

| | M5 Ultra, float32 | M5 Ultra, BF16 | M4 Max, float32 | M4 Max, BF16 |
|---|---:|---:|---:|---:|
| Time to `EMeans`' held-out error | **4.44×** | **3.55×** | **4.13×** | **3.96×** |
| Same epochs | 4.44× | 3.42× | 4.20× | 3.90× |
| Time to `EMeans`' error, 10M rows and 65,536 centroids | **8.8×** | **5.9×** | **7.3×** | **7.0×** |

- **Range:** 1.6–10.4× across datasets on M5 Ultra and 1.5–8.0× on M4 Max. The
  gain grows with the number of centroids and is smallest on unnormalized
  GloVe-200, whose cells come out uneven.
- **Quality:** at the same epochs, held-out error is −1.14% to +0.10% of
  `EMeans`' at one epoch and −0.17% to +0.36% at two. O-means needs 2 to 2.5
  epochs to match `EMeans`' two-epoch error.
- **Method:** the M5 Ultra campaign timed one configuration after another, with
  every call at nominal thermal pressure. The M4 Max is a laptop whose GPU
  throttles under sustained load, which slows the full search more than the
  two-level search, so its campaign timed all configurations in turn.
- **Routing:** On M1 Ultra, M4 Max, and M5 Ultra, `assignment="auto"`
  can select the two-level search from 4,224 centroids, or from 2,176
  with 512 features or more. On M1 Ultra and M5 Ultra, fits shorter than two
  epochs keep the full search from 2,176 to 4,223 centroids at 512 features or
  more, where one-epoch fits on M5 Ultra were measured slower than `EMeans`.
  It returns to the full search when a fit's cells turn out too uneven to
  save comparisons. Final labels, `predict` and `score` always use a full
  search.

See the [implementation guide](docs/o-means.md) and the benchmark reports for
[M5 Ultra](docs/o-means-benchmarks-2026-11-18.md) and
[M4 Max](docs/o-means-benchmarks-m4-max-2026-11-19.md). Results on the much
smaller [MNIST family](#mnist-fashion-mnist-and-kannada-mnist) are below.

## Requirements

- macOS on Apple silicon (arm64)
- Python 3.10 – 3.13
- scikit-learn ≥ 1.7, MLX ≥ 0.29

Python 3.10 is supported with scikit-learn 1.7.x; scikit-learn 1.8+ requires Python ≥ 3.11.
CI tests only valid pairs — see [`docs/support_matrix.md`](docs/support_matrix.md).

## Install

```bash
pip install mlx-learn
```

Version `0.1.13` provides Apple silicon wheels for Python 3.10–3.13 with Metal
and C++ CPU extensions. Source builds can also include these optional extensions.
The KNN CPU extension handles small workloads and is compiled at build time;
fitting or querying never invokes the C++ compiler. A compatible wheel includes
the extensions built into it.
Without a compiler or CPU extension, the certified portable CPU implementation
remains available with the same ordering contract; native-build benchmark timings
do not describe that fallback's performance.

The CPU module uses the full CPython C API, so wheels containing it target a
specific Python minor version. The Metal component itself retains its stable
`abi3` interface. Installing a compatible prebuilt wheel needs no compiler.

## Import-order semantics

Patching replaces attributes **on scikit-learn modules**. Attribute access
(`sklearn.svm.SVC`) therefore resolves to the mlxlearn class whether `import sklearn`
happened before or after `patch_sklearn()`.

Symbols captured *before* patching are local bindings and cannot be rebound:

```python
from sklearn.svm import SVC     # binds the stock class into your namespace
patch_sklearn()                 # cannot reach back and change SVC
SVC()                           # still the stock class
```

That is Python name binding, not a bug in mlxlearn. **The supported pattern is patch-first.**
`patch_sklearn()` is idempotent, and `unpatch_sklearn()` fully restores scikit-learn.

## When mlxlearn falls back

Layer 1 raises a precise error when it cannot honor a request. Layer 2 falls back to stock
scikit-learn instead — but only for *capability* mismatches (sparse input, an unsupported
parameter, an unsupported dtype), never to hide a bug:

| Situation | Direct import | Patched |
|---|---|---|
| Capability mismatch | precise `MLXLearnError` | falls back, warns once per class, records diagnostics |
| KNN with `device="auto"` | owned CPU/GPU search | owned CPU/GPU search |
| Other estimators below the measured crossover | internal CPU path | dispatches to scikit-learn |
| Invalid user input | sklearn-equivalent validation error | scikit-learn's own exception, unmasked |
| Unexpected backend runtime failure | raises | **raises** — never silently rerun on scikit-learn |

Set the policy with `fallback_policy="warn" | "raise" | "silent"`. Diagnostics are recorded
in every mode:

```python
import mlxlearn

with mlxlearn.config_context(fallback_policy="raise"):
    ...                                     # any capability fallback becomes an error

mlxlearn.get_last_backend_event()           # what the last fit/predict actually did
mlxlearn.get_backend_diagnostics()          # everything recorded this session
```

**Sticky fitted policy.** `execution_backend_` records the fit backend (`"mlx"`,
`"cpu"`, or `"sklearn"`). Inference reuses that backend, except for NumPy KNN
estimators fitted with `device="auto"`: their `execution_policy_` is `"auto"`,
allowing each query batch to use the owned CPU or GPU search. Small datasets and
single queries can avoid GPU launch overhead, while larger batches retain the GPU
path. `last_query_backend_` and backend diagnostics report the actual search.
Explicit KNN device choices use a `"fixed"` policy. Changing global configuration
after fit does not alter either fitted policy, and automatic CPU search does not
invoke a scikit-learn solver. A new `fit` clears state and may choose differently.
PCA records the fit backend and selects CPU or GPU projection per batch according
to input size and precision.

## Configuration

The public surface is deliberately small:

```python
mlxlearn.set_config(
    device="auto",              # "auto" | "gpu" | "cpu"
    fallback_policy="warn",     # "warn" | "raise" | "silent"
    output_type="numpy",        # 0.1.0: NumPy in, NumPy out
    deterministic=True,
    exact_parity=True,          # False: faster forest regressors, statistically equal to scikit-learn
    random_state=0,
    diagnostics=True,
)
```

Crossover thresholds, block sizes, and solver tuning are private, typed, and overridable
only through `MLXLEARN_*` environment variables for CI and debugging. They are not part of
the public API.

## Performance

The [December 31 library review benchmark](docs/library-review-benchmarks-2026-12-31.md)
replays 321 workloads against stock scikit-learn and mlx-learn 0.1.12. It also reports
the targeted ElasticNet, DecisionTreeRegressor, and sparse forest prediction follow-ups.

The latest [rerun of the original three tall datasets](docs/fused-narrow-kernel-2026-10-27.md)
measures complete float32 GPU fits at 6.30 ms (500,000 × 32), 13.20 ms
(500,000 × 128), and 13.01 ms (60,000 × 1,024): 11.8×, 5.8× and 2.7×
stock sklearn on the measured M4 Max. Every timed fit passed independent
accuracy checks. The two narrow cases gained from one fused line-search pass
and one input pipeline for every feature count; the [earlier recheck](docs/tall-logistic-recheck-2026-10-27.md)
records the previous timings and the exact settings, variability and limits
of the historical comparison.

The development version uses native Metal C++ kernels for binary GPU logistic
regression, including optimizer history, batched line search, and matrix reductions.
Wide fits fuse candidate losses and the likely accepted gradient into one matrix
pass. Wide-input preparation also combines validation, centering, and initial
gradient statistics, while large contiguous float64 inputs use a checked parallel
conversion. See the [earlier overhead comparison](docs/overhead-logistic-benchmarks.md)
for complete fresh-fit timings against the frozen previous implementation and stock
scikit-learn, including timing variability and numerical quality. In that earlier
comparison the 20,000 × 1,024 float32 case reached 1.68× sklearn; larger cases
benefited more.
Reproduce it with:

```bash
python -m benchmarks.logistic_wide \
  --reference-archive benchmarks/reference/wide-logistic-2026-10-26.zip \
  --profile full --dtype both --repeats 30 --warmup 3 --threads 1
```

The [previous wide comparison](docs/wide-logistic-benchmarks.md) records the matrix
kernel changes and the pre-existing 4,096-feature objective-parity limitation.
The development version also includes an optional native Metal command loop for
prepared wide binary fits on MLX 0.32.x and 0.33.x. It retains input buffers
through GPU completion and falls back to the established solver when unavailable. See the
[native loop results](docs/native-loop-optimization-2026-10-26.md) for warm and
first-fit timings, numerical checks, supported inputs, and limitations.
The [preceding native comparison](docs/native-logistic-benchmarks.md) records the
earlier tall-data improvements and small-data limitations.

Development work also corrects logistic convergence checks for centered inputs:
the stopping gradient is evaluated in the original feature coordinates. For
inputs at risk of float32 rounding error, a selective CPU float64 pass checks the
returned model against the original input; it is a certificate, not a second
solver. Its trigger is heuristic and does not cover every possible rounding error.
Some severely shifted multinomial stress cases still report nonconvergence at
the requested tolerance. A two-step wide-model loss-progress heuristic addresses
an observed 4,096-feature objective gap; it also is not
a guarantee of objective parity. The speed results linked above are historical,
before these convergence changes. The revised solver's targeted benchmarks show
12.9–14.1% slower 4,096-feature fits than the frozen baseline. See the
[convergence investigation](docs/convergence-accuracy-2026-10-27.md)
for evidence, limitations and the broader benchmark.

The experimental `mlxlearn_device.fit_logistic` interface accepts and returns MLX
arrays without importing NumPy or scikit-learn. It supports binary float32 inputs
on the tested Metal bridge and can initialize L-BFGS from GPU Hessian-sketch
curvature pairs. The sklearn-compatible path exposes the sketch as an opt-in
private tuning setting. The device convergence check is compensated GPU
arithmetic, not a formal error bound; the runtime API, supported inputs and
accuracy limitations are described in the [device and Hessian-sketch report](docs/gpu-hessian-device-logistic-2026-10-27.md).

The [preceding sketch and weighted investigation](docs/sketch-weighted-optimization-2026-10-27.md)
measures a scheduling improvement for long fits and records the unbalanced-data
objective gap found under the earlier gradient stopping rule.
The [follow-up weighted accuracy report](docs/weighted-wide-investigation-2026-10-27.md)
describes the additional progress safeguard, its cost and its limits, and the
wide GPU candidates evaluated against the starting implementation.
The [wide accuracy and device-sketch report](docs/wide-accuracy-device-repair-2026-10-27.md)
documents the subsequent ordinary 4,096-feature improvement, the device retry
fix, and the remaining strongly correlated accuracy gap.
The [ill-conditioned solver investigation](docs/ill-conditioned-hvp-investigation-2026-10-27.md)
examines that unresolved gap and a private GPU Hessian-vector building block.
That investigation enabled no new solver. The subsequent
[cooperative L-BFGS and guarded Newton report](docs/rank-safe-newton-performance-2026-10-27.md)
describes the implemented parallel direction recurrence and bounded Newton
refinement for strongly scale-skewed wide inputs. The final standard panel
measures 30.24 ms versus sklearn's 65.52 ms on 20,000 × 4,096 ordinary inputs,
and independent references confirm the reproduced ill-conditioned and weighted
accuracy fixes. General rank-deficiency checks pass; the report records cases
without a speed win, reference limitations and full-suite validation status.

SVC uses native C++ hierarchical working sets and pairwise SMO with active-set
shrinking, preserving float64 optimizer state and float32 kernel rows. Exact
steps over the free coefficients of a working set settle ill-conditioned
problems, such as linear kernels on unscaled data, that pair updates alone solve
slowly or not at all. The CPU evaluates kernels in float64, on several cores.
GPU kernel transforms and requested row batches use fused Metal kernels, and a
fit that float32 cannot resolve moves to the CPU. Support vectors prepared on
the GPU are reused for prediction with exact mutation checks. Native CPU
routines handle statistics, decision reductions and multiclass voting, with
portable fallbacks if the optional extensions are unavailable. Automatic backend
thresholds remain conservative. See the
[working-set implementation](docs/svc-working-set-2026-10-31.md),
[kernel-row cache benchmarks](docs/svc-row-cache-2026-11-17.md), and
[earlier native-loop acceleration](docs/svc-native-2026-10-31.md).

KNN shares a NumPy-free GPU search core with `mlxlearn_device.fit_neighbors`.
Small neighbor counts use fused Metal distance/selection kernels, and GPU
classifier search and voting stay on the device until the final output. Automatic
NumPy KNN also has an owned CPU search and host voting for latency-sensitive
queries; the native device API retains explicit device execution. The sklearn API
retains its NumPy outputs and float64 regression target arithmetic. See the
[KNN implementation and benchmark report](docs/knn-pipeline-2026-10-28.md).
The [compact-search pass](docs/knn-v3-2026-10-28.md) reaches **2.10–3.02×
default-thread sklearn** across all 54 search/inference operation–dataset medians
in two runs on 50,000 training rows, 32 features, 256 queries and k=5. Fresh fit
plus query is included. Compact storage and bounded shortlists reduce search
work while exact refinement and fallback preserve the preceding float32 results.
The report includes every implemented benchmark operation, the previous version,
single-thread and default-thread sklearn, per-call variability and fit-only costs.
Earlier [acceleration](docs/knn-acceleration-2026-10-28.md) and
[packed-load](docs/knn-v2-2026-10-28.md) reports retain their original target misses
and distinguish intermittent calls from fully warmed operation.
The subsequent integer filter now uses a cached training-data guard to retain
compact search when feature variation is concentrated. The
[regression-fix report](docs/knn-scale-regression-fix-2026-10-29.md) compares both
Gaussian and unequal-scale data against v3, including fresh-fit costs and
identical-code controls. The guard does not rescale the requested metric.
A subsequent [input-validation optimization](docs/knn-fresh-fit-fix-2026-10-29.md)
removes the residual unequal-scale fresh fit-plus-query slowdown while retaining
the Gaussian gains; the report includes frozen-v3 reruns and validation checks.
The [precision and ordering fix](docs/knn-precision-fix-2026-10-30.md) resolves
rounded-distance ties and Gram candidate loss using certified screening and
adaptive original-coordinate comparisons. It includes the full v3 rerun and
retains benchmark failures in the comparison baselines.
The [128-feature optimization](docs/knn-128-feature-fix-2026-10-30.md) combines
shortlist refinement, ordering and certification while preserving the precision
fixes; it includes controlled comparisons with v3 and the prior precision build.
The [pre-fix broader sklearn comparison](docs/knn-broad-benchmark-2026-10-30.md) covers
72 dataset instances and nine search/inference operations. That GPU build
reaches 2× default-thread brute sklearn on **402/648 medians**, but the gain is
workload-dependent: large Gaussian and unequal-scale batches perform well,
while small datasets, clustered data and some offset cases miss the target.
The report includes single-thread and automatic-algorithm sklearn baselines,
every retained timing, and separate precision/tie audits.
The [clustered/offset fix](docs/knn-distribution-fix-2026-10-30.md) uses cached
distribution routing and guarded exact centering for screening. All 108 targeted
dataset-operation medians now beat all three sklearn configurations; the full
panel reaches 2× on **482/648** medians against default-thread brute and
**524/648** against auto. Gaussian gains and precision checks remain; the report
quantifies small fresh-fit costs and workloads that still favor sklearn.
The [Gaussian fresh-fit fix](docs/knn-gaussian-fresh-fix-2026-10-30.md) removes
the remaining 128-feature setup regression by evaluating compiled Gram
preparation with the first query. Fresh fit-plus-query is **1.20–1.28×** faster
than the pre-regression build across six controlled seeds; clustered/offset
gains and all precision checks hold. The full 72-instance sklearn rerun reaches
2× on **492/648** default-brute, **246/648** single-thread-brute and **528/648**
auto medians. All 108 clustered/offset medians beat all three configurations.
The preceding [small-workload GPU optimization](docs/knn-small-workload-fix-2026-10-30.md)
combines selection and precision certification in one launch and trims query
validation overhead. All 162 targeted controlled comparisons improve by paired
median (1.08–1.48× versus the preceding build). The full panel reaches 2× on
**526/648** default-brute, **252/648** single-thread-brute and **551/648** auto
medians, with all 14,472 accuracy audits passing. In that fixed-GPU run,
only **5/162** targeted medians beat single-thread sklearn.
The preceding [automatic CPU/GPU dispatch](docs/knn-auto-dispatch-2026-10-30.md)
introduced an owned, exact-order CPU search for suitable small and single-query
workloads. That run recorded **162/162** targeted wins against each sklearn
configuration, a narrowest win of **1.010×**, and **1,025** passing tests.

The preceding [latency fix](docs/knn-latency-fix-2026-10-30.md) added native
integer selection, faster feature-range preparation and deferred GPU probing.
That run improved all 27 warmed Digits cells **1.82–2.45×** over its predecessor,
but total process startup beat sklearn auto on only **7/18** fixtures.

The preceding [startup revision](docs/knn-startup-fix-2026-10-30.md) avoids loading
unused stock neighbor implementations during direct owned search and retains
the native CPU improvements. All **162** targeted and **108** clustered/offset
medians beat all three sklearn configurations. All **14,472** current broad
accuracy audits and **1,473** distinct checks pass: 1,408 relevant tests,
also rerun on sklearn 1.7, 1.8 and 1.9, plus 65 harness checks.

In the [450-process cold panel](docs/knn-startup-cold-2026-10-30.md), all 18
fixtures have **15–18% lower process-to-result medians** than the three sklearn
configurations, with imports and native loading included. All 18 also beat the
preceding automatic build by **1.181–1.213×**. First-query and fit-plus-query
medians beat sklearn on all 18, but improve over the preceding automatic build
on only **14/18** and **17/18**, respectively. The balanced implementation control
wins all 162 target cells against both GPU implementations; its legacy-order
repeat retains one Digits slowdown against the older GPU build: **2.1% by
median paired ratio and 3.7% by ratio of medians**. These
measured gains do not imply a universal 2× speedup or zero regressions.

The separate [2,700-fresh-model panel](docs/knn-startup-first-query-2026-10-30.md)
tests first use after normal process initialization. All 18 first-query and
fit-plus-first-query medians beat all three sklearn configurations and preceding
automatic. Against preceding automatic, the speedups are **1.019–1.234×** for
first query and **1.152–1.574×** for combined fit and first query.

The latest [Digits revision](docs/knn-digits-fix-2026-10-30.md) combines integer
dot validation and exact top-five selection in one native pass. It removes the
remaining Digits GPU-control miss: **432/432** comparisons across both GPU
baselines, replicas, statistics and control orderings are faster, with a
minimum **1.047×** speedup. The previously failing weighted-regression cell is
now **1.051× paired / 1.079× ratio-of-medians** versus historical GPU.
All **162** small/single-query, **108** clustered/offset and **81** explicit
Gaussian-distribution broad cells still beat all three sklearn settings.
All 18 startup and first-query fixture medians also beat those settings.

The revision passes **1,474** relevant tests on each of sklearn 1.7, 1.8 and
1.9, plus **65** harness checks and **14,472** current broad numerical audits.
It does not establish zero regression versus the preceding automatic build:
three Breast Cancer slowdowns recur in separate-worker controls, and some
small first-query medians remain slower. An additional exact-native A/B/A probe
did not reproduce the large Breast losses; all observations and that test's
limits are retained in the report. The 1.10× Digits margin target passes
46/48 checks, while all 432 above-parity checks pass.

```python
import mlx.core as mx
from mlxlearn_device import fit_neighbors

index = fit_neighbors(mx.array([[0., 0.], [1., 1.], [2., 2.]]))
distances, indices = index.query(mx.array([[0.2, 0.1]]), k=2)
mx.eval(distances, indices)  # results remain MLX arrays
```

Version 0.1.4 shares memory-budget query planning between this
resident API and the NumPy interface, adds filtered candidate selection and
parallel exact fallback, and includes the M5 binary32 and wide-PCA correctness
fixes. See the [combined tests and benchmarks](docs/knn-integration-2026-11-17.md).

Performance depends on training size, feature count, query batch, neighbor count
and data distribution. Automatic KNN selects its owned CPU or GPU search under
the policy captured at fit; explicit device choices remain fixed. The linked
reports include complete timings, variability and workloads where sklearn remains
faster. Other patched solvers can hand small problems to scikit-learn.

What that means for the measured development build on an M4 Max:

| | |
|---|---|
| **Neighbor queries/inference** | Wins **625/648**, **648/648** and **648/648** medians against default brute, single-thread brute and auto sklearn on the [full panel](docs/knn-digits-benchmarks-2026-10-30.md). The ≥2× counts are **587**, **300** and **592**, respectively. |
| Neighbor `fit` and startup | Owns training data and defers search preparation where appropriate. Fit-only, first fit-plus-query and total process startup are reported separately; query gains do not guarantee faster fit or startup. |
| `SVC` | Native working sets and multicore kernels speed up most fits with more than a few hundred rows. Very easy problems with few support vectors, and small fits with many classes, can still be slower than sklearn. See the [working-set results and limitations](docs/svc-working-set-2026-10-31.md) and the [0.1.4 cache benchmark](docs/svc-row-cache-2026-11-17.md). Patched routing remains conservative, and linear is excluded from automatic GPU selection. |
| `LogisticRegression` | Faster than scikit-learn on large problems: **11.8×, 5.8× and 2.7×** for binary fits at 500,000 × 32, 500,000 × 128 and 60,000 × 1,024 ([fused-kernel rerun](docs/fused-narrow-kernel-2026-10-27.md)), and **6.4–12.8×** for converged 10-class fits at 60,000 × 784 ([MNIST family](#mnist-fashion-mnist-and-kannada-mnist)). Patched dispatch still hands small problems to scikit-learn, which was faster there when last measured. It uses MLX only from 20,000 samples and 2×10⁷ elements, or from 250,000 samples and 8×10⁶ elements. The [historical small-problem measurements](docs/benchmarks.md) explain the per-iteration overhead behind that threshold. |
| `PCA` | At 1,000,000 × 256 and 1,000,000 × 1,024 with float64 input and 32 components, fits measured **5.24×** and **12.36×** faster than scikit-learn. Full-training transforms measured **2.42×** and **1.62×** faster. Short-query timings varied with memory pressure; the [PCA benchmark details](docs/benchmarks.md#pca-million-row-and-image-rerun) include the slower cases and raw samples. |

Reproduce them:

```bash
python -m benchmarks.run --profile smoke
```

### MNIST, Fashion-MNIST and Kannada-MNIST

The three 10-class image datasets are 60,000 training rows × 784 pixels each. Pixels are
scaled to [0, 1] and estimator parameters are left at their defaults unless noted. MNIST and
Fashion-MNIST validate on their 10,000-row test sets. Kannada-MNIST's Kaggle `test.csv` is
unlabeled, so it validates on the 10,240-row Dig-MNIST set. Dig-MNIST was written by
different people and is much harder: both libraries reach about 98% training accuracy on
Kannada-MNIST but score far lower on it.

These shapes clear the automatic thresholds, so `patch_sklearn()` runs all three
estimators on MLX as well. Measured 2026-11-02 at `c928419` on an M4 Max (12+4 CPU cores,
40-core GPU, 128 GB) with Python 3.14.2, scikit-learn 1.9.1, MLX 0.32.4 and NumPy 2.5.4.
First-use kernel compilation is excluded from every timing. The scripts and raw results
are in [`benchmarks/experiments/mnist-family-2026-11-02`](benchmarks/experiments/mnist-family-2026-11-02/).

**`PCA`**, measured on 2026-11-10 with 128 components and default solver selection.
Each entry is the scikit-learn median followed by the mlxlearn median, in milliseconds.
Both libraries receive the same input dtype. The fit uses the 60,000-row training set
and the transform uses the test set.

| Dataset | Dtype | Fit, sklearn / mlxlearn | Test transform, sklearn / mlxlearn |
|---|---|---:|---:|
| MNIST | float32 | 49.77 / 25.79 | 2.02 / 1.43 |
| MNIST | float64 | 87.28 / 37.48 | 3.98 / 3.55 |
| Fashion-MNIST | float32 | 52.03 / 26.42 | 2.09 / 1.43 |
| Fashion-MNIST | float64 | 90.31 / 42.31 | 4.05 / 3.58 |
| Kannada-MNIST | float32 | 50.19 / 26.09 | 1.08 / 1.15 |
| Kannada-MNIST | float64 | 88.54 / 37.38 | 2.15 / 1.87 |

The PCA test for Kannada uses its 5,000-row unlabeled Kaggle test set. Its separate
10,240-row Dig-MNIST holdout took 2.03 / 1.18 ms in float32 and 4.10 / 3.62 ms in
float64. The 24-case panel also covers 32 components and explicit randomized PCA.
Held-out reconstruction RMSE agreed within 0.0013% across libraries. Timings are
medians of nine interleaved rounds after two warmups. [Inputs, scripts and raw results](benchmarks/experiments/mnist-family-2026-11-02/README.md#pca)

**`OMeans`**, measured on 2026-11-19 with seeds 10, 11 and 12. Each entry is the fit time
followed by the held-out error relative to scikit-learn's `KMeans`. `OMeans` and `EMeans`
run three epochs and include the final label pass; the scikit-learn fits use default
settings.

| Dataset | Centroids | `OMeans` | `EMeans` | scikit-learn `MiniBatchKMeans` | scikit-learn `KMeans` |
|---|---:|---:|---:|---:|---:|
| MNIST | 4,096 | **150 ms** (+0.25%) | 190 ms (+0.35%) | 23.9 s (+3.53%) | 109.4 s |
| MNIST | 8,192 | **228 ms** (−0.06%) | 381 ms (−0.02%) | 90.0 s (+3.07%) | 218.0 s |
| Fashion-MNIST | 4,096 | **156 ms** (−0.68%) | 194 ms (−0.73%) | 23.4 s (+3.88%) | 107.2 s |
| Fashion-MNIST | 8,192 | **242 ms** (−0.82%) | 420 ms (−0.83%) | 89.4 s (+3.16%) | 217.7 s |
| Kannada-MNIST | 4,096 | **163 ms** (−0.07%) | 197 ms (+0.02%) | 24.4 s (+2.74%) | 113.3 s |
| Kannada-MNIST | 8,192 | **230 ms** (−0.93%) | 392 ms (−0.84%) | 93.1 s (+1.35%) | 223.4 s |

- **Against scikit-learn:** across 1,024 to 8,192 centroids `OMeans` fits 445–971× faster
  than `KMeans` with held-out error between −0.93% and +0.44% of it.
- **Against `EMeans`:** 60,000 rows are few for the two-level search. Training alone is
  1.4× faster at 4,096 centroids and 2.0–2.3× at 8,192 from two epochs. At 1,024 and
  2,048 centroids `OMeans` uses the full search and matches `EMeans` (62–114 ms).
- **Limits at this size:** a one-epoch fit at 4,096 centroids gains only 1.1× on the M4
  Max. On an M5 Ultra the two-level search was 7–11% slower than `EMeans` there, so
  `auto` keeps the full search for it and runs at 0.97× of `EMeans`' speed.

[Tables for every centroid count, both machines and the method](benchmarks/experiments/mnist-family-2026-11-02/README.md#o-means)

**`LogisticRegression`**, run to convergence (`max_iter=5000`, default `tol=1e-4`). Times
are medians of 5 fits, with float32 input for mlxlearn and float64 for scikit-learn.

| Dataset | mlxlearn fit | sklearn fit | Speedup | L-BFGS iterations, mlxlearn / sklearn | Test accuracy, mlxlearn / sklearn |
|---|---|---|---|---|---|
| MNIST | 0.25 s | 3.14 s | **12.8×** | 108 / 247 | 92.60% / 92.60% |
| Fashion-MNIST | 1.28 s | 8.20 s | **6.4×** | 313 / 653 | 85.24% / 85.26% |
| Kannada-MNIST (Dig-MNIST) | 0.14 s | 1.17 s | **8.2×** | 63 / 93 | 59.81% / 59.87% |

- **Convergence:** both libraries reach the tolerance on all three datasets, checked with an
  independent float64 evaluation of scikit-learn's objective and gradient. The final
  objectives agree to within 0.4%, mlxlearn's being lower on two of the three. Predictions
  agree on 98.6–99.8% of validation rows.
- **Default `max_iter=100`:** MNIST and Fashion-MNIST stop unconverged in both libraries.
  mlxlearn fits 4.9× and 4.6× faster there and stops at a lower objective.
- **Prediction:** `predict` costs the same in both (about 2 ms per 10,000 rows) because
  inference uses scikit-learn's own code.

**`KNeighborsClassifier`** (`n_neighbors=5`). Predict times are the best and the median of
7 calls on the full validation set. mlxlearn gets float32 input and scikit-learn gets
float64 input, its faster setting here.

| Dataset | mlxlearn predict | sklearn predict | Speedup (best) | Test accuracy, both |
|---|---|---|---|---|
| MNIST | 0.11 s / 0.14 s | 1.28 s / 1.31 s | **11.4×** | 96.88% |
| Fashion-MNIST | 0.11 s / 0.11 s | 1.22 s / 1.25 s | **11.0×** | 85.89% |
| Kannada-MNIST (Dig-MNIST) | 0.11 s / 0.11 s | 1.25 s / 1.28 s | **11.7×** | 71.46% |

- **Exactness:** the raw pixels are integers, so exact squared distances are available for
  every pair. Every returned neighbor set, from both libraries with both float32 and float64
  input, was audited against them and is exact on all three datasets.
- **Predictions:** identical everywhere. On one Fashion-MNIST row, the two libraries break an
  exact distance tie at the 5th neighbor differently.
- **Fit:** fitting stores the training data and takes 8–13 ms in both libraries.

**Earlier `SVC` benchmark** (RBF kernel, `C=1`, `gamma="scale"`). mlxlearn times are medians of 3 fits and
scikit-learn times are single fits. Each fit speedup compares the two libraries at the same
cache size. See the [0.1.4 cache benchmark](docs/svc-row-cache-2026-11-17.md) for the
updated MNIST and Fashion-MNIST timings.

| Dataset | mlxlearn fit, 200 MB / 2,000 MB cache | sklearn fit | Fit speedup, 200 MB / 2,000 MB | mlxlearn predict | sklearn predict | Predict speedup | Test accuracy, mlxlearn / sklearn | Support vectors, mlxlearn / sklearn |
|---|---|---|---|---|---|---|---|---|
| MNIST | 12.5 s / 5.6 s | 122 s | **9.8× / 21.7×** | 0.09 s | 26.6 s | **298×** | 97.92% / 97.92% | 12,334 / 12,336 |
| Fashion-MNIST | 13.6 s / 5.7 s | 167 s | **12.3× / 29.4×** | 0.17 s | 45.0 s | **263×** | 89.21% / 89.21% | 20,816 / 20,823 |
| Kannada-MNIST (Dig-MNIST) | 10.2 s / 5.2 s | 118 s | **11.6× / 22.5×** | 0.09 s | 24.7 s | **271×** | 68.01% / 68.00% | 11,180 / 11,180 |

- **Cache size:** raising `cache_size` to 2,000 MB does not change scikit-learn's fit time
  (122.5 s, 166.2 s and 117.5 s).
- **Predictions:** identical on MNIST and Fashion-MNIST, and 2 of 10,240 differ on Dig-MNIST.
  At most 0.21% of rows have a pairwise decision with the opposite sign from scikit-learn's.
- **Decision values:** summed one-vs-one decision values differ by a median of 2–4×10⁻⁴ (at
  most 2.6×10⁻³). That is consistent with `tol=1e-3` and float32 kernel rows.

Three unrelated single-threaded processes and other applications' GPU work (about 19% GPU
utilization at idle) were running throughout. Under that load, back-to-back mlxlearn KNN
predictions on MNIST varied between 0.11 and 0.22 s.

**Across M1 Ultra, M4 Max and M5 Ultra.** On 2026-11-16 every benchmark above was rerun at
`aa729e5` on three Apple Silicon generations with the same software stack. Each cell gives
MNIST / Fashion-MNIST / Kannada-MNIST speedups over scikit-learn, with the same inputs and
settings as the tables above.

| Benchmark | M1 Ultra (64-core GPU) | M4 Max (40-core GPU) | M5 Ultra (80-core GPU) |
|---|---|---|---|
| `LogisticRegression` fit, `max_iter=5000` | 20.3× / 20.7× / 15.4× | 12.5× / 7.1× / 8.1× | 14.4× / 13.3× / 9.5× |
| `KNeighborsClassifier` predict | 15.7× / 14.3× / 15.6× | 11.6× / 12.2× / 11.8× | 14.5× / 13.2× / 14.4× |
| `SVC` fit, default 200 MB cache | 18.2× / 23.6× / 19.2× | 13.0× / 17.4× / 14.9× | 15.4× / 19.6× / 15.9× |
| `SVC` predict | 240× / 197× / 244× | 298× / 286× / 326× | 315× / 277× / 320× |
| `PCA` fit, default solver, float32 / float64 | 1.7–1.9× / 2.9–3.2× | 1.8–2.0× / 2.1–2.5× | 1.7–1.8× / 2.2–2.7× |

- **Correctness:** every KNN neighbor set from every machine is exact. SVC predictions agree with
  scikit-learn on 99.98–100% of rows, and every converged logistic regression matches
  scikit-learn's test accuracy within 0.15 pp.
- **Absolute speed:** the M5 Ultra is fastest. It predicts KNN in 52–57 ms against 101–109 ms on
  the other two machines, and fits SVC in 4.4–5.3 s against 7.7–9.8 s at the default cache.
- **M1 Ultra:** it shows the largest ratios. Its GPU keeps pace with the M4 Max for KNN and
  SVC, while scikit-learn runs 1.2–2.3× slower on its CPU.
- **M5 PCA trade-off:** on the M5, PCA now keeps float32 matrix products in binary32 instead of
  MLX's default TF32. Fits take about 1.3× as long as with TF32, and components are about 100×
  closer to the float64 reference.

[Machines, background load, all timings and raw results](benchmarks/experiments/mnist-family-2026-11-16/)

## Precision

MLX computes in float32 on the GPU. mlxlearn's parity tests are written to float32
tolerances, and the cases where float32 makes strict scikit-learn equivalence impossible
are enumerated — not waved away — in [`docs/fp32_policy.md`](docs/fp32_policy.md).

## Development

```bash
pip install -e ".[dev]"
python3 setup.py build_ext --inplace
pytest
```

Rebuild the extensions with `python3 setup.py build_ext --inplace` after changing
their C++ or Objective-C++ sources. The optional native CPU search uses bounded
float32 screening, float64 output distances, Neon on arm64, and exact 640-bit
dyadic keys for ambiguous ordering. The portable certified path remains available
when that extension was not built; 64-feature integer batches retain their exact
Gram path.

Reproducing native benchmark results from a source archive requires building its
extension or restoring the archived binary for the exact matching Python ABI,
operating system, and architecture. The source-only portable fallback remains
supported and tested for precision, but is not the measured native configuration.

Contributor rules, the estimator gate checklist, and the compliance checks are in
[`docs/development.md`](docs/development.md).

## Provenance

mlxlearn succeeds a private research fork of an Intel-maintained scikit-learn accelerator.
That history is not carried here: this repository was bootstrapped from an audited
allowlist, and no source file was copied. The audit, the recorded behavioral baseline of
the ancestor, and the authorship attestation are in [`phase0/`](phase0/). Full lineage,
disclaimers, and third-party notices are in [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md) and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
