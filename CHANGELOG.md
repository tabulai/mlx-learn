# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.13] — 2026-12-31

### Changed

- Reduced first-use overhead by deferring Metal initialization on CPU fallback
  paths. This includes CPU forests, neighbor search and linear estimators.
- Restored the certified working-set solve for wide sparse-signal
  `ElasticNet` fits. The 2,048 × 8,192 workload took 3.50 ms per warm fit,
  compared with 4.03 ms on 0.1.12 and 71.52 ms on stock scikit-learn.
- Large `DecisionTreeRegressor` queries build the compact CPU plan in parallel.
  Large sparse queries also use the existing multithreaded scheduler when a
  standalone regression tree or a fitted regression forest member is queried
  directly. Both sparse forest member types ran more than 3× faster on warm
  predictions in the measured 10,000-row workload.
- The [library review benchmark report](docs/library-review-benchmarks-2026-12-31.md)
  archives 321 workloads, including direct comparisons with stock scikit-learn
  and 0.1.12.

- **Cost-based revival follows every later split when it closes.** With
  `revival="cost"`, the rows behind a closing mean are sorted out when
  training ends. A row whose centroid was split after the row was assigned
  used to go to the nearer half of the first such split, and stayed where it
  was if that split's other half had moved again. It now follows the splits
  in turn: at each one it goes to the nearer of its centroid and the one
  that took the other half, and then follows the later splits of the
  centroid it went to. This holds for `EMeans` and `OMeans`, for the mean of
  the last pass and for o-means' recency-weighted mean. Fits with the default
  `revival="mass"` are unchanged. At 16,384 centroids on five embedding
  datasets, all 30 one-epoch fits ended with lower held-out error than
  before: `EMeans` by 0.03–0.31% and `OMeans` by 0.01–0.23%. Against the
  mass rule a one-epoch fit is now 0.5–1.5% lower with `EMeans` and 0.1–1.0%
  lower with `OMeans`, where FB-SSNPP gained nothing before, and the cost
  rule has the lower error in 45 of 45 and 58 of 60 seed-level comparisons
  (45 and 55 before). Fits of two epochs and more are where they were. On
  mixtures with more centroids than separated clusters both estimators ended
  lower than before in every combination of mixture, search and budget, by
  0.3–0.5 points on average. On an M5 Ultra with one million rows and
  16,384 centroids, the closing of a one-epoch fit takes 0.5 ms longer on
  average with `OMeans` and 0.2 ms with `EMeans`, and whole-fit times changed
  by less than they scatter between runs. The reference follows the first
  later split alone, so this departs from it.
  See the [e-means guide](docs/e-means.md#cost-based-revival), the
  [o-means guide](docs/o-means.md#cost-based-revival) and the
  [measurements](benchmarks/experiments/cost-revival-lineage-2026-12-25/README.md).
- The closing log reads the revival checks of the closing rows back to the
  host when training ends, one int32 per centroid and check, and lists every
  centroid's splits in time order. The kernel `lineage_route` walks that
  list and replaces `twin_route`; `reroute_stats` walks it for `OMeans`.
  Sorting the closing rows of `OMeans` out takes 37–45 bytes of GPU memory
  per row for a moment, where it took 50–59.
- `Lasso` and `ElasticNet` take about 40% of the time on average over 440
  synthetic problems, and 15% to 23% on 300 with more columns than rows. They
  solve for a small set of columns first and stop as soon as the duality gap of
  the stored coefficients meets `tol`, which is checked in float64. Where a
  strong ridge penalty keeps more columns than there are rows, `ElasticNet`
  solves the dual problem, which has one unknown per row. `n_iter_` counts
  passes over the sets and steps on the dual. Far fewer fits run to `max_iter`
  and warn, above all those where only rounding hid that they had converged, as
  with small penalties on float32 data or a time stamp among the features. On
  9,000 difficult random problems the fits prove convergence for 99% of the
  float32 and 94% of the float64 ones, against 60% and 73% before and similar
  shares with scikit-learn. Of 48 larger problems with correlated columns, 46
  take 10% to 99% of the time and two take longer, up to 1.7×: those with 4,422
  rows, 4,255 strongly correlated columns and a small penalty.
- `SVC` solves small and medium problems on the CPU several times as fast, and
  problems that needed millions of pair updates far faster still: the block
  solver takes Newton steps on the free variables, and independent class pairs
  are solved on several threads. Digits (1,797 × 64, ten classes) take less than
  3 ms instead of 18 ms. On the CPU, kernel entries are the float64 values
  rounded once, as in LIBSVM.
- `SVC` predictions on the CPU take about half the time, and a fifth for some
  large queries. In our survey of models with 64 or more features, about 3% of
  the sigmoid ones and one polynomial one in 700 take over 10% longer, up to
  1.7×, because float32 may miss the documented accuracy there and 0.1.12 used
  it regardless. Small queries of models trained on the GPU are answered on the
  CPU as well, which is 2× to 3× as fast for single rows.
- `KMeans` fits 1.2× to 6.5× as fast as 0.1.12 in our benchmarks (150 to
  1,000,000 rows, 2 to 784 columns), with equal inertia. Low-dimensional data
  use a direct distance kernel, k-means++ settles nearly all candidate pairs on
  the GPU, and the Lloyd loop waits for the GPU less often. `EMeans` and
  `OMeans` shuffle rows in native code while the GPU trains, take the same
  distance kernel and need fewer GPU operations per step, for up to 2.5×.
  `transform` of all three computes distances in one kernel, for `KMeans` up to
  25× as fast (100,000 × 128 rows, 1,000 clusters).
- Trees and forests answer queries on the CPU with a new engine. Sixteen rows
  go down each tree together, without a branch to predict, and small batches wake
  fewer threads. 100 trees fitted on 3,000 × 20 rows answer one row in 7 µs
  instead of 16 µs and 100 rows in 44 µs instead of 330 µs, with the same bits.
  Plans of forests with many classes need less memory. With `device="auto"`,
  classification forests with very long paths (40 or more splits on average)
  stay on the CPU for up to 8,000 rows plus 32 for each level of their deepest
  tree.
- Pruning, `decision_path` and `feature_importances_` of trees and forests run
  in native code and return scikit-learn's values bit for bit. On an M4 Max,
  `RandomForestRegressor` with `ccp_alpha` fits 3,000 × 20 rows with 100 trees
  in 16 ms instead of 2.3 s, and its `decision_path` of 500 rows takes 0.9 ms
  instead of 58 ms. Both were slower than scikit-learn before.
- `DecisionTreeClassifier` trains on uneven sample weights and class weights
  with the forest builder. The trees now equal scikit-learn's there too, and
  fits on small tables take 10% to 40% of the time.
- Trees and forests on small and medium data use only as many threads as the
  work of each step pays for. Threads that woke for a few microseconds of work
  held up the next step. Forests of ten trees on 60 to 12,000 rows fit in 75%
  to 100% of the time. `RandomForestClassifier` on a million continuous rows
  takes 35% to 85%, although 0.1.12 skipped a part of the work (see below).
- Regression forests use their fastest searches on more data. `ExtraTreesRegressor`
  had them only for up to 64 features, a number of features divisible by four
  and at least half of the features per split, and a column with a negative zero
  turned them off. It now takes a third to a half of the time on 65 to 256
  features or with negative zeros, and 4% to 14% less at other widths.
  `RandomForestRegressor` keeps presorted columns for up to six features per
  drawn one, within the same memory limit, and takes 30% to 75% of the time when
  it draws a third of the features. With `exact_parity=False`,
  `ExtraTreesRegressor` on more than 256 features is 8× to 13× as fast and draws
  other trees for a `random_state` than before.
- Single regression trees no longer restart when a subtree that was built ahead
  turns out wrong. Most trees with a depth of 8 to 12 on 20,000 or 100,000 × 10
  rows take about 40% less time, fully grown ones 8% to 18% less. A few
  depth-limited ones with 64 to 255 rows per possible leaf take up to 1.4× as
  long.
- Metal predictions of `RandomForestClassifier` and `ExtraTreesClassifier` with
  up to 16 classes choose labels on the GPU where the probability sums are
  exact, as with fully grown trees: 1.3× to 3.6× as fast with 100 such trees on
  10,000 to 500,000 rows.
- `Ridge` keeps its fast Cholesky route when columns have different units: 24×
  as fast on 20,000 × 30 rows of float64 data and 65× on 100,000 × 100 (11×
  and 32× for float32). Fits on the CPU with a few hundred or more rows and
  columns take 10% to 50% less time, large column-ordered tables 33% to 80%
  less, and many tables of counts or one-hot columns 44% to 81% less. `solver_`
  reports `"cholesky"` for every direct factorization, as scikit-learn does;
  `ridge_method_` keeps the exact name.
- pandas DataFrames and other column-major input are converted by several
  threads. NumPy's own conversion took longer than many fits.
- Metal kernels are no longer compiled again for each new number of rows,
  number of clusters or value of `C`. The first `LogisticRegression` fit on the
  GPU with a new number of rows took about 0.4 s longer than the next one, and
  now takes 3 ms longer. A new number of columns still compiles its kernels once
  (0.2 to 0.4 s). `PCA`, the clustering estimators and the neighbor searches had
  similar delays.
- Patched `LogisticRegression`, `SVC`, `PCA`, `Lasso` and `ElasticNet` hand
  small fits to scikit-learn without converting or validating the data first.
  On 150 × 4 data, `SVC` and `LogisticRegression` add about 20 µs to
  scikit-learn's fit, where they added 200 to 300 µs and 110 µs.
- Predictions of the linear models and `PCA.transform` skip the validation that
  a plain finite array does not need, and large inputs are checked through the
  much smaller result. Small predictions of the linear models run up to 6× as
  fast as scikit-learn's, those on 60,000 to 1,000,000 rows up to 3.6×, and
  small `PCA.transform` calls about 2×.
- `PCA` transforms and scores on the CPU up to larger inputs. The GPU round
  trip cost up to four times as much there. Projecting a wide table onto two
  components on the CPU takes a third to nine tenths of the time.
- k-neighbor estimators validate a finite array once instead of twice: fits on
  60 to 3,000 rows and 20 columns take a quarter to two thirds of the time.
- Radius estimators fit 1.2× to 10× as fast, and queries on low-dimensional
  data are 1.1× to 1.5× as fast. One-row `KNeighborsClassifier` predictions on
  the CPU take about half the time.
- With `device="cpu"`, the k-neighbor estimators search with the certified host
  index that `device="auto"` uses for small data. It is 4× to 15× as fast as
  the MLX search it replaces.
- Labels are encoded without sorting them, which took most of a large fit on
  string labels.
- `LogisticRegression` and `SVC` record one diagnostic event per fit, which
  names the backend that ran. `SVC` adds a second one when float32 is too
  coarse on the GPU and the CPU takes over.
- Importing trees, forests, linear models, `SVC` or `PCA` no longer loads the
  neighbor search.
- A native module built from another version of the package is ignored with a
  warning that asks for a new build. An installation from source could silently
  keep an old one.

### Fixed

- For ill-conditioned linear `SVC` with large cancelling coefficients, bias
  adjustment and prediction now use the same float64 accumulation order
  as the solver's margin check.

- Wide binary logistic fits use the native Metal command loop and its Newton
  refinement on MLX 0.33.x again, and `mlxlearn_device.fit_logistic` works
  there. These paths admitted MLX 0.32.x only, so since MLX 0.33.0 came out on
  2026-12-18 (the release pip installs on Python 3.11 and later)
  `LogisticRegression` used the MLX solver alone and `fit_logistic` raised
  `RuntimeError`. Well-conditioned fits were as fast and as accurate either
  way; scale-skewed ones lost the refinement. With one column scaled by 1e5,
  `C=1` and 100 iterations on an M4 Max, a 20,000 × 2,048 fit ended 24.5%
  above scikit-learn's objective and a 20,000 × 1,024 fit 4.3% above; with
  the refinement both end just below it. MLX 0.33.0 exports the same Metal
  buffer through DLPack as 0.32.5, by unchanged code, and the whole suite
  passes on it on an M4 Max. A test now checks that export on every admitted
  release. Later series keep the MLX solver until they have been checked.
- **Wrong trees and crashes on common data.** `RandomForestClassifier` ignored
  some candidate cuts in large nodes of continuous data (0.1.11 and 0.1.12;
  mostly above 100,000 rows). In 0.1.12, `RandomForestRegressor` and
  `DecisionTreeRegressor` wrote outside their histograms on integer-coded
  tables whose columns differ in their number of levels, which gave wrong
  trees, exceptions or crashes, and read outside a buffer on sparse data, which
  crashed fits with more than 262,144 rows in a node. `ExtraTreesRegressor`
  chose wrong splits with more than eight integer outputs, and misread a full
  256-level column beside one with missing values. Shallow regression fits on
  timestamps or ids could raise `RuntimeError`.
- **Wrong scores after `patch_sklearn()`.** `mutual_info_classif` and
  `mutual_info_regression` searched neighbors in float32 and returned other
  scores, and `LocallyLinearEmbedding` raised `TypeError`. Both functions of
  scikit-learn now get float64 neighbors.
- **Concurrent first queries** on one fitted or restored k-neighbor model could
  return wrong neighbors or raise an error. The first query now publishes its
  preparation only after it is complete.
- Tree and forest parity: single trees built by several workers, tied columns
  whose sort reaches scikit-learn's depth limit, four or more outputs with
  float32 weights, very uneven integer weights, weighted bootstrap samples of
  large data with scikit-learn 1.9, and `min_weight_fraction_leaf` now follow
  scikit-learn exactly. With scikit-learn 1.7, `DecisionTreeClassifier` splits
  columns with small differences as 1.7 does. Forests trained on Metal no
  longer depend on thread order when many cuts tie. Pruning a tree trained with
  `exact_parity=False` keeps it valid.
- Forests notice when `estimators_` is replaced, extended or shortened after a
  prediction, and when one of its trees is fitted again. Trees notice a new
  `tree_`. Both went on answering from the old trees. Out-of-bag scores of the
  first trees of a forest failed and left the forest itself with wrong
  predictions. A `classes_` assigned after the fit decodes the predictions, as
  in scikit-learn. Subclasses of `DecisionTreeRegressor` whose constructor has
  other parameters than the tree's can be fitted.
- k-neighbor estimators: `weights="distance"` and reported distances are right
  for very small and very large coordinates on the GPU; patched estimators hand
  sparse queries and queries beyond the float32 range to scikit-learn instead
  of rejecting them; patched `KNeighborsRegressor` keeps the shape and type of
  its targets; votes of many queries with many classes and more than 64
  neighbors no longer exceed Metal's size limit; pickles hold the training
  matrix once.
- Radius estimators sort rows under an unlimited radius, return graphs with
  32-bit indices that other estimators accept, and release their memory when
  they are deleted.
- **`Lasso` and `ElasticNet` returned coefficients around 1e12** on collinear
  columns such as one-hot codes with an intercept. They now reach
  scikit-learn's objective.
- `Ridge`, `Lasso` and `ElasticNet` accept targets and weights that are not
  aligned in memory, such as a `numpy.memmap` with an odd offset.
- `LogisticRegression` accepts sample weights of any scale and, with a loose
  `tol`, reports convergence on data with large offsets only if the exact
  gradient confirms it. On MLX 0.29.0 to 0.29.2 it no longer returns wrong
  weighted multiclass fits. Patched `LogisticRegression` and `SVC` leave negative
  weights to scikit-learn.
- `SVC`: linear fits reach the optimum of the given data where columns have
  very different units or `C` is large, and scikit-learn gives up; a column
  with an offset, such as a year, no longer spoils them. RBF kernels are right
  next to an unscaled column and for data in very small units (`gamma="scale"`
  silently became 1). The sigmoid kernel is right for large arguments on the
  GPU. `C=numpy.inf` is accepted for classes that can be separated. Decision
  values no longer suffer from float32 rounding when dual coefficients are
  large or a few rows are much longer than the rest, which could change
  predicted classes, above all with polynomial kernels and a large `C`. The
  patched class hands a callable kernel the samples as they were given, so
  kernels on texts or lists of different lengths work.
- **`PCA` could corrupt memory or crash** for some shapes with 200 or more
  components, inside Apple's QR routine, which it now avoids. On the GPU, an
  unusual first row no longer spoils `noise_variance_` and
  `explained_variance_ratio_` of randomized fits; `transform` uses edited
  `components_` and `mean_`; `set_output` works.
- Clustering fits repeat exactly for a `random_state`: sums are accumulated in
  integers instead of in thread order, which also moved centers away from the
  mean of large or offset clusters. The estimators support `set_output` and
  `get_feature_names_out`.
- Patched estimators accept pandas tables whose columns are all sparse, and
  boolean or mixed columns as scikit-learn does.
- **Threads and processes.** Estimators that use different devices in different
  threads no longer switch MLX's default device under each other. MLX releases
  before 0.32 no longer abort when several threads fit or predict. A forked
  child of a process that used MLX or threaded BLAS now works on the CPU or
  raises an error that recommends the `spawn` start method; it used to crash.
  [Support matrix](docs/support_matrix.md#threads-and-processes)
- **Interrupts.** Ctrl-C during GPU work could leave MLX's default device
  switched or block later calls. Interrupting an `EMeans` or `OMeans` fit, or
  ending the program right after one, no longer kills Python 3.13 and older.
- NumPy 2.2 reported division by zero and overflow in finite matrix products,
  and fits failed where warnings are errors.

## [0.1.12] — 2026-12-17

### Added

- `mlxlearn.tree.DecisionTreeRegressor` exposes standalone squared-error
  trees with native CPU fits and packed prediction. It supports dense input
  with NaN, finite SciPy sparse input, sample weights, and single- or
  multi-output targets. [Support matrix](docs/support_matrix.md#decision-tree-regression)
- `mlxlearn.ensemble.RandomForestRegressor` and
  `mlxlearn.ensemble.ExtraTreesRegressor` train squared-error forests on dense
  input with missing values, SciPy sparse input and single- or multi-output
  targets. Sample weights, bootstrap options, out-of-bag scoring, pruning
  and warm starts are shared with the classifiers. Every tree matches the
  installed scikit-learn (1.7, 1.8 or 1.9) bit for bit, including impurities
  and node means: the native builder keeps scikit-learn's sample order, so
  each sum of `sample_weight * y` rounds the same way. Fits with missing
  values follow the corrected partition from 1.8 and can differ from
  scikit-learn 1.7, as for the classifiers. `predict` equals scikit-learn's
  result at one job. Training and prediction run on the CPU.
  Other criteria, `max_leaf_nodes` and `monotonic_cst` are unsupported.
  Keeping the order does not mean repeating scikit-learn's work: random
  forests read a node's order from feature lists sorted once per fit wherever
  values are distinct, fits whose sums are exact (integer targets with integer
  weights) skip the order, and exact replicas of scikit-learn's introsort and
  partition handle the rest. With 100 trees on an M4 Max and 20,000 to 100,000
  rows, the random forest fit 2.65× to 8.31× as fast as scikit-learn 1.9.1 on
  all 16 cores (6.1× to 8.3× on continuous, integer and multi-output targets)
  and extra trees 2.06× to 3.87×; on the 342-row diabetes data they were 14.9×
  and 8.2× as fast. Random forests on features with few distinct values and
  extra trees on float targets gain the least.
  [Support matrix](docs/support_matrix.md#forest-regressors) ·
  [benchmarks](README.md#forest-regression)
- `exact_parity`, a configuration option (default `True`). Inside
  `mlxlearn.config_context(exact_parity=False)`, or after
  `mlxlearn.set_config(exact_parity=False)`, `DecisionTreeRegressor`,
  `RandomForestRegressor` and `ExtraTreesRegressor` trade bit-identical trees for speed on float
  targets: the builder adds `sample_weight * y` in any order and uses
  order-free searches, namely histograms for features with few distinct
  values, presorted lists without replays of scikit-learn's sort, and extra-trees
  thresholds scored with comparison masks instead of a replay of its
  partition. Trees then match scikit-learn's statistically: a split can differ
  where candidates tie within rounding, every split is still the best of its
  candidates up to rounding, and held-out R² stays within scikit-learn's
  seed-to-seed spread.
  Integer targets with integer weights, and sparse input, still give
  scikit-learn's trees. The setting is per thread and read when a fit starts;
  classifiers are unaffected. With 100 trees on an M4 Max against
  scikit-learn 1.9.1 on all 16 cores, random forests on 16-level integer
  features fit 7.32× as fast (2.62× with exact parity) and extra trees on
  float targets 2.66× to 4.96× (1.97× to 3.33×).
  [Support matrix](docs/support_matrix.md#forest-regressors) ·
  [benchmarks](README.md#faster-trees-for-float-targets)

### Changed

- Decision Tree, Random Forest, and Extra Trees regression fits use faster
  exact split searches on dense, quantized, and sparse data. The native CPU
  builder can parallelize split searches within a standalone decision tree.
  [Performance and parity results](https://github.com/tabulai/mlx-learn/pull/59)
- The forest classifiers and regressors share one base class for training,
  warm starts, query plans and tree inspection. Classifier results are unchanged.
- Forest fits that keep scikit-learn's sample order (classifiers with
  fractional weights, and the regressors) sort tied feature values with a
  faster exact replica of scikit-learn's introsort, and partition samples with
  a closed form of scikit-learn's two-pointer loop that places them from NEON
  comparison masks. The trees are unchanged.
- Exact-parity `ExtraTreesRegressor` fits keep the order of nodes with at most
  16 samples in a NEON register and replay scikit-learn's partitions there by
  table lookup, draw the splitter's random numbers from a stream generated
  eight lanes at a time, and use 32-bit slots for larger nodes with at most 16
  features. With 100 trees on 20,000 × 16 continuous data, fits took 22.5% less
  time on 16 cores of an M4 Max. The trees are unchanged.
  [Benchmarks](docs/extra-trees-regression-exact-speed-2026-12-16.md)

## [0.1.11] — 2026-12-14

### Added

- [`mlxlearn.ensemble.ExtraTreesClassifier`](README.md#extremely-randomized-trees)
  draws random split thresholds and uses the full sample by default. It shares
  the native forest builder, pruning, bootstrap and out-of-bag scoring,
  warm starts, and CPU and Metal prediction with `RandomForestClassifier`.
  Eligible byte-valued Gini fits also share compact samples, sparse-column
  scans, vectorized counting and hybrid Metal training. The CPU groups
  rows by class for randomized splits, including repeated bootstrap draws.
  Both classifiers support Gini, entropy and log loss, dense input with
  missing values, sparse input and multiple outputs.
- Both forest trainers pack bootstrap counts in one pass and handle small
  pure splits directly on Metal. Hybrid scheduling accounts for CPU workers,
  tree count, depth and distinct rows per tree. ExtraTrees also stops GPU
  range searches once both feature extrema have been observed.
  [Paired benchmarks](benchmarks/results/forest-training-m4-max-2026-12-12/README.md)
- Both forests validate and convert dense byte-valued features in one
  pass on CPU and Metal, preserving the gaps between observed values.
  [Updated MNIST results](benchmarks/results/forest-byte-training-m4-max-2026-12-12/README.md)
- ExtraTrees preserves class order through hybrid training without bootstrap
  and reuses vector masks across candidate splits. On an M4 Max, fitting
  100 unlimited-depth trees took 16% less time than the previous build.
  [Full MNIST results](benchmarks/results/extra-trees-mnist-m4-max-2026-12-12/README.md)
- `mlxlearn.ensemble.RandomForestClassifier` trains with `criterion="entropy"`
  and `"log_loss"`, missing values encoded as NaN, SciPy sparse inputs and
  multi-output targets. These fits use a multithreaded native port of
  scikit-learn's best splitter. Features with at most 256 distinct values use
  per-node histograms and continuous features use radix sorts. Sparse columns
  are sorted by value once per fit, and small nodes gather their nonzero
  entries row by row, so a feature without any in the node costs one lookup.
  With integer weights, exact bounds skip candidate splits that cannot win.
  Dense, finite, single-output Gini fits with bootstrap counts keep the
  existing CPU and Metal engines.
  [Benchmarks](README.md#random-forest-classification)
- Forest prediction accepts missing values in dense queries, as scikit-learn
  does. A missing value follows the direction learned in training or, where
  training saw none, the child that held more training samples. Sparse CSR
  queries read each row's nonzero entries without densifying, on a preorder
  copy of the forest that stores each node's busier child right after it.
  Dense queries use that layout too when the trees are deep and their splits
  mostly send rows the same way, and stay on the CPU instead of Metal when the
  trees are very deep.

### Changed

- Both forests share CPU training workers and bootstrap sampling. CPU
  prediction builds one node array for float32 and float64 inputs. On full
  MNIST, preparing it took 50% less time for ExtraTrees and 45% less for
  RandomForest. [Paired results](benchmarks/results/forest-review-m4-max-2026-12-12/README.md)

### Fixed

- The standalone decision tree uses the same split tolerance in the native
  and NumPy builders. The forest NumPy builder follows the installed
  scikit-learn version.
- Weighted forest fits use pairwise summation for the minimum leaf weight,
  matching scikit-learn at rounding boundaries.

- RandomForest keeps full feature indices above 65,535 and follows the
  installed scikit-learn version when separating nearly equal values.
  Both forests handle unsplittable siblings consistently on Metal and
  refit cloned member trees with standalone splitter seeds.

- Fixed a native crash when a forest worker switched from integer to
  fractional weights between trees. The native loaders also validate sparse
  row and column offsets before reading entries.
- `RandomForestClassifier` preserves sample order for fractional weights on
  dense and sparse data, including the older sort and missing-value rules in
  scikit-learn 1.8. Node weights are summed independently of class weights.
  Uniform weights that can affect split rounding use CPU split search.
- CPU and Metal predictions now resolve close decisions using averaged
  probabilities in tree order. Parallel out-of-bag scoring is deterministic.
  Failed Metal commands now report errors to the caller.
- Failed fits preserve the previous model. Warm starts reject changes that
  would relabel existing trees or change reconstructed bootstrap draws.
  Member trees expose encoded labels, and refits clear stale out-of-bag scores.
- Importing `mlxlearn.ensemble` no longer fails when the native forest
  extension is missing.
- `RandomForestClassifier` bootstraps the way the installed scikit-learn does.
  With 1.7 and 1.8, rows are drawn uniformly, each tree weighs a row by its
  sample and class weight times its draw count, a fractional `max_samples` is
  rounded from the row count, and an integer `max_samples` may not exceed it.
  `estimators_samples_` and out-of-bag scores use the same draws. Previously
  every version followed 1.9, which draws rows in proportion to their weights.
  Explicit scalar and float32 weights retain the sampling and rounding
  behavior of the installed version.
- Cost-complexity pruning computes node risks in the same order as
  scikit-learn. A branch whose effective alpha equals `ccp_alpha` up to
  rounding is now kept or pruned as scikit-learn does it, in forests and in
  `DecisionTreeClassifier`.

## [0.1.10] — 2026-12-09

### Added

- `mlxlearn.tree.DecisionTreeClassifier` for dense, single-output CART
  classification, with fused Apple Silicon CPU kernels for exact Gini splits
  and batch prediction. Each worker partitions a feature and scores the
  resulting children before moving to the next feature. Prediction validates
  the coordinates and emits the leaf labels in one native call. The public estimator supports sample and class
  weights, pruning, probabilities, and tree inspection.
- Fused Metal training and batch prediction for decision trees. Large continuous
  nodes use GPU split screening with CPU double-precision certification. A
  separate kernel builds exact integer histograms for small discrete domains.
  For continuous features, the splitter batches independent nodes at each
  depth. The CPU and GPU partition disjoint branches concurrently and the
  original seeded traversal resolves tied splits.
  Metal traversal validates the input and emits labels or leaf IDs in one call.
  [Performance and usage](README.md#decision-tree-classification)
- Faster Metal tree startup through native device discovery, precompiled
  shaders when the build toolchain supports them, and pipeline preparation
  during the CPU presort. Automatic continuous-feature training accounts for
  estimated split work and whether the Metal splitter is ready. Intermediate
  workloads can fit on CPU while Metal prepares for a later fit.
- Load-aware automatic selection for intermediate continuous trees. The
  estimator samples macOS CPU activity and learns from repeated CPU and Metal
  fits, with separate timing histories for light and heavy CPU contention.

## [0.1.9] — 2026-12-03

### Added

- Added dense Lasso and ElasticNet, including sklearn patching, weighted and
  multi-target fits, positivity, and warm starts. Eligible fits use Ridge's
  precompiled Metal Gram product and check the dual gap on the original data.
  Wider dense fits can use a matrix-free Metal solve. Tall, moderate-width
  float32 fits use parallel CPU Gram products in automatic mode and can split
  the product across CPU and Metal on warm GPU fits. On the first eligible
  GPU fit, Accelerate builds the Gram matrix during Metal startup. Metal then
  computes part of the original-data dual-gap check.
  [Cold and warm benchmarks](docs/linear-family-forced-metal-performance.md)
- Added dense `mlxlearn.linear_model.Ridge` and support for `patch_sklearn(["Ridge"])`.
  Large fits can use Metal matrix products and iterative corrections. The solver
  checks the result against the weighted training data in double precision.
  It supports an unpenalized intercept, sample weights and a penalty per target.
  Fused Metal kernels prepare the design and solve multiple target penalties
  against a shared Gram matrix. [M4 Max benchmarks and numerical checks](docs/ridge-fusion-performance.md)
  The Apple silicon wheel includes precompiled pipelines for single-target fits.
  [Precompiled pipeline benchmarks](docs/ridge-precompiled-performance.md)
  First fits overlap Metal device selection with validation. Eligible single-target fits
  use a compact working design, and correlated designs can build a Nyström
  preconditioner on the GPU. Tall fits can form the Gram matrix and cross product
  with precompiled Metal kernels. Eligible tall and wide float64 fits compute a correction
  before the first GPU synchronization. [Cold and warm fit timings](docs/ridge-native-gram-performance.md)

### Changed

- Accelerated LinearRegression with streaming CPU moments and an exact Metal Gram
  path for eligible quantized data. The solver certifies rank and singular values.
  [CPU and Metal benchmarks](docs/linear-family-performance.md)
- Targeted linear-model patches avoid importing unrelated estimator families.

## [0.1.8] — 2026-12-01

### Added

- **Cost-based revival for `EMeans`** (`revival="cost"`, opt-in; the default
  `revival="mass"` is unchanged). Every five mini-batches, the centroids that
  are cheapest to remove (by the summed margin between their rows'
  second-nearest and nearest centroids) move onto the clusters with the
  longest axes, which are split at the Gaussian half-means along the axis. It
  follows the reference's rule (facebookresearch/faiss#5915). Because
  centroids keep moving during the last pass, its rows are sorted out before
  the closing means are taken: the rows of a moved centroid are assigned
  again, and the earlier rows of a split centroid go to the nearer half. On
  five embedding datasets at 16,384 centroids, held-out error fell in all 45
  seed-level comparisons: by 0.4–1.4% per dataset at one epoch and 0.2–0.7%
  at two and three. The mass rule needs 1.3–1.7 epochs to match one epoch and
  2.7 to more than 4 to match two. Fits take 6–11% longer at one epoch and
  1–6% at two (M4 Max, M5 Ultra). With more centroids than well-separated
  clusters the rule can end worse than the mass rule; the guide gives the
  measurements. It works with every precision, assignment route and finalizer
  and with spherical clustering. See the
  [guide](docs/e-means.md#cost-based-revival) and the
  [measurements](benchmarks/experiments/emeans-cost-revival-2026-11-24/README.md).
- The dense assignment kernels can return each row's margin, the distance to
  its second-nearest centroid minus the distance to its nearest
  (`assign(..., second=True)`), from the search they already do: the GEMM
  argmin, the fused tile, and the streaming float32 and BF16 tiles keep the
  second-smallest score next to the smallest. Labels and distances are
  bit-identical to the plain call.
- **Cost-based revival for `OMeans`** (`revival="cost"`, opt-in; the default
  `revival="mass"` is unchanged). The rule is `EMeans`', with each row's
  removal margin taken among the centroids its two-level search compared it
  with, as the reference's IVF training takes it within the probed lists.
  Moved centroids are linked from their donors like split children. The
  closing rows are sorted out as in `EMeans` when training ends, for the
  recency-weighted mean of a fit below two epochs as for the mean of the last
  pass: the rows of a moved centroid are assigned again, with the search of
  the fit, and the earlier rows of a split centroid go to the nearer half.
  On five embedding datasets at 16,384 centroids, held-out error fell in 55
  of 60 seed-level comparisons: by 0.5–0.9% at one epoch on four of them,
  with no gain on FB-SSNPP below two epochs, and by 0.2–0.6% at two and three
  epochs on all five. On those four the mass rule needs 1.2–1.8 epochs to
  match one epoch. Fits take 14–18% longer at one epoch and 8–16% longer at
  two (M5 Ultra), more at higher dimension. With more centroids than
  well-separated clusters the outcome depends on the mixture and on the
  search; the guide gives the measurements. See the
  [guide](docs/o-means.md#cost-based-revival) and the
  [measurements](benchmarks/experiments/omeans-cost-revival-2026-11-24/README.md).
- The two-level search can return each row's margin
  (`two_level_assign(..., second=True)`): the tiled scan and the scalar scan
  keep the second-smallest score of every probed cell next to the smallest,
  and the reduce step merges both over a row's probes and split links,
  counting every centroid once. Labels and winning scores are bit-identical
  to the plain call.
- `reroute_stats` sorts out closing rows in one kernel pass over rows read in
  place: a row with a twin goes to the nearer centroid, as `twin_route`
  decides it, and a row whose centroid changed is moved from one centroid's
  closing sums to the other's, as its offsets from the two centroids. Rows
  that stay where they were counted are not read.

- Loading an `EMeans` or `OMeans` estimator saved with 0.1.7 restores
  `revival="mass"`, so the estimator can be cloned and fitted again.

## [0.1.7] — 2026-11-23

### Added

- **Radius-neighbor search** (`radius_neighbors`, `radius_neighbors_graph`) on
  owned engines: a tree for low-dimensional data, a certified Metal Gram screen on
  centred coordinates, and exact host brute force for small calls. Membership is
  exact for the float32 coordinates (`S <= fl64(radius**2)`, ties resolved with
  integers) and identical on every engine; rows hold ascending training indices,
  or `(distance, index)` order with `sort_results=True`. Results are assembled as
  CSR batches, so graphs and predictions never build per-row Python objects.
- **`mlxlearn.neighbors.RadiusNeighborsClassifier`** and
  **`RadiusNeighborsRegressor`** — Layer 1 estimators and Layer 2 patched
  twins. Votes and averages use every training row inside `radius` and are
  vectorized; empty neighborhoods follow scikit-learn (`outlier_label` or `NaN`).
- Patched radius calls delegate whole calls to stock scikit-learn, configured
  like the user's estimator, for sparse queries, per-query or negative radii,
  values beyond float32 and callable weights. Automatic routing can also use
  stock when it predicts a faster search and certifies exact membership.
  Routing depends only on the call, never on earlier
  calls, so repeated calls are bitwise reproducible.
- `benchmarks/radius/`: a radius benchmark and calibration harness against
  scikit-learn's default, brute-force and `n_jobs=-1` configurations, with
  same-session controls of older sources.
- **`mlxlearn.linear_model.LinearRegression`**: dense ordinary least squares
  with multi-output targets and `sample_weight`. The certified paths solve on
  the host in float64: a threaded pass centres and weights the data exactly as
  scikit-learn does and accumulates a chunked Gram matrix; rank decisions are
  certified against rigorous rounding bounds and scikit-learn's own rounding
  band, with small singular directions measured on the data itself; graded
  spectra go to a threaded tiled QR and LAPACK `gelsd` on the small factor.
  Tiny and near-square problems, and ranks only scikit-learn's own rounding can
  decide, run a bit-identical copy of stock's computation in the working dtype
  (without stock's extra copies, so faster than stock on large fits). Every
  `gelsd` result is checked for plausibility and recomputed with `gelss` when it
  fails: Accelerate on macOS 27.2 can return garbage silently, and stock then
  returns a wrong model. `rank_`, `singular_` and the minimum-norm `coef_`
  follow the installed scikit-learn's cutoff (`tol` from 1.9,
  `max(n_samples, n_features) * eps` on 1.7 and 1.8), and errors match stock's
  on each version. With `device="gpu"` the solver runs on the host and
  records a `host-solve` diagnostic. Patched mode delegates positive and
  sparse fits to scikit-learn. For dense inputs, it selects a solver using
  [measured crossovers](docs/linear-regression-2026-11-22.md#routing).

## [0.1.6] — 2026-11-19

### Added

- MNIST-family o-means results: `OMeans` against `EMeans`, mlxlearn's `KMeans`
  and scikit-learn's `KMeans` and `MiniBatchKMeans` on MNIST, Fashion-MNIST and
  Kannada-MNIST at 1,024 to 8,192 centroids, on an M4 Max and an M5 Ultra. The
  README's MNIST section and the
  [experiment notes](benchmarks/experiments/mnist-family-2026-11-02/README.md#o-means)
  carry the tables, and the o-means guide lists the limit they found: little
  gain on small data.

### Changed

- `mlxlearn.cluster.KMeans` seeds `init="k-means++"` through a Metal screen
  instead of calling scikit-learn's helper on the host. A kernel proves in
  float32, with a rigorous error bound, which (candidate, row) pairs a
  candidate center leaves unchanged; for inputs with at least 256 features it
  first compares 64-dimensional images of the rows. The host evaluates the
  remaining pairs in float64 and keeps the helper's expressions for sampling
  and potentials. A `random_state` selects the rows
  `sklearn.cluster.kmeans_plusplus` selects on the same machine: every step is
  certified with interval bounds, and a seeding that cannot be certified runs
  the helper itself. On MNIST (60,000 x 784, M4 Max) seeding takes 0.9 s for
  1,024 centers and 5.4 s for 8,192, against 27 s and 217 s for the helper,
  and the default fit takes 4.4 s at 4,096 centers, down from 110 s. See
  [docs/k-means.md](docs/k-means.md#k-means-initialization) and
  `benchmarks/experiments/kmeans-plusplus-2026-11-19`.
- `OMeans(assignment="auto")` keeps the full search for fits shorter than two
  epochs on M1 Ultra and M5 Ultra unless the probes are expected to cover at
  most 36% of the centroids, instead of one half. On M5 Ultra such fits
  in that band ran at 0.93–1.45× of e-means' speed, including 7–11% losses on
  the MNIST-family datasets at 4,096 centroids; with the full search those
  fits now run at 0.97× of e-means' speed. With the default cells and
  probes this affects 2,176 to 4,223 centroids at 512 features or more. M4
  Max, fits of two epochs or more (the default is three), and
  `assignment="two_level"` are unchanged. `recipe_["search_reason"]` names
  the case.

## [0.1.5] — 2026-11-19

### Added

- `mlxlearn.cluster.OMeans`: e-means with a two-level nearest-centroid search,
  after the o-means post and the `contrib/o_means` package of the
  owlgebra-ai/faiss fork. Centroids are grouped into coarse cells kept sorted
  in an assignment mirror; each training row is compared only with the
  centroids of its nearest cells. Cells are re-filed every five batches in the
  first pass and rebuilt every half pass afterwards, split links reach newly
  created centroids, and fits shorter than two epochs end with a
  recency-weighted mean. New Metal kernels bucket (row, cell) pairs with
  integer atomics and scan each cell's contiguous centroid block with matrix
  tiles; nothing is read back to the host between batches. Float32 and BF16
  assignment are supported. `assignment="auto"` selects the two-level search
  on M1 Ultra, M4 Max and M5 Ultra where the probes cover at most half of the
  centroids, and returns to the full search when a fit's cells are too uneven
  to save comparisons. Final labels, `predict` and `score` always use a full
  search. See [docs/o-means.md](docs/o-means.md).
- `benchmarks/e_means/two_level_bench.py`, `omeans_compare.py`,
  `omeans_interleaved.py`, `omeans_report.py`, `omeans_centroid_sweep.py` and
  `omeans_device_fits.py`: kernel-level and fit-level comparisons of o-means
  with e-means, with per-record source hashes. Timed calls wait for nominal
  macOS thermal pressure and record the level; the report rejects throttled,
  mixed or incomplete campaigns. `omeans_interleaved` times all
  configurations in turn, for laptops whose GPU throttles under sustained
  load. Results:
  [docs/o-means-benchmarks-2026-11-18.md](docs/o-means-benchmarks-2026-11-18.md)
  (M5 Ultra) and
  [docs/o-means-benchmarks-m4-max-2026-11-19.md](docs/o-means-benchmarks-m4-max-2026-11-19.md)
  (M4 Max, interleaved).
- MNIST-family O-means benchmark and summary scripts under
  `benchmarks/experiments/mnist-family-2026-11-02/`.

## [0.1.4] — 2026-11-18

### Fixed

- Large exact-neighbor queries no longer sort float32 Gram tiles wider than
  `2**20` columns, avoiding incorrect MLX sort orders at `2**21` training rows
  and above. Candidate certification and exact merging still cover all tiles.
- Exact nearest neighbors on M5-generation GPUs. On macOS 26.2+, MLX runs
  float32 matrix products on the M5 GPU neural accelerators with TF32 operands
  by default. The general GPU path's Gram screen assumes binary32 rounding, so
  its lower bounds could exceed exact distances, by up to 7.9e8 on monotone
  data, and certify wrong neighbor indices. GPUs that may take that route
  (generation 17+, or an unrecognised architecture) now compute the screen with
  a dedicated binary32 kernel that matches MLX's own fp32 GEMM speed. Earlier
  GPUs keep `mx.matmul`, with unchanged results and speed.
- Float32 matrix products everywhere else on M5-generation GPUs. The same TF32
  route costs thousands of binary32 ulps of `|a| @ |b|`, against about five on
  M4. It broke 65 tests on an M5 Ultra across PCA (every GPU solver, transforms
  and scores), KMeans/EMeans float32 assignment and transforms, multinomial
  logistic regression, SVC kernel tiles and the logistic Hessian sketch. Those
  products now go through one shared binary32 kernel
  (`mlxlearn_device._binary32`) that handles transposed operands without
  copies, fuses `addmm` epilogues and splits long reductions. On M5 it ran
  0.64-1.11x MLX's own fp32 GEMM time across 19 measured shapes. End to end,
  every measured estimator matched or beat MLX with `MLX_ENABLE_TF32=0`. On
  M1-M4 the original MLX expressions run unchanged: outputs are bit-identical
  and speed is within noise. The BF16 e-means baseline keeps MLX's GEMM, since
  TF32 represents BF16 operands exactly.
- Orthonormal PCA components from the wide GPU `svd_solver="full"` path
  (`n_samples < n_features`). It builds components as `U.T @ X_c / s` from the
  float32 dual-Gram eigenvectors, which are orthogonal to only about
  `eps * s_0**2 / (s_i * s_j)`: 2e-4 was measured inside the well-conditioned
  head. On `test_pca_wide_matrix_parity`'s 128x512 fixture, 35 of seeds 0-39
  exceeded `max|C @ C.T - I| = 1e-5` on an M4 Max and 38 on an M5 Ultra; the
  test seed passed on M4 by luck at 9.7e-6. The head rows now go through one
  row-ordered Cholesky QR: a float32 GPU Gram matrix, a float64 host
  factorization, and a GPU correction applied as `V + (inv(L) - I) @ V`. The
  single-precision tail SVD rows get the same pass. All 40 seeds now stay at or
  below 1.6e-7 on both machines. So do spectra that reach the tail branch (down
  to 1e-4 * s_0), which measured up to 2.3e-4 before. Components also move
  slightly closer to scikit-learn's. This changes results on every GPU
  generation, M1-M4 included. Wide `full` fits without a tail take 11-22%
  longer: +0.3 ms at 128x512, +0.7 ms at 300x900, 186 -> 214 ms at 2000x8192
  on M4 Max (172 -> 198 ms on M5 Ultra). A 1000x4096 fit that runs the tail
  branch took 1-2% longer.
- A crash in the same wide GPU `svd_solver="full"` path when exactly one
  component clears the head threshold, as with one dominant direction over
  small noise: `ValueError: Cannot convert DLPack arrays with negative strides`.
  MLX's CPU `eigh` returns column-major eigenvectors, and a single column of
  them read in descending order is a negative-stride view that NumPy still
  calls contiguous, so it reached `mx.array` uncopied. The PCA solver's float32
  upload now copies any view with a negative stride.
- Trailing components of the same wide GPU `svd_solver="full"` path. After the
  deflated tail SVD it replaced every component whose singular value fell below
  `s_0 * max(n_samples, n_features) * 1e-7` (4e-4 * s_0 at 4096 features,
  2e-3 at 20000) with a basis vector orthogonalized against the others, while
  `singular_values_` and `explained_variance_` still reported the tail SVD's
  values for it. Those components were unrelated to scikit-learn's (|cos| at
  most 0.05). Their whitened scores had standard deviations of 0.0005-0.76
  instead of 1 on spectra down to 1e-4 * s_0, and 270 on steeper ones.
  `fit_transform` was off by 1.6e-4 to 2e-3 relative. From about 316,000
  features on, the cut reached into the head rows: it replaced 5 of 7
  components of an 8 x 1,000,000 fit and left `fit_transform` off by 0.1.
  The tail SVD's own rows are kept now. Over 26 measured shapes and spectra,
  on both M4 Max and M5 Ultra, rows down to 1e-4 * s_0 land 4e-5 to 2.5e-3 from
  float64, with subspace angles of 4e-6 to 7e-4. That is as close as the rows
  above the old cut-off, as close as the tall GPU path at the same
  singular-value ratios, and closer than the host float32 SVD (up to 0.83).
  Neither of those paths ever cut rows. Only rows below a few `eps * s_0` stay
  arbitrary, as in any SVD of rank-deficient data. `fit_transform` now matches
  scikit-learn to 6e-5. The deflation leaves the smallest tail rows up to 1.3e-4
  off the head, so the tail is projected off the head once on the GPU before
  its Cholesky QR. All components stay orthonormal to 1.6e-7. Fits that cut
  rows got faster, because the replacement was a Python loop: on M4 Max,
  21 -> 15 ms at 128x8192, 263 -> 119 ms at 1000x4096 and 2235 -> 568 ms at
  2000x8192. Tail-branch fits that cut nothing take the same time.

### Changed

- Large FP32 Lloyd and e-means assignments on M4 Max reduce scores inside
  GPU tiles. Lloyd also checks whether center separation proves that a point
  keeps its previous label. See the [assignment and fit benchmarks](docs/clustering-assignment-2026-11-17.md).
  Mixed Lloyd tiles respect the configured assignment batch size.
- On M4 GPUs, large exact kNN searches can use taller query tiles and shorter
  training tiles at workspace budgets of 64–512 MiB. The general GPU search
  finishes each intermediate query block before allocating the next block's
  workspace. See the [timing and memory measurements](docs/knn-tight-budgets-2026-11-17.md).
- SVC training reuses kernel rows across native working sets when the full
  Gram matrix exceeds `cache_size`. Each binary subproblem keeps recently
  requested rows within its existing kernel-row budget after reserving room
  for the next fetch.
- Exact kNN candidate selection uses GPU-specific partial-selection regions
  and a chunk-minimum threshold that safely rejects values outside the top-k.
  Uncertified Gram, fused, compact and integer-screen rows use partitioned
  exact scans and exact merges. Valid candidate distances additionally bound
  the fused, compact and integer fallbacks, reducing expensive comparisons on
  tied data without changing distance or index ordering.
- The resident and NumPy-facing neighbor APIs share memory-budget tile
  planning. The resident general search can use larger tiles on machines with
  sufficient memory while retaining explicit block sizes, CPU bounds and
  NumPy-free operation. Host tuning contexts remain scoped to the host API.
  See the [integration report](docs/knn-integration-2026-11-17.md) for the
  combined validation, benchmark protocol and performance limits.

### Measured

- The [Lloyd-25 rerun](docs/k-means-lloyd25-streaming-assignment-2026-11-17.md)
  measures streaming assignment on four 10M-vector datasets and includes a
  same-session control using the earlier GEMM implementation.
- On four 10M-vector datasets with 65,536 centers, Metal e-means at its two- or
  three-epoch budget ran **6.50–9.27×** faster than 25-iteration Metal KMeans
  with final labels in both timers, and **8.30–13.34×** faster on training
  alone. Its test MSE relative to Lloyd at 25 ranged from **−0.27% to +0.18%**:
  lower on SIFT and SimSearchNet++, higher on DEEP and SPACEV. The 0.1.3
  comparison held the pass budget equal, which makes the two runtimes equal by
  construction. These are single-seed, single-fit results and DINO was not
  run; see the [Lloyd-25 addendum](docs/k-means-lloyd25-reference-2026-11-17.md).
- Reran the MNIST, Fashion-MNIST and Kannada-MNIST benchmarks for
  LogisticRegression, KNeighborsClassifier, SVC and PCA on an M1 Ultra, an M4
  Max and an M5 Ultra, with an identical software stack, at `aa729e5`, before
  the SVC and kNN changes above. Converged logistic regression fit
  **15.4–20.7×**, **7.1–12.5×** and **9.5–14.4×** faster than scikit-learn.
  KNN prediction was **14.3–15.7×**, **11.6–12.2×** and **13.2–14.5×**
  faster, and SVC fits at the default cache were **18.2–23.6×**,
  **13.0–17.4×** and **15.4–19.6×** faster. Every KNN neighbor set was exact on
  every machine, and SVC predictions agreed with scikit-learn's on 99.98–100% of
  rows. On the M5, binary32 PCA fits take about 1.3× as long as the earlier TF32
  ones, with components about 100× closer to a float64 reference. See the
  [three-machine results](benchmarks/experiments/mnist-family-2026-11-16/README.md).

## [0.1.3] — 2026-11-15

### Added

- `mlxlearn.cluster.EMeans` implements the paper and pinned Faiss e-means
  recipes on Apple Silicon GPUs. It supports FP32, FP16, and native BF16
  assignment, final nearest-centroid labels and inertia, spherical clustering,
  and the published finalization choices. See the [estimator guide](docs/e-means.md).
- `mlxlearn.cluster.KMeans` implements dense FP32 Lloyd clustering on Metal with
  scikit-learn-style `fit`, `predict`, `transform`, and `score` methods, multiple
  initializations, bounded work tiles, and final labels and inertia. See the
  [KMeans guide](docs/k-means.md).
- Reproducible benchmark drivers, pinned source archives, raw results, and
  hardware and quality reports for the paper datasets and Faiss reference.

### Measured

- On five 10M-vector datasets with 65,536 centers and matched FP32 pass budgets,
  Metal KMeans ran **1.96–6.19×** faster than scikit-learn KMeans with test-MSE
  differences under **0.003%**. Metal e-means reduced test MSE by **1.43–4.48%**
  compared with Metal KMeans at those budgets. These are single-seed, single-fit
  results; see the [complete comparison](docs/k-means-10m-comparison-2026-11-15.md)
  for memory, timings, and limits.

## [0.1.2] — 2026-11-11

### Added

- `mlxlearn.decomposition.PCA`, also available through `patch_sklearn()`, with
  dense covariance and randomized GPU solvers, host `full` and `arpack` solvers,
  whitening, inverse transforms, and probabilistic scores.
- Regression coverage for shifted inputs, per-feature covariance cancellation,
  whitening, randomized component orthogonality and overflow, low residual
  variance, batch-independent scores, and mixed-dtype or strided transforms.

### Changed

- PCA routes each solver by its measured crossover: `covariance_eigh` reaches
  the GPU from 8·10⁶ elements or 512 features, `randomized` from 8·10⁶ elements,
  while `full` and `arpack` use the host. Below those floors, patched estimators
  delegate fits to scikit-learn and direct estimators use the host path. See the
  [crossover study](docs/benchmarks.md#pca--the-solver-decides).
- Float64 PCA input uses a parallel narrowing cast with a combined range check
  for GPU work. Transforms select their backend before preparing input, avoiding
  unused float32 casts on host projections. Small float64 batches use the host;
  projection centers first when necessary to preserve precision.
- High-component, low-rank randomized PCA tries a host randomized solve when the
  GPU Gram iteration fails its numerical checks, using a full float64 SVD only
  when the randomized result also fails validation. This removes the unnecessary
  full-SVD slowdown while retaining the accuracy fallback.

### Fixed

- Large offsets no longer erase float64 variation during narrowing. Covariance
  centering guards check every feature, and shifted whitening agrees between
  `fit_transform` and `transform` on both CPU and GPU paths.
- Randomized PCA preserves component orthogonality and resolvable singular values
  on rapidly decaying spectra, rescales power iterations to prevent overflow,
  and computes small residual variance without catastrophic cancellation.
- Probabilistic PCA scores remain consistent across batch sizes when fitted
  noise variance is small.
- Mixed float32-fit/float64-query projections compute the mean offset in float64.
  Tiny query variations, strided arrays, original-input range checks, and NaN/Inf
  validation remain covered by regression tests.

### Measured

- Reran 24 MNIST-family configurations, 18 earlier synthetic cases, and 12 scaling
  cases through one million rows. With float64 input and 32 components,
  million-row fits at 256 and 1,024 features measured **5.24×** and **12.36×**
  faster than scikit-learn; full-training transforms measured **2.42×** and
  **1.62×** faster. Short-query results varied with the measurement sequence:
  the 1,024-feature float64 query took 13.35 ms versus scikit-learn's 3.27 ms
  immediately after the full-training transform, and 2.10 ms versus 2.76 ms
  in a separate query-only run after fitting. See the
  [complete results, limitations, and reproduction commands](docs/benchmarks.md#pca-million-row-and-image-rerun).

## [0.1.1] — 2026-11-02

### Changed

- SVC now solves eligible subproblems with native hierarchical working sets,
  batches GPU kernel-row requests within the configured cache budget, and
  certifies convergence using a reconstructed full gradient. The native pair
  solver implements active-set shrinking. Inference reuses owned support-vector
  preparation and RBF norms, with exact mutation checks and safe pickle/refit
  behavior. Public tolerances and iteration budgets are preserved. See the
  [additional speedups, source study and limitations](docs/svc-working-set-2026-10-31.md).
- SVC now uses a native float64 SMO loop with fused gradient/working-set scans
  and a bounded native row cache. Metal kernels fuse nonlinear transforms and
  on-demand row evaluation; native CPU routines replace NumPy statistics,
  prediction reductions and multiclass voting. The exact C-SVC objective,
  float32 kernel/float64 optimizer precision split, public API, and conservative
  automatic routing remain intact. Final KKT diagnostics now describe the
  returned iterate even when the iteration budget is exhausted. See the
  [benchmarks and validation](docs/svc-native-2026-10-31.md).
- Native KNN selection for `k=5` now validates dot products and selects exact
  integer neighbors in one pass, committing private results only after every
  row passes. Precision, canonical ties, malformed-input checks and error
  precedence are preserved. All 432 Digits GPU-control comparisons now win,
  with a minimum 1.047× speedup; the former weighted-regression miss is
  1.051× paired / 1.079× ratio-of-medians faster than historical GPU. The full
  six-panel rerun retains all startup/first-query wins against the three sklearn
  configurations, all 81 explicit Gaussian-distribution broad wins and all 108
  clustered/offset broad wins. All 1,474 tests
  pass on sklearn 1.7, 1.8 and 1.9, plus 65 harness checks and 14,472 broad
  numerical audits. Repeated Breast Cancer and smaller first-query losses
  against preceding automatic remain; an exact-native A/B/A probe does not
  reproduce the large Breast losses. See the [complete results and limitations](docs/knn-digits-fix-2026-10-30.md).
- Direct KNN estimators now use sklearn's public estimator interfaces without
  eagerly importing its concrete neighbor classes. Direct instances no longer
  inherit those stock classes; patched variants retain stock inheritance and
  graph-helper compatibility. Constructors, validation, metadata, scoring, graphs, radius
  operations and older saved models remain covered. Native integer selection
  and concentrated-feature scans are faster without changing precision or GPU
  kernels. In 450 fresh processes, all 18 fixture medians beat all three sklearn
  configurations on total startup-to-result, with imports included and 15–18%
  lower latency. All 1,408 relevant tests pass on sklearn 1.7, 1.8 and 1.9;
  65 harness checks and 14,472 current broad audits also pass. Some isolated
  fresh-process first-query subphases and legacy GPU comparisons still regress;
  initialized fresh-model first-query and combined fit/query medians improve on
  all 18 fixtures versus both prior automatic and the three sklearn settings; see the
  [complete startup results and compatibility limits](docs/knn-startup-fix-2026-10-30.md).
- The earlier KNN latency revision fused certified integer Gram selection in
  the native CPU extension and computed feature ranges with a bit-preserving
  native helper. Eligible host fits deferred GPU probing, and CPU classifier
  predictions avoided GPU voting imports. Native loading moved into API setup;
  its cost remained included in cold startup measurements. All 27 warmed Digits
  cells improved 1.82–2.45× over the preceding automatic build, and all 162
  targeted medians beat the three sklearn
  configurations in that run. Its 1,191 relevant tests and 14,472 broad accuracy
  audits passed. Total process startup lost to sklearn auto on 11 of 18
  fixtures, and some controlled cells regressed against earlier implementations;
  see the [latency results and limitations](docs/knn-latency-fix-2026-10-30.md).
- KNN now captures an automatic CPU/GPU policy at fit and routes each query
  batch by size and certified data properties. The optional compiled CPU scan
  resolves ambiguous distances and ties exactly; portable CPU search retains
  the same ordering contract. Explicit device choices remain fixed, and the
  preceding GPU kernels are unchanged. Its original benchmark run recorded all
  162 targeted small/single-query medians beating the three sklearn configurations,
  with 1,025 relevant tests passing; see the
  [original results and limitations](docs/knn-auto-dispatch-2026-10-30.md).
- Small KNN GPU workloads now combine direct screening, selection, precision
  certification and exact fallback in one launch. Conservative fallback pruning
  preserves boundary ties, and compiled calls retain independent training/query
  inputs. Canonical finite float32 queries skip repeated generic conversion while
  retaining sklearn feature checks. The established large-batch routes remain
  unchanged; see the [small-workload results](docs/knn-small-workload-fix-2026-10-30.md).
- KNN compiles reusable Gram preparation and evaluates it with the first query,
  removing a separate GPU submission and synchronization. Shape-only sampling
  plans reuse indices without caching training values or results. All six
  controlled 128-feature Gaussian fresh-fit cases beat both preceding builds;
  clustered/offset gains and precision checks remain intact. The full sklearn
  rerun passes all 14,472 current audits and 714 relevant tests pass; see the
  [fresh-fit fix and complete results](docs/knn-gaussian-fresh-fix-2026-10-30.md).
- KNN routes tight clusters to the existing precise direct scan and uses guarded
  exact centering for integer screening on large-offset data. Final distances,
  exact tie ordering and complete fallback retain the original coordinates.
  Cached distribution and scale decisions share one small owned-training sample;
  automatic memory plans remain distinct from explicitly requested tiles.
  All 108 targeted clustered/offset medians beat the three sklearn baselines;
  see the [full rerun and precision validation](docs/knn-distribution-fix-2026-10-30.md).
- KNN searches with 33–256 features and k<=8 now fuse shortlist refinement,
  precise ordering and omission certification, and retain k+2 candidates.
  The distance bounds, exact comparisons and exhaustive fallback are unchanged.
  See the [128-feature fix and complete v3 benchmarks](docs/knn-128-feature-fix-2026-10-30.md).
- KNN now resolves close GPU neighbors using guarded higher-precision comparisons
  and exact original-coordinate integer ordering when necessary. General GPU
  screening certifies omitted candidates; CPU search selects from direct float64
  distance tiles. This fixes rounded cutoff ties and copied-row loss from Gram
  cancellation. Candidate refinement shares precision work across GPU lanes,
  large lists verify an initial sort, and native fit preserves subnormal bits.
  See the [precision fixes and full v3 rerun](docs/knn-precision-fix-2026-10-30.md).
- Large native float32 KNN inputs now use a vectorized finiteness check while
  retaining sklearn validation errors and independently owned fit storage.
  This removes the residual unequal-scale fresh-fit cost without changing
  the Gaussian search path. See the [fresh-fit comparison against v3](docs/knn-fresh-fit-fix-2026-10-29.md).
- Guarded integer KNN dispatch with a cached estimate of training feature
  variation. Unequal-scale data retains the compact filter, avoiding costly
  integer-certificate fallbacks while preserving the Gaussian fast path.
  Distance arithmetic and both numerical certificates are unchanged. See the
  [regression tests and v3 comparisons](docs/knn-scale-regression-fix-2026-10-29.md).
- Large-batch KNN now uses compact training storage, conservative quantization
  bounds, packed candidate keys and short local lists, followed by original
  float32 refinement and exact fallback. GPU fits defer the independent host
  mirror until radius queries, pickling or private-state access needs it. On
  50,000 × 32 data, all 54 search/inference operation–dataset medians across two
  runs exceed default-thread sklearn by 2.10–3.02×, including fresh fit plus
  query. See the [complete benchmark tables](docs/knn-v3-2026-10-28.md) and
  [numerical argument](docs/knn-compact-certificate.md).
- Further optimized paired KNN scans with packed four-feature reads and named
  scalar candidate state for k=5, preserving compensated arithmetic and input-view
  support. Wide-float fits reuse their private checked conversion buffer instead
  of copying it again. A controlled idle/warmup experiment now distinguishes
  intermittent latency from fully warmed measurements; see the
  [implementation and complete comparison](docs/knn-v2-2026-10-28.md), including
  retained speed-target misses and regression results.
- KNN uses a shared NumPy-free MLX search core, with an experimental
  `mlxlearn_device.fit_neighbors` API. Small searches fuse compensated Euclidean
  distances and top-k selection; wider searches retain centered matrix products
  with bounded candidate selection and fused refinement. Classifier voting stays
  on-device, uniform weights skip distance output, and float64 input preparation
  reuses logistic regression's checked conversion. Tie selection, original-coordinate
  refinement, self-exclusion and target ownership are covered by new regression
  tests. See the [implementation and benchmark report](docs/knn-pipeline-2026-10-28.md).
  A subsequent pass increases direct-scan parallelism, shares training loads
  between query pairs, moves overflow recovery out of the feature loop and
  removes a redundant fit copy and synchronization. See the
  [three-dataset follow-up](docs/knn-acceleration-2026-10-28.md) for measured
  improvements and the remaining gap to consistent 2× default-thread sklearn.
- The native binary logistic step now runs one fused line-search pass for
  every feature count. The narrow line-search kernel and its unconditional
  backward pass are gone; designs of at most 128 features use two new
  kernels that batch four rows per SIMD group (eight lanes per row at up to
  32 features), and one shared geometry table serves the MLX step, the
  native command loop and the device bridge. Iteration counts, objective
  gaps and prediction agreement in the independent accuracy audit are
  unchanged; see the [report](docs/fused-narrow-kernel-2026-10-27.md).
- Every GPU logistic fit now prepares its input through the fused
  centering pass, including fits without an intercept, fewer than 512
  features or fewer than four million elements. The separate upload,
  centering and initialization kernels of the older route are deleted. The
  owned copy and the initial statistics are bitwise what those kernels
  produced; the per-column mean now comes from the statistics kernel of
  the former wide route, which agrees with the deleted centering kernel to
  one float32 ulp, so intercept fits of fewer than 512 features or four
  million elements can move at float32 rounding level with the same
  iteration counts. Intercept fits of 512 to 4,096 features below four
  million elements (reachable only with `force_backend="mlx"`) now take the
  native command loop, the scale-skew threshold and the optional Hessian
  sketch like larger ones. The borrowed input stays owned until the fit has
  drained the device, and a fit without an intercept on float64 input now
  holds one owned float32 copy of the design during `fit` where it used to
  solve on a view of its private conversion. With both changes the
  500,000 × 32 and 500,000 × 128 fits measure 6.30 ms and 13.20 ms (11.8×
  and 5.8× stock sklearn, down from 13.86 ms and 23.96 ms) on the measured
  M4 Max.
- The generic L-BFGS solvers (multinomial, CPU and generic weighted fits)
  no longer stop at the first failed line search along a quasi-Newton
  direction: they clear the curvature history and retry once along the
  gradient when evaluations remain in the iteration's `max_line_search`
  budget. A failed retry or exhausted budget ends the run with
  `line-search-failure`. Both searches share that limit. A stale history on a
  badly scaled problem could
  otherwise end a fit at the first direction along which the float32
  objective shows no decrease; runs that never fail a search are unchanged,
  and a fit that has reached its float32 objective floor still stops with
  the same reason.
- Stabilized small Metal logistic loss differences against fast-math
  reassociation so line searches retain meaningful decreases across GPU and
  macOS versions. Weighted native fits use a small internal stopping reserve
  to account for rounding in the running loss estimate; convergence still
  requires the existing independent gradient and objective checks. Native
  command-loop initialization now supports
  isolated Python 3.12+ subinterpreters while preserving the Python 3.10
  stable ABI and per-interpreter buffer ownership. The [compatibility report](docs/ci-compatibility-2026-10-27.md)
  records the tests and supplemental accuracy panel.
- Binary and multinomial intercept refinement now preserve small represented
  loss changes with explicit stable arithmetic. This lets shifted weighted
  softmax fits certify their original-coordinate gradients across Metal
  implementations without changing the requested stopping tolerance.

- Rechecked the three original tall-data fixtures after the solver changes:
  complete GPU fits reached 5.24×, 3.05× and 2.64× stock sklearn on the
  measured M4 Max, with independent accuracy checks on every measured fit.
  The [rerun report](docs/tall-logistic-recheck-2026-10-27.md) records the
  method and raw results; the full suite passes 1,118 tests.

- Wide GPU L-BFGS directions now use a cooperative 256-thread recurrence,
  retaining the scalar metric and 32-thread narrow path. Selected strongly
  scale-skewed wide binary fits use a bounded L-BFGS warm start followed by
  native Metal Newton-CG, with a numerical dual-gap diagnostic and compensated
  original-input gradient check. Weakly regularized inputs retain L-BFGS.
  The [development report](docs/rank-safe-newton-performance-2026-10-27.md)
  records the final timing panels, independent accuracy references, general
  rank-deficiency checks and validation status. Ordinary 20,000 × 4,096 fits
  are about twice as fast as the frozen implementation and default sklearn
  on the measured Apple M4 Max; gains are not uniform across all workloads.
- Added a private NumPy-free GPU Hessian-vector building block and additional
  4,096-feature benchmark stress cases. It was initially kept separate from
  model fitting. The [ill-conditioned solver investigation](docs/ill-conditioned-hvp-investigation-2026-10-27.md)
  documents the remaining objective gap and candidate solver limitations.
- Wide binary GPU fits now use a stricter relative loss-progress check, and
  seeded resident-device fits use a small reserve in their native stopping
  tolerance while retaining the independent compensated certificate. The
  [wide accuracy report](docs/wide-accuracy-device-repair-2026-10-27.md)
  records the runtime cost and a remaining ill-conditioned objective gap.
- Weighted binary GPU fits now require an additional two-step relative loss
  progress check before convergence is reported. The GPU generic fallback uses
  a stricter weighted gradient threshold. Both are empirical safeguards, not
  objective-error bounds; iteration limits and nonconvergence warnings remain.
  A failed managed native line search is no longer promoted by a small direct
  gradient alone. See the [weighted accuracy investigation](docs/weighted-wide-investigation-2026-10-27.md).
- Long native binary GPU fits now submit up to 16 optimizer iterations per
  command buffer after the first 32 accepted steps, capped by the remaining
  budget. Earlier checks, optimization math, and convergence criteria remain
  unchanged. The [investigation](docs/sketch-weighted-optimization-2026-10-27.md)
  records both the weighted improvement and unresolved sketch and accuracy limits.
- Added an experimental NumPy-free `mlxlearn_device.fit_logistic` runtime path
  for binary float32 MLX arrays and GPU Hessian-sketch L-BFGS history seeding.
  The device check uses compensated GPU arithmetic without a formal error bound;
  unsupported data and unsuccessful fits are reported explicitly. The existing
  distribution continues to depend on NumPy and scikit-learn.
- The sklearn-compatible binary GPU solver supports an opt-in sketch via private
  tuning, and tightens the internal gradient threshold for strongly scale-skewed
  prepared inputs. This fixes the reproduced objective gaps but is not a general
  objective-parity guarantee. See the [device and Hessian-sketch report](docs/gpu-hessian-device-logistic-2026-10-27.md).
- Native binary optimization now accounts for attempted iterations and resumes
  from the checked parameters with only the remaining budget; it never silently
  restarts an exhausted fit. Strongly skewed, wide, unseeded fits use the GPU
  managed loop directly to avoid spending their budget on a problematic native
  trajectory. The device score uses coalesced compensated gradient reductions
  with a bounded-workspace fallback.

- Logistic convergence checks now account for the original feature coordinates
  after centering, without changing the centered optimization objective or search
  gradients. When a heuristic indicates rounding risk, a selective CPU float64
  certificate evaluates the returned model against the caller's input. Stalled
  centered fits may refine intercepts within the existing iteration budget;
  unresolved cases report nonconvergence. The certificate trigger is not a
  global rounding-error bound, and some heavily shifted multinomial stress cases
  still do not converge at the requested tolerance.
- A two-step average of accepted loss progress is used as an
  additional stopping condition for native binary fits with at least 2,048
  features. This remains a heuristic, not a general guarantee of objective
  parity. See
  the [convergence investigation](docs/convergence-accuracy-2026-10-27.md).
- Added an optional Apple Silicon native Metal command loop for prepared wide
  binary logistic fits. It retains MLX arrays, DLPack capsules and pending
  command buffers until completion is known, including exceptional and
  interpreter-teardown paths. Only stable MLX 0.32.x uses this bridge; other
  versions and unavailable extensions retain the established solver.
- Native command submission now checks after eight steps, then after one more,
  then in bounded groups of four. This reduces redundant dispatches when a
  weighted fit converges on its ninth step; final direct certification remains.
- Apple Silicon development wheels now include a CPython stable-ABI extension;
  source builds without the optional extension retain the existing solver.
- Wide logistic GPU preparation now combines input validation and centering with
  native binary initialization, removing separate matrix passes. Large contiguous
  float64 inputs use bit-equivalent NumPy conversion in temporary worker blocks.
  Borrowed input storage remains alive through GPU evaluation and cleanup;
  that preparation change retained the then-current convergence checks.
- The wide benchmark accepts a complete frozen-package reference archive, isolates
  lazily imported Metal kernels, and preserves failed quality rows. Stage profiling
  accounts for preparation moved outside the optimizer timer.
- Wide binary GPU logistic steps now fuse line-search loss differences with the
  first candidate's gradient in one matrix pass. Acceptance selects that gradient
  only when the corresponding step is accepted; backtracking retains a separate
  gradient evaluation, and direct final convergence verification remains required.
- GPU logistic input validation combines finiteness checking with an owned copy
  of float32 inputs. Float64 inputs reuse their checked private conversion without
  a second CPU scan or upload copy. Caller-owned inputs remain isolated from fit.
- Added `python -m benchmarks.logistic_wide --profile full --dtype both --threads 1`
  with a source-hashed frozen baseline, and `python -m benchmarks.logistic_profile`
  for reproducible stage profiling.
- Binary GPU logistic regression now uses handwritten Metal C++ kernels for
  L-BFGS history and directions, fused directional projection and batched Armijo
  search, residual updates, and tiled gradient reductions. A curvature-scaled
  first step reduces matrix passes; a direct final objective and gradient check
  certifies convergence. CPU and multinomial fits retain the fused solver.
- Float64 range validation avoids matrix-sized masked and absolute-value copies.
  Logistic centering now runs on the selected device and corrects the intercept
  using the exact float32 shift that was applied.
- Added `python -m benchmarks.logistic_native --profile full --dtype both` for
  fresh-fit comparisons with the prior fused solver and stock scikit-learn.
- Logistic regression now keeps optimizer vectors and curvature history on the
  selected MLX device and uses kernel fusion for the L-BFGS recursion, updates,
  loss, gradient, and directional derivative. It synchronizes small statistics
  batches at control decisions, preserving adaptive strong-Wolfe line search,
  host float64 loss accumulation, centering and gradient-based convergence.
- Signed binary logits and explicitly shifted multinomial logits reduce loss
  cancellation in float32. Exact unit weights use the unweighted compiled graph.
- Added a reproducible full-fit comparison against the previous solver and stock
  scikit-learn, including convergence and independent float64 quality checks:
  `python -m benchmarks.logistic_gpu --profile full`.

### Fixed

- The L-BFGS curvature floor is relative to the pair (`sᵀy > min_curvature·yᵀy`,
  in the native solver's metric) in the Metal direction kernel, the native
  command loop and both Python solvers. The former `max(yᵀy, 1)` form was an
  absolute 1e-12 floor whenever one feature's scale made `yᵀH₀y` small, which
  rejected every valid pair, froze the history and left a 1e5-scaled design at
  the null model (accuracy 0.51 against scikit-learn's 0.86). The MLX loop now
  also treats accepted steps that leave every cached logit unchanged as a
  stall: it resets the history once, then reports a failed search so the
  intercept polish and float64 certificate run instead of spending `max_iter`.
- Zero, subnormal, and finite tolerances above float32's maximum no longer
  raise on the Newton route; such fits stay on L-BFGS. Native tolerance
  conversion clamps large finite values before casting, without overflow
  warnings or relaxing the requested threshold.
- Fits with 512 to 2047 features and an initial curvature-diagonal spread
  greater than the reciprocal of float32 epsilon now use the existing
  Newton-CG refinement when its regularization and device requirements are
  met. This avoids large objective gaps from L-BFGS history roundoff on
  extremely scaled columns, while retaining the original objective,
  accepted-step budget and independent convergence checks. Newton routing
  also checks CG's 64 MiB workspace limit before spending a warm-start budget;
  unsupported shapes keep the full L-BFGS budget.
- Native CG no longer discards positive low-curvature directions merely
  because an earlier direction had much higher curvature when every feature's
  regularization is at least the Newton routing floor. That cutoff stalled
  even a diagonal positive-definite system with a 1e10 curvature spread.
  Weakly regularized systems retain the original cutoff to limit null-space
  drift; finite/positive curvature, residual, budget and outer convergence
  checks remain in force.
- The `MLXLEARN_LBFGS_SKETCH_SIZE` opt-in (and `tuning_context(lbfgs_sketch_size=...)`)
  is treated as a capability of the prepared native loop: fits it cannot seed
  (fewer than 512 or more than 4096 features, no intercept,
  multinomial targets, a non-default history, no extension) run unsketched at
  the requested tolerance instead of raising. A direct `solve_logistic`
  request for a sketch without that capability is still an error.
- The native-to-MLX resume guard no longer discards a continuation the direct
  check certifies, and compares uncertified continuations against the native
  objective within a float32 rounding band, keeping the iterate with the
  smaller direct gradient. Tight-tolerance wide fits previously returned a
  non-converged native iterate with the discarded steps still counted.

### Measured

- The revised rule passed 700 tests and a 30-repeat targeted benchmark; 20k ×
  4,096 fits were 12.9–14.1% slower than the frozen baseline, while remaining
  1.52×–2.44× faster than sklearn. The 14-case full panel also passed its
  audits and measured 12.1–14.5% slower 4,096-feature fits than the frozen baseline.
  The following performance comparisons predate the convergence changes. An earlier
  single-step rule cost about 9–11% at 20,000 × 4,096 in two panels and did
  not pass a separate `C=10` objective comparison. Details and limits are in
  the [convergence investigation](docs/convergence-accuracy-2026-10-27.md).
- In the preceding 30-repeat targeted comparison, 20,000 × 1,024 float32 fits
  measured 6.555 ms versus 6.925 ms for the prior solver and 12.829 ms for
  sklearn; weighted fits measured 6.921 ms versus 7.806 ms and 13.944 ms.
  All 120 targeted fits passed independent quality checks. The broader panel
  also shows regressions and timing variability, and the first native fit has
  additional shader-compilation cost. That historical version retained a
  default-tolerance objective gap at 4,096 features and an original-coordinate
  gradient limitation on heavily shifted inputs. See the
  [native loop report](docs/native-loop-optimization-2026-10-26.md).
- An earlier experimental direct Metal command loop measured 7.203 ms versus 7.567 ms
  for the existing solver at 20,000 × 1,024 float32 in a 30-repeat comparison,
  with regressions on weighted inputs. That prototype was not included because
  gains were mixed and exceptional buffer-lifetime paths needed further work. See the
  [experiment report](docs/metal-command-benchmarks.md) for all timings,
  accuracy checks, and a source-only reproduction archive.
- The final 30-repeat overhead panel reaches 1.68× sklearn at 20,000 × 1,024
  float32 (7.647 ms versus 12.884 ms), a 1.10× gain over the frozen previous
  implementation in the same run. At 60,000 × 1,024, speedups reach 2.61× for
  float32 and 3.15× for float64. All 583 tests pass. The existing default-tolerance
  objective gap at 4,096 features remains; a shared `tol=1e-5` passes the strict
  comparison. See the [overhead results](docs/overhead-logistic-benchmarks.md) for
  every case, timing spread, failed default rows, and stricter comparisons.
- Wide float32 binary logistic fits now reach 2.11× over sklearn at 60,000 × 1,024
  (16.702 ms versus 35.182 ms), up from the preceding 1.38× result. The smaller
  20,000 × 1,024 case reaches 1.41×. At 4,096 features, the expanded panel exposes
  an existing objective-parity limitation at default tolerance; all three solvers
  pass the stricter comparison at `tol=1e-5`, with a 2.44× float64 GPU speedup.
  See the [wide results](docs/wide-logistic-benchmarks.md) for every shape, variance,
  profiling, and the retained failed default-tolerance rows. All 514 tests pass.
- Native binary GPU logistic fits reach 4.86× over stock scikit-learn and 5.56×
  over the previous fused implementation on the measured M4 Max. The largest
  gains are on tall data; small inputs still favor scikit-learn. Complete fits,
  all measured shapes and quality checks are in the
  [native results](docs/native-logistic-benchmarks.md).
- The preceding fused GPU logistic fits were 1.12–3.79× faster than the original solver across
  six workloads and float32/float64 input panels on M4 Max. Weighted multiclass
  beat stock scikit-learn by 1.31–1.68×; binary cases in that earlier run favored
  scikit-learn. See the [historical fusion comparison](docs/gpu-logistic-benchmarks.md).

## [0.1.0a2] — 2026-09-02

### Changed

- Renamed the source repository from `tabulai/mlxlearn` to `tabulai/mlx-learn` and
  updated package metadata, development instructions, and release automation to use the
  canonical URL.
- Updated the release metadata and runtime version for the repository-name migration.
- Corrected the CI support matrix so Python 3.10 is tested with its compatible
  scikit-learn 1.7.x release line; scikit-learn 1.8+ requires Python 3.11 or newer.

## [0.1.0a1] — 2026-09-02

First alpha. Published for external testers before the second wave of estimators; the API
is not yet stable.

### Added

- **Layer 1 estimators** (`import mlxlearn.…`), MLX-accelerated with NumPy in and NumPy out:
  - `mlxlearn.neighbors.NearestNeighbors`, `KNeighborsClassifier`, `KNeighborsRegressor` —
    exact brute-force neighbors with blocked distance evaluation, `mx.argpartition` top-k
    selection, deterministic `(distance, index)` tie-breaking, and candidate-distance
    refinement that avoids fp32 cancellation in the expanded Gram formula.
  - `mlxlearn.linear_model.LogisticRegression` — L2 / unpenalized, binary and multinomial,
    L-BFGS on the exact scikit-learn objective. The design is centered before solving
    (exact when there is an intercept to absorb the shift), which is what makes the fit
    survive features carrying a large constant offset — and makes it converge in fewer
    iterations than scikit-learn on such data.
  - `mlxlearn.svm.SVC` — exact SMO with a memory-bounded kernel cache and one-vs-one
    multiclass. No approximations ship under a scikit-learn estimator name.
- **Layer 2 patching** (`mlxlearn.patch_sklearn` / `unpatch_sklearn`) — idempotent,
  fully reversible, module-attribute based, with a registry of Layer 1 estimators.
- **Sticky backend invariant** — the backend is selected during `fit`, recorded on
  `_execution_backend_`, and reused by every inference call on that fitted model.
- **Fallback taxonomy** — capability mismatches fall back under
  `fallback_policy="warn" | "raise" | "silent"`; unexpected MLX runtime failures raise by
  default and are never silently rerun on scikit-learn. Anything scikit-learn *can* serve
  is in the capability family so the fallback actually works — including float64 values
  that overflow float32 and negative sample weights, both of which scikit-learn accepts.
- **Diagnostics** — `get_backend_diagnostics()`, `get_last_backend_event()`,
  `clear_backend_diagnostics()`.
- **Configuration** — `set_config` / `get_config` / `config_context` over `device`,
  `fallback_policy`, `output_type`, `deterministic`, `random_state`, `diagnostics`;
  private tuning via `MLXLEARN_*` environment variables.
- **Benchmarks** — `python -m benchmarks.run`, `mx.eval`-synchronized, warmup plus median
  of ≥5, cold-start / fit / predict reported separately, per-algorithm size grids, and
  measured crossovers wired into the dispatch thresholds.
- **Compliance gates in CI** — Intel/sklearnex branding grep, private `sklearn._*` import
  check (quarantined to `patching/`), header/provenance audit, dependency license scan.

### Measured

Full numbers and method in [`docs/benchmarks.md`](docs/benchmarks.md); tolerances and
parity claims in [`docs/fp32_policy.md`](docs/fp32_policy.md).

- **Neighbor queries: 2.9×–17× against stock scikit-learn**, from ~250 samples upward. The
  crossover was measured at ~250–1 000 samples, not the 4 096 originally assumed.
- **Neighbor `fit`: 0.17×–0.36×**, and knowingly so — mlxlearn uploads to the device where
  scikit-learn stores a reference. Listed by name in `benchmarks/gate.py` rather than
  hidden behind "no crossover measured".
- **`LogisticRegression` is 10–50× slower than scikit-learn below 1 024 features.** Its
  iteration count matches scikit-learn's, but each iteration pays a host synchronization
  per line-search evaluation: 5.9 ms per iteration where the matmul inside it costs 163 µs.
  The crossover is set high accordingly (20 000 samples **and** 2·10⁷ elements), so patched
  dispatch measures 0.79×–1.01×, both within noise. This is an optimization target, not a
  property of the design.
- **`SVC` is decided by width, not sample count.** 2.93× at 4 000 × 256 (rbf), 0.47× at the
  same sample count and 32 features, and slower in 58 of 64 configurations on the initial
  narrow grid — worst 0.013×. SMO is sequential, so MLX can accelerate the kernel rows an
  iteration needs but not the iterations; whether that pays depends on how expensive a row
  is. The crossover is therefore on work (`svc_min_samples` **and** `svc_min_work`), and
  `kernel="linear"` never takes the MLX path at any size. Its primal objective agrees with
  LIBSVM to 5.2e-07 relative and the KKT conditions hold on an independent check — this is
  a dispatch story, not a correctness one.
- **All ten scikit-learn estimator check suites pass with zero mlxlearn-specific xfails.**
  Two checks are exempt only because scikit-learn declares them as expected failures for
  its own `SVC` and `LogisticRegression`; a test re-derives that list from scikit-learn so
  the exemption cannot outlive its justification.

### Compatibility

- Tested against scikit-learn **1.7.2 and 1.9.0**; 289 tests pass on both. Three parameters
  scikit-learn is deprecating mid-range — `LogisticRegression.multi_class` (removed in 1.9),
  `LogisticRegression.penalty` (now a sentinel, with `l1_ratio` carrying the meaning) and
  `SVC.probability` (now a sentinel) — are handled by resolving what the installed version
  actually means rather than reading the raw attribute. See
  [`docs/support_matrix.md`](docs/support_matrix.md).

### Notes

- Ships as a pure-Python wheel. The compiled-extension decision is recorded with
  measurements in [`phase0/cython_decision.md`](phase0/cython_decision.md): the compiled
  SMO core was worth 1.26× at 2 000 samples, 1.16× at 6 000, and 1.00× at 12 000 — the
  advantage vanishes exactly where performance matters. Revisit when `TSNE` lands in 0.2.
- Requires macOS on Apple silicon. Behavior on other platforms is untested and unsupported.
- Not reviewed by a lawyer.

### Deliberately not carried over from the ancestor

Each of these is now covered by a regression test:

- `exclude_self` compared each row against its **block-local** index, so `kneighbors(None)`
  returned a row as its own nearest neighbor for any training set larger than one query
  block (1 wrong row in 1 500 with default blocking).
- The GPU top-k returned `uint32` indices, so padding a short trailing tile with `-1` raised
  `Converting -1 to uint32 would result in overflow` — presented to users as an unexplained
  fallback, because the dispatcher caught every exception.
- `metric_params` was accepted and silently ignored, returning unweighted Euclidean results
  for a weighted-Minkowski request.
- Module-level caches keyed on `id()` or a weakref to a caller's array, so a mutated or
  freed-and-reallocated array produced predictions computed on the wrong data.
- A `fit` continuation cache that warm-started from a previous unrelated fit of the same
  shape, making `fit` a non-pure function of its arguments.
- `except Exception:` around the accelerated path, rerunning silently on scikit-learn.

[Unreleased]: https://github.com/tabulai/mlx-learn/compare/v0.1.13...HEAD
[0.1.13]: https://github.com/tabulai/mlx-learn/compare/v0.1.12...v0.1.13
[0.1.12]: https://github.com/tabulai/mlx-learn/compare/v0.1.11...v0.1.12
[0.1.11]: https://github.com/tabulai/mlx-learn/compare/v0.1.10...v0.1.11
[0.1.10]: https://github.com/tabulai/mlx-learn/compare/v0.1.9...v0.1.10
[0.1.9]: https://github.com/tabulai/mlx-learn/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/tabulai/mlx-learn/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/tabulai/mlx-learn/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/tabulai/mlx-learn/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/tabulai/mlx-learn/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/tabulai/mlx-learn/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/tabulai/mlx-learn/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/tabulai/mlx-learn/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/tabulai/mlx-learn/compare/v0.1.0a2...v0.1.1
[0.1.0a2]: https://github.com/tabulai/mlx-learn/compare/v0.1.0a1...v0.1.0a2
[0.1.0a1]: https://github.com/tabulai/mlx-learn/releases/tag/v0.1.0a1
