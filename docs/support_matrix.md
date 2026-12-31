# Support matrix

This matrix describes mlx-learn 0.1.13. Estimator version numbers record when
support first shipped.

## Platform

mlxlearn requires **macOS on Apple silicon (arm64)**. MLX is the compute backend and there
is no meaningful mlxlearn without it. The package will import on other platforms and its
CPU path will run, but nothing there is tested or supported, and no bug filed against it
will be treated as a bug.

## Python and scikit-learn

The matrix is **paired**, not a cross product. scikit-learn 1.8+ requires Python ≥ 3.11, so
a naive cross product would schedule combinations that cannot resolve.

| Python | scikit-learn | Tested in CI | Notes |
|---|---|---|---|
| 3.10 | 1.7.2 | ✅ | oldest supported pair |
| 3.10 | 1.8.x | ❌ | scikit-learn 1.8 requires Python ≥ 3.11 |
| 3.10 | 1.9.x | ❌ | scikit-learn 1.9 requires Python ≥ 3.11 |
| 3.11 | 1.8.x | ✅ | |
| 3.11 | 1.9.x | supported, not in the CI matrix | covered by 3.12 + 1.9 |
| 3.12 | 1.9.x | ✅ | |
| 3.13 | 1.8.x | ✅ | |
| 3.13 | 1.9.x | ✅ | development pair |

`pyproject.toml` declares `scikit-learn>=1.7,<1.10`. The upper bound is deliberate: mlxlearn
uses scikit-learn's estimator contracts, so a major change to constructor signatures or
fitted-attribute contracts is a compatibility event that needs a test run, not an
optimistic `>=`.

### Parameters scikit-learn is deprecating mid-range

Deprecations land as **string sentinel defaults**, which is a trap for any code that reads
the attribute directly — a truthy string arrives where a bool was expected, or an unknown
value where one of a fixed set was. Three of these fall inside the declared range:

| Parameter | 1.7 | 1.9 | How mlxlearn handles it |
|---|---|---|---|
| `LogisticRegression.multi_class` | present, deprecated | **removed** | read via `hasattr`; checked only where it exists |
| `LogisticRegression.penalty` | real, default `"l2"` | sentinel `"deprecated"`; the penalty comes from `l1_ratio`, and `C=inf` means unpenalized | `_effective_penalty()` resolves the same way the installed version does, and capability is decided on the resolved value |
| `SVC.probability` | real, default `False` | sentinel `"deprecated"` | the sentinel is treated as `False`; an explicit `True` is still refused |

All three broke on 1.9 and were found by installing the built wheel into a clean
environment, which resolved 1.9 while development ran on 1.7. `tests/unit/test_sklearn_version_compat.py`
now covers them against whichever version is installed rather than pinning the problem away.

## MLX

`mlx>=0.29,<1.0`. The floor is asserted in CI at runtime as well as in the metadata, so a
resolver that quietly picks an older wheel fails loudly rather than producing subtly
different numerics.

The latest release benchmarks use MLX 0.32.4.

## NumPy

`numpy>=1.23.5`. Both NumPy 1.x and 2.x work.

## Estimators

| Estimator | Since | Accelerated path | Falls back for |
|---|---|---|---|
| `neighbors.NearestNeighbors` | 0.1.0 | exact brute-force Euclidean | non-Euclidean metrics, `kd_tree`/`ball_tree`, `metric_params`, sparse training data or queries |
| `neighbors.KNeighborsClassifier` | 0.1.0 | as above | as above, plus callable `weights`, multi-output `y` |
| `neighbors.KNeighborsRegressor` | 0.1.0 | as above | as above |
| `neighbors.RadiusNeighborsClassifier` | 0.1.7 | exact Euclidean radius search, class votes, uniform or distance weights | unsupported neighbor metrics and inputs, callable weights, multi-output targets |
| `neighbors.RadiusNeighborsRegressor` | 0.1.7 | exact Euclidean radius search, uniform or distance-weighted means | same as the radius classifier |
| `linear_model.LogisticRegression` | 0.1.0 | L-BFGS, L2 / unpenalized | `l1`/`elasticnet`, non-`lbfgs` solvers, `dual=True`, sparse, `warm_start` |
| `linear_model.LinearRegression` | 0.1.7 | dense OLS with rank certification, multi-output, weights, and Metal for eligible quantized data | `positive=True`, sparse inputs, and automatic patched fits outside the [measured size and dtype ranges](linear-regression-2026-11-22.md#routing) |
| `linear_model.Ridge` | 0.1.9 | dense unconstrained fits, single or per-target penalties, sample weights, Metal and host solvers | sparse inputs, `positive=True`, and explicit solvers other than `cholesky` |
| `linear_model.Lasso`, `linear_model.ElasticNet` | 0.1.9 | dense cyclic fits on CPU and Metal, sample weights, multi-output, positivity and warm starts | sparse inputs, zero penalty, random selection, user-supplied Gram matrices, bypassed input checks, and patched fits with `copy_X=False` |
| `svm.SVC` | 0.1.0 | exact SMO, linear/poly/rbf/sigmoid | `kernel="precomputed"`, callable kernels, `probability=True`, sparse, kernel values beyond the float32 range |
| `decomposition.PCA` | 0.1.2 | dense covariance and randomized PCA, CPU/GPU projection | sparse input, values outside float32 range |
| `cluster.KMeans` | 0.1.3 | Lloyd clustering on Metal, k-means++ seeding on Metal; needs a GPU | nothing: not patched. `sample_weight` and sparse inputs raise |
| `cluster.EMeans` | 0.1.3 | paper and Faiss e-means recipes on Metal; needs a GPU | no scikit-learn counterpart; sparse inputs raise |
| `cluster.OMeans` | 0.1.5 | e-means with a two-level centroid search on Metal; needs a GPU | no scikit-learn counterpart; sparse inputs raise |
| `ensemble.RandomForestClassifier` | 0.1.11 | exact CART forests: Gini, entropy and log loss; missing values; sparse input; multi-output targets; Metal training for dense, finite, single-output Gini fits | `max_leaf_nodes`, `monotonic_cst` |
| `ensemble.ExtraTreesClassifier` | 0.1.11 | randomized splits on CPU and Metal, same criteria and inputs as random forests on CPU | `max_leaf_nodes`, `monotonic_cst` |
| `tree.DecisionTreeRegressor` | 0.1.12 | native CPU trees with `squared_error`, dense inputs with NaN, finite sparse inputs, and multi-output targets | other criteria, `max_leaf_nodes`, `monotonic_cst` |
| `ensemble.RandomForestRegressor` | 0.1.12 | exact CART forests with `squared_error`; missing values; sparse input; multi-output targets; CPU training and prediction | other criteria, `max_leaf_nodes`, `monotonic_cst` |
| `ensemble.ExtraTreesRegressor` | 0.1.12 | randomized splits with `squared_error`, same inputs as the random forest regressor | other criteria, `max_leaf_nodes`, `monotonic_cst` |

`radius_neighbors` and `radius_neighbors_graph` are exact for the float32 training
and query coordinates: a training row is returned iff its exact squared distance is at
most `fl64(radius**2)`. CPU and Metal searches apply the same membership rule.
Rows hold ascending training indices (or `(distance, index)` order with
`sort_results=True`) and are ragged object arrays of 1-d rows. Under `patch_sklearn()`, a
call goes to stock scikit-learn, configured as the user configured the estimator, when
it uses something the owned engines do not implement (sparse queries, per-query or
negative radii, values beyond float32, callable weights). Automatic routing can also
select stock when it predicts a faster search and certifies exact membership. Layer 1
densifies sparse queries and rejects values outside float32 range and non-scalar,
negative or NaN radii.

Patched k-neighbor queries go to the same scikit-learn twin when they are sparse, hold
values beyond float32, or follow a `set_params` call that made `weights` a callable. The
direct k-neighbor classes raise for all three.

Direct KNN classes use public sklearn estimator mixins without inheriting stock
`sklearn.neighbors` classes. They preserve the estimator API, but an `isinstance`
check against a stock neighbor class captured before patching is false. This
startup-focused compatibility change avoids loading sklearn's neighbor stack
for owned Euclidean search; permitted fallback still loads it when needed.

This also affects APIs that identify a fitted neighbor object by concrete class:
use `model.kneighbors_graph(...)` or `model.radius_neighbors_graph(...)` on a
direct estimator. Passing that estimator as the data argument to sklearn's
standalone graph helper functions is not supported. Passing ordinary data to
those sklearn functions is unchanged.

The patched KNN variants retain stock inheritance, since patching already loads
the stock classes. Captured-stock `isinstance` checks and sklearn's fitted-model
graph helper inputs continue to work for those variants.

### Decision trees

Since 0.1.10, `DecisionTreeClassifier` is available directly from `mlxlearn.tree`. It fits
single-output trees on dense, finite data with `criterion="gini"`,
`splitter="best"`, and a feature limit that includes all columns. It supports
`max_depth`, integer or fractional sample limits, `min_weight_fraction_leaf`,
`min_impurity_decrease`, `random_state`, and `ccp_alpha`. Class probabilities,
feature importances, leaf indices, decision paths, and cost-complexity pruning
paths are available through the sklearn estimator interface.

Choose a device with `mlxlearn.config_context(device=...)` at fit time.

| Device | Training | Prediction |
|---|---|---|
| `"cpu"` | Presorted native splitter for uniform weights. Nonuniform nonnegative sample or class weights use the native forest splitter. Installations without the native extensions use the NumPy splitter. | Fused CPU traversal when available. |
| `"gpu"` | Uniform positive weights, up to 16 classes. Metal builds exact histograms for eligible integer features. The general solver uses a blocked CPU radix presort. It batches independent nodes, overlaps Metal partitioning and split screening with CPU work on larger branches, and certifies competitive splits in double precision. A terminal root needs no split search. | Metal validates the coordinates, traverses the tree and emits fixed-width labels or leaf indices. |
| `"auto"` | Selects the general Metal splitter for sufficiently large continuous fits with uniform weights. It also tries exact Metal histograms for binary trees with a depth limit of 16 or less, at least 65,536 rows, at least 2,097,152 coordinates, and integer values in 0–15. Other fits use CPU. | CPU traversal. |

For continuous features, automatic GPU selection starts at 16,384 rows, eight
features and two to 16 classes, with fewer than 2³² feature values. The policy
estimates work from matrix size, tree growth limits, and a small sample of
features and labels. It uses a higher threshold for the first GPU fit in a
process. Between the cold and warm thresholds, the fit runs on CPU while
Metal prepares the splitter. Once ready, the policy times real fits on both
backends. It keeps up to five timings per backend for each recent workload
and load level, and periodically rechecks the other backend. Timings expire
after 30 seconds without a fit for that workload and load level. On macOS it
estimates competing CPU use from per-core counters and process CPU time.
At first use or after a gap longer than two seconds, the next fit reports
unknown host activity while it establishes a fresh counter baseline. If
host counters are unavailable, it can still learn from fit times.
Short or easily separated trees can stay on CPU throughout. Use the
`spawn` start method for worker
processes that train on Metal so each worker initializes its own pipelines.

The explicit histogram path supports up to eight classes and nonnegative integer
coordinates up to 255. A sample proposes the range. The kernel checks every
coordinate and switches to the general solver if any value falls outside that
range or has a fractional part. Sparse input, missing feature values, feature
subsampling, best-first growth with `max_leaf_nodes`, and monotonic constraints
are unsupported.
[Apple M5 Ultra measurements](../README.md#decision-tree-classification)

#### Decision tree regression

`mlxlearn.tree.DecisionTreeRegressor` fits squared-error trees on the CPU with
`splitter="best"` or `"random"`. It accepts dense features with NaN, finite
SciPy sparse features, sample weights, and single- or multi-output targets.
It supports cost-complexity pruning, leaf indices, and decision paths. It uses
the [same exact-parity setting and missing-value partition](#forest-regressors)
as the forest regressors. Training requires the native CPU extension and
`device="auto"` or `device="cpu"`. Other criteria, `max_leaf_nodes`, and
`monotonic_cst` are unsupported.

### Random forests

`RandomForestClassifier` and `ExtraTreesClassifier` are available directly
from `mlxlearn.ensemble`. Both support Gini, entropy and log loss, dense input with NaN, finite SciPy
sparse input and multi-output targets. Training options include sample and
class weights, `"balanced_subsample"`, bootstrap sampling with `max_samples`,
sample and weight limits, `min_impurity_decrease`, `ccp_alpha` and
`warm_start`. Weights must be nonnegative with a finite positive total.
`max_leaf_nodes` and `monotonic_cst` are unsupported.

`ExtraTreesClassifier` draws one threshold uniformly over the observed
range of each sampled nonconstant feature. If a candidate has missing
values, one random draw sends all of them to the same child. The best
valid candidate wins. Each tree uses all rows by default. Set
`bootstrap=True` to use `max_samples` or `oob_score`.

| ExtraTreesClassifier fit | Engine |
|---|---|
| Dense, single-output Gini with integer features in [0, 255] and the limits below | Compact CPU builder or hybrid Metal and CPU training in automatic mode. Explicit `device="gpu"` starts trees on Metal and can finish deep trees on CPU. |
| Other supported inputs, including continuous features, larger row counts, weights, missing values, sparse input, entropy and multi-output targets | Multithreaded native CPU splitter. Explicit `device="gpu"` raises `UnsupportedInputError`. |

The compact ExtraTrees builder accepts 64–65,535 rows, up to 2,048 features
and 2–12 classes. It supports unit weights or bootstrap counts with up to
65,535 draws and a maximum multiplicity of 255. Leave sample and class
weights unset, use a minimum leaf size of one and keep
`min_weight_fraction_leaf` and `min_impurity_decrease` at zero.
Metal also limits rows times trees per fit to 32 million. Automatic mode
considers hybrid training at 8,000 rows and 16 new trees once the Metal
pipelines are ready. A cold fit can prepare Metal while training on CPU.
Without the native CPU extension, the NumPy implementation supports finite,
dense, single-output Gini fits.

| RandomForestClassifier fit | Engine |
|---|---|
| Dense, finite, single-output Gini with unit weights or bootstrap counts | NEON CPU histograms or a hybrid Metal and CPU builder with `device="gpu"` or above the automatic crossover. |
| Entropy or log loss, missing values, sparse input or multi-output targets | Multithreaded native CPU splitter. Explicit `device="gpu"` raises `UnsupportedInputError`. |
| Gini with fractional tree weights | Native CPU splitter. Explicit GPU training rejects nonuniform fractional weights and bootstrap balancing. |

A uniform power-of-two weight can scale the final counts. Other uniform
weights, such as 0.1 or 3, can change the outcome of a close split. When the
weight multiplies each row's contribution, the CPU computes these splits even
with `device="gpu"`. Eligible dense queries can still run on Metal.

Dense queries may contain missing values for every forest, as in scikit-learn.
A NaN follows the direction learned in training or, where training saw no
missing values at that split, the child that held more training samples.
Sparse inputs must be finite. CSR queries read each row's nonzero entries
without densifying it, on a preorder copy of the forest that stores each node's
busier child (the one that held more training samples) right after it. A row
that keeps taking that child walks memory in order, and the core can run ahead
of the comparisons. Dense queries use the same preorder plan when the paths are
long, of very uneven length, and mostly take the same direction. Otherwise many
rows go down each tree together, on CPU or Metal. Forests whose training paths
average 40 or more splits answer dense queries of up to 8,000 rows, plus 32 for
each level of the deepest tree, on the CPU, which beat Metal there.
Multi-output forests return one probability array per output.
Out-of-bag scores for multi-output targets need binary outputs, as in
scikit-learn.

Dense CPU queries share one 16-byte record per node across float32 and
float64 inputs. Comparisons use float32 feature values, including for
float64 queries. Leaf probabilities and tree offsets use separate storage.
During training, scikit-learn 1.7 allows splits between adjacent float32
values. From 1.8 both splitters use a float32 tolerance of `1e-7`.

Metal computes probabilities using pairs of single-precision floats. When
the leading classes are close enough for rounding to affect the label, the
CPU recomputes those rows in tree order with double precision. Forests with
learned missing-value directions use CPU traversal, including after adding
trees on another device with `warm_start`.

Bootstrap sampling follows the installed scikit-learn. From 1.9, rows are
drawn in proportion to their sample and class weights, and each tree weighs a
row by its draw count. Versions 1.7 and 1.8 draw uniformly and multiply each
row's weight by its draw count. Fractional tree weights can make the order
of addition decide a split. Both dense and sparse fits preserve the sample
order of the installed splitter and accumulate node weights separately from
class counts. Both classifiers use the corrected final partition from 1.8,
so results with NaN can differ from scikit-learn 1.7. The native builder
checks each column for missing values, including when several columns
contain a NaN in the same row. Earlier scikit-learn versions can miss some
of these columns.

The forest maps predictions to the original labels. Member trees expose
encoded class indices. Warm starts require the same features in the same
order, outputs, classes, sample count, bootstrap size and draw weights.
A failed fit preserves the previous fitted model. Setting `n_jobs=0` raises
`ValueError`.

#### Forest regressors

`RandomForestRegressor` and `ExtraTreesRegressor` are available directly from
`mlxlearn.ensemble`. They train with `criterion="squared_error"` on dense input
with NaN, finite SciPy sparse input and single- or multi-output float targets.
Sample weights, bootstrap sampling with `max_samples`, sample and weight
limits, `min_impurity_decrease`, `ccp_alpha`, `oob_score` (R² or a callable)
and `warm_start` work as for the classifiers. `absolute_error`, `poisson`,
`max_leaf_nodes` and `monotonic_cst` raise `UnsupportedParameterError`.
scikit-learn 1.9 maps the deprecated `friedman_mse` to `squared_error`; on 1.7
and 1.8, where it is a separate criterion, it is unsupported.

Every tree matches the installed scikit-learn node for node: structure,
thresholds, impurities, node weights and node means are equal bit for bit.
A regression tree sums `sample_weight * y`, which rounds for almost every
target, so scikit-learn's splits and leaf means depend on the order in which it
visits samples. The native builder keeps that order, including scikit-learn's
sort for tied feature values, its in-place partitions and its forward-or-backward
update of the left child's sums, and reproduces the fused multiply-adds of its
compiled criterion. As for the classifiers, fits with missing values follow the
corrected partition from 1.8 and can differ from scikit-learn 1.7.

Keeping that order does not require scikit-learn's work at every node:

- **Presorted rows.** Dense random forests sort every feature's rows once and
  split those lists into each node's children. scikit-learn sorts a node's rows
  again for every feature it tries, with an unstable sort, but a feature whose
  values in the node are all distinct has only one ascending order, which the
  list already holds. Only features with tied values replay scikit-learn's sort,
  and they use the list as the sorted reference, so only the runs that contain
  ties are partitioned. Features with at most 256 distinct values tie in every
  large node and always replay the sort. When values are missing, only
  scikit-learn's swaps that move them to the end are replayed. Every split
  partitions the lists of all features, while they save the sorts of only the
  `max_features` drawn ones, so the lists are kept only when there are at most
  6 features per drawn feature (3 when the order matters and more than a quarter
  of the features have at most 256 distinct values); otherwise each node sorts as
  scikit-learn does.
- **scikit-learn's sort, faster.** The replay of scikit-learn's introsort
  (median-of-three pivots, three-way partitions, heapsort past the depth
  budget, and insertion sort for short runs in 1.9) leaves exactly the same
  order of tied values. It replaces the item-by-item partition loop by
  branch-free passes, sorts runs of up to 64 items with sorting networks and
  runs the introsort only where two values tie.
- **Exact sums.** When every `sample_weight * y` and `sample_weight * y * y` sum
  is exactly representable (for example integer targets with integer weights,
  below about 2**52), no addition rounds and any order gives scikit-learn's
  bits. These fits skip the order entirely and use histograms for features with
  few distinct values.
- **Sparse input.** A node's nonzero entries are gathered row by row, in the
  ascending row order in which scikit-learn's extraction visits them, so a
  feature without nonzeros in the node costs one lookup.
- **Extra trees** replay scikit-learn's partition for every drawn feature, the
  one part of its random splitter that depends on the order. Its result has a
  closed form (rows that stay left keep their place, the j-th right-going row
  near the front trades places with the j-th left-going row counted from the
  back, and the other right-going rows shift by one), so rows are placed from
  NEON comparison masks instead of swapped one at a time. Random forests use
  the same kernel for their final partition of each node. With up to 8 outputs
  the left child's sums accumulate in local variables (registers for up to 3
  outputs), and a node of two samples takes a shortcut through the same
  draws, swaps and sums.

The presorted lists cost 8 bytes per value for the dataset and for each worker
thread; fits whose lists would exceed 4 GiB in total sort per node instead.

**Trading exact parity for speed.** Fitting inside
`mlxlearn.config_context(exact_parity=False)`, or after
`mlxlearn.set_config(exact_parity=False)`, lets the builder add
`sample_weight * y` in any order, as the classifiers do with class counts.
Fits then use order-free searches across both dense and sparse inputs:

- random forests read every feature's presorted list without replaying
  scikit-learn's sort of tied values, with lists kept when there are at most 6
  features per drawn feature, and switch small nodes (`≤ 128` rows) to an
  L1-resident mini-presort builder;
- features with at most 256 distinct values use histograms (with sibling
  histogram subtraction across child nodes) in every node of at least
  `values × (outputs + 2) / 4` rows, and get lists only when the trees can
  split smaller nodes;
- extra trees evaluate drawn thresholds in vertical 4-feature SIMD blocks
  (with unbiased randomized tie-breaking) and fused small-subtree recursion
  without replaying scikit-learn's per-feature partition;
- sparse inputs build per-node active CSR feature lists and use sparse nonzero
  histogram subtraction on low-cardinality features;
- a fit of a single tree is divided among all CPU workers by its top-level
  subtrees; forests grow one tree per worker.

The trees then match scikit-learn's statistically rather than bit for bit.
Where two candidate splits score the same to within rounding, either may win,
and the random draws in the rest of the tree follow from that choice, so a
single tree can differ from scikit-learn's as much as a tree grown from another
seed. Every split is still the best of its candidates up to rounding (all
thresholds for random forests, the drawn ones for extra trees), every node
value is the weighted mean of its rows, and held-out R² matches scikit-learn's
within its own seed-to-seed spread across dense, integer-target, sparse,
missing, multi-output, and weighted inputs. A forest's trees depend only on
its `random_state`. A fit of a single tree also depends on the number of
threads (`n_jobs`, or the core count): its frontier grows with them, and every
subtree gets its own random draws. For bit-for-bit parity with scikit-learn
(including integer targets and sparse inputs), keep the default
`exact_parity=True`.

The setting is read when a fit starts, and like every mlx-learn setting it
belongs to the current thread: fits that joblib runs in other threads or
processes use the default. `patch_sklearn()` does not replace scikit-learn's
forests, so the setting applies to the classes imported from
`mlxlearn.ensemble`. The fit's diagnostic solver name ends in `-order-free`.

| Regressor fit | Engine |
|---|---|
| Every supported input | Multithreaded native CPU splitter, one thread per tree. Explicit `device="gpu"` raises `UnsupportedInputError`. |

`predict` returns the mean of the trees' leaf values, summed in tree order and
then divided by the number of trees. This equals scikit-learn's result bit for
bit when scikit-learn uses one job; with more jobs scikit-learn adds the trees
in whatever order its threads finish. Queries run on the CPU for every device
setting, with the same two kinds of plans as for the classifiers.
Out-of-bag predictions, `apply`, `decision_path`, `feature_importances_` and
`estimators_samples_` are supported. So is `sklearn.inspection.partial_dependence`,
including its recursion method, which scikit-learn offers for the random forest
and for single trees but not for extra-trees forests. Member trees are
`DecisionTreeRegressor` or `ExtraTreeRegressor` instances that share the
forest's packed storage. Training needs the native CPU extension; a fitted
forest still predicts without it.

Three differences from scikit-learn remain, all shared with the classifiers.
Sample weights that sum to zero raise `ValueError`, where scikit-learn before
1.9 fits a degenerate forest. `feature_importances_` is zero where no split of
any tree lowers the impurity; scikit-learn divides by zero there and returns
NaN. With more than one job, scikit-learn's own
`predict` can differ from its one-job result in the last bits; mlx-learn
always returns the one-job result.

### Not shipped, and why

| | |
|---|---|
| `SVR`, `NuSVR`, `NuSVC` | Deferred. They will ship when they implement their true objectives. The ancestor patched `SVR` with a ridge surrogate, so `sklearn.svm.SVR` solved a different optimization problem than its name promises. |
| `DBSCAN`, `TSNE` | Planned for 0.2.x, after `0.1.0a1` feedback. |
| `EmpiricalCovariance`, `DummyRegressor`, `LocalOutlierFactor` | Out of scope — the ancestor registered these as pass-throughs that added no acceleration. |

## Threads and processes

Estimators can be fitted and queried from several threads at once. MLX's default device is
one setting for the whole process, so CPU and GPU sections take turns, while sections for
the same device overlap (GPU sections take turns too before MLX 0.32). The device that was
the default before is restored afterwards.

A process forked from one that has used MLX or multithreaded Accelerate cannot use the GPU,
and macOS ends it if it tries. Python starts processes with `spawn` on macOS by default, and
joblib does not fork either, so this concerns explicit `fork` use only. In such a child,
trees, forests, `SVC`, `PCA` and neighbor models of CPU size work. The clustering classes,
the linear models and neighbor models that live on the GPU raise `DeviceError`, which names
the `spawn` start method.

## Array boundary

0.1.0 is **NumPy in, NumPy out**, everywhere. `output_type="mlx"` and `output_type="input"`
are reserved for the 0.2.x experimental MLX boundary and are rejected today rather than
accepted and ignored.
