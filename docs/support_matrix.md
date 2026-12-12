# Support matrix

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
| `neighbors.NearestNeighbors` | 0.1.0 | exact brute-force Euclidean | non-Euclidean metrics, `kd_tree`/`ball_tree`, `metric_params`, sparse |
| `neighbors.KNeighborsClassifier` | 0.1.0 | as above | as above, plus callable `weights`, multi-output `y` |
| `neighbors.KNeighborsRegressor` | 0.1.0 | as above | as above |
| `neighbors.RadiusNeighborsClassifier` | 0.1.7 | exact Euclidean radius search, class votes, uniform or distance weights | unsupported neighbor metrics and inputs, callable weights, multi-output targets |
| `neighbors.RadiusNeighborsRegressor` | 0.1.7 | exact Euclidean radius search, uniform or distance-weighted means | same as the radius classifier |
| `linear_model.LogisticRegression` | 0.1.0 | L-BFGS, L2 / unpenalized | `l1`/`elasticnet`, non-`lbfgs` solvers, `dual=True`, sparse, `warm_start` |
| `linear_model.LinearRegression` | 0.1.7 | dense OLS with rank certification, multi-output, weights, and Metal for eligible quantized data | `positive=True`, sparse inputs, and automatic patched fits outside the [measured size and dtype ranges](linear-regression-2026-11-22.md#routing) |
| `linear_model.Ridge` | 0.1.9 | dense unconstrained fits, single or per-target penalties, sample weights, Metal and host solvers | sparse inputs, `positive=True`, and explicit solvers other than `cholesky` |
| `linear_model.Lasso`, `linear_model.ElasticNet` | 0.1.9 | dense cyclic fits on CPU and Metal, sample weights, multi-output, positivity and warm starts | sparse inputs, zero penalty, random selection, user-supplied Gram matrices, bypassed input checks, and patched fits with `copy_X=False` |
| `svm.SVC` | 0.1.0 | exact SMO, linear/poly/rbf/sigmoid | `kernel="precomputed"`, callable kernels, `probability=True`, sparse |
| `decomposition.PCA` | 0.1.2 | dense covariance and randomized PCA, CPU/GPU projection | sparse input, values outside float32 range |
| `ensemble.RandomForestClassifier` | unreleased | exact CART forests: Gini, entropy and log loss; missing values; sparse input; multi-output targets; Metal training for dense, finite, single-output Gini fits | `max_leaf_nodes`, `monotonic_cst` |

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
| `"cpu"` | Presorted native splitter for uniform weights. Nonuniform nonnegative sample or class weights and installations without the native extension use the NumPy splitter. | Fused CPU traversal when available. |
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

### Random forests

`RandomForestClassifier` is available directly from `mlxlearn.ensemble`. Every
tree matches scikit-learn's node for node: the same features, thresholds,
impurities, class weights and missing-value directions. Predictions,
probabilities, leaf indices, decision paths, out-of-bag scores and feature
importances follow from that. The estimator supports `criterion="gini"`,
`"entropy"` and `"log_loss"`, dense input with missing values encoded as NaN,
SciPy sparse input, and multi-output targets. It also supports sample and class
weights, including `"balanced_subsample"`, bootstrap sampling with
`max_samples`, the sample and weight limits, `min_impurity_decrease`,
`ccp_alpha` and `warm_start`. `max_leaf_nodes` and `monotonic_cst` are
unsupported.

| Fit | Engine |
|---|---|
| Dense, finite, single-output, Gini | Specialized exact engines: NEON CPU histograms, and a hybrid Metal and CPU builder with `device="gpu"` or above the automatic crossover. |
| Entropy or log loss, missing values, sparse input, multi-output targets, or fractional weights | A multithreaded CPU implementation of the best splitter. It uses histograms for features with up to 256 values and radix sorts for continuous features. Sparse columns are sorted once per fit. Small nodes gather nonzero entries by row. Dense fits with fractional weights follow scikit-learn’s sample order. These fits raise `UnsupportedInputError` with `device="gpu"`. |

A Gini fit on dense data that contains NaN moves to the second engine. So does
a Gini fit with fractional weights: `class_weight="balanced_subsample"`, or
sample or class weights without bootstrap.

Dense queries may contain missing values for every forest, as in scikit-learn.
A NaN follows the direction learned in training or, where training saw no
missing values at that split, the child that held more training samples.
Sparse inputs must be finite. CSR queries read each row's nonzero entries
without densifying it, on a preorder copy of the forest that stores each node's
busier child (the one that held more training samples) right after it. A row
that keeps taking that child walks memory in order, and the core can run ahead
of the comparisons. Dense queries use the same preorder plan when the trees are
deep and their splits mostly send rows the same way, and otherwise a
breadth-first plan on CPU or Metal. Forests whose training paths average 40 or
more splits answer dense queries on the CPU, which beat Metal there.
Multi-output forests return one probability array per output.
Out-of-bag scores for multi-output targets need binary outputs, as in
scikit-learn.

Sample and class weights reproduce scikit-learn's trees exactly on dense data.
Integer weights, such as bootstrap counts, sum exactly in any order. Fractional
weights round as they accumulate, so scikit-learn's class sums depend on the
order its samples array visits rows. Splits that tie in real arithmetic, which
is common at small nodes, are then decided by that rounding. Dense fits with
fractional weights therefore keep scikit-learn's sample order: the same
in-place sort, missing-value moves and final partition at every node, and the
same running class sums. Thresholds and impurities match bit for bit. Three
gaps remain:

- Sparse input with fractional weights sums in a different order, so trees can
  differ at near-tied splits.
- With bootstrap off, a uniform weight that is not a power of two (for example
  0.1 or 3 on every sample) trains on the Gini engines as unit weights scaled
  afterwards. Near-tied splits can then resolve differently. Unit weights and
  other power-of-two constants are exact.
- With fractional weights, node values and weighted sample counts can differ
  from scikit-learn's in the last bit. They are rebuilt from the class sums,
  while scikit-learn adds the sample weights one by one.

Missing values follow scikit-learn 1.8 and later. In two places scikit-learn
1.7 handled them in a way 1.8 fixed, so trees grown on data with missing values
can differ from 1.7's.

Bootstrap sampling follows the installed scikit-learn. From 1.9, rows are
drawn in proportion to their sample and class weights, and each tree weighs a
row by its draw count. 1.7 and 1.8 draw rows uniformly, and each tree weighs a
row by its weight times its draw count, so fractional sample or class weights
give fractional tree weights, and those trees can differ as described above.
Integer and uniform weights keep every engine, Metal included, exact.

### Not shipped, and why

| | |
|---|---|
| `SVR`, `NuSVR`, `NuSVC` | Deferred. They will ship when they implement their true objectives. The ancestor patched `SVR` with a ridge surrogate, so `sklearn.svm.SVR` solved a different optimization problem than its name promises. |
| `KMeans`, `DBSCAN`, `TSNE` | Planned for 0.2.x, after `0.1.0a1` feedback. |
| Other tree ensembles (`RandomForestRegressor`, `ExtraTrees*`) | Out of scope. |
| `EmpiricalCovariance`, `DummyRegressor`, `LocalOutlierFactor` | Out of scope — the ancestor registered these as pass-throughs that added no acceleration. |

## Array boundary

0.1.0 is **NumPy in, NumPy out**, everywhere. `output_type="mlx"` and `output_type="input"`
are reserved for the 0.2.x experimental MLX boundary and are rejected today rather than
accepted and ignored.
