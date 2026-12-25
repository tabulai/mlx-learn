# O-means on Apple Silicon

`mlxlearn.cluster.OMeans` is [e-means](e-means.md) with a two-level
nearest-centroid search. E-means compares every training row with every
centroid; o-means compares it with the centroids of a few nearby coarse cells
only: 10–25% of them at 8,192 to 16,384 centroids on the embedding datasets
measured here, and 6% at 65,536. It follows the
[o-means post](https://owlgebra.ai/blog/o-means/) and the `contrib/o_means`
package of the owlgebra-ai/faiss fork (MIT). The Metal kernels are a separate
implementation; the upstream CUDA kernels were not ported.

```python
import numpy as np
from mlxlearn.cluster import OMeans

X = np.asarray(embeddings, dtype=np.float32)
model = OMeans(n_clusters=16384, max_iter=2, random_state=1234).fit(X)
centers = model.cluster_centers_
labels = model.labels_          # full search against the returned centers
```

`OMeans` is for large `n_clusters`: thousands to 65,536 centroids on one Apple
GPU, with the data resident there. With few centroids a row's probes cover
more than half of them and little is saved; `OMeans` then trains with the
full search, exactly as e-means does. With the default cells and probes that
is below 4,224 centroids, or below 2,176 from 512 features up. It requires a
Metal GPU and never falls back to the CPU. It is an explicit estimator and is
not part of `patch_sklearn()`.

## What changes relative to e-means

The recipe, starting centroids, mini-batch EMA update, cosine step schedule,
split revival and epoch plan are those of `EMeans(recipe="faiss")`. Two things
differ.

**Two-level assignment.** The centroids are grouped into `n_cells` coarse
cells by k-means over the centroids themselves. A row is scored against the
cell centres, keeps its `n_probe` nearest cells and is compared with the
centroids in those cells only. With 16,384 centroids there are 128 cells of
128 centroids on average, so a row probing 16 cells evaluates about
128 + 16 × 128 = 2,176 distances instead of 16,384. The search is
approximate: a row whose nearest centroid sits in a cell it did not probe
receives the best centroid of the cells it did probe.

Centroids move after every batch, so the cells are kept current:

- During the first pass, every five batches each centroid is filed again under
  its nearest cell centre. Revival is most active then, and a new child
  centroid would otherwise stay filed under the dead centroid it replaced.
- After the first pass, every half pass the cell centres are recomputed with
  two Lloyd iterations, starting from the previous centres.
- Between two builds, each split records a link from the donor to its child.
  The assignment also tests the child and grandchild of a row's best match.

**Closing mean.** E-means ends with the mean of the rows assigned to each
centroid during the last pass. Below two epochs, o-means weights every batch
of the run by `exp(-r / n_samples)`, where `r` is the number of rows processed
after that batch. A split gives donor and child half of the donor's
accumulated mass each. From two epochs up o-means uses e-means' last-pass
mean. With a full search, the recency-weighted mean lowered held-out error at
one epoch by 0.24–1.20% across 18 datasets.

`recipe_` records the resolved cells, probes, rebuild cadence, closing mean and
the search that was used. `iteration_stats_` records, per pass, the share of
the full search's distances that were evaluated.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `n_clusters` | 8 | Number of centroids |
| `max_iter` | 3 | Epoch budget; fractional values are allowed. Below one epoch the batch and step sizes of a one-epoch fit are used |
| `batch_law` | `"auto"` | Throughput law up to two million rows, quality law above |
| `n_cells` | `n_clusters // 128`, rounded up to a multiple of 16, at least 16 | Coarse cells |
| `n_probe` | 16; 12 from 512 features; 24 above 16,384 centroids | Cells each row searches, at most 128 |
| `assignment` | `"auto"` | `"two_level"`, `"dense"`, or `"auto"` |
| `revival` | `"mass"` | `"mass"` or `"cost"`: the rule that reuses poorly placed centroids; see [Cost-based revival](#cost-based-revival) |
| `precision` | `"float32"` | `"float32"` or `"bfloat16"` assignment operands; state and sums stay float32 |
| `batch_size`, `alpha0`, `unused_threshold`, `init`, `random_state`, `assignment_batch_size`, `compute_labels`, `verbose` | as `EMeans` | |

`assignment="auto"` uses the two-level search when all of these hold, and the
full search otherwise. `recipe_["search_reason"]` states which applied.

- The probes are expected to cover at most half of the centroids. With the
  default cells and probes that is from 4,224 centroids, or from 2,176 from
  512 features up.
- `n_clusters` is at most 65,536 and `n_probe` at most 128.
- The GPU is one on which whole fits were measured faster: M1 Ultra, M4 Max
  and M5 Ultra as of MLX 0.32.4. Other GPUs use the full search until they
  are measured; `assignment="two_level"` runs there on request.
- A fit shorter than two epochs (`max_iter < 2`) meets a stricter limit on
  M1 Ultra and M5 Ultra: the probes may cover at most 36% of the centroids.
  Under the default batch law such a fit uses half the batch size of a
  two-epoch fit and never leaves the first pass, where the cells are re-filed
  every five batches, so it has less to save. On M5 Ultra, whose full search
  is fast, fits under two epochs whose probes covered 38–39% of the centroids
  ran at 0.93–1.45× of e-means' speed. With the default cells and probes the
  limit keeps the full search for fits under two epochs with 2,176 to 4,223
  centroids at 512 features or more. M4 Max keeps the limit of one half, since every group measured there
  was at least 1.06× faster. M1 Ultra was not measured in this regime and
  takes the stricter limit.
- The cells stay even. After the first batch, after the first revival check
  and at the end of every pass, `auto` reads the share of centroids the
  searches actually compared. Above one half it returns to the full search
  for the rest of the fit and records the step in
  `recipe_["search_fallback_step"]`.

`labels_`, `inertia_`, `predict`, `transform` and `score` always use a full
search against the returned centers. Labels captured by
`train_device(capture_assignments=True)` come from the training search against
moving centroids.

## Differences from the reference implementation

- Batch sums are float32 atomics, as in `EMeans`, and the cell centres are
  means formed with the same sums, so two fits with one seed are not the same
  fit. Fits with the mass rule on integer rows repeated bit for bit. Of the
  other 48 configurations measured on an M4 Max, 17 agreed to nine digits of
  held-out error over six fits and 31 ended apart, by up to 0.11% under the
  mass rule and 0.057% under the cost rule
  ([measurements](../benchmarks/experiments/cost-revival-repeat-fits-2026-12-25/README.md)).
  The reference accumulates exact fixed-point sums.
- Assignment operands are float32 by default, with BF16 as an option. The
  reference compares in FP16.
- Per-centroid state stays in centroid order and only the assignment mirror is
  sorted by cell. Revival therefore fills dead slots in centroid order, where
  the reference fills them in cell order.
- `auto` can return to a full search; the reference always searches cells.
- Float32 assignment is centred on the data mean, as in `EMeans`.

## Metal implementation

One training batch is a single lazy MLX graph. Nothing is read back to the
host between batches.

| Step | Implementation |
|---|---|
| Sorted mirror | Centroids gathered in cell order, with their squared norms |
| Coarse scores | Binary32 GEMM of the batch against the cell centres |
| Probes | `select_topk` over the cell scores |
| Buckets | Counting sort of the (row, probe) pairs by cell: an integer-atomic histogram, a prefix sum, and an atomic-cursor placement. No sort and no host read |
| Scan | One threadgroup scores up to 64 rows that probe the same cell against that cell's contiguous centroid block, 64 centroids at a time, with SIMD-group matrix multiply-accumulate. The row minimum stays in registers across the block |
| Reduce | Minimum over a row's probes, then the split links, then the centroid id |
| Update | The e-means statistics, EMA and revival kernels, unchanged |

Batch size, cell count and all offsets reach the kernels as data, so a tail
batch or a re-filed table compiles nothing new. A scalar scan with one SIMD
group per (row, probe) pair is kept as the reference for tests and for MLX
releases that cannot build the tiled scan.

### Assignment speed

One batch of 32,768 rows against 16,384 centroids taken from a one-epoch
e-means fit, default cells and probes, median of synchronized evaluations.
"Useful" counts only the distances the search needs; the scan also computes
padding where a cell does not end on a tile boundary.

| GPU | Dataset | d | Precision | Full search | Two-level | Speed-up | Scan, useful TFLOP/s | Full search TFLOP/s |
|---|---|---:|---|---:|---:|---:|---:|---:|
| M4 Max | DEEP 1M | 96 | float32 | 10.42 ms | 2.89 ms | 3.61× | 6.88 | 9.89 |
| M4 Max | DEEP 1M | 96 | bfloat16 | 8.33 ms | 2.52 ms | 3.30× | 7.50 | 12.38 |
| M4 Max | SPACEV 1M | 100 | float32 | 11.82 ms | 3.26 ms | 3.63× | 6.29 | 9.08 |
| M4 Max | SPACEV 1M | 100 | bfloat16 | 11.44 ms | 3.03 ms | 3.78× | 6.85 | 9.39 |
| M4 Max | ImageNet-CLIP | 512 | float32 | 46.67 ms | 7.59 ms | 6.15× | 9.16 | 11.78 |
| M4 Max | ImageNet-CLIP | 512 | bfloat16 | 40.75 ms | 6.92 ms | 5.89× | 10.04 | 13.49 |
| M4 Max | GooAQ | 768 | float32 | 69.51 ms | 12.55 ms | 5.54× | 8.90 | 11.86 |
| M4 Max | GooAQ | 768 | bfloat16 | 59.15 ms | 10.86 ms | 5.45× | 10.31 | 13.94 |
| M4 Max | AG-News | 1,024 | float32 | 90.13 ms | 17.37 ms | 5.19× | 8.90 | 12.20 |
| M4 Max | AG-News | 1,024 | bfloat16 | 78.12 ms | 14.40 ms | 5.42× | 10.78 | 14.08 |
| M1 Ultra | SPACEV 1M | 100 | float32 | 17.24 ms | 4.35 ms | 3.96× | 4.48 | 6.23 |
| M1 Ultra | SPACEV 1M | 100 | bfloat16 | 12.76 ms | 4.10 ms | 3.11× | 4.70 | 8.42 |
| M1 Ultra | ImageNet-CLIP | 512 | float32 | 42.34 ms | 9.05 ms | 4.68× | 7.33 | 12.98 |
| M1 Ultra | ImageNet-CLIP | 512 | bfloat16 | 36.80 ms | 8.42 ms | 4.37× | 8.04 | 14.94 |
| M5 Ultra | SPACEV 1M | 100 | float32 | 7.51 ms | 1.62 ms | 4.63× | 11.86 | 14.30 |
| M5 Ultra | SPACEV 1M | 100 | bfloat16 | 4.62 ms | 1.59 ms | 2.90× | 12.07 | 23.26 |
| M5 Ultra | ImageNet-CLIP | 512 | float32 | 22.04 ms | 3.63 ms | 6.07× | 18.40 | 24.95 |
| M5 Ultra | ImageNet-CLIP | 512 | bfloat16 | 18.08 ms | 3.55 ms | 5.09× | 18.84 | 30.40 |

All rows use the default tile: 64 rows by 64 centroids, depth 16, for both
precisions. On useful distances the scan reaches 61–78% of the full search's
throughput on M4 Max, 54–72% on M1 Ultra and 52–83% on M5 Ultra. A sweep on
M4 Max found that tile fastest or within noise at 100 and 768 features;
narrower centroid tiles, and skipping half a tile on short cell tails, were
slower. On M5 Ultra four tile shapes were within about 5%. The M4 Max is a
laptop: its rows were taken after a 20-second pause at nominal thermal
pressure, because sustained load slows its full search (see the
[benchmark report](o-means-benchmarks-2026-11-18.md)).

Where a batch's time goes on M4 Max, net of one dispatch per stage:

| Stage | SPACEV 1M, d=100, 32,768 rows | GooAQ, d=768, 65,536 rows |
|---|---:|---:|
| Scan | 2.48 ms | 29.84 ms |
| Probe (coarse GEMM and selection) | 0.72 ms | 2.13 ms |
| Bucket | 0.20 ms | 0.35 ms |
| Statistics | 0.12 ms | 1.92 ms |
| Batch gather and centring | 0.10 ms | 2.01 ms |
| EMA update | 0.11 ms | 0.93 ms |
| Mirror, reduce, residuals, closing sums | 0.24 ms | 2.33 ms |
| Total | 3.97 ms | 39.52 ms |

The scan is 62–76% of a batch. The largest remaining items are the padding
inside the scan (about a fifth of its work) and, at low dimension, probing.

## Fit speed and quality

Three seeds on an M5 Ultra, 18 datasets, against `EMeans(recipe="faiss")`
with the same batch law, seed and starting centroids, both from resident
inputs. "Same epochs" divides e-means' fit time by o-means' at one and two
epochs. "To e-means' error" divides e-means' time at one, two and three
epochs by the time o-means needs to reach the same held-out error. Both are
geometric means, with the range over datasets and budgets in parentheses.

| Datasets | Centroids compared | Same epochs, float32 | Same epochs, BF16 | To e-means' error, float32 | To e-means' error, BF16 |
|---|---:|---:|---:|---:|---:|
| 15 embedding sets, 0.18–1.5M rows, 8,192–16,384 centroids | 10–25% | 4.2× (1.6–5.6) | 3.3× (1.5–5.2) | 4.2× (1.8–6.1) | 3.5× (1.7–5.2) |
| SPACEV and DEEP, 10M rows, 65,536 centroids | 6% | 9.6× (9.0–10.3) | 5.9× (5.2–6.6) | 8.8× (7.7–10.4) | 5.9× (5.0–6.6) |
| All 18, GloVe included | 6–100% | 4.44× | 3.42× | 4.44× | 3.55× |

Held-out error at the same epochs was −1.14% to +0.10% of e-means' at one
epoch, where the closing mean helps, and −0.17% to +0.36% at two. O-means
needs more epochs than e-means to match its two- and three-epoch error, which
is why the speed-up at equal error falls from 4.7× at one epoch to 4.1× at
three in float32. With a full search (`assignment="dense"`), o-means matched
e-means within 0.05% at two epochs and ran at its speed (0.96–1.03×), as it
should: the two then run the same algorithm.

On the final centroids of a one-epoch fit, 0.25–1.3% of rows receive a
different centroid from the two-level search than from a full search
(measured on DEEP 1M, SPACEV 1M, ImageNet-CLIP, GooAQ and AG-News).

On a MacBook Pro M4 Max the same campaign, timed with the configurations
taking turns because that laptop throttles, gave 4.13× (float32) and 3.96×
(BF16) to e-means' error over the 18 datasets, 4.20× and 3.90× at the same
epochs, and 7.3× and 7.0× to e-means' error at ten million rows and 65,536
centroids: [M4 Max report](o-means-benchmarks-m4-max-2026-11-19.md). On M1
Ultra, same epochs at 16,384 centroids: 2.8–4.1× on SPACEV 1M and
ImageNet-CLIP. Per-dataset tables, the comparison at equal time, the sweep
over the centroid count and the method are in the
[benchmark report](o-means-benchmarks-2026-11-18.md).

## Cost-based revival

`revival="cost"` replaces the mass rule with e-means'
[cost-based revival](e-means.md#cost-based-revival): every five mini-batches
the centroids that are cheapest to remove move onto the clusters with the
longest axes, which split along the axis. It is opt-in. The default
`revival="mass"` behaves as before.

```python
model = OMeans(n_clusters=16384, max_iter=1, revival="cost").fit(X)
```

The statistics, the selection, the split and its clipping to the data's range
are those of `EMeans(revival="cost")` and are described in its guide. Three
things are o-means' own.

**The margin comes from the probed cells.** A centroid's removal cost sums,
over its rows, the distance to their second-nearest centroid minus the
distance to their nearest one. The two-level search takes both among the
centroids a row was compared with: those of its probed cells and the split
links of its best match. Where a row's nearest centroid is among them, the
margin is at least a full search's; a row that missed it has the margin
between the two best it met. With the default cells and probes, 98–99% of
rows received the full search's margin on SPACEV 1M and ImageNet-CLIP and the
summed margins were 0.1–0.3% higher; on FB-SSNPP, where the two-level search
misses more, 88% did and the sum was 2.7% lower (32,768 rows against the
centroids of a one-epoch fit). The reference's IVF training takes the margin
within the probed lists in the same way. A row that met a single centroid
adds nothing to a cost.

The scan keeps the second-smallest score of each (row, probe) pair in
registers next to the running minimum, so the margin needs no further
distances. The reduce step merges the best and second scores over a row's
probes and links.
Every centroid counts once: a linked centroid can also lie in a probed cell,
and after two moves between cell builds a link can point at its own centroid
or back at the best match. Labels are those of the search without the margin.

**Moved centroids are linked like split children.** A centroid that moves
stays filed in its old cell until the cells are next built. Its donor links to
it, so rows whose best match is the donor also test it. During the first pass
the cells are filed again after every revival check, as before; in later
passes a moved centroid waits up to half a pass. A move displaces both
centroids further than a mass-based split does, so more rows miss their
nearest centroid in those passes than under the mass rule: 1.24% against
1.07% in the second pass of a two-epoch fit on SPACEV 1M, and 0.45% against
0.33% on ImageNet-CLIP. Filing the centroids again after every check of the
later passes removed that difference (0.97% and 0.26%) and changed held-out
error by −0.01% to +0.04% per dataset on the embedding datasets, so the
cadence is unchanged. Where far more centroids move it does matter; see
[Limits](#limits).

**Closing.** Centroids keep moving to the end of a fit, so the rows behind a
closing mean were partly assigned to centroids that moved later. When
training ends they are sorted out as in
[e-means](e-means.md#cost-based-revival):

- a row whose centroid was moved onto a donor afterwards (a stale row) is
  assigned again to the final centroids;
- a row whose centroid was split afterwards goes to the nearer of that
  centroid and the one that took the other half at the first such split,
  unless that one moved again.

This holds for both closing means: for the mean of the last pass from two
epochs up, and below two epochs for the recency-weighted mean, whose rows are
those of the whole fit with their weights. The stale rows are assigned again
with the search of the fit. Under the two-level search the final centroids
are first filed in the cells again, because a moved centroid is still filed
where it came from, and the search then needs no split links. Under the full
search (`assignment="dense"`, or after `auto` returns to it) the stale rows
get a full search, the margins come from that search too, and from two epochs
up the fit is `EMeans(recipe="faiss", revival="cost")`.

Few rows are read again for this. The closing sums are built during training,
every row under the centroid it was assigned to, and a move drops the sums of
the moved centroid, whose rows are exactly the stale ones. At the end one
kernel visits the closing rows in place: a row that stays where it was
counted costs its labels, a row with a twin two distances, and a row that
ends at another centroid is moved from one centroid's sums to the other's,
as its offsets from the two centroids. The rows each centroid holds in the
end are then counted batch by batch with integer atomics, as training counts
them, so a centroid with a million closing rows closes as exactly as one with
a hundred. The labels and the order of the closing rows stay on the GPU
while training, 8–10 bytes per row, and sorting them out takes 60–75 bytes
per row for a moment at the end (measured on eight million rows); one mask of
the rows is read back to the host to find the stale ones. With
`train_device(..., capture_assignments=True)` the captured labels are those
the closing means were taken over. `recipe_["closing_moves"]` is
`"rerouted_rows"`, and `unused_threshold` belongs to the mass rule and must
stay `None`.

A first version adjusted the closing sums at every move instead and kept
nothing per row: below two epochs the donor and the moved centroid received
half of the donor's closing sums each, displaced with the two positions, and
from two epochs up a centroid of a last-pass move returned its EMA position.
It was replaced after e-means' closing was. Every rule was scored on the same
centroid trajectories, on five embedding datasets and on synthetic mixtures
with more centroids than separated clusters; held-out error of the cost rule
against the mass rule with its own closing mean:

| Closing rule | Embeddings, 1 epoch | 1.5 | 2 | 3 | Mixture, 1 epoch | 1.5 | 2 | 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nothing done at a move; the closing mean | −0.09% | −0.17% | −0.33% | −0.40% | +44.7% | +45.1% | +2.8% | +5.4% |
| Every centroid's EMA position, without a closing mean | −0.46% | −0.40% | −0.36% | −0.42% | +12.1% | +15.6% | +3.3% | +7.3% |
| Half of the donor's sums each, displaced with the two centroids (first version below two epochs) | −0.62% | −0.50% | −0.38% | −0.41% | +7.8% | +11.6% | +2.2% | +3.9% |
| The EMA position for the centroids of a move of the closing rows (first version from two epochs) | −0.47% | −0.40% | −0.38% | −0.42% | +12.1% | +15.6% | +3.1% | +5.7% |
| Stale rows assigned again with a full search, twin rows to the nearer half | −0.62% | −0.47% | −0.39% | −0.41% | −1.5% | +0.4% | −4.3% | −1.9% |
| **The same with the two-level search over the centroids filed again (implemented)** | −0.62% | −0.47% | −0.38% | −0.41% | −1.4% | +0.7% | −4.2% | −1.8% |
| The same, a row following every later split of its centroid (not implemented) | −0.72% | −0.50% | −0.39% | −0.41% | −2.2% | −0.2% | −4.5% | −2.1% |
| Every closing row assigned again to the final centroids (one more pass) | −0.96% | −0.52% | −0.46% | −0.43% | −3.1% | −1.9% | −5.6% | −3.3% |

The embeddings are five datasets at 16,384 centroids with two seeds, and the
mixture has 12,000 separated Gaussian modes and 16,384 centroids, eight
seeds, under the default two-level search.

- On the embedding datasets the displaced halves and the sorted-out rows are
  level on average. The rows are 0.05–0.09% better on DEEP, SPACEV and
  ImageNet-CLIP at one epoch and 0.20% worse on FB-SSNPP, where a fit makes
  more moves than it has centroids: 70% of its closing rows have a twin, a
  centroid is split several times, and a row follows only the first of those
  splits. Following every one of them in turn was better still, by 0.10% on
  average at one epoch; that is not implemented, in either estimator.
- With more centroids than separated clusters the first version fails, in
  every mixture measured. A split places the two halves by a Gaussian
  estimate along the donor's long axis, which is short of the mark for a
  donor that covers two separated clusters; the running positions recover
  within a few batches, and closing sums displaced by it do not. The EMA
  positions are poor for the same reason wherever many centroids moved
  shortly before the end.
- The sorted-out rows were at least as good as the first version in all 64
  combinations of mixture, search and budget, so one rule applies at every
  budget.
- For the stale rows the two-level search gave the same error as a full
  search on the embedding datasets, to 0.01%, and within 0.5 points on the
  mixtures once the final centroids are filed again. Through the cells as
  training left them it was up to 3.2 points worse there.

### What it costs

The margin itself is nearly free: the two-level assignment takes 0.3–3%
longer. The rest is the statistics and the closing. Every batch runs e-means'
two kernels for the removal costs and axis sums and for their EMA, and every
fifth batch a revival check that rewrites whole centroid tables in about
twenty array operations, where the mass rule needs a few. One batch of 32,768
rows against 16,384 centroids in float32, mass rule → cost rule, the two
taking turns (`stage_bench.py`, M5 Ultra):

| | SPACEV 1M (d=100) | FB-SSNPP (d=256) | ImageNet-CLIP (d=512) |
|---|---:|---:|---:|
| Training batch | 1.76 → 1.90 ms | 2.94 → 3.13 ms | 3.81 → 4.25 ms |
| Two-level assignment alone | 1.59 → 1.64 ms | 2.72 → 2.73 ms | 3.42 → 3.47 ms |
| Revival check, every fifth batch | 0.60 → 0.83 ms | 0.64 → 1.19 ms | 0.76 → 1.96 ms |
| The same with its part in the closing mean | 0.63 → 0.90 ms | 0.76 → 1.33 ms | 1.34 → 2.11 ms |

The closing runs once per fit. At 16,384 centroids on one million rows it
took 4.2–7.4 ms after one epoch, 5–8% of the fit, and 2.4–3.1 ms after two,
1–2%: about half of it is the second search of the stale rows, 2.4–3.5% of
the rows after one epoch and 0.1–0.3% after two (`closing_profile.py`, M5
Ultra).

Whole fits from resident inputs at 16,384 centroids, the two rules taking
turns at nominal thermal pressure (`fit_time.py`, M5 Ultra). The ranges cover
float32 and BF16 operands:

| Dataset | One epoch, float32 | Cost rule / mass rule, one epoch | Two epochs |
|---|---:|---:|---:|
| DEEP 1M (d=96) | 0.049 → 0.056 s | 1.14 | 1.09 |
| SPACEV 1M (d=100) | 0.056 → 0.064 s | 1.14–1.15 | 1.08–1.09 |
| FB-SSNPP 1M (d=256) | 0.094 → 0.110 s | 1.15–1.16 | 1.09–1.11 |
| ImageNet-CLIP (d=512) | 0.136 → 0.160 s | 1.16–1.18 | 1.14–1.16 |

The cost grows with the dimension: the statistics and the check work on whole
tables of `n_clusters × n_features` values, and the two-level search leaves
them a larger share of a batch than e-means' full search does, where the same
rule costs 6–11% at one epoch and 1–6% at two. The M4 Max could not be timed
at rest with this closing: under another project's load its ratios were
1.10–1.18 at one epoch and scattered between 1.10 and 1.33 at two.

### What it gains

Held-out error against `revival="mass"` with the same seed, starting
centroids and epoch budget: 16,384 centroids, three seeds, float32, default
search. "Mass rule needs" is the smallest epoch budget at which the mass rule
reaches the same error, interpolated between its results at 1, 1.5, 2, 2.5, 3
and 4 epochs.

| Dataset | 1 epoch | Mass rule needs | 2 epochs | Mass rule needs | 3 epochs | Mass rule needs |
|---|---:|---:|---:|---:|---:|---:|
| DEEP 1M (d=96) | −0.64% | 1.58 | −0.22% | 2.98 | −0.30% | more than 4 |
| SPACEV 1M (d=100) | −0.88% | 1.48 | −0.61% | 3.47 | −0.55% | more than 4 |
| FB-SSNPP 1M (d=256) | +0.05% | 1 | −0.18% | 1.47 | −0.25% | more than 4 |
| ImageNet-CLIP (d=512) | −0.88% | 1.75 | −0.53% | more than 4 | −0.54% | more than 4 |
| GloVe-200 | −0.54% | 1.22 | −0.39% | 2.65 | −0.39% | more than 4 |
| Mean | −0.58% | | −0.38% | | −0.41% | |

The cost rule had the lower error in 55 of the 60 seed-level comparisons at
1, 1.5, 2 and 3 epochs; the five exceptions are FB-SSNPP below two epochs
(+0.02% to +0.08%). With BF16 operands the changes were −0.66% to −0.96% at
one epoch and −0.31% to −0.65% at two (DEEP, SPACEV, ImageNet-CLIP). On
SPACEV 10M with 65,536 centroids, one seed, error was 1.09% lower at one
epoch and 0.57% lower at two, and the two-epoch fit was below the mass rule's
three-epoch error. An M5 Ultra reproduced the 1M results: −0.63% to −0.90% at
one epoch, −0.24% to −0.58% at two and −0.31% to −0.61% at three on DEEP,
SPACEV and ImageNet-CLIP, and +0.04%, −0.18% and −0.23% on FB-SSNPP.

The one-epoch gain is smaller than in `EMeans` (−0.4% to −1.4%), because
o-means' mass rule already closes a one-epoch fit with the recency-weighted
mean. On FB-SSNPP there is no gain below two epochs and a small one above.
Two things meet there: the two-level search misses 7–20% of the nearest
centroids with the default cells and probes, under either rule, and the
closing follows one split per row where centroids are split several times.
The mass rule's error is also not monotonic in the budget on that dataset: it
is lower at 1.5 epochs, with the recency-weighted mean, than at 2 or 2.5
epochs with the mean of the last pass, which is why 1.5 epochs of the mass
rule match two epochs of the cost rule.

Taken together: on four of the five datasets the mass rule needs 1.2 to 1.8
epochs to reach the error of one epoch with the cost rule, and 2.6 to more
than 4 epochs to reach that of two, against fits that take 14–18% longer at
one epoch and 8–16% longer at two on the M5 Ultra. On FB-SSNPP one epoch with
the cost rule is no better than one with the mass rule and costs 15–16% more.

### Limits

- **Approximate margins.** The margin, and with it the removal cost, is
  approximate where a row's nearest or second-nearest centroid lies in a cell
  it did not probe. Fewer probes, or data whose cells separate poorly, make
  it coarser.
- **At least two probes.** A row that searches one cell can meet a single
  centroid; that centroid's cost is then not measured, it counts as free to
  remove and it moves at every check. With one probe and 1,024 centroids in
  512 cells of a synthetic mixture, the cost rule was 1.0% worse than the mass
  rule, and with two probes 0.9% better. With `n_probe=1` and more than one
  cell, `assignment="two_level"` therefore raises an error and `auto` uses the
  full search.
- **More centroids than well-separated clusters.** Surplus centroids pair up
  inside clusters, a paired centroid is cheap to remove, and many centroids
  move at every check, to the end of training. Eight seeds per case, against
  the mass rule:
  - On mixtures of 2,048 to 16,384 centroids with 1.37 centroids per mode,
    the cost rule ended 3.0–11.3% lower under the full search at one, 1.5,
    two and three epochs, on every seed.
  - Under the two-level search it gained less: on the mixture of 16,384
    centroids, where `auto` selects that search, −1.4%, +0.7%, −4.2% and
    −1.8% at one, 1.5, two and three epochs. A fit makes about 1.6 times as
    many moves as it has centroids there, and after the first
    pass a moved centroid waits up to half a pass to be filed in its own
    cell. Filing the centroids again after every check of the later passes
    lowered the error there by 1.4% at 1.5 epochs and 1.0% at two; that is
    not implemented.
  - On three smaller mixtures (205 to 410 centroids) the outcome is erratic:
    between 9.7% lower and 13.2% higher on average, single seeds up to 58%
    higher. One more assignment of every closing row does not remove that.
    It is the limit of the rule that the
    [e-means guide](e-means.md#limits) describes: both centroids of a pair
    can move at the same check, and a check on the last step of training has
    no batch after it to recover in.
  - With overlapping modes, or more modes than centroids, the cost rule was
    0.3–3.3% lower on every seed.
- **Corrected sums.** The closing corrects the float32 sums built during
  training where `EMeans` forms them again. With over a million closing rows
  on one centroid, every closing mean was within 6·10⁻⁵ of the float64 mean
  of its rows at coordinates near 100. A centroid that ends with a small
  share of the rows it was counted with keeps the rounding of the sums they
  were part of: one row kept of ten thousand with unit spread around 100, and
  its mean was off by up to 0.4; one in a hundred kept, by 0.004.
- **Size.** Fewer than 2²¹ centroids, as in `EMeans`; the two-level search
  itself stops at 65,536.
- **Coverage.** Measured on an M4 Max and an M5 Ultra with MLX 0.32.4 on dense
  embeddings at 16,384 and 65,536 centroids and on synthetic mixtures. On an
  M1 Ultra with MLX 0.31.1, where the search uses the scalar scan, the float32
  tests pass; fits were not timed there.

Scripts and raw results are in the
[experiment folder](../benchmarks/experiments/omeans-cost-revival-2026-11-24/README.md).

## Limitations

- **Uneven cells reduce or remove the saving.** On unnormalized GloVe-200
  most cells hold one to four centroids and a few hold the rest. With two of
  three seeds the search compared 42–45% of the centroids and fits were
  1.7–2.6× faster than e-means on M5 Ultra. With the third it compared
  99–100%, and a forced two-level fit ran at 0.82–1.27× of e-means' speed.
  `auto` detects that case after the first batch and returns to the full
  search; the fit then takes as long as e-means. The upstream package reports
  the same effect on synthetic high-dimensional mixtures.
- **The search is approximate**, with no worst-case bound on missed
  neighbours. The upstream package reports up to 1.7% higher error at equal
  epochs on dense synthetic Gaussian mixtures; a larger `n_probe` trades speed
  for accuracy.
- **Above 65,536 centroids** the two-level search is not available: its cell
  sort stays inside MLX's verified sort widths, and larger tables were not
  evaluated upstream either.
- **Small data gains little.** On the 60,000 × 784 MNIST-family datasets the
  two-level search is 1.4× faster than e-means at 4,096 centroids and
  2.0–2.3× at 8,192 from two epochs on M4 Max. A one-epoch fit at 4,096
  centroids has only 15 batches to amortize the first cell build: it gains
  1.1× on M4 Max and was 7–11% slower than e-means on M5 Ultra. `auto`
  therefore keeps the full search for it on M5 Ultra and M1 Ultra (see
  [Parameters](#parameters)), where it runs at 0.97× of e-means' speed, the
  cost of o-means' own loop at this size. See the
  [MNIST-family results](../benchmarks/experiments/mnist-family-2026-11-02/README.md#o-means).
- **Hardware coverage** is M1 Ultra, M4 Max and M5 Ultra with MLX 0.32.4.
- **Laptops throttle.** Under sustained load a MacBook Pro M4 Max slowed the
  full search far more than the two-level search, so o-means' advantage there
  grows with run time. Compare the two only in matched thermal states; the
  benchmark tools record the thermal pressure level for that reason.
- No spherical mode, slow EMA or paper recipe; use `EMeans` for those. The
  whole input must fit on the GPU, as for `EMeans`.

## Reproducing measurements

```bash
.venv/bin/python -m benchmarks.e_means.two_level_bench --dataset spacev-1M \
    --precision float32 bfloat16
.venv/bin/python -m benchmarks.e_means.omeans_compare run --seeds 10 11 12
.venv/bin/python -m benchmarks.e_means.omeans_report \
    --append benchmarks/e_means/omeans_report_notes.md
.venv/bin/python -m benchmarks.e_means.omeans_centroid_sweep run \
    --datasets spacev-1M imagenet-clip-512-normalized --output sweep.jsonl
```

- `two_level_bench` times one batch stage by stage. It accepts
  `--data file.npy` for machines without the dataset cache, and `--rest` for
  a pause before timing on a laptop.
- `omeans_compare` runs each (dataset, precision, seed) in a fresh process
  and records the hash of every measured source file and the thermal pressure
  level of every timed call. Run it from a checkout nobody else edits, on a
  machine whose fit time stays flat under continuous load, and pass
  `--faiss-source` when working in a git worktree.
- `omeans_interleaved` runs the same campaign with the timed calls of all
  configurations taken in turn, for a laptop whose GPU throttles: it keeps
  the configurations in one machine state where `omeans_compare` would time
  them minutes apart.
- `omeans_report` refuses mixed, incomplete or throttled campaigns; records
  of `omeans_interleaved` may have seen thermal pressure, which the report
  then states.
- `omeans_centroid_sweep` times e-means, forced two-level and `auto` in turn
  over the centroid count; `omeans_device_fits` does the same from `.npy`
  files on a machine without the dataset cache.
