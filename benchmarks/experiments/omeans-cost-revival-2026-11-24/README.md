# Cost-based revival for o-means, 2026-11-24

Scripts and raw results behind the
[Cost-based revival](../../../docs/o-means.md#cost-based-revival) section of the o-means
guide: the measurements of `OMeans(revival="cost")` against the mass rule, and the study of
its closing mean. It continues the
[e-means experiment](../emeans-cost-revival-2026-11-24/README.md), whose loader, scoring and
analysis scripts it reuses. Measured on a MacBook Pro M4 Max (40-core GPU, 128 GB) and a Mac
Studio M5 Ultra with MLX 0.32.4, Python 3.14 and faiss 1.16.0 (scoring only).

The closing was implemented twice on the same day. The first version adjusted the closing
sums at every move and kept nothing per row: below two epochs the donor and the moved
centroid received half of the donor's closing sums each, displaced with the two positions,
and from two epochs up a centroid involved in a move of the last pass returned its EMA
position, which was e-means' first rule. After e-means' rule was found to fail where most
centroids move and was
[replaced](../emeans-cost-revival-2026-11-24/README.md#closing-rule), o-means' was measured
again on the same kind of data and replaced too: the closing rows are now sorted out as in
e-means, at every budget. [Closing rule](#closing-rule) has the study, and
`results/first_closing/` the results of the first version.

The closing changed once more on 2026-12-25. Here a row whose centroid was split later goes
to the nearer half of the first such split; that is the closing of releases 0.1.8 to 0.1.12
and of every result below. Now a row follows every later split in turn. The rule, the cost
arms measured again and the study that compares the two are in
[Closing rows follow every later split](../cost-revival-lineage-2026-12-25/README.md). The
scripts of this folder follow the library: `closing_study.py` scores both rules (`reroute`
is the one of this file, `lineage` the new one), and `closing_profile.py` and `exactness.py`
call the current kernels.

Quality numbers on the embedding datasets are held-out mean squared error on the test split
of the e-means benchmark datasets, scored by `benchmarks.e_means.run.mse` (faiss float32
assignment, float64 residuals), against `OMeans` with the mass rule and the same seed,
initial centroids and epoch budget. Seeds are 10, 11 and 12, and `assignment="auto"` unless
stated: the two-level search with 128 cells and 16 probes (12 on ImageNet-CLIP) on every
dataset but GloVe-200, where seed 10 returns to the full search after the first batch.

## Data

The cached datasets of the [e-means benchmarks](../../e_means/README.md)
(`~/.cache/mlxlearn/e_means`) and the pinned faiss checkout that defines their splits. In a
git worktree pass `--faiss-source /path/to/main-checkout/tmp/e_means/faiss`. A dataset
argument ending in `-train.npy` reads that file and the `-test.npy` beside it instead; the
M5 Ultra ran from such copies. `surplus.py` draws its own mixtures: rows with unit noise
around Gaussian modes, the mixtures and seeds of `surplus.py` in the e-means experiment and
one of 16,384 centroids.

## Scripts

| Script | What it does |
|---|---|
| `closing_study.py` | Trains once per configuration with the library's kernels and keeps what every closing rule needs: the closing sums of the rules that adjust them at each move, and the labels, order and moves of the closing rows. Every rule is then scored on that one trajectory. `--check-library` compares the loop's version of the implemented rule with `OMeans.fit`; `--misses` records the share of rows whose two-level label differs from a full search; `--refile check` files the centroids again after every revival check of the later passes; `--time-walks` times the walks down the splits (added on 2026-12-25 with the rules `lineage` and `lineage/all`). |
| `closing_summary.py` | Tabulates the closing study. |
| `surplus.py` | The same comparison on mixtures with more centroids than separated modes, with overlapping modes and with more modes than centroids: `--rules` scores every closing rule on one trajectory, and without it the script fits `OMeans` with both revival rules. |
| `fits.py` | Fits `OMeans` with either rule and scores it (`lib`, `libcost`); the records are the ones `analyze.py` of the e-means experiment reads. |
| `fit_time.py` | Times whole fits with both rules in turn from resident inputs. It waits for nominal thermal pressure before every timed call. |
| `closing_profile.py` | Times the parts of the closing of a cost-rule fit with a synchronizing copy of `OMeans._sort_out_closing`. |
| `exactness.py` | Compares closing means with the float64 means of their rows where a centroid holds over a million closing rows, and where a centroid keeps a small share of the rows it was counted with. |
| `stage_bench.py` | Times the stages of one training batch with and without the margin and the revival statistics, the revival check of both rules, and compares the margins of the probed cells with those of a full search. |
| `single_probe.py` | Compares the two rules with one and with several probes on a synthetic mixture, with the library's two-probe requirement switched off. |

## Results

### `OMeans(revival="cost")` against the mass rule

`fits.py` and `analyze.py --mode libcost`; `results/library_grid.jsonl` (M4 Max). 16,384
centroids, float32, mean of three seeds. "Needs" is the smallest epoch budget at which the
mass rule reaches the same error, interpolated between its results at 1, 1.5, 2, 2.5, 3
and 4 epochs.

| Dataset | 1 epoch | Needs | 1.5 epochs | Needs | 2 epochs | Needs | 3 epochs | Needs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DEEP 1M (d=96) | −0.64% | 1.58 | −0.48% | 2.64 | −0.22% | 2.98 | −0.30% | >4 |
| SPACEV 1M (d=100) | −0.88% | 1.48 | −0.72% | 2.32 | −0.61% | 3.47 | −0.55% | >4 |
| FB-SSNPP 1M (d=256) | +0.05% | 1 | +0.03% | 1.47 | −0.18% | 1.47 | −0.25% | >4 |
| ImageNet-CLIP (d=512) | −0.88% | 1.75 | −0.69% | 3.17 | −0.53% | >4 | −0.54% | >4 |
| GloVe-200 | −0.54% | 1.22 | −0.39% | 2.60 | −0.39% | 2.65 | −0.39% | >4 |
| Mean | −0.58% | | −0.45% | | −0.38% | | −0.41% | |

55 of the 60 seed-level comparisons favour the cost rule. The five exceptions are FB-SSNPP
below two epochs: +0.02% to +0.08% with the three seeds at one epoch, and +0.04% and +0.06%
with two of them at 1.5 epochs. On that dataset the cost rule gains nothing below two
epochs; [Closing rule](#closing-rule) shows why.

The mass rule's own error is not monotonic in the budget, because the closing mean changes
at two epochs. Mean over three seeds:

| Dataset | 1 | 1.5 | 2 | 2.5 | 3 | 4 epochs |
|---|---:|---:|---:|---:|---:|---:|
| DEEP 1M | 0.392502 | 0.390231 | 0.388629 | 0.388625 | 0.387712 | 0.387028 |
| SPACEV 1M | 7352.62 | 7284.55 | 7238.10 | 7229.24 | 7202.63 | 7184.81 |
| FB-SSNPP 1M | 113,653 | 113,154 | 113,384 | 113,282 | 113,183 | 113,044 |
| ImageNet-CLIP | 0.214871 | 0.213430 | 0.212497 | 0.212381 | 0.212038 | 0.211583 |
| GloVe-200 | 28.8499 | 28.4957 | 28.4871 | 28.3983 | 28.3253 | 28.2468 |

On FB-SSNPP 1.5 epochs with the recency-weighted mean beat 2, 2.5 and 3 epochs with the mean
of the last pass. That is a property of the closing means, not of revival, and it is why
1.5 epochs of the mass rule match two epochs of the cost rule there.

BF16 operands (`--option '{"precision": "bfloat16"}'`, `results/library_bf16.jsonl`); 17 of
18 seed-level comparisons favour the cost rule (the exception is +0.01%):

| Dataset | 1 epoch | 2 epochs |
|---|---:|---:|
| DEEP 1M | −0.66% | −0.31% |
| SPACEV 1M | −0.93% | −0.65% |
| ImageNet-CLIP | −0.96% | −0.62% |

SPACEV 10M, 65,536 centroids, seed 10 (`results/library_10m.jsonl`): mass rule 6464.33,
6381.53 and 6356.60 at one, two and three epochs; cost rule 6393.92 at one epoch (−1.09%)
and 6345.14 at two (−0.57%), below the mass rule's three-epoch error.

M5 Ultra (`results/library_grid_m5_ultra.jsonl`, three seeds); 34 of the 36 seed-level
comparisons favour the cost rule, the exceptions being FB-SSNPP at one epoch with two seeds:

| Dataset | 1 epoch | 2 epochs | 3 epochs |
|---|---:|---:|---:|
| DEEP 1M | −0.63% | −0.24% | −0.31% |
| SPACEV 1M | −0.87% | −0.58% | −0.61% |
| FB-SSNPP 1M | +0.04% | −0.18% | −0.23% |
| ImageNet-CLIP | −0.90% | −0.56% | −0.53% |

Against the first closing (`results/first_closing/`, the same mass-rule fits), M4 Max:

| Dataset | 1 epoch | 1.5 epochs | 2 epochs | 3 epochs |
|---|---:|---:|---:|---:|
| DEEP 1M | −0.58% → −0.64% | −0.48% → −0.48% | −0.23% → −0.22% | −0.31% → −0.30% |
| SPACEV 1M | −0.80% → −0.88% | −0.70% → −0.72% | −0.61% → −0.61% | −0.55% → −0.55% |
| FB-SSNPP 1M | −0.15% → +0.05% | −0.09% → +0.03% | −0.19% → −0.18% | −0.25% → −0.25% |
| ImageNet-CLIP | −0.81% → −0.88% | −0.68% → −0.69% | −0.53% → −0.53% | −0.54% → −0.54% |
| GloVe-200 | −0.59% → −0.54% | −0.43% → −0.39% | −0.38% → −0.39% | −0.40% → −0.39% |
| Mean | −0.59% → −0.58% | −0.48% → −0.45% | −0.39% → −0.38% | −0.41% → −0.41% |

On these datasets the two closings are level on average. Below two epochs the new one is
0.06–0.08% better on DEEP, SPACEV and ImageNet-CLIP at one epoch and 0.20% worse on
FB-SSNPP; from two epochs up nothing changes beyond 0.01%. What the new closing buys is on
the [mixtures](#more-centroids-than-separated-clusters).

How far a number here can be trusted (`results/repeatability.jsonl`: six fits per
configuration in one process with seed 10, on DEEP, SPACEV and ImageNet-CLIP at one and two
epochs). The cost rule's held-out error spread over less than 0.0001% and equalled the
grid's records, which came from another process. The mass rule's spread over 0.03% and 0.09%
on DEEP, 0.002% or less on ImageNet-CLIP, and not at all on SPACEV, whose rows are integers.
Three runs of the cost arms of the grid, taken while the closing code changed, differed by
0.06% at most (FB-SSNPP and GloVe-200 at three epochs) and by 0.01% in standard deviation.
The records in `results/` are those of the final code.

### Fit time

`fit_time.py`, 16,384 centroids, the two rules taking turns, every timed call at nominal thermal
pressure, medians of 7 rounds. M5 Ultra (`results/fit_time_m5_ultra.jsonl`):

| Dataset | Precision | Mass rule, 1 epoch | Cost rule | Ratio | Mass rule, 2 epochs | Cost rule | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| DEEP 1M (d=96) | float32 | 0.049 s | 0.056 s | 1.143 | 0.095 s | 0.104 s | 1.091 |
| DEEP 1M (d=96) | BF16 | 0.049 s | 0.055 s | 1.135 | 0.094 s | 0.102 s | 1.087 |
| SPACEV 1M (d=100) | float32 | 0.056 s | 0.064 s | 1.149 | 0.108 s | 0.118 s | 1.094 |
| SPACEV 1M (d=100) | BF16 | 0.055 s | 0.063 s | 1.138 | 0.105 s | 0.114 s | 1.084 |
| FB-SSNPP 1M (d=256) | float32 | 0.094 s | 0.110 s | 1.160 | 0.186 s | 0.206 s | 1.109 |
| FB-SSNPP 1M (d=256) | BF16 | 0.091 s | 0.105 s | 1.146 | 0.180 s | 0.196 s | 1.090 |
| ImageNet-CLIP (d=512) | float32 | 0.136 s | 0.160 s | 1.180 | 0.261 s | 0.304 s | 1.163 |
| ImageNet-CLIP (d=512) | BF16 | 0.131 s | 0.152 s | 1.164 | 0.248 s | 0.282 s | 1.139 |

With the first closing the ratios were 1.06–1.15 at one epoch and 1.06–1.15 at two
(`results/first_closing/fit_time_m5_ultra.jsonl`). The new closing adds 5–8 points at one
epoch on DEEP, SPACEV and FB-SSNPP and 3–4 on ImageNet-CLIP, and 1–2 points at two epochs.

The M4 Max was not timed at rest. Another project's jobs loaded the laptop for the whole session
and it stayed at thermal pressure level 1 or 2, where fits ran about twice as slowly as on the idle
machine (DEEP 1M, one epoch, mass rule: 0.180 s against 0.096 s). Under that load, waiting at most
two seconds before a timed call, the ratios were 1.10–1.18 at one epoch and 1.10–1.33 at two
(`results/fit_time_m4_max_loaded.jsonl`, 7 rounds). They scatter too much to say more than that
the cost is of the M5 Ultra's order. At nominal pressure the first closing's ratios had been
1.09–1.15 at one epoch and 1.08–1.14 at two (`results/first_closing/fit_time_m4_max.jsonl`).

### Where the time goes

`stage_bench.py`: one batch of 32,768 rows against the 16,384 centroids of a one-epoch fit, mass
rule → cost rule in milliseconds, medians of alternating blocks at nominal thermal pressure
(`results/stages_*.json`). The first row is a whole training batch as `OMeans.train_device` runs
it, without the revival check. The stages below it are timed alone and include one dispatch and
one synchronization each, so they add up to more than the batch.

| M5 Ultra | SPACEV 1M (d=100), float32 | FB-SSNPP 1M (d=256), float32 | ImageNet-CLIP (d=512), float32 |
|---|---:|---:|---:|
| Training batch | 1.76 → 1.90 | 2.94 → 3.13 | 3.81 → 4.25 |
| Two-level assignment | 1.59 → 1.64 | 2.72 → 2.73 | 3.42 → 3.47 |
| Scan | 1.28 → 1.29 | 2.35 → 2.37 | 3.06 → 3.12 |
| Reduce | 0.24 → 0.26 | 0.25 → 0.25 | 0.24 → 0.25 |
| Sums and counts → removal cost and axis sums | 0.26 → 0.28 | 0.27 → 0.31 | 0.37 → 0.46 |
| EMA of the centroids → EMA of the revival statistics, axes | 0.27 → 0.26 | 0.25 → 0.28 | 0.30 → 0.38 |
| Revival check, every fifth batch | 0.60 → 0.83 | 0.64 → 1.19 | 0.76 → 1.96 |
| Revival check with its part in the closing mean | 0.63 → 0.90 | 0.76 → 1.33 | 1.34 → 2.11 |
| Full search without → with the margin | 7.57 → 7.56 | 12.75 → 12.72 | 22.10 → 22.12 |

| M5 Ultra, BF16 | SPACEV 1M (d=100), BF16 | ImageNet-CLIP (d=512), BF16 |
|---|---:|---:|
| Training batch | 1.76 → 1.87 | 3.77 → 4.03 |
| Two-level assignment | 1.63 → 1.68 | 3.44 → 3.45 |
| Scan | 1.30 → 1.33 | 3.00 → 3.00 |
| Reduce | 0.23 → 0.24 | 0.24 → 0.24 |
| Sums and counts → removal cost and axis sums | 0.26 → 0.27 | 0.34 → 0.44 |
| EMA of the centroids → EMA of the revival statistics, axes | 0.24 → 0.27 | 0.45 → 0.41 |
| Revival check, every fifth batch | 0.71 → 0.90 | 1.23 → 2.14 |
| Revival check with its part in the closing mean | 0.74 → 0.95 | 1.54 → 2.28 |
| Full search without → with the margin | 4.68 → 4.80 | 18.18 → 18.19 |

The check's part in the closing mean is, for the mass rule, the halving of a donor's sums in a
recency-weighted mean, and for the cost rule the record of the check and the clearing of the moved
centroids' sums. The M4 Max was not measured again for this table: the files
`results/stages_*_m4_max.json` are those of the first closing, whose last row but one timed the
displaced halves, and their other rows are unchanged code (training batch 3.40 → 3.64 ms on SPACEV
and 9.00 → 9.94 ms on ImageNet-CLIP, revival check 0.81 → 1.13 ms and 1.31 → 3.90 ms).

The margin costs the two-level assignment 0.3–3%. A training batch grows by 6–11%, which is
the two statistics kernels, and the revival check grows by the array operations of
`revive_by_cost`, which rewrite whole centroid tables: about twenty of them against a few for
the mass rule's split. Both grow with `n_clusters × n_features`. A kernel that fuses
the two statistics scatters, and one that applies a check in a single pass over the tables, are
the open levers; neither was built here.

The closing comes on top, once per fit (`closing_profile.py`,
`results/closing_profile_m5_ultra.log`, M5 Ultra, seed 10):

| Dataset | Closing, 1 epoch | Share of the fit | Stale rows | Rows with a twin | Closing, 2 epochs | Share of the fit | Stale rows | Rows with a twin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DEEP 1M | 4.2 ms | 7.5% | 2.4% | 24.8% | 2.4 ms | 2.4% | 0.08% | 0.6% |
| SPACEV 1M | 5.2 ms | 8.2% | 3.5% | 32.3% | 2.5 ms | 2.2% | 0.19% | 1.2% |
| FB-SSNPP 1M | 7.2 ms | 6.7% | 3.3% | 69.7% | 3.1 ms | 1.5% | 0.34% | 3.3% |
| ImageNet-CLIP | 7.4 ms | 4.6% | 2.7% | 28.8% | 3.1 ms | 1.0% | 0.12% | 0.8% |

At one epoch about half of it is the second search of the stale rows (1.7–3.9 ms), then the
labels and the mask that finds them (1.0–1.2 ms), the kernel that moves rows between sums
(0.8–1.9 ms) and the count of the rows per batch (0.5 ms). BF16 operands take the same times
within 0.5 ms. The same closing written as
e-means writes it, with the sums rebuilt from every closing row, took 27 ms on DEEP 1M and 93 ms
on ImageNet-CLIP at one epoch on the M4 Max even with the two-level search for the stale rows,
and 34 ms and 142 ms with a full search: a quarter to a third of the fit, of which 25 ms and
77 ms went to reading every closing row again (a synchronizing copy during development; no file
was kept). The closing therefore keeps the sums built during training and moves only the rows
whose centroid changed (see the guide). Under the two-level search it also gathers the stale rows
with MLX's own gather: the BF16 gather kernel is compiled per number of rows, and a count that
differs from fit to fit cost 30–60 ms for a new kernel each time before that.

### How exact the corrected sums are

`exactness.py`; `results/exactness_m4_max.log`. The closing corrects float32 sums where
`EMeans` forms them again, and the first form of its kernel was wrong at scale in two ways
that an independent review found.

- It added every closing row's weight to one float32 accumulator per centroid. The same
  weight added again and again rounds the same way each time: the weight of a centroid was
  off by 6·10⁻⁶ at 10⁴ rows, 1.5·10⁻⁴ at 8·10⁴ and 1.1·10⁻³ at 1.2 million, and unweighted
  counts stopped at 2²⁴. In a one-epoch fit of two million rows with 16 centroids, a blob at
  100 ± 0.05 that holds 1.2 million of them closed at 100.107, 0.11 from the mean of its rows.
- One call took the whole closing, and MLX takes grids below 2³¹ threads: a closing of 2²⁶
  rows raised an error after training.

The kernel now moves a row as its offsets from the two centroids, which are small and of
either sign, and takes at most 2²⁵ rows per call. The rows a centroid holds are counted per
training batch with integer atomics and then weighted, as training counts them. On the same
fit every closing mean is within 4·10⁻⁵ of the float64 mean of its rows at one epoch and
6·10⁻⁵ at two, where `EMeans` is within 2·10⁻⁵, and a fit of 2²⁶ rows completes. The log's
other fit, four million rows on 8 centroids without a move, closes within 7·10⁻⁵. `EMeans`,
whose batches hold 65,536 rows there against o-means' 8,192, is within 1·10⁻³ with either
revival rule; that was not looked into.

What is left is cancellation. A centroid that ends with a small share of the rows it was
counted with keeps the rounding of the sums those rows were part of. With 10,000 rows of
unit spread around 100 on a centroid of which one stays, its mean was off by up to 0.4 in
five draws; with 100 staying, by 0.004; with 1,000 of a million staying, by 0.08; and with the
rows around 1 instead of 100 and one staying, by 0.02. The centroid that takes the rows that
leave is exact to 10⁻⁵ in every case.

### Closing rule

`closing_study.py` and `closing_summary.py`; `results/closing_study.jsonl` (M5 Ultra). Five
datasets, seeds 10 and 11, float32, the two-level search (forced, so GloVe-200 with seed 10
compares 99% of the centroids). Held-out error of the cost rule under each closing rule
against the mass rule with its own closing mean (`halve` below two epochs, `plain` from two
epochs up), mean over the datasets. The rule names are those of `closing_study.py`.

| Closing rule | 1 epoch | 1.5 epochs | 2 epochs | 3 epochs |
|---|---:|---:|---:|---:|
| `plain`: a move changes nothing | −0.09% | −0.17% | −0.33% | −0.40% |
| `ema`: EMA centroids, no closing mean | −0.46% | −0.40% | −0.36% | −0.42% |
| `clear`: both ends start again (the reference without captured labels) | +0.12% | −0.21% | −0.31% | −0.40% |
| `halve`: half of the donor's sums each (the library's rule for mass-based splits) | −0.50% | −0.46% | −0.37% | −0.41% |
| `shift`: displaced halves (the first version below two epochs) | −0.62% | −0.50% | −0.38% | −0.41% |
| `first`: EMA position after a move of the closing rows (the first version from two epochs) | −0.47% | −0.40% | −0.38% | −0.42% |
| `search`: stale rows assigned again, no twins | −0.28% | −0.31% | −0.35% | −0.41% |
| `reroute`: stale rows assigned again with a full search, twin rows to the nearer half (e-means' closing) | −0.62% | −0.47% | −0.39% | −0.41% |
| `reroute/2level`: the same, stale rows through the cells and links as training left them | −0.62% | −0.47% | −0.38% | −0.41% |
| **`reroute/refiled`: the same, stale rows through the cells after the centroids are filed again (implemented)** | −0.62% | −0.47% | −0.38% | −0.41% |
| `reroute/uniform`: as `reroute`, every closing row counting alike | −0.55% | −0.33% | | |
| `lineage`: as `reroute`, a row following every later split of its centroid | −0.72% | −0.50% | −0.39% | −0.41% |
| `again`: every closing row assigned again to the final centroids (one more pass) | −0.96% | −0.52% | −0.46% | −0.43% |

Below two epochs, by dataset, with the share of closing rows that are stale and that have a
twin:

| Dataset, epochs | `shift` | `reroute/refiled` | `lineage` | `again` | Stale | Twin |
|---|---:|---:|---:|---:|---:|---:|
| DEEP 1M, 1 | −0.74% | −0.79% | −0.82% | −1.00% | 2.4% | 24.6% |
| SPACEV 1M, 1 | −0.80% | −0.88% | −0.95% | −1.26% | 3.5% | 32.3% |
| FB-SSNPP 1M, 1 | −0.16% | +0.04% | −0.10% | −0.23% | 3.3% | 69.6% |
| ImageNet-CLIP, 1 | −0.81% | −0.90% | −0.96% | −1.16% | 2.7% | 28.7% |
| GloVe-200, 1 | −0.59% | −0.54% | −0.75% | −1.17% | 1.6% | 62.8% |
| DEEP 1M, 1.5 | −0.55% | −0.55% | −0.55% | −0.56% | 2.3% | 17.3% |
| SPACEV 1M, 1.5 | −0.77% | −0.80% | −0.82% | −0.92% | 3.6% | 23.1% |
| FB-SSNPP 1M, 1.5 | −0.10% | +0.02% | −0.02% | +0.06% | 3.3% | 49.9% |
| ImageNet-CLIP, 1.5 | −0.67% | −0.69% | −0.68% | −0.71% | 2.7% | 20.2% |
| GloVe-200, 1.5 | −0.40% | −0.35% | −0.42% | −0.48% | 3.5% | 43.6% |

On these datasets the displaced halves and the sorted-out rows are level on average: the
rows were better in 11 of the 20 fits below two epochs and the halves in 9. The rows lose on
FB-SSNPP and GloVe-200, where 44–70% of the closing rows have a twin: a fit makes more moves
than it has centroids there (21,900 and 25,600 at one epoch against 16,384), so a centroid is
split several times, and a row follows the first later split only. Following every later
split in turn (`lineage`, evaluated on the host; four to eight rounds below two epochs)
removes most of that and was the best rule without a further pass at one epoch, by 0.10% on
average. It is not implemented, here or in e-means. From two epochs up the rules that adjust
the sums or sort the rows out (`halve`, `shift`, `first`, `reroute`, `lineage`) are within
0.03% of each other on every dataset, as few rows are involved.

The same rules on the mixtures (`surplus.py --rules`, `results/surplus_rules.jsonl`, M5
Ultra, eight seeds; the search is the full one, or a two-level one with the cells and probes
of [the table below](#more-centroids-than-separated-clusters)):

| Modes / centroids | Search | Epochs | `shift` | `first` | `reroute` | `reroute/2level` | `reroute/refiled` | `lineage` | `again` | Stale | Twin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,000 / 4,096 | full | 1 | +3.3% | +7.6% | **−6.8%** | | | −7.2% | −7.8% | 23.2% | 12.9% |
| 3,000 / 4,096 | full | 1.5 | +4.5% | +9.1% | **−5.5%** | | | −6.2% | −6.8% | 27.2% | 15.9% |
| 3,000 / 4,096 | full | 2 | −6.9% | −6.2% | **−10.7%** | | | −10.9% | −11.2% | 7.1% | 11.7% |
| 3,000 / 4,096 | full | 3 | −1.1% | +1.1% | **−6.7%** | | | −6.9% | −7.5% | 4.9% | 13.0% |
| 3,000 / 4,096 | two-level | 1 | +4.6% | +8.8% | −4.3% | −4.1% | **−4.1%** | −4.8% | −5.8% | 22.4% | 13.8% |
| 3,000 / 4,096 | two-level | 1.5 | +10.6% | +14.8% | −1.5% | +1.7% | **−1.0%** | −2.1% | −3.9% | 24.9% | 16.8% |
| 3,000 / 4,096 | two-level | 2 | +2.3% | +3.2% | −4.9% | −4.5% | **−4.8%** | −5.2% | −6.4% | 8.7% | 12.6% |
| 3,000 / 4,096 | two-level | 3 | +4.9% | +6.9% | −1.7% | −1.6% | **−1.6%** | −1.9% | −3.2% | 4.4% | 12.2% |
| 12,000 / 16,384 | full | 1 | +7.2% | +11.6% | **−3.6%** | | | −4.1% | −4.9% | 23.9% | 15.6% |
| 12,000 / 16,384 | full | 1.5 | +6.1% | +10.5% | **−3.0%** | | | −3.7% | −4.4% | 26.1% | 18.0% |
| 12,000 / 16,384 | full | 2 | −5.1% | −4.6% | **−8.6%** | | | −8.8% | −9.1% | 6.4% | 10.8% |
| 12,000 / 16,384 | full | 3 | −2.0% | +0.2% | **−6.0%** | | | −6.1% | −6.7% | 4.4% | 12.1% |
| 12,000 / 16,384 | two-level | 1 | +7.8% | +12.1% | −1.5% | −1.4% | **−1.4%** | −2.2% | −3.1% | 23.1% | 16.7% |
| 12,000 / 16,384 | two-level | 1.5 | +11.6% | +15.6% | +0.4% | +3.1% | **+0.7%** | −0.2% | −1.9% | 24.6% | 18.6% |
| 12,000 / 16,384 | two-level | 2 | +2.2% | +3.1% | −4.3% | −3.9% | **−4.2%** | −4.5% | −5.6% | 7.8% | 12.4% |
| 12,000 / 16,384 | two-level | 3 | +3.9% | +5.7% | −1.9% | −1.8% | **−1.8%** | −2.1% | −3.3% | 4.2% | 12.0% |
| 300 / 410 | full | 1 | +1.4% | +3.1% | **−4.6%** | | | −5.3% | −6.0% | 23.7% | 20.2% |
| 300 / 410 | full | 2 | +23.6% | +25.4% | **+4.5%** | | | +4.0% | +2.9% | 15.7% | 25.9% |
| 3,000 / 4,096, spread 1 | full | 1 | −1.0% | −0.7% | **−1.2%** | | | −1.2% | −2.3% | 3.9% | 18.1% |
| 8,192 / 4,096 | full | 1 | −3.1% | −3.1% | **−3.3%** | | | −3.3% | −4.0% | 1.3% | 8.8% |

The bold column is the implemented rule for that search. With more centroids than separated
modes a fifth to a quarter of the closing rows are stale below two epochs, and both rules
of the first version end above the mass rule in most rows of the table: the displaced
halves by 1–12% below two epochs, and the EMA positions between 6% below and 25% above from
two epochs up, where the sorted-out rows end below it in all rows but two. A split places
the two halves by a Gaussian
estimate along the donor's long axis. For a donor that covers two separated modes that
estimate is short of the modes; the running positions recover within a few batches, and
closing sums that were displaced by it do not. On the two mixtures without surplus
centroids, and on the embedding datasets, the rules differ little. The sorted-out rows were
at least as good as the first version, and as the displaced halves, in every one of the 64
combinations of mixture, search and budget in the file, so one rule now applies at every
budget.

Between the searches for the stale rows: on the embedding datasets the three give the same
error to 0.01%. On the mixtures the cells as training left them are worse by up to 3.2
points (at 1.5 epochs, where moved centroids have waited for half a pass to be filed), and
filing the final centroids again brings the two-level search within 0.5 points of the full
one. Counting every closing row alike (`reroute/uniform`) instead of by recency was worse
on the embedding datasets (by 0.07% and 0.14%) and on the mixtures between 0.04 points
better and 0.9 worse.

The loop reproduces the library: `closing_study.py --check-library` on DEEP 1M, SPACEV 1M
and ImageNet-CLIP at 1, 1.5, 2 and 3 epochs (`results/check_library_m5_ultra.log`) gave the
held-out error of `OMeans(revival="cost").fit` to seven digits in 11 of 12 cases and within
0.02% in the other (SPACEV at three epochs). The loop rebuilds the closing sums from every row with
e-means' kernels and the library corrects them, so the agreement also checks the library's
closing: on DEEP 1M at one epoch the two sets of 16,384 centroids were equal to 6·10⁻⁷ up to
two pairs of exchanged indices.

Between two runs of the whole study the mass-rule fits of the loop moved by up to 0.2% in
held-out error (DEEP 1M at three epochs), unlike library fits. Differences between rules
are taken on one trajectory and do not depend on that; the level of a column against the
mass rule does, to about 0.1%.

### The search under cost-based revival

Margins of the probed cells against those of a full search, 32,768 rows against the
centroids of a one-epoch fit (`stage_bench.py`, float32):

| Dataset | Rows with the full search's margin | Summed margins | Rows with the full search's label |
|---|---:|---:|---:|
| SPACEV 1M, M4 Max | 98.3% | +0.13% | 99.3% |
| SPACEV 1M, M5 Ultra | 98.6% | +0.27% | 99.5% |
| ImageNet-CLIP, M4 Max | 99.3% | +0.14% | 99.8% |
| ImageNet-CLIP, M5 Ultra | 99.4% | +0.16% | 99.7% |
| FB-SSNPP 1M, M5 Ultra | 88.1% | −2.7% | 92.6% |

The two machines draw the same rows against centroids of their own fits. Where a row's
nearest centroid is among those it met, its margin is at least the full search's; a row
that missed it has the margin between the two best it met, which can be smaller. That is
why the sum is lower on FB-SSNPP, where 7% of these rows miss their nearest centroid.

Share of training rows whose two-level label differs from a full search, in the second
pass of a two-epoch fit (`closing_study.py --misses`, `results/closing_study_schedule.jsonl`
and `closing_study_refile.jsonl`, mean of two seeds). A moved centroid stays filed in its old
cell for up to half a pass there and is reached through its donor's link:

| Dataset | Mass rule | Cost rule | Cost rule, filed again after every check | First pass, either rule |
|---|---:|---:|---:|---:|
| DEEP 1M | 0.57% | 0.66% | 0.49% | 1.1–1.2% |
| SPACEV 1M | 1.07% | 1.24% | 0.97% | 1.8–1.9% |
| FB-SSNPP 1M | 11.35% | 11.96% | 11.22% | 19–20% |
| ImageNet-CLIP | 0.33% | 0.45% | 0.26% | 0.6% |
| GloVe-200 | 1.20% | 2.10% | 0.40% | 0.6% |

Filing the centroids again after every revival check of the later passes, as the first pass
does (`--refile check`, an option of the study loop only), changed the cost rule's held-out
error on these datasets by −0.01% to +0.04% per dataset and budget at 1.5, 2 and 3 epochs.
FB-SSNPP stands out under both rules: a tenth to a fifth of its rows miss their nearest
centroid with the default cells and probes, which is also where the cost rule gains least.

On the mixtures with more centroids than separated modes the same change mattered
(`surplus.py --rules --misses`, `results/surplus_rules_schedule.jsonl`, against the same with
`--refile check`, `results/surplus_rules_refile.jsonl`; two-level search, eight seeds). Change
of the cost rule's own held-out error, with the number of seeds on which it fell, and the
share of the last pass's rows that miss their nearest centroid over the three budgets:

| Modes / centroids | 1.5 epochs | 2 epochs | 3 epochs | Missed, as scheduled | Missed, filed again | Missed, mass rule |
|---|---:|---:|---:|---:|---:|---:|
| 12,000 / 16,384 | −1.42% (8) | −0.98% (8) | −0.05% (4) | 3.0–4.4% | 1.2–2.4% | 0.2–0.3% |
| 3,000 / 4,096 | −1.26% (8) | −0.81% (7) | +0.11% (3) | 3.7–5.0% | 1.8–2.8% | 0.3–0.8% |
| 1,500 / 2,048 | −1.20% (8) | −0.29% (5) | −5.36% (7) | 2.5–4.4% | 1.1–1.9% | 0.1–0.3% |
| 3,000 / 4,096, spread 1 | −0.02% (8) | −0.08% (8) | −0.10% (8) | 15.0–18.2% | 14.7–18.1% | 14.8–18.2% |

Against the mass rule, filed in the same way, that moves the mixture of 16,384 centroids from
+0.7% to −0.7% at 1.5 epochs and from −4.2% to −5.1% at two; the mass rule's own error changes
by 0.13% at most on a seed there. One-epoch fits are unchanged, as the first pass files
the centroids after every check already. The library keeps o-means' cadence: the change is
to the search during training, not to the closing, it was measured after the closing was
settled, and its cost in fit time was not. It is the first thing to try for data of this
kind.

One more gap is inherited from the split links: a centroid that moves takes over its
donor's earlier link and drops its own, so a centroid that had been split from it since
the last build is reached through its cell only until the next one. An independent review
of the first version counted 3 to 5 such centroids among 235 to 523 moves per fit on
synthetic data.

### One probe

`single_probe.py`; `results/single_probe.jsonl`. 60,000 rows of 32 features around 4,096
modes, 1,024 centroids, two epochs, seeds 1 to 3, held-out error of the cost rule against
the mass rule with the same cells and probes (M4 Max):

| Cells (centroids per cell) | 1 probe | 2 probes | 8 probes |
|---|---:|---:|---:|
| 16 (64) | −0.73% | −0.57% | |
| 256 (4) | +0.21% | −0.78% | |
| 512 (2) | +1.01% | −0.90% | −0.45% |

A row that searches one cell can meet a single centroid. It then has no margin, the
centroid's removal cost stays unmeasured and the centroid counts as free to remove: with
512 cells and one probe the cost rule made twice as many moves (699 against 346) and ended
worse than the mass rule with all three seeds. From two probes a row always meets two
centroids. With `n_probe=1` and more than one cell, `OMeans(revival="cost")` therefore
raises an error for `assignment="two_level"` and uses the full search under `auto`; the
script switches that check off. Synthetic mixtures are otherwise a poor benchmark for
o-means, whose cells go uneven on them, and serve here only to show the mechanism.

### More centroids than separated clusters

`surplus.py`; `results/surplus.jsonl` (M5 Ultra). Rows with unit noise around Gaussian modes
whose centres have standard deviation "spread" per feature, held-out error of
`OMeans(revival="cost")` against the mass rule on 20,000 further rows, mean of eight seeds,
with the number of seeds on which the cost rule was better and the range over the seeds.
`OMeans` under `assignment="auto"` searches every centroid on the mixtures of up to 4,096
centroids, which therefore also run with a two-level search set by hand (64, 32 or 16 cells
and 8 or 4 probes); the mixture of 16,384 centroids is the one on which `auto` selects the
two-level search, with its default 128 cells and 16 probes.

| Modes | Centroids | Rows × features | Spread | Search | 1 epoch | 1.5 epochs | 2 epochs | 3 epochs |
|---:|---:|---|---:|---|---:|---:|---:|---:|
| 12,000 | 16,384 | 800,000 × 32 | 3 | full | −3.6% (8; −5.4 to −1.8) | −3.0% (8; −4.7 to −2.3) | −8.6% (8; −10.7 to −7.7) | −6.0% (8; −7.5 to −5.2) |
| 12,000 | 16,384 | 800,000 × 32 | 3 | two-level (`auto`) | −1.4% (8; −3.8 to −0.5) | +0.7% (1; −0.4 to +1.4) | −4.2% (8; −5.7 to −3.7) | −1.8% (8; −2.5 to −1.1) |
| 3,000 | 4,096 | 200,000 × 32 | 3 | full (`auto`) | −6.8% (8; −8.4 to −4.1) | −5.5% (8; −8.0 to −3.0) | −10.6% (8; −12.9 to −8.9) | −6.7% (8; −8.0 to −5.6) |
| 3,000 | 4,096 | 200,000 × 32 | 3 | two-level | −4.0% (8; −6.3 to −1.1) | −1.2% (6; −2.3 to +1.0) | −4.7% (8; −8.0 to −3.5) | −1.5% (7; −3.6 to +0.4) |
| 1,500 | 2,048 | 100,000 × 32 | 3 | full (`auto`) | −9.5% (8; −13.5 to −6.4) | −6.6% (8; −11.3 to −4.3) | −11.3% (8; −12.9 to −9.6) | −9.1% (8; −12.3 to −3.8) |
| 1,500 | 2,048 | 100,000 × 32 | 3 | two-level | −5.1% (8; −7.8 to −0.5) | −2.3% (6; −7.3 to +1.6) | −7.5% (8; −9.4 to −6.1) | +1.1% (3; −6.0 to +9.6) |
| 300 | 410 | 40,000 × 16 | 3 | full (`auto`) | −4.6% (7; −13.1 to +1.7) | −2.9% (5; −10.2 to +3.5) | +4.5% (2; −5.8 to +25.6) | +3.0% (7; −6.1 to +46.2) |
| 300 | 410 | 40,000 × 16 | 3 | two-level | −3.8% (6; −10.1 to +2.8) | −2.0% (6; −7.1 to +4.3) | −1.8% (6; −5.3 to +1.2) | +2.9% (4; −6.3 to +12.7) |
| 200 | 273 | 30,000 × 24 | 3 | full (`auto`) | −9.5% (8; −16.2 to −3.5) | −9.7% (8; −14.3 to −1.3) | −9.7% (8; −13.3 to −3.4) | +10.9% (4; −11.3 to +51.2) |
| 200 | 273 | 30,000 × 24 | 3 | two-level | −9.1% (8; −13.7 to −3.7) | −3.1% (6; −8.3 to +2.7) | −4.8% (7; −9.4 to +5.6) | +13.2% (3; −2.4 to +58.4) |
| 150 | 205 | 20,000 × 16 | 3 | full (`auto`) | −6.4% (6; −15.1 to +1.1) | −5.3% (6; −13.4 to +3.4) | −0.7% (6; −8.5 to +15.9) | −4.5% (8; −7.9 to −0.2) |
| 150 | 205 | 20,000 × 16 | 3 | two-level | −2.2% (6; −8.6 to +8.5) | −2.8% (6; −7.2 to +5.8) | −2.6% (5; −8.2 to +2.8) | −1.5% (6; −5.3 to +4.9) |
| 3,000 | 4,096 | 200,000 × 32 | 1 | full (`auto`) | −1.2% (8; −1.7 to −0.7) | −1.2% (8; −1.6 to −0.8) | −0.6% (8; −0.7 to −0.4) | −0.3% (8; −0.4 to −0.1) |
| 3,000 | 4,096 | 200,000 × 32 | 1 | two-level | −1.3% (8; −1.6 to −0.9) | −1.1% (8; −1.3 to −0.9) | −0.8% (8; −1.0 to −0.6) | −0.9% (8; −1.1 to −0.7) |
| 8,192 | 4,096 | 200,000 × 32 | 3 | full (`auto`) | −3.3% (8; −3.8 to −2.3) | −3.0% (8; −3.6 to −2.5) | −2.6% (8; −3.1 to −2.1) | −2.0% (8; −2.9 to −1.0) |
| 8,192 | 4,096 | 200,000 × 32 | 3 | two-level | −2.8% (8; −3.7 to −2.1) | −2.6% (8; −3.1 to −2.0) | −2.2% (8; −2.5 to −1.6) | −1.5% (8; −1.7 to −1.0) |

With the first closing and three seeds, the mixture of 3,000 modes and 4,096 centroids ended
1.6% above the mass rule at one epoch and 2.2% above at three under the two-level search
(`results/first_closing/surplus_centroids.jsonl`, from the script of that version).
That was read as a loss of the rule itself, in `EMeans` as well. Most of it was the closing:
on the larger mixtures the cost rule now ends below the mass rule with every seed under the
full search, by 3–11%, and e-means' own numbers moved the same way when its closing was
replaced (see its experiment).

Three things remain.

- **Small mixtures stay erratic.** With 205 to 410 centroids the mean change runs from −9.7%
  to +13.2% and single seeds reach +58%. One more assignment of every closing row (`again`
  in the study) does not remove that, so it belongs to the trajectory: both centroids of a
  pair are cheap to remove and can move at the same check, which leaves their cluster
  without a centroid, and a check on the last step of training has no batch after it to
  recover in. The e-means guide documents this as a limit of the reference's rule; the mass
  rule leaves such pairs alone.
- **The two-level search gains less than the full search here**, by 2–6 points on the
  mixtures of 4,096 and 16,384 centroids, and at 1.5 epochs it is about level with the mass
  rule. A fit makes about 1.6 times as many moves as it has centroids (26,500 at 16,384
  centroids in one epoch), and after the first pass a moved centroid waits up to half a pass
  to be filed
  in its own cell. Filing the centroids again after every check of the later passes lowered
  the cost rule's error by 0.3–1.4% at 1.5 and two epochs and by up to 5.4% at three (see
  [the search](#the-search-under-cost-based-revival)); that is not implemented.
- **The running positions are poor where most centroids move.** The EMA centroids ended
  3–12% above the mass rule's closing mean on the mixtures of 2,048 to 16,384 centroids at
  one epoch, where the closing means end 1–10% below it. `OMeans` returns the closing means.

### Tests on three GPUs

On the M4 Max the full suite passes (6,316 passed, 9 skipped), with the clustering tests
(`tests/unit/test_o_means*.py`, `tests/unit/test_e_means*.py`: 597 passed), of which 174 are
`tests/unit/test_o_means_cost_revival.py`. The clustering tests pass on the M5 Ultra (593
passed; the four M4 Max streaming tests skip). On a Mac Studio M1 Ultra with MLX 0.31.1 the new
file gives 114 passed, 51 skipped and 9 failed. That release cannot build the tiled scan, so the
tests of it skip and the fits run the scalar scan. The nine failures are BF16 cases, which stop
at a compile option of e-means' BF16 kernels that the release does not have, as 29 BF16 tests of
`test_o_means.py` and `test_e_means_cost_revival.py` do there at the parent commit.

The mass rule is untouched: 36 `OMeans` fits (two-level and full search, float32 and BF16, one to
three epochs) and 6 `EMeans` fits on rows of small integers, whose float32 sums are exact, are
bitwise the same as at the parent commit. Cost-rule fits cannot be compared that way. They do not
repeat bitwise at one commit either, because the removal statistics are sums of products under
float32 atomics; `EMeans` differs from the parent commit by a hook that names the closing in
`recipe_`.

An independent review of the first version wrote its own float64 oracles and fuzzed the kernels
of the search (about 2,100 trials with exact and real-valued operands, cells of 0 to 513
centroids, 1 to 128 probes, self-links, cycles and links into probed cells) and replayed
`train_device` call by call on 42 configurations. It found no defect in those kernels or in the
wiring of the statistics, which are unchanged here, and it found the one-probe hazard, a
statement about the margin that was wrong for rows that miss their nearest centroid, that a tie
through a split link is zero only to rounding, the link a moving centroid drops, and, on one run
of one mixture, the regime in which the first closing failed.

A second independent review read this version. It compared 1,242 fits with its own per-row
float64 oracle of the closing (stale rows, twins, final and captured labels, closing means),
over both searches, both precisions, budgets from half an epoch to three, a fit that `auto`
returns to the full search, a check on the last step, centroids that move twice and donors
that move later, with the library's plans and with random ones. It found no defect in the
closing rule or its wiring, and that dense fits from two epochs agree with
`EMeans(recipe="faiss")` in moves and in held-out error to eight digits. It found the two
defects of the first kernel described under
[How exact the corrected sums are](#how-exact-the-corrected-sums-are), both fixed since;
a test that asserted on its oracle alone, one that passed with the sorting out skipped and
an assertion that was always true, all replaced or complemented since; that BF16 fits below
two epochs had no oracle, which they have now; and seven
statements of this file and the guide that the result files did not support, corrected
since. Of 34 mutations of the sources it tried, the tests then caught 30, and two of the
four survivors were equivalent to the original.
