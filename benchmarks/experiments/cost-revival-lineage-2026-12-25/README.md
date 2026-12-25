# Closing rows follow every later split, 2026-12-25

Scripts and raw results behind a change to the closing of cost-based revival in
[`EMeans`](../../../docs/e-means.md#cost-based-revival) and
[`OMeans`](../../../docs/o-means.md#cost-based-revival). It continues the two experiments of
2026-11-24 ([e-means](../emeans-cost-revival-2026-11-24/README.md),
[o-means](../omeans-cost-revival-2026-11-24/README.md)), whose scripts it uses and whose
mass-rule records it compares against. Measured on a MacBook Pro M4 Max (40-core GPU, 128 GB)
and a Mac Studio M5 Ultra with MLX 0.32.4, Python 3.14 and faiss 1.16.0 (scoring only).

## What changed

With `revival="cost"` centroids keep moving to the end of training, so the rows behind a
closing mean were partly assigned to centroids that moved later, and they are sorted out when
training ends. A row whose centroid was moved onto a donor afterwards is assigned again to the
final centroids; that is unchanged. The rule for a row whose centroid was split afterwards is
new:

- **Before** (releases 0.1.8 to 0.1.12): the row went to the nearer of its centroid and the
  one that took the other half at the first later split. Where that other half had moved
  again, the row stayed, whatever splits came later.
- **Now**: the row follows the splits in turn. At the first one it goes to the nearer of its
  centroid and the one that took the other half, and from there it follows the later splits
  of the centroid it went to. A split whose other half has moved again is passed over.

Both use the centroids' final positions. The first rule is also that of the reference's NumPy
class (`_close_split_centroids` in `contrib/e_means/e_means.py` of facebookresearch/faiss,
read on 2026-12-25), so the second departs from it.

The closing log keeps every revival check of the closing rows as one int32 per centroid on
the GPU, as before, and now reads them back when training ends, next to the mask of stale
rows it read already. On the host they become a table of each centroid's splits in time
order, without the splits whose other half moved again. The kernels `lineage_route`
(e-means, on gathered batches) and `reroute_stats` (o-means, rows read in place) walk it;
they share the Metal source of the walk. The backward sweep that gave every row its first
later split is gone, and with it the kernel `twin_route`.

## Data and seeds

The cached datasets of the [e-means benchmarks](../../e_means/README.md) and the mixtures of
`surplus.py` in the two earlier folders. Quality numbers on the embedding datasets are
held-out mean squared error on the test split, scored by `benchmarks.e_means.run.mse`,
against the mass rule with the same seed, initial centroids and epoch budget. There are
16,384 centroids unless stated, and seeds 10, 11 and 12 (10 and 11 in the closing studies).
The M5 Ultra reads `.npy` copies of the datasets.

The mass-rule records are those of the earlier experiments. The mass rule's code is
unchanged: 36 `OMeans` and 18 `EMeans` fits on rows of small integers, whose float32 sums
are exact, are bitwise what they are at the parent commit. The cost-rule records in
`results/` are new. Where a table says "first later split alone", the numbers are the
cost-rule records of the earlier folders.

## Scripts

| Script | What it does |
|---|---|
| `summarize.py` | Prints the tables of this file from `results/` and from the records of the two earlier folders. |
| `../omeans-cost-revival-2026-11-24/closing_study.py` | Scores every closing rule on one o-means trajectory. New: `lineage` (every later split, with the library's kernel), a walk on the host from the recorded checks that is compared with the kernel's row by row, and `lineage/all`, which takes the nearest centroid down every branch of the splits with a kernel of the script. `--time-walks` times the two walks. `--check-library` compares the loop with `OMeans.fit`. |
| `../omeans-cost-revival-2026-11-24/surplus.py` | The same on the mixtures (`--rules`), and library fits of `OMeans` with both revival rules. |
| `../omeans-cost-revival-2026-11-24/fits.py`, `../emeans-cost-revival-2026-11-24/assess.py proto` | Library fits of `OMeans` and `EMeans` (`--modes libcost`). |
| `../emeans-cost-revival-2026-11-24/closing_study.py` | The e-means prototype loop; its new rule `lineage` follows every later split on the host. |
| `../emeans-cost-revival-2026-11-24/surplus.py` | `EMeans` on the mixtures, and with `--rules` the prototype's closing rules. |
| `fit_time.py`, `closing_profile.py` of both earlier folders | Whole fits of both revival rules in turn, and the parts of the closing with a synchronizing copy of it. |
| `../omeans-cost-revival-2026-11-24/exactness.py` | Closing means against the float64 means of their rows. |
| `closing_memory.py` | Peak GPU memory of an `OMeans` fit with the cost rule over one with the mass rule, per closing row. |
| `repeat.py` | Fits one configuration several times and prints the distinct held-out errors. |

Timings compare the sources before and after the change in alternating runs: the parent
commit's `src` and `benchmarks` were exported with `git archive` and run with the same
commands.

## Results

### Closing rules on one trajectory, o-means

`closing_study.py`; `results/omeans_closing_study.jsonl` (M4 Max). Five datasets, seeds 10
and 11, float32, the two-level search (forced, so GloVe-200 with seed 10 compares 99% of the
centroids). Held-out error of the cost rule under each closing rule against the mass rule
with its own closing mean (`halve` below two epochs, `plain` from two epochs up), mean over
the datasets, at 1, 1.5, 2 and 3 epochs. The rule names are those of the script.

| Closing rule | 1 | 1.5 | 2 | 3 |
|---|---:|---:|---:|---:|
| `plain`: Nothing done at a move | −0.08% | −0.18% | −0.29% | −0.40% |
| `ema`: EMA centroids, no closing mean | −0.45% | −0.40% | −0.32% | −0.42% |
| `shift`: Displaced halves at each move (first version below two epochs) | −0.61% | −0.50% | −0.34% | −0.41% |
| `first`: EMA position for the centroids of a move (first version from two epochs) | −0.46% | −0.40% | −0.34% | −0.41% |
| `search`: Stale rows assigned again; nothing else | −0.28% | −0.32% | −0.31% | −0.40% |
| `reroute/refiled`: The same, and the first later split (the closing until now) | −0.61% | −0.47% | −0.34% | −0.41% |
| `lineage/refiled`: The same, and every later split in turn (implemented) | −0.71% | −0.50% | −0.35% | −0.41% |
| `lineage/all/refiled`: The same, the nearest centroid down every branch | −0.74% | −0.49% | −0.35% | −0.41% |
| `again`: Every closing row assigned again (one more pass) | −0.96% | −0.52% | −0.42% | −0.43% |
| `lineage`: Every later split in turn, stale rows by a full search | −0.71% | −0.50% | −0.35% | −0.41% |
| `lineage/2level`: The same through the cells as training left them | −0.71% | −0.50% | −0.35% | −0.41% |
| `lineage/uniform`: Every later split in turn, every closing row counting alike | −0.68% | −0.38% |  |  |

Below two epochs, by dataset. "First split" is the share of closing rows with a first later
split whose other half stayed; "leave" is the share that end at another centroid than the
one they were assigned to or found by the search; "rounds" is the longest chain of splits a
row followed.

| Dataset, epochs | `reroute/refiled` | `lineage/refiled` | `lineage/all/refiled` | `again` | Stale | First split | Leave, first | Leave, every | Splits followed / moves | Rounds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DEEP 1M, 1 | −0.78% | −0.80% | −0.81% | −0.99% | 2.4% | 24.6% | 12.9% | 14.0% | 9,661 / 10,549 | 4 |
| SPACEV 1M, 1 | −0.88% | −0.95% | −0.97% | −1.27% | 3.5% | 32.2% | 17.3% | 19.5% | 11,330 / 13,101 | 4 |
| FB-SSNPP 1M, 1 | +0.04% | −0.10% | −0.11% | −0.23% | 3.3% | 69.6% | 41.0% | 52.7% | 14,331 / 21,945 | 6 |
| ImageNet-CLIP, 1 | −0.88% | −0.93% | −0.95% | −1.14% | 2.7% | 28.7% | 15.4% | 17.1% | 10,792 / 12,274 | 4 |
| GloVe-200, 1 | −0.55% | −0.76% | −0.88% | −1.18% | 1.6% | 62.8% | 41.8% | 50.1% | 15,036 / 25,645 | 7 |
| DEEP 1M, 1.5 | −0.53% | −0.53% | −0.53% | −0.54% | 2.3% | 17.3% | 9.0% | 9.8% | 9,944 / 11,180 | 4 |
| SPACEV 1M, 1.5 | −0.71% | −0.72% | −0.73% | −0.83% | 3.6% | 23.1% | 12.2% | 13.9% | 11,642 / 14,068 | 4–5 |
| FB-SSNPP 1M, 1.5 | +0.02% | −0.02% | −0.01% | +0.06% | 3.3% | 49.9% | 27.3% | 35.8% | 14,942 / 24,151 | 7–8 |
| ImageNet-CLIP, 1.5 | −0.73% | −0.72% | −0.72% | −0.75% | 2.7% | 20.2% | 10.8% | 12.0% | 11,048 / 12,998 | 4 |
| GloVe-200, 1.5 | −0.41% | −0.48% | −0.48% | −0.54% | 3.4% | 43.6% | 27.1% | 33.8% | 15,434 / 28,048 | 8 |

- Following every later split was lower than the first split alone in all 10 one-epoch fits
  and in 8 of 10 at 1.5 epochs: by 0.02% on DEEP, 0.06–0.07% on SPACEV and ImageNet-CLIP,
  0.14% on FB-SSNPP and 0.21% on GloVe-200 at one epoch, 0.02% on average at 1.5. From two
  epochs up the two rules are within 0.01% of each other on every dataset.
- FB-SSNPP and GloVe-200 are where a fit makes more moves than it has centroids (21,900
  and 25,600 at one epoch against 16,384). A centroid is split several times there, 63–70%
  of the closing rows have a later split to go by, and rows follow chains of up to 6–8
  splits. With the first split alone FB-SSNPP gained nothing at one epoch.
- `lineage/all/refiled` takes the nearest of all the centroids a row's splits lead to, down
  every branch, where the implemented rule follows the half the row took. It was lower in
  all 10 one-epoch fits, by 0.01–0.02% on four datasets and 0.12% on GloVe-200, and in 4 of
  10 at 1.5 epochs, where the two are level (0.002% apart on average). It compares a
  closing row with 0.4–0.7 centroids on average on DEEP, SPACEV and ImageNet-CLIP and with
  six on FB-SSNPP and GloVe-200. It is not implemented: the step from one branch to every
  branch is a third of the step from the first split to every split at one epoch and
  nothing elsewhere, the small mixtures do not favour it (below), and its walk takes longer
  where rows have many splits to follow (`--time-walks`, M5 Ultra,
  `results/omeans_walk_times_m5_ultra.jsonl`: 4.7 ms against 2.0 ms for the closing rows of a
  one-epoch fit on FB-SSNPP, 3.7 against 1.8 on GloVe-200, 0.25 against 0.11 on DEEP).
- The walk on the host and the kernel's ended at different centroids for 10 of 46.6 million
  closing rows (3 at most in a fit): the host forms the distances with other operations,
  and float32 sums a rounding apart can order two centroids differently.
- For the stale rows the three searches (`lineage`, `lineage/2level`, `lineage/refiled`)
  gave the same error to 0.01%. Counting every closing row alike (`lineage/uniform`) was
  0.03% worse at one epoch and 0.11% worse at 1.5.

The same rules on the mixtures of `surplus.py` (`--rules`; `results/omeans_surplus_rules.jsonl`,
M5 Ultra, eight seeds). The full search, or a two-level search with the cells and probes of
the [library fits below](#more-centroids-than-separated-clusters); the rules that sort rows
out use that search for the stale rows, with the cells filed again under the two-level one.

| Modes / centroids | Search | Epochs | `shift` | `first` | First later split | Every later split | Every branch | `again` | Seeds better than first split | Stale | Leave, first | Leave, every |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,000 / 4,096 | full | 1 | +3.3% | +7.6% | −6.75% | **−7.24%** | −7.27% | −7.83% | 8 of 8 | 23.2% | 7.5% | 9.5% |
| 3,000 / 4,096 | full | 1.5 | +4.5% | +9.1% | −5.48% | **−6.22%** | −6.33% | −6.82% | 8 of 8 | 27.2% | 8.9% | 11.1% |
| 3,000 / 4,096 | full | 2 | −6.9% | −6.2% | −10.67% | **−10.92%** | −10.97% | −11.19% | 8 of 8 | 7.1% | 6.4% | 7.1% |
| 3,000 / 4,096 | full | 3 | −1.2% | +1.1% | −6.76% | **−6.88%** | −6.90% | −7.48% | 7 of 8 | 4.9% | 6.7% | 6.9% |
| 3,000 / 4,096 | two-level | 1 | +4.6% | +8.8% | −4.12% | **−4.66%** | −4.78% | −5.85% | 8 of 8 | 22.4% | 8.0% | 9.9% |
| 3,000 / 4,096 | two-level | 1.5 | +10.4% | +14.6% | −1.16% | **−1.86%** | −1.93% | −3.91% | 8 of 8 | 24.9% | 9.2% | 11.3% |
| 3,000 / 4,096 | two-level | 2 | +2.4% | +3.3% | −4.78% | **−5.04%** | −5.11% | −6.38% | 8 of 8 | 8.8% | 7.0% | 8.5% |
| 3,000 / 4,096 | two-level | 3 | +4.9% | +7.0% | −1.55% | **−1.81%** | −1.84% | −3.17% | 8 of 8 | 4.4% | 6.1% | 6.4% |
| 1,500 / 2,048 | full | 1 | −1.4% | +2.7% | −9.48% | **−9.93%** | −10.01% | −10.39% | 8 of 8 | 22.2% | 7.5% | 9.5% |
| 1,500 / 2,048 | full | 1.5 | +2.1% | +7.0% | −6.62% | **−7.40%** | −7.56% | −7.86% | 8 of 8 | 26.5% | 8.8% | 11.1% |
| 1,500 / 2,048 | full | 2 | −7.3% | −6.4% | −11.30% | **−11.53%** | −11.57% | −11.76% | 8 of 8 | 7.0% | 6.4% | 7.2% |
| 1,500 / 2,048 | full | 3 | −3.0% | −2.4% | −9.08% | **−9.45%** | −9.57% | −9.84% | 8 of 8 | 9.7% | 6.6% | 7.6% |
| 1,500 / 2,048 | two-level | 1 | +3.7% | +8.0% | −5.10% | **−5.69%** | −5.84% | −6.64% | 8 of 8 | 23.1% | 7.8% | 9.8% |
| 1,500 / 2,048 | two-level | 1.5 | +10.0% | +14.6% | −2.28% | **−2.96%** | −3.10% | −4.25% | 8 of 8 | 26.0% | 9.1% | 11.1% |
| 1,500 / 2,048 | two-level | 2 | −1.4% | −0.4% | −7.47% | **−7.84%** | −7.90% | −8.55% | 8 of 8 | 8.2% | 6.8% | 8.0% |
| 1,500 / 2,048 | two-level | 3 | +22.6% | +23.4% | +1.46% | **+0.94%** | +0.91% | −0.60% | 8 of 8 | 14.1% | 9.3% | 10.8% |
| 300 / 410 | full | 1 | +1.4% | +3.1% | −4.63% | **−5.26%** | −5.47% | −5.98% | 8 of 8 | 23.7% | 10.9% | 12.8% |
| 300 / 410 | full | 1.5 | +7.0% | +7.7% | −2.86% | **−3.44%** | −3.57% | −4.06% | 8 of 8 | 30.1% | 7.7% | 9.9% |
| 300 / 410 | full | 2 | +23.6% | +25.4% | +4.49% | **+4.02%** | +3.94% | +2.90% | 6 of 8 | 15.7% | 14.1% | 15.0% |
| 300 / 410 | full | 3 | +19.4% | +20.2% | +2.99% | **+2.71%** | +2.90% | +2.52% | 6 of 8 | 12.5% | 11.3% | 11.9% |
| 300 / 410 | two-level | 1 | +1.2% | +2.5% | −3.84% | **−4.22%** | −4.32% | −5.30% | 8 of 8 | 22.2% | 9.5% | 11.3% |
| 300 / 410 | two-level | 1.5 | +4.8% | +5.4% | −2.00% | **−2.40%** | −2.34% | −3.04% | 8 of 8 | 28.7% | 7.8% | 9.7% |
| 300 / 410 | two-level | 2 | +4.8% | +5.3% | −1.83% | **−2.07%** | −2.19% | −3.16% | 8 of 8 | 12.0% | 10.4% | 11.4% |
| 300 / 410 | two-level | 3 | +15.7% | +16.1% | +2.87% | **+2.63%** | +2.47% | +1.70% | 6 of 8 | 12.3% | 10.3% | 11.4% |
| 200 / 273 | full | 1 | −5.7% | −4.6% | −9.45% | **−9.90%** | −9.93% | −10.33% | 8 of 8 | 24.1% | 7.1% | 8.7% |
| 200 / 273 | full | 1.5 | −3.4% | −2.4% | −9.67% | **−10.12%** | −10.27% | −10.72% | 8 of 8 | 29.4% | 7.6% | 9.7% |
| 200 / 273 | full | 2 | −1.1% | −0.8% | −9.71% | **−10.43%** | −10.45% | −10.71% | 7 of 8 | 15.5% | 8.2% | 9.9% |
| 200 / 273 | full | 3 | +55.9% | +57.7% | +10.88% | **+10.86%** | +11.10% | +9.91% | 5 of 8 | 15.7% | 15.1% | 15.9% |
| 200 / 273 | two-level | 1 | −5.6% | −4.3% | −9.06% | **−9.59%** | −9.63% | −10.36% | 8 of 8 | 24.0% | 6.3% | 7.8% |
| 200 / 273 | two-level | 1.5 | +8.3% | +9.2% | −3.08% | **−3.92%** | −3.88% | −5.14% | 7 of 8 | 28.9% | 7.8% | 10.0% |
| 200 / 273 | two-level | 2 | +2.8% | +3.2% | −4.77% | **−5.29%** | −5.25% | −5.76% | 8 of 8 | 14.2% | 7.9% | 9.6% |
| 200 / 273 | two-level | 3 | +51.3% | +52.8% | +13.16% | **+12.85%** | +13.44% | +11.15% | 5 of 8 | 13.3% | 12.5% | 13.3% |
| 150 / 205 | full | 1 | +1.1% | +3.0% | −6.43% | **−6.82%** | −6.77% | −7.19% | 7 of 8 | 23.9% | 9.6% | 11.7% |
| 150 / 205 | full | 1.5 | +1.1% | +2.1% | −5.32% | **−5.62%** | −5.74% | −6.31% | 7 of 8 | 29.1% | 7.9% | 9.8% |
| 150 / 205 | full | 2 | +19.2% | +20.7% | −0.70% | **−1.13%** | −0.96% | −2.07% | 5 of 8 | 16.0% | 14.2% | 15.4% |
| 150 / 205 | full | 3 | +5.6% | +6.5% | −4.48% | **−4.76%** | −4.65% | −5.18% | 7 of 8 | 9.2% | 8.2% | 8.9% |
| 150 / 205 | two-level | 1 | +6.1% | +7.9% | −2.21% | **−3.05%** | −3.01% | −4.01% | 8 of 8 | 23.8% | 9.5% | 11.6% |
| 150 / 205 | two-level | 1.5 | +3.8% | +4.3% | −2.78% | **−3.40%** | −3.65% | −4.64% | 8 of 8 | 28.1% | 7.7% | 9.7% |
| 150 / 205 | two-level | 2 | +7.9% | +8.7% | −2.61% | **−3.03%** | −2.93% | −3.71% | 6 of 8 | 13.0% | 10.7% | 12.3% |
| 150 / 205 | two-level | 3 | +7.1% | +7.6% | −1.53% | **−1.84%** | −2.09% | −2.61% | 7 of 8 | 10.2% | 9.0% | 10.0% |
| 3,000 / 4,096, spread 1 | full | 1 | −1.0% | −0.7% | −1.22% | **−1.26%** | −1.27% | −2.28% | 8 of 8 | 3.9% | 9.4% | 10.2% |
| 3,000 / 4,096, spread 1 | full | 1.5 | −1.0% | −1.0% | −1.15% | **−1.16%** | −1.16% | −1.84% | 8 of 8 | 4.4% | 8.8% | 9.3% |
| 3,000 / 4,096, spread 1 | full | 2 | −0.6% | −0.6% | −0.64% | **−0.64%** | −0.64% | −0.84% | 7 of 8 | 1.5% | 2.4% | 2.4% |
| 3,000 / 4,096, spread 1 | full | 3 | −0.3% | −0.3% | −0.27% | **−0.27%** | −0.27% | −0.32% | 3 of 8 | 0.2% | 0.3% | 0.3% |
| 3,000 / 4,096, spread 1 | two-level | 1 | −1.0% | −0.8% | −1.26% | **−1.31%** | −1.32% | −3.51% | 8 of 8 | 2.7% | 9.3% | 10.1% |
| 3,000 / 4,096, spread 1 | two-level | 1.5 | −0.9% | −0.9% | −1.04% | **−1.06%** | −1.06% | −3.03% | 8 of 8 | 2.3% | 8.0% | 8.3% |
| 3,000 / 4,096, spread 1 | two-level | 2 | −0.9% | −0.8% | −0.89% | **−0.89%** | −0.89% | −2.26% | 4 of 8 | 0.3% | 0.7% | 0.7% |
| 3,000 / 4,096, spread 1 | two-level | 3 | −0.9% | −0.9% | −0.89% | **−0.89%** | −0.89% | −1.95% | 3 of 8 | 0.2% | 0.4% | 0.4% |
| 8,192 / 4,096 | full | 1 | −3.1% | −3.1% | −3.33% | **−3.35%** | −3.36% | −4.04% | 8 of 8 | 1.3% | 4.4% | 4.5% |
| 8,192 / 4,096 | full | 1.5 | −2.9% | −3.0% | −2.98% | **−2.98%** | −2.98% | −3.49% | 7 of 8 | 1.0% | 3.6% | 3.7% |
| 8,192 / 4,096 | full | 2 | −2.6% | −2.6% | −2.61% | **−2.61%** | −2.61% | −2.75% | 5 of 8 | 0.0% | 0.1% | 0.1% |
| 8,192 / 4,096 | full | 3 | −2.0% | −2.0% | −2.01% | **−2.01%** | −2.01% | −2.06% | 5 of 8 | 0.0% | 0.0% | 0.0% |
| 8,192 / 4,096 | two-level | 1 | −2.6% | −2.7% | −2.84% | **−2.86%** | −2.88% | −4.81% | 8 of 8 | 1.5% | 4.7% | 4.8% |
| 8,192 / 4,096 | two-level | 1.5 | −2.5% | −2.7% | −2.59% | **−2.60%** | −2.60% | −4.24% | 7 of 8 | 1.0% | 3.7% | 3.7% |
| 8,192 / 4,096 | two-level | 2 | −2.1% | −2.1% | −2.15% | **−2.15%** | −2.15% | −3.26% | 5 of 8 | 0.0% | 0.1% | 0.1% |
| 8,192 / 4,096 | two-level | 3 | −1.5% | −1.5% | −1.51% | **−1.51%** | −1.51% | −2.46% | 3 of 8 | 0.0% | 0.0% | 0.0% |
| 12,000 / 16,384 | full | 1 | +7.2% | +11.6% | −3.59% | **−4.13%** | −4.28% | −4.92% | 8 of 8 | 23.9% | 8.8% | 10.6% |
| 12,000 / 16,384 | full | 1.5 | +6.1% | +10.5% | −3.02% | **−3.70%** | −3.78% | −4.44% | 8 of 8 | 26.1% | 9.9% | 12.0% |
| 12,000 / 16,384 | full | 2 | −5.2% | −4.6% | −8.60% | **−8.79%** | −8.82% | −9.08% | 8 of 8 | 6.4% | 5.9% | 6.6% |
| 12,000 / 16,384 | full | 3 | −2.0% | +0.2% | −6.00% | **−6.13%** | −6.14% | −6.67% | 8 of 8 | 4.4% | 6.1% | 6.3% |
| 12,000 / 16,384 | two-level | 1 | +7.8% | +12.1% | −1.43% | **−2.07%** | −2.12% | −3.11% | 8 of 8 | 23.1% | 9.4% | 11.2% |
| 12,000 / 16,384 | two-level | 1.5 | +11.6% | +15.6% | +0.66% | **+0.08%** | +0.03% | −1.88% | 8 of 8 | 24.6% | 10.1% | 12.0% |
| 12,000 / 16,384 | two-level | 2 | +2.3% | +3.1% | −4.22% | **−4.45%** | −4.49% | −5.53% | 8 of 8 | 7.7% | 6.7% | 8.0% |
| 12,000 / 16,384 | two-level | 3 | +4.1% | +5.9% | −1.72% | **−1.94%** | −1.96% | −3.25% | 8 of 8 | 4.3% | 6.0% | 6.3% |

- With more centroids than separated modes, following every later split was better than the
  first split alone in all 48 combinations of mixture, search and budget: by 0.13–0.78
  points on the mixtures of 2,048 to 16,384 centroids and by 0.02–0.85 on those of 205 to
  410, 0.44 on average in both groups, and with 8 of 8 seeds in 34 of the 48. Between 6%
  and 16% of the closing rows end at another centroid there. On the mixture of 16,384 centroids under
  the two-level search at 1.5 epochs, the one case in which the cost rule ended above the
  mass rule on the larger mixtures, +0.66% became +0.08%.
- With overlapping modes, or more modes than centroids, few rows are involved and the rules
  differ by 0.04 points at most.
- Every branch against one branch: 0.01–0.16 points lower on the larger mixtures (0.07 on
  average), and between 0.25 lower and 0.59 higher on the small ones (0.00 on average).
- The host's walk and the kernel's differed on 2 of 114 million closing rows.

### `OMeans(revival="cost")`

`fits.py --modes libcost`; `results/omeans_library_grid_cost.jsonl` (M4 Max), float32, mean
of three seeds. "Needs" is the smallest epoch budget at which the mass rule reaches the same
error, interpolated between its results at 1, 1.5, 2, 2.5, 3 and 4 epochs.

| Dataset | 1 epoch | Needs | 1.5 epochs | Needs | 2 epochs | Needs | 3 epochs | Needs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DEEP 1M | −0.66% | 1.61 | −0.48% | 2.65 | −0.22% | 2.98 | −0.30% | >4 |
| SPACEV 1M | −0.96% | 1.52 | −0.73% | 2.38 | −0.61% | 3.47 | −0.55% | >4 |
| FB-SSNPP 1M | −0.09% | 1.11 | −0.00% | 3.22 | −0.18% | 1.48 | −0.25% | >4 |
| ImageNet-CLIP | −0.94% | 1.81 | −0.69% | 3.16 | −0.53% | >4 | −0.54% | >4 |
| GloVe-200 | −0.75% | 1.31 | −0.46% | 2.72 | −0.39% | 2.65 | −0.39% | >4 |
| Mean | −0.68% |  | −0.47% |  | −0.39% |  | −0.41% |  |

58 of the 60 seed-level comparisons favour the cost rule (55 before). The two exceptions
are FB-SSNPP at 1.5 epochs with seeds 11 and 12, by 0.005% and 0.025%. Against the closing
that followed the first later split alone:

| Dataset | 1 | 1.5 | 2 | 3 |
|---|---:|---:|---:|---:|
| DEEP 1M | −0.64% → −0.66% | −0.48% → −0.48% | −0.22% → −0.22% | −0.30% → −0.30% |
| SPACEV 1M | −0.88% → −0.96% | −0.72% → −0.73% | −0.61% → −0.61% | −0.55% → −0.55% |
| FB-SSNPP 1M | +0.05% → −0.09% | +0.03% → −0.00% | −0.18% → −0.18% | −0.25% → −0.25% |
| ImageNet-CLIP | −0.88% → −0.94% | −0.69% → −0.69% | −0.53% → −0.53% | −0.54% → −0.54% |
| GloVe-200 | −0.54% → −0.75% | −0.39% → −0.46% | −0.39% → −0.39% | −0.39% → −0.39% |
| Mean | −0.58% → −0.68% | −0.45% → −0.47% | −0.38% → −0.39% | −0.41% → −0.41% |

All 15 one-epoch fits are lower than before, by 0.01–0.23% (0.10% on average), and each made
as many moves as its earlier record. The average is the difference of the two rules on one
trajectory (0.10%, above). At 1.5 epochs 13 of 15 are lower (0.02% on average). From two
epochs up the 20 of 30 fits that made as many moves as before changed by 0.007% at most; the
other 10 moved by up to 0.02% in either direction (see [Repeatability](#repeatability)).

BF16 operands (`results/omeans_library_bf16_cost.jsonl`); 17 of 18 seed-level comparisons
favour the cost rule (the exception is +0.01%), and all 9 one-epoch fits are lower than
before:

| Dataset | 1 | 2 |
|---|---:|---:|
| DEEP 1M | −0.66% → −0.70% | −0.31% → −0.31% |
| SPACEV 1M | −0.93% → −0.99% | −0.65% → −0.65% |
| ImageNet-CLIP | −0.96% → −1.02% | −0.62% → −0.62% |
| Mean | −0.85% → −0.90% | −0.52% → −0.52% |

SPACEV 10M, 65,536 centroids, seed 10 (`results/omeans_library_10m_cost.jsonl`): 6394.27 at
one epoch (−1.08% against the mass rule's 6464.33) and 6345.14 at two (−0.57%). With the
first split alone they were 6393.92 and 6345.14: at this size the change does nothing.

M5 Ultra (`results/omeans_library_grid_m5_ultra_cost.jsonl`, three seeds); all 36
seed-level comparisons favour the cost rule (34 before), and all 12 one-epoch fits are
lower than before:

| Dataset | 1 | 2 | 3 |
|---|---:|---:|---:|
| DEEP 1M | −0.63% → −0.65% | −0.24% → −0.23% | −0.31% → −0.29% |
| SPACEV 1M | −0.87% → −0.95% | −0.58% → −0.59% | −0.61% → −0.60% |
| FB-SSNPP 1M | +0.04% → −0.11% | −0.18% → −0.17% | −0.23% → −0.25% |
| ImageNet-CLIP | −0.90% → −0.95% | −0.56% → −0.56% | −0.53% → −0.53% |
| Mean | −0.59% → −0.67% | −0.39% → −0.39% | −0.42% → −0.42% |

`closing_study.py --check-library` (`results/omeans_check_library_m4_max.log`, five datasets,
four budgets, seed 10): the study loop's `lineage/refiled`, which rebuilds the closing sums
from every row with e-means' kernels, gave the held-out error of `OMeans(revival="cost").fit`,
which corrects them in place, to seven digits in 11 of 20 cases, to six in one more (SPACEV
at three epochs) and within 0.03% in the other eight, all on FB-SSNPP and GloVe-200, whose
fits do not repeat from run to run.

### `EMeans(revival="cost")`

`assess.py proto --modes libcost`; `results/emeans_library_grid_cost.jsonl` (M4 Max),
`recipe="faiss"`, float32, mean of three seeds:

| Dataset | 1 epoch | Needs | 2 epochs | Needs | 3 epochs | Needs |
|---|---:|---:|---:|---:|---:|---:|
| DEEP 1M | −0.92% | 1.60 | −0.20% | 3.59 | −0.36% | >4 |
| SPACEV 1M | −1.51% | 1.55 | −0.64% | 3.33 | −0.56% | >4 |
| FB-SSNPP 1M | −0.51% | 1.47 | −0.21% | 3.11 | −0.23% | >4 |
| ImageNet-CLIP | −1.49% | 1.81 | −0.58% | >4 | −0.52% | >4 |
| GloVe-200 | −1.13% | 1.39 | −0.39% | 2.66 | −0.35% | >4 |
| Mean | −1.11% |  | −0.40% |  | −0.40% |  |

All 45 seed-level comparisons favour the cost rule, as before. Against the closing that
followed the first later split alone:

| Dataset | 1 | 2 | 3 |
|---|---:|---:|---:|
| DEEP 1M | −0.88% → −0.92% | −0.20% → −0.20% | −0.36% → −0.36% |
| SPACEV 1M | −1.39% → −1.51% | −0.65% → −0.64% | −0.55% → −0.56% |
| FB-SSNPP 1M | −0.35% → −0.51% | −0.20% → −0.21% | −0.23% → −0.23% |
| ImageNet-CLIP | −1.38% → −1.49% | −0.58% → −0.58% | −0.54% → −0.52% |
| GloVe-200 | −0.84% → −1.13% | −0.38% → −0.39% | −0.35% → −0.35% |
| Mean | −0.97% → −1.11% | −0.40% → −0.40% | −0.41% → −0.40% |

All 15 one-epoch fits are lower than before, by 0.03–0.31% (0.15% on average); 14 of them
made as many moves as their earlier record. A one-epoch fit gains more than in o-means
because its closing pass is the whole fit and every row counts alike. From two epochs up
the 18 of 30 fits that made as many moves as before changed by 0.001% at most; the other 12
moved by up to 0.06% in either direction.

BF16 operands (`results/emeans_library_bf16_cost.jsonl`); all 18 seed-level comparisons
favour the cost rule, all 9 one-epoch fits are lower than before, and the 9 two-epoch fits
are bitwise what they were:

| Dataset | 1 | 2 |
|---|---:|---:|
| DEEP 1M | −0.93% → −0.99% | −0.36% → −0.36% |
| SPACEV 1M | −1.37% → −1.48% | −0.64% → −0.64% |
| ImageNet-CLIP | −1.46% → −1.56% | −0.65% → −0.65% |
| Mean | −1.25% → −1.34% | −0.55% → −0.55% |

SPACEV 10M, 65,536 centroids, seed 10, two epochs (`results/emeans_library_10m_cost.jsonl`):
6346.98, as before (−0.65% against the mass rule's 6388.48).

M5 Ultra (`results/emeans_library_grid_m5_ultra_cost.jsonl`, three seeds); 35 of 36
seed-level comparisons favour the cost rule (the other is +0.01%), and all 12 one-epoch
fits are lower than before:

| Dataset | 1 | 2 | 3 |
|---|---:|---:|---:|
| DEEP 1M | −0.87% → −0.92% | −0.22% → −0.20% | −0.31% → −0.32% |
| SPACEV 1M | −1.33% → −1.45% | −0.62% → −0.62% | −0.55% → −0.55% |
| FB-SSNPP 1M | −0.35% → −0.51% | −0.17% → −0.20% | −0.22% → −0.23% |
| ImageNet-CLIP | −1.38% → −1.49% | −0.56% → −0.56% | −0.55% → −0.55% |
| Mean | −0.98% → −1.09% | −0.39% → −0.40% | −0.41% → −0.41% |

The prototype loop of the e-means experiment scores every closing rule on one trajectory
(`../emeans-cost-revival-2026-11-24/closing_study.py`; `results/emeans_closing_study.jsonl`,
M4 Max, seeds 10 and 11). Against the mass rule, mean over the five datasets, at 1, 1.5 and
2 epochs:

| Closing rule | 1 | 1.5 | 2 |
|---|---:|---:|---:|
| `ema`: EMA centroids, no closing mean | −0.94% | −0.44% | −0.43% |
| `none`: Mean of the closing rows, no correction | −0.27% | −0.30% | −0.39% |
| `twin`: Twin step alone | −0.95% | −0.45% | −0.44% |
| `handover`: Hand-over (the reference's default, reimplemented) | −0.96% | −0.46% | −0.44% |
| `searchtwin`: Stale rows assigned again; the first later split alone (0.1.8 to 0.1.12) | −1.02% | −0.46% | −0.44% |
| `lineage`: Stale rows assigned again; every later split in turn (implemented) | −1.17% | −0.47% | −0.44% |
| `fresh`: Every closing row assigned again (one more pass) | −1.51% | −0.60% | −0.50% |

By dataset at one epoch, with the longest chain of splits a row followed:

| Dataset | `searchtwin` | `lineage` | `fresh` | Rounds |
|---|---:|---:|---:|---:|
| DEEP 1M | −1.08% | −1.13% | −1.40% | 3–4 |
| SPACEV 1M | −1.43% | −1.54% | −2.02% | 4 |
| FB-SSNPP 1M | −0.36% | −0.54% | −0.68% | 6 |
| ImageNet-CLIP | −1.41% | −1.51% | −1.81% | 4 |
| GloVe-200 | −0.82% | −1.11% | −1.62% | 7 |

Every later split was lower than the first alone in all 10 one-epoch fits, by 0.05–0.29%
by dataset. From 1.5 epochs up the two rules are within 0.01% of each other on average.

### More centroids than separated clusters

Library fits on the mixtures, held-out error of the cost rule against the mass rule on
20,000 further rows, mean of eight seeds (M5 Ultra): with the first later split alone →
now, and for the new fits the number of seeds on which the cost rule was better and the
range over the seeds.

`OMeans` (`../omeans-cost-revival-2026-11-24/surplus.py`; `results/omeans_surplus.jsonl`).
`assignment="auto"` selects the full search up to 4,096 centroids and the two-level search
on the mixture of 16,384:

| Modes / centroids | Search | 1 | 1.5 | 2 | 3 |
|---|---|---:|---:|---:|---:|
| 12,000 / 16,384 | full | −3.59% → −4.13% (8; −5.9% to −2.4%) | −3.02% → −3.70% (8; −5.4% to −3.0%) | −8.60% → −8.81% (8; −11.0% to −7.9%) | −6.00% → −6.13% (8; −7.6% to −5.4%) |
| 12,000 / 16,384 | two-level | −1.43% → −2.07% (8; −4.5% to −1.1%) | +0.66% → +0.08% (4; −0.9% to +0.8%) | −4.23% → −4.52% (8; −6.1% to −4.2%) | −1.80% → −2.04% (8; −2.7% to −1.5%) |
| 3,000 / 4,096 | full | −6.75% → −7.24% (8; −8.7% to −4.8%) | −5.47% → −6.22% (8; −8.6% to −3.7%) | −10.63% → −10.88% (8; −13.2% to −9.2%) | −6.73% → −6.86% (8; −8.1% to −5.8%) |
| 3,000 / 4,096 | two-level | −4.00% → −4.64% (8; −6.9% to −1.7%) | −1.19% → −1.86% (7; −3.0% to +0.3%) | −4.73% → −5.10% (8; −8.3% to −3.7%) | −1.46% → −1.60% (7; −3.8% to +0.2%) |
| 1,500 / 2,048 | full | −9.48% → −9.93% (8; −13.7% to −6.9%) | −6.62% → −7.40% (8; −11.7% to −5.0%) | −11.33% → −11.57% (8; −13.2% to −9.6%) | −9.11% → −9.47% (8; −12.7% to −4.5%) |
| 1,500 / 2,048 | two-level | −5.10% → −5.69% (8; −8.0% to −1.2%) | −2.28% → −2.96% (7; −7.9% to +1.2%) | −7.47% → −7.92% (8; −10.2% to −6.5%) | +1.14% → +0.20% (3; −5.2% to +4.5%) |
| 300 / 410 | full | −4.63% → −5.26% (7; −13.6% to +1.2%) | −2.86% → −3.44% (6; −10.3% to +2.5%) | +4.53% → +4.02% (2; −6.7% to +24.7%) | +2.99% → +2.71% (7; −6.2% to +46.5%) |
| 300 / 410 | two-level | −3.84% → −4.22% (7; −10.5% to +2.4%) | −2.00% → −2.40% (6; −7.2% to +3.7%) | −1.83% → −2.07% (6; −5.5% to +1.0%) | +2.89% → +2.68% (4; −6.6% to +13.2%) |
| 200 / 273 | full | −9.46% → −9.90% (8; −16.6% to −4.2%) | −9.67% → −10.12% (8; −15.0% to −2.1%) | −9.71% → −10.43% (8; −13.7% to −4.7%) | +10.88% → +10.86% (4; −12.2% to +52.6%) |
| 200 / 273 | two-level | −9.06% → −9.59% (8; −14.6% to −4.2%) | −3.08% → −3.92% (6; −8.3% to +2.0%) | −4.77% → −5.29% (7; −10.4% to +5.4%) | +13.17% → +12.86% (3; −3.5% to +56.5%) |
| 150 / 205 | full | −6.43% → −6.82% (6; −15.5% to +0.9%) | −5.32% → −5.62% (7; −13.5% to +2.8%) | −0.70% → −1.13% (6; −8.8% to +16.2%) | −4.48% → −4.76% (8; −8.1% to −0.6%) |
| 150 / 205 | two-level | −2.21% → −3.05% (7; −8.9% to +7.1%) | −2.78% → −3.40% (6; −8.3% to +5.4%) | −2.61% → −3.03% (5; −8.6% to +2.0%) | −1.53% → −1.84% (6; −6.5% to +4.5%) |
| 8,192 / 4,096 | full | −3.33% → −3.34% (8; −3.8% to −2.3%) | −2.98% → −2.98% (8; −3.6% to −2.5%) | −2.60% → −2.60% (8; −3.1% to −2.1%) | −2.01% → −2.01% (8; −2.9% to −1.0%) |
| 8,192 / 4,096 | two-level | −2.84% → −2.86% (8; −3.7% to −2.1%) | −2.60% → −2.60% (8; −3.1% to −2.0%) | −2.15% → −2.15% (8; −2.5% to −1.6%) | −1.50% → −1.50% (8; −1.6% to −1.0%) |
| 3,000 / 4,096, spread 1 | full | −1.22% → −1.25% (8; −1.8% to −0.7%) | −1.16% → −1.16% (8; −1.6% to −0.8%) | −0.61% → −0.62% (8; −0.7% to −0.5%) | −0.26% → −0.26% (8; −0.3% to −0.1%) |
| 3,000 / 4,096, spread 1 | two-level | −1.27% → −1.31% (8; −1.6% to −0.9%) | −1.06% → −1.06% (8; −1.3% to −0.8%) | −0.85% → −0.87% (8; −1.1% to −0.6%) | −0.90% → −0.92% (8; −1.1% to −0.7%) |

`EMeans(recipe="faiss")` (`../emeans-cost-revival-2026-11-24/surplus.py --rules`;
`results/emeans_surplus.jsonl`):

| Modes / centroids | Search | 1 | 2 | 3 |
|---|---|---:|---:|---:|
| 3,000 / 4,096 | full | −7.90% → −8.44% (8; −10.1% to −6.0%) | −10.63% → −10.88% (8; −13.2% to −9.2%) | −6.74% → −6.87% (8; −8.1% to −5.8%) |
| 1,500 / 2,048 | full | −10.63% → −11.14% (8; −15.3% to −8.2%) | −11.33% → −11.56% (8; −13.2% to −9.6%) | −9.08% → −9.48% (8; −12.6% to −4.5%) |
| 300 / 410 | full | +11.43% → +11.12% (3; −9.0% to +43.3%) | −4.83% → −4.94% (7; −9.0% to +3.9%) | +0.80% → +0.68% (5; −9.9% to +15.2%) |
| 200 / 273 | full | −9.78% → −10.36% (8; −17.0% to −4.7%) | −9.71% → −10.43% (8; −13.7% to −4.7%) | +10.88% → +10.86% (4; −12.2% to +52.6%) |
| 150 / 205 | full | +3.53% → +2.98% (5; −12.6% to +38.0%) | −0.82% → −1.01% (5; −10.7% to +11.5%) | +7.39% → +7.39% (3; −9.8% to +38.6%) |
| 8,192 / 4,096 | full | −3.85% → −3.88% (8; −4.4% to −2.9%) | −2.61% → −2.60% (8; −3.1% to −2.1%) | −2.01% → −2.01% (8; −2.9% to −1.0%) |
| 3,000 / 4,096, spread 1 | full | −1.59% → −1.64% (8; −2.2% to −1.1%) | −0.64% → −0.64% (8; −0.7% to −0.5%) | −0.27% → −0.26% (8; −0.3% to −0.1%) |

- With more centroids than separated modes the mean is lower than before in all 48 cells of
  `OMeans` (by 0.02–0.94 points, 0.46 on average) and in all 15 of `EMeans` (up to 0.71,
  0.31 on average).
- `OMeans` on the mixtures of 2,048 to 16,384 centroids under the full search: 3.7–11.6%
  below the mass rule on every seed (3.0–11.3% before). On the mixture of 16,384 centroids
  under the two-level search: −2.1%, +0.1%, −4.5% and −2.0% at 1, 1.5, 2 and 3 epochs
  (−1.4%, +0.7%, −4.2% and −1.8% before).
- The small mixtures stay erratic, for both estimators: between 10.4% below and 12.9%
  above the mass rule on average, single seeds up to 57% above. That belongs to the
  trajectory and is the limit of the rule that both guides document; no closing removes it
  (`again` in the study above).
- On the e-means prototype loop, against the mass rule, mean over the five mixtures with
  more centroids than modes at 1, 2 and 3 epochs: the first later split alone
  (`searchtwin`) −5.0%, −5.7% and −1.7%; every later split (`lineage`) −5.6%, −6.0% and
  −1.9%; every closing row assigned again (`fresh`) −6.1%, −6.4% and −2.6%.

### What it costs

All timings are from the M5 Ultra while other jobs loaded it (load averages above 100,
thermal pressure level 2), so they compare the two versions with each other and are not the
at-rest figures of the guides. The sources before and after the change ran the same commands
in alternating runs. The M4 Max was not at rest either: other work on the laptop held its
thermal pressure at level 1, and an attempt to time both versions there with every call
gated on nominal pressure was stopped during its first run.

Whole fits from resident inputs, `fit_time.py --rounds 7 --settle 0`, three runs per version
(`results/fit_time_m5_ultra_{omeans,emeans}_{before,after}.jsonl`). Cost rule / mass rule, the
median of the three runs. `OMeans`:

| Dataset | Precision | 1 epoch, before | after | 2 epochs, before | after | Mass rule → cost rule now, 1 epoch |
|---|---|---:|---:|---:|---:|---:|
| DEEP 1M | float32 | 1.148 | 1.170 | 1.085 | 1.092 | 0.056 → 0.065 s |
| DEEP 1M | BF16 | 1.129 | 1.123 | 1.084 | 1.082 | 0.055 → 0.063 s |
| SPACEV 1M | float32 | 1.154 | 1.147 | 1.086 | 1.096 | 0.063 → 0.073 s |
| SPACEV 1M | BF16 | 1.160 | 1.144 | 1.087 | 1.077 | 0.062 → 0.072 s |
| FB-SSNPP 1M | float32 | 1.164 | 1.180 | 1.102 | 1.113 | 0.103 → 0.121 s |
| FB-SSNPP 1M | BF16 | 1.151 | 1.167 | 1.088 | 1.087 | 0.099 → 0.117 s |
| ImageNet-CLIP | float32 | 1.189 | 1.184 | 1.162 | 1.160 | 0.148 → 0.175 s |
| ImageNet-CLIP | BF16 | 1.167 | 1.168 | 1.142 | 1.139 | 0.142 → 0.165 s |

`EMeans(recipe="faiss")`:

| Dataset | Precision | 1 epoch, before | after | 2 epochs, before | after | Mass rule → cost rule now, 1 epoch |
|---|---|---:|---:|---:|---:|---:|
| DEEP 1M | float32 | 1.065 | 1.060 | 1.036 | 1.031 | 0.239 → 0.253 s |
| DEEP 1M | BF16 | 1.109 | 1.128 | 1.060 | 1.064 | 0.135 → 0.152 s |
| SPACEV 1M | float32 | 1.074 | 1.077 | 1.031 | 1.032 | 0.268 → 0.286 s |
| SPACEV 1M | BF16 | 1.117 | 1.116 | 1.062 | 1.064 | 0.174 → 0.194 s |
| ImageNet-CLIP | float32 | 1.067 | 1.074 | 1.032 | 1.031 | 0.824 → 0.875 s |
| ImageNet-CLIP | BF16 | 1.078 | 1.076 | 1.037 | 1.035 | 0.637 → 0.686 s |

- `OMeans`: 1.129–1.189 before and 1.123–1.184 after at one epoch, 1.084–1.162 and
  1.077–1.160 at two. Single ratios moved between 1.6 points down and 2.2 up, and by +0.3
  points at one epoch and +0.1 at two on average.
- `EMeans`: 1.065–1.117 before and 1.060–1.128 after at one epoch, 1.031–1.062 and
  1.031–1.064 at two; +0.3 points on average at one epoch and 0.0 at two.
- The change is inside the scatter of these runs for both estimators.

The closing alone, `closing_profile.py` of both earlier folders: a copy of the closing that
synchronizes after each part, timed in one fit per configuration and run
(`results/closing_profile_m5_ultra_*.log`; three runs per version for `OMeans` and five for
`EMeans`). Median of a configuration's runs, and the range over the datasets and precisions:

| Estimator, epochs | First later split alone | Every later split | Change |
|---|---:|---:|---:|
| `OMeans`, 1 | 4.9–8.7 ms (5.0–9.5% of the fit) | 5.3–9.3 ms (5.2–9.4%) | −0.1 to +1.1 ms, mean +0.5 |
| `OMeans`, 2 | 3.0–3.7 ms (1.1–2.9% of the fit) | 3.0–3.8 ms (1.1–2.8%) | −0.3 to +0.2 ms, mean +0.0 |
| `EMeans`, 1 | 9.5–42.8 ms (4.7–6.8% of the fit) | 10.5–41.7 ms (4.6–7.0%) | −1.4 to +1.6 ms, mean +0.2 |
| `EMeans`, 2 | 6.3–19.0 ms (1.1–2.2% of the fit) | 6.5–15.0 ms (0.9–2.2%) | −4.0 to +0.4 ms, mean −1.2 |

- `OMeans`, one epoch: 4.9–8.7 ms before and 5.3–9.3 ms now, +0.5 ms on average and at
  most +1.1 ms (FB-SSNPP with BF16 operands). By part, before → now: finishing the log (the
  labels, the mask and now the checks read back and the splits listed) 1.4–1.6 → 1.5–1.8
  ms, the second search of the stale rows 1.9–4.6 → 1.9–4.3 ms, walking the rows and moving
  those that leave 0.9–2.1 → 1.0–2.6 ms, counting 0.5–0.9 → 0.6–0.8 ms. At two epochs
  nothing measurable changes (3.0–3.7 → 3.0–3.8 ms).
- `EMeans`, one epoch: 0.4–1.6 ms longer on DEEP and SPACEV and 1.1–1.4 ms shorter on
  ImageNet-CLIP, +0.2 ms on average. At two epochs within 0.6 ms on DEEP and SPACEV and
  3–4 ms shorter on ImageNet-CLIP. Finishing the log takes 0.1–0.2 ms longer at one epoch.
  The pass that routes the rows and rebuilds the sums is shorter on wide rows because
  `lineage_route` reads a row only where it has a later split to follow, and `twin_route`
  read every row of the pass.
- Single runs scatter under this load: in either version a configuration came out 4 to 18
  ms above its median in one run of five (the logs keep every run), which is why the table
  gives medians.
- Where rows have many splits to follow, the walk is where the time goes: on FB-SSNPP the
  part that walks and moves rows went from 2.0 to 2.5–2.6 ms. `closing_study.py
  --time-walks` (`results/omeans_walk_times_m5_ultra.jsonl`) times the walk alone over the
  gathered closing rows of a one-epoch fit: it adds 0.11 ms on DEEP, 2.0 ms on FB-SSNPP and
  1.8 ms on GloVe-200 to gathering them, and the walk down every branch 0.25, 4.7 and 3.7 ms.

Memory, `closing_memory.py` (`results/closing_memory_m4_max_{before,after}.log`): the peak GPU
memory of a `revival="cost"` fit over that of a `revival="mass"` fit with the same budget,
for `OMeans` with the two-level search on 4 and 8 million rows of 8 features and 1,024
centroids. Per closing row it is 37–45 bytes now against 50–59 before, at one and 1.5
epochs; the whole peak of the cost-rule fit is about 45 bytes per closing row at one epoch
and 50 at 1.5, against 58 and 63–64. By reading, the difference is the backward sweep,
which kept a twin and the time of its split for every row; one time per row and the split
table take their place. At two epochs the two rules' peaks differ by less than the mass
rule's own peak varies between runs.

### Repeatability

Neither rule's fits repeat exactly. Batch sums are float32 atomics, so two fits of one
configuration differ in the last bits, and a rounding difference can change which centroids
move. `repeat.py` fits one configuration six times (16,384 centroids, seed 10) and prints the
distinct held-out errors (`results/repeatability_m5_ultra.log`). The table gives their
spread, (largest − smallest) / smallest, and in brackets the number of results that are
distinct to seven digits:

| Dataset, estimator, epochs | Fits | Mass rule | Cost rule |
|---|---:|---:|---:|
| SPACEV 1M, `OMeans`, 1 | 6 | one result | 0.003% (2) |
| SPACEV 1M, `OMeans`, 2 | 6 | 0.052% (2) | 0.035% (4) |
| SPACEV 1M, `EMeans`, 1 | 6 | one result | one result |
| SPACEV 1M, `EMeans`, 2 | 6 | one result | one result |
| DEEP 1M, `OMeans`, 1 | 6 | 0.076% (6) | one result |
| DEEP 1M, `OMeans`, 2 | 6 | 0.265% (6) | 0.016% (2) |
| DEEP 1M, `EMeans`, 1 | 6 | 0.085% (6) | 0.014% (2) |
| DEEP 1M, `EMeans`, 2 | 6 | 0.348% (6) | 0.051% (3) |

- Six cost-rule fits spread over up to 0.05%, and six mass-rule fits over up to 0.35% (DEEP
  at two epochs). A difference of a few hundredths of a percent between two single fits is
  therefore not a result.
- The comparisons with the earlier closing rest on what the spread cannot produce: all 30
  one-epoch library fits on the M4 Max, all 24 on the M5 Ultra and all 63 cells of the
  mixtures are lower than before, and the study loops score both rules on the same
  trajectory, where nothing but the closing differs.
- On the M4 Max, a month apart, 47 of the 60 `OMeans` cost-rule fits and 32 of the 45
  `EMeans` ones made as many moves as their earlier record. An equal number of moves does
  not prove an equal training run; it only sets aside the fits that visibly took another.
  The texts above report these fits apart from the others.
- A wider measurement of the same day on the M4 Max, 120 configurations of six fits each
  (pull request tabulai/mlx-learn#61, not part of this change), found fits apart in about
  half of the configurations: by up to 0.057% under the cost rule and 0.20% under the mass
  rule.

### Tests and checks

- **Unit tests.** `tests/unit/test_e_means_cost_revival.py` and
  `tests/unit/test_o_means_cost_revival.py` check the walk against a row-by-row float64 walk
  over the checks (random tables, chains of up to 40 splits, ties between copies of one
  centroid, splits at consecutive times, rows that follow none), the closing log against a
  row-by-row search with one to three checks kept at once, the split table, the float64
  oracles of whole `EMeans` and `OMeans` fits with the new rule, the positions the walk
  compares with (float32, normalized for spherical clustering), and the operand checks.
  The two files hold 335 tests: all pass on the M4 Max, and 333 with 2 skipped (they need the
  M4 Max's calibrated float32 products) on the M5 Ultra and on an M1 Ultra, each with MLX
  0.32.4. The whole suite on the M4 Max: 7,227 passed, 13 skipped. With MLX 0.29.0 and 0.31.1
  (Python 3.10, M4 Max) the tests that fail are the BF16 ones that fail at the parent
  commit, 28 and 9, and two BF16 cases of a new test: native BF16 assignment needs MLX 0.32.
  With MLX 0.33.0 the six e-means and o-means test files pass on the M4 Max: 559 tests,
  each file with the count it has on MLX 0.32.4 in an environment that is otherwise the
  same (`results/tests_m4_max_mlx_0_33_0.log`). That was run by hand, because CI's test
  jobs stopped before these files on MLX 0.33.0 when this was written. The first run on a
  new MLX release compiles every kernel again, which is the 27 s against 4 s in that log.
- **Mutations.** 27 mutations of the new source (the walk's time boundary, tie rule, list
  reset and restart, the order and offsets of the split table, the read-back, the stale and
  expired-split rules, the centroid values the walk compares with) are all caught by the
  two files.
- **Independent review.** A second reader wrote its own float64 oracle from the raw
  removal plans and compared every closing row of 592 random fits of both estimators
  (budgets of 0.5 to 3 epochs, checks on the last step, stashes of one byte, fewer than
  eight centroids, BF16, float16, spherical, both searches), 820 exact kernel comparisons on
  integer coordinates and 800 closing logs. It found no input on which the closing leaves
  the definition. Its findings were four behaviours that no test pinned down and several
  docstrings, which are addressed, and one limit that predates this change and is left as
  it was: the times of the closing log are int32, so a closing of 2³¹ rows or more is not
  supported, and nothing rejects it up front.
- **The mass rule.** 54 fits (36 `OMeans`, 18 `EMeans`) on rows of small integers are
  bitwise what they are at the parent commit; the review repeated that with 168 fits.
- **The study loop.** `closing_study.py --check-library` reproduces `OMeans(revival="cost").fit`
  (see above), and its host walk agrees with the kernel but for rows a rounding apart.
- **Exactness.** `exactness.py` (`results/omeans_exactness_m4_max.log`): with over a million
  closing rows on one centroid every closing mean is within 10⁻⁴ of the float64 mean of
  its rows at coordinates near 100; a centroid that keeps one row of ten thousand it was
  counted with is off by up to 0.4, and one of a hundred by 0.005. Fits do not repeat
  bit for bit, and the largest error of the first kind went from 2·10⁻⁵ to 7·10⁻⁵ over
  five runs of the two fits, three on MLX 0.32.4 and two on MLX 0.33.0
  (`results/omeans_exactness_m4_max_mlx_0_33_0.log`,
  `results/omeans_exactness_m4_max_repeats.log`); the runs on 0.33.0 lie inside the range
  of those on 0.32.4.
