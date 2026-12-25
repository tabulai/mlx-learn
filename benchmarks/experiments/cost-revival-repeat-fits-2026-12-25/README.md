# Repeated fits with one seed under the two revival rules, 2026-12-25

The [e-means](../../../docs/e-means.md) and [o-means](../../../docs/o-means.md) guides said
that repeated fits with one seed "agree to rounding only" and "can differ in the last bits".
Some do, and many do not. This folder measures how far two fits of `EMeans` and `OMeans`
with the same rows, seed and options agree, under `revival="mass"` and `revival="cost"`, and
which kernels the differences start in.

Measured on a MacBook Pro M4 Max (40-core GPU, 128 GB) with MLX 0.32.4, Python 3.14.2 and
faiss 1.16.0 (scoring only), at mlx-learn 0.1.12 (`59ade67`). The M5 Ultra numbers are
observations of 2026-11-24 and are described [below](#whole-fits-on-the-m5-ultra).

- **The searches repeat and the sums do not.** In 1,000 calls on one batch, the full search
  and the two-level search returned one result. The batch sums, the removal costs and axis
  sums of cost-based revival and the cell centres of the two-level search returned other last
  bits in practically every call. The one exception is the batch sums of integer rows, which
  are exact.
- **Under the cost rule no configuration had six fits equal bit for bit**, and none did under
  the mass rule on real-valued rows. Under the mass rule on integer rows every one did.
- **About half of the configurations ended in more than one place.** Of 120 configurations
  fitted six times, the held-out errors agreed to nine digits in 58 and differed in 62: by up
  to 0.20% under the mass rule and up to 0.057% under the cost rule.
- **The mass rule parts ways more often and further** where its rows are real-valued: in 31
  of 36 configurations, against 16 of 36 for the cost rule, and by 0.01% or more in 24
  against three.
- **On an M5 Ultra** one cost-rule cell gave three and four outcomes with one seed, up to
  0.057% apart.

A difference of that size between two fits is therefore within what one seed gives. The
gains of the cost rule in the e-means and o-means experiments, about 0.2% to 1.4% per dataset
and budget as means over three seeds where there is a gain, stand well clear of it. A
difference of 0.1% or less in one cell does not.

## Scripts

| Script | What it does |
|---|---|
| `repeat.py kernels` | Takes the centroids of a one-epoch fit and one batch of 32,768 training rows, calls each kernel of a training step 1,000 times on them and counts the distinct results: the full search and the two-level search with their margins, the cell build of the two-level search, the batch sums, and the removal costs and axis sums of cost-based revival. |
| `repeat.py fits` | Fits each configuration six times in one process and records every fit's held-out error, its revival moves per pass, a hash of its centroids and the number of centroids that equal the first fit's bit for bit. The estimators are those of the `lib` and `libcost` arms of the [e-means](../emeans-cost-revival-2026-11-24/README.md) and [o-means](../omeans-cost-revival-2026-11-24/README.md) experiments: `EMeans(recipe="faiss")` and `OMeans`, 16,384 centroids, float32. |
| `summary.py` | Tabulates the fits, and compares them with the single fits of the two experiments' grids. |

The datasets, their loader and the scoring (`benchmarks.e_means.run.mse`: faiss float32
assignment, float64 residuals, on the test split) are those of the e-means experiment. In a
git worktree pass `--faiss-source /path/to/main-checkout/tmp/e_means/faiss`. SPACEV 1M and
FB-SSNPP 1M have integer rows; DEEP 1M, ImageNet-CLIP and GloVe-200 have real-valued ones.

The laptop was not idle while these ran: other work, test suites of this library among it,
used its CPU and GPU throughout. Whether that changes how often fits part ways was not
measured.

## Kernels

`results/kernels_m4_max.jsonl`: results of 1,000 calls of each kernel on one batch, per
dataset. "Every call" means that the first 16 calls gave 16 results and none of the other
984 repeated one of them.

| Kernel | Result | DEEP 1M | SPACEV 1M | FB-SSNPP 1M | ImageNet-CLIP | GloVe-200 |
|---|---|---|---|---|---|---|
| Full search | labels, distances, margins | one | one | one | one | one |
| Two-level search | labels, scores, margins | one | one | one | one | one |
| Cell build | cell of every centroid | one | one | one | one | one |
| Cell build | cell centres | every call | every call | every call | every call | every call |
| Batch sums | counts | one | one | one | one | one |
| Batch sums | sums | every call | one | one | every call | every call |
| Removal statistics | costs and axis sums | every call | every call | every call | every call | every call |

The results that vary are accumulated with float32 atomics, one addition per row or per
centroid in the order in which the GPU's threads arrive, and two orders round differently.
The differences are of one unit in the last place: at most 4.8·10⁻⁷ in batch sums of
magnitude 4 (DEEP 1M), and at most 0.002 in removal costs of magnitude 18,600 (SPACEV 1M),
where neighbouring float32 values are 0.002 apart. Depending on the dataset, a call differed
from the first one in up to 0.1–1.5% of the batch sums, 1.2–5.5% of the axis sums, 17–57% of
the cell centres' coordinates and 1 to 47 of the 16,384 removal costs. The rows of SPACEV and
FB-SSNPP are integers, so every order gives their batch sums exactly. Their removal
statistics are sums of products with the centroids and are not exact, and neither are their
cell centres, which are means of centroids.

## Whole fits on the M4 Max

`results/fits_m4_max.jsonl`: five datasets, seeds 10, 11 and 12, one and two epochs, both
estimators and both rules, 120 configurations of six fits each. Fits whose held-out errors
are within 10⁻⁹ of each other count as agreeing: the largest spread below that line is
1.2·10⁻¹⁰ and the smallest above it is 7·10⁻⁸. The spread of a configuration is the largest
held-out error of its six fits over the smallest, minus one.

| Estimator, rule | Rows | Configurations | All six fits equal bit for bit | Held-out errors agree to nine digits | Fits apart | Largest spread |
|---|---|---:|---:|---:|---:|---:|
| `EMeans`, mass | integer | 12 | 12 | 12 | 0 | none |
| `EMeans`, mass | real-valued | 18 | 0 | 3 | 15 | 0.20% |
| `EMeans`, cost | integer | 12 | 0 | 4 | 8 | 0.053% |
| `EMeans`, cost | real-valued | 18 | 0 | 10 | 8 | 0.007% |
| `OMeans`, mass | integer | 12 | 12 | 12 | 0 | none |
| `OMeans`, mass | real-valued | 18 | 0 | 2 | 16 | 0.11% |
| `OMeans`, cost | integer | 12 | 0 | 5 | 7 | 0.020% |
| `OMeans`, cost | real-valued | 18 | 0 | 10 | 8 | 0.057% |

Configurations with fits apart, of the six per dataset (three seeds, two budgets), and their
largest spread:

| Dataset | `EMeans`, mass | `EMeans`, cost | `OMeans`, mass | `OMeans`, cost |
|---|---|---|---|---|
| DEEP 1M (d=96) | 5, 0.20% | 1, 0.002% | 6, 0.11% | 2, 0.057% |
| SPACEV 1M (d=100) | 0 | 3, 0.005% | 0 | 1, 0.015% |
| FB-SSNPP 1M (d=256) | 0 | 5, 0.053% | 0 | 6, 0.020% |
| ImageNet-CLIP (d=512) | 4, 0.013% | 1, 0.0001% | 4, 0.013% | 1, 0.0001% |
| GloVe-200 | 6, 0.097% | 6, 0.007% | 6, 0.067% | 5, 0.056% |

- **Mass rule.** On integer rows all 24 configurations repeated bit for bit: counts and batch
  sums are exact there, and the varying cell centres of `OMeans` changed no fit. On
  real-valued rows 31 of 36 configurations had fits apart: by 0.001% or more in 29, by 0.01%
  or more in 24 and by 0.1% or more in two. In the other five the errors agreed to nine
  digits, with more than 91% of the centroids equal bit for bit.
- **Cost rule.** In no configuration were all six fits equal bit for bit, on integer rows
  either: the removal statistics vary everywhere. In 29 of 60 the errors agreed to nine
  digits. In the other 31 they were apart: by 0.001% or more in 20, by 0.01% or more in nine,
  and by 0.057% at most.
- **How fits part ways.** Configurations with fits apart had two to six outcomes among their
  six fits; all six differed in 12 configurations under the mass rule and in five under the
  cost rule. Under the mass rule the fits already made different numbers of moves in the
  first pass in 28 of the 31. Under the cost rule they did in 10 of the 31, differed only in
  the second pass in eight, and made the same number of moves in every pass in 13. Those 13
  ended closest together, with a median spread of 0.0001% against 0.02% where the first pass
  differed. Fits that ended apart still shared centroids bit for bit: a median of 15% (mass)
  and 24% (cost) in the fit that shared fewest with the first one.
- **One epoch and two.** About as many configurations had fits apart at one epoch as at two
  (16 and 15 of 30 under the mass rule, 14 and 17 under the cost rule), but two epochs took
  them further: the largest spreads were 0.097% (mass) and 0.011% (cost) at one epoch and
  0.20% and 0.057% at two.
- **Against the fits of November.** The grids of the two experiments hold one fit per
  configuration, made a month earlier in other processes. One of the six fits here ended
  within nine digits of it in 20 (`EMeans`, mass), 23 (`EMeans`, cost), 18 (`OMeans`, mass)
  and 22 (`OMeans`, cost) of 30 configurations; in the others the nearest of the six was up
  to 0.029%, 0.004%, 0.059% and 0.006% away.

The mass rule is the more sensitive of the two on real-valued rows. A likely reason, which
was not tested: a row whose two nearest centroids are almost equally far changes sides on a
last bit, and that changes two counts by one, while it changes two removal costs by next to
nothing, since its margin is almost zero.

## Whole fits on the M5 Ultra

These numbers were not measured for this folder, and all of them are fits of `OMeans`. On
2026-11-24, while the commit that added cost-based revival to it (`c87aba0`) was being
checked, cells of its error grid were fit again on the Mac Studio M5 Ultra from a fresh copy
of that commit, and one cell was repeated.
Only the terminal output was kept;
`results/fits_m5_ultra_2026-11-24_transcribed.jsonl` holds the numbers as they were printed,
to four decimals or six significant digits. The clustering code of that commit is the code
measured above: the releases since added support for old pickles and nothing else to it.

- **One cell, six fits in one process** (SPACEV 1M, seed 10, one epoch). The mass rule gave
  one held-out error six times, 7352.7992. The cost rule gave three: 7285.6643 three times,
  7285.8201 twice and 7289.2070 once, 0.049% apart.
- **The same cell in four more processes:** 7285.8201 three times and 7285.6643 once, after
  13,186 and 13,185 moves. The record of that cell in the o-means experiment's M5 Ultra grid
  is the third value, 7289.2070, after 13,246 moves.
- **Two epochs of it in four processes:** 7194.5870 twice, 7193.8960 and 7196.1063, after
  15,264, 15,262 and 15,280 moves. The last is also the grid's record, and a fifth fit gave
  7192.03 after 15,281 moves. The four values span 0.057%.
- **Eight cost-rule cells fit once more** (SPACEV and FB-SSNPP, seeds 10 and 11, one and two
  epochs): one equalled its record in the grid to ten digits. The other seven were 0.0004% to
  0.057% away from theirs, six of them after another number of moves.
- **The eight mass-rule cells beside them:** the four on SPACEV equalled their records. Two of
  the four on FB-SSNPP did not (0.045% and 0.010% away, seed 11), although its rows are
  integers and their batch sums exact. The cell centres are the one result of such a fit
  that varied on the M4 Max; whether they are what parted these two fits was not checked.

On the M4 Max the SPACEV cell with seed 10 gave one outcome in six fits under the cost rule,
at one epoch and at two; on the M5 Ultra it gave three and four. So which cells part ways
differs between the machines, and a single cost-rule cell of the M5 Ultra grids carries up
to about 0.06% of run-to-run difference, as on the M4 Max. The M5 Ultra was not measured
again for this folder: on 2026-12-25 it was busy with other work and the copies of
2026-11-24 were gone.

## Not covered

- BF16 operands, other centroid counts, the `paper` recipe and spherical fits.
- The M5 Ultra beyond the observations above, and M1-generation GPUs.
- Which step first differs between two fits that part ways. The records show the pass
  (`moves_by_pass`), not the batch or the decision.
- A way to make a fit repeat. The o-means reference accumulates exact fixed-point sums;
  nothing of the kind was tried here.
