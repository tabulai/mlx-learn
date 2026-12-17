# Faster exact ExtraTreesRegressor fits on Apple M4 Max

Exact-parity `ExtraTreesRegressor` fits on dense continuous data took **22.5%
less time** on all 16 cores (96.3 → 74.6 ms for 100 trees on 20,000 × 16) and
25% less on one core. Every tree still matches scikit-learn's node for node,
bit for bit. The changes are all in the native builder
([`_forest_general.h`](../src/mlxlearn/_kernels/_forest_general.h)); the
Python layer is unchanged.

The baseline is [`f786066`](https://github.com/tabulai/mlx-learn/commit/f786066),
the tip of `codex/tree-regression-speed`, which builds on `main` after #57,
measured in the same session on an Apple M4 Max (16 cores, 128 GiB,
macOS 26.6.2, Python 3.14.2, NumPy 2.5.4, scikit-learn 1.9.1).

## Where the time went

An extra tree replays scikit-learn's partition for every candidate split,
because the order it leaves decides how later sums of `sample_weight * y`
round. A fully grown tree on 20,000 rows has about 20,000 internal nodes and
evaluates 16 candidates at each, and most of them are tiny: on one core, nodes
of at most 8 samples took 40% of the fit and nodes of at most 16 took 53%.
There the cost is a few dependency chains per node, not data volume:

- each candidate's partition starts from the order the previous one left,
  and the in-memory kernel stored the order and loaded it back for every
  link (59 to 155 cycles per partition at 4 to 64 samples, measured in
  isolation with each partition waiting on the last);
- every visited feature takes two draws from scikit-learn's xorshift
  generator, each a chain of dependent shifts and XORs;
- scoring branched on which child is smaller and on its size, which the
  branch predictor guesses at random.

Large nodes (more than 256 samples) spent most of their time reading and moving
64-bit slots (a 32-bit sample index and 32 decision bits) and adding the
smaller child's targets one by one.

## Changes

- **Small-node partitions in registers.** A node of at most 16 samples keeps
  its order in one NEON register. Each candidate's decisions are a mask over
  the node's samples, computed for all candidates in one pass over the row
  tile; the right bits by position are then one `TBL` away. The partition is
  one table step for at most 5 samples (the order is one of at most 120
  states, `next[state][mask]`), one 8-byte permutation lookup for at most 8,
  and a closed form built from byte-table compressions for at most 16.
  Measured the same way, a partition takes about 26 cycles at up to 8 samples
  and 50 at up to 16, down from 59 to 108.
- **Draws generated ahead.** The splitter's xorshift stream does not depend on
  the data, so eight lanes generate it 256 states at a time, each lane
  starting 32 steps further on (the 32nd power of the xorshift map, applied
  with four byte tables). The draw loop reads the stream, and its state lives
  in registers instead of being reloaded through possibly aliased pointers.
- **Branch-free scoring for one- or two-sample children.** Both terms are
  always added; a missing term adds -0.0, which changes no sum. Candidates
  whose sums equal the best split's are skipped: their proxy is equal and
  cannot replace it.
- **32-bit slots for large nodes.** With at most 16 features and 65,536
  samples, a slot holds a 16-bit index and 16 decisions, halving the bytes
  each partition reads and moves. Multi-output forests use them when the
  training set has at most 65,536 rows.
- **A certified screen for long sums.** With unit weights, when the smaller
  child has at least 32 samples, its sum is first taken in four lanes with an
  error bound of `2 (n + 4) u sum|terms|`. If no value within the bound can
  pass the gain screen, the exact sum could not either and the candidate is
  skipped; otherwise the exact sequential sum decides as before.
- `fma(-1, y, s)` became `s - y` in unit-weight sums (equal for every input,
  one cycle shorter), and the separate path for 3-sample nodes was removed
  because the general path is now faster.

## Results

### Fit time against the baseline

100 trees, `n_jobs=-1`, the fixtures of
[`benchmarks/forest_regression.py`](../benchmarks/forest_regression.py). Each
build ran in its own process, alternating, after one warm-up; each value is
the median of six processes, each the median of three fits. All trees were
identical between builds.

| Workload | Baseline (ms) | This change (ms) | Time ratio |
|---|---:|---:|---:|
| continuous (20,000 × 16) | 96.3 | 74.6 | **0.775** |
| integer targets (20,000 × 16) | 104.8 | 81.2 | **0.775** |
| continuous-wide (20,000 × 64) | 393.4 | 317.3 | **0.807** |
| depth 8 (100,000 × 16) | 143.1 | 129.6 | 0.905 |
| three outputs (20,000 × 16) | 189.1 | 172.8 | 0.914 |
| 16 integer levels, depth 10 (100,000 × 32) | 321.0 | 318.3 | 0.992 |
| 10% missing (20,000 × 16) | 189.4 | 189.9 | 1.003 |
| diabetes (342 × 10) | 2.2 | 2.2 | 1.000 |

On one core, 30 trees on the continuous workload took 336 ms before and
251 ms after (0.75). The three-output ratio varied between runs: a separate
per-process comparison after idle periods found the two builds within 2%.
Missing values, sparse input and fully quantized wide data take other code
paths and are unchanged.

### Against scikit-learn

One process per workload and build, each after 45 seconds idle, with the two
builds in turn. Within a process the benchmark alternates mlx-learn and
scikit-learn (all cores) over five rounds after a warm-up and checks every tree;
times are medians. scikit-learn's own time moved by up to 25% between
processes, so each speedup pairs the times from one process.

| Workload | Baseline / scikit-learn (ms) | Speedup | This change / scikit-learn (ms) | Speedup |
|---|---:|---:|---:|---:|
| continuous (20,000 × 16) | 95.1 / 497 | 5.22× | 74.2 / 529 | **7.12×** |
| continuous-wide (20,000 × 64) | 360.0 / 1890 | 5.25× | 275.0 / 1516 | **5.51×** |
| depth 8 (100,000 × 16) | 121.5 / 529 | 4.36× | 111.9 / 540 | **4.83×** |
| 16 integer levels, depth 10 (100,000 × 32) | 286.0 / 1407 | 4.92× | 278.8 / 1384 | **4.96×** |
| integer targets (20,000 × 16) | 95.5 / 516 | 5.41× | 73.3 / 440 | **6.01×** |
| 10% missing (20,000 × 16) | 171.0 / 476 | 2.78× | 165.4 / 468 | **2.83×** |
| three outputs (20,000 × 16) | 158.1 / 424 | 2.68× | 154.3 / 432 | **2.80×** |
| diabetes (342 × 10) | 2.0 / 22 | 10.94× | 2.7 / 22 | **8.13×** |

The diabetes fits take about 2 ms, where one process is noisy: twelve
alternating processes measured 2.4 ms for both builds. Raw results:
[`extra-trees-regression-exact-m4-max-2026-12-16.json`](../benchmarks/results/extra-trees-regression-exact-m4-max-2026-12-16.json).
Reproduce one row with

```sh
python -m benchmarks.forest_regression --estimator extra-trees --skip-sk1 --no-order-free --repeats 5 --case continuous
```

## Exactness

- The forest regression and regression tree parity suites and the classifier
  forest suites (606 tests, 4 skipped) and the full local suite pass.
- A randomized comparison with scikit-learn over 6,000 fits of the final
  build varied sizes (5 to 6,000 rows), widths (1 to 70 features), ties,
  negative zeros, constant columns, heavy-tailed and repeated targets, one to
  three outputs, unit, integer and fractional weights, bootstrap,
  `max_features`, `max_depth` and leaf limits. Every tree matched in every
  array, and so did the predictions. Planting a one-line change in the order
  of two subtractions made 40 of 500 fits differ, so the check sees
  rounding-level changes.
- Another 114 fits at the boundaries of the new paths (255, 257 and 300
  rows; 65,536, 65,537 and 70,000 rows; 15, 16, 17, 24, 25, 64 and 65
  features; one and three outputs; unit and fractional weights) matched.

## What did not help

- Replacing the `memmove` in the slot partitions with inline copies alone:
  the stalls were in the stores and reloads, not the call.
- Fusing each partition with its scoring in one loop: a mispredicted branch
  in the scoring discarded the partition chain running ahead of it (3% slower).
- Branch-free scoring for children of up to 4 or 8 samples (2–4% slower).

## Follow-ups

- Multi-output forests still split nodes of at most 8 samples with the generic
  per-candidate path, which dominates their fits.
- Fits with missing values use a separate NaN-aware splitter for every node
  size; the same register techniques would apply there.
- Nodes of 17 to 256 samples still use the in-memory slot partition
  (114 to 155 cycles per partition at 24 to 64 samples).
