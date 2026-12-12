# RandomForestClassifier on deep trees: sparse training and dense queries

Measured 2026-12-10 on an Apple M4 Max laptop (12 performance and 4 efficiency
cores) with scikit-learn 1.9.0. The baseline is commit 010683e, which added the
general forest engine.

Two parts of `RandomForestClassifier` were slow on deep trees. The benchmark
case is `sparse` in `benchmarks/random_forest_general.py`: 20,000 × 2,000 CSR
rows at 1% density, 100 trees, `max_depth=None`. A training sample's path
averages 145 splits, and the deepest tree reaches 480.

1. Sparse training ran at parity with scikit-learn on all cores.
2. Dense queries on such forests ran 2.2× slower than scikit-learn on the CPU.

Both are now faster than scikit-learn on all cores, and every tree and
prediction is unchanged.

## Results

All timings are medians, with old and new sources alternating in separate
processes on an idle machine (thermal pressure nominal, no other process above
80% CPU). Fit times pool 12 alternating runs of each version; query times
pool three.

| `sparse` case, 100 trees | Before | After | scikit-learn, all cores |
|---|---:|---:|---:|
| Fit | 457 ms | 207 ms (**2.2×** faster) | 467 ms |
| `predict_proba`, 10,000 CSR rows | 8.4 ms | 8.1 ms | 34.0 ms |
| `predict_proba`, the same 10,000 rows densified, CPU | 96 ms | 8.1 ms (**12×** faster) | 42.7 ms |
| `predict_proba`, densified, `device="auto"` | 27 ms (Metal) | 7.7 ms (CPU) | 42.7 ms |

Sparse fits of other shapes, 100 trees (median of three fits, mean of two runs):

| Sparse training data | Before | After | Speedup |
|---|---:|---:|---:|
| 20,000 × 500 at 10% density, counts | 511 ms | 269 ms | 1.9× |
| 50,000 × 5,000 at 0.2% density, counts | 2,704 ms | 929 ms | 2.9× |
| 20,000 × 2,000 at 1%, negative counts | 561 ms | 232 ms | 2.4× |
| 10,000 × 300 at 30%, counts | 290 ms | 149 ms | 1.9× |
| 20,000 × 2,000 at 1%, continuous mixed-sign values | 1,013 ms | 393 ms | 2.6× |

The moderate-depth cases did not slow down. The A/B covered every case of
`benchmarks/random_forest.py` and `benchmarks/random_forest_general.py` with
`device="auto"`, three to five alternating rounds each:

- Fit times stayed within ±4%. General dense fits (entropy, missing values,
  multi-output) ran up to 7% faster, because a child's class totals now come
  from its parent's instead of another pass over its samples.
- `predict_proba` on a compiled plan stayed within 0.97–1.07×, the noise of
  sub-millisecond queries.
- Compiling a breadth-first plan, which the first query pays, takes 0.04–0.1 ms
  longer for forests of 0.3–0.6 million nodes and up to 0.5 ms longer for
  2 million. Deep forests compile twice (see [below](#choosing-the-layout)),
  about 1.9 ms more for 1.2 million nodes.

Raw data:
[general benchmark](../benchmarks/results/random-forest-general-m4-max-2026-12-10.json) ·
[layout calibration](../benchmarks/results/random-forest-layout-m4-max-2026-12-10.json) ·
[Metal comparison](../benchmarks/results/random-forest-layout-metal-m4-max-2026-12-10.json).

## Sparse training

Sampling the old fit showed 39% of samples in `Builder::sparse_nonzeros` and 17%
in `sort_vitems` (`src/mlxlearn/_kernels/_forest_general.h`). Small deep nodes
paid for it: scikit-learn's splitter draws features until it finds
`max_features` that are not constant in the node. At a node of 10 rows, about
nine in ten features have no nonzero entry there, so the splitter draws about
ten features for every one it can use. Each draw scanned the feature's whole
column, or ran a binary search per node row.

The engine now keeps two extra copies of the training matrix, built once per
fit:

- **Value-sorted columns.** Each column's nonzero entries, sorted by value with
  ties in row order. A column scan yields the node's entries already sorted, so
  the per-feature sort disappears.
- **A CSR copy.** For a node whose rows hold fewer stored entries than the
  expected column scans would read, the builder threads the node's entries into
  per-feature lists, one pass over its rows. A drawn feature without a list has
  no nonzero in the node and is constant after one lookup.

The choice between the two paths depends only on the node's size. Both yield
the same entries in the same order as before, ascending by value with ties in
row order, so every class sum is accumulated in the same order and every tree
is identical, including with fractional weights. A comparison of 848 tree
arrays (sparse and dense, entropy, missing values, weights, multi-output)
against the old build found no differences.

With integer weights the builder also passes each child's class totals down
from its parent, since the subtraction is exact.

## Dense queries

The breadth-first plan walks 8 rows in lockstep through each tree. That works
while the rows' paths end at similar depths. On deep, lopsided trees the
lockstep breaks off at the first shallow leaf, and each remaining row walks
alone. Every step then waits for its node load, its comparison and the next
node's address.

The new preorder plan stores each tree depth first with the **hot child**, the
one that held more training samples, right after its parent. A branch records
where its cold child is. A row that keeps taking the hot child reads memory in
order. Because the branch is predictable, the core fetches ahead down the
chain before the comparisons resolve.

Two details mattered:

- The step must stay a real branch. Clang turned it into a conditional select
  in some template instances, which made every step wait for its comparison.
  That ran 6× slower (61 ms instead of 9.6 ms) until an empty `asm` statement
  in the cold path pinned the branch.
- The hot side is bit 0 of the node's `child` word, so `(value > threshold) XOR
  child` decides the step in three instructions. Reading the node through a
  pointer keeps CSR queries as fast as the earlier left-first walk. CSR
  queries, which always used a preorder plan, now also handle trees whose busy
  side is the right child: densified queries on negative counts ran 10× faster
  than breadth first, against 1.5× with the left-first layout.

### Choosing the layout

Dense queries pick a plan from three statistics computed from node sample
counts while the breadth-first plan is built:

- **Path depth**: the average number of splits on a training sample's path.
- **Minority share**: the fraction of those splits that go to the child with
  fewer samples. Each such split is a likely misprediction.
- **Depth spread**: the standard deviation of path depth over its mean. Depth
  caps make paths even, which keeps the lockstep efficient.

The preorder plan is used, and the forest is compiled again in that layout, when

- nearly every split sends most rows the same way (minority share at most 0.03)
  and paths average at least 6 splits, or
- paths average at least 14 splits, minority share is at most 0.22, and depth
  spread is at least 0.2.

Across 45 forests in `benchmarks/random_forest_layout.py` (10,000 or 20,000
query rows), every forest the rule sends to preorder ran 1.2–13× faster than
breadth first. Most forests it keeps on breadth first ran faster that way, by up
to 4× for depth-capped forests. A few would have gained from preorder, by up to
1.7×: the sparse data capped at depth 6 (path depth just under the cut), digits
with 450 query rows, and a forest at path depth 14.0 with minority share 0.21.
The rule errs toward breadth first. Spot checks at 200, 1,000 and 3,000 query
rows agreed.

| Forest | Path depth | Minority | Spread | Layout | Breadth first | Preorder |
|---|---:|---:|---:|---|---:|---:|
| `sparse` (counts, 1%) | 145.1 | 0.01 | 0.82 | preorder | 100.4 ms | 7.8 ms |
| negative counts | 136.0 | 0.01 | 0.83 | preorder | 72.7 ms | 7.2 ms |
| one-hot categoricals | 25.0 | 0.10 | 0.39 | preorder | 11.9 ms | 4.2 ms |
| noisy, 200,000 rows, dense | 23.4 | 0.19 | 0.31 | preorder | 21.5 ms | 14.8 ms |
| `large-full` (dense) | 16.6 | 0.21 | 0.23 | preorder | 10.9 ms | 8.9 ms |
| `sparse`, `max_depth=10` | 10.0 | 0.01 | 0.02 | preorder | 1.30 ms | 0.64 ms |
| noisy, `max_depth=15` | 14.8 | 0.21 | 0.05 | breadth first | 3.2 ms | 7.2 ms |
| `binary`, depth 8 | 8.0 | 0.26 | 0.03 | breadth first | 0.53 ms | 2.06 ms |
| `multiclass` | 14.4 | 0.25 | 0.24 | breadth first | 4.2 ms | 4.6 ms |

### Metal

With `device="auto"`, batches of at least 4,096 rows on forests of at least
250,000 nodes go to the Metal traversal. On very deep forests, the CPU's
preorder walk is faster:

| Forest, 10,000 dense rows | Path depth | Metal | CPU preorder |
|---|---:|---:|---:|
| `sparse` | 145.1 | 26.9 ms | 7.6 ms |
| negative counts | 136.0 | 21.3 ms | 7.1 ms |
| counts at 3% density | 61.9 | 7.2 ms | 4.3 ms |
| counts at 5% density | 46.1 | 4.8 ms | 4.0 ms |
| counts at 7% density | 37.2 | 3.9 ms | 3.8 ms |
| counts at 10% density | 29.6 | 2.9 ms | 3.7 ms |
| noisy, 200,000 rows | 23.4 | 1.4 ms | 7.3 ms |

Dense queries therefore stay on the CPU when its plan is preorder and paths
average at least 40 splits (`_METAL_MAX_PATH_DEPTH`). Only forests with a tree at
least 40 deep pay for the statistics pass.

## Reproducing

```bash
python3 setup.py build_ext --inplace
python -m benchmarks.random_forest_general --repeats 5
python -m benchmarks.random_forest_layout
python -m benchmarks.random_forest_layout --metal --rows 10000 --case g:sparse --case sparse-d5
```

Parity: `pytest tests/parity/test_random_forest*.py`. The new tests in
`test_random_forest_general.py` compare deep forests with scikit-learn node for
node and query by query: float32, float64 and NaN dense queries, multi-output
forests, out-of-bag scores, trees whose hot child is the right one, and the
Metal routing.
