"""Cost-based revival of o-means: margins of the two-level search, and training.

Every oracle below is NumPy float64 with direct scores, host indexing and
stable sorts, independent of the Metal kernels. A margin oracle compares a
row with the centroids of the cells it probes and with the split links of its
best match among them, each centroid once. The selection oracle is a port of
the reference ``_choose_removal_splits`` (facebookresearch/faiss,
contrib/e_means/base.py, accessed 2026-11-24).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from mlxlearn.cluster._e_means import REMOVAL_THRESHOLD, epoch_seed
from tests.unit.test_e_means_cost_revival import _follow_splits, _random_splits, _split_table


@pytest.fixture
def metal():
    import mlx.core as mx

    if not mx.metal.is_available():
        pytest.skip("requires Apple Silicon Metal")
    return mx


def _bf16(x):
    """Finite FP32 -> represented BF16 -> FP32, independently of MLX."""
    values = np.ascontiguousarray(x, dtype=np.float32)
    bits = values.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def _mixture(rng, n, k, d, modes=None):
    """Rows around ``modes`` centres; centroids drawn near the same centres."""
    modes = modes or max(4, k // 4)
    means = rng.normal(size=(modes, d)).astype(np.float32) * 2
    x = means[rng.integers(0, modes, n)] + rng.normal(size=(n, d)).astype(np.float32) * 0.4
    c = means[rng.integers(0, modes, k)] + rng.normal(size=(k, d)).astype(np.float32) * 0.4
    return x.astype(np.float32), c.astype(np.float32)


def _cells(metal, centers, n_cells, iterations=4, seed=5):
    from mlxlearn._kernels.o_means import build_cells

    cells = build_cells(metal.array(centers), n_cells, iterations, rng=np.random.RandomState(seed))
    metal.eval(*cells.arrays())
    return cells


def _cell_of(cells, k):
    """Cell of every centroid id, read back from the device layout."""
    order, offsets = np.asarray(cells.order), np.asarray(cells.offsets).astype(np.int64)
    cell = np.empty(k, dtype=np.int64)
    for g in range(len(offsets) - 1):
        cell[order[offsets[g]:offsets[g + 1]]] = g
    return cell


def _scores(x, centers):
    rows, table = x.astype(np.float64), centers.astype(np.float64)
    scores = (table ** 2).sum(1)[None, :] - 2 * rows @ table.T
    # Scores are float32 sums of d products plus a squared norm.
    scale = float((np.abs(rows) @ np.abs(table).T).max() + (table ** 2).sum(1).max())
    return scores, scale


def _linked_margins(scores, cell, probes, child):
    """Label and margin of each row over its probed cells and its best match's links.

    Returns -1 and an infinite margin for a row that probes empty cells only.
    """
    labels = np.full(len(scores), -1, dtype=np.int64)
    margins = np.full(len(scores), np.inf)
    for i, row in enumerate(scores):
        candidates = set(np.flatnonzero(np.isin(cell, probes[i])).tolist())
        if not candidates:
            continue
        winner = min(candidates, key=lambda c: (row[c], c))
        first = int(child[winner])
        second = int(child[first]) if first >= 0 else -1
        for linked in (first, second):
            if linked >= 0:
                candidates.add(linked)
                if row[linked] < row[winner]:
                    winner = linked
        labels[i] = winner
        others = [row[c] for c in candidates if c != winner]
        if others:
            margins[i] = min(others) - row[winner]
    return labels, margins


def _scan(name):
    """The scan to test, skipping the tiled one where this MLX release cannot build it."""
    from mlxlearn._kernels.o_means import tiled_scan_available

    if name == "tiled" and not tiled_scan_available():
        pytest.skip("this MLX release cannot build the tiled scan")
    return name


def _device(metal, x, centers, cells, n_probe, *, child=None, precision="float32", scan="auto",
            second=True):
    from mlxlearn._kernels.o_means import probe_cells, sorted_mirror, two_level_assign

    k = len(centers)
    dtype = metal.bfloat16 if precision == "bfloat16" else metal.float32
    links = metal.full((k,), -1, dtype=metal.int32) if child is None else metal.array(child.astype(np.int32))
    mirror, norms = sorted_mirror(metal.array(centers), cells, precision=precision)
    batch = metal.array(x).astype(dtype)
    found = two_level_assign(batch, mirror, norms, cells, n_probe, links, scan=scan, second=second)
    probes = probe_cells(batch, cells, n_probe)
    metal.eval(*found, probes)
    return tuple(np.asarray(part) for part in found) + (np.asarray(probes),)


def _links(rng, centers, share=12):
    """Split links, with children moved next to their parents but filed where they were.

    Some links point at their own centroid, back at their parent, or form a
    cycle: a centroid that moves twice between two cell builds leaves those.
    """
    k, d = centers.shape
    count = max(2, k // share)
    parent, children = rng.permutation(k)[:count], rng.permutation(k)[:count]
    keep = ~np.isin(parent, children) & ~np.isin(children, parent)
    parent, children = parent[keep], children[keep]
    moved = centers.copy()
    moved[children] = centers[parent] + rng.normal(size=(len(parent), d)).astype(np.float32) * 0.05
    child = np.full(k, -1, dtype=np.int64)
    child[parent] = children
    if len(children) >= 8:
        child[children[0]] = children[0]
        child[children[1]] = parent[1]
        child[children[2]], child[children[3]] = children[3], children[2]
        child[children[4]] = children[5]
    return moved, child, children


SHAPES = [
    (4097, 4096, 96, 32, 8),     # cells of several 64-centroid blocks
    (1500, 2304, 100, 48, 16),
    (777, 1000, 131, 16, 4),     # ragged rows, features and cells
    (257, 300, 33, 16, 1),       # one probe: the margin is that of one cell
    (33, 70, 7, 5, 2),
    (500, 40, 3, 30, 5),         # cells of one or two centroids, some empty
    (65, 9, 8, 9, 3),            # one centroid per cell
    (5, 130, 1, 2, 2),           # a single feature
    (300, 600, 16, 64, 40),      # more than 32 probes: several per lane of the merge
    (129, 2000, 8, 128, 128),    # the largest probe count
]


@pytest.mark.gpu
@pytest.mark.parametrize("scan", ["tiled", "scalar"])
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
@pytest.mark.parametrize("n,k,d,n_cells,n_probe", SHAPES)
def test_scans_keep_the_second_score_of_every_probed_cell(metal, scan, precision, n, k, d, n_cells, n_probe):
    from mlxlearn._kernels.o_means import probe_cells, scalar_scan, sorted_mirror, tiled_scan

    scan = _scan(scan)
    rng = np.random.default_rng(31 * n + k)
    x, centers = _mixture(rng, n, k, d)
    cells = _cells(metal, centers, n_cells)
    dtype = metal.bfloat16 if precision == "bfloat16" else metal.float32
    batch = metal.array(x).astype(dtype)
    mirror, norms = sorted_mirror(metal.array(centers), cells, precision=precision)
    probes = probe_cells(batch, cells, n_probe)
    search = tiled_scan if scan == "tiled" else scalar_scan
    plain = [np.asarray(part) for part in search(batch, mirror, norms, probes, cells)]
    scores, positions, seconds = (np.asarray(part) for part in search(
        batch, mirror, norms, probes, cells, second=True))
    # The best score and its position are those of the plain scan.
    np.testing.assert_array_equal(scores.view(np.uint32), plain[0].view(np.uint32))
    np.testing.assert_array_equal(positions, plain[1])
    represented = (_bf16(x), _bf16(centers)) if precision == "bfloat16" else (x, centers)
    table = represented[1][np.asarray(cells.order)]
    exact, scale = _scores(represented[0], table)
    offsets, probed = np.asarray(cells.offsets).astype(np.int64), np.asarray(probes)
    expected = np.full((n, n_probe), np.inf)
    for i in range(n):
        for p in range(n_probe):
            block = np.sort(exact[i, offsets[probed[i, p]]:offsets[probed[i, p] + 1]])
            if len(block) > 1:
                expected[i, p] = block[1]
    assert seconds.dtype == np.float32 and seconds.shape == (n, n_probe)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(seconds), finite)
    assert np.all(seconds[finite] >= scores[finite])
    np.testing.assert_allclose(seconds[finite], expected[finite], rtol=0, atol=3e-6 * scale)


@pytest.mark.gpu
@pytest.mark.parametrize("scan", ["tiled", "scalar"])
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
@pytest.mark.parametrize("n,k,d,n_cells,n_probe", SHAPES)
def test_margin_matches_double_oracle_and_leaves_the_assignment_unchanged(
        metal, scan, precision, n, k, d, n_cells, n_probe):
    rng = np.random.default_rng(n + k)
    x, centers = _mixture(rng, n, k, d)
    cells = _cells(metal, centers, n_cells)
    moved, child, children = _links(rng, centers)
    options = {"child": child, "precision": precision, "scan": _scan(scan)}
    plain = _device(metal, x, moved, cells, n_probe, second=False, **options)
    labels, best, evaluated, margins, probes = _device(metal, x, moved, cells, n_probe, **options)
    np.testing.assert_array_equal(labels, plain[0])
    np.testing.assert_array_equal(best.view(np.uint32), plain[1].view(np.uint32))
    assert float(evaluated) == float(plain[2])
    represented = (_bf16(x), _bf16(moved)) if precision == "bfloat16" else (x, moved)
    scores, scale = _scores(*represented)
    expected_labels, expected = _linked_margins(scores, _cell_of(cells, k), probes, child)
    assert margins.dtype == np.float32 and margins.shape == (n,)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(margins), finite)
    assert np.all(margins >= 0) and np.all(np.isposinf(margins[~finite]))
    np.testing.assert_allclose(margins[finite], expected[finite], rtol=0, atol=3e-6 * scale)
    assert np.mean(labels == expected_labels) >= 0.995
    if k >= 300:
        # Some rows reach a moved centroid through a link only.
        assert np.isin(labels, children).any()


def _hand_cells(metal, sizes, centres):
    """Cells over centroids already in table order: cell ``g`` holds the next ``sizes[g]``."""
    from mlxlearn._kernels.o_means import EMPTY_NORM, Cells

    k = int(np.sum(sizes))
    centres = np.asarray(centres, np.float32)
    norms = np.where(np.asarray(sizes) > 0, (centres ** 2).sum(1), EMPTY_NORM).astype(np.float32)
    return Cells(
        centres=metal.array(centres), norms=metal.array(norms),
        order=metal.array(np.arange(k, dtype=np.int32)), rank=metal.array(np.arange(k, dtype=np.int32)),
        offsets=metal.array(np.concatenate([[0], np.cumsum(sizes)]).astype(np.uint32)),
        sizes=metal.array(np.asarray(sizes, np.uint32)))


@pytest.mark.gpu
@pytest.mark.parametrize("scan", ["tiled", "scalar"])
@pytest.mark.parametrize("child,expected_labels,expected", [
    # Centroids 0 and 1 share the probed cell; 2 and 3 are filed in a cell
    # no row probes and are met through links only. Rows sit at 0.1, 0.9,
    # 2.2 and 2.9 on a line; squared distances give the margins.
    ([-1, -1, -1, -1], [0, 1, 1, 1], [0.8, 0.8, 3.4, 4.8]),      # no links: the cell alone
    ([-1, 2, -1, -1], [0, 1, 2, 2], [0.8, 0.8, 1.4, 2.8]),       # 1 -> 2
    ([-1, 2, 3, -1], [0, 1, 2, 3], [0.8, 0.8, 0.6, 0.8]),        # 1 -> 2 -> 3
    ([-1, 1, -1, -1], [0, 1, 1, 1], [0.8, 0.8, 3.4, 4.8]),       # a link at its own centroid
    ([-1, 2, 1, -1], [0, 1, 2, 2], [0.8, 0.8, 1.4, 2.8]),        # the second link returns to the best match
    ([-1, 2, 2, -1], [0, 1, 2, 2], [0.8, 0.8, 1.4, 2.8]),        # both links are one centroid
    ([-1, 0, -1, -1], [0, 1, 1, 1], [0.8, 0.8, 3.4, 4.8]),       # the linked centroid lies in the probed cell
    ([1, 0, -1, -1], [0, 1, 1, 1], [0.8, 0.8, 3.4, 4.8]),        # two centroids of the cell linked to each other
])
def test_linked_centroids_count_once_in_the_margin(metal, scan, child, expected_labels, expected):
    centers = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], np.float32)
    x = np.array([[0.1, 0], [0.9, 0], [2.2, 0], [2.9, 0]], np.float32)
    cells = _hand_cells(metal, [2, 2], [[0.5, 0], [50, 50]])
    labels, _, _, margins, probes = _device(metal, x, centers, cells, 1, child=np.array(child),
                                           scan=_scan(scan))
    np.testing.assert_array_equal(probes[:, 0], [0, 0, 0, 0])
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_allclose(margins, expected, rtol=0, atol=2e-5)
    oracle_labels, oracle = _linked_margins(_scores(x, centers)[0], np.array([0, 0, 1, 1]), probes,
                                            np.array(child))
    np.testing.assert_array_equal(oracle_labels, expected_labels)
    np.testing.assert_allclose(oracle, expected, rtol=0, atol=1e-6)  # the rows are float32


@pytest.mark.gpu
@pytest.mark.parametrize("scan", ["tiled", "scalar"])
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_margin_is_zero_between_duplicates_and_infinite_without_a_second_centroid(metal, scan, precision):
    scan = _scan(scan)
    rng = np.random.default_rng(55)
    base = rng.normal(size=(70, 24)).astype(np.float32)
    x = (base[rng.integers(0, 70, 300)] + rng.normal(size=(300, 24)).astype(np.float32) * 0.01)
    # Each centroid twice: the copies are filed in one cell and tie exactly.
    centers = np.concatenate([base, base])
    cells = _cells(metal, centers, 6)
    labels, _, _, margins, _ = _device(metal, x, centers, cells, 3, precision=precision, scan=scan)
    assert (labels < 70).all()  # the lower index wins a tie
    np.testing.assert_array_equal(margins, np.zeros(len(x), np.float32))
    # Copies in different cells tie as well.
    apart = _hand_cells(metal, [70, 70], [base.mean(0), base.mean(0) + 1e-3])
    labels, _, _, margins, _ = _device(metal, x, centers, apart, 2, precision=precision, scan=scan)
    np.testing.assert_array_equal(margins, np.zeros(len(x), np.float32))
    # One centroid in the only probed cell: nothing to compare it with.
    alone = _hand_cells(metal, [1, 139], [base[0], base.mean(0) + 100])
    labels, _, _, margins, probes = _device(metal, x[:40] * 0 + base[0], centers, alone, 1,
                                           precision=precision, scan=scan)
    np.testing.assert_array_equal(probes[:, 0], np.zeros(40, np.int32))
    np.testing.assert_array_equal(labels, np.zeros(40, np.int64))
    assert np.isposinf(margins).all()
    # Rows that probe empty cells only receive a valid centroid and no margin.
    empty = _hand_cells(metal, [0, 0], [base[0], base[1]])
    centers_mx = metal.array(centers)
    from mlxlearn._kernels.o_means import Cells, sorted_mirror, two_level_assign

    hollow = Cells(empty.centres, empty.norms, metal.array(np.arange(140, dtype=np.int32)),
                   metal.array(np.arange(140, dtype=np.int32)), empty.offsets, empty.sizes)
    mirror, norms = sorted_mirror(centers_mx, hollow, precision=precision)
    dtype = metal.bfloat16 if precision == "bfloat16" else metal.float32
    labels, _, _, margins = two_level_assign(
        metal.array(x[:9]).astype(dtype), mirror, norms, hollow, 2,
        metal.full((140,), -1, dtype=metal.int32), scan=scan, second=True)
    assert np.asarray(labels).max() < 140 and np.isposinf(np.asarray(margins)).all()


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_probing_every_cell_gives_the_margins_of_a_full_search(metal, precision):
    from mlxlearn._kernels.e_means import assign

    rng = np.random.default_rng(77)
    n, k, d, n_cells = 3001, 2000, 64, 24
    x, centers = _mixture(rng, n, k, d)
    cells = _cells(metal, centers, n_cells)
    labels, _, evaluated, margins, _ = _device(metal, x, centers, cells, n_cells, precision=precision)
    dense_labels, _, dense = assign(metal.array(x), metal.array(centers), precision=precision, second=True)
    represented = (_bf16(x), _bf16(centers)) if precision == "bfloat16" else (x, centers)
    scores, scale = _scores(*represented)
    ordered = np.sort(scores, axis=1)
    np.testing.assert_allclose(margins, ordered[:, 1] - ordered[:, 0], rtol=0, atol=3e-6 * scale)
    np.testing.assert_allclose(margins, np.asarray(dense), rtol=0, atol=6e-6 * scale)
    assert np.mean(labels == np.asarray(dense_labels)) >= 0.999
    assert float(evaluated) == n * n_cells + n * k


@pytest.mark.gpu
def test_second_scan_takes_new_batch_sizes_without_new_kernels(metal, monkeypatch):
    from mlxlearn._kernels import o_means

    _scan("tiled")
    rng = np.random.default_rng(41)
    x, centers = _mixture(rng, 300, 500, 24)
    cells = _cells(metal, centers, 8)
    kernel, templates = o_means._tiled_scan_second_kernel(), []

    def recording(**arguments):
        templates.append(tuple(arguments["template"]))
        return kernel(**arguments)

    monkeypatch.setattr(o_means, "_tiled_scan_second_kernel", lambda: recording)
    for rows in (300, 299, 65, 1):
        labels, _, _, margins, _ = _device(metal, x[:rows], centers, cells, 4, scan="tiled")
        assert len(labels) == len(margins) == rows
    assert len(templates) == 4 and len(set(templates)) == 1
    # The plain scan is the source it was before: the variant replaces its reduction only.
    assert o_means._TILED_SCAN_SECOND != o_means._TILED_SCAN
    shared = o_means._TILED_SCAN.index(o_means._SCAN_RUNNING)
    assert o_means._TILED_SCAN_SECOND[:shared] == o_means._TILED_SCAN[:shared]
    for marker in (o_means._SCAN_RUNNING, o_means._SCAN_BLOCKS, o_means._SCAN_REDUCTION):
        assert o_means._TILED_SCAN.count(marker) == 1


def _reroute_case(seed, n, k, d, rows, *, weighted):
    """Closing rows with every kind of entry: counted rows, uncounted ones, rows that follow splits, and ties."""
    from mlxlearn._kernels.o_means import UNCOUNTED

    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, d)).astype(np.float32)
    centers = rng.normal(size=(k, d)).astype(np.float32)
    centers[k - 1] = centers[0]  # equal distances: the lower index wins
    order = rng.permutation(n)[:rows].astype(np.int32)
    held = rng.integers(0, k, size=rows).astype(np.uint32)
    stale = rng.random(rows) < 0.2
    # A stale row is part of no sum and was found a centroid; the others are held where they were counted.
    labels = np.where(stale, rng.integers(0, k, size=rows), held).astype(np.uint32)
    counted = np.where(stale, UNCOUNTED, held).astype(np.uint32)
    splits, moved_at = _random_splits(rng, k, np.sort(rng.choice(np.arange(1, rows + 1), size=min(rows, 9),
                                                                  replace=False)))
    # Two last splits between the duplicates, from either side.
    splits += [(rows + 1, {0: k - 1}), (rows + 2, {k - 1: 0})]
    moved_at[k - 1], moved_at[0] = rows + 1, rows + 2
    # A row follows the splits after its assignment; a stale row and some others follow none.
    end = rows + 2
    since = np.where(stale | (rng.random(rows) < 0.3), end, np.arange(rows)).astype(np.int32)
    if rows > 3:
        # A tie that keeps centroid 0, a tie that leaves its duplicate for it, and a row that follows nothing.
        counted[:3] = labels[:3] = (0, k - 1, 1)
        since[:3] = (rows, rows + 1, end)
    weights = rng.uniform(0.35, 1.0, size=rows).astype(np.float32) if weighted else None
    return data, centers, order, counted, labels, since, (splits, moved_at), weights


@pytest.mark.gpu
@pytest.mark.parametrize("n,k,d,rows", [(4, 2, 1, 1), (40, 5, 31, 40), (700, 17, 96, 520), (300, 9, 200, 300),
                                        (2000, 64, 33, 1500)])
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
@pytest.mark.parametrize("weighted", [False, True])
def test_reroute_moves_only_the_rows_whose_centroid_changed(metal, n, k, d, rows, precision, weighted):
    from mlxlearn._kernels.o_means import UNCOUNTED, reroute_stats

    data, centers, order, counted, labels, since, (splits, moved_at), weights = _reroute_case(
        n + k + d, n, k, d, rows, weighted=weighted)
    half = precision == "bfloat16"
    moved, routed = (np.asarray(value) for value in reroute_stats(
        metal.array(data), metal.array(order), metal.array(counted), metal.array(labels), metal.array(since),
        _split_table(k, splits, moved_at), metal.array(centers),
        None if weights is None else metal.array(weights), half=half))
    seen = (_bf16(data[order]) if half else data[order]).astype(np.float64)
    positions = centers.astype(np.float64)
    # Float32 sums may order two distances that float64 holds a rounding apart.
    walks = [_follow_splits(seen[row], labels[row], since[row], splits, moved_at, positions, margin=1e-5)
             for row in range(rows)]
    expected, decided = np.array([walk[0] for walk in walks]), np.array([walk[2] for walk in walks])
    hops = np.array([len(walk[1]) for walk in walks])
    assert decided.sum() >= rows - 2
    np.testing.assert_array_equal(routed[decided], expected[decided])
    assert routed.dtype == np.uint32
    assert (routed[since == rows + 2] == labels[since == rows + 2]).all()
    if rows > 3:
        assert routed[0] == 0 and routed[1] == 0 and routed[2] == 1
    if rows > 200:
        # Rows that follow several splits, and rows that end beyond the first one they follow.
        beyond = [row for row, (final, met, _) in enumerate(walks) if final not in (labels[row], *met[:1])]
        assert (hops >= 2).any() and len(beyond) >= 3
    # A row that changed centroid arrives with its offset from the new centroid
    # and, if it was counted, leaves with its offset from the old one.
    weight = np.ones(rows) if weights is None else weights.astype(np.float64)
    arriving = routed != counted
    leaving = arriving & (counted != UNCOUNTED)
    expected_moved = np.zeros((k, d))
    np.add.at(expected_moved, routed[arriving], weight[arriving, None] * (seen[arriving] - positions[routed[arriving]]))
    np.add.at(expected_moved, counted[leaving], -weight[leaving, None] * (seen[leaving] - positions[counted[leaving]]))
    scale = np.abs(seen).max() + np.abs(positions).max()
    np.testing.assert_allclose(moved, expected_moved, rtol=1e-5, atol=1e-5 * scale * max(1, arriving.sum()) ** 0.5)
    untouched = np.setdiff1d(np.arange(k), np.concatenate([routed[arriving], counted[leaving]]))
    assert not moved[untouched].any()
    # With the weight each centroid holds, that gives the sums of the rows under their final labels.
    was = counted != UNCOUNTED
    before_sums, before_weight, after_sums, held = np.zeros((k, d)), np.zeros(k), np.zeros((k, d)), np.zeros(k)
    np.add.at(before_sums, counted[was], weight[was, None] * seen[was])
    np.add.at(before_weight, counted[was], weight[was])
    np.add.at(after_sums, routed, weight[:, None] * seen)
    np.add.at(held, routed, weight)
    corrected = before_sums + moved.astype(np.float64) + positions * (held - before_weight)[:, None]
    np.testing.assert_allclose(corrected, after_sums, rtol=1e-5, atol=1e-5 * scale * max(1, rows) ** 0.5)


@pytest.mark.gpu
def test_reroute_reads_no_row_that_stays_and_takes_any_number_of_rows(metal, monkeypatch):
    from mlxlearn._kernels import o_means
    from mlxlearn._kernels.o_means import reroute_stats

    data, centers, order, counted, labels, since, (splits, moved_at), weights = _reroute_case(
        3, 900, 12, 40, 700, weighted=True)
    table = _split_table(12, splits, moved_at)
    arrays = [metal.array(value) for value in (data, order, counted, labels, since)] + [
        table, metal.array(centers), metal.array(weights)]
    whole = [np.asarray(value) for value in reroute_stats(*arrays)]
    # Rows that are held where they were counted and follow no split move
    # nothing, whatever their coordinates.
    held = metal.array(np.where(counted == o_means.UNCOUNTED, 0, counted).astype(np.uint32))
    stay = [arrays[0] * np.float32("nan"), arrays[1], held, held, metal.full((700,), 702, dtype=metal.int32),
            *arrays[5:]]
    moved, routed = (np.asarray(value) for value in reroute_stats(*stay))
    assert not moved.any()
    np.testing.assert_array_equal(routed, np.asarray(held))
    # So do rows whose centroid was never split.
    stay[4], stay[5] = arrays[4], _split_table(12, [], moved_at)
    moved, routed = (np.asarray(value) for value in reroute_stats(*stay))
    assert not moved.any()
    np.testing.assert_array_equal(routed, np.asarray(held))
    # The numbers of rows and of splits are passed as data, not as template
    # values: no count compiles a kernel of its own, and long inputs go in
    # parts. (MLX binds an input of fewer than eight elements in another way,
    # so a part that short has its variant.)
    kernel, templates = o_means._kernel("reroute"), []

    def recording(**arguments):
        templates.append(tuple(arguments["template"]))
        return kernel(**arguments)

    monkeypatch.setattr(o_means, "_kernel", lambda name: recording)
    # MLX takes grids below 2**31 threads, and a call uses 32 per row.
    assert o_means._REROUTE_ROWS * 32 < 2**31
    monkeypatch.setattr(o_means, "_REROUTE_ROWS", 256)
    parts = [np.asarray(value) for value in reroute_stats(*arrays)]
    assert len(templates) == 3 and len(set(templates)) == 1
    np.testing.assert_array_equal(parts[1], whole[1])
    np.testing.assert_allclose(parts[0], whole[0], rtol=1e-5, atol=1e-4)
    for rows in (1, 65):
        cut = [arrays[0]] + [value[:rows] for value in arrays[1:5]] + [
            _split_table(12, splits[:rows % 4], moved_at), arrays[6], arrays[7][:rows]]
        assert reroute_stats(*cut)[1].shape == (rows,)
    assert len(set(templates)) == 1
    empty = reroute_stats(arrays[0], *(value[:0] for value in arrays[1:5]), table, arrays[6])
    assert empty[1].shape == (0,) and empty[0].shape == (12, 40) and not np.asarray(empty[0]).any()


@pytest.mark.gpu
@pytest.mark.parametrize("half", [False, True])
def test_reroute_takes_splits_at_consecutive_times_and_the_lower_index_at_a_tie(metal, half):
    from mlxlearn._kernels.e_means import split_table
    from mlxlearn._kernels.o_means import reroute_stats

    # One feature. Centroid 0 at 0 is split three times in a row: by centroid
    # 1 at -64, by centroid 2 at 16 and by centroid 3, which sits at 0 too.
    # Centroid 5 at 32 is split by centroid 4, which sits at 32 too, and
    # centroid 4 is split right afterwards by centroid 6 at 48.
    centers = np.array([[0.0], [-64.0], [16.0], [0.0], [32.0], [32.0], [48.0]], np.float32)
    table = split_table(7, donors=[0, 0, 0, 5, 4], children=[1, 2, 3, 4, 6], times=[11, 12, 13, 11, 12])
    rows = np.array([[1.0], [12.0], [-40.0], [31.0], [44.0], [44.0], [44.0], [12.0], [12.0]], np.float32)
    labels = np.array([0, 0, 0, 5, 5, 4, 4, 0, 0], np.uint32)
    since = np.array([3, 3, 3, 3, 3, 3, 12, 12, 11], np.int32)
    moved, routed = reroute_stats(metal.array(rows), metal.arange(9, dtype=metal.int32), metal.array(labels),
                                  metal.array(labels), metal.array(since), table, metal.array(centers), half=half)
    # Row 0 stays through all three splits of centroid 0: at the tie with
    # centroid 3 the lower index keeps it. Row 1 passes the first split and
    # takes the one right after it. Row 2 goes to centroid 1, which is not
    # split again. Row 3 is at centroid 5 when centroid 4 takes a half at the
    # same position: the lower index has it. Row 4 goes the same way and then
    # follows the split of the centroid it went to. Row 5 takes that split
    # from centroid 4 itself; row 6 was assigned after it and stays. Row 7 was
    # assigned after the first two splits of centroid 0 and meets the tie
    # alone; row 8 was assigned at the time of the first and takes the second.
    assert np.asarray(routed).tolist() == [0, 2, 1, 4, 6, 6, 4, 0, 2]
    expected = np.zeros((7, 1))
    for row, (was, now) in enumerate(zip(labels.tolist(), np.asarray(routed).tolist(), strict=True)):
        if was != now:
            expected[now] += rows[row] - centers[now]
            expected[was] -= rows[row] - centers[was]
    np.testing.assert_allclose(np.asarray(moved), expected, rtol=0, atol=1e-6)


@pytest.mark.gpu
def test_reroute_checks_its_operands(metal):
    from mlxlearn._kernels.o_means import reroute_stats

    data, centers, order, counted, labels, since, (splits, moved_at), weights = _reroute_case(
        5, 60, 6, 8, 50, weighted=True)
    table = _split_table(6, splits, moved_at)
    arrays = [metal.array(value) for value in (data, order, counted, labels, since)] + [
        table, metal.array(centers), metal.array(weights)]
    with pytest.raises(ValueError, match="uint32"):
        reroute_stats(arrays[0], arrays[1], arrays[2].astype(metal.int32), *arrays[3:])
    with pytest.raises(ValueError, match="one entry per closing row"):
        reroute_stats(*arrays[:4], arrays[4][:-1], *arrays[5:])
    with pytest.raises(ValueError, match="one entry per closing row"):
        reroute_stats(*arrays[:7], arrays[7][:-1])
    with pytest.raises(ValueError, match="same number of columns"):
        reroute_stats(*arrays[:6], arrays[6][:, :-1], arrays[7])
    with pytest.raises(ValueError, match="float32 matrices"):
        reroute_stats(arrays[0].astype(metal.bfloat16), *arrays[1:])
    with pytest.raises(ValueError, match="one offset per centroid"):
        reroute_stats(*arrays[:5], _split_table(4, [], moved_at), metal.array(np.tile(centers, (2, 1))), arrays[7])
    with pytest.raises(ValueError, match="uint32 children"):
        reroute_stats(*arrays[:5], table._replace(children=table.children.astype(metal.int32)), *arrays[6:])


def _reference_plan(removal, usage, lengths):
    """Donors and the centroids that move onto them, as the reference pairs them."""
    removal, usage = removal.astype(np.float64), usage.astype(np.float64)
    candidates = np.flatnonzero((removal <= 0) | (removal < REMOVAL_THRESHOLD * np.median(removal)))
    if len(candidates) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    kept = candidates[np.argsort(removal[candidates], kind="stable")]
    donors = usage > 0
    donors[kept] = False
    donors = np.flatnonzero(donors)
    donors = donors[np.argsort(-lengths[donors].astype(np.float32), kind="stable")]
    number = min(len(kept), len(donors))
    return donors[:number], kept[:number]


def _nearest(points, centres):
    return ((points[:, None, :] - centres[None, :, :]) ** 2).sum(2).argmin(1)


def _oracle_fit(x, init, axes, *, seed, passes, batch, peak, n_cells, n_probe, recency, bounds,
                init_mass=2**-16, cell_steps=None):
    """Float64 o-means with cost-based revival.

    Cells, the search of the probed cells and of the best match's split links,
    margins, statistics, EMA, moves, links, and the closing mean. The closing
    looks at every closing row by itself: the rows of the whole fit, weighted
    by recency, below two epochs, and the rows of the last pass otherwise. A
    row whose centroid was moved onto a donor afterwards is assigned again to
    the final centroids, with the search of the probed cells once every
    centroid is filed again under its nearest cell centre, and no links. A
    row whose centroid was split afterwards follows the splits in turn, at
    each one to the nearer of its centroid and the one that took the other
    half (``_follow_splits``). With ``cell_steps`` only that many leading
    batches search through the cells; everything after them, the closing
    included, searches every centroid, as a fit does that ``auto`` returns to
    the full search. Returns
    the EMA centroids, the closing means, the final labels of the last pass by
    row (-1 for rows it did not visit), the number of moves, and the closing
    rows with their weights and final labels and the counts of each kind.
    """
    x = x.astype(np.float64)
    n, (k, d) = len(x), init.shape
    centers, mass = init.astype(np.float64).copy(), np.full(k, init_mass)
    long_axis, removal, axes = np.zeros((k, d)), np.zeros(k), axes.astype(np.float64).copy()
    child = np.full(k, -1, dtype=np.int64)
    cell_rng = np.random.RandomState((seed * 7919 + 17) % 2**32)
    total_steps, total_rows = sum(math.ceil(rows / batch) for rows in passes), sum(passes)
    rebuild_every = max(5, math.ceil(math.ceil(n / batch) / 2))
    lower, upper = bounds
    centres = cell = None
    since = rows_done = step = moves = 0
    seen, assigned, weights, splits, moved_at = [], [], [], [], np.full(k, -1)
    for epoch, rows in enumerate(passes):
        order = np.random.RandomState(epoch_seed(seed, epoch, distinct=True)).permutation(n)[:rows]
        for start in range(0, rows, batch):
            index = order[start:start + batch]
            rows_x = x[index]
            first_pass = rows_done < n
            if centres is None or since >= (5 if first_pass else rebuild_every):
                if centres is None:
                    centres, iterations = centers[cell_rng.permutation(k)[:n_cells]].copy(), 4
                else:
                    iterations = 0 if first_pass else 2
                for _ in range(iterations):
                    cell = _nearest(centers, centres)
                    for g in range(n_cells):
                        if np.any(cell == g):
                            centres[g] = centers[cell == g].mean(0)
                cell = _nearest(centers, centres)
                child[:] = -1
                since = 0
            since += 1
            coarse = (centres ** 2).sum(1)[None, :] - 2 * rows_x @ centres.T
            coarse[:, np.bincount(cell, minlength=n_cells) == 0] = np.inf
            probed = n_probe if cell_steps is None or step < cell_steps else n_cells
            probes = np.argsort(coarse, axis=1, kind="stable")[:, :probed]
            scores = (centers ** 2).sum(1)[None, :] - 2 * rows_x @ centers.T
            labels, margins = _linked_margins(scores, cell, probes, child)
            rows_done += len(index)
            sums, counts = np.zeros((k, d)), np.bincount(labels, minlength=k).astype(np.float64)
            np.add.at(sums, labels, rows_x)
            y = rows_x - centers[labels]
            projection = (y * axes[labels]).sum(1, keepdims=True)
            axis_sums, costs = np.zeros((k, d)), np.zeros(k)
            np.add.at(axis_sums, labels, projection * y)
            np.add.at(costs, labels, np.where(np.isfinite(margins), margins, 0.0))
            final = epoch == len(passes) - 1
            omega = math.exp(-(total_rows - rows_done) / n) if recency else 1.0 if final else None
            if omega is not None:
                seen.extend(index)
                assigned.extend(labels)
                weights.extend([omega] * len(index))
            alpha = peak * (0.1 + 0.9 * (1 + math.cos(math.pi * step / total_steps)) / 2)
            updated = (1 - alpha) * mass + alpha * counts
            hit = (counts > 0) & (updated > 0)
            centers[hit] = ((1 - alpha) * mass[hit, None] * centers[hit] + alpha * sums[hit]) / updated[hit, None]
            mass = updated
            long_axis = (1 - alpha) * long_axis + alpha * axis_sums
            removal = (1 - alpha) * removal + alpha * costs
            lengths = np.linalg.norm(long_axis, axis=1)
            axes = np.where(lengths[:, None] > 0, long_axis / np.where(lengths > 0, lengths, 1)[:, None], axes)
            if (step + 1) % 5 == 0:
                source, target = _reference_plan(removal, mass, lengths)
                if len(source):
                    spread = np.sqrt(2 * lengths[source] / (math.pi * mass[source]))
                    offset = spread[:, None] * axes[source]
                    origin = centers[source].copy()
                    centers[source] = np.clip(origin - offset, lower, upper)
                    centers[target] = np.clip(origin + offset, lower, upper)
                    for values in (mass, long_axis, removal):
                        values[source] /= 2
                        values[target] = values[source]
                    axes[target] = axes[source]
                    # The moved centroid takes over the donor's earlier link.
                    child[target], child[source] = child[source].copy(), target
                    moves += len(source)
                    if omega is not None:
                        splits.append((len(seen), dict(zip(source.tolist(), target.tolist(), strict=True))))
                        moved_at[target] = len(seen)
            step += 1
    routed = np.array(assigned)
    kinds = {"stale": 0, "followed": 0, "switched": 0, "expired": 0, "chained": 0, "beyond_first": 0,
             "stale_not_nearest": 0}
    cell = _nearest(centers, centres)
    occupied = np.bincount(cell, minlength=n_cells) > 0
    unlinked = np.full(k, -1, dtype=np.int64)
    for rank, (row, label) in enumerate(zip(seen, assigned, strict=True)):
        if rank < moved_at[label]:
            point = x[row][None, :]
            coarse = (centres ** 2).sum(1)[None, :] - 2 * point @ centres.T
            coarse[:, ~occupied] = np.inf
            probes = np.argsort(coarse, axis=1, kind="stable")[:, :n_probe if cell_steps is None else n_cells]
            scores = (centers ** 2).sum(1)[None, :] - 2 * point @ centers.T
            routed[rank] = _linked_margins(scores, cell, probes, unlinked)[0][0]
            kinds["stale"] += 1
            kinds["stale_not_nearest"] += routed[rank] != np.argmin(((x[row] - centers) ** 2).sum(1))
            continue
        routed[rank], met, _ = _follow_splits(x[row], label, rank, splits, moved_at, centers)
        later = [moved_at[halves[label]] == time for time, halves in splits if time > rank and label in halves]
        kinds["followed"] += bool(met)
        kinds["switched"] += routed[rank] != label
        kinds["chained"] += len(met) > 1
        # The first later split's other half moved again: the row passes over it.
        kinds["expired"] += bool(later) and not later[0]
        # Rows that the first later split alone would leave at another centroid.
        first = _follow_splits(x[row], label, rank, [s for s in splits if s[0] > rank and label in s[1]][:1],
                               moved_at, centers)[0]
        kinds["beyond_first"] += routed[rank] != first
    rows_seen, weights = np.array(seen), np.array(weights)
    closing = centers.copy()
    for centroid in range(k):
        members = routed == centroid
        weight = weights[members].sum()
        if weight > (1e-3 if recency else 0):
            closing[centroid] = (weights[members, None] * x[rows_seen[members]]).sum(0) / weight
    kinds["split_again"] = sum(sum(c in halves for _, halves in splits) > 1 for c in range(k))
    kinds["without_rows"] = k - len(np.unique(routed))
    kinds["window_moves"] = sum(len(halves) for _, halves in splits)
    moving = np.full(n, -1)
    moving[rows_seen[len(seen) - passes[-1]:]] = routed[len(seen) - passes[-1]:]
    return centers, closing, moving, moves, (rows_seen, weights, routed, kinds)


def _blobs(seed, *, rows=320, blobs=8, d=6, spread=6.0):
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(blobs, d)) * spread
    member = rng.integers(0, blobs, size=rows)
    return (means[member] + rng.normal(size=(rows, d))).astype(np.float32), member


def _oracle_case(metal, passes, recency, n_probe, n_cells=4):
    """Rows, initial centroids and the float64 fit of the whole-fit comparisons."""
    # Twelve close blobs and sixteen centroids, all of which start in three of
    # the blobs: revival has to move them, and keeps moving some to the end.
    x, member = _blobs(17, blobs=12, spread=3.0)
    k, d, seed = 16, x.shape[1], 23
    init = x[np.flatnonzero(member < 3)[:k]].copy()
    drawn = metal.random.normal((k, d), key=metal.random.key(seed))
    axes = np.asarray(drawn).astype(np.float64)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    bounds = (np.minimum(x.min(0), init.min(0)), np.maximum(x.max(0), init.max(0)))
    expected = _oracle_fit(x, init, axes, seed=seed, passes=passes, batch=16, peak=0.3, n_cells=n_cells,
                           n_probe=n_probe, recency=recency, bounds=bounds)
    options = {"n_clusters": k, "init": init, "batch_size": 16, "alpha0": 0.3, "random_state": seed,
               "revival": "cost", "n_cells": n_cells, "n_probe": n_probe, "compute_labels": False}
    return x, expected, options


@pytest.mark.gpu
@pytest.mark.parametrize("assignment,n_probe", [("two_level", 4), ("dense", 4), ("two_level", 2)])
@pytest.mark.parametrize("epochs,passes,recency", [
    (1.5, [160, 320], True),
    (2.5, [320, 160, 320], False),
    (0.5, [160], True),
])
def test_training_with_cost_revival_matches_independent_double_oracle(
        metal, assignment, n_probe, epochs, passes, recency):
    from mlxlearn.cluster import OMeans

    # With every cell probed the two-level search is a full search.
    x, expected, options = _oracle_case(metal, passes, recency, n_probe)
    model = OMeans(max_iter=epochs, assignment=assignment, **options)
    result = model.train_device(model.prepare_device(x), capture_assignments=True)
    rows, weights, routed, kinds = expected[4]
    assert expected[3] >= 6 and kinds["window_moves"] >= 3
    # The closing rows hold stale rows, rows that stay with a split centroid
    # and rows that leave it.
    assert kinds["stale"] and 0 < kinds["switched"] < kinds["followed"]
    if len(passes) < 3:
        # Where the closing rows are those of the whole fit, rows follow more
        # than one split and end where the first one alone would not leave them.
        assert kinds["chained"] and kinds["beyond_first"]
    assert int(result.split_count.item()) == expected[3]
    np.testing.assert_array_equal(np.asarray(result.assignments), expected[2])
    np.testing.assert_allclose(np.asarray(result.ema_centers), expected[0], rtol=3e-5, atol=3e-5)
    closing = np.asarray(result.centers)
    np.testing.assert_allclose(closing, expected[1], rtol=3e-5, atol=3e-5)
    # A closing mean is the weighted mean of the rows under their final labels.
    floor = 1e-3 if recency else 0
    for centroid in range(options["n_clusters"]):
        members = routed == centroid
        if weights[members].sum() > floor:
            mean = np.average(x[rows[members]].astype(np.float64), axis=0, weights=weights[members])
            np.testing.assert_allclose(closing[centroid], mean, rtol=3e-5, atol=3e-5)
        else:
            np.testing.assert_array_equal(closing[centroid], np.asarray(result.ema_centers)[centroid])
    assert (len(np.unique(weights)) > 1) == recency
    assert model.recipe_["closing"] == ("recency_weighted" if recency else "last_pass")
    assert model.recipe_["closing_moves"] == "rerouted_rows"
    assert model.recipe_["revival"] == "cost" and model.recipe_["search"] == assignment
    assert model.recipe_["unused_threshold"] is None and model.recipe_["split_epsilon"] is None
    assert model.recipe_["removal_threshold"] == REMOVAL_THRESHOLD
    assert model.recipe_["epoch_seed"] == "distinct_from_initialization"


@pytest.mark.gpu
def test_rows_of_moved_centroids_are_assigned_again_with_the_search_of_the_fit(metal):
    from mlxlearn.cluster import OMeans

    # Two of eight cells probed: the search of the cells places some of the
    # stale rows away from their nearest centroid, and the closing follows it.
    x, expected, options = _oracle_case(metal, [160, 320], True, 2, n_cells=8)
    kinds = expected[4][3]
    assert kinds["stale"] > 100 and kinds["stale_not_nearest"] > 10
    model = OMeans(max_iter=1.5, assignment="two_level", **options)
    result = model.train_device(model.prepare_device(x), capture_assignments=True)
    assert int(result.split_count.item()) == expected[3]
    np.testing.assert_array_equal(np.asarray(result.assignments), expected[2])
    np.testing.assert_allclose(np.asarray(result.centers), expected[1], rtol=3e-5, atol=3e-5)
    # The full search of ``assignment='dense'`` finds the nearest centroid of every stale row.
    dense = _oracle_case(metal, [160, 320], True, 8, n_cells=8)
    assert dense[1][4][3]["stale"] and dense[1][4][3]["stale_not_nearest"] == 0
    model = OMeans(max_iter=1.5, assignment="dense", **dense[2])
    result = model.train_device(model.prepare_device(x), capture_assignments=True)
    np.testing.assert_array_equal(np.asarray(result.assignments), dense[1][2])
    np.testing.assert_allclose(np.asarray(result.centers), dense[1][1], rtol=3e-5, atol=3e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("assignment", ["two_level", "dense"])
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_closing_compiles_nothing_for_the_number_of_rows_it_assigns_again(metal, monkeypatch, assignment, precision):
    from mlxlearn._kernels import e_means as kernels
    from mlxlearn.cluster import OMeans, _o_means

    # The full search and the BF16 gather are compiled per number of rows. The
    # number of stale rows differs from fit to fit, so the closing must reach
    # those kernels with sizes that recur: training batches or powers of two.
    x, _ = _blobs(11, rows=3000, blobs=40, d=8, spread=3.0)
    sizes = {"gather": [], "search": []}
    gather, search = _o_means.gather_bf16, kernels.assign

    def recording_gather(data, order):
        sizes["gather"].append(order.shape[0])
        return gather(data, order)

    def recording_search(data, centers, **options):
        sizes["search"].append(data.shape[0])
        return search(data, centers, **options)

    monkeypatch.setattr(_o_means, "gather_bf16", recording_gather)
    monkeypatch.setattr(_o_means, "assign", recording_search)
    model = OMeans(96, max_iter=1.5, batch_size=250, random_state=4, revival="cost", n_cells=8, n_probe=3,
                   assignment=assignment, precision=precision, compute_labels=False).fit(x)
    assert model.n_splits_ > 20 and model.recipe_["search"] == assignment
    recurring = {250} | {128 * 2 ** power for power in range(4)}
    assert set(sizes["gather"]) <= recurring and set(sizes["search"]) <= recurring
    # The fit did assign rows again: under the full search in padded calls, counted here.
    if assignment == "dense":
        assert len(sizes["search"]) > 18
    if precision == "bfloat16":
        assert len(sizes["gather"]) >= 18


@pytest.mark.gpu
@pytest.mark.parametrize("stash_bytes", [None, 1])
@pytest.mark.parametrize("epochs,passes,recency", [(1.5, [160, 320], True), (2.5, [320, 160, 320], False)])
def test_closing_does_not_depend_on_how_many_checks_are_kept_at_once(
        metal, monkeypatch, stash_bytes, epochs, passes, recency):
    import mlxlearn.cluster._e_means as module
    from mlxlearn.cluster import OMeans

    # One byte keeps a single revival check on the GPU at a time, so that
    # every check is read back by itself while training runs.
    if stash_bytes is not None:
        monkeypatch.setattr(module, "_CLOSING_STASH_BYTES", stash_bytes)
    x, expected, options = _oracle_case(metal, passes, recency, 2)
    kinds = expected[4][3]
    assert kinds["stale"] and 0 < kinds["switched"] < kinds["followed"]
    if recency:
        # The closing rows of one and a half passes show every case: rows that
        # pass over a split whose other half moved again, rows that follow
        # several splits, a centroid split twice and one left without rows.
        assert kinds["expired"] and kinds["split_again"] and kinds["without_rows"]
        assert kinds["chained"] and kinds["beyond_first"]
    model = OMeans(max_iter=epochs, assignment="two_level", **options)
    result = model.train_device(model.prepare_device(x), capture_assignments=True)
    np.testing.assert_array_equal(np.asarray(result.assignments), expected[2])
    np.testing.assert_allclose(np.asarray(result.centers), expected[1], rtol=3e-5, atol=3e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("epochs", [1.5, 2.5])
def test_a_fit_that_auto_returns_to_the_full_search_closes_with_it(metal, monkeypatch, epochs):
    from mlxlearn.cluster import _o_means
    from mlxlearn.cluster._o_means import OMeans

    # ``auto`` leaves the cells after the first batch here. From then on the
    # margins, and at the end the labels of the stale rows, come from the full
    # search: nothing may still go through the cells the fit started with.
    # Seventy blobs and 96 centroids: centroids still move in the last pass.
    x, _ = _blobs(8, rows=1600, blobs=70, d=6, spread=5.0)
    k, seed, batch = 96, 3, 40
    monkeypatch.setattr(_o_means, "_two_level_device", lambda: True)
    real = _o_means.two_level_assign

    def uneven(*arguments, **options):
        # Report the comparisons of cells so uneven that every row scans most centroids.
        found = real(*arguments, **options)
        return found[:2] + (found[2] * 4,) + found[3:]

    monkeypatch.setattr(_o_means, "two_level_assign", uneven)
    model = OMeans(k, max_iter=epochs, batch_size=batch, n_cells=8, n_probe=2, random_state=seed,
                   revival="cost", compute_labels=False)
    prepared = model.prepare_device(x)
    result = model.train_device(prepared, capture_assignments=True)
    recipe = model.recipe_
    assert recipe["search"] == "two_level" and recipe["search_fallback_step"] == 1
    drawn = metal.random.normal((k, x.shape[1]), key=metal.random.key(prepared.seed))
    axes = np.asarray(drawn).astype(np.float64)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    shared = {"seed": prepared.seed, "passes": recipe["epoch_rows"], "batch": batch, "peak": recipe["alpha0"],
              "n_cells": 8, "n_probe": 2, "recency": epochs < 2, "init_mass": recipe["init_usage"],
              "bounds": tuple(np.asarray(bound).astype(np.float64) for bound in prepared.bounds)}
    expected = _oracle_fit(x, np.asarray(prepared.initial), axes, cell_steps=1, **shared)
    kinds = expected[4][3]
    assert kinds["stale"] > 20 and kinds["stale_not_nearest"] == 0 and 0 < kinds["switched"] < kinds["followed"]
    assert int(result.split_count.item()) == expected[3]
    np.testing.assert_array_equal(np.asarray(result.assignments), expected[2])
    np.testing.assert_allclose(np.asarray(result.ema_centers), expected[0], rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(np.asarray(result.centers), expected[1], rtol=3e-5, atol=3e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("epochs", [1, 2])
def test_closing_means_stay_exact_for_centroids_with_very_many_rows(metal, epochs):
    from mlxlearn.cluster import OMeans

    # A tight blob far from the origin holds 60% of two million rows. Its
    # centroid is counted for over a million closing rows, and rows of the
    # other centroids move while it is. A float32 accumulator that took every
    # row's weight, or every moved coordinate, in turn would be off by a
    # thousandth here: the closing counts batch by batch and moves offsets.
    rng = np.random.default_rng(0)
    n, k = 2_000_000, 16
    tight = rng.random(n) < 0.6
    x = np.where(tight[:, None], 100.0 + 0.05 * rng.normal(size=(n, 2)),
                 60.0 + 5.0 * rng.normal(size=(n, 2))).astype(np.float32)
    model = OMeans(k, max_iter=epochs, random_state=3, revival="cost", assignment="dense", compute_labels=False)
    prepared = model.prepare_device(x)
    result = model.train_device(prepared, capture_assignments=True)
    recipe, batch = model.recipe_, model.recipe_["batch_size"]
    assert int(result.split_count.item()) >= 3
    labels, closing = np.asarray(result.assignments), np.asarray(result.centers).astype(np.float64)
    assert labels.min() >= 0
    order = np.random.RandomState(epoch_seed(prepared.seed, epochs - 1, distinct=True)).permutation(n)
    weight = np.ones(n)
    if recipe["closing"] == "recency_weighted":
        for start in range(0, n, batch):
            rows = order[start:start + batch]
            weight[rows] = math.exp(-(n - (start + len(rows))) / n)
    held = np.bincount(labels, weights=weight, minlength=k)
    assert np.bincount(labels, minlength=k).max() > 1_000_000
    for centroid in np.flatnonzero(held > 1e-3):
        members = labels == centroid
        mean = np.average(x[members].astype(np.float64), axis=0, weights=weight[members])
        np.testing.assert_allclose(closing[centroid], mean, rtol=0, atol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
@pytest.mark.parametrize("epochs", [2.5, 2])
def test_dense_cost_revival_from_two_epochs_is_faiss_recipe_e_means(metal, precision, epochs):
    from mlxlearn.cluster import EMeans, OMeans

    x, member = _blobs(17, blobs=12, spread=3.0)
    init = x[np.flatnonzero(member < 3)[:16]].copy()
    shared = {"init": init, "max_iter": epochs, "batch_size": 16, "alpha0": 0.3, "random_state": 23,
              "precision": precision, "revival": "cost"}
    reference, model = EMeans(16, recipe="faiss", batch_law="throughput", **shared), OMeans(16, assignment="dense", **shared)
    expected, actual = reference.fit(x), model.fit(x)
    assert expected.n_splits_ >= 6 and actual.n_splits_ == expected.n_splits_
    np.testing.assert_allclose(actual.ema_centers_, expected.ema_centers_, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(actual.cluster_centers_, expected.cluster_centers_, rtol=3e-5, atol=3e-5)
    np.testing.assert_array_equal(actual.labels_, expected.labels_)
    # The closing is e-means': the labels its means are taken over are the same.
    captured = [np.asarray(m.train_device(m.prepare_device(x), capture_assignments=True).assignments)
                for m in (reference, model)]
    np.testing.assert_array_equal(captured[1], captured[0])
    # Centroids moved during the last pass, and none of the others returns its EMA position.
    assert (actual.cluster_centers_ != actual.ema_centers_).any(axis=1).sum() >= 14


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
@pytest.mark.parametrize("assignment", ["two_level", "dense"])
def test_one_pass_closes_with_the_weighted_mean_of_the_rows_under_the_captured_labels(
        metal, precision, assignment):
    from mlxlearn.cluster import OMeans

    # A single pass captures the final label of every row, so the closing means
    # can be formed again on the host from the rows as the fit saw them (BF16
    # operands sum the rounded rows), whatever the search decided. A row that
    # was moved between two centroids' sums must have left with the coordinates
    # and the weight it came with.
    x, _ = _blobs(21, rows=600, blobs=20, d=8, spread=3.0)
    n, k, batch = len(x), 40, 30
    model = OMeans(k, max_iter=1, batch_size=batch, random_state=7, revival="cost", n_cells=4, n_probe=2,
                   assignment=assignment, precision=precision, compute_labels=False)
    prepared = model.prepare_device(x)
    result = model.train_device(prepared, capture_assignments=True)
    labels, closing = np.asarray(result.assignments), np.asarray(result.centers)
    assert int(result.split_count.item()) >= 10 and labels.min() >= 0
    order = np.random.RandomState(epoch_seed(prepared.seed, 0, distinct=True)).permutation(n)
    weight = np.empty(n)
    for start in range(0, n, batch):
        rows = order[start:start + batch]
        weight[rows] = math.exp(-(n - (start + len(rows))) / n)
    seen = (_bf16(x) if precision == "bfloat16" else x).astype(np.float64)
    moved = 0
    for centroid in range(k):
        members = labels == centroid
        if weight[members].sum() > 1e-3:
            mean = np.average(seen[members], axis=0, weights=weight[members])
            np.testing.assert_allclose(closing[centroid], mean, rtol=3e-5, atol=3e-5)
            moved += 1
        else:
            np.testing.assert_array_equal(closing[centroid], np.asarray(result.ema_centers)[centroid])
    assert moved >= k // 2
    if precision == "bfloat16":
        # The rounded rows differ from the float32 ones by far more than the tolerance.
        assert np.abs(seen - x).max() > 1e-3


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_closing_compares_rows_with_the_float32_positions_of_the_centroids(metal, monkeypatch, precision):
    from mlxlearn.cluster import OMeans, _o_means

    # The walk down the splits compares the rows, in the precision of their
    # batch, with the running float32 positions: not with their BF16 values.
    x, _, options = _oracle_case(metal, [160, 320], True, 2)
    walked, halves, route = [], [], _o_means.reroute_stats

    def recording(data, order, counted, labels, since, splits, centers, weights=None, *, half=False):
        walked.append(np.array(centers))
        halves.append(half)
        return route(data, order, counted, labels, since, splits, centers, weights, half=half)

    monkeypatch.setattr(_o_means, "reroute_stats", recording)
    model = OMeans(max_iter=1.5, assignment="two_level", precision=precision, **options)
    result = model.train_device(model.prepare_device(x))
    assert len(walked) == 1 and halves == [precision == "bfloat16"]
    running = np.asarray(result.ema_centers)
    assert walked[0].dtype == np.float32 and (running != _bf16(running)).any()
    np.testing.assert_array_equal(walked[0], running)


@pytest.mark.gpu
def test_a_last_pass_without_moves_closes_as_the_mass_rule_does(metal):
    from mlxlearn.cluster import OMeans

    # Four tight blobs and four centroids, one in each: nothing is cheap to remove.
    rng = np.random.default_rng(3)
    means = np.array([[0, 0, 0], [40, 0, 0], [0, 40, 0], [0, 0, 40]], np.float32)
    member = rng.integers(0, 4, size=400)
    x = means[member] + rng.normal(size=(400, 3)).astype(np.float32)
    options = {"init": means + 1, "batch_size": 20, "random_state": 1, "assignment": "dense",
               "compute_labels": False}
    for epochs in (1, 2):
        cost = OMeans(4, max_iter=epochs, revival="cost", **options).fit(x)
        mass = OMeans(4, max_iter=epochs, unused_threshold=0, **options).fit(x)
        assert cost.n_splits_ == 0
        # Only the pass order differs between the two, and here every row has one blob to go to.
        np.testing.assert_allclose(cost.cluster_centers_, mass.cluster_centers_, rtol=1e-2, atol=5e-2)
        for blob in range(4):
            np.testing.assert_allclose(cost.cluster_centers_[blob], x[member == blob].mean(0), atol=0.15)


@pytest.mark.gpu
@pytest.mark.parametrize("assignment,options", [("dense", {}), ("two_level", {"n_cells": 32, "n_probe": 8})])
def test_closing_means_repair_the_running_positions_when_most_centroids_move(metal, assignment, options):
    from mlxlearn.cluster import OMeans

    # More centroids than separated clusters: in a single pass most centroids
    # are moved or split, many of them shortly before the end, and the running
    # positions of those are poor. The closing means are taken over the rows
    # each centroid holds at the end and must not inherit that.
    rng = np.random.default_rng(1)
    means = rng.normal(size=(1500, 32)).astype(np.float32) * 3
    x = means[rng.integers(0, 1500, size=110_000)] + rng.normal(size=(110_000, 32)).astype(np.float32)
    train, test = x[:100_000], x[100_000:].astype(np.float64)

    def error(centers):
        centers = centers.astype(np.float64)
        distance = (test * test).sum(1)[:, None] - 2 * test @ centers.T + (centers * centers).sum(1)[None]
        return float(distance.min(1).mean())

    shared = {"max_iter": 1, "random_state": 4, "compute_labels": False, "assignment": assignment, **options}
    model = OMeans(2048, revival="cost", **shared).fit(train)
    assert model.n_splits_ > 2048 and model.recipe_["closing"] == "recency_weighted"
    assert error(model.cluster_centers_) < 0.95 * error(model.ema_centers_)
    assert error(model.cluster_centers_) < 0.97 * error(OMeans(2048, **shared).fit(train).cluster_centers_)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
@pytest.mark.parametrize("assignment", ["two_level", "dense"])
@pytest.mark.parametrize("epochs", [1, 3])
def test_cost_revival_separates_blobs_that_mass_revival_leaves_merged(metal, precision, assignment, epochs):
    from mlxlearn.cluster import OMeans

    # Forty separated blobs and forty centroids drawn from the rows: some blobs
    # start with several centroids and others with none. No centroid is short
    # of mass, so the mass rule has nothing to revive.
    rng = np.random.default_rng(0)
    means = rng.normal(size=(40, 16)).astype(np.float32) * 6
    x = means[rng.integers(0, 40, size=20000)] + rng.normal(size=(20000, 16)).astype(np.float32)
    scores = {}
    for revival in ("mass", "cost"):
        model = OMeans(40, max_iter=epochs, random_state=5, revival=revival, precision=precision,
                       assignment=assignment, n_cells=8, n_probe=4).fit(x)
        assert np.isfinite(model.cluster_centers_).all()
        assert model.recipe_["revival"] == revival and model.recipe_["search"] == assignment
        scores[revival] = -model.score(x) / len(x)
        if revival == "cost":
            assert model.n_splits_ > 0
    assert scores["cost"] < 0.75 * scores["mass"]


@pytest.mark.gpu
@pytest.mark.parametrize("epochs", [1.5, 2])
def test_cost_revival_is_repeatable_and_keeps_centroids_inside_the_data_range(metal, epochs):
    from mlxlearn.cluster import OMeans

    x, _ = _blobs(3, rows=600, blobs=12, d=6)
    options = {"n_clusters": 24, "max_iter": epochs, "batch_size": 30, "random_state": 0,
               "revival": "cost", "n_cells": 4, "n_probe": 2, "assignment": "two_level",
               "compute_labels": False}
    first, second = OMeans(**options).fit(x), OMeans(**options).fit(x)
    # Batch sums are float32 atomics, so repeated fits agree to rounding only.
    np.testing.assert_allclose(first.cluster_centers_, second.cluster_centers_, rtol=1e-4, atol=1e-4)
    assert first.n_splits_ == second.n_splits_ > 0
    for centers in (first.cluster_centers_, first.ema_centers_):
        assert (centers >= x.min(0) - 1e-6).all() and (centers <= x.max(0) + 1e-6).all()
    assert first.iteration_stats_[-1]["splits"] == first.n_splits_


@pytest.mark.gpu
def test_moved_centroids_are_reached_through_links_until_the_cells_are_rebuilt(metal):
    from mlxlearn._kernels.o_means import record_splits
    from mlxlearn.cluster._e_means import removal_plan, revive_by_cost

    rng = np.random.default_rng(5)
    n, k, d, n_cells, n_probe = 6000, 2048, 48, 32, 3
    x, centers = _mixture(rng, n, k, d)
    cells = _cells(metal, centers, n_cells)
    # A revival check: the first 150 centroids cost nothing to remove and move
    # onto the donors with the longest axes, which split along them.
    removal = rng.gamma(2.0, 1.0, k).astype(np.float32) + 1
    removal[:150] = 0
    long_axis = rng.normal(size=(k, d)).astype(np.float32) * rng.gamma(2.0, 1.0, k)[:, None].astype(np.float32)
    lengths = np.linalg.norm(long_axis, axis=1).astype(np.float32)
    axes = (long_axis / lengths[:, None]).astype(np.float32)
    mass = np.full(k, 40, np.float32)
    plan = removal_plan(metal.array(removal), metal.array(mass), metal.array(lengths))
    bounds = (metal.array(np.minimum(x.min(0), centers.min(0)) - 5),
              metal.array(np.maximum(x.max(0), centers.max(0)) + 5))
    moved = np.asarray(revive_by_cost(metal.array(centers), metal.array(mass), metal.array(long_axis),
                                      metal.array(removal), metal.array(axes), metal.array(lengths),
                                      plan, bounds)[0])
    child = np.asarray(record_splits(metal.full((k,), -1, dtype=metal.int32), plan))
    source, target = _reference_plan(removal, mass, lengths)
    np.testing.assert_array_equal(np.sort(target), np.arange(150))
    np.testing.assert_array_equal(child[source], target)       # a donor points at the centroid moved onto it
    np.testing.assert_array_equal(child[target], np.full(150, -1))
    assert (np.delete(child, np.concatenate([source, target])) == -1).all()
    # Rows next to the moved centroids: those are still filed in their old cells.
    near = moved[target[rng.integers(0, 150, n)]] + rng.normal(size=(n, d)).astype(np.float32) * 0.05
    linked, _, _, margins, probes = _device(metal, near, moved, cells, n_probe, child=child)
    unlinked = _device(metal, near, moved, cells, n_probe)[0]
    scores, scale = _scores(near, moved)
    expected_labels, expected = _linked_margins(scores, _cell_of(cells, k), probes, child)
    assert np.mean(linked == expected_labels) >= 0.995
    np.testing.assert_allclose(margins, expected, rtol=0, atol=3e-6 * scale)
    exact = scores.argmin(1)
    assert np.mean(linked == exact) > np.mean(unlinked == exact) + 0.2
    assert np.isin(linked, target).mean() > 0.5
    # The margin of a row that reached a moved centroid is taken against the
    # donor's half or a nearer centroid of the probed cells: never above the
    # distance to the donor's half.
    reached = np.isin(linked, target) & ~np.isin(unlinked, target)
    donor_of = np.full(k, -1)
    donor_of[target] = source
    rows = np.flatnonzero(reached)
    to_donor = scores[rows, donor_of[linked[rows]]] - scores[rows, linked[rows]]
    assert reached.sum() > 100 and np.all(margins[rows] <= to_donor + 3e-6 * scale)


@pytest.mark.gpu
def test_auto_returns_to_dense_and_keeps_reviving_by_cost(metal, monkeypatch):
    from mlxlearn.cluster import _o_means
    from mlxlearn.cluster._o_means import OMeans

    x, _ = _blobs(8, rows=3000, blobs=30, d=6)
    kwargs = {"n_clusters": 64, "max_iter": 2, "batch_size": 100, "n_cells": 8, "n_probe": 2,
              "random_state": 3, "compute_labels": False, "revival": "cost"}
    monkeypatch.setattr(_o_means, "_two_level_device", lambda: True)
    saving = OMeans(**kwargs).fit(x)
    assert saving.recipe_["search"] == "two_level" and saving.recipe_["search_fallback_step"] is None
    real = _o_means.two_level_assign

    def uneven(*arguments, **options):
        # Report the comparisons of cells so uneven that every row scans most centroids.
        labels, scores, evaluated, margins = real(*arguments, **options)
        return labels, scores, evaluated * 4, margins

    monkeypatch.setattr(_o_means, "two_level_assign", uneven)
    model = OMeans(**kwargs).fit(x)
    assert model.recipe_["search_fallback_step"] == 1
    first, second = model.iteration_stats_
    assert first["search"] == "two_level" and second["search"] == "dense"
    assert second["evaluated_fraction"] == 1.0
    # The full search supplies the margins from the second batch on, before
    # the first revival check: every move of this fit relies on them.
    assert second["splits"] >= first["splits"] > 0
    assert np.isfinite(model.cluster_centers_).all()
    reference = -saving.score(x) / len(x)
    assert -model.score(x) / len(x) < 1.1 * reference


@pytest.mark.gpu
def test_cost_revival_with_one_centroid_and_with_captured_assignments(metal):
    from mlxlearn.cluster import OMeans

    x, _ = _blobs(5, rows=600, blobs=4, d=3)
    for assignment in ("two_level", "dense"):
        single = OMeans(1, max_iter=2, batch_size=50, revival="cost", random_state=2,
                        assignment=assignment).fit(x)
        assert single.n_splits_ == 0
        np.testing.assert_allclose(single.cluster_centers_[0], x.mean(0), rtol=1e-4, atol=1e-4)
    model = OMeans(8, max_iter=1.5, batch_size=50, revival="cost", random_state=2, n_cells=4,
                   n_probe=2, assignment="two_level")
    result = model.train_device(model.prepare_device(x), capture_assignments=True)
    captured = np.asarray(result.assignments)
    assert captured.shape == (600,) and captured.min() >= 0 and captured.max() < 8
    assert np.isfinite(np.asarray(result.centers)).all()
    # With seed 0 the plain pass seed is the seed of the initialization draw:
    # the first batch would be the rows the centroids started from.
    zero = OMeans(8, max_iter=50 / 600, batch_size=50, revival="cost", random_state=0, n_cells=4,
                  n_probe=2, assignment="two_level")
    prepared = zero.prepare_device(x)
    started_from = np.random.RandomState(0).permutation(600)[:8]
    np.testing.assert_array_equal(np.asarray(prepared.initial), x[started_from])
    visited = np.flatnonzero(np.asarray(zero.train_device(prepared, capture_assignments=True).assignments) >= 0)
    assert len(visited) == 50 and not np.isin(started_from, visited).all()
    assert np.isin(started_from, np.random.RandomState(0).permutation(600)[:50]).all()


def test_revival_parameter_is_validated_and_cloned():
    from sklearn.base import clone

    from mlxlearn.cluster import OMeans

    x = np.zeros((8, 2), np.float32)
    with pytest.raises(ValueError, match="revival must be 'mass' or 'cost'"):
        OMeans(2, revival="count").fit(x)
    with pytest.raises(ValueError, match="unused_threshold applies to revival='mass'"):
        OMeans(2, revival="cost", unused_threshold=0.1).fit(x)
    assert OMeans().get_params()["revival"] == "mass"
    assert clone(OMeans(3, revival="cost")).get_params()["revival"] == "cost"


def test_cost_revival_needs_two_probes_under_the_two_level_search(monkeypatch):
    from mlxlearn.cluster import OMeans, _o_means

    def recipe(revival="cost", **options):
        return OMeans(64, revival=revival, **options)._resolve_recipe(n=5000, d=8)

    monkeypatch.setattr(_o_means, "_two_level_device", lambda: True)
    # A row that searches one cell can meet a single centroid, which then has no margin.
    with pytest.raises(ValueError, match="revival='cost' needs n_probe >= 2"):
        recipe(n_cells=8, n_probe=1, assignment="two_level")
    assert recipe(n_cells=8, n_probe=2, assignment="two_level")["search"] == "two_level"
    # ``auto`` takes the full search instead, on every GPU.
    automatic = recipe(n_cells=8, n_probe=1)
    assert (automatic["search"], automatic["search_reason"]) == (
        "dense", "cost-based revival needs two probes")
    assert recipe(n_cells=8, n_probe=2)["search"] == "two_level"
    # One cell is a full search, and so is the dense assignment.
    assert recipe(n_cells=1, n_probe=1, assignment="two_level")["search"] == "two_level"
    assert recipe(n_cells=8, n_probe=1, assignment="dense")["search"] == "dense"
    # The mass rule searches one cell as before.
    assert recipe("mass", n_cells=8, n_probe=1, assignment="two_level")["search"] == "two_level"
    assert recipe("mass", n_cells=8, n_probe=1)["search"] == "two_level"


@pytest.mark.gpu
def test_mass_revival_stays_the_default_and_records_its_rule(metal):
    from mlxlearn.cluster import OMeans

    x, _ = _blobs(9, rows=400, blobs=5, d=4)
    options = {"max_iter": 1, "random_state": 3, "n_cells": 3, "n_probe": 2, "assignment": "two_level"}
    default = OMeans(6, **options).fit(x)
    assert default.recipe_["revival"] == "mass" and default.recipe_["unused_threshold"] == 0.1
    assert "removal_threshold" not in default.recipe_ and "epoch_seed" not in default.recipe_
    assert "closing_moves" not in default.recipe_
    off = OMeans(6, unused_threshold=0, **options).fit(x)
    assert off.recipe_["revival"] == "none" and off.n_splits_ == 0
    # The cost rule runs at any dimension; the mass rule's low-dimension switch is its own.
    low = x[:, :2]
    assert OMeans(6, **options).fit(low).recipe_["revival"] == "none"
    cost = OMeans(6, revival="cost", **options).fit(low)
    assert cost.recipe_["revival"] == "cost" and np.isfinite(cost.cluster_centers_).all()
