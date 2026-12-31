"""Optional native radius engines: KD-tree, brute force, candidate finisher, reductions.

The extension ``_radius_cpu_native`` is built when a C++ compiler is available.
When it is missing, :data:`AVAILABLE` is False and callers keep using the NumPy
engines in :mod:`radius_host`; nothing else here may be called.

Every engine honours the contract in :mod:`radius_contract`:

* membership is exactly ``S(q, x) <= R2`` for the float32 coordinates: the
  canonical float64 value (a strictly sequential sum over features of
  ``(double(q_k) - double(x_k))**2``) is classified against the thresholds and
  the uncertain band is resolved with exact integer arithmetic;
* distances are ``sqrt(min(canonical d2, R2))`` in float64, so the tree, brute
  and finisher routes return bitwise-identical values for any thread count;
* rows ascend by training index, or by ``(distance, index)`` with ``sort``;
* ``exclude_self`` drops only the query's own index ``q_offset + row``.

Engines return a :class:`NativeResult` that owns its data; it converts to a
:class:`~.radius_result.RadiusCSR` or feeds fused vote and mean reductions that
match :mod:`radius_reduce` bitwise, without building the CSR.
"""

from __future__ import annotations

import numpy as np

from .._common.arrays import INDEX_DTYPE, NUMPY_FLOAT
from .._common.native import load_extension
from .._common.threads import radius_threads
from .radius_contract import Thresholds
from .radius_result import RadiusCSR

__all__ = [
    "AVAILABLE",
    "NativeResult",
    "NativeTree",
    "brute_query",
    "build_tree",
    "canonical_distances",
    "default_leaf_size",
    "finish_mask",
    "finish_pairs",
    "tree_pilot",
    "tree_query",
]

_native = load_extension(f"{__package__}._radius_cpu_native", 2)
AVAILABLE = _native is not None

#: Mode bits of the native entry points.
NEED_DISTANCE = 1
SORT = 2
INTEGER_EXACT = 4
COUNT_ONLY = 8
_FAIL_TEST = 1 << 20  # test hook: the last task raises
_UNORDERED = 1 << 24  # rows in scan order: enough for uniform votes
_NO_SCREEN = 1 << 21  # disable the float32 pre-screen (same output; for A/B runs)


def _threads(threads) -> int:
    return radius_threads() if threads is None else max(1, int(threads))


# ----------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------


def _require():
    if _native is None:
        raise RuntimeError("the native radius extension is not built")
    return _native


def _f32(values) -> np.ndarray:
    # The extension requires C-contiguous *and* aligned buffers; np.asarray
    # alone keeps misaligned views (np.frombuffer offsets, memmaps, records).
    array = np.require(values, dtype=NUMPY_FLOAT, requirements=("C", "A"))
    if array.ndim != 2:
        raise ValueError("expected a 2-d array")
    return array


def _index(values) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype != np.int32:
        array = np.asarray(array, dtype=INDEX_DTYPE)
    return np.require(array, requirements=("C", "A"))


def threshold_tuple(thr: Thresholds) -> tuple[float, float, float, float, float]:
    """The ``(R2, f64_in, f64_out, prune_above, bulk_below)`` the extension takes."""
    return (float(thr.R2), float(thr.f64_in), float(thr.f64_out), float(thr.prune_above),
            float(thr.bulk_below))


def _mode(thr: Thresholds, *, need_distance: bool, sort: bool) -> int:
    mode = 0
    if need_distance or sort:
        mode |= NEED_DISTANCE
    if sort:
        mode |= SORT
    if thr.integer_exact:
        mode |= INTEGER_EXACT
    return mode


# ----------------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------------


class NativeResult:
    """Neighborhoods of one query batch held by the extension.

    The result owns its data (per-task int32 columns and float64 squared
    distances), so the arrays it was computed from may be freed. It is
    immutable and may be read from several threads.
    """

    __slots__ = ("_capsule", "n_query", "n_train", "nnz", "mode", "R2", "_threads")

    def __init__(self, capsule, threads: int):
        self._capsule = capsule
        n_query, n_train, nnz, mode, R2 = _native.result_info(capsule)
        self.n_query = n_query
        self.n_train = n_train
        self.nnz = nnz
        self.mode = mode
        self.R2 = R2
        self._threads = threads

    @property
    def has_distances(self) -> bool:
        return bool(self.mode & NEED_DISTANCE) and not self.mode & COUNT_ONLY

    @property
    def count_only(self) -> bool:
        return bool(self.mode & COUNT_ONLY)

    def sizes(self) -> tuple[int, int]:
        """``(n_query, nnz)``."""
        return _native.result_sizes(self._capsule)

    def memory_bytes(self) -> int:
        """Bytes the extension holds for this result (buffers at capacity)."""
        return _native.result_memory(self._capsule)

    def counts(self) -> np.ndarray:
        """Neighbors per query row (int64)."""
        counts = np.empty(self.n_query, dtype=INDEX_DTYPE)
        _native.result_counts(self._capsule, counts)
        return counts

    def to_csr(self, need_distance: bool | None = None, route: str = "") -> RadiusCSR:
        """Copy into a :class:`RadiusCSR` (int64 indices, float64 distances)."""
        if need_distance is None:
            need_distance = self.has_distances
        if self.count_only:
            raise ValueError("a count-only result has no neighbor columns")
        if need_distance and not self.has_distances:
            raise ValueError("the result was computed without distances")
        indptr = np.empty(self.n_query + 1, dtype=INDEX_DTYPE)
        indices = np.empty(self.nnz, dtype=INDEX_DTYPE)
        distances = np.empty(self.nnz, dtype=np.float64) if need_distance else None
        _native.result_fill_csr(self._capsule, indptr, indices, distances, self._threads)
        return RadiusCSR(indptr, indices, distances, route)

    def votes(self, codes, n_classes: int, weighted: bool) -> tuple[np.ndarray, np.ndarray]:
        """Class votes ``float64[n_query, n_classes]`` and neighbor counts.

        Bitwise equal to :func:`radius_reduce.reduce_votes_csr` on ``to_csr()``.
        """
        codes = _index(codes)
        votes = np.empty((self.n_query, int(n_classes)), dtype=np.float64)
        counts = np.empty(self.n_query, dtype=INDEX_DTYPE)
        _native.result_fill_votes(self._capsule, codes, int(n_classes), bool(weighted), votes,
                                  counts, self._threads)
        return votes, counts

    def mean(self, targets, weighted: bool) -> tuple[np.ndarray, np.ndarray]:
        """Per-query (weighted) mean of single-output targets; empty rows are NaN.

        Bitwise equal to :func:`radius_reduce.reduce_mean_csr` on ``to_csr()``.
        """
        targets = np.ascontiguousarray(targets, dtype=np.float64)
        if targets.ndim != 1:
            raise ValueError("targets must be one-dimensional")
        pred = np.empty(self.n_query, dtype=np.float64)
        counts = np.empty(self.n_query, dtype=INDEX_DTYPE)
        _native.result_fill_mean(self._capsule, targets, bool(weighted), pred, counts,
                                 self._threads)
        return pred, counts

    def inverse_weighted(self) -> bool:
        """True when some row has neighbors but no zero distance."""
        return _native.result_inverse_weighted(self._capsule)


# ----------------------------------------------------------------------------------
# tree
# ----------------------------------------------------------------------------------


def default_leaf_size(d: int) -> int:
    """Points per leaf: 64 up to four features, 128 above."""
    return 64 if d <= 4 else 128


class NativeTree:
    """An immutable native KD-tree over float32 rows (safe to query concurrently).

    It keeps its own copy of the points in tree order, so the training array
    may be released. It is never pickled; rebuild it after unpickling.
    """

    __slots__ = ("_capsule", "n", "d", "leaf_size", "depth", "n_nodes", "__weakref__")

    def __init__(self, capsule):
        self._capsule = capsule
        self.n, self.d, self.leaf_size, self.depth, self.n_nodes = _native.tree_info(capsule)

    def __reduce__(self):
        raise TypeError("native radius trees cannot be pickled; rebuild them after loading")

    def export(self) -> dict[str, np.ndarray]:
        """Copies of the permutation, the points in tree order and the node boxes."""
        perm = np.empty(self.n, dtype=np.int32)
        points = np.empty((self.n, self.d), dtype=np.float32)
        lo = np.empty((self.n_nodes, self.d), dtype=np.float32)
        hi = np.empty((self.n_nodes, self.d), dtype=np.float32)
        _native.tree_export(self._capsule, perm, points, lo, hi)
        return {"perm": perm, "points": points, "lo": lo, "hi": hi}


def build_tree(train32, leaf_size: int = 0, threads: int | None = None) -> NativeTree:
    """Build the native KD-tree (deterministic: independent of ``threads``)."""
    native = _require()
    train32 = _f32(train32)
    if leaf_size <= 0:
        leaf_size = default_leaf_size(train32.shape[1])
    return NativeTree(native.build_tree(train32, int(leaf_size), _threads(threads)))


def _check_tree(tree: NativeTree, train32, queries32) -> np.ndarray:
    queries32 = _f32(queries32)
    if train32 is not None:
        shape = np.shape(train32)
        if tuple(shape) != (tree.n, tree.d):
            raise ValueError(f"the tree was built on {(tree.n, tree.d)} rows, got {tuple(shape)}")
    return queries32


def tree_query(tree: NativeTree, train32, queries32, thr: Thresholds, *,
               exclude_self: bool = False, q_offset: int = 0, need_distance: bool = True,
               sort: bool = False, threads: int | None = None,
               count_only: bool = False, screen: bool = True,
               ordered: bool = True) -> NativeResult:
    """Exact radius neighbors of ``queries32`` from the tree.

    ``train32`` is only checked against the tree's shape (the tree holds its own
    copy). Self-queries (``exclude_self``) run in tree order for locality.
    """
    native = _require()
    queries32 = _check_tree(tree, train32, queries32)
    workers = _threads(threads)
    mode = _mode(thr, need_distance=need_distance, sort=sort)
    if count_only:
        mode = (mode & ~(NEED_DISTANCE | SORT)) | COUNT_ONLY
    if not screen:
        mode |= _NO_SCREEN
    if not (ordered or need_distance or sort):
        mode |= _UNORDERED
    capsule = native.tree_query(tree._capsule, queries32, threshold_tuple(thr), int(q_offset),
                                bool(exclude_self), mode, workers)
    return NativeResult(capsule, workers)


def tree_pilot(tree: NativeTree, queries32, R2: float, visit_cap: int,
               threads: int | None = 1) -> np.ndarray:
    """Per query: visited nodes, visited points and hits (``s <= R2``), for routing.

    A query stops after ``visit_cap`` points; bulk-included nodes count all
    their points as visited and as hits. Deterministic.
    """
    native = _require()
    queries32 = _check_tree(tree, None, queries32)
    out = np.empty((len(queries32), 3), dtype=INDEX_DTYPE)
    native.tree_pilot(tree._capsule, queries32, float(R2), int(visit_cap), out, _threads(threads))
    return out


# ----------------------------------------------------------------------------------
# brute force and the candidate finisher
# ----------------------------------------------------------------------------------


def brute_query(train32, queries32, thr: Thresholds, *, exclude_self: bool = False,
                q_offset: int = 0, need_distance: bool = True, sort: bool = False,
                threads: int | None = None, screen: bool = True) -> NativeResult:
    """All pairs, canonical distances and exact classification (small and latency calls).

    Threads are used only above ``n * m * d > 2**20``; with fewer than
    ``4 * threads`` queries the training rows are split into blocks instead.
    """
    native = _require()
    train32 = _f32(train32)
    queries32 = _f32(queries32)
    workers = _threads(threads)
    mode = _mode(thr, need_distance=need_distance, sort=sort) | (0 if screen else _NO_SCREEN)
    capsule = native.brute_query(train32, queries32, threshold_tuple(thr), int(q_offset),
                                 bool(exclude_self), mode, workers)
    return NativeResult(capsule, workers)


def finish_pairs(train32, queries32, rows, cols, thr: Thresholds, *, exclude_self: bool = False,
                 q_offset: int = 0, presorted: bool = False, need_distance: bool = True,
                 sort: bool = False, threads: int | None = None) -> NativeResult:
    """Decide candidate pairs ``(queries32[rows[i]], train32[cols[i]])`` exactly.

    Pairs may come in any order (a parallel counting sort groups them by row)
    or, with ``presorted``, grouped by non-decreasing row. Each pair must be
    listed once; non-members and the self pair are dropped.
    """
    native = _require()
    train32 = _f32(train32)
    queries32 = _f32(queries32)
    rows = _index(rows)
    cols = _index(cols)
    if rows.dtype != cols.dtype:
        rows = rows.astype(INDEX_DTYPE)
        cols = cols.astype(INDEX_DTYPE)
    workers = _threads(threads)
    capsule = native.finish_pairs(train32, queries32, rows, cols, threshold_tuple(thr),
                                  int(q_offset), bool(exclude_self),
                                  _mode(thr, need_distance=need_distance, sort=sort), workers,
                                  bool(presorted))
    return NativeResult(capsule, workers)


# A 16 MiB product tile amortizes BLAS dispatch and allows a complete
# 128-query panel at 32k training rows on Apple Silicon.
_INTEGER_GRAM_TILE_ELEMENTS = 1 << 22


def integer_gram_parts(train, queries, train_norms, thr, *, q_offset, exclude_self,
                       need_distance, sort, threads):
    """Use the certified float32 Gram matrix directly, in query-row tiles."""
    native = _require()
    workers = _threads(threads)
    mode = _mode(thr, need_distance=need_distance, sort=sort)
    params = threshold_tuple(thr)
    limit = max(1, _INTEGER_GRAM_TILE_ELEMENTS // len(train))
    block_rows = min(len(queries), (limit // 32) * 32 if limit >= 32 else limit)
    if not block_rows:
        return []
    products = np.empty((block_rows, len(train)), dtype=np.float32)
    parts = []
    for start in range(0, len(queries), block_rows):
        block = queries[start:start + block_rows]
        norms = np.einsum("ij,ij->i", block, block)
        tile = products[:len(block)]
        with np.errstate(all="ignore"):  # NumPy 2.2 on Accelerate sets spurious flags
            np.matmul(block, train.T, out=tile)
        capsule = native.integer_gram(tile, train_norms, norms, params,
                                      q_offset + start, exclude_self, mode, workers)
        parts.append(NativeResult(capsule, workers))
    return parts


def row_views(indptr, values) -> np.ndarray:
    """An object array of 1-d views of ``values``, one per CSR row."""
    out = np.empty(len(indptr) - 1, dtype=object)
    _require().row_views(values, np.ascontiguousarray(indptr, dtype=INDEX_DTYPE), out)
    return out


def finish_mask(train32, queries32, mask, thr, *, q_offset, exclude_self, need_distance,
                sort, threads):
    """Refine candidate bits in ascending training order."""
    train32 = _f32(train32)
    queries32 = _f32(queries32)
    mask = np.asarray(mask)
    if mask.dtype not in (np.uint32, np.int32):
        raise ValueError("candidate bitmap must contain 32-bit integer words")
    mask = np.require(mask.view(np.int32), requirements=("C", "A"))
    workers = _threads(threads)
    capsule, candidates = _require().finish_mask(
        train32, queries32, mask, threshold_tuple(thr), int(q_offset),
        bool(exclude_self), _mode(thr, need_distance=need_distance, sort=sort), workers,
    )
    return NativeResult(capsule, workers), candidates


def canonical_distances(train32, queries32, rows, cols, *, threads: int | None = None) -> np.ndarray:
    """Canonical float64 squared distances of the given pairs (unclamped)."""
    native = _require()
    train32 = _f32(train32)
    queries32 = _f32(queries32)
    rows = _index(rows)
    cols = _index(cols)
    if rows.dtype != cols.dtype:
        rows = rows.astype(INDEX_DTYPE)
        cols = cols.astype(INDEX_DTYPE)
    out = np.empty(len(rows), dtype=np.float64)
    native.canonical_distances(train32, queries32, rows, cols, out, _threads(threads))
    return out
