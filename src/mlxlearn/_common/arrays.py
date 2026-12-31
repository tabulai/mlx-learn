"""Conversions across the NumPy/MLX boundary.

Written to be public-safe from the start, because the 0.2.x experimental
``mx.array`` boundary will expose it: no module-level state, no caches keyed on
the identity of a user's array, and device and dtype always explicit.

The no-cache rule is not stylistic. The ancestor kept module-level weakrefs to the
last training and query matrices so it could skip re-uploading them. That is a
correctness hazard in exactly the situation mlxlearn targets — an agent refitting
a probe on new data — because a caller who mutates an array in place, or gets a
new array at the same address after a free, silently gets stale device data. Any
caching that happens here must be owned by a fitted estimator and die with it.

**fp32 policy.** MLX computes in float32 on the GPU; float64 is not available
there. Rather than pretend otherwise, mlxlearn converts float64 input to float32
for computation and says so. Where that changes an answer relative to
scikit-learn's float64 arithmetic, the deviation is documented and tested to
float32 tolerances — see ``docs/fp32_policy.md``. Integer and boolean inputs are
promoted to float32 the same way scikit-learn promotes them to float64.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "to_numpy",
    "apply_row",
    "as_float32",
    "is_mlx_array",
    "row_products",
    "sync",
    "NUMPY_FLOAT",
    "INDEX_DTYPE",
]

#: The compute dtype for every MLX path in 0.1.0.
NUMPY_FLOAT = np.float32

#: NumPy dtype used for returned neighbor indices, matching scikit-learn.
INDEX_DTYPE = np.int64


def apply_row(ufunc: np.ufunc, matrix: np.ndarray, row: Any) -> np.ndarray:
    """``ufunc(matrix, row)`` for a matrix that the caller no longer needs.

    The result takes the memory of the matrix if the types agree. Rows of a few
    values are combined in groups, because NumPy's vector loops run along a row.
    """
    if (matrix.size < 10_000 or matrix.ndim != 2 or type(row) is not np.ndarray or row.dtype != matrix.dtype
            or row.shape != matrix.shape[1:]):
        return ufunc(matrix, row)
    rows, columns = matrix.shape
    if rows >= 1000 and 1 < columns <= 32 and matrix.flags.c_contiguous:
        group = 256 // columns
        grouped = matrix[: rows - rows % group].reshape(-1, group * columns)
        ufunc(grouped, np.tile(row, group), out=grouped)
        rest = matrix[rows - rows % group :]
        ufunc(rest, row, out=rest)
        return matrix
    return ufunc(matrix, row, out=matrix)


def _mixed_vector(X, weights):
    """Multiply float32 rows by a float64 vector without widening the whole query."""
    from .threads import dispatch_lost, host_threads, parallel_map

    # NumPy casts column-ordered inputs into double rows. Pack the rows
    # in their original precision before doing the mixed product.
    if not X.flags.c_contiguous and not dispatch_lost():
        from .._kernels.ridge_host import row_major

        X = row_major(X)
    # Give each helper about 4 MiB of doubles to convert at once, with
    # enough rows for the same BLAS matrix-vector product as a full call.
    rows = len(X)
    blocks = -(-X.size // (1 << 19))
    if blocks <= 2 or rows // blocks < 32:
        return X @ weights.T
    threads = min(host_threads(), 8, (blocks + 1) // 2)
    errors = np.geterr()
    if threads == 1 or {"call", "log"}.intersection(errors.values()):
        return X @ weights.T
    product = np.empty((rows, *weights.shape[:-1]), dtype=np.float64)
    vector = weights.T

    def multiply(i):
        part = slice(rows * i // blocks, rows * (i + 1) // blocks)
        with np.errstate(**errors):
            np.matmul(X[part], vector, out=product[part])

    parallel_map(multiply, blocks, threads)
    return product


def row_products(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``X @ weights.T``, in blocks of rows where Accelerate is slow.

    One of its threads takes up to nine times longer when it gets more than two
    million float64 values of a narrow table. It uses a second thread from about 24
    million multiplications on.
    """
    if (X.size >= 2**17 and type(X) is np.ndarray and type(weights) is np.ndarray
            and X.ndim == 2 and X.dtype == np.float32 and weights.dtype == np.float64
            and weights.shape in ((X.shape[1],), (1, X.shape[1]))
            and (X.flags.f_contiguous or (X.flags.c_contiguous and X.size > 2**20))):
        return _mixed_vector(X, weights)
    if (X.size <= 2_000_000 or X.shape[1] > 64 or weights.ndim != 2 or len(weights) < 2
            or not X.flags.c_contiguous or np.result_type(X, weights) != np.float64):
        return X @ weights.T
    rows, outputs = len(X), len(weights)
    blocks = -(-X.size // 4_000_000)
    if X.size // blocks * outputs < 24_000_000:
        blocks = -(-X.size // 1_000_000)
    if blocks == 1:
        return X @ weights.T
    product = np.empty((rows, outputs))
    for i in range(blocks):
        part = slice(rows * i // blocks, rows * (i + 1) // blocks)
        np.matmul(X[part], weights.T, out=product[part])
    return product


def _mx():
    import mlx.core as mx

    return mx


def is_mlx_array(obj: Any) -> bool:
    """Whether ``obj`` is an ``mx.array``, without importing mlx if it obviously is not."""
    module = type(obj).__module__
    if not module.startswith("mlx"):
        return False
    return isinstance(obj, _mx().array)


def as_float32(array: Any, *, copy: bool = False) -> np.ndarray:
    """Return ``array`` as a C-contiguous float32 NumPy array.

    Parameters
    ----------
    array : array-like
        Anything ``np.asarray`` accepts, or an ``mx.array``.
    copy : bool, default=False
        Force a copy even when the input already satisfies the requirements.
        Use this when the result will be mutated.

    Notes
    -----
    Non-finite values pass through untouched. Rejecting them is validation's job,
    not conversion's, and doing it here would make this function expensive for
    callers that already checked.
    """
    if is_mlx_array(array):
        array = to_numpy(array)
    out = np.asarray(array, dtype=NUMPY_FLOAT, order="C")
    if copy and out is array:
        out = out.copy()
    return out


def to_numpy(array: Any, *, dtype: np.dtype | type | None = None) -> np.ndarray:
    """Bring ``array`` back to the host as a NumPy array.

    Evaluation is forced first. MLX is lazy, so without an explicit
    :func:`sync` the copy would silently include the cost of every pending
    operation, which makes benchmark numbers meaningless and makes exceptions
    surface far from the code that caused them.
    """
    if is_mlx_array(array):
        sync(array)
        out = np.asarray(array)
    else:
        out = np.asarray(array)
    if dtype is not None and out.dtype != dtype:
        out = out.astype(dtype, copy=False)
    return out


def sync(*arrays: Any) -> None:
    """Force evaluation of pending MLX work.

    Call before timing anything and before crossing back to the host. Passing
    non-MLX values is harmless, so callers do not need to filter.
    """
    pending = [a for a in arrays if is_mlx_array(a)]
    if pending:
        _mx().eval(*pending)
