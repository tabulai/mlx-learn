"""Host arithmetic for SVC: float64 kernels, reductions and multiclass votes.

The compiled extension is optional. Kernels and decision values have a NumPy
equivalent here. The reductions return ``None`` without the extension, so that
callers use their own.
"""

from __future__ import annotations

import sys

import numpy as np

from .._common.native import load_extension
from .._common.threads import host_threads

_native = load_extension(f"{__package__}._svc_cpu_native", 2)

_KINDS = {"linear": 0, "rbf": 1, "poly": 2, "sigmoid": 3}


def _matrix(X, dtype=None):
    result = np.require(X, dtype=dtype, requirements=["C", "A"])
    if result.ndim != 2:
        raise ValueError("SVC arithmetic requires a two-dimensional matrix")
    return result


def _has_kernels() -> bool:
    return _native is not None and hasattr(_native, "kernel")  # needs Accelerate


def _arguments(spec):
    # Beyond the native integer only the parity of the exponent still matters.
    degree = min(int(spec.degree), sys.maxsize - 1 + int(spec.degree) % 2)
    return _KINDS[spec.kernel], float(spec.gamma), float(spec.coef0), degree, host_threads()


def from_products(spec, products):
    """Values of a kernel other than ``rbf`` from inner products."""
    if spec.kernel == "linear":
        return products
    values = spec.gamma * products + spec.coef0
    if spec.kernel == "sigmoid":
        return np.tanh(values)
    # A float exponent would lose the parity of a degree beyond 2**53.
    powers = np.abs(values) ** float(min(int(spec.degree), 2**60))
    return np.where(values < 0, -powers, powers) if int(spec.degree) % 2 else powers


def _portable_kernel(A, B, spec):
    if spec.kernel == "rbf":
        from scipy.spatial.distance import cdist

        return np.exp(-spec.gamma * cdist(A, B, "sqeuclidean"))
    return from_products(spec, A @ B.T)


def _blocks(rows, columns):
    step = max(1, (1 << 20) // max(columns, 1))
    return [slice(start, start + step) for start in range(0, rows, step)]


def kernel(A, B, spec, norms=None):
    """``K(A, B)`` as LIBSVM computes it: in float64, with one rounding to float32.

    ``B=None`` means ``A``. ``norms`` optionally holds the squared row norms of ``B``.
    """
    A = _matrix(A, np.float64)
    B = None if B is None else _matrix(B, np.float64)
    result = np.empty((len(A), len(A if B is None else B)), dtype=np.float32)
    if not result.size:
        return result
    if _has_kernels():
        _native.kernel(A, B, norms, *_arguments(spec), result)
        return result
    with np.errstate(all="ignore"):
        for block in _blocks(*result.shape):
            result[block] = _portable_kernel(A[block], A if B is None else B, spec)
    return result


def decision(A, B, weights, bias, spec):
    """``K(A, B) @ weights - bias`` in float64.

    The native module takes the inner products of large queries in float32 where that is
    accurate enough, which is several times faster.
    """
    A, B, weights = (_matrix(value, np.float64) for value in (A, B, weights))
    bias = np.require(bias, dtype=np.float64, requirements=["C", "A"])
    result = np.empty((len(A), weights.shape[1]), dtype=np.float64)
    if not result.size:
        return result
    if _has_kernels():
        _native.decide(A, B, weights, bias, *_arguments(spec), result)
        return result
    with np.errstate(all="ignore"):
        for block in _blocks(len(A), len(B)):
            result[block] = _portable_kernel(A[block], B, spec) @ weights - bias
    return result


def contract(tile, weights, bias):
    """``tile @ weights - bias`` in float64 for a float32 kernel tile.

    Needs at most four MiB beyond the result, whatever the size of the tile.
    """
    tile = _matrix(tile, np.float32)
    weights = _matrix(weights, np.float64)
    if tile.shape[1] != weights.shape[0]:
        raise ValueError("kernel tile and weights must agree in support-vector count")
    if _native is None:
        return tile.astype(np.float64) @ weights - bias
    bias = np.require(bias, dtype=np.float64, requirements=["C", "A"])
    result = np.empty((tile.shape[0], weights.shape[1]), dtype=np.float64)
    _native.contract(tile, weights, bias, result)
    return result


def variance(X):
    """Population variance over every entry, accumulated in float64."""
    if _native is None:
        return float(np.var(X, dtype=np.float64))
    return _native.variance(_matrix(X))


def column_mean(X):
    """Column means accumulated in float64."""
    if _native is None:
        return X.mean(axis=0, dtype=np.float64)
    X = _matrix(X)
    result = np.empty(X.shape[1], dtype=np.float64)
    _native.column_mean(X, result)
    return result


def ovo_vote(decisions, n_classes, *, break_ties=False):
    """LIBSVM votes, or the OVR winner for ``break_ties``, or ``None``."""
    if _native is None:
        return None
    decisions = _matrix(decisions, np.float64)
    result = np.empty(decisions.shape[0], dtype=np.int64)
    _native.aggregate(decisions, int(n_classes), 2 if break_ties else 0, result)
    return result


def ovr_decision(decisions, n_classes):
    """OVR votes plus bounded confidence corrections, or ``None``.

    A pairwise zero votes for its first class here, as in sklearn's OVR
    conversion. The LIBSVM prediction rule instead gives zero to the second.
    """
    if _native is None:
        return None
    decisions = _matrix(decisions, np.float64)
    result = np.empty((decisions.shape[0], int(n_classes)), dtype=np.float64)
    _native.aggregate(decisions, int(n_classes), 1, result)
    return result


def matches_float32(source, snapshot):
    """Compare the source's float32 representation to an owned snapshot.

    Contiguous float64 input is checked without allocating a converted matrix.
    Bit comparisons include signed zero and NaN payloads; no hash can conceal
    an in-place mutation. Unsupported native input types return ``None``.
    """
    if _native is None:
        return None
    source = _matrix(source)
    snapshot = _matrix(snapshot)
    if source.dtype not in (np.float32, np.float64) or snapshot.dtype != np.float32:
        return None
    return _native.matches_float32(source, snapshot)
