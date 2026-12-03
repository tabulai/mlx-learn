"""Ridge fit results and direct factorization for small, unweighted designs."""

from typing import NamedTuple

import numpy as np

from .._kernels.ridge_host import _native


class RidgeSolution(NamedTuple):
    coef: np.ndarray
    intercept: np.ndarray
    backend: str
    method: str


def try_small_ridge(X, y, alpha, fit_intercept=True):
    """Return a well-conditioned, single-target solution or defer to the main solver."""
    n, d = X.shape
    if (_native is None or not hasattr(_native, "small_fit") or not 1 <= d <= min(32, n)
            or n > 2048 or y.size != n or not X.flags.c_contiguous or not y.flags.c_contiguous
            or not X.flags.aligned or not y.flags.aligned or X.dtype != y.dtype
            or X.dtype not in (np.float32, np.float64)):
        return None
    # The estimator normalizes per-target penalties to the training dtype.
    alpha = np.asarray(alpha)
    if alpha.size != 1:
        return None
    penalty = float(alpha.item())
    if not 0. < penalty < float("inf"):
        return None
    raw = _native.small_fit(X, y.reshape(n, 1), penalty, fit_intercept)
    if raw is None:
        return None
    result = np.frombuffer(raw, dtype=X.dtype)
    return RidgeSolution(result[:d].reshape(1, d), result[d:], "cpu", "cholesky")
