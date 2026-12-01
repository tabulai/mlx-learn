"""Shared single-precision Cholesky preconditioner for several Ridge shifts."""

import numpy as np


def compact_shifts(shape, alpha):
    """Identify medium, rectangular systems with several distinct penalties."""
    if not isinstance(alpha, np.ndarray) or alpha.ndim != 1 or not 8 <= alpha.size <= 64:
        return False
    side, long = sorted(shape)
    return (512 <= side <= 1280 and long >= 2 * side and side * long <= 8_388_608
            and alpha.dtype.kind in "fiu" and np.min(alpha) >= np.finfo(np.float32).tiny
            and np.max(alpha) <= np.finfo(np.float32).max and np.unique(alpha).size >= 4)


def shifted_cholesky(x, xoff, root, alpha):
    """Build an approximate inverse. The caller certifies it on the original data."""
    from scipy.linalg import blas, lapack

    n, d = x.shape
    side = min(n, d)
    dual = n < d
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if root is not None:
            centered = x if xoff is None else np.subtract(x, xoff, dtype=np.float64)
            work = np.ascontiguousarray(np.multiply(centered, root[:, None], dtype=np.float64), dtype=np.float32)
        elif xoff is None:
            work = np.ascontiguousarray(x, dtype=np.float32)
        else:
            work = np.empty(x.shape, dtype=np.float32)
            np.subtract(x, xoff, dtype=np.float64, out=work)
        gram = blas.ssyrk(1., work.T, trans=int(dual), lower=1)
        trace = gram.trace(dtype=np.float64)
        if not np.isfinite(trace) or trace <= 0:
            return None
        if dual and xoff is not None:
            # Centering introduces a known left-null direction. Lifting it in
            # the preconditioner keeps rounding error out of the projected solve.
            q = np.ones(n) if root is None else root / np.max(root)
            q = np.asarray(q / np.linalg.norm(q), dtype=np.float32)
            gram = blas.ssyr(trace / side, q, a=gram, lower=1, overwrite_a=1)
        shift = np.max(alpha)
        gram.flat[::side + 1] += np.float32(shift)
        if not np.isfinite(gram.diagonal()).all():
            return None
        factor, info = lapack.spotrf(gram, lower=1, overwrite_a=1, clean=0)
    if info > 0:
        return None
    if info < 0:
        raise ValueError(f"Invalid argument {-info} to spotrf")
    delta = np.array(shift - alpha, dtype=np.float32)

    def solve(rhs):
        # Factor once at the largest shift, then apply two terms of the
        # convergent geometric series in (shift-alpha) * inverse(factor system).
        # Each column has its own scale to keep very small corrections in range.
        scale = np.max(np.abs(rhs), axis=0)
        scale[scale == 0] = 1
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            base, _ = lapack.spotrs(factor, np.array(rhs / scale, dtype=np.float32, order="F"),
                                    lower=1, overwrite_b=1)
            z = base
            for _ in range(2):
                correction, _ = lapack.spotrs(factor, np.asfortranarray(z * delta), lower=1, overwrite_b=1)
                z = base + correction
            return z.astype(np.float64) * scale

    # Dot products of nonnegative squares have length <=16384 in this route.
    # Their fp32 relative rounding bound is below 0.002. The absolute allowance
    # covers inputs/products flushed to zero. Only a conservative upper bound
    # on the original squared design norm is used in the dual certificate.
    trace_bound = 2 * trace + 16 * x.size * np.finfo(np.float32).tiny
    return solve, trace_bound
