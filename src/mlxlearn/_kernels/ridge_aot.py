"""Optional precompiled Metal kernels for single-target Ridge."""

from functools import cache
from pathlib import Path

import numpy as np


@cache
def _runtime():
    try:
        from . import _ridge_metal_native as native
    except ImportError:
        return None
    library = str(Path(native.__file__).with_name("_ridge.metallib"))
    return (native, library) if Path(library).is_file() else None


def installed():
    """Whether a fit can attempt the precompiled path."""
    return _runtime() is not None


def single_system(x, y, penalties, dual, x_offset, y_offset, sqrt_weight, iterations):
    """Return an approximate inverse in system coordinates, or decline the input."""
    n, d = x.shape
    side = min(n, d)
    if (y.size != n or np.size(penalties) != 1 or dual != (d > n) or not 256 <= side <= 16_384 or side % 4
            or x.size >= 2**32 or x.dtype not in (np.float32, np.float64)
            or not x.flags.c_contiguous or not x.flags.aligned
            or not 1 <= iterations <= 64):
        return None
    runtime = _runtime()
    if runtime is None:
        return None
    native, path = runtime

    def vector(v):
        return None if v is None else np.ascontiguousarray(v, dtype=np.float64).reshape(-1)

    penalty = float(np.asarray(penalties).item())
    if not np.finfo(np.float32).tiny <= penalty <= np.finfo(np.float32).max:
        return None
    state = native.cg_start(x, np.ascontiguousarray(y).reshape(-1), vector(x_offset),
                            vector(y_offset), vector(sqrt_weight), dual, penalty, iterations, path)
    if state is None:
        return None
    session, raw, trace, _ = state
    initial = np.frombuffer(raw, dtype=np.float32).reshape(side, 1).astype(np.float64)
    if not np.isfinite(initial).all() or not np.isfinite(trace):
        return None

    def solve_rhs(residual, *, iterations=iterations):
        scale = np.max(np.abs(residual))
        if not np.isfinite(scale):
            return None
        if scale == 0:
            return np.zeros((side, 1), dtype=np.float64)
        with np.errstate(under="ignore"):
            rhs = np.ascontiguousarray(residual.reshape(-1) / scale, dtype=np.float32)
        raw = native.cg_solve(session, rhs, iterations)
        if raw is None:
            return None
        values = np.frombuffer(raw, dtype=np.float32).reshape(side, 1)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            correction = np.multiply(values, scale, dtype=np.float64)
        return correction if np.isfinite(correction).all() else None

    solve_rhs.gram_trace = trace
    return initial, solve_rhs
