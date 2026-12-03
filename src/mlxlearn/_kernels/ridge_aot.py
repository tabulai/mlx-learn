"""Optional precompiled Metal kernels for single-target regression."""

from functools import cache
from pathlib import Path

import numpy as np


@cache
def _runtime():
    from .ridge_host import _native

    # Linking the Apple silicon CPU and GPU entry points together avoids a
    # second native library load on the first GPU fit.
    exports = getattr(_native, "metal_runtime", None)
    if exports is not None:
        library = Path(_native.__file__).with_name("_ridge.metallib")
        return (exports(), str(library)) if library.is_file() else None
    try:
        from . import _ridge_metal_native as native
    except ImportError:
        return None
    # Editable source trees can still contain the previous extension ABI.
    if not hasattr(native, "prepare_device"):
        return None
    library = str(Path(native.__file__).with_name("_ridge.metallib"))
    return (native, library) if Path(library).is_file() else None


def installed():
    """Whether a fit can attempt the precompiled path."""
    return _runtime() is not None


def prepare_fit():
    """Begin device creation while this fit validates and centers the inputs."""
    runtime = _runtime()
    if runtime is None:
        return False
    runtime[0].prepare_device()
    return True


def start_coordinate_fit(x, y):
    """Start CPU Gram panels and prepare Metal validation during the first fit."""
    from .ridge_host import start_coordinate_gram

    runtime = _runtime()
    started = None if runtime is None else getattr(runtime[0], "coordinate_metal_started", None)
    if started is None or started():
        return None
    metal = runtime[0].coordinate_statistics_start(x, y, runtime[1])
    if metal is None:
        return None
    host = start_coordinate_gram(x)
    if host is None:
        cancel_coordinate_statistics(metal)
        return None
    return host, metal


def coordinate_statistics(job, x, y, coef, xoff, yoff):
    """Combine Metal's compensated partials with native float64 residuals."""
    from .ridge_host import residual_statistics

    state, rows = job
    native = _runtime()[0]
    shift = 0. if xoff is None else float(coef.astype(np.float64) @ xoff - yoff[0])
    if not native.coordinate_statistics_signal(state, coef, shift):
        return None
    host_stats = residual_statistics(x[rows:], y[rows:], coef, xoff, yoff)
    raw = native.coordinate_statistics_collect(state)
    if host_stats is None or raw is None:
        return None
    host, energy = host_stats
    gpu = np.frombuffer(raw, dtype=np.float64)
    gradient = host + gpu[:-2]
    if xoff is not None:
        gradient -= xoff * gpu[-1]
    return gradient, energy + gpu[-2]


def cancel_coordinate_statistics(job):
    _runtime()[0].coordinate_statistics_cancel(job[0])


def coordinate_gram(x, xoff):
    """Propose a Gram using concurrent Metal and Accelerate multiplies."""
    runtime = _runtime()
    if runtime is None:
        return None
    native, path = runtime
    kernel = getattr(native, "coordinate_hybrid_gram", None)
    if kernel is None:
        return None
    xoff = None if xoff is None else np.ascontiguousarray(xoff, dtype=np.float64).ravel()
    raw = kernel(x, xoff, path)
    d = x.shape[1]
    return None if raw is None else np.frombuffer(raw, dtype=np.float64).reshape(d, d)


def proximal_solution(x, y, l1, l2, xoff, yoff, tol, max_iter, positive):
    """Propose a solution on a low-coupling design without forming a Gram."""
    n, d = x.shape
    if not (768 <= d <= 1024 and d % 4 == 0 and 24*d <= n <= 131072
            and x.flags.c_contiguous and x.flags.aligned
            and x.dtype in (np.float32, np.float64) and l1 > 0 and tol >= 1e-5):
        return None
    runtime = _runtime()
    if runtime is None:
        return None
    native, path = runtime
    fit = getattr(native, "proximal_fit", None)
    if fit is None:
        return None
    # Coherence is a work heuristic. The independent dual gap protects the
    # result when these rows miss an ill-conditioned direction.
    sample = x[np.linspace(0, n-1, 40, dtype=np.intp)].astype(np.float64)
    if xoff is not None:
        sample -= xoff
    norm = np.linalg.norm(sample, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        return None
    sample /= norm[:, None]
    cosines = sample @ sample.T
    np.fill_diagonal(cosines, 0.)
    if np.sum(cosines**2) > 2.0 * (len(sample)*(len(sample)-1)) / d:
        return None

    ratio = np.sqrt(d/n)
    step = 1 / (1.025 * (1 + ratio))**2
    steps = min(max_iter, max(4, 2 + int(np.ceil(np.log(min(tol, 1.)/32) / np.log(ratio)))))
    if steps > 32:
        return None

    def offset(value):
        return None if value is None else np.ascontiguousarray(value, dtype=np.float64).ravel()

    result = fit(x, np.ascontiguousarray(y).ravel(), offset(xoff), offset(yoff),
                 l1, l2, step, ratio, steps, positive, path)
    if result is None:
        return None
    values = np.frombuffer(result, dtype=np.float32)
    return (values, steps) if np.isfinite(values).all() else None


def single_system(x, y, penalties, dual, x_offset, y_offset, sqrt_weight, iterations, *, sketch_rank=0):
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
    extra = ()
    args = (x, np.ascontiguousarray(y).reshape(-1), vector(x_offset), vector(y_offset),
            vector(sqrt_weight), dual, penalty)
    if sketch_rank:
        if (dual or n % 8 or d % 32 or d > 4096 or n > 131072
                or not 32 <= sketch_rank <= min(512, d) or sketch_rank % 32):
            return None
        rng = np.random.default_rng(7261)
        columns = rng.choice(d, sketch_rank, replace=False).astype(np.uint32)
        extra = (columns.tobytes(),)
    state = None
    output_dtype = np.float32
    refined = getattr(native, "cg_start_refined", None)
    if (refined is not None and dual and x.dtype == y.dtype == np.float64 and x_offset is not None
            and y_offset is not None and sqrt_weight is None and not sketch_rank
            and 1024 <= n <= 2048 and 3*n <= d <= 6*n):
        # Divide the convergence budget between an initial solve and a
        # two-word original-data residual. Only the subsequent independent
        # float64 certificate can accept the combined solution.
        steps = min(iterations, int(np.ceil(2 * np.log(2e5) / np.log(d/n))))
        state = refined(*args, steps, path)
        if state is not None:
            output_dtype = np.float64
    primal_refined = getattr(native, "cg_start_primal_refined", None)
    if (primal_refined is not None and not dual and x.dtype == y.dtype == np.float64
            and x_offset is not None and y_offset is not None and sqrt_weight is None and not sketch_rank
            and 768 <= d <= 2048 and 6*d <= n <= 48*d and x.size <= 48*1024**2):
        # The primal strong-convexity check needs a smaller unshifted defect
        # than the dual projection bound. Spend up to two more PCG matvecs
        # per solve to avoid a third original-data refinement on the CPU.
        steps = min(64, iterations+2, int(np.ceil(2 * np.log(1e7) / np.log(n/d))))
        state = primal_refined(*args, steps, path)
        if state is not None:
            output_dtype = np.float64
    if state is None:
        # Without paired refinement, the MLX matrix-vector implementation
        # wins warm at moderate widths on tall doubles.
        if (not sketch_rank and not dual and x.dtype == np.float64 and 768 <= d <= 1280
                and n >= 24*d):
            return None
        state = native.cg_start(*args, iterations, path, *extra)
    if state is None:
        return None
    session, raw, trace, initial_scale = state
    initial = np.frombuffer(raw, dtype=output_dtype).reshape(side, 1).astype(np.float64, copy=False)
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

    if sketch_rank:
        solve_rhs.initial_scale = np.array([initial_scale])
    solve_rhs.gram_trace = trace
    return initial, solve_rhs
