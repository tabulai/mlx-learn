"""Stream original-precision Ridge moments on Apple silicon, when available."""

from functools import cache

import numpy as np

from mlxlearn_common._mlx import dispatch_lost

from .._common.native import load_extension

try:
    _native = load_extension(f"{__package__}._ridge_cpu_native", 2)
except ImportError:  # it cannot run on this system
    _native = None
native_sweeps = _native is not None


@cache
def metal_runtime():
    """Find the optional kernels linked into the host extension without opening Metal."""
    if _native is None:
        return None
    from pathlib import Path

    library = Path(_native.__file__).with_name("_ridge.metallib")
    return (_native.metal_runtime(), str(library)) if library.is_file() else None


def prepare_fit():
    """Overlap device creation with importing the solver and its Metal kernels."""
    runtime = metal_runtime()
    if runtime is None:
        return False
    runtime[0].prepare_device()
    return True


def _supported(x, minimum=131_072, either_order=False):
    return (_native is not None and x.ndim == 2 and x.size >= minimum and
            (x.flags.c_contiguous or (either_order and x.flags.f_contiguous)) and
            x.flags.aligned and x.dtype in (np.float32, np.float64))


def row_major(x):
    """Return a float matrix in row order, and anything else unchanged.

    Every solver below reads rows. pandas hands over column-major blocks, and
    a serial conversion of a large one costs more than the whole fit.
    """
    if type(x) is not np.ndarray or x.ndim != 2 or x.flags.c_contiguous or x.dtype not in (np.float32, np.float64):
        return x
    if _native is None or x.size < 32_768 or not x.flags.f_contiguous or not x.flags.aligned:
        return np.ascontiguousarray(x)
    rows = np.empty(x.shape, dtype=x.dtype)
    _native.copy_rows(x, rows, False)
    return rows


def float32_rows(x):
    """Copy a contiguous float matrix to row-ordered float32, and check that the copy is finite.

    Return ``None`` where NumPy has to do it.
    """
    if (_native is None or x.size == 0 or not x.flags.aligned
            or not (x.flags.c_contiguous or (x.ndim == 2 and x.flags.f_contiguous))):
        return None
    rows = np.empty(x.shape, dtype=np.float32)
    # libdispatch does not work in a process forked from one that had used it.
    return rows, _native.copy_rows(x, rows, dispatch_lost())


def _aligned(value, dtype=np.float64):
    rows = np.ascontiguousarray(value, dtype)
    return rows if rows.flags.aligned else rows.copy()


def _vector(value):
    return None if value is None else _aligned(value).ravel()


def column_mean(x, weights=None):
    """Return column means, or None when the ordinary NumPy path is preferable."""
    if not _supported(x, either_order=True):
        return None
    weights = _vector(weights)
    total = x.shape[0] if weights is None else weights.sum()
    sums = _native.column_sum(x, weights)
    return np.frombuffer(sums, dtype=np.float64) / total


def single_gradient(x, target, b, xoff=None, yoff=None, weights=None):
    """Return Xc.T @ W @ (yc - Xc @ b) without materializing the centered design.

    A missing target represents zero, so the result is minus the product of
    the unregularized normal matrix with the search direction.
    """
    if not _supported(x) or b.size != x.shape[1] or (target is not None and target.size != len(x)):
        return None
    yoff = 0.0 if target is None or yoff is None else float(np.asarray(yoff).ravel()[0])
    raw = _native.gradient(x, _vector(target), _vector(b), _vector(xoff), yoff, _vector(weights))
    return np.frombuffer(raw, dtype=np.float64).reshape(-1, 1)


def primal_moments(x, target, xoff=None, yoff=None, weights=None, *, wide=False, features=None):
    """Produce the float64 feature Gram and cross moment in bounded row panels.

    More than 256 columns are declined unless the caller expects a gain (``wide``).
    ``features`` asks for the moments of these columns only, of data in either order.
    """
    n, d = x.shape
    k = target.size // n
    if not _supported(x, either_order=features is not None) or k > 8:
        return None
    if features is not None:
        d = features.size
        xoff = None if xoff is None else xoff[features]
    elif d > (1024 if wide else 256) or d > n:
        return None
    kernel = _native.moments if d <= 256 else _native.coordinate_moments
    y = _aligned(target).reshape(n, k)
    root = None if weights is None else np.sqrt(_vector(weights))
    raw = kernel(x, y, _vector(xoff), _vector(yoff), root, *(() if features is None else (features,)))
    gram = np.frombuffer(raw, dtype=np.float64).reshape(d+k, d+k)
    return gram[:d, :d], gram[:d, d:]


def residual_statistics(x, y, coef, xoff=None, yoff=None, weights=None, *, stock_rounding=False, minimum=131_072):
    """Return the original-data residual gradient and squared norm in one pass."""
    if (not _supported(x, minimum, either_order=not stock_rounding) or coef.size != x.shape[1]
            or y.size != len(x)):
        return None
    kernel = _native.ols_statistics if stock_rounding else _native.statistics
    center = 0.0 if yoff is None else float(np.asarray(yoff).ravel()[0])
    values = np.frombuffer(kernel(x, _vector(y), _vector(coef), _vector(xoff), center,
                                  _vector(weights)), dtype=np.float64)
    return values[:-1], float(values[-1])


def ols_moments(x, y, xoff, yoff):
    """Form centered moments in bounded panels with stock's subtraction dtype."""
    if not _supported(x) or x.shape[1] > 512 or y.size != len(x):
        return None
    width = x.shape[1] + 1
    raw = _native.ols_moments(x, _vector(y).reshape(-1, 1), _vector(xoff), _vector(yoff), None)
    return np.frombuffer(raw, dtype=np.float64).reshape(width, width)


def on_lattice(x, step, bound):
    return _supported(x) and _native.lattice(x, 1 / step, float(bound))


def coordinate_sweeps(matrix, rhs, initial, l1, l2, tol, energy, max_iter, positive, gram):
    """Solve one Gram or residual system with the optional host extension.

    The rows of a residual system are features. In float32 it is faster, and
    exact enough for a gap that is then checked in float64.
    """
    if _native is None or max_iter >= 1 << 31:
        return None
    kind = np.float64 if gram else matrix.dtype
    if gram and matrix.flags.f_contiguous:
        matrix = matrix.T  # it is symmetric
    raw, count = _native.coordinate_descent(
        _aligned(matrix, kind), _vector(rhs), _vector(initial),
        l1, l2, tol, energy, max_iter, positive, gram)
    return np.frombuffer(raw, dtype=np.float64), count


def coordinate_gram_available(x):
    n, d = x.shape
    return (_native is not None and 32768 <= n <= 131072 and 384 <= d < 768 and x.dtype == np.float32
            and x.flags.c_contiguous and x.flags.aligned)


def host_coordinate_gram(x, xoff):
    """Propose a centered Gram from parallel float32 SYRK panels."""
    if _native is None:
        return None
    raw = _native.coordinate_syrk(x, _vector(xoff))
    d = x.shape[1]
    return None if raw is None else np.frombuffer(raw, dtype=np.float64).reshape(d, d)


def start_coordinate_gram(x):
    return None if _native is None else _native.coordinate_syrk_start(x)


def collect_coordinate_gram(job, x, xoff):
    return np.frombuffer(_native.coordinate_syrk_collect(job, _vector(xoff)), dtype=np.float64).reshape(
        x.shape[1], x.shape[1],
    )


def forward_product(x, b, xoff=None, root=None):
    """Multiply one vector by the centered and optionally row-scaled design."""
    if not _supported(x) or b.size != x.shape[1]:
        return None
    raw = _native.forward(x, _vector(b), _vector(xoff), _vector(root))
    return np.frombuffer(raw, dtype=np.float64).reshape(-1, 1)


def adjoint_product(x, z, xoff=None, root=None):
    """Multiply one vector by the transpose of the same design."""
    if not _supported(x, either_order=True) or z.size != len(x):
        return None
    scales = _vector(z)
    if root is not None:
        scales = scales * _vector(root)
    raw = _native.column_sum(x, scales, _vector(xoff))
    return np.frombuffer(raw, dtype=np.float64).reshape(-1, 1)


def precompiled_gram_layout(x, y):
    """Whether a primal Gram can use the precompiled Metal kernel."""
    n, d = x.shape
    return (32768 <= n <= 262144 and 128 <= d <= 1024 and d % 8 == 0
            and y.size == n and x.flags.c_contiguous and x.flags.aligned
            and x.dtype in (np.float32, np.float64))


def dense_array_layout(x, y, either_order=False):
    """Whether native validation can handle these plain training arrays."""
    return (type(x) is np.ndarray and type(y) is np.ndarray and _supported(x, 32_768, either_order)
            and y.ndim in (1, 2) and len(x) == len(y) and y.size > 0
            and x.dtype == y.dtype and x.dtype.metadata is None and y.dtype.metadata is None)


def checked_dense_arrays(x, y):
    return dense_array_layout(x, y, True) and _native.all_finite(x) and np.isfinite(y).all()


def checked_query(x):
    """Prove a contiguous plain query finite when native dispatch is available."""
    return (not dispatch_lost() and _supported(x, either_order=True)
            and x.dtype.metadata is None and _native.all_finite(x))


def fused_primal_moments(x, target, weights, center):
    """Form weighted sufficient statistics in one pass through a tall design.

    An anchor in translated columns keeps their variation representable. If
    a sampled anchor is unrepresentative, a second pass subtracts the mean
    instead; subtracting nearly equal first and second moments is unsafe.
    """
    n, d = x.shape
    k = target.size // n
    if not _supported(x, minimum=32_768) or d > min(n, 256) or k > 8:
        return None
    if target.dtype not in (np.float32, np.float64):
        return None
    y = _aligned(target, None).reshape(n, k)
    w = _vector(weights)
    pivot = None
    if center:
        active = None if w is None else np.flatnonzero(w)
        count = n if active is None else len(active)
        if not count:
            return None
        indices = np.linspace(0, count-1, min(9, count), dtype=np.intp)
        if active is not None:
            indices = active[indices]
        probe = np.column_stack((x[indices], y[indices]))
        # Ordinary zero-centered data can be packed without subtracting an
        # anchor. Select a real observed value in one-sided columns, such as codes
        # and counts.
        one_sided = (probe.min(axis=0) >= 0) | (probe.max(axis=0) <= 0)
        if one_sided.any():
            middle = len(probe) // 2
            pivot = np.where(one_sided, np.partition(probe, middle, axis=0)[middle], 0.).astype(np.float64)
            if not pivot.any():
                pivot = None
    for _ in range(2):
        raw = _native.stream_moments(x, y, w, pivot)
        if raw is None:
            return None
        moments = np.frombuffer(raw, dtype=np.float64).reshape(d+k+1, d+k+1)
        if not np.isfinite(moments).all() or moments[-1, -1] <= 0:
            return None
        gram = moments[:-1, :-1]
        mean = moments[-1, :-1] / moments[-1, -1]
        if not center:
            break
        correction = np.outer(mean, moments[-1, :-1])
        poor = correction.diagonal() > 0.75 * gram.diagonal()
        if not poor.any():
            gram = gram - correction
            break
        pivot = np.where(poor, mean, 0.) + (0. if pivot is None else pivot)
    else:
        return None
    if not (np.isfinite(gram).all() and np.isfinite(mean).all()):
        return None
    return (gram[:d, :d], gram[:d, d:], mean[:d], mean[d:],
            None if pivot is None else pivot[:d], None if pivot is None else pivot[d:])


def block_product(x, v, xoff=None, scales=None, *, transpose=False, target=None, yoff=None):
    """Float64 batched forward, adjoint, or residual gradient on bounded panels."""
    n, d = x.shape
    if not _supported(x) or v.ndim != 2 or not 2 <= v.shape[1] <= 128 or d > 32768 or n > 1 << 28:
        return None
    k = v.shape[1]
    mode = 2 if target is not None else int(transpose)
    v = np.ascontiguousarray(v, dtype=np.float64)
    target = None if target is None else _aligned(target)
    data = _native.block_product(mode, x, v, target, _vector(xoff), _vector(yoff), _vector(scales))
    return np.frombuffer(data, dtype=np.float64).reshape(n if mode == 0 else d, k)
