"""Stream original-precision Ridge moments on Apple silicon, when available."""

import numpy as np

try:
    from . import _ridge_cpu_native as _native
except ImportError:
    _native = None


def _supported(x, minimum=131_072):
    return (_native is not None and x.ndim == 2 and x.size >= minimum and
            x.flags.c_contiguous and x.flags.aligned and x.dtype in (np.float32, np.float64))


def _vector(value):
    return None if value is None else np.ascontiguousarray(value, dtype=np.float64).ravel()


def column_mean(x, weights=None):
    """Return column means, or None when the ordinary NumPy path is preferable."""
    if not _supported(x):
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


def primal_moments(x, target, xoff=None, yoff=None, weights=None, *, coordinate=False):
    """Produce the float64 feature Gram and cross moment in bounded row panels."""
    n, d = x.shape
    k = target.size // n
    if not _supported(x) or d > (1024 if coordinate else 256) or k > 8 or d > n:
        return None
    kernel = _native.moments if d <= 256 else getattr(_native, "coordinate_moments", None)
    if kernel is None:
        return None
    y = np.ascontiguousarray(target, dtype=np.float64).reshape(n, k)
    root = None if weights is None else np.sqrt(_vector(weights))
    raw = kernel(x, y, _vector(xoff), _vector(yoff), root)
    gram = np.frombuffer(raw, dtype=np.float64).reshape(d+k, d+k)
    return gram[:d, :d], gram[:d, d:]


def residual_statistics(x, y, coef, xoff=None, yoff=None, weights=None, *, stock_rounding=False):
    """Return the original-data residual gradient and squared norm in one pass."""
    if not _supported(x) or coef.size != x.shape[1] or y.size != len(x):
        return None
    name = "ols_statistics" if stock_rounding else "statistics"
    kernel = getattr(_native, name, None)
    if kernel is None:
        return None
    center = 0.0 if yoff is None else float(np.asarray(yoff).ravel()[0])
    values = np.frombuffer(kernel(x, _vector(y), _vector(coef), _vector(xoff), center,
                                  _vector(weights)), dtype=np.float64)
    return values[:-1], float(values[-1])


def ols_moments(x, y, xoff, yoff):
    """Form centered moments in bounded panels with stock's subtraction dtype."""
    if not _supported(x) or x.shape[1] > 512 or y.size != len(x):
        return None
    kernel = getattr(_native, "ols_moments", None)
    if kernel is None:
        return None
    width = x.shape[1] + 1
    raw = kernel(x, _vector(y).reshape(-1, 1), _vector(xoff), _vector(yoff), None)
    return np.frombuffer(raw, dtype=np.float64).reshape(width, width)


def on_lattice(x, step, bound):
    return (_supported(x) and hasattr(_native, "lattice")
            and _native.lattice(x, 1 / step, float(bound)))


def coordinate_sweeps(matrix, rhs, initial, l1, l2, tol, energy, max_iter, positive, gram):
    """Sweep one Gram or residual system using the optional host extension."""
    kernel = getattr(_native, "coordinate_descent", None)
    if kernel is None or max_iter >= 1 << 31:
        return None
    raw, count = kernel(np.ascontiguousarray(matrix, dtype=np.float64), _vector(rhs), _vector(initial),
                        l1, l2, tol, energy, max_iter, positive, gram)
    return np.frombuffer(raw, dtype=np.float64), count


def coordinate_gram_available(x):
    n, d = x.shape
    return (32768 <= n <= 131072 and 384 <= d < 768 and x.dtype == np.float32
            and x.flags.c_contiguous and x.flags.aligned and hasattr(_native, "coordinate_syrk"))


def host_coordinate_gram(x, xoff):
    """Propose a centered Gram from parallel float32 SYRK panels."""
    kernel = getattr(_native, "coordinate_syrk", None)
    if kernel is None:
        return None
    raw = kernel(x, _vector(xoff))
    d = x.shape[1]
    return None if raw is None else np.frombuffer(raw, dtype=np.float64).reshape(d, d)


def start_coordinate_gram(x):
    start = getattr(_native, "coordinate_syrk_start", None)
    return start(x) if start is not None else None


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
    if not _supported(x) or z.size != len(x):
        return None
    scales = _vector(z)
    if root is not None:
        scales = scales * _vector(root)
    raw = _native.column_sum(x, scales, _vector(xoff))
    return np.frombuffer(raw, dtype=np.float64).reshape(-1, 1)


def dense_array_layout(x, y):
    """Whether native validation can handle these plain training arrays."""
    return (type(x) is np.ndarray and type(y) is np.ndarray and x.ndim == 2
            and y.ndim in (1, 2) and len(x) == len(y) and y.size > 0
            and x.dtype == y.dtype and x.dtype.metadata is None and y.dtype.metadata is None
            and _supported(x, minimum=32_768))


def checked_dense_arrays(x, y):
    return dense_array_layout(x, y) and _native.all_finite(x) and np.isfinite(y).all()


def fused_primal_moments(x, target, weights, center):
    """Form weighted sufficient statistics in one pass through a tall design.

    An anchor in translated columns keeps their variation representable. If
    a sampled anchor is unrepresentative, defer to explicit centering before
    squaring; subtracting nearly equal first and second moments is unsafe.
    """
    n, d = x.shape
    k = target.size // n
    if (not _supported(x, minimum=32_768) or d > min(n, 256) or k > 8
            or not hasattr(_native, "stream_moments")):
        return None
    if target.dtype not in (np.float32, np.float64):
        return None
    y = np.ascontiguousarray(target).reshape(n, k)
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
        # anchor. Select a real observed value in one-sided columns.
        one_sided = (probe.min(axis=0) > 0) | (probe.max(axis=0) < 0)
        if one_sided.any():
            middle = len(probe) // 2
            pivot = np.where(one_sided, np.partition(probe, middle, axis=0)[middle], 0.).astype(np.float64)
    raw = _native.stream_moments(x, y, w, pivot)
    if raw is None:
        return None
    moments = np.frombuffer(raw, dtype=np.float64).reshape(d+k+1, d+k+1)
    if not np.isfinite(moments).all() or moments[-1, -1] <= 0:
        return None
    gram = moments[:-1, :-1]
    mean = moments[-1, :-1] / moments[-1, -1]
    if center:
        correction = np.outer(mean, moments[-1, :-1])
        if np.any(correction.diagonal() > 0.75 * gram.diagonal()):
            return None
        gram = gram - correction
    if not (np.isfinite(gram).all() and np.isfinite(mean).all()):
        return None
    return (gram[:d, :d], gram[:d, d:], mean[:d], mean[d:],
            None if pivot is None else pivot[:d], None if pivot is None else pivot[d:])


def block_product(x, v, xoff=None, scales=None, *, transpose=False, target=None, yoff=None):
    """Float64 batched forward, adjoint, or residual gradient on bounded panels."""
    n, d = x.shape
    if (not _supported(x) or not hasattr(_native, "block_product") or v.ndim != 2
            or not 2 <= v.shape[1] <= 128 or d > 32768 or n > 1 << 28):
        return None
    k = v.shape[1]
    mode = 2 if target is not None else int(transpose)
    v = np.ascontiguousarray(v, dtype=np.float64)
    target = None if target is None else np.ascontiguousarray(target, dtype=np.float64)
    data = _native.block_product(mode, x, v, target, _vector(xoff), _vector(yoff), _vector(scales))
    return np.frombuffer(data, dtype=np.float64).reshape(n if mode == 0 else d, k)
