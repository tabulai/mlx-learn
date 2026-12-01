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


def primal_moments(x, target, xoff=None, yoff=None, weights=None):
    """Produce the float64 feature Gram and cross moment in bounded row panels."""
    n, d = x.shape
    k = target.size // n
    if not _supported(x) or d > 256 or k > 8 or d > n:
        return None
    y = np.ascontiguousarray(target, dtype=np.float64).reshape(n, k)
    root = None if weights is None else np.sqrt(_vector(weights))
    raw = _native.moments(x, y, _vector(xoff), _vector(yoff), root)
    gram = np.frombuffer(raw, dtype=np.float64).reshape(d+k, d+k)
    return gram[:d, :d], gram[:d, d:]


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


def checked_dense_arrays(x, y):
    """Recognize finite native arrays for sklearn's metadata-only validator."""
    return (type(x) is np.ndarray and type(y) is np.ndarray and x.ndim == 2
            and y.ndim in (1, 2) and len(x) == len(y) and y.size > 0
            and x.dtype == y.dtype and x.dtype.metadata is None and y.dtype.metadata is None
            and _supported(x, minimum=32_768) and _native.all_finite(x) and np.isfinite(y).all())
