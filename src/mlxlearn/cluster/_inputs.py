"""Input handling shared by the clustering estimators."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
from scipy.sparse import issparse
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    ClusterMixin,
    TransformerMixin,
)

from mlxlearn_common._mlx import FORKED, dispatch_lost

from .._common.preparation import cast_float32
from ..exceptions import DeviceError

#: First argument of ``__new__`` when a fitted estimator is unpickled or copied.
_FITTED = "fitted"


class DeviceClusterer(ClusterMixin, ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    """Base of the clustering estimators, which keep part of their state in MLX arrays."""

    def __new__(cls, *args, **kwargs):
        # The arrays of a fitted estimator are read next, which would crash a forked process.
        if args == (_FITTED,) and dispatch_lost():
            raise DeviceError(FORKED)
        return super().__new__(cls)

    def __getnewargs__(self):
        return (_FITTED,) if self._holds_arrays() else ()

    def __getstate__(self):
        if dispatch_lost() and self._holds_arrays():
            raise DeviceError(FORKED)
        return super().__getstate__()

    def _holds_arrays(self):
        return "fit_result_" in vars(self) or any(isinstance(value, mx.array) for value in vars(self).values())

    @property
    def _n_features_out(self):
        """Number of transformed output features."""
        return self.cluster_centers_.shape[0]


def resident_matrix(X, *, name="X", kind="matrix", indices="GPU permutation indices", own=False):
    """Return a finite float32 device matrix and its largest magnitude.

    ``own`` copies an MLX input that is float32 already. ``kind`` and
    ``indices`` word the errors.
    """
    resident = isinstance(X, mx.array)
    if not resident and type(X) is not np.ndarray and issparse(X):
        raise ValueError(f"{name} is sparse, and sparse input is not supported; convert it with .toarray()")
    values = X if resident else np.asarray(X)
    if values.ndim != 2 or min(values.shape) < 1:
        shape = tuple(values.shape)
        hint = ""
        if len(shape) == 1:
            hint = (". Reshape your data with reshape(-1, 1) if it has a single feature "
                    "or reshape(1, -1) if it is a single sample")
        elif len(shape) == 2:
            missing = "sample" if shape[0] == 0 else "feature"
            hint = f": 0 {missing}(s) (shape={shape}) while a minimum of 1 is required."
        raise ValueError(f"{name} must be a nonempty two-dimensional {kind}{hint}")
    if values.shape[0] > 2**31 - 1:
        raise ValueError(f"{name} has too many rows for 32-bit {indices}")
    if mx.issubdtype(values.dtype, mx.complexfloating) if resident else values.dtype.kind == "c":
        raise ValueError(f"{name} must contain real values. Complex data not supported")
    if resident:
        data = values.astype(mx.float32)
        low, high, finite = mx.min(data), mx.max(data), mx.all(mx.isfinite(data))
        mx.eval(low, high, finite)
        lower, upper = float(low.item()), float(high.item())
        if not bool(finite.item()):
            lower = math.nan
        if own:
            # A bitwise copy preserves subnormal coordinates.
            data = (data.view(mx.uint32) | mx.zeros((), mx.uint32)).view(mx.float32)
    else:
        values = cast_float32(values)
        # The range shows NaN and infinity without a temporary of the input's size.
        lower, upper = float(values.min()), float(values.max())
        data = mx.array(values)
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError(f"{name} must contain finite values representable in float32, not NaN or infinity")
    return data, max(abs(lower), abs(upper))


def host_distances(data, k, rows, distances):
    """``distances`` from ``rows`` rows of ``data`` at a time to ``k`` centers, as one NumPy matrix."""
    result = np.empty((data.shape[0], k), dtype=np.float32)
    for start in range(0, data.shape[0], rows):
        result[start:start + rows] = np.asarray(distances(data[start:start + rows]))
    return result


def check_features(estimator, data):
    """Raise unless ``data`` has the number of features of the fit."""
    if data.shape[1] != estimator.n_features_in_:
        raise ValueError(f"X has {data.shape[1]} features, but {type(estimator).__name__} is expecting "
                         f"{estimator.n_features_in_} features as input")


def configuration_signature(estimator):
    """Parameters of an estimator, to match prepared inputs with the fit that uses them."""
    primitive = (str, int, float, bool, type(None))
    return tuple((key, value if isinstance(value, primitive) else id(value))
                 for key, value in sorted(estimator.get_params(deep=False).items()))
