"""Patched-layer delegation of whole neighbor calls to stock scikit-learn.

A patched estimator hands a call to scikit-learn when the call is outside the
owned engines' capability (sparse queries, values beyond float32, callable
weights, non-scalar or negative radii). For radius calls the state-free router
can also predict that scikit-learn is faster and preserves exact membership, and
stock can be requested explicitly. The stock estimator mirrors the user's
configuration (algorithm, leaf_size, n_jobs, weights, outlier_label, ...),
is fitted once on the float64 image of the owned float32 training rows, and
its outputs are returned unchanged.
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np

from .._common.validation import is_sparse, is_sparse_table

__all__ = ["capability_reason", "stock_model", "stock_query"]


def capability_reason(estimator, X, radius) -> str | None:
    """Why a patched radius call cannot run on the owned engines, or ``None``."""
    if radius is None:
        return "radius is None"
    if np.ndim(radius) != 0:
        return "per-query radii"
    if isinstance(radius, (bool, np.bool_)) or not isinstance(radius, (Real, np.number)):
        return "non-numeric radius"
    value = float(radius)
    if math.isnan(value) or value < 0:
        return "negative or NaN radius"
    if is_sparse(X) or is_sparse_table(X):
        return "sparse query"
    weights = getattr(estimator, "weights", "uniform")
    if callable(weights):
        return "callable weights"
    if getattr(estimator, "metric_params", None):
        return "metric_params"
    return None


#: Parameters scikit-learn reads at query time; the rest take effect at fit.
_QUERY_TIME_PARAMS = ("n_neighbors", "radius", "weights", "n_jobs")
_MISSING = object()


def stock_model(estimator):
    """The fitted stock twin of a patched estimator that owns its search.

    Built once per fit from the fit-time parameters, on the float64 image of
    the owned float32 training rows, with the fitted feature names; query-time
    parameters follow the estimator's current values.
    """
    from ._base import _stock_neighbor_class

    state = estimator._knn_query_state_
    model = state.get("stock")
    current = estimator.get_params(deep=False)
    if model is None:
        fitted = (estimator.__dict__.get("_stock_fit_params_")
                  or estimator.__dict__.get("_radius_fit_params_") or current)
        params = {name: value for name, value in fitted.items() if name in current}
        model = _stock_neighbor_class(estimator._sklearn_class_name)(**params)
        X = np.asarray(estimator._index_.training_data, dtype=np.float64)
        if hasattr(estimator, "classes_"):
            model.fit(X, estimator.classes_[estimator._y])
        elif hasattr(estimator, "_y"):
            y = np.asarray(estimator._y, dtype=estimator.__dict__.get("_y_out_dtype_", np.float64))
            if estimator.__dict__.get("_y_2d_", False):
                y = y.reshape(-1, 1)
            model.fit(X, y)
        else:
            model.fit(X)
        names = getattr(estimator, "feature_names_in_", None)
        if names is not None:
            model.feature_names_in_ = names
        state["stock"] = model
    updates = {key: current[key] for key in _QUERY_TIME_PARAMS
               if key in current and getattr(model, key, _MISSING) is not current[key]
               and getattr(model, key, _MISSING) != current[key]}
    if updates:
        model.set_params(**updates)
    return model


def stock_query(X):
    """Round a delegated query to float32 like the owned engines would.

    Values beyond float32 are passed through. Containers keep their type (and
    feature names) where possible.
    """
    if X is None:
        return X
    from scipy import sparse

    try:
        if sparse.issparse(X):
            rounded = X.astype(np.float32)
            if rounded.nnz and not np.all(np.isfinite(rounded.data)):
                return X
            return rounded.astype(np.float64)
        if hasattr(X, "columns") and hasattr(X, "astype"):  # DataFrame-like
            values = np.asarray(X, dtype=np.float64)
            if not np.all(np.abs(values[np.isfinite(values)]) <= np.finfo(np.float32).max):
                return X
            return X.astype(np.float32).astype(np.float64)
        values = np.asarray(X)
        if values.dtype.kind not in "fiu":
            return X
        values = values.astype(np.float64)
        finite = np.isfinite(values)
        if not np.all(np.abs(values[finite]) <= np.finfo(np.float32).max):
            return X
        return values.astype(np.float32).astype(np.float64)
    except (TypeError, ValueError):
        return X
