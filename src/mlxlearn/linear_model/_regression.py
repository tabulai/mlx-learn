"""Validation shared by linear regressors, independent of the chosen solver."""

from __future__ import annotations

import numbers

import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.utils.validation import check_array, check_non_negative

_SKLEARN = tuple(int(part) for part in sklearn.__version__.split(".")[:2])


def _sample_weight_as_stock(sample_weight, X) -> np.ndarray:
    """scikit-learn's ``_check_sample_weight(..., dtype=X.dtype, ensure_non_negative=True)``.

    Rebuilt from public API (the project allows no private scikit-learn imports
    outside ``patching/``), with each version's dtype rule and messages: float64
    weights unless X is float32 or float64; the short 1-D message on 1.7; the
    all-zero check from 1.9, before the sign check.
    """
    n = X.shape[0]
    dtype = X.dtype if X.dtype in (np.float32, np.float64) else np.float64
    if isinstance(sample_weight, numbers.Number):
        weights = np.full(n, sample_weight, dtype=dtype)
    else:
        weights = check_array(sample_weight, accept_sparse=False, ensure_2d=False, dtype=dtype,
                              order="C", input_name="sample_weight")
        if weights.ndim != 1:
            if _SKLEARN >= (1, 8):
                raise ValueError(
                    f"Sample weights must be 1D array or scalar, got {weights.ndim}D array. "
                    f"Expected either a scalar value or a 1D array of length {n}."
                )
            raise ValueError("Sample weights must be 1D array or scalar")
        if weights.shape != (n,):
            raise ValueError(f"sample_weight.shape == {weights.shape}, expected {(n,)}!")
    if _SKLEARN >= (1, 9) and np.all(weights == 0):
        raise ValueError("Sample weights must contain at least one non-zero number.")
    check_non_negative(weights, "`sample_weight`")
    return weights


def _targets_as_stock(y, dtype) -> np.ndarray:
    """``check_array(y, dtype=X.dtype, ensure_2d=False)`` as stock's _preprocess_data runs it.

    validate_data has already checked a numeric y, so a clean one only needs the
    cast and one finiteness pass; sparse, string or object targets, and any
    non-finite value (from a narrowing cast, or None/'nan' in an object or
    string y, which validate_data does not catch), go through stock's own call
    for its exact error. It honours ``assume_finite`` as stock does.
    """
    if sp.issparse(y) or getattr(y, "dtype", None) is None or y.dtype.kind not in "biuf":
        return check_array(y, dtype=dtype, ensure_2d=False)
    y_arr = np.asarray(y, dtype=dtype)
    if not np.isfinite(y_arr).all():
        return check_array(y, dtype=dtype, ensure_2d=False)
    return y_arr


def _checked_small_arrays(X, y) -> bool:
    """Check small, equally typed NumPy arrays for shape and finite values."""
    return (
        type(X) is np.ndarray and type(y) is np.ndarray
        and X.ndim == 2 and y.ndim in (1, 2)
        and X.size > 0 and y.size > 0 and X.shape[0] == y.shape[0]
        and X.size + y.size <= 65_536
        and X.dtype in (np.float64, np.float32) and y.dtype == X.dtype
        and X.dtype.metadata is None and y.dtype.metadata is None
        and np.isfinite(X).all() and np.isfinite(y).all()
    )
