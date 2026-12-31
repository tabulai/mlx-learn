"""Conversion of host input to float32."""

from __future__ import annotations

import sys

import numpy as np

from .validation import check_float32_range, frame_columns, plain_values, validate_data

__all__ = ["cast_float32", "cast_float32_checked", "prepare_float32", "record_array_features", "record_columns"]

_NATIVE_MIN_SIZE = 1 << 14
_SCAN_MIN_SIZE = 1 << 18
# NumPy converts fewer values in row order faster, because it does not check them.
_UNCHECKED_MIN_SIZE = 350_000


def _convert(X, checked):
    """Contiguous float32 values of ``X``, and whether all are finite: ``None`` where that was not checked."""
    # On a small contiguous table NumPy finishes the cast and finite
    # check in microseconds. Loading the native converter takes milliseconds.
    if (type(X) is np.ndarray
            and X.size >= (_NATIVE_MIN_SIZE if checked or not X.flags.c_contiguous else _UNCHECKED_MIN_SIZE)
            and (X.dtype == np.float64 or (X.dtype == np.float32 and not X.flags.c_contiguous))
            and (not X.flags.c_contiguous or X.size >= 65_536 or "mlxlearn._kernels.ridge_host" in sys.modules)
            and np.geterr()["under"] == "ignore"):
        from .._kernels.ridge_host import float32_rows

        converted = float32_rows(X)
        if converted is not None:
            return converted
    with np.errstate(over="ignore", invalid="ignore"):
        return np.asarray(X, dtype=np.float32, order="C"), None


def cast_float32(X):
    """Convert to contiguous float32.

    Large float64 arrays and column-ordered ones, as from a pandas DataFrame, are
    converted in parallel. NumPy converts everything else, and also handles
    underflow if the caller wants to hear of it.

    Converting float64 or wider input owns new storage.
    """
    return _convert(X, False)[0]


def cast_float32_checked(X):
    """Convert like ``cast_float32`` and report whether every value is finite.

    The caller can distinguish NaN and infinity in the input from overflow in the
    conversion.
    """
    prepared, finite = _convert(X, True)
    return prepared, bool(np.isfinite(prepared).all()) if finite is None else finite


def prepare_float32(X, *, scan=False):
    """Convert ``X`` to float32 and check it in one pass, where that saves scikit-learn's own.

    Returns the array to validate and whether it is known to be finite. A matrix or
    DataFrame of a wider type is converted. A large float32 one is copied if it is in
    column order, and ``scan`` checks it otherwise. All other input comes back as it is,
    as does input with NaN or infinity, for ``validate_data`` to report.

    Finite values beyond float32 raise the capability error.
    """
    values = plain_values(X)
    if type(values) is np.ndarray and values.dtype.kind == "f":
        wide = values.dtype.itemsize > 4
        if wide or (values.size >= _SCAN_MIN_SIZE and (scan or not values.flags.c_contiguous)):
            prepared, finite = cast_float32_checked(values)
            if finite:
                return prepared, True
    check_float32_range(X)
    return X, False


def record_array_features(estimator, X):
    """Reset feature metadata after a fit has already validated plain ndarrays."""
    estimator.n_features_in_ = X.shape[1]
    estimator.__dict__.pop("feature_names_in_", None)


def record_columns(estimator, X, values):
    """After a fit validated ``values``, note the column names of the DataFrame ``X`` they came from."""
    if values is not X and type(X) is not np.ndarray:
        names = frame_columns(X)
        if names is not None and len(names) == estimator.n_features_in_:
            estimator.feature_names_in_ = np.asarray(names, dtype=object)
        else:
            validate_data(estimator, X, skip_check_array=True, reset=True)
