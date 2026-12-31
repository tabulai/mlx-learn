"""Input validation, built only on scikit-learn's public API.

The ancestor reached into ``sklearn._*`` in five places. mlxlearn does not: every
helper here comes from ``sklearn.utils.validation``, ``sklearn.utils.multiclass``,
``sklearn.utils.class_weight`` or ``sklearn.base``, all of which are documented
public API. ``tools/compliance.py`` fails CI if a private import reappears outside
the quarantined ``patching/`` package.

Two responsibilities, kept apart:

*Validation* answers "is this input valid at all?" and raises the same errors
scikit-learn would, because code written against scikit-learn's error contract has
to keep working.

*Capability checking* answers "can the MLX path serve this valid input?" and
raises :class:`~mlxlearn.exceptions.CapabilityError`, which is the family patched
mode is allowed to fall back on. Conflating the two is how a genuine user error
ends up silently producing an answer from a different code path.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.multiclass import check_classification_targets, type_of_target, unique_labels
from sklearn.utils.validation import (
    check_array,
    check_consistent_length,
    check_is_fitted,
    check_random_state,
    validate_data,
)

from ..exceptions import SparseInputError, UnsupportedInputError, UnsupportedParameterError
from .arrays import NUMPY_FLOAT, row_products

__all__ = [
    "check_array",
    "check_consistent_length",
    "check_is_fitted",
    "check_random_state",
    "validate_data",
    "check_classification_targets",
    "type_of_target",
    "unique_labels",
    "compute_class_weight",
    "is_sparse",
    "is_sparse_table",
    "convert_array_like",
    "matrix_shape",
    "frame_columns",
    "plain_values",
    "is_plain_query",
    "plain_product",
    "reaches_product",
    "require_dense",
    "SparseInputError",
    "require_supported_params",
    "check_sample_weight",
    "reject_negative_weights",
    "check_float32_range",
    "proven_float32_finite",
    "check_finite_float32",
    "FLOAT32_MAX",
]


_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))
#: Checking values for finiteness needs a byte each; `plain_product` keeps that to 1 MB.
_PLAIN_VALUES = 2**20
#: Checking a product instead of its input pays if it is this many bytes smaller.
_CHECK_PRODUCT_BYTES = 64_000


def is_sparse(X: Any) -> bool:
    """Whether ``X`` is a SciPy sparse matrix or array, without importing SciPy eagerly."""
    module = type(X).__module__
    if not module.startswith("scipy.sparse"):
        # A user subclass of a SciPy sparse class lives in the user's module;
        # SciPy is then already imported, so asking it costs nothing.
        sparse = sys.modules.get("scipy.sparse")
        return bool(sparse is not None and sparse.issparse(X))
    from scipy import sparse

    return sparse.issparse(X)


def is_sparse_table(X: Any) -> bool:
    """Whether every column of the pandas DataFrame ``X`` is sparse.

    scikit-learn turns such a table, as from ``get_dummies(sparse=True)``, into a
    sparse matrix. pandas offers ``.sparse`` on a DataFrame only in this case.
    """
    return getattr(X, "ndim", 0) == 2 and hasattr(X, "sparse")


def matrix_shape(X: Any) -> tuple[int, int] | None:
    """The shape of a two-dimensional ``X`` for diagnostics, or ``None`` if it has no such shape."""
    shape = getattr(X, "shape", None)
    try:
        rows, columns = shape
        return int(rows), int(columns)
    except (TypeError, ValueError):
        return None


def frame_columns(X: Any) -> list[str] | None:
    """String feature names on an ordinary pandas frame, without importing pandas.

    Leave duplicate labels, mixed names, subclasses and other indexes to the
    installed scikit-learn version and its dataframe adapter.
    """
    pd = sys.modules.get("pandas")
    if type(X) is not getattr(pd, "DataFrame", None) or type(X.columns) is not pd.Index:
        return None
    names = X.columns.tolist()
    if names and all(type(name) is str for name in names) and X.columns.is_unique:
        return names
    return None


def _named_query(model, X):
    """A float matrix with exactly the fitted column order, or None."""
    expected = getattr(model, "feature_names_in_", None)
    if type(expected) is not np.ndarray or expected.ndim != 1:
        return None
    names = frame_columns(X)
    if names is None or names != expected.tolist() or len(names) != getattr(model, "n_features_in_", None):
        return None
    # Nullable, sparse and mixed types can change dtype or emit a warning
    # during validation. Only accept ordinary, homogeneous float columns.
    types = X.dtypes.tolist()
    dtype = types[0]
    if not isinstance(dtype, np.dtype) or dtype not in _FLOATS or dtype.metadata is not None:
        return None
    if not all(isinstance(t, np.dtype) and t == dtype and t.metadata is None for t in types):
        return None
    values = X.to_numpy()
    if type(values) is np.ndarray and values.shape == X.shape and values.size and values.dtype == dtype:
        return values
    return None


def is_plain_query(model: Any, X: Any) -> bool:
    """Whether validating ``X`` for an inference call would return it unchanged if its values are finite.

    Validating a few rows takes scikit-learn longer than the arithmetic on them.
    Everything unusual is left to it: other containers and types, feature names and
    mismatched widths.
    """
    return (
        type(X) is np.ndarray
        and X.ndim == 2
        and X.size > 0
        and X.dtype in _FLOATS
        and X.shape[1] == getattr(model, "n_features_in_", None)
        and not hasattr(model, "feature_names_in_")
    )


def reaches_product(weights: np.ndarray) -> bool:
    """Whether a NaN or an infinity anywhere in ``X`` surely makes ``X @ weights.T`` non-finite.

    It does if the first row of the weights has no zero. Looking at all rows would
    take longer than checking a small ``X``.
    """
    if weights.size == 0:
        return False
    row = weights if weights.ndim == 1 else weights[0]
    return np.count_nonzero(row) == len(row)


def plain_product(model: Any, X: Any, weights: Any) -> np.ndarray | None:
    """``X @ weights.T`` where scikit-learn would validate ``X`` without a change, or ``None``."""
    if type(weights) is not np.ndarray or weights.dtype.kind not in "fiub":
        return None
    if not is_plain_query(model, X):
        X = _named_query(model, X)
        if X is None:
            return None
    if X.nbytes < _CHECK_PRODUCT_BYTES:
        return X @ weights.T if np.isfinite(X).all() else None
    rows, columns = X.shape
    outputs = 1 if weights.ndim == 1 else len(weights)
    # Counting the zeros in a row of the weights takes as long as checking four rows of X.
    saved = X.itemsize * (rows * (columns - outputs) - 4 * columns)
    if saved >= _CHECK_PRODUCT_BYTES and reaches_product(weights):
        with np.errstate(all="ignore"):  # NumPy 2.2 with Accelerate reports errors that did not happen
            product = row_products(X, weights)
        return product if np.isfinite(product).all() else None
    if X.size <= _PLAIN_VALUES:
        return X @ weights.T if np.isfinite(X).all() else None
    # A zero coefficient can hide non-finite input. Check the matrix
    # directly without allocating a query-sized boolean array.
    from .._kernels.ridge_host import checked_query

    return X @ weights.T if checked_query(X) else None


def convert_array_like(X: Any) -> tuple[Any, tuple[int, int] | None]:
    """Convert a list, or another array-like without a shape, once.

    Only an ordinary numeric array replaces the caller's object, so validation
    errors for ragged rows, strings and the like stay unchanged.
    """
    try:
        converted = np.asarray(X)
    except (ValueError, TypeError):
        return X, None
    if converted.dtype.char in "efg":
        # scikit-learn reads containers without a dtype as float64, whatever they hold.
        converted = converted.astype(np.float64)
    return (converted if converted.dtype.kind in "biuf" and converted.ndim else X), matrix_shape(converted)


def plain_values(X: Any) -> Any:
    """The array inside a pandas object with ordinary number columns, and anything else unchanged.

    It is the array scikit-learn's validation makes of the object, in a fraction of
    the time. The values of a DataFrame usually arrive in column order.
    """
    if type(X) is np.ndarray or not (hasattr(X, "iloc") and hasattr(X, "to_numpy")):
        return X
    types = set(X.dtypes) if hasattr(X, "columns") else {X.dtype}
    if not types or not all(isinstance(t, np.dtype) and t.kind in "iuf" for t in types):
        return X
    values = X.to_numpy()
    return values if type(values) is np.ndarray else X


def require_dense(X: Any, *, estimator: str, operation: str = "fit") -> None:
    """Raise a capability error for sparse input.

    mlxlearn's kernels are dense. That is a real limitation, and naming it as one
    is what lets patched mode fall back correctly instead of guessing.
    """
    if is_sparse(X) or is_sparse_table(X):
        raise SparseInputError(
            f"{estimator}.{operation} received sparse input, but mlxlearn's MLX "
            "kernels are dense. Convert with X.toarray() to use mlxlearn, or run "
            "under patch_sklearn() to have sparse input handled by scikit-learn "
            "automatically."
        )


def require_supported_params(
    params: dict[str, Any],
    supported: dict[str, tuple[Any, ...]],
    *,
    estimator: str,
) -> None:
    """Check parameter values against what the MLX path implements.

    Parameters
    ----------
    params : dict
        The estimator's current parameter values.
    supported : dict
        Maps parameter name to the tuple of values the MLX path implements. A
        parameter absent from this mapping is not checked here.
    estimator : str
        Class name, used in the message and in the diagnostics slug.

    Raises
    ------
    UnsupportedParameterError
        Naming the parameter, the offending value, and what is supported.
    """
    for name, allowed in supported.items():
        if name not in params:
            continue
        value = params[name]
        if value not in allowed:
            options = ", ".join(repr(a) for a in allowed)
            raise UnsupportedParameterError(
                f"{estimator} does not implement {name}={value!r} on the MLX path. "
                f"Supported values are: {options}.",
                parameter=name,
                value=value,
            )


def reject_negative_weights(sample_weight: Any) -> None:
    """Raise the capability error for negative weights, and ignore everything else.

    A negative weight makes the objective non-convex, so mlxlearn's solvers do not
    accept one, but scikit-learn does. Estimators with such a solver call this in
    their capability check, where patched mode can still hand the fit over.
    """
    if sample_weight is None:
        return
    weights = np.asarray(sample_weight)
    if weights.dtype.kind == "O":
        try:
            weights = weights.astype(np.float64)
        except (TypeError, ValueError):
            return
    if weights.dtype.kind in "if" and np.any(weights < 0):
        raise UnsupportedInputError(
            "sample_weight contains negative values. mlxlearn's solvers require "
            "non-negative weights, because a negative weight makes the objective "
            "non-convex. scikit-learn accepts them, so under patch_sklearn() this "
            "falls back rather than failing.",
            reason="negative-sample-weight",
        )


def check_sample_weight(
    sample_weight: Any,
    X: np.ndarray,
    *,
    dtype: Any = NUMPY_FLOAT,
) -> np.ndarray | None:
    """Validate ``sample_weight`` against ``X``, returning ``None`` when unweighted.

    scikit-learn's own helper for this is private, so this reimplements the parts
    of its contract mlxlearn relies on: scalars broadcast, 1-D arrays must match
    ``n_samples``, weights must be finite and non-negative.

    Returning ``None`` for the unweighted case — rather than an array of ones —
    is deliberate: solvers can then skip the weighted code path entirely instead
    of multiplying by ones and losing exactness.
    """
    if sample_weight is None:
        return None

    n_samples = X.shape[0]
    if np.isscalar(sample_weight):
        value = float(sample_weight)
        if value == 1.0:
            return None
        weights = np.full(n_samples, value, dtype=dtype)
    else:
        weights = np.asarray(sample_weight, dtype=dtype)
        if weights.ndim == 0:
            weights = np.full(n_samples, float(weights), dtype=dtype)
        elif weights.ndim != 1:
            raise ValueError(
                f"sample_weight must be 1-dimensional, got shape {weights.shape}."
            )
        if weights.shape[0] != n_samples:
            raise ValueError(
                f"sample_weight has {weights.shape[0]} elements but X has "
                f"{n_samples} samples."
            )

    if not np.all(np.isfinite(weights)):
        raise ValueError("sample_weight contains NaN or infinity.")
    reject_negative_weights(weights)
    return weights


#: float32's largest finite value. A float64 above this becomes ``inf`` on conversion.
FLOAT32_MAX = float(np.finfo(np.float32).max)


def proven_float32_finite(X: np.ndarray) -> bool:
    """Prove with one BLAS pass that ``X`` is finite and fits float32, when possible.

    The sum of squares bounds the largest magnitude from above, so a finite sum
    below ``float32.max ** 2`` settles both questions at once, and NaN or infinity
    poison it. ``False`` means undecided, not invalid: values whose squares
    overflow the dtype land here too, and the exact checks must then decide.
    """
    if not (X.flags.c_contiguous or X.flags.f_contiguous):
        return False
    flat = X.ravel(order="K")
    # NumPy 2.2 with Accelerate raises spurious floating-point flags from dot.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        total = float(np.dot(flat, flat))
    return total < FLOAT32_MAX**2


def check_float32_range(X, *, name: str = "X") -> None:
    """Reject float64 values that would become infinite in float32.

    ``1e300`` is a perfectly ordinary float64 and is ``inf`` in float32. Converting
    it silently would produce garbage attributable to nothing.

    This must run **before** ``validate_data``, because ``validate_data(dtype=float32)``
    performs the conversion itself and then raises scikit-learn's generic "contains
    infinity or a value too large" error. That error is not wrong, but it is a plain
    ``ValueError``, so patched mode could not fall back — even though scikit-learn's
    float64 path would handle the input perfectly well. Raising a
    :class:`~mlxlearn.exceptions.UnsupportedInputError` here makes the fallback work
    and explains *why* mlxlearn specifically cannot take the input.

    Only float64 (and wider) and object arrays are scanned; float32 input cannot
    overflow float32, and no integer dtype reaches 3.4e38.
    """
    array = X
    dtype = getattr(array, "dtype", None)
    if not isinstance(dtype, np.dtype):
        # Foreign arrays (mlx.core.array, torch, ...) carry dtypes without
        # NumPy's .kind/.itemsize; convert first (zero-copy for MLX).
        if hasattr(X, "iloc") and hasattr(X, "columns"):
            # np.asarray creates a Python object for every value of a DataFrame
            # that has boolean and other columns, as from pandas.get_dummies.
            kinds = {t.char if isinstance(t, np.dtype) else "O" for t in set(X.dtypes)}
            if kinds <= set("?bBhHiIlLqQef") or kinds & set("FDG"):
                return  # nothing can overflow, or validate_data rejects it
            try:
                array = X.to_numpy(dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                return  # validate_data reports values that are not numbers
        else:
            array = np.asarray(array)
        dtype = array.dtype
    if dtype.kind == "O":
        try:
            array = np.asarray(array, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return  # validate_data reports values that are not numbers
    elif dtype.kind != "f" or dtype.itemsize <= 4:
        return

    array = np.asarray(array)
    if array.size == 0 or proven_float32_finite(array):
        return

    # The ordinary finite case needs two reductions and no array-sized scratch
    # space. Boolean indexing would copy the entire matrix even if every entry
    # is finite, and abs() would then allocate another full-sized float array.
    low, high = np.min(array), np.max(array)
    if np.isfinite(low) and np.isfinite(high):
        largest = float(max(abs(low), abs(high)))
    else:
        # NaN/Inf are invalid-input errors for validate_data, not float32
        # capability errors. Still detect finite overflowing values beside them.
        # Bound scratch space for this uncommon path, including strided inputs.
        largest = 0.0
        blocks = np.nditer(
            array,
            flags=["external_loop", "buffered", "zerosize_ok"],
            op_flags=["readonly"],
            order="K",
            buffersize=65_536,
        )
        for block in blocks:
            finite = np.isfinite(block)
            if not finite.any():
                continue
            block_low = np.min(block, where=finite, initial=np.inf)
            block_high = np.max(block, where=finite, initial=-np.inf)
            largest = max(largest, float(abs(block_low)), float(abs(block_high)))
    if largest > FLOAT32_MAX:
        raise UnsupportedInputError(
            f"{name} contains a value of magnitude {largest:.3g}, which is finite in "
            f"float64 but infinite in float32 (the limit is {FLOAT32_MAX:.3g}). "
            "mlxlearn computes in float32 and will not silently convert it to "
            "infinity. Rescale the data, or run under patch_sklearn() to have this "
            "handled by scikit-learn's float64 path.",
            reason="float32-overflow",
        )


#: The archived SVC baseline in ``benchmarks/reference`` imports this older name.
check_finite_float32 = check_float32_range
