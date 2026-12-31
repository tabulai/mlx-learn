"""Rank-certified ordinary least squares on the host and eligible Metal designs.

Subclassing :class:`sklearn.linear_model.LinearRegression` is what makes the
drop-in promise real: the constructor signature, ``get_params``/``set_params``,
the parameter constraints and the estimator tags are all inherited, so ``clone``,
``Pipeline``, ``GridSearchCV`` and ``isinstance`` keep working, and
``super().fit(...)`` *is* stock scikit-learn for the patching layer to fall back
to.

mlxlearn's path covers dense ordinary least squares, including multi-output
targets and sample weights, with scikit-learn's rank cutoff for the installed
version. ``positive=True`` is a capability mismatch — non-negative least squares
is a different solver — and raises rather than being quietly ignored.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression as _SkLinearRegression
from sklearn.utils.validation import check_array

from .._common.base import mlx_guard
from .._common.config import get_config, get_tuning
from .._common.diagnostics import record_event
from .._common.preparation import record_array_features, record_columns
from .._common.threads import check_process
from .._common.validation import (
    convert_array_like,
    matrix_shape,
    plain_values,
    require_dense,
    validate_data,
)
from .._kernels.ridge_host import checked_dense_arrays
from .._solvers.ols import _SMALL_WORK, OLSConfig, solve_ols
from ..exceptions import UnsupportedParameterError
from ._prediction import LinearPredictor
from ._regression import _SKLEARN, _checked_small_arrays, _sample_weight_as_stock, _targets_as_stock

__all__ = ["LinearRegression"]

#: scikit-learn 1.9 passes ``tol`` to ``lstsq`` as the dense rank cutoff; 1.7 and
#: 1.8 use ``max(n_samples, n_features) * eps`` of the working dtype instead.
_DENSE_CUTOFF_IS_TOL = _SKLEARN >= (1, 9)


class LinearRegression(LinearPredictor, _SkLinearRegression):
    """Ordinary least squares with certified rank and singular values.

    A drop-in replacement for :class:`sklearn.linear_model.LinearRegression` on
    dense data. Multi-output targets and ``sample_weight`` are implemented;
    ``positive=True`` is not.

    Parameters
    ----------
    fit_intercept : bool, default=True
    copy_X : bool, default=True
        Accepted. ``X`` is read but never written: the centred working design is
        always a separate array, so the caller's array is not modified even when
        ``copy_X=False`` (scikit-learn centres ``X`` in place then).
    tol : float, default=1e-6
        On scikit-learn 1.9 and later, the relative cutoff on the singular values
        of the (centred, weighted) design, as scikit-learn passes it to
        ``lstsq``. On 1.7 and 1.8 the dense cutoff is scikit-learn's
        ``max(n_samples, n_features) * eps`` of the working dtype, as stock uses.
    n_jobs : int, default=None
        Accepted and ignored, as scikit-learn ignores it for dense data. The host
        solver threads its row passes itself.
    positive : bool, default=False
        Only ``False`` is implemented. ``True`` raises
        :class:`~mlxlearn.exceptions.UnsupportedParameterError` on direct use
        and falls back under ``patch_sklearn()``.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,) or (n_targets, n_features)
        float64.
    intercept_ : float or ndarray of shape (n_targets,)
        float64. ``0.0`` when ``fit_intercept=False``, matching scikit-learn.
    n_features_in_ : int
    rank_ : int
        Effective rank of the (centred, weighted) design under scikit-learn's
        cutoff for the installed version.
    singular_ : ndarray of shape (min(n_samples, n_features),)
        Singular values of that design, descending, float64.
    execution_backend_ : {"cpu", "mlx", "sklearn"}
        Metal can form the Gram matrix for tall, single-target designs on a
        bounded binary lattice. Other designs use the host solver. An explicit
        GPU request records a host-solve diagnostic when the fit uses the CPU.

    Notes
    -----
    **Precision and parity.** The accelerated paths compute in float64,
    including for float32 input (whose values, and ``y`` cast to float32 as
    scikit-learn casts it, are widened exactly). Rank decisions are certified
    with rigorous rounding bounds. A decision that falls inside scikit-learn's
    own rounding of the cutoff, a near-square design, a ``tol`` outside
    ``(0, 1)`` and a tiny problem all run scikit-learn's own arithmetic instead
    (in the working dtype, without its extra copies), so the result is stock's
    to the bit. ``rank_`` therefore always matches stock.

    **No caches.** ``fit`` is a pure function of ``(X, y, sample_weight, params)``.

    Examples
    --------
    >>> import numpy as np
    >>> from mlxlearn.linear_model import LinearRegression
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array([1.0, 3.0, 5.0, 7.0])
    >>> reg = LinearRegression().fit(X, y)
    >>> reg.coef_.shape
    (1,)
    >>> reg.predict([[4.0]])
    array([9.])
    """

    #: Ordinary least squares is natively multi-output; mlxlearn's path is too.
    _mlxlearn_supports_multi_output = True

    def _check_linear_capability(self, X) -> None:
        """Raise :class:`CapabilityError` for anything mlxlearn's path cannot serve."""
        name = type(self).__name__
        require_dense(X, estimator=name)
        if bool(self.positive):
            raise UnsupportedParameterError(
                f"{name} implements positive=False only; got positive={self.positive!r}. "
                "Non-negative least squares is a different solver.",
                parameter="positive",
                value=self.positive,
            )

    def _below_crossover(self, n_samples: int, n_features: int, n_targets: int, dtype) -> tuple[bool, str]:
        """Apply measured size floors to automatic fits."""
        tuning = get_tuning()
        work = n_samples * n_features
        if n_features == 1:
            below = (
                n_samples < max(4096, tuning.linreg_min_samples)
                or dtype not in (np.float32, np.float64)
                or self.copy_X is not True
            )
        elif (
            1 < n_features <= n_samples
            and dtype == np.float64
            and self.copy_X is True
            and n_targets <= n_features
            and n_samples * (n_features + n_targets) ** 2 <= _SMALL_WORK
        ):
            # One small gelsd call reproduces stock's fit with less validation
            # and copying. copy_X=False keeps stock's in-place semantics here.
            below = False
        elif n_samples < n_features:
            # Keep the dual eigensolve small. With narrow working precision,
            # stock's rounding band often forces the exact solve after the Gram.
            below = (
                dtype != np.float64
                or not 256 <= n_samples <= 1024
                or n_features < 3 * n_samples
                or n_features > tuning.linreg_wide_max_features
                or work < tuning.linreg_min_work
                or n_targets > n_samples
            )
        else:
            below = (
                n_samples < tuning.linreg_min_samples
                or n_features < tuning.linreg_min_features
                or work < tuning.linreg_min_work
                or n_features > tuning.linreg_max_features
                or n_samples < tuning.linreg_min_aspect * n_features
                # More targets than features: on graded designs the tiled-QR
                # rescue is not available, and a refused attempt costs a share
                # of stock's own time.
                or n_targets > tuning.linreg_max_target_ratio * n_features
            )
        return below, (f"{n_samples} samples x {n_features} features x {n_targets} targets "
                       "is outside the OLS crossover")

    def fit(self, X, y, sample_weight=None):
        """Fit the linear model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,) or (n_samples, n_targets)
        sample_weight : array-like of shape (n_samples,), default=None

        Returns
        -------
        self : LinearRegression
        """
        check_process("LinearRegression")
        if not self._mlxlearn_allow_fallback:
            # Layer 1 validates first, so its parameter errors are stock's. The
            # patched class leaves that to whichever fit runs: stock's own fit
            # validates its parameters, so a fit handed to it pays once.
            self._validate_params()

        self._clear_backend()
        shape = matrix_shape(X)
        if shape is None and not hasattr(X, "shape"):
            X, shape = convert_array_like(X)
        below, detail = False, ""
        if shape is not None and get_config().device == "auto":
            below, detail = self._below_crossover(*shape, _count_targets(y), getattr(X, "dtype", None))
        backend = self._select_backend(
            "fit",
            capability_check=lambda: self._check_linear_capability(X),
            below_crossover=below,
            crossover_detail=detail,
            prefer_cpu=True,
            shape=shape,
        )
        if backend == "sklearn":
            super().fit(X, y, sample_weight)
            self._set_backend("sklearn")
            return self
        if self._mlxlearn_allow_fallback:
            self._validate_params()

        # Validate as stock does: numeric first (MLX float32 stays float32, strings
        # are rejected), keeping the caller's memory layout (the exact fallback
        # reproduces stock's column means, whose rounding depends on it).
        source, X, y = X, plain_values(X), plain_values(y)
        if _checked_small_arrays(X, y) or checked_dense_arrays(X, y):
            record_array_features(self, X)
            X_checked, y_checked = X, y
        else:
            X_checked, y_checked = validate_data(
                self, X, y, accept_sparse=False, y_numeric=True, multi_output=True,
                ensure_min_samples=1, reset=True,
            )
        record_columns(self, source, X)
        weights = None
        if sample_weight is not None:
            weights = _sample_weight_as_stock(sample_weight, X_checked)
        # _preprocess_data's second check_array. A floating X is already checked;
        # anything else (integers, bools, an object array validate_data left
        # unconverted, such as a list holding None) gets stock's own call, with
        # its conversion and its errors. y is cast to X's dtype, with stock's
        # check where it can fail.
        if X_checked.dtype not in (np.float64, np.float32, np.float16):
            X_checked = check_array(X_checked, dtype=[np.float64, np.float32, np.float16])
        if y_checked is y and type(y) is np.ndarray and y.dtype == X_checked.dtype:
            # validate_data already checked this same floating array. Cast or
            # converted targets can newly contain nonfinite values.
            y_arr = y_checked
        else:
            y_arr = _targets_as_stock(y_checked, X_checked.dtype)
        if weights is not None and self.fit_intercept and float(np.sum(weights, dtype=np.float64)) == 0.0:
            # Where stock's weighted mean (np.average) raises it, after the y
            # checks (1.7 and 1.8; 1.9 rejects all-zero weights during
            # validation). NaN weights pass on, as in stock, to the solver's
            # finiteness check.
            raise ZeroDivisionError("Weights sum to zero, can't be normalized")
        y_is_1d = y_arr.ndim == 1
        if _DENSE_CUTOFF_IS_TOL:
            rcond = float(self.tol)
        else:
            rcond = float(max(X_checked.shape) * np.finfo(X_checked.dtype).eps)

        use_metal = backend == "mlx" or (get_config().device == "auto" and not get_tuning().force_backend)
        with mlx_guard(type(self).__name__, "fit"):
            solution = solve_ols(
                X_checked,
                y_arr,
                sample_weight=weights,
                use_metal=use_metal,
                config=OLSConfig(
                    fit_intercept=bool(self.fit_intercept),
                    rcond=rcond,
                    threads=int(get_tuning().linreg_threads),
                ),
            )

        if y_is_1d:
            self.coef_ = np.ravel(solution.coef)
        else:
            self.coef_ = solution.coef
        if self.fit_intercept:
            self.intercept_ = (
                np.float64(solution.intercept.ravel()[0])
                if y_is_1d
                else np.ascontiguousarray(solution.intercept, dtype=np.float64)
            )
        else:
            self.intercept_ = 0.0
        self.rank_ = int(solution.rank)
        self.singular_ = np.ascontiguousarray(solution.singular, dtype=np.float64)
        if solution.method == "metal-gram":
            backend = "mlx"
        elif backend == "mlx":
            backend = "cpu"
            record_event(
                type(self).__name__, "fit", backend, reason="host-solve",
                detail="ordinary least squares is solved on the host", shape=X_checked.shape,
            )
        # Which solver path ran (gram, ritz, qr or the bit-identical lstsq), so
        # internal fallbacks are visible in the diagnostics.
        record_event(type(self).__name__, "fit", backend, reason=f"ols-{solution.method}",
                     shape=X_checked.shape)
        self._set_backend(backend)
        return self


def _count_targets(y) -> int:
    """Estimate target count for dispatch without converting or validating y."""
    shape = matrix_shape(y)
    if shape is not None:
        return shape[1]
    if isinstance(y, (list, tuple)) and y:
        row = y[0]
        if isinstance(row, (list, tuple, range)):
            return len(row)
        shape = getattr(row, "shape", None)
        if shape is not None and len(shape) == 1:
            return int(shape[0])
    return 1
