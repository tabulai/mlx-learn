"""Dense Ridge regression with CPU and Metal solvers."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge as _StockRidge

from .._common.base import BackendMixin, mlx_guard
from .._common.config import get_config, get_tuning
from .._common.validation import require_dense, validate_data
from .._kernels.ridge_host import checked_dense_arrays, dense_array_layout, fused_primal_moments
from .._solvers.ols import _check_process
from ..exceptions import UnsupportedParameterError
from ._linear import _checked_small_arrays, _safe_shape, _sample_weight_as_stock, _targets_as_stock

__all__ = ["Ridge"]


class Ridge(BackendMixin, _StockRidge):
    """Dense L2-regularized linear regression on CPU and Apple GPUs.

    Accepts one penalty or a penalty per target, sample weights and an
    optional unpenalized intercept. With the default solver, the fit chooses
    a numerical method from the design shape and verifies mixed-precision
    results against the original data. The fitted coefficients have the input
    floating-point dtype. All training inputs may be reused after fitting.

    The inherited constructor follows scikit-learn's Ridge API. Direct use
    supports dense unconstrained fits with solver="auto" or "cholesky".
    The patched estimator delegates sparse, positive and other explicit
    solvers to the original scikit-learn implementation.
    """

    _mlxlearn_supports_multi_output = True

    def _check_capability(self, X):
        require_dense(X, estimator="Ridge")
        if self.positive:
            raise UnsupportedParameterError(
                "Ridge requires an unconstrained fit on the accelerated path.",
                parameter="positive", value=self.positive,
            )
        if self.solver not in ("auto", "cholesky"):
            raise UnsupportedParameterError(
                f"Ridge does not implement the requested {self.solver!r} solver.",
                parameter="solver", value=self.solver,
            )

    def fit(self, X, y, sample_weight=None):
        """Fit the model, including validation and centering of the training data."""
        _check_process("Ridge")
        self._clear_backend()
        self.__dict__.pop("ridge_method_", None)
        # For the ordinary constructor the only varying parameter is a finite
        # nonnegative float. Keep sklearn's version-specific checks for every
        # other configuration, including NumPy scalar types and array penalties.
        ordinary = (type(self.alpha) is float and 0 <= self.alpha < float("inf")
                    and self.fit_intercept is True and self.copy_X is True
                    and self.max_iter is None and type(self.tol) is float and self.tol == 1e-4
                    and type(self.solver) is str and self.solver == "auto"
                    and self.positive is False and self.random_state is None)
        if not ordinary:
            self._validate_params()
        shape = _safe_shape(X)
        tuning = get_tuning()
        small = (shape is None or min(shape) < tuning.ridge_min_dimension
                 or shape[0] * shape[1] < tuning.ridge_min_work)
        # For compact, square and shared-penalty multioutput problems, stock's
        # single factorization is inexpensive. Reserve GPU setup and iterative
        # certification for the shapes where they pay back in end-to-end fits.
        stock_crossover = False
        if (shape is not None and min(shape) >= 192 and ordinary and self.alpha > 0
                and sample_weight is None and get_config().device == "auto"):
            rows, features = shape
            short, long = sorted(shape)
            target_shape = _safe_shape(y)
            many_targets = target_shape is not None and target_shape[1] > 8
            stock_crossover = (rows * features <= 8_388_608
                               or long < 2 * short or (many_targets and short <= 2_048))
        if (not small and not ordinary and shape is not None and self.solver == "auto"
                and type(X) is np.ndarray and X.flags.c_contiguous and isinstance(self.alpha, np.ndarray)):
            # One shared host factorization avoids device startup on compact
            # shifted systems. An explicit GPU choice still runs the Metal solver.
            from .._kernels.ridge_shift_host import compact_shifts

            small = compact_shifts(shape, self.alpha)
        native_probe = None
        if (not small and not stock_crossover and get_config().device == "auto"
                and self.solver == "auto" and isinstance(X, np.ndarray)
                and X.flags.c_contiguous and X.dtype in (np.float32, np.float64)
                and isinstance(y, np.ndarray) and y.size == len(X)
                and 256 <= min(shape) <= 16_384 and min(shape) % 4 == 0 and X.size < 2**32):
            from .._kernels.ridge_aot import prepare_fit

            native_probe = prepare_fit
        backend = self._select_backend(
            "fit", capability_check=lambda: self._check_capability(X),
            prefer_cpu=small, native_gpu=native_probe, shape=shape, below_crossover=stock_crossover,
            crossover_detail="compact or shared-penalty dense Ridge fit",
        )
        if backend == "sklearn":
            super().fit(X, y, sample_weight=sample_weight)
            self._set_backend("sklearn")
            return self

        x_center = moments = None
        if (backend == "cpu" and dense_array_layout(X, y) and X.shape[1] <= 256
                and (sample_weight is not None or y.size != len(X)
                     or len(X) > 2048 or X.shape[1] > 32)
                and (sample_weight is None or
                     (type(sample_weight) is np.ndarray and sample_weight.shape == (len(X),)
                      and sample_weight.dtype == X.dtype and np.isfinite(sample_weight).all()
                      and np.min(sample_weight) >= 0 and np.max(sample_weight) > 0))):
            moments = fused_primal_moments(X, y, sample_weight, self.fit_intercept)
        if (backend == "mlx" and self.fit_intercept and sample_weight is None
                and dense_array_layout(X, y) and np.isfinite(y).all()):
            from .._solvers.ridge import checked_center

            x_center = checked_center(X)
        if (moments is not None or x_center is not None or _checked_small_arrays(X, y)
                or checked_dense_arrays(X, y)):
            # Plain ndarrays carry no feature names. Reset metadata on every
            # successful refit, including after training on a named DataFrame.
            self.n_features_in_ = X.shape[1]
            self.__dict__.pop("feature_names_in_", None)
            checked_y = y
        else:
            X, checked_y = validate_data(
                self, X, y, dtype=[np.float64, np.float32], y_numeric=True, multi_output=True,
            )
        y = checked_y if checked_y.dtype == X.dtype else _targets_as_stock(checked_y, X.dtype)
        weights = sample_weight if moments is not None else None
        if sample_weight is not None and moments is None:
            weights = _sample_weight_as_stock(sample_weight, X)
            if not np.isfinite(weights).all():
                raise ValueError("sample_weight must contain only finite values.")
            if self.fit_intercept and not np.any(weights):
                raise ZeroDivisionError("Weights sum to zero, can't be normalized")

        penalties = np.asarray(self.alpha, dtype=X.dtype).ravel()
        n_targets = 1 if y.ndim == 1 else y.shape[1]
        if penalties.size not in (1, n_targets):
            raise ValueError(
                f"Number of targets and number of penalties do not correspond: {penalties.size} != {n_targets}"
            )
        if not np.isfinite(penalties).all() or np.any(penalties < 0):
            raise ValueError("Ridge penalties must be finite and non-negative.")

        with mlx_guard("Ridge", "fit"):
            result = None
            if moments is None and backend == "cpu" and weights is None and n_targets == 1:
                from .._solvers.ridge_small import try_small_ridge

                result = try_small_ridge(X, y, penalties, fit_intercept=self.fit_intercept)
            if result is None:
                from .._solvers.ridge import solve_ridge

                result = solve_ridge(
                    X, y, alpha=penalties, fit_intercept=self.fit_intercept, sample_weight=weights,
                    backend=backend, allow_iterative=self.solver == "auto", x_center=x_center, moments=moments,
                    deferred_device=native_probe is not None and not tuning.force_backend,
                )
        self.coef_ = result.coef[0] if n_targets == 1 else result.coef
        self.intercept_ = (result.intercept[0] if y.ndim == 1 else result.intercept) if self.fit_intercept else 0.0
        self.n_iter_ = None
        self.ridge_method_ = result.method
        self.solver_ = {"metal-cg": "cg", "metal-block-cg": "cg", "metal-nystrom-cg": "cg",
                        "metal-gram": "cholesky", "mixed-cholesky": "cholesky"}.get(result.method, result.method)
        self._set_backend(result.backend)
        self._backend_event("fit", result.backend, reason=result.method, shape=X.shape)
        return self

    def predict(self, X):
        """Predict from the materialized host coefficients."""
        _check_process("Ridge")
        backend = getattr(self, "_execution_backend_", None)
        if backend is not None and get_config().diagnostics:
            self._note_inference("predict", shape=_safe_shape(X))
        # A small dense query otherwise spends more time in sklearn's general
        # input adapter than in the dot product. Let it handle names, invalid
        # values, feature mismatches, sparse matrices and externally fitted state.
        if (backend in ("mlx", "cpu") and type(X) is np.ndarray and X.ndim == 2
                and 0 < X.size <= 65_536 and X.shape[1] == self.n_features_in_
                and X.dtype in (np.float32, np.float64) and not hasattr(self, "feature_names_in_")
                and np.isfinite(X).all()):
            return X @ self.coef_.T + self.intercept_
        return super().predict(X)
