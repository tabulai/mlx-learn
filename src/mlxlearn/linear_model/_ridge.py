"""Dense Ridge regression with CPU and Metal solvers."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge as _StockRidge

from .._common.base import mlx_guard
from .._common.config import get_config, get_tuning
from .._common.preparation import record_array_features, record_columns
from .._common.threads import check_process
from .._common.validation import matrix_shape, plain_values, require_dense, validate_data
from .._kernels.ridge_host import (
    checked_dense_arrays,
    dense_array_layout,
    fused_primal_moments,
    prepare_fit,
    row_major,
)
from .._solvers.ridge_small import try_small_ridge
from ..exceptions import UnsupportedParameterError
from ._prediction import LinearPredictor
from ._regression import _checked_small_arrays, _sample_weight_as_stock, _targets_as_stock

__all__ = ["Ridge"]


def _rows_pay(rows, columns, *, one_target, weighted, center):
    """Whether a fit on the CPU gains from having column-ordered data converted to rows.

    Two kernels need rows: the solver for small tables, and the one that forms the
    moments in a single pass, which saves more if the data have to be centered or
    weighted. Below 32,768 values the conversion is a serial one.
    """
    if rows <= 2048 and columns <= min(32, rows) and one_target and not weighted:
        return True
    if rows * columns < 32_768:
        return False
    if center or weighted:
        return rows >= (5 if columns <= 256 else 8) * columns
    return rows >= 80 * columns


def _prepare_single_gpu(X, x_center, alpha, fit_intercept, *, native):
    """Screen one target before solver imports. None leaves screening to the solver."""
    limits = np.finfo(np.float32)
    if not limits.tiny <= alpha <= limits.max:
        return False
    n, d = X.shape
    side = min(n, d)
    if not (native and 256 <= side <= 16_384 and side % 4 == 0
            and X.size < 2**32 and X.flags.c_contiguous and X.flags.aligned):
        return None
    if d <= n:
        if fit_intercept and x_center is None:
            return None
        from .._solvers._centering import _units_differ

        x, offset = x_center[:2] if x_center is not None else (X, None)
        if _units_differ(x, offset, float(alpha)):
            return False
    # Overlap native device creation with loading the solver. If the native
    # kernels aren't installed, the solver checks MLX availability on demand.
    prepare_fit()
    return True


class Ridge(LinearPredictor, _StockRidge):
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
        check_process("Ridge")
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
        shape = matrix_shape(X)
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
            target_shape = matrix_shape(y)
            many_targets = target_shape is not None and target_shape[1] > 8
            stock_crossover = (rows * features <= 8_388_608
                               or long < 2 * short or (many_targets and short <= 2_048))
        if (not small and not ordinary and shape is not None and self.solver == "auto"
                and type(X) is np.ndarray and X.flags.c_contiguous and isinstance(self.alpha, np.ndarray)):
            # One shared host factorization avoids device startup on compact
            # shifted systems. An explicit GPU choice still runs the Metal solver.
            from .._kernels.ridge_shift_host import compact_shifts

            small = compact_shifts(shape, self.alpha)
        # The solver can try native Metal and check MLX availability on demand.
        # Wait for the validated penalties and centered feature scales before
        # starting either runtime. Keep the existing large-design preprocessing.
        defer_device = get_config().device == "auto" and not tuning.force_backend
        backend = self._select_backend(
            "fit", capability_check=lambda: self._check_capability(X),
            prefer_cpu=small, native_gpu=lambda: defer_device, shape=shape, below_crossover=stock_crossover,
            crossover_detail="compact or shared-penalty dense Ridge fit",
        )
        if backend == "sklearn":
            super().fit(X, y, sample_weight=sample_weight)
            self._set_backend("sklearn")
            return self

        source, values, y = X, plain_values(X), plain_values(y)
        if backend == "mlx" or (shape is not None and _rows_pay(
                *shape, one_target=getattr(y, "size", shape[0]) == shape[0],
                weighted=sample_weight is not None, center=self.fit_intercept)):
            values = row_major(values)
        X = values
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
            from .._solvers._centering import checked_center

            x_center = checked_center(X)
        if (moments is not None or x_center is not None or _checked_small_arrays(X, y)
                or checked_dense_arrays(X, y)):
            record_array_features(self, X)
            checked_y = y
        else:
            X, checked_y = validate_data(
                self, X, y, dtype=[np.float64, np.float32], y_numeric=True, multi_output=True,
            )
        record_columns(self, source, values)
        if type(y) is not np.ndarray or checked_y is not y or y.dtype != X.dtype:
            # Validation passes sparse targets through and turns None in an object
            # target into NaN. Stock's cast rejects both.
            y = _targets_as_stock(checked_y, X.dtype)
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
        if not ((penalties >= 0) & (penalties < np.inf)).all():
            raise ValueError("Ridge penalties must be finite and non-negative.")

        with mlx_guard("Ridge", "fit"):
            result = None
            if moments is not None:
                from .._solvers.ridge_direct import try_moments

                result = try_moments(moments, penalties, X.dtype, self.fit_intercept, self.solver == "auto", weights)
            elif backend == "cpu" and weights is None and n_targets == 1:
                result = try_small_ridge(X, y, penalties, fit_intercept=self.fit_intercept)
            if result is None:
                gpu_eligible = None
                if backend == "mlx" and defer_device and n_targets == 1:
                    gpu_eligible = _prepare_single_gpu(
                        X, x_center, penalties[0], self.fit_intercept,
                        native=self.solver == "auto" and weights is None,
                    )
                from .._solvers.ridge import solve_ridge

                result = solve_ridge(
                    X, y, alpha=penalties, fit_intercept=self.fit_intercept, sample_weight=weights,
                    backend=backend, allow_iterative=self.solver == "auto", x_center=x_center,
                    moments_rejected=moments is not None,
                    deferred_device=defer_device, gpu_eligible=gpu_eligible,
                    force_gpu=get_config().device == "gpu",
                )
        self.coef_ = result.coef[0] if n_targets == 1 else result.coef
        self.intercept_ = (result.intercept[0] if y.ndim == 1 else result.intercept) if self.fit_intercept else 0.0
        self.n_iter_ = None
        self.ridge_method_ = result.method
        self.solver_ = {"metal-cg": "cg", "metal-block-cg": "cg", "metal-nystrom-cg": "cg",
                        "metal-gram": "cholesky", "mixed-cholesky": "cholesky",
                        "shared-cholesky": "cholesky", "tridiagonal": "cholesky"}.get(result.method, result.method)
        self._set_backend(result.backend)
        self._backend_event("fit", result.backend, reason=result.method, shape=X.shape)
        return self
