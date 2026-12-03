"""Dense Lasso and ElasticNet with shared CPU and Metal fit routines."""

from __future__ import annotations

import numbers
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet as _StockElasticNet
from sklearn.linear_model import Lasso as _StockLasso

from .._common.base import BackendMixin, mlx_guard
from .._common.config import get_config, get_tuning
from .._common.validation import require_dense, validate_data
from .._kernels.ridge_host import (
    checked_dense_arrays,
    coordinate_gram_available,
    dense_array_layout,
)
from .._solvers.ols import _check_process
from ..exceptions import UnsupportedParameterError
from ._linear import _checked_small_arrays, _safe_shape, _sample_weight_as_stock, _targets_as_stock

__all__ = ["ElasticNet", "Lasso"]


class _CoordinateRegression(BackendMixin):
    _mlxlearn_supports_multi_output = True

    def _check_capability(self, X, check_input):
        require_dense(X, estimator=type(self).__name__)
        for name, allowed, value in (
            ("alpha", self.alpha > 0, self.alpha),
            ("check_input", check_input, check_input),
            ("selection", self.selection == "cyclic", self.selection),
            ("precompute", isinstance(self.precompute, (bool, np.bool_)), self.precompute),
            ("max_iter", self.max_iter is not None, self.max_iter),
            ("copy_X", self.copy_X or not self._mlxlearn_allow_fallback, self.copy_X),
        ):
            if not allowed:
                raise UnsupportedParameterError(
                    f"{type(self).__name__} cannot accelerate the requested {name} setting.",
                    parameter=name, value=value,
                )

    def fit(self, X, y, sample_weight=None, check_input=True):
        """Fit each target with the requested L1 or elastic-net penalty."""
        name = type(self).__name__
        _check_process(name)
        self._clear_backend()
        self.__dict__.pop("coordinate_method_", None)
        self._validate_params()
        shape = _safe_shape(X)
        config = get_config()
        tuning = get_tuning()
        small = (shape is None or shape[0]*shape[1] < 131_072 or shape[1] < 16)
        plain_layout = sample_weight is None and dense_array_layout(X, y)
        native_first_fit = (plain_layout and y.size == X.shape[0] and X.shape[1] % 8 == 0
                            and isinstance(self.precompute, (bool, np.bool_)) and not self.precompute
                            and self.l1_ratio > 0 and self.max_iter is not None and self.max_iter >= 20
                            and self.tol >= 1e-5 and y.flags.c_contiguous and y.flags.aligned
                            and coordinate_gram_available(X))
        deferred_gpu = config.device == "gpu" and not tuning.force_backend and native_first_fit
        native_probe = None
        if deferred_gpu:
            from .._kernels.ridge_aot import installed

            native_probe = installed
        backend = self._select_backend(
            "fit", capability_check=lambda: self._check_capability(X, check_input),
            prefer_cpu=True, below_crossover=config.device == "auto" and small,
            crossover_detail="compact dense coordinate descent fit", shape=shape,
            native_gpu=native_probe, native_gpu_forced=deferred_gpu,
        )
        if backend == "sklearn":
            super().fit(X, y, sample_weight=sample_weight, check_input=check_input)
            self._set_backend("sklearn")
            return self

        use_metal = backend == "mlx" or (config.device == "auto" and not tuning.force_backend)
        dense_metal = False
        x_center = None
        first_fit = None
        if plain_layout:
            n, d = X.shape
            # Accelerate's parallel SYRK is faster in this float32 range
            # than opening Metal. Wider dense fits can use the Metal solver.
            host_gram = (backend == "cpu" and not self.precompute and self.tol >= 1e-5
                         and coordinate_gram_available(X))
            if (use_metal and not host_gram and 32768 <= n <= 131072 and 384 <= d <= 1024
                    and d % 8 == 0 and n >= 16*d and y.size == n and self.max_iter >= 20
                    and self.tol >= 1e-5):
                # A strong penalty relative to the response scale often leaves
                # a small CPU working set. Keep that case off the startup path.
                probe = y[::max(1, n//256)].astype(np.float64)
                with np.errstate(over="ignore", invalid="ignore"):
                    scale = probe.std() if self.fit_intercept else np.sqrt(np.mean(probe**2))
                if np.isfinite(scale) and self.alpha*self.l1_ratio*np.sqrt(d) < .4*scale:
                    from .._kernels.ridge_aot import prepare_fit, start_coordinate_fit

                    if backend == "mlx" and native_first_fit:
                        first_fit = start_coordinate_fit(X, y)
                    if first_fit is None:
                        dense_metal = prepare_fit()
            if self.fit_intercept and np.isfinite(y).all():
                from .._solvers.ridge import checked_center

                x_center = checked_center(X)
        plain = x_center is not None or _checked_small_arrays(X, y) or checked_dense_arrays(X, y)
        X, y = validate_data(self, X, y, dtype=[np.float64, np.float32], y_numeric=True,
                             multi_output=True, skip_check_array=plain)
        target = y if y.dtype == X.dtype else _targets_as_stock(y, X.dtype)
        weights = None
        if sample_weight is not None and not isinstance(sample_weight, numbers.Number):
            weights = _sample_weight_as_stock(sample_weight, X)
        k = 1 if target.ndim == 1 else target.shape[1]
        initial = np.zeros((k, X.shape[1]))
        if self.warm_start and hasattr(self, "coef_"):
            previous = np.atleast_2d(self.coef_)
            if previous.shape != initial.shape:
                raise ValueError(f"Warm-start coefficients have shape {previous.shape}, expected {initial.shape}.")
            initial[:] = np.maximum(previous, 0.) if self.positive else previous

        from .._solvers.coordinate_descent import solve_coordinate_descent

        with mlx_guard(name, "fit"), np.errstate(over="ignore", invalid="ignore", under="ignore"):
            solution = solve_coordinate_descent(
                X, target, weights, initial, alpha=float(self.alpha), l1_ratio=float(self.l1_ratio),
                fit_intercept=self.fit_intercept, positive=self.positive, precompute=self.precompute,
                tol=float(self.tol), max_iter=int(self.max_iter), force_metal=backend == "mlx",
                use_metal=use_metal, x_center=x_center, dense_metal=dense_metal, first_fit=first_fit,
            )
        if deferred_gpu and solution.backend != "mlx":
            from .._common.device import resolve_device

            resolve_device("gpu")
        self.coef_ = solution.coef[0] if k == 1 else solution.coef
        self.dual_gap_ = solution.gaps[0] if k == 1 else solution.gaps
        self.n_iter_ = solution.iterations[0] if k == 1 else solution.iterations
        if self.fit_intercept:
            self.intercept_ = solution.intercept[0] if target.ndim == 1 else solution.intercept
        else:
            self.intercept_ = 0.
        self.coordinate_method_ = solution.method
        self._set_backend(solution.backend)
        self._backend_event("fit", solution.backend, reason=solution.method, shape=X.shape)
        for gap, converged in zip(solution.gaps, solution.converged, strict=True):
            if not converged:
                warnings.warn(
                    f"Objective did not converge. Increase max_iter or regularization. Duality gap: {gap:.3e}.",
                    ConvergenceWarning, stacklevel=2,
                )
        return self

    def predict(self, X):
        """Predict using the fitted coefficients."""
        _check_process(type(self).__name__)
        if getattr(self, "_execution_backend_", None) is not None:
            self._note_inference("predict", shape=_safe_shape(X))
        return super().predict(X)


class ElasticNet(_CoordinateRegression, _StockElasticNet):
    """Elastic-net regression for dense single- or multi-target data.

    Minimizes half the mean squared residual plus the scikit-learn L1 and L2
    penalties. Supports sample weights, positivity, warm starts and cyclic
    coordinate descent. Eligible Metal fits verify their dual gap on the
    original data. Fitting reads the design without changing caller arrays.
    """


class Lasso(_CoordinateRegression, _StockLasso):
    """L1-regularized regression for dense single- or multi-target data.

    Uses the same coordinate descent and dual-gap check as ElasticNet with
    an L1 ratio of one. Use a positive penalty and cyclic selection.
    """
