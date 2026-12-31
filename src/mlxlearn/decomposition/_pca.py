"""Principal Component Analysis (PCA), accelerated on Apple Silicon with Metal and MLX."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import Any

import numpy as np
from sklearn.decomposition import PCA as _SkPCA

from .._common.arrays import apply_row
from .._common.base import BackendMixin, mlx_guard, quiet_products
from .._common.config import get_tuning
from .._common.device import use_device
from .._common.diagnostics import record_event
from .._common.preparation import cast_float32_checked, record_columns
from .._common.rng import resolve_seed
from .._common.validation import (
    check_array,
    check_float32_range,
    check_is_fitted,
    is_plain_query,
    is_sparse,
    matrix_shape,
    plain_product,
    plain_values,
    proven_float32_finite,
    reaches_product,
    require_dense,
    validate_data,
)
from .._solvers.pca import (
    PCAConfig,
    choose_svd_solver,
    pca_inverse_transform,
    pca_inverse_transform_uses_gpu,
    pca_score_samples,
    pca_score_uses_gpu,
    pca_transform,
    pca_transform_uses_gpu,
    solve_pca,
    whitening_scale,
)
from ..exceptions import CapabilityError

__all__ = ["PCA"]


@contextmanager
def _solver_scope(estimator: str, operation: str, use_gpu: bool):
    """Guard MLX work and run it on the GPU; leave host work to NumPy and SciPy.

    The host routes call no MLX operation. Entering a CPU stream there would redirect
    the operations of every other thread, because MLX has one default device per
    process, and reporting SciPy's errors as MLX failures would mislead.
    """
    if use_gpu:
        with mlx_guard(estimator, operation), use_device("gpu"):
            yield
    else:
        with quiet_products():
            yield


def _validate_pca_n_components(
    n_components: Any,
    fit_svd_solver: str,
    n_samples: int,
    n_features: int,
) -> Any:
    """Validate and normalize ``n_components`` matching scikit-learn's exact contract."""
    if n_components is None:
        if fit_svd_solver != "arpack":
            resolved = min(n_samples, n_features)
        else:
            resolved = min(n_samples, n_features) - 1
    else:
        resolved = n_components

    if fit_svd_solver in ("full", "covariance_eigh"):
        if resolved == "mle":
            if n_samples < n_features:
                raise ValueError(
                    "n_components='mle' is only supported if n_samples >= n_features"
                )
        elif not 0 <= resolved <= min(n_samples, n_features):
            raise ValueError(
                f"n_components={resolved} must be between 0 and "
                f"min(n_samples, n_features)={min(n_samples, n_features)} with "
                f"svd_solver={fit_svd_solver!r}"
            )
    else:
        if isinstance(resolved, str):
            raise ValueError(
                f"n_components={resolved!r} cannot be a string with svd_solver='{fit_svd_solver}'"
            )
        if not 1 <= resolved <= min(n_samples, n_features):
            raise ValueError(
                f"n_components={resolved!r} must be between 1 and "
                f"min(n_samples, n_features)={min(n_samples, n_features)!r} with "
                f"svd_solver='{fit_svd_solver}'"
            )
        if fit_svd_solver == "arpack" and resolved == min(n_samples, n_features):
            raise ValueError(
                f"n_components={resolved!r} must be strictly less than "
                f"min(n_samples, n_features)={min(n_samples, n_features)!r} with "
                f"svd_solver='{fit_svd_solver}'"
            )
    return resolved


class PCA(BackendMixin, _SkPCA):
    """Principal Component Analysis (PCA) accelerated on Apple Silicon with MLX.

    A drop-in replacement for :class:`sklearn.decomposition.PCA` that accelerates
    dense data centering, covariance/Gram matrix formation, randomized subspace
    iteration, projection, reconstruction, and sample log-likelihood evaluation on
    the Metal GPU and Apple Accelerate unified memory.

    Parameters
    ----------
    n_components : int, float or 'mle', default=None
        Number of components to keep.
    copy : bool, default=True
        If False, data passed to fit are overwritten when using ``"full"``,
        ``"arpack"``, or ``"randomized"`` solvers.
    whiten : bool, default=False
        When True, the ``components_`` vectors are multiplied by the square root of
        ``n_samples`` and divided by the singular values to ensure uncorrelated
        outputs with unit component-wise variances.
    svd_solver : {'auto', 'full', 'covariance_eigh', 'arpack', 'randomized'}, default='auto'
        Solver to use.
    tol : float, default=0.0
        Tolerance for singular values computed by ``svd_solver == 'arpack'``.
    iterated_power : int or 'auto', default='auto'
        Number of iterations for the power method computed by
        ``svd_solver == 'randomized'``.
    n_oversamples : int, default=10
        Additional number of random vectors to sample the range of ``X`` for
        ``svd_solver == 'randomized'``.
    power_iteration_normalizer : {'auto', 'QR', 'LU', 'none'}, default='auto'
        Whether the power iteration normalizer uses QR, LU, or no normalization.
    random_state : int, RandomState instance or None, default=None
        Used when ``svd_solver`` == 'arpack' or 'randomized'.
    """

    def _narrow_input(
        self, X_checked: np.ndarray, *, use_gpu: bool, need_finite: bool
    ) -> np.ndarray | None:
        """Enforce the float32 capability; return the float32 copy the GPU will read.

        Wider input headed for the GPU has to be narrowed anyway, and that cast
        doubles as the range check: it is finite exactly when no value overflowed.
        Scanning the float64 array for its extremes first would read the whole
        input twice more, which measured as over half of a large fit. float32
        input cannot overflow and is borrowed by the solver as it is; the GPU
        validates its finiteness, so there is nothing to do and nothing to return.

        Input that stays on the host yields ``None``. Its range, and its finiteness
        when the caller has no later check for it (``need_finite``), are settled
        by one sum of squares instead of separate passes for the minimum, the
        maximum and the finiteness test.

        In every case the original array is inspected exactly only when the cheap
        test is inconclusive, so a finite float64 that overflows float32 stays a
        capability error and NaN/Inf stay scikit-learn's invalid-input error.
        """
        narrow = X_checked.dtype == np.float32
        if use_gpu:
            if narrow:
                return None
            X_f32, proven = cast_float32_checked(X_checked)
        else:
            X_f32 = None
            proven = (narrow and not need_finite) or proven_float32_finite(X_checked)
        if not proven:
            check_float32_range(X_checked, name="X")
            self._reject_nonfinite(X_checked)
        return X_f32

    def _reject_nonfinite(self, X_checked: np.ndarray) -> None:
        """Raise scikit-learn's own error if ``X_checked`` holds NaN or infinity."""
        check_array(X_checked, dtype=[np.float64, np.float32], input_name="X", estimator=self)

    def _fit_sklearn(self, X: Any, y: Any, return_transformed: bool) -> np.ndarray | None:
        """Hand the whole fit to stock scikit-learn and record that it did the work."""
        if return_transformed:
            raw_fit_transform = getattr(_SkPCA.fit_transform, "__wrapped__", _SkPCA.fit_transform)
            out = raw_fit_transform(self, X, y)
        else:
            _SkPCA.fit(self, X, y)
            out = None
        self._set_backend("sklearn")
        return out

    def _below_crossover(
        self, n_samples: int, n_features: int, fit_svd_solver: str
    ) -> tuple[bool, str]:
        """Whether stock scikit-learn is expected to win at this size.

        The answer depends on the solver, because the solver decides how much
        arithmetic each element of ``X`` buys and how many GPU round trips the
        fit needs. The floors below are where the GPU path beat scikit-learn for
        every dtype, data distribution, ``n_components`` and operation measured;
        see ``docs/benchmarks.md``.

        ``covariance_eigh`` reads ``X`` twice and then works on a ``d x d``
        matrix, so on narrow data the host BLAS is finished before a GPU round
        trip has paid for itself. From 512 features up the float32 eigensolve and
        the GPU Gram matrix win at every row count the solver is chosen for, so a
        problem is below the crossover only if it is small on both counts.

        ``randomized`` makes two GPU round trips per power iteration; their
        latency is a fixed cost of a few milliseconds that only large inputs repay.

        ``full`` and ``arpack`` stay on the host at every size. The GPU ``full``
        path wins by 3-5x on well-conditioned data, but a spectrum spanning more
        than about 1.5 decades, which is most real data, sends its trailing part
        through a host SVD that costs as much as scikit-learn's whole fit: it
        measured 0.54x-0.88x in float32 from 200 x 200 to 1500 x 1500. ARPACK's
        iteration runs in SciPy on the host either way. Both remain reachable with
        ``force_backend="mlx"``.
        """
        tuning = get_tuning()
        work = n_samples * n_features
        size = f"{n_samples} samples x {n_features} features"
        if fit_svd_solver == "covariance_eigh":
            if (
                work < tuning.pca_covariance_min_work
                and n_features < tuning.pca_covariance_min_features
            ):
                return True, (
                    f"{size} is below the PCA covariance_eigh crossover "
                    f"({tuning.pca_covariance_min_work} elements or "
                    f"{tuning.pca_covariance_min_features} features)"
                )
            return False, ""
        if fit_svd_solver == "randomized":
            if work < tuning.pca_randomized_min_work:
                return True, (
                    f"{size} is below the PCA randomized crossover "
                    f"({tuning.pca_randomized_min_work} elements)"
                )
            return False, ""
        return True, (
            f"svd_solver={fit_svd_solver!r} is served by LAPACK/ARPACK on the host "
            "at every size"
        )

    def _fitted_backend(self, operation: str = "predict"):
        """Backend of the fit, or the host when only the public attributes are there.

        Every quantity inference needs is a public NumPy attribute. A model whose
        ``components_`` and ``mean_`` were assigned by hand, or were left by an
        earlier fit when a refit failed, works in scikit-learn and works here.
        """
        if getattr(self, "_execution_backend_", None) is None:
            check_is_fitted(self, ["mean_", "components_"])
            return "sklearn" if self._mlxlearn_allow_fallback else "cpu"
        return super()._fitted_backend(operation)

    def _fit_impl(self, X: Any, y: Any = None, *, return_transformed: bool = False) -> np.ndarray | None:
        self._clear_backend()

        # Check sparse capability before validate_data so Layer 2 can fall back cleanly
        # while Layer 1 raises SparseInputError (a TypeError subclass). The float32
        # range is enforced after validation, by the cast the GPU path needs anyway.
        def check_capability() -> None:
            require_dense(X, estimator=type(self).__name__, operation="fit")

        # The crossover needs only the shape. When the input already has one, decide
        # before validating, so a fit that scikit-learn will serve is handed over
        # untouched.
        shape = matrix_shape(X)
        below, detail = False, ""
        if shape is not None and min(shape) > 0:
            below, detail = self._below_crossover(
                *shape, choose_svd_solver(*shape, self.n_components, self.svd_solver)
            )
        backend = self._select_backend(
            "fit",
            capability_check=check_capability,
            below_crossover=below,
            crossover_detail=detail,
            shape=shape,
        )
        if backend == "sklearn":
            return self._fit_sklearn(X, y, return_transformed)
        self._validate_params()

        # Validate array shape and convert to float64 / float32 without forcing an
        # upfront host finiteness pass when the GPU 1-pass kernel will validate it.
        values = plain_values(X)
        X_checked = validate_data(
            self,
            values,
            dtype=[np.float64, np.float32],
            accept_sparse=False,
            ensure_2d=True,
            copy=False,
            force_writeable=not self.copy,
            ensure_all_finite=False,
        )
        record_columns(self, X, values)

        n_samples, n_features = X_checked.shape
        fit_svd_solver = choose_svd_solver(
            n_samples, n_features, self.n_components, self.svd_solver
        )
        if X_checked.shape != shape:
            # Containers without a shape, or one that validation changed.
            below, detail = self._below_crossover(n_samples, n_features, fit_svd_solver)
            if below and backend != "cpu":
                backend = self._select_backend(
                    "fit",
                    below_crossover=True,
                    crossover_detail=detail,
                    shape=X_checked.shape,
                )
                if backend == "sklearn":
                    return self._fit_sklearn(X, y, return_transformed)

        self._fit_svd_solver = fit_svd_solver
        resolved_n_components = _validate_pca_n_components(
            self.n_components, fit_svd_solver, n_samples, n_features
        )

        try:
            # The solver validates finiteness itself, on the GPU or on the host.
            X_f32 = self._narrow_input(X_checked, use_gpu=backend == "mlx", need_finite=False)
        except CapabilityError as exc:
            # Raises for a directly imported estimator and under
            # fallback_policy="raise"; otherwise scikit-learn's float64 path serves it.
            self._handle_capability_error(exc, "fit", shape=X_checked.shape)
            return self._fit_sklearn(X, y, return_transformed)

        seed = resolve_seed(self.random_state) if fit_svd_solver in ("randomized", "arpack") else 0
        config = PCAConfig(
            n_components=resolved_n_components,
            whiten=bool(self.whiten),
            svd_solver=fit_svd_solver,
            tol=float(self.tol),
            iterated_power=self.iterated_power,
            n_oversamples=int(self.n_oversamples),
            power_iteration_normalizer=self.power_iteration_normalizer,
            seed=seed,
            prefer_gpu=(backend == "mlx"),
        )

        with _solver_scope(type(self).__name__, "fit", backend == "mlx"):
            try:
                solution = solve_pca(
                    X_checked,
                    config,
                    return_transformed=return_transformed,
                    X_f32=X_f32,
                )
            except ValueError:
                self._reject_nonfinite(X_checked)
                raise

        # Honor copy=False in-place centering contract when X was passed as a writeable
        # float64/float32 ndarray and solver is not covariance_eigh.
        if (
            not self.copy
            and fit_svd_solver != "covariance_eigh"
            and isinstance(X, np.ndarray)
            and X_checked is X
        ):
            X -= solution.mean

        self.mean_ = solution.mean
        self.components_ = np.ascontiguousarray(solution.components)
        self.explained_variance_ = np.ascontiguousarray(solution.explained_variance)
        self.explained_variance_ratio_ = np.ascontiguousarray(solution.explained_variance_ratio)
        self.singular_values_ = np.ascontiguousarray(solution.singular_values)
        self.n_samples_ = solution.n_samples
        self.n_components_ = solution.n_components
        self.noise_variance_ = solution.noise_variance

        if backend == "mlx" and not solution.used_gpu:
            backend = "cpu"
            record_event(type(self).__name__, "fit", backend, reason="host-solve", shape=X_checked.shape)
        self._set_backend(backend)
        return solution.transformed

    def fit(self, X: Any, y: Any = None) -> PCA:
        """Fit the PCA model with ``X``."""
        self._fit_impl(X, y, return_transformed=False)
        return self

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        """Fit the model with ``X`` and apply dimensionality reduction on ``X``."""
        out = self._fit_impl(X, y, return_transformed=True)
        return out  # type: ignore[return-value]

    def transform(self, X: Any) -> np.ndarray:
        """Apply dimensionality reduction to ``X``."""
        check_is_fitted(self)
        backend = self._note_inference("transform", shape=matrix_shape(X))
        if backend == "sklearn" or (self._mlxlearn_allow_fallback and is_sparse(X)):
            # scikit-learn's own expression, without its input validation.
            with quiet_products():
                scores = plain_product(self, X, self.components_)
                if scores is not None:
                    shift = np.reshape(self.mean_, (1, -1)) @ self.components_.T
                    scores = apply_row(np.subtract, scores, shift[0].astype(scores.dtype, copy=False))
                    if self.whiten:
                        scale = whitening_scale(self.explained_variance_).astype(scores.dtype, copy=False)
                        scores = apply_row(np.divide, scores, scale)
                    return scores
            raw_transform = getattr(_SkPCA.transform, "__wrapped__", _SkPCA.transform)
            return raw_transform(self, X)

        if is_sparse(X):
            require_dense(X, estimator=type(self).__name__, operation="transform")

        X_checked = X if is_plain_query(self, X) else validate_data(
            self,
            X,
            dtype=[np.float64, np.float32],
            accept_sparse=False,
            ensure_all_finite=False,
            reset=False,
        )
        use_gpu = backend == "mlx" and pca_transform_uses_gpu(
            X_checked, self.mean_, self.explained_variance_
        )
        # Checking the scores is cheaper than checking X.
        check_scores = use_gpu or (X_checked.dtype == np.float32 and reaches_product(self.components_))
        X_f32 = self._narrow_input(X_checked, use_gpu=use_gpu, need_finite=not check_scores)
        errors = np.errstate(over="ignore", invalid="ignore") if check_scores else nullcontext()
        with _solver_scope(type(self).__name__, "transform", use_gpu), errors:
            out = pca_transform(
                X_checked,
                self.mean_,
                self.components_,
                self.explained_variance_,
                whiten=bool(self.whiten),
                prefer_gpu=use_gpu,
                X_f32=X_f32,
            )
        if check_scores and not bool(np.isfinite(out).all()):
            self._reject_nonfinite(X_checked)
        return out

    def inverse_transform(self, X: Any) -> np.ndarray:
        """Transform data back to its original feature space."""
        check_is_fitted(self)
        backend = self._note_inference("inverse_transform", shape=matrix_shape(X))
        if backend == "sklearn":
            return _SkPCA.inverse_transform(self, X)

        if is_sparse(X):
            require_dense(X, estimator=type(self).__name__, operation="inverse_transform")

        X_checked = check_array(
            X,
            input_name="X",
            dtype=[np.float64, np.float32],
            accept_sparse=False,
        )
        use_gpu = backend == "mlx" and pca_inverse_transform_uses_gpu(X_checked, self.components_)
        # check_array above already established finiteness.
        X_f32 = self._narrow_input(X_checked, use_gpu=use_gpu, need_finite=False)
        with _solver_scope(type(self).__name__, "inverse_transform", use_gpu):
            return pca_inverse_transform(
                X_checked,
                self.mean_,
                self.components_,
                self.explained_variance_,
                whiten=bool(self.whiten),
                prefer_gpu=use_gpu,
                X_f32=X_f32,
            )

    def score_samples(self, X: Any) -> np.ndarray:
        """Return the log-likelihood of each sample under the probabilistic PCA model."""
        check_is_fitted(self)
        backend = self._note_inference("score_samples", shape=matrix_shape(X))
        if backend == "sklearn":
            return _SkPCA.score_samples(self, X)

        if is_sparse(X):
            require_dense(X, estimator=type(self).__name__, operation="score_samples")

        nv = float(self.noise_variance_)
        use_woodbury = not self.whiten and nv > 0.0 and self.n_components_ > 0
        X_checked = validate_data(
            self,
            X,
            dtype=[np.float64, np.float32],
            accept_sparse=False,
            ensure_all_finite=False,
            reset=False,
        )
        # When noise is small, subtracting two terms scaled by its inverse
        # amplifies rounding in the projections and in the fitted components.
        use_residual = use_woodbury and nv <= 1e-3 * float(self.explained_variance_.max())
        use_gpu = (
            backend == "mlx" and use_woodbury and not use_residual
            and pca_score_uses_gpu(X_checked, self.components_)
        )
        X_f32 = self._narrow_input(X_checked, use_gpu=use_gpu, need_finite=True)
        if not use_woodbury:
            return _SkPCA.score_samples(self, X_checked)
        with _solver_scope(type(self).__name__, "score_samples", use_gpu):
            out = pca_score_samples(
                X_checked,
                self.mean_,
                self.components_,
                self.explained_variance_,
                self.noise_variance_,
                prefer_gpu=use_gpu,
                use_residual=use_residual,
                X_f32=X_f32,
            )
        if use_gpu and not bool(np.isfinite(out).all()):
            self._reject_nonfinite(X_checked)
        return out

    def score(self, X: Any, y: Any = None) -> float:
        """Return the average log-likelihood of all samples."""
        return float(np.mean(self.score_samples(X)))
