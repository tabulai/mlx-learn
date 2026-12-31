"""C-support-vector classification, accelerated with MLX.

The estimator subclasses :class:`sklearn.svm.SVC`. That is what makes the drop-in
promise real: the constructor signature, ``get_params``/``set_params``, the
parameter constraints and the estimator tags are inherited rather than restated,
so ``clone``, ``Pipeline``, ``GridSearchCV`` and ``isinstance`` keep working, and
``super().fit(...)`` *is* stock scikit-learn for the patching layer to fall back
to. Layer 1 never calls that fallback — ``_mlxlearn_allow_fallback`` is ``False``,
so a capability mismatch raises.

What is actually solved here is LIBSVM's C-SVC dual, exactly, by the native solvers
in ``_solvers/block_smo.py`` (128 samples or more, and smaller problems that resist
pair updates) and ``_solvers/native_smo.py``, with ``_solvers/smo.py`` as a portable
fallback.
There is no random-feature approximation, no subsampled
training set and no ridge surrogate anywhere in this path. Those things make a
different classifier; shipping one under this class's name would mean every
accuracy number a user measured was measured on something other than what the
name says.

The three places where matching scikit-learn is fiddlier than it looks:

**The one-vs-one subproblem ordering.** LIBSVM builds the subproblem for classes
``(i, j)`` as *all class-i rows in ascending order, then all class-j rows*, labels
``+1`` then ``-1``. It is not the ascending union. Everything downstream —
``support_``'s grouping, ``dual_coef_``'s block layout, and the working-set
tie-breaks that decide which margin points end up with a nonzero α — is stated in
that ordering, so mlxlearn adopts it rather than reindexing afterwards.

**The binary sign flip.** For two classes scikit-learn negates the public
``dual_coef_`` and ``intercept_`` relative to LIBSVM's, and negates
``decision_function`` to match, so that a positive decision value means
``classes_[1]``. For three or more classes it does not. mlxlearn keeps LIBSVM's
convention internally, in ``_pair_weights_``/``_pair_rho_``, and applies the flip
only at the public boundary — one place to be right instead of several.

**``dual_coef_``'s block layout.** Pair ``(i, j)``'s weights are split across two
different *rows* of ``dual_coef_``: the class-i half lands in row ``j-1`` and the
class-j half in row ``i``. Every other entry of those two column ranges stays
exactly zero. The layout is not verifiable by looking at the array — it is
verifiable by checking that the decision function it produces matches
scikit-learn's, which is how it was checked.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from functools import partial
from math import comb

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC as _SkSVC
from sklearn.utils.validation import column_or_1d

from .._common.arrays import NUMPY_FLOAT, as_float32
from .._common.base import BackendMixin, mlx_guard
from .._common.config import get_config, get_tuning
from .._common.device import physical_memory_bytes, resolve_device
from .._common.labels import encode_labels, encoded_class_weight
from .._common.threads import dispatch_lost, host_threads, parallel_map
from .._common.validation import (
    check_consistent_length,
    check_float32_range,
    check_is_fitted,
    check_sample_weight,
    convert_array_like,
    matrix_shape,
    reject_negative_weights,
    require_dense,
    require_supported_params,
    validate_data,
)
from .._kernels import svc_cpu
from .._kernels.kernels import (
    SUPPORTED_KERNELS,
    KernelSpec,
    build_kernel_rows,
    fits_float32,
    kernel_diagonal,
    kernel_matrix,
    kernel_overflows,
    largest_squared_norm,
    offset_from_origin,
    resolve_gamma,
)
from .._kernels.svc_predict import PreparedKernel
from .._solvers import block_smo, native_smo
from .._solvers.smo import SMOConfig, solve_c_svc
from ..exceptions import CapabilityError, UnsupportedInputError, UnsupportedParameterError

__all__ = ["SVC", "MLXSVCMixin"]

_SUPPORTED_SHAPES = ("ovo", "ovr")

#: Pairs from this size use working-set decomposition; smaller ones the pair solver,
#: which hands over a problem that is not solved after ``_PAIR_STEPS`` updates.
_WORKING_SET_MIN = 128
_PAIR_STEPS = 1000
#: Gram entries over all pairs from which independent pairs are solved on threads.
_PARALLEL_ENTRIES = 1 << 17
#: ... and from this many entries in an average pair; handing over smaller pairs costs more.
_PARALLEL_PAIR = 1 << 14
#: Decision values from up to this many kernel values (queries times support vectors) take
#: less time on the CPU than a round trip to the GPU, for any number of features (M4 Max).
_HOST_KERNEL_VALUES = 1 << 17


def _working_set_size(spec, n_samples, cache_rows):
    """Size for the decomposition solver, or 0 where it does not apply."""
    if spec.kernel not in ("linear", "rbf", "poly"):
        return 0
    if spec.kernel == "poly" and spec.coef0 < 0:
        return 0
    if cache_rows >= n_samples:
        return min(64, n_samples)
    # The bounded path owns cached rows plus a temporary missing-row batch.
    # Budget both; very small caches keep the two-row sequential optimizer.
    available = cache_rows // 2
    return min(64, available) if available >= (32 if spec.kernel == "linear" else 4) else 0


def _kernel_rank(spec, n_features):
    """Largest rank of the centred kernel matrix that the features allow, if small."""
    if spec.kernel == "linear":
        return n_features
    if spec.kernel == "poly" and max(n_features, spec.degree) <= 256:
        return comb(n_features + spec.degree - (spec.coef0 == 0), spec.degree)
    return None


def _pair_gram(gram, size, first, count, second):
    """The kernel matrix of a pair, copied from the matrix of all samples."""
    out = np.empty((size, size), dtype=gram.dtype)
    a, b = slice(first, first + count), slice(second, second + size - count)
    out[:count, :count], out[:count, count:] = gram[a, a], gram[a, b]
    out[count:, :count], out[count:, count:] = gram[b, a], gram[b, b]
    return out


def _hard_margin(solved):
    """Pass on the solutions for ``C=inf``, which exist only where the classes can be separated."""
    try:
        yield from solved
    except ValueError as error:
        raise UnsupportedInputError(
            "C=inf allows no training errors, but no hyperplane in the feature space of this "
            "kernel separates the classes. Use a finite C.", reason="not-separable",
        ) from error


def _ordered_linear_weights(support, pair_weights):
    # Match the float64 reconstruction used to certify the native linear
    # solver. BLAS may sum in another order or fuse multiply-adds, enough
    # to move the margin when the dual coefficients nearly cancel.
    weights = np.zeros((support.shape[1], pair_weights.shape[1]))
    for row, coefficient in zip(support, pair_weights, strict=True):
        weights += row[:, None] * coefficient
    return weights


def _solve_pair(spec, y, C, k_diag, config, *, rank=None, gram=None, rows=None, span=None, samples=None):
    """Solve one one-vs-one subproblem; return its state and the solver's name.

    ``gram`` holds this pair's kernel matrix, or with ``span`` the matrix of every
    active sample, of which the pair occupies two row ranges. Without it ``rows``
    evaluates kernel rows on demand and ``config.cache_rows`` bounds what stays
    resident. ``samples`` are the float64 rows of both classes for a linear kernel.
    Worker threads run this, and tuning is per thread, so do not read it.
    """
    width = _working_set_size(spec, len(y), config.cache_rows) if block_smo.available() else 0
    decompose = partial(
        block_smo.solve_c_svc, y, C, k_diag, None if rows is None else rows.rows,
        working_set_size=width, rank=rank, samples=samples,
    )
    if width and len(y) >= _WORKING_SET_MIN:
        return decompose(config, gram=gram, span=span), "native_working_set"
    if span is not None:
        gram = _pair_gram(gram, len(y), *span)
    # Rows of a materialized Gram are views, so the LRU adds no memory here.
    fetch = rows.row if gram is None else gram.__getitem__
    try:
        state = native_smo.solve_c_svc(
            y, C, k_diag, fetch, config, gram=gram, max_iter=min(config.max_iter, _PAIR_STEPS) if width else None)
    except ValueError:
        if not width or samples is None:
            raise
        # The rounded entries let a coefficient overflow. The float64 samples need not.
        return decompose(config, gram=gram), "native_working_set"
    if state is not None:
        # Rounding moves a gradient by up to 2**-24 times the coefficients and the kernel.
        error = 0.0 if samples is None else 2.0**-24 * k_diag.max() * state.alpha.sum()
        if width and not error <= 256:  # Not a solution of the rounded problem either. Begin again, with every update.
            return decompose(config, gram=gram), "native_working_set"
        if width and state.n_iter < config.max_iter and (16 * error > config.tol or not state.converged):
            rest = decompose(replace(config, max_iter=config.max_iter - state.n_iter), gram=gram, start=state.alpha)
            return replace(rest, n_iter=rest.n_iter + state.n_iter), "native_working_set"
        return state, "native_shrinking" if config.shrinking else "native_pair"
    return solve_c_svc(y, C, k_diag, fetch, config), "portable"


def ovr_decision_function(
    predictions: np.ndarray, confidences: np.ndarray, n_classes: int
) -> np.ndarray:
    """Turn one-vs-one votes into one-vs-rest decision values.

    Reimplements the ~15 lines of scikit-learn's ``_ovr_decision_function``, which
    is private and whose rename in any release would make this module
    unimportable. The result is the vote count plus a tie-breaking term built from
    the summed pairwise confidences and scaled into ``(-1/3, 1/3)`` so that it can
    order samples inside a vote level without ever moving one across a level.

    Parameters
    ----------
    predictions : ndarray of shape (n_samples, n_pairs)
        ``0`` when the pair's first class won, ``1`` when the second did.
    confidences : ndarray of shape (n_samples, n_pairs)
        Signed pair confidences, positive for the pair's second class.
    n_classes : int

    Returns
    -------
    ndarray of shape (n_samples, n_classes), float64
    """
    n_samples = predictions.shape[0]
    votes = np.zeros((n_samples, n_classes), dtype=np.float64)
    summed = np.zeros((n_samples, n_classes), dtype=np.float64)
    k = 0
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            summed[:, i] -= confidences[:, k]
            summed[:, j] += confidences[:, k]
            votes[predictions[:, k] == 0, i] += 1
            votes[predictions[:, k] == 1, j] += 1
            k += 1
    return votes + summed / (3 * (np.abs(summed) + 1))


def ovo_vote(decision: np.ndarray, n_classes: int) -> np.ndarray:
    """Class index per row from one-vs-one decision values, LIBSVM's rule.

    Pair ``(i, j)`` votes for ``i`` when its decision value is strictly positive
    and for ``j`` otherwise — note that an exact zero votes for ``j``, which is
    what puts a sample sitting precisely on a binary decision boundary in
    ``classes_[1]``. Ties in the vote count go to the lowest class index, matching
    LIBSVM's strict ``>`` scan and :func:`numpy.argmax`.
    """
    native = svc_cpu.ovo_vote(decision, n_classes)
    if native is not None:
        return native
    n_samples = decision.shape[0]
    votes = np.zeros((n_samples, n_classes), dtype=np.int64)
    k = 0
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            positive = decision[:, k] > 0
            votes[positive, i] += 1
            votes[~positive, j] += 1
            k += 1
    return votes.argmax(axis=1)


class MLXSVCMixin(BackendMixin):
    """Backend selection, the one-vs-one fit, and inference for :class:`SVC`."""

    # --------------------------------------------------------------- capability

    def _check_svc_capability(self, X) -> None:
        """Raise :class:`CapabilityError` for anything the MLX path cannot serve."""
        name = type(self).__name__
        require_dense(X, estimator=name)
        # Before anything reads X, whose samples can be objects of any kind here.
        if callable(self.kernel):
            raise UnsupportedParameterError(
                f"{name} does not implement a callable kernel on the MLX path. "
                f"Supported kernels are: {', '.join(repr(k) for k in SUPPORTED_KERNELS)}.",
                parameter="kernel",
                value=self.kernel,
            )
        # Before validate_data, so a float64 value that overflows float32 is a
        # capability limit patched mode can fall back on rather than scikit-learn's
        # generic post-conversion "contains infinity" ValueError.
        check_float32_range(X)

        require_supported_params(
            {
                "kernel": self.kernel,
                "decision_function_shape": self.decision_function_shape,
            },
            {
                "kernel": SUPPORTED_KERNELS,
                "decision_function_shape": _SUPPORTED_SHAPES,
            },
            estimator=name,
        )

        # Platt scaling needs a cross-validated inner fit and its own Newton
        # solver; 0.1.0 ships neither, and an uncalibrated sigmoid fitted on
        # in-sample margins — the shortcut that makes this look cheap — is
        # systematically overconfident. Better to name the supported alternative.
        # scikit-learn 1.9 deprecated `probability` and defaults it to the string
        # sentinel "deprecated", which is truthy. Reading it directly therefore
        # rejected every default-constructed SVC on 1.9 — a version pair
        # pyproject.toml declares supported.
        probability = getattr(self, "probability", False)
        if probability == "deprecated":
            probability = False
        if probability:
            raise UnsupportedParameterError(
                f"{name} does not implement probability=True on the MLX path: "
                "Platt calibration is not part of mlxlearn 0.1.0. Wrap the "
                "estimator in sklearn.calibration.CalibratedClassifierCV to get "
                "calibrated probabilities, or use sklearn.svm.SVC directly.",
                parameter="probability",
                value=probability,
            )

        # A non-positive numeric gamma is checked here rather than deep inside
        # kernel evaluation. Raising it from inside mlx_guard meant a gamma
        # mlxlearn cannot serve propagated straight out of Layer 2 as well, even
        # though scikit-learn accepts gamma=0.0 and would have produced a model.
        # A capability limit has to be discovered while there is still somewhere
        # to fall back to.
        #
        # Only the numeric case is checked, and deliberately without touching X:
        # "scale" and "auto" always resolve to something positive, and reaching
        # into an unvalidated X here would pre-empt the input errors scikit-learn's
        # own validation is supposed to raise.
        if not isinstance(self.gamma, str) and not callable(self.kernel):
            try:
                gamma_value = float(self.gamma)
            except (TypeError, ValueError):
                gamma_value = None
            if gamma_value is not None and gamma_value <= 0.0 and self.kernel != "linear":
                raise UnsupportedParameterError(
                    f"{name} does not implement gamma={gamma_value!r}; the MLX kernels "
                    "require a strictly positive gamma. scikit-learn accepts it, so "
                    "under patch_sklearn() this falls back rather than failing.",
                    parameter="gamma",
                    value=gamma_value,
                )

    def _below_crossover(self, n_samples: int, n_features: int) -> tuple[bool, str]:
        """Whether stock scikit-learn is expected to win at this size.

        Keep the conservative pre-native sample/work floors and linear-kernel
        exclusion. Native SMO removes Python iteration overhead, but the initial
        acceleration panel is not a broad crossover study across distributions,
        cache budgets and hardware. Changing patched routing needs that evidence.
        Direct estimators still use the accelerated native optimizer below these
        floors, with host kernel evaluation.
        """
        tuning = get_tuning()

        if self.kernel == "linear":
            return True, (
                "linear SVC remains outside the automatic GPU crossover pending "
                "a broader native-solver crossover benchmark"
            )

        work = n_samples * n_features
        if n_samples < tuning.svc_min_samples or work < tuning.svc_min_work:
            return True, (
                f"{n_samples} samples x {n_features} features is below the measured "
                f"SVC crossover ({tuning.svc_min_samples} samples and "
                f"{tuning.svc_min_work} element-ops, both required)"
            )
        return False, ""

    # ------------------------------------------------------------------ targets

    def _validate_svc_targets(self, y) -> np.ndarray:
        """Set ``classes_`` and ``class_weight_``; return integer class codes.

        Reimplements scikit-learn's ``BaseSVC._validate_targets`` from public
        pieces, including its error message for a single class, so code written
        against that contract keeps working.
        """
        classes, encoded = encode_labels(column_or_1d(y, warn=True))
        # This is what rejects an unknown class_weight string and a dict naming a
        # class that is not in y. The ancestor accepted both silently as all-ones,
        # which turns a typo into a model that quietly ignores the weighting it was
        # asked for.
        self.class_weight_ = encoded_class_weight(self.class_weight, classes, encoded)
        if len(classes) < 2:
            raise ValueError(
                "The number of classes has to be greater than one; got "
                f"{len(classes)} class"
            )
        self.classes_ = classes
        return encoded

    # --------------------------------------------------------------------- fit

    def _kernel_cache_rows(self, n_samples: int) -> int:
        """Kernel rows the LRU may hold for a subproblem of this size.

        ``cache_size`` is scikit-learn's knob and it is in mebibytes, so it maps
        onto the row cache directly: ``rows = bytes / (4 · n_samples)``, rows
        being float32 exactly as LIBSVM caches them.

        Only the *ceiling* comes from tuning. A user who asks for a small cache
        gets a small cache — the cache is a pure performance knob, so honoring the
        request costs nothing but time, whereas quietly overriding it downward
        would mean ``cache_size`` had no observable effect at all and upward would
        mean a request for 32 GiB on an 8 GB laptop got granted.
        """
        tuning = get_tuning()
        budget = int(float(self.cache_size) * 1024 * 1024)
        ceiling = tuning.smo_kernel_cache_max_bytes
        installed = physical_memory_bytes()
        if installed is not None:
            ceiling = min(ceiling, int(installed * tuning.smo_kernel_cache_fraction))
        # A machine that will not report its memory must still get a usable cache.
        ceiling = max(ceiling, tuning.smo_kernel_cache_min_bytes)
        rows = min(budget, ceiling) // (4 * max(n_samples, 1))
        return int(max(2, min(max(n_samples, 2), rows)))

    def _resolve_max_iter(self, n_samples: int) -> int:
        """Turn ``max_iter=-1`` into the concrete budget the solver needs.

        ``max_iter=0`` is a legal scikit-learn value — its constraint is
        ``Interval(Integral, -1, None, closed="left")`` — and LIBSVM honors it,
        returning an unfitted-looking model with no support vectors. Only ``-1``
        means "no limit".

        The comparison here is ``>= 0`` for that reason. It was ``> 0``, which
        sent ``max_iter=0`` down the unlimited branch: the user asked for zero
        iterations and got 462, silently. Under ``patch_sklearn()`` that reached
        code expecting scikit-learn's behavior, which is exactly the class of
        quiet substitution this library exists to avoid.
        """
        if self.max_iter >= 0:
            return int(self.max_iter)
        tuning = get_tuning()
        return max(tuning.smo_min_iter_budget, tuning.smo_max_iter_factor * n_samples)

    def _solver_config(self, spec, n_pair, cache_rows, *, full) -> SMOConfig:
        return SMOConfig(
            tol=float(self.tol),
            max_iter=self._resolve_max_iter(n_pair),
            cache_rows=max(2, min(cache_rows, n_pair)),
            shrinking=bool(self.shrinking and full and spec.kernel != "sigmoid"
                           and (spec.kernel != "poly" or spec.coef0 >= 0)),
        )

    def _solve_pairs(self, data, class_rows, pairs, C_all, spec, center, backend, squared=None, exact=None):
        """Yield ``(state, solver)`` per pair.

        ``data`` holds the rows for the kernel, and ``exact`` those of a linear one in float64.

        The full Gram is materialized only when the row cache was already sized
        to hold every row, at which point the memory has been accounted for. With
        three or more classes one class-ordered Gram then serves every pair, when
        it fits the same budget, and the independent pairs share the host's cores.
        """
        solve_pair = partial(_solve_pair, spec, rank=_kernel_rank(spec, data.shape[1]))
        norms = (lambda rows: None) if squared is None else squared.__getitem__
        order = np.concatenate(class_rows)
        counts = [len(rows) for rows in class_rows]
        longest = max(counts)
        signs = np.repeat([1.0, -1.0], longest)
        labels = [signs[longest - counts[i]:longest + counts[j]] for i, j in pairs]

        if self._kernel_cache_rows(len(order)) < len(order):
            for (i, j), y_pair in zip(pairs, labels, strict=True):
                index = np.concatenate([class_rows[i], class_rows[j]])
                X_pair = data[index]
                cache_rows = self._kernel_cache_rows(len(index))
                full = cache_rows >= len(index)
                source = {"backend": backend, "center": center}
                samples = None if exact is None else X_pair if exact is data else exact[index]
                yield solve_pair(
                    y_pair, C_all[index], kernel_diagonal(spec, X_pair, norms(index)),
                    self._solver_config(spec, len(index), cache_rows, full=full),
                    gram=kernel_matrix(spec, X_pair, **source) if full else None,
                    rows=None if full else build_kernel_rows(X_pair, spec, **source),
                    samples=samples if samples is None else (samples[:len(class_rows[i])], samples[len(class_rows[i]):]),
                )
            return

        ordered = data[order]
        diagonal, bounds = kernel_diagonal(spec, ordered, norms(order)), C_all[order]
        gram = kernel_matrix(spec, ordered, backend=backend, center=center)
        stop = np.zeros(1)
        configs = {size: replace(self._solver_config(spec, size, size, full=True), stop=stop)
                   for size in {len(y) for y in labels}}
        starts = np.concatenate([[0], np.cumsum(counts)]).tolist()
        if exact is not None:
            exact = np.split(ordered if exact is data else exact[order], starts[1:-1])
        if len(pairs) == 1:
            yield solve_pair(labels[0], bounds, diagonal, configs[len(order)], gram=gram, samples=exact)
            return
        if not block_smo.all_finite(gram):
            raise ValueError("Gram matrix must be finite")
        bounds, diagonal = np.split(bounds, starts[1:-1]), np.split(diagonal, starts[1:-1])

        def solve(k):
            i, j = pairs[k]
            return solve_pair(
                labels[k], np.concatenate((bounds[i], bounds[j])), np.concatenate((diagonal[i], diagonal[j])),
                configs[len(labels[k])], gram=gram, span=(starts[i], counts[i], starts[j]),
                samples=None if exact is None else (exact[i], exact[j]))

        entries = sum(len(y) ** 2 for y in labels)
        small = entries < max(_PARALLEL_ENTRIES, len(pairs) * _PARALLEL_PAIR)
        yield from parallel_map(solve, len(pairs), 1 if small else host_threads(), stop=lambda: stop.fill(1.0))

    def _fit_ovo(self, X64, y_encoded, sample_weight, backend, *, deferred_device=False) -> str:
        """Fit every one-vs-one subproblem and assemble LIBSVM's model layout.

        Returns the backend that evaluated the kernels.
        """
        n_samples, n_features = X64.shape
        n_classes = int(len(self.classes_))

        gamma = resolve_gamma(self.gamma, X64)
        spec = KernelSpec(
            kernel=self.kernel,
            gamma=gamma,
            degree=int(self.degree),
            coef0=float(self.coef0),
        )
        data, center, shift, squared = X64, None, None, None
        if spec.kernel == "linear":
            # yᵀα = 0 makes the linear dual blind to translation, so it is solved
            # near the origin: a rounded entry then resolves the spread of the data
            # rather than its offset. rho is moved back below.
            shift = offset_from_origin(X64)
            if shift is not None:
                data = X64 - shift
        elif backend == "mlx" and spec.uses_center:
            # Translating both sides of the RBF squared distance is exact and keeps
            # its cancellation at the variance scale rather than the coordinate
            # scale; see docs/fp32_policy.md §2.1. The host works in float64.
            center = svc_cpu.column_mean(X64).astype(NUMPY_FLOAT)

        if backend == "mlx" or spec.kernel in ("linear", "poly"):
            if backend == "cpu":
                with np.errstate(over="ignore"):
                    squared = np.einsum("ij,ij->i", data, data)
                largest = float(squared.max())
            else:
                largest = largest_squared_norm(data, center)
            if kernel_overflows(spec, largest):
                raise UnsupportedInputError(
                    f"Values of the {self.kernel} kernel on this data exceed the float32 "
                    "range that mlxlearn stores them in. Rescale the data, or run under "
                    "patch_sklearn() to have scikit-learn handle it.",
                    reason="float32-overflow",
                )
            if backend == "mlx" and not fits_float32(spec, largest, center):
                backend, center = "cpu", None
                self._backend_event(
                    "fit", backend, reason="float32-accuracy", shape=X64.shape,
                    detail=f"float32 is too coarse for gamma={gamma:.3g} on this data; "
                           "the CPU evaluates the kernel in float64",
                )
            elif deferred_device and backend == "mlx" and resolve_device("auto") == "cpu":
                backend, center = "cpu", None
                self._backend_event("fit", backend, reason="selected", shape=X64.shape)
        exact = data if spec.kernel == "linear" else None
        if backend == "mlx":
            data = as_float32(data)

        # C_t = C * class_weight[class(t)] * sample_weight[t], which is exactly
        # how scikit-learn's LIBSVM builds its per-sample box.
        scale = self.class_weight_[y_encoded]
        if sample_weight is not None:
            scale = scale * sample_weight
        # C=inf is a hard margin. It must not turn a zero weight into NaN.
        C_all = np.zeros(n_samples)
        np.multiply(float(self.C), scale, out=C_all, where=scale > 0.0)

        # A sample whose box is [0, 0] can never leave the lower bound, but it is
        # still a member of I_low, so its gradient keeps feeding the stopping
        # criterion and the solver runs to max_iter without ever being able to fix
        # the violation it is reporting -- measured: 10^7 iterations and a model
        # 16% worse than scikit-learn's. scikit-learn's LIBSVM drops zero-weight
        # rows from the problem before solving, so mlxlearn drops them too, on the
        # effective box rather than on the raw weight so that class_weight={c: 0}
        # is handled the same way.
        active = C_all > 0.0
        if not active.all():
            empty = [
                self.classes_[c]
                for c in range(n_classes)
                if not active[y_encoded == c].any()
            ]
            if empty:
                raise ValueError(
                    "Every sample of class "
                    f"{empty[0]!r} has an effective weight of zero, so that class "
                    "cannot be fitted. Remove it from y or give it a nonzero "
                    "sample_weight or class_weight."
                )

        class_rows = [np.flatnonzero((y_encoded == c) & active) for c in range(n_classes)]
        pairs = [(i, j) for i in range(n_classes) for j in range(i + 1, n_classes)]
        n_pairs = len(pairs)

        pair_coef: list[tuple[np.ndarray, np.ndarray]] = []
        pair_solvers: list[str] = []
        rho = np.empty(n_pairs, dtype=np.float64)
        n_iter = np.empty(n_pairs, dtype=np.int32)
        violation = np.empty(n_pairs, dtype=np.float64)
        fit_status = 0
        # A row is a support vector if ANY pair gave it a nonzero coefficient, and
        # LIBSVM's test is exactly alpha != 0 -- not a threshold. The box branches
        # clip to 0 exactly, so the comparison is meaningful.
        is_support = [np.zeros(len(rows), dtype=bool) for rows in class_rows]

        solved = self._solve_pairs(data, class_rows, pairs, C_all, spec, center, backend, squared, exact)
        if np.isinf(self.C):
            solved = _hard_margin(solved)
        for k, (state, solver) in enumerate(solved):
            i, j = pairs[k]
            pair_solvers.append(solver)
            # LIBSVM folds the label into the dual coefficient before storing it.
            count = len(class_rows[i])
            first, second = state.alpha[:count], -state.alpha[count:]
            is_support[i] |= first != 0
            is_support[j] |= second != 0
            pair_coef.append((first, second))
            rho[k] = state.rho
            n_iter[k] = state.n_iter
            violation[k] = state.max_kkt_violation
            if not state.converged:
                fit_status = 1

        kept = [np.flatnonzero(mark) for mark in is_support]
        support_parts = [rows[keep] for rows, keep in zip(class_rows, kept, strict=True)]
        n_support = np.array([part.shape[0] for part in support_parts], dtype=np.int32)
        support = (
            np.concatenate(support_parts).astype(np.int32)
            if n_support.sum()
            else np.empty(0, dtype=np.int32)
        )
        offsets = np.concatenate([[0], np.cumsum(n_support)]).tolist()
        n_sv = int(n_support.sum())

        pair_weights = np.zeros((n_sv, n_pairs), dtype=np.float64)
        dual_coef = np.zeros((n_classes - 1, n_sv), dtype=np.float64)
        parts = [slice(a, b) for a, b in zip(offsets, offsets[1:], strict=False)]
        for k, (i, j) in enumerate(pairs):
            first, second = pair_coef[k]
            pair_weights[parts[i], k] = dual_coef[j - 1, parts[i]] = first[kept[i]]
            pair_weights[parts[j], k] = dual_coef[i, parts[j]] = second[kept[j]]

        if shift is not None:
            # Predictions may use any origin too, as the weights of a pair sum to zero. Far
            # from the data, the rounding error of that sum would decide them.
            with np.errstate(over="ignore"):
                amplified = np.finfo(np.float64).eps * np.abs(pair_weights).sum(axis=0).max() * (shift @ shift)
            center = shift if amplified > 1e-6 else None
            shifted_support = X64[support] - shift
            with np.errstate(all="ignore"):
                if center is None:
                    rho += pair_weights.T @ (shifted_support @ shift)
                else:
                    rho += shift @ _ordered_linear_weights(shifted_support, pair_weights)

        self.support_ = support
        self.support_vectors_ = X64[support] if n_sv else np.empty((0, n_features))
        self._n_support = n_support
        self.shape_fit_ = (int(n_samples), int(n_features))
        self.fit_status_ = fit_status
        self.n_iter_ = n_iter
        self._num_iter = n_iter
        self._gamma = gamma
        self._sparse = False
        self._probA = np.empty(0)
        self._probB = np.empty(0)

        # LIBSVM's convention throughout the internals: decision = K @ w - rho.
        self._pair_weights_ = pair_weights
        self._pair_rho_ = rho
        self._pair_kkt_violation_ = violation
        self._pair_solver_ = tuple(pair_solvers)
        self._kernel_spec_ = spec
        self._kernel_center_ = center

        self._dual_coef_ = dual_coef
        self._intercept_ = -rho
        if n_classes == 2:
            self.dual_coef_ = -dual_coef
            self.intercept_ = rho.copy()
        else:
            self.dual_coef_ = dual_coef
            self.intercept_ = -rho

        if backend == "mlx":
            self._device_kernel()

        if fit_status:
            warnings.warn(
                f"Solver terminated early (max_iter={self.max_iter}). Consider "
                "pre-processing your data with StandardScaler or MinMaxScaler.",
                ConvergenceWarning,
                stacklevel=2,
            )
        return backend

    # --------------------------------------------------------------- inference

    def _device_kernel(self) -> PreparedKernel | None:
        """The support vectors prepared on the GPU, or ``None`` where the host decides.

        The host reads the public model arrays on every call. Device copies of
        them are kept, and compared with the public arrays before each use.
        """
        # A linear expansion collapses to one coefficient vector per pair, which
        # the host applies faster than any device round trip.
        if self._kernel_spec_.kernel == "linear" or not len(self.support_vectors_):
            return None
        prepared = self.__dict__.get("_prepared_kernel_")
        if prepared is None or not prepared.matches(
            self.support_vectors_, self._kernel_spec_, self._kernel_center_
        ):
            prepared = PreparedKernel(
                self.support_vectors_, self._kernel_spec_, center=self._kernel_center_
            )
            self._prepared_kernel_ = prepared
        return prepared if prepared.accurate(self._pair_weights_) else None

    def _pairwise_decision(self, X, operation: str = "decision_function") -> np.ndarray:
        """One-vs-one decision values in LIBSVM's convention, ``(n, n_pairs)``.

        Positive means the pair's *first* class. This is the single quantity every
        public inference method is derived from, so ``predict`` and
        ``decision_function`` cannot disagree about which side of a boundary a
        sample is on.
        """
        Xv = validate_data(
            self, X, accept_sparse=False, dtype=np.float64, order="C", reset=False
        )
        backend = self._note_inference(operation, shape=matrix_shape(Xv))
        with mlx_guard(type(self).__name__, operation):
            small = len(Xv) * len(self.support_vectors_) <= _HOST_KERNEL_VALUES
            on_device = backend == "mlx" and not small and not dispatch_lost()
            prepared = self._device_kernel() if on_device else None
            if prepared is not None:
                return prepared.combine(Xv, self._pair_weights_, self._pair_rho_)
            support = self.support_vectors_
            if self._kernel_spec_.kernel == "linear" and self._kernel_center_ is not None:
                with np.errstate(all="ignore"):
                    weights = _ordered_linear_weights(support - self._kernel_center_, self._pair_weights_)
                    return Xv @ weights - self._pair_rho_
            return svc_cpu.decision(
                Xv, support, self._pair_weights_, self._pair_rho_, self._kernel_spec_
            )


class SVC(MLXSVCMixin, _SkSVC):
    """C-support-vector classification, accelerated with MLX.

    A drop-in replacement for :class:`sklearn.svm.SVC` for dense data and the four
    built-in kernels. The dual is solved exactly, by LIBSVM's sequential minimal
    optimization with second-order working-set selection — the same objective, the
    same stopping criterion and the same per-sample box that scikit-learn solves.

    Parameters
    ----------
    C : float, default=1.0
        Regularization parameter, the upper bound on every dual variable before
        class and sample weights scale it.
    kernel : {"linear", "poly", "rbf", "sigmoid"}, default="rbf"
        ``"precomputed"`` and callable kernels are not implemented on the MLX
        path and raise :class:`~mlxlearn.exceptions.UnsupportedParameterError`.
    degree : int, default=3
        Degree of the polynomial kernel. Evaluated by repeated squaring, so a
        negative base raised to an odd degree gives a negative value rather than
        NaN.
    gamma : {"scale", "auto"} or float, default="scale"
        ``"scale"`` is ``1 / (n_features * X.var())``, ``"auto"`` is
        ``1 / n_features``, both resolved exactly as scikit-learn resolves them.
    coef0 : float, default=0.0
    shrinking : bool, default=True
        Enable active-set shrinking in the native pair solver, which handles
        subproblems of fewer than 128 samples. Larger ones use hierarchical
        working sets instead. Indefinite kernels and the portable solver do not
        shrink. Every accelerated convergence check covers the full problem.
    probability : bool, default=False
        ``True`` is not implemented; see Notes.
    tol : float, default=1e-3
        Stopping tolerance on the maximal KKT violation.
    cache_size : float, default=200
        Kernel cache in MiB. Mapped onto the solver's LRU row cache:
        ``rows = cache_size · 2²⁰ / (4 · n_samples)``, clamped by installed memory.

        **Unlike scikit-learn, this is not purely a performance knob.** The cache
        also bounds the working set, and with it the order of the updates. Every
        size converges to the same tolerance (``docs/fp32_policy.md``), but
        scikit-learn is bit-identical across ``cache_size`` and mlxlearn need not
        be. Pin ``cache_size`` explicitly if you need bit-reproducible fits.
    class_weight : dict or "balanced", default=None
    verbose : bool, default=False
        Accepted and ignored.
    max_iter : int, default=-1
        ``-1`` resolves to LIBSVM's budget, ``max(10⁷, 100 · n_samples)``.
    decision_function_shape : {"ovo", "ovr"}, default="ovr"
        Read at call time, not frozen at fit time, matching scikit-learn. Ignored
        for two classes, which always return a 1-D decision function.
    break_ties : bool, default=False
    random_state : int, RandomState or None, default=None
        Unused: this solver is deterministic and has no probability path.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    support_ : ndarray of shape (n_SV,), int32
        Training indices of the support vectors, grouped by class and ascending
        within each class.
    support_vectors_ : ndarray of shape (n_SV, n_features), float64
    n_support_ : ndarray of shape (n_classes,), int32
    dual_coef_ : ndarray of shape (n_classes - 1, n_SV), float64
        LIBSVM's one-vs-one block layout, negated for the binary case exactly as
        scikit-learn negates it.
    intercept_ : ndarray of shape (n_classes * (n_classes - 1) / 2,), float64
    class_weight_ : ndarray of shape (n_classes,), float64
    n_iter_ : ndarray of shape (n_pairs,), int32
        Updates performed per one-vs-one subproblem. An update moves a pair of
        coefficients, as in LIBSVM, or all free coefficients of a working set at
        once.
    fit_status_ : int
        ``1`` when any subproblem hit ``max_iter`` or could not get closer to
        ``tol`` in the precision of its kernel. Unlike the estimator this
        replaces, that also raises a :class:`~sklearn.exceptions.ConvergenceWarning`
        instead of reporting success.
    shape_fit_ : tuple of int
    n_features_in_ : int
    execution_backend_ : {"mlx", "cpu"}

    Notes
    -----
    **Not implemented.** ``kernel="precomputed"``, callable kernels,
    sparse ``X``, and ``probability=True``. Each raises a
    :class:`~mlxlearn.exceptions.UnsupportedParameterError` or
    :class:`~mlxlearn.exceptions.SparseInputError` naming what is missing; none of
    them silently computes something else. For probabilities, wrap this estimator
    in :class:`sklearn.calibration.CalibratedClassifierCV`, which cross-validates
    the calibration instead of fitting a sigmoid on in-sample margins.

    **Precision.** A fit stores kernel entries in float32 and keeps the dual
    variables, gradients and working-set arithmetic in float64 — the same split
    LIBSVM uses, which caches kernel rows as C ``float``. The CPU evaluates each
    entry in float64 and rounds it once. Its decision values use float32 only
    for the inner products of 32 or more rows with at least 64 features, and only
    where that is accurate enough. The GPU evaluates kernels in float32. Where
    that is too coarse for the data, as with an unscaled feature and a large
    ``gamma``, the CPU takes over and the diagnostics name the reason
    ``"float32-accuracy"``. A linear problem is solved around the mean of the
    data, so a large offset does not cost precision. See ``docs/fp32_policy.md``.

    **Execution.** Optional native C++ optimizers use hierarchical working sets
    or fused pairwise scans with active-set shrinking. Between pair updates the
    working-set solver minimizes over all free coefficients at once, which
    settles ill-conditioned problems, such as linear kernels on unscaled data,
    where pair updates alone need millions of steps. Subproblems of a multiclass
    fit share the CPU cores. Small queries are always evaluated there, which
    takes less time than a round trip to the GPU. GPU kernel transforms and
    requested row batches use fused Metal kernels; double-precision reductions
    and multiclass votes run in native CPU code. Support vectors prepared on the
    GPU are reused for inference, with exact float32 mutation checks against
    owned snapshots. Source-only installs retain portable numerical fallbacks
    when the optional native modules are unavailable.

    **Zero-weight samples, and where ``support_`` then differs.** A sample whose
    effective ``C`` is zero — from ``sample_weight=0`` or a zero ``class_weight``
    — is dropped from the optimization, which is what scikit-learn's LIBSVM does
    and produces the same model. scikit-learn then reports ``support_`` as indices
    into the *filtered* problem, so ``support_vectors_ != X[support_]`` and the
    indices point at unrelated rows; mlxlearn reports indices into the training
    data the caller passed, so ``support_vectors_ == X[support_]`` always holds.
    This is the one fitted attribute where mlxlearn deliberately does not
    reproduce scikit-learn's value, and it is deliberate because the alternative
    is returning indices that mean nothing.

    Examples
    --------
    >>> import numpy as np
    >>> from mlxlearn.svm import SVC
    >>> X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    >>> y = np.array([0, 0, 1, 1])
    >>> clf = SVC(kernel="linear").fit(X, y)
    >>> clf.predict([[-1.5], [1.5]])
    array([0, 1])
    >>> clf.n_support_
    array([1, 1], dtype=int32)
    >>> clf.decision_function([[1.5]]) > 0
    array([ True])
    """

    def fit(self, X, y, sample_weight=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        sample_weight : array-like of shape (n_samples,), default=None
            Per-sample multipliers on ``C``. Non-negative and finite.

        Returns
        -------
        self : SVC
        """
        # Inherited fit is decorated with scikit-learn's validation context;
        # overriding it means the constraint check has to be requested explicitly,
        # or C=-1 would reach the solver instead of raising InvalidParameterError.
        self._validate_params()
        self._clear_backend()
        self.__dict__.pop("_prepared_kernel_", None)

        shape = matrix_shape(X)
        # A callable kernel gets the caller's own samples, which need not be numbers.
        if shape is None and not hasattr(X, "shape") and not callable(self.kernel):
            X, shape = convert_array_like(X)
        device, forced = get_config().device, get_tuning().force_backend
        below, detail = False, ""
        # An explicit device="cpu" keeps its meaning at every size.
        if shape is not None and min(shape) > 0 and device != "cpu":
            below, detail = self._below_crossover(*shape)
        hand_over = below and self._mlxlearn_allow_fallback and not forced

        def check_capability():
            self._check_svc_capability(X)
            if not hand_over:
                reject_negative_weights(sample_weight)
            if below and device == "gpu" and not forced:
                resolve_device(device)  # an unavailable GPU is an error at every size

        # RBF and sigmoid can require CPU evaluation even above the size
        # crossover. Reuse the validated kernel's precision check in _fit_ovo
        # before opening Metal. Explicit requests still check the device here.
        deferred_device = (
            device == "auto" and not forced and not below
            and isinstance(self.kernel, str) and self.kernel in ("rbf", "sigmoid")
        )
        backend = self._select_backend(
            "fit",
            capability_check=check_capability,
            below_crossover=below,
            crossover_detail=detail,
            native_gpu=lambda: deferred_device,
            shape=shape,
        )
        if backend == "sklearn":
            return self._fit_stock(X, y, sample_weight)

        X64 = validate_data(
            self,
            X,
            accept_sparse=False,
            dtype=np.float64,
            order="C",
            ensure_min_samples=1,
            reset=True,
        )
        y_encoded = self._validate_svc_targets(y)
        check_consistent_length(X64, y_encoded)
        weights = check_sample_weight(sample_weight, X64, dtype=np.float64)
        try:
            with mlx_guard(type(self).__name__, "fit"):
                backend = self._fit_ovo(
                    X64, y_encoded, weights, backend, deferred_device=deferred_device
                )
        except CapabilityError as exc:
            self._handle_capability_error(exc, "fit", shape=X64.shape)
            return self._fit_stock(X, y, sample_weight)
        self._set_backend(backend)
        return self

    def _fit_stock(self, X, y, sample_weight):
        # The parameters were validated above; do not pay for it twice.
        with sklearn.config_context(skip_parameter_validation=True):
            super().fit(X, y, sample_weight)
        self._set_backend("sklearn")
        return self

    def _served_by_stock(self, operation):
        """Whether scikit-learn fitted this model and answers the call, which is then noted."""
        if getattr(self, "_execution_backend_", None) != "sklearn":
            check_is_fitted(self)  # scikit-learn's methods do this themselves
            if self._fitted_backend(operation) != "sklearn":
                return False
        self._note_inference(operation)
        return True

    def decision_function(self, X):
        """Signed distance of each sample to the separating hyperplanes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        dec : ndarray, float64
            ``(n_samples,)`` for two classes, where positive means
            ``classes_[1]``. Otherwise ``(n_samples, n_classes)`` when
            ``decision_function_shape="ovr"`` and
            ``(n_samples, n_classes * (n_classes - 1) / 2)`` when it is ``"ovo"``.

        Notes
        -----
        ``decision_function_shape`` is read here rather than frozen at fit time,
        so changing it after fitting changes the output shape. That matches
        scikit-learn.

        The two-class case returns 1-D regardless of ``decision_function_shape``.
        """
        if self._served_by_stock("decision_function"):
            return super().decision_function(X)

        decision = self._pairwise_decision(X)
        n_classes = len(self.classes_)
        if n_classes == 2:
            # scikit-learn's public binary convention is the negation of
            # LIBSVM's, so that a positive value means classes_[1].
            return -decision[:, 0]
        if self.decision_function_shape == "ovr":
            native = svc_cpu.ovr_decision(decision, n_classes)
            if native is not None:
                return native
            return ovr_decision_function(decision < 0, -decision, n_classes)
        return decision

    def predict(self, X):
        """Predict class labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        y : ndarray of shape (n_samples,)
            Labels drawn from ``classes_``.

        Notes
        -----
        Multiclass prediction is the one-vs-one vote, with ties going to the
        lowest class index. ``break_ties=True`` replaces the vote with the argmax
        of the one-vs-rest decision function, and — as in scikit-learn — is only
        meaningful with ``decision_function_shape="ovr"``.
        """
        if self._served_by_stock("predict"):
            return super().predict(X)

        if self.break_ties and self.decision_function_shape == "ovo":
            raise ValueError(
                "break_ties must be False when decision_function_shape is 'ovo'"
            )
        n_classes = len(self.classes_)
        decision = self._pairwise_decision(X, "predict")
        if self.break_ties and self.decision_function_shape == "ovr" and n_classes > 2:
            indices = svc_cpu.ovo_vote(decision, n_classes, break_ties=True)
            if indices is None:
                indices = np.argmax(
                    ovr_decision_function(decision < 0, -decision, n_classes), axis=1
                )
        else:
            indices = ovo_vote(decision, n_classes)
        return self.classes_.take(np.asarray(indices, dtype=np.intp))
