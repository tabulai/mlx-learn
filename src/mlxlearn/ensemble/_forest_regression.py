"""Random forest and extremely randomized tree regression for Apple Silicon.

Regression sums ``sample_weight * y``, which rounds for almost every target, so
scikit-learn's splits, impurities and leaf means depend on the order in which
it visits samples. The native builder therefore keeps scikit-learn's own sample
order for every regression tree (see ``_forest_general.h``), and the trees match
scikit-learn's node for node. ``mlxlearn.config_context(exact_parity=False)``
gives that up for speed: the builder then sums in any order, as it does for
classifiers, and the trees match scikit-learn's statistically.
"""

from __future__ import annotations

from warnings import warn

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor as SklearnExtraTreesRegressor
from sklearn.ensemble import RandomForestRegressor as SklearnRandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor as SklearnDecisionTreeRegressor
from sklearn.tree import ExtraTreeRegressor as SklearnExtraTreeRegressor
from sklearn.utils import Bunch
from sklearn.utils.validation import check_is_fitted

from .._common.base import BackendMixin
from .._common.diagnostics import record_event
from .._common.validation import check_sample_weight, is_sparse
from ..exceptions import UnsupportedInputError, UnsupportedParameterError
from ..tree._structure import native_predict
from . import _forest
from ._forest import _LEAVES, _BaseForest, _canonical_sparse, _member_leaves, _QueryPlanCache

# Keep in sync with the criterion ids in _forest_general.h.
_CRITERION_MSE = 2
# Query mode 0 returns one float64 per output: the mean over trees.
_VALUES = 0
# Every exact sum must stay below this many units of its quantum. 2**53 is the
# exact limit for float64; the margin covers sums formed in either direction.
_EXACT_UNITS = float(2**52)


def _quantum_exponent(values):
    """Largest e such that every value is an integer multiple of 2**e (values nonzero, finite)."""
    mantissa, exponent = np.frexp(np.abs(values))
    digits = (mantissa * 2.0**53).astype(np.int64)  # exact 53-bit integers
    lowest = digits & -digits
    _, lowest_exponent = np.frexp(lowest.astype(np.float64))
    return int(np.min(exponent.astype(np.int64) - 53 + lowest_exponent.astype(np.int64) - 1))


def _sums_are_exact(targets, weights, bootstrap):
    """Whether every sum the squared-error criterion forms is exact in float64.

    scikit-learn adds ``w * y`` and ``w * y * y`` in its own sample order. When
    every product and partial sum is an exactly representable multiple of a
    common power of two, no addition rounds, so any order gives scikit-learn's
    bits: integer targets with integer tree weights are the common case. The
    bound is checked on the largest possible sums, so it holds for every subset
    of rows and both directions of scikit-learn's updates.
    """
    sample_weight = weights.sample_weight
    if weights.scaled_f32 or weights.balanced_subsample:
        return False
    n = targets.shape[0]
    if sample_weight is None or (bootstrap and _forest._WEIGHTED_BOOTSTRAP):
        # Unit weights, or bootstrap draw counts.
        weight_exponent = 0
        total_weight = float(weights.n_bootstrap if bootstrap else n)
    else:
        nonzero = sample_weight[sample_weight != 0]
        if not nonzero.size:
            return False
        weight_exponent = _quantum_exponent(nonzero)
        largest = float(np.max(sample_weight))
        # Before scikit-learn 1.9 a bootstrap tree weighs rows by weight * draws.
        total_weight = largest * weights.n_bootstrap if bootstrap else float(np.sum(sample_weight))
    values = targets[targets != 0]
    if not values.size:
        return np.ldexp(total_weight, -weight_exponent) < _EXACT_UNITS
    target_exponent = _quantum_exponent(values)
    # Products w * y * y are multiples of 2**(weight + 2 * target); none may underflow.
    if weight_exponent + 2 * target_exponent < -1074:
        return False
    largest_target = np.ldexp(np.max(np.abs(targets), axis=0), -target_exponent)
    weight_units = np.ldexp(total_weight, -weight_exponent)
    linear = weight_units * float(np.max(largest_target))
    squares = weight_units * float(np.sum(largest_target * largest_target))
    # In units of the quanta the sums are small integers; they must also be
    # finite as numbers (squares of huge integer targets overflow).
    largest_square_sum = np.ldexp(squares, weight_exponent + 2 * target_exponent)
    return bool(
        np.isfinite(squares)
        and np.isfinite(largest_square_sum)
        and largest_square_sum < 2.0**1000
        and linear < _EXACT_UNITS
        and squares < _EXACT_UNITS
        and weight_units < _EXACT_UNITS
    )


class _ForestRegressionTree(BackendMixin, SklearnDecisionTreeRegressor):
    """Lightweight DecisionTreeRegressor member that shares the forest's packed storage."""

    _mlxlearn_supports_multi_output = True

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = tags.input_tags.allow_nan = True
        return tags

    def __sklearn_is_fitted__(self):
        return hasattr(self, "tree_")

    def fit(self, X, y, sample_weight=None, check_input=True):
        """Refit a detached member, including clones used to compute pruning paths."""
        self._validate_params()
        params = self.get_params(deep=False)
        forest_cls = (
            ExtraTreesRegressor if params.pop("splitter") == "random" else RandomForestRegressor
        )
        forest = forest_cls(n_estimators=1, bootstrap=False, **params)
        forest.estimators_ = []
        # A standalone tree draws its splitter seed directly from random_state.
        # A forest draws tree seeds first, then each tree draws its splitter seed.
        forest._fit(X, y, sample_weight, previous=None, single_tree=True)
        member = forest.estimators_[0]
        member.random_state = self.random_state
        # Keep attributes other code attached to this estimator before the fit.
        self.__dict__.pop("feature_names_in_", None)
        self.__dict__.update(member.__dict__)
        if hasattr(forest, "feature_names_in_"):
            self.feature_names_in_ = forest.feature_names_in_
        return self

    def _query(self, X, operation):
        if not hasattr(self, "tree_"):
            check_is_fitted(self)
        tree = self.tree_
        predict = operation == "predict"
        raw = payload = None
        if (
            native_predict is not None
            and type(X) is np.ndarray
            and X.ndim == 2
            and X.shape[0] > 0
            and X.shape[1] == self.n_features_in_
            and X.dtype in (np.float32, np.float64)
            and X.flags.c_contiguous
            and X.flags.aligned
            and not hasattr(self, "feature_names_in_")
        ):
            # Walk the packed tree directly. A nonfinite coordinate returns
            # None so the forest path can validate and use learned NaN routes.
            if predict and getattr(tree, "_has_sep_weight", False):
                payload = tree._raw_counts
            raw = native_predict(X, tree._packed, payload, True, X.dtype == np.float64)
        if raw is not None and payload is not None:
            # The last column is the leaf weight. Normalize just the queried
            # rows, leaving the full tree's values lazy.
            rows = np.frombuffer(raw, dtype=np.float64).reshape(-1, self.n_outputs_ + 1)
            result = rows[:, :-1] / rows[:, -1:]
            if self.n_outputs_ == 1:
                result = result[:, 0]
        else:
            if raw is None:
                leaves = _member_leaves(self, X, n_threads=_forest._resolve_threads(None))
            else:
                leaves = np.frombuffer(raw, dtype=np.intp)
            result = leaves
            if predict:
                value = tree.value[leaves]
                result = value[:, 0, 0] if self.n_outputs_ == 1 else value[:, :, 0]
        record_event(
            type(self).__name__,
            operation,
            "cpu",
            shape=(len(result), self.n_features_in_),
            solver="cpu-forest-traversal",
        )
        return result

    def predict(self, X, check_input=True):
        """Return the mean target of the leaf reached by each row."""
        return self._query(X, "predict")

    def apply(self, X, check_input=True):
        """Return the leaf node index for each query row."""
        return self._query(X, "apply")

    def decision_path(self, X, check_input=True):
        """Return a CSR indicator matrix of the nodes visited by each row."""
        leaves = self._query(X, "decision_path")
        return self.tree_.decision_path_from_leaves(leaves)

    def cost_complexity_pruning_path(self, X, y, sample_weight=None):
        """Return effective alphas and total leaf impurities along the pruning path."""
        model = clone(self).set_params(ccp_alpha=0.0).fit(X, y, sample_weight=sample_weight)
        alphas, impurities = model.tree_.prune(None)
        return Bunch(ccp_alphas=alphas, impurities=impurities)


class _ForestExtraRegressionTree(_ForestRegressionTree, SklearnExtraTreeRegressor):
    """ExtraTreeRegressor member with the same packed storage and traversal."""


class _ForestRegressor(_BaseForest):
    """Float64 targets, the squared-error criterion and mean predictions."""

    _regression = True
    _oob_attributes = ("oob_score_", "oob_prediction_")
    _warm_start_target_error = "warm_start requires the same number of outputs."

    def _check_criterion(self):
        if self.criterion != "squared_error":
            raise UnsupportedParameterError(
                f"{type(self).__name__} supports criterion='squared_error', "
                f"got {self.criterion!r}.",
                parameter="criterion",
                value=self.criterion,
            )

    def _needs_general_builder(self, sparse_X, single_tree):
        return True

    def _same_targets(self, previous):
        return True  # the caller has already compared the number of outputs

    def _prepare_targets(self, X, y, sample_weight, *, single_tree):
        """Convert targets to float64 rows and resolve the per-row weights."""
        n = X.shape[0]
        self.n_outputs_ = y.shape[1] if y.ndim == 2 else 1
        # An explicit 1.0 selects weighted sampling in sklearn 1.9, unlike None.
        # Preserve float32 until the draw count and probabilities are computed.
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight)
        weight_dtype = (
            np.float32
            if sample_weight is not None and sample_weight.dtype == np.float32
            else np.float64
        )
        weights = check_sample_weight(sample_weight, X, dtype=weight_dtype)
        targets = np.ascontiguousarray(y, dtype=np.float64).reshape(n, self.n_outputs_)
        return targets, self._resolve_weights(n, weights, False)

    def _resolve_builder(
        self, X, weights, *, general, missing_seen, device, n_more, min_leaf, single_tree
    ):
        if device == "gpu":
            raise UnsupportedInputError(
                "Metal forest training supports classification only. "
                "Use device='cpu' or 'auto' for regression."
            )
        if _forest._cpu_native is None:
            raise UnsupportedInputError(
                "Regression forests need the native forest extension "
                "_forest_cpu_native. Rebuild mlx-learn."
            )
        return True, missing_seen

    def _native_targets(self, targets):
        return targets, None, _CRITERION_MSE

    def _order_free(self, targets, batch):
        """Whether the builder may use the faster searches that ignore sample order.

        Exact sums give scikit-learn's trees in any order. With
        ``exact_parity=False`` every fit ignores the order, and rounded sums
        may then pick a different split where candidates tie within rounding.
        """
        return not batch.exact_parity or _sums_are_exact(
            targets, batch.weights, bool(self.bootstrap)
        )

    def _general_solver(self, batch):
        solver = super()._general_solver(batch)
        return solver if batch.exact_parity else solver + "-order-free"

    def _new_member(self):
        return _ForestExtraRegressionTree() if self._random_splitter else _ForestRegressionTree()

    def _member_classes(self):
        return None

    def _tree_n_classes(self):
        # One value per output, laid out as scikit-learn's regression ``Tree.value``.
        return [1] * self.n_outputs_

    def _set_member_targets(self, est, classes):
        # Each member compiles its own query plans on first use.
        est._plans = _QueryPlanCache()

    def _fused_dense_queries(self):
        return True

    def _native_request(self, mode):
        return mode, None

    def _decode(self, raw, n, mode, native_mode, payload):
        if native_mode == _LEAVES:
            return np.frombuffer(raw, dtype=np.intp).reshape(n, len(self.estimators_))
        values = np.frombuffer(raw, dtype=np.float64)
        return values if self.n_outputs_ == 1 else values.reshape(n, self.n_outputs_)

    def _predict_portable(self, X, mode):
        """NumPy traversal for installations without the native extension."""
        n = X.shape[0]
        if mode == _LEAVES:
            leaves = np.empty((n, len(self.estimators_)), dtype=np.intp)
            for t, est in enumerate(self.estimators_):
                leaves[:, t] = est.tree_.apply(X)
            return leaves
        total = np.zeros((n, self.n_outputs_), dtype=np.float64)
        for est in self.estimators_:
            total += est.tree_.value[est.tree_.apply(X)][:, :, 0]
        total /= len(self.estimators_)
        return total[:, 0] if self.n_outputs_ == 1 else total

    def _compute_oob(self, X, targets, n_threads):
        """Average each row's predictions over the trees that did not draw it."""
        n = X.shape[0]
        n_outputs = self.n_outputs_
        native = _forest._cpu_native
        if not is_sparse(X) and native is not None:
            plan = self._ensure_cpu_plan()
            tree_seeds = np.ascontiguousarray(
                [int(e.random_state) for e in self.estimators_], dtype=np.int32
            )
            raw_pred, raw_cnt = native.oob_predict(
                plan,
                X,
                tree_seeds,
                int(self._n_samples_bootstrap),
                self._draw_weight(),
                n_threads,
                bool(np.isnan(X).any()),
            )
            oob_pred = np.frombuffer(raw_pred, dtype=np.float64).reshape(n, n_outputs).copy()
            n_oob = np.frombuffer(raw_cnt, dtype=np.int64).copy()
        else:
            if is_sparse(X):
                X = _canonical_sparse(X.tocsr())
            leaves = self._predict_validated(X, _LEAVES) if native is not None else None
            oob_pred = np.zeros((n, n_outputs), dtype=np.float64)
            n_oob = np.zeros(n, dtype=np.int64)
            for t, est in enumerate(self.estimators_):
                drawn = self._bootstrap_indices(est)
                unsampled = np.flatnonzero(np.bincount(drawn, minlength=n) == 0)
                if len(unsampled):
                    leaf = est.tree_.apply(X[unsampled]) if leaves is None else leaves[unsampled, t]
                    oob_pred[unsampled] += est.tree_.value[leaf][:, :, 0]
                    n_oob[unsampled] += 1

        if (n_oob == 0).any():
            warn(
                "Some inputs do not have OOB scores. This probably means too few trees "
                "were used to compute any reliable OOB estimates.",
                UserWarning,
                stacklevel=2,
            )
            n_oob[n_oob == 0] = 1
        oob_pred /= n_oob[:, None]
        self.oob_prediction_ = oob_pred[:, 0] if n_outputs == 1 else oob_pred

        scoring_fn = self.oob_score if callable(self.oob_score) else r2_score
        self.oob_score_ = scoring_fn(targets, self.oob_prediction_)

    def predict(self, X):
        """Predict regression targets for X as the mean prediction of the trees."""
        return self._query(X, _VALUES, "predict")


class RandomForestRegressor(_ForestRegressor, SklearnRandomForestRegressor):
    """Exact CART random forest regressor for Apple Silicon.

    Builds the same trees as scikit-learn, node for node, with the
    ``squared_error`` criterion: a multithreaded native port of scikit-learn's
    best splitter that keeps its sample order, so every sum of
    ``sample_weight * y`` rounds as scikit-learn's does. Dense data with
    missing values, SciPy sparse inputs, multi-output targets, sample weights,
    bootstrap options and cost-complexity pruning are supported.

    Prediction packs all trees into one plan for fused multithreaded CPU
    traversal and returns the mean of the trees' leaf values, summed in tree
    order. Training and prediction run on the CPU. Other criteria,
    ``max_leaf_nodes`` and ``monotonic_cst`` are unsupported.

    Fitting inside ``mlxlearn.config_context(exact_parity=False)`` trades the
    bit-identical trees for speed on float targets: the builder sums in any
    order, so a split can differ where candidates tie within rounding, and the
    forest matches scikit-learn's statistically. Integer targets with integer
    weights, and sparse input, still give scikit-learn's trees.

    Import directly from ``mlxlearn.ensemble`` to use this estimator.
    """

    _random_splitter = False


class ExtraTreesRegressor(_ForestRegressor, SklearnExtraTreesRegressor):
    """Extremely randomized trees for regression on Apple Silicon.

    Each node draws a random threshold per sampled nonconstant feature and
    keeps the best valid split by the ``squared_error`` criterion. By default
    every tree uses all samples (``bootstrap=False``). Set ``random_state`` to
    reproduce the draws; the trees then match scikit-learn's node for node.

    The multithreaded CPU builder supports dense data with missing values,
    finite sparse inputs, multi-output targets and sample weights. Other
    criteria, ``max_leaf_nodes`` and ``monotonic_cst`` are unsupported.

    Fitting inside ``mlxlearn.config_context(exact_parity=False)`` trades the
    bit-identical trees for speed on float targets, as for
    ``RandomForestRegressor``: on dense input, each random threshold is then
    scored without replaying scikit-learn's partition.

    Import directly from ``mlxlearn.ensemble`` to use this estimator.
    """

    _random_splitter = True
