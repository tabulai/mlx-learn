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
from ..exceptions import UnsupportedInputError, UnsupportedParameterError
from ..tree._structure import native_floats, native_predict, native_prepare_regression_query
from . import _forest
from ._forest import (
    _LEAVES,
    _BaseForest,
    _ForestMember,
    _member_leaves,
    _row_weights,
)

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
        # From four outputs on, scikit-learn's compiled proxy rounds each squared sum
        # and the order-free kernels fuse them: the same only while the squares are exact.
        and (targets.shape[1] < 4 or linear * linear * targets.shape[1] < _EXACT_UNITS)
        and weight_units < _EXACT_UNITS
    )


class _ForestRegressionTree(_ForestMember, BackendMixin, SklearnDecisionTreeRegressor):
    """Lightweight DecisionTreeRegressor member that shares the forest's packed storage."""

    _stale_attributes = ("feature_names_in_",)

    def __sklearn_is_fitted__(self):
        return hasattr(self, "tree_")

    def _forest_classes(self):
        return RandomForestRegressor, ExtraTreesRegressor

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
            and native_floats(X)
            and not hasattr(self, "feature_names_in_")
        ):
            # Walk this tree alone. A nonfinite coordinate returns None so the
            # forest path can validate and use learned NaN routes.
            if predict and getattr(tree, "_has_sep_weight", False):
                payload = tree._raw_counts
            plan = tree._plan
            if plan is None and native_prepare_regression_query is not None:
                plan = tree._plan = native_prepare_regression_query(tree._packed, self.n_features_in_)
            raw = native_predict(X, tree._packed, payload, True, X.dtype == np.float64, plan)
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
        alphas, impurities = model.tree_.pruning_path()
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
        weights = _row_weights(X, sample_weight)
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

    def _member_targets(self):
        return {}

    def _tree_n_classes(self):
        # One value per output, laid out as scikit-learn's regression ``Tree.value``.
        return [1] * self.n_outputs_

    def _fused_dense_queries(self):
        return True

    def _native_request(self, mode):
        return mode, None

    def _decode(self, raw, n, mode, native_mode, payload):
        if native_mode == _LEAVES:
            return np.frombuffer(raw, dtype=np.intp).reshape(n, -1)
        values = np.frombuffer(raw, dtype=np.float64)
        return values if self.n_outputs_ == 1 else values.reshape(n, self.n_outputs_)

    def _decode_mean(self, mean, mode):
        return mean[:, 0, 0] if self.n_outputs_ == 1 else mean[:, :, 0]

    def _compute_oob(self, X, targets, n_threads):
        oob = self._oob_averages(X, 1, n_threads)
        self.oob_prediction_ = oob[:, 0, 0] if self.n_outputs_ == 1 else oob[:, :, 0]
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
    forest matches scikit-learn's statistically.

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
