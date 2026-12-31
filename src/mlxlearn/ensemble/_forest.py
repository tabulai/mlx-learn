"""Random forests and extremely randomized trees for Apple Silicon CPU and Metal.

This module holds the shared forest base class and the classifiers. The
regressors in ``_forest_regression`` build on the same base.
"""

from __future__ import annotations

import os
from copy import copy
from dataclasses import dataclass
from inspect import signature
from itertools import repeat
from math import ceil, frexp
from numbers import Integral
from warnings import warn

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier as SklearnExtraTreesClassifier
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForestClassifier
from sklearn.exceptions import DataConversionWarning
from sklearn.metrics import accuracy_score
from sklearn.tree import ExtraTreeClassifier as SklearnExtraTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import (
    assert_all_finite,
    check_is_fitted,
    check_random_state,
    validate_data,
)

from .._common.base import BackendMixin
from .._common.config import get_config
from .._common.diagnostics import record_event
from .._common.labels import encode_labels, encoded_class_weight
from .._common.rng import resolve_seed
from .._common.validation import check_sample_weight, is_sparse
from ..exceptions import DeviceError, UnsupportedInputError, UnsupportedParameterError
from ..tree._classification import DecisionTreeClassifier
from ..tree._structure import LEGACY_ZERO_TOLERANCE as _LEGACY_ZERO_TOLERANCE
from ..tree._structure import (
    NODE_DTYPE,
    Tree,
    decision_paths,
    forest_cpu_native,
    metal_extension,
    native_encode_labels,
    native_floats,
    prune_trees,
    tree_importances,
)

_MAX_INT = int(np.iinfo(np.int32).max)
_CRITERIA = {"gini": 0, "entropy": 1, "log_loss": 1}
_SKLEARN = tuple(int(p) for p in sklearn.__version__.split(".")[:2])
# scikit-learn 1.9 changed the sort order of ties and moved the split that
# sends only missing values right to the end of the first search pass.
_LEGACY_SPLITTER = _SKLEARN < (1, 9)
# scikit-learn 1.9 draws bootstrap rows in proportion to sample_weight (folded
# with class weights) and fits each tree on the draw counts. Earlier releases
# draw uniformly and fit each tree on sample_weight * counts.
_WEIGHTED_BOOTSTRAP = _SKLEARN >= (1, 9)
# Total tree weight below which the native engines keep sample_weight * counts
# as exact integers (see BootstrapWeights in _forest_builder.h).
_INTEGER_SCALED_LIMIT = 1 << 24
# Faithful-order training (scikit-learn's own sample order and rounding): 0 uses
# it for trees with fractional weights, 1 for every tree, -1 never.
# Tests force 1 to check it against integer-weight fits too.
_FAITHFUL_ORDER = 0
# Older NumPy reductions split even contiguous weight arrays into buffers.
_BUFFERED_WEIGHT_SUM = tuple(int(p) for p in np.__version__.split(".")[:2]) < (2, 3)

_cpu_native = forest_cpu_native


def _metal_module(required: bool):
    return metal_extension("_forest_metal", required, "forest")


def _resolve_threads(n_jobs) -> int:
    cores = os.cpu_count() or 1
    if n_jobs is None:
        return cores
    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs == 0 has no meaning")
    if n_jobs < 0:
        return max(1, cores + 1 + n_jobs)
    return min(n_jobs, cores)


def _sample_limit(value, n_samples: int) -> int:
    return int(value) if isinstance(value, Integral) else ceil(value * n_samples)


def _resolve_max_features(max_features, n_features: int) -> int:
    if max_features is None:
        limit = n_features
    elif max_features == "sqrt":
        limit = max(1, int(np.sqrt(n_features)))
    elif max_features == "log2":
        limit = max(1, int(np.log2(n_features)))
    elif isinstance(max_features, Integral):
        limit = int(max_features)
    else:
        limit = max(1, int(max_features * n_features))
    return min(max(1, limit), n_features)


def _resolve_n_samples_bootstrap(n_samples: int, max_samples, sample_weight) -> int:
    """Bootstrap draw size, as the installed scikit-learn's ``_get_n_samples_bootstrap``."""
    if max_samples is None:
        return n_samples
    if not _WEIGHTED_BOOTSTRAP:
        if isinstance(max_samples, Integral):
            if max_samples > n_samples:
                raise ValueError(
                    f"`max_samples` must be <= n_samples={n_samples} but got value {max_samples}"
                )
            return int(max_samples)
        return max(round(n_samples * max_samples), 1)
    if isinstance(max_samples, Integral):
        return int(max_samples)
    if sample_weight is None:
        weighted_n = n_samples
        msg = f"the number of samples is {weighted_n} "
    else:
        weighted_n = np.sum(sample_weight)
        msg = f"the total sum of sample weights is {weighted_n} "
    n_boot = max(int(max_samples * weighted_n), 1)
    if n_boot < max(10, n_samples ** (1.0 / 3.0)):
        warn(
            f"Using the fractional value {max_samples=} when {msg}"
            f"results in a low number ({n_boot}) of bootstrap samples. "
            "We recommend passing `max_samples` as an integer instead.",
            UserWarning,
            stacklevel=5,
        )
    return n_boot


def _row_weights(X, sample_weight):
    # An explicit 1.0 selects weighted sampling in sklearn 1.9, unlike None.
    # Preserve float32 until the draw count and probabilities are computed.
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight)
    single = sample_weight is not None and sample_weight.dtype == np.float32
    return check_sample_weight(sample_weight, X, dtype=np.float32 if single else np.float64)


def _integer_scaled_bootstrap(sample_weight, n_samples_bootstrap: int) -> bool:
    """Whether sklearn < 1.9's tree weights ``sample_weight * counts`` stay small integers."""
    return bool(
        np.all(sample_weight == np.floor(sample_weight))
        and float(np.max(sample_weight)) * n_samples_bootstrap < _INTEGER_SCALED_LIMIT
    )


def _validate_multi_output_targets(forest, y, sample_weight):
    """Encode multi-output targets and class weights with sklearn's own forest helper."""
    validate = forest._validate_y_class_weight
    if "sample_weight" in signature(validate).parameters:
        return validate(y, sample_weight)
    return validate(y)  # scikit-learn < 1.9


def _generate_sample_indices_py(seed: int, n_samples: int, n_boot: int, sample_weight):
    """Bootstrap rows; ``sample_weight`` holds the draw probabilities (None before sklearn 1.9)."""
    rng = check_random_state(int(seed))
    if sample_weight is None:
        return rng.randint(0, n_samples, n_boot).astype(np.int32)
    # NumPy checks the sum of p with the tolerance of its type, so float32 probabilities stay float32.
    single = sample_weight.astype(np.float32)
    p = single if np.array_equal(single, sample_weight) else sample_weight
    return rng.choice(n_samples, n_boot, replace=True, p=p).astype(np.int32)


class _ForestTree(Tree):
    """Tree with compact integer counts or independently summed node weights.

    For exact integer sums, forest inference compiles from ``_raw_counts`` in
    parallel C++ and tree inspection materializes the arrays lazily. For
    fractional weights the builder supplies separate totals for normalization
    during fit. Multi-output trees store their
    counts as ``(node, output, max_n_classes)`` with zero padding, as sklearn
    lays out ``value``. ``_missing_left`` holds the per-node direction for
    missing values learned in training, or ``None`` when training saw none.
    """

    def __init__(
        self,
        packed: bytes,
        raw_counts: bytes,
        is_f64: bool,
        max_depth: int,
        n_features: int,
        n_classes,
        missing_left: bytes | None = None,
    ):
        self._packed = packed
        self._raw_counts = raw_counts
        self._is_f64 = bool(is_f64)
        self._missing_left = missing_left
        self.max_depth = int(max_depth)
        self.n_features = int(n_features)
        self.n_classes = np.atleast_1d(np.asarray(n_classes, dtype=np.intp))
        self.n_outputs = len(self.n_classes)
        self.max_n_classes = int(self.n_classes.max())
        self._weighted_cache = None
        self._value_cache = None
        # The general builder includes an extra column for fractional weights and
        # regression targets. Keep raw bytes lazily so fit() avoids eager NumPy
        # materialization; prepare_query() normalizes regression leaves in C++,
        # while classifiers and tree inspection materialize on first access.
        width = self.n_outputs * self.max_n_classes
        self._has_sep_weight = bool(
            self._is_f64 and len(raw_counts) == self.node_count * (width + 1) * 8
        )

    def _materialize(self):
        if self._value_cache is None:
            width = self.n_outputs * self.max_n_classes
            if getattr(self, "_has_sep_weight", False):
                rows = np.frombuffer(self._raw_counts, dtype=np.float64).reshape(-1, width + 1)
                self._weighted_cache = rows[:, -1].copy()
                self._value_cache = (rows[:, :-1] / rows[:, -1:]).reshape(
                    self.node_count, self.n_outputs, self.max_n_classes
                )
                self._raw_counts = None
                self._has_sep_weight = False
            else:
                counts = np.frombuffer(
                    self._raw_counts, dtype=np.float64 if self._is_f64 else np.int32
                ).reshape(-1, self.n_outputs, self.max_n_classes)
                weighted = np.sum(counts[:, 0, :], axis=1, dtype=np.float64)
                self._weighted_cache = weighted
                self._value_cache = counts / weighted[:, None, None]

    @property
    def weighted_n_node_samples(self):
        self._materialize()
        return self._weighted_cache

    @weighted_n_node_samples.setter
    def weighted_n_node_samples(self, arr):
        if self._raw_counts is not None:
            self._materialize()
        self._weighted_cache = arr
        self._raw_counts = None
        self._has_sep_weight = False

    @property
    def value(self):
        self._materialize()
        return self._value_cache

    @value.setter
    def value(self, arr):
        if self._raw_counts is not None:
            self._materialize()
        self._value_cache = arr
        self._raw_counts = None
        self._has_sep_weight = False

    @property
    def missing_go_to_left(self):
        """Direction of missing values at each split, as in sklearn's ``Tree``."""
        if self._missing_left is not None:
            return np.frombuffer(self._missing_left, dtype=np.uint8)
        return super().missing_go_to_left

    def _node_weights(self):
        # Read the stored counts, so that importances leave the tree compact.
        if self._raw_counts is None or (self._is_f64 and not self._has_sep_weight):
            return super()._node_weights()
        return self._raw_counts, 1 if self._has_sep_weight else 0

    def _compact_nodes(self, keep):
        if self._missing_left is not None:
            self._missing_left = self.missing_go_to_left[keep].tobytes()

    def apply(self, X):
        """NumPy traversal that sends missing values the way sklearn does."""
        sparse = is_sparse(X)
        nodes = self.nodes
        missing_left = self.missing_go_to_left.astype(bool)
        current = np.zeros(X.shape[0], dtype=np.intp)
        rows = np.arange(X.shape[0])
        while rows.size:
            rows = rows[nodes["left"][current[rows]] != -1]
            if not rows.size:
                break
            node = current[rows]
            branch = nodes[node]
            values = X[rows, branch["feature"]]
            if sparse:
                # CSR matrices return a row matrix, CSR arrays a vector.
                values = np.asarray(values).ravel()
            go_left = np.where(np.isnan(values), missing_left[node], values <= branch["threshold"])
            current[rows] = np.where(go_left, branch["left"], branch["right"])
        return current

    def predict(self, X):
        value = self.value[self.apply(X)]
        return value[:, 0, :] if self.n_outputs == 1 else value

    def compute_partial_dependence(self, X, target_features, out):
        """Add this tree's partial dependence on the grid ``X`` to ``out``.

        scikit-learn's "recursion" method for single-output regression trees: a
        split on a target feature follows the grid value, and any other split
        visits both children, weighted by their share of the training weight.
        """
        value = np.ascontiguousarray(self.value[:, 0, 0], dtype=np.float64)
        weighted = np.ascontiguousarray(self.weighted_n_node_samples, dtype=np.float64)
        grid = np.ascontiguousarray(X, dtype=np.float32)
        targets = np.ascontiguousarray(target_features, dtype=np.int64)
        if _cpu_native is not None:
            _cpu_native.tree_partial_dependence(self._packed, value, weighted, grid, targets, out)
            return
        nodes = self.nodes
        left, right = nodes["left"].tolist(), nodes["right"].tolist()
        feature, threshold = nodes["feature"].tolist(), nodes["threshold"].tolist()
        column = {int(f): i for i, f in reversed(list(enumerate(targets.tolist())))}
        for row in range(grid.shape[0]):
            stack = [(0, 1.0)]
            total = 0.0
            while stack:
                node, weight = stack.pop()
                if left[node] == -1:
                    out[row] += weight * value[node]
                    total += weight
                elif feature[node] in column:
                    goes_left = grid[row, column[feature[node]]] <= threshold[node]
                    stack.append((left[node] if goes_left else right[node], weight))
                else:
                    fraction = weighted[left[node]] / weighted[node]
                    stack.append((left[node], weight * fraction))
                    stack.append((right[node], weight * (1 - fraction)))
            if not 0.999 < total < 1.001:
                raise ValueError(f"Total weight should be 1.0 but was {total:.9f}")


def _validate_query(estimator, X):
    """Validate a query like sklearn's forests: dense float32 rows may hold NaN, CSR may not."""
    sparse = is_sparse(X)
    X = validate_data(
        estimator,
        X,
        reset=False,
        dtype=np.float32,
        order=None if sparse else "C",
        accept_sparse="csr",
        ensure_all_finite=False if sparse else "allow-nan",
    )
    if sparse:
        # Summing duplicate finite coordinates can overflow float32.
        X = _canonical_sparse(X.tocsr())
        assert_all_finite(X.data, input_name="X", estimator_name=type(estimator).__name__)
        return X
    return np.require(X, dtype=np.float32, requirements=["C", "A"])


def _canonical_sparse(X):
    """Sorted, duplicate-free CSR or CSC matrix; copies rather than changing the caller's."""
    if not X.has_canonical_format:
        X = X.copy()
        X.sum_duplicates()
    return X


def _sparse_arrays(X):
    """The native kernels' view of a canonical sparse matrix: float32, int32, int64."""
    return (
        np.ascontiguousarray(X.data, dtype=np.float32),
        np.ascontiguousarray(X.indices, dtype=np.int32),
        np.ascontiguousarray(X.indptr, dtype=np.int64),
    )


# Keep these integer modes in sync with the CPU and Metal query entry points.
_PROBA = 0
_LABELS = 1
_LEAVES = 2

# CPU layout requests for prepare_query.
_LAYOUT_PREORDER = 1
_LAYOUT_AUTO = 2


def _query_buffers(trees, n_outputs):
    """Share packed counts across CPU and Metal without materializing tree values."""
    packed = [t._packed for t in trees]
    width = _plan_width(trees[0], n_outputs)
    if n_outputs == 1 and all(
        getattr(t, "_raw_counts", None) is not None and not getattr(t, "_has_sep_weight", False)
        for t in trees
    ):
        counts = [t._raw_counts for t in trees]
        f64_flags = [bool(t._is_f64) for t in trees]
        return packed, counts, width, f64_flags
    # Pruned and fractional-weight trees must use their normalized probabilities.
    return packed, [_plan_values(t, width) for t in trees], width, None


def _query_plan(trees, n_features, n_outputs, n_threads, sparse=False, regression=False):
    """Build the CPU traversal plan.

    Sparse queries use preorder, with the busier child following its parent.
    For dense queries the builder chooses between preorder and siblings side by side.
    A regression plan stores each leaf's mean for every output.
    """
    layout = _LAYOUT_PREORDER if sparse else _LAYOUT_AUTO
    missing = [t._missing_left for t in trees]
    if all(m is None for m in missing):
        missing = None
    if regression:
        if all(
            getattr(t, "_has_sep_weight", False) and getattr(t, "_raw_counts", None) is not None
            for t in trees
        ):
            return _cpu_native.prepare_query(
                [t._packed for t in trees],
                [t._raw_counts for t in trees],
                n_features,
                n_outputs,
                True,
                [True] * len(trees),
                n_threads,
                missing,
                layout,
                True,
            )
        values = [
            np.ascontiguousarray(t.value, dtype=np.float64).reshape(t.node_count, n_outputs)
            for t in trees
        ]
        return _cpu_native.prepare_query(
            [t._packed for t in trees],
            values,
            n_features,
            n_outputs,
            False,
            None,
            n_threads,
            missing,
            layout,
            True,
        )
    packed, values, width, f64_flags = _query_buffers(trees, n_outputs)
    return _cpu_native.prepare_query(
        packed,
        values,
        n_features,
        width,
        f64_flags is not None,
        f64_flags,
        n_threads,
        missing,
        layout,
    )


def _plan_width(tree, n_outputs):
    width = int(tree.max_n_classes) * n_outputs
    # Multi-output plans store every output's probabilities side by side. The
    # plan treats one or two columns as a binary problem, so pad to three.
    return max(width, 3) if n_outputs > 1 else width


def _plan_values(tree, width):
    value = np.ascontiguousarray(tree.value, dtype=np.float64).reshape(tree.node_count, -1)
    if value.shape[1] < width:
        value = np.pad(value, ((0, 0), (0, width - value.shape[1])))
    return value


def _member_leaves(member, X, *, n_threads=1):
    """Leaf of each query row in one member tree, on the forest's native traversal.

    Handles missing values, sparse rows, multi-output trees and splits learned
    on missing values. The compiled plans are cached on the member's tree.
    """
    X = _validate_query(member, X)
    if _cpu_native is None:
        return member.tree_.apply(X)
    sparse = is_sparse(X)
    tree = member.tree_
    plans = tree._leaf_plans or (None, None)  # for dense and for sparse rows
    plan = plans[sparse]
    if plan is None:
        is_reg_tree = bool(getattr(tree, "_has_sep_weight", False) and tree.max_n_classes == 1)
        plan = _query_plan(
            [tree],
            member.n_features_in_,
            member.n_outputs_,
            1,
            sparse,
            regression=is_reg_tree,
        )
        tree._leaf_plans = (plans[0], plan) if sparse else (plan, plans[1])
    if sparse:
        raw = _cpu_native.predict_forest_csr(plan, *_sparse_arrays(X), X.shape[0], _LEAVES, None, n_threads)
    else:
        raw = _cpu_native.predict_forest(plan, X, _LEAVES, None, False, False, n_threads)
    return np.frombuffer(raw, dtype=np.intp)


def _fit_single_tree(model, X, y, sample_weight, forests=None):
    """Fit one tree with ``model``'s parameters.

    ``forests`` holds the forest classes for the best and the random splitter, by
    default the classifiers. Returns the one-tree forest and the details of its fit
    event, which the caller records under the name of the tree the user fitted.
    """
    best, random = forests or (RandomForestClassifier, ExtraTreesClassifier)
    forest = (random if model.splitter == "random" else best)(n_estimators=1, bootstrap=False)
    # A subclass may add constructor parameters or leave some out.
    for name in (*forest.estimator_params, "class_weight"):
        if hasattr(model, name):
            setattr(forest, name, getattr(model, name))
    forest.estimators_ = []
    # A standalone tree draws its splitter seed directly from random_state.
    # A forest draws tree seeds first, then each tree draws its splitter seed.
    return forest, forest._fit(X, y, sample_weight, previous=None, single_tree=True)


# Holds another object each time a member gets another tree. Forests compare the trees of
# their members with those of their query plans only when it changed.
_last_edit = [object()]


class _ForestMember:
    """Refit and tags shared by the classification and regression members."""

    _mlxlearn_supports_multi_output = True

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == "tree_":
            _last_edit[0] = object()

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = tags.input_tags.allow_nan = True
        return tags

    def fit(self, X, y, sample_weight=None, check_input=True):
        """Refit a detached member, including clones used to compute pruning paths."""
        self._validate_params()
        forest, event = _fit_single_tree(self, X, y, sample_weight, self._forest_classes())
        record_event(type(self).__name__, "fit", **event)
        member = forest.estimators_[0]
        fitted = member.__dict__
        for name in member.get_params(deep=False):
            del fitted[name]
        for name in ("classes_", "feature_names_in_"):
            if hasattr(forest, name):
                fitted[name] = getattr(forest, name)
        # Keep attributes other code attached to this estimator before the fit.
        for name in self._stale_attributes:
            self.__dict__.pop(name, None)
        self.__dict__.update(fitted)
        _last_edit[0] = object()
        return self


class _ForestEstimator(_ForestMember, DecisionTreeClassifier):
    """Lightweight DecisionTreeClassifier member that computes ``_node_labels`` lazily.

    Queries the specialized single-tree kernels cannot serve (missing values,
    sparse rows, multi-output trees and splits learned on missing values) use
    the forest's native traversal for this one tree.
    """

    _stale_attributes = ("feature_names_in_", "_tree_labels")

    def _forest_classes(self):
        return RandomForestClassifier, ExtraTreesClassifier

    def _general_leaves(self, X):
        return _member_leaves(self, X)

    def _traverse(self, X, check_input, operation, *, labels=False):
        if not hasattr(self, "tree_"):
            check_is_fitted(self)
        general = self.n_outputs_ > 1 or self.tree_._missing_left is not None or is_sparse(X)
        if not general:
            try:
                return super()._traverse(X, check_input, operation, labels=labels)
            except ValueError:
                # Missing values need the NaN-aware traversal; any other invalid
                # input is rejected again by its validation.
                pass
        leaves = self._general_leaves(X)
        return self._decode_leaves(leaves) if labels else leaves

    def predict_proba(self, X, check_input=True):
        """Return the weighted class fractions in each query row's leaf."""
        leaves = self._traverse(X, check_input, "predict_proba")
        value = self.tree_.value[leaves]
        if self.n_outputs_ == 1:
            return value[:, 0, :]
        return [value[:, k, :n] for k, n in enumerate(self.n_classes_)]

    def predict(self, X, check_input=True):
        """Return the most frequent class in the leaf reached by each row."""
        if getattr(self, "n_outputs_", 1) == 1:
            return super().predict(X, check_input)
        return _multi_output_labels(self.classes_, self.predict_proba(X, check_input))


class _ForestExtraTree(_ForestEstimator, SklearnExtraTreeClassifier):
    """ExtraTreeClassifier member with the same packed storage and traversal."""


def _tied_rows(proba, tol):
    """Rows whose two largest values differ by at most ``tol``."""
    width = proba.shape[1]
    if width == 2:
        return np.flatnonzero(np.abs(proba[:, 1] - proba[:, 0]) <= tol)
    if width > 8:
        near = proba.max(axis=1, keepdims=True) - proba <= tol
        return np.flatnonzero(np.count_nonzero(near, axis=1) > 1)
    # With few columns, operations on whole columns beat a short loop per row.
    first, second = np.maximum(proba[:, 0], proba[:, 1]), np.minimum(proba[:, 0], proba[:, 1])
    for column in proba.T[2:]:
        np.maximum(second, np.minimum(first, column), out=second)
        np.maximum(first, column, out=first)
    return np.flatnonzero(first - second <= tol)


def _multi_output_labels(classes, proba):
    out = np.empty((proba[0].shape[0], len(classes)), dtype=classes[0].dtype)
    for k, (cls, p) in enumerate(zip(classes, proba, strict=True)):
        out[:, k] = cls.take(np.argmax(p, axis=1), axis=0)
    return out


def _compact_fit_eligible(n, d, n_classes, min_leaf, min_weight, min_decrease, bootstrap_bound):
    """Shared limits for the byte-valued ExtraTrees and hybrid Metal builders."""
    return (
        64 <= n <= 65535
        and d <= 2048
        and 2 <= n_classes <= 12
        and min_leaf == 1
        and min_weight == 0
        and min_decrease == 0
        and bootstrap_bound <= 65535
    )


def _may_be_byte_features(X):
    """Reject obvious non-byte inputs before initializing Metal in auto mode."""
    # Mirror the sample in precheck_u8_sample. The native builder still
    # validates every entry before using the byte-valued training path.
    flat = X.reshape(-1)
    for item in flat[::max(1, flat.size // 64)]:
        value = float(item)
        if not (0 <= value <= 255 and value.is_integer()):
            return False
    last = float(flat[-1])
    return 0 <= last <= 255 and last.is_integer()


def _metal_fit_eligible(forest, batch, X):
    """Check the automatic crossover and screen inputs before Metal setup."""
    return (
        forest._n_samples >= 8000
        and len(batch.seeds) >= 16
        # Match the automatic Metal trainer's allocation cap in _forest_metal.mm.
        and forest._n_samples * len(batch.seeds) <= 32_000_000
        and _compact_fit_eligible(
            forest._n_samples,
            forest.n_features_in_,
            forest.n_classes_,
            batch.min_leaf,
            forest.min_weight_fraction_leaf,
            forest.min_impurity_decrease,
            batch.weights.bootstrap_bound,
        )
        and _may_be_byte_features(X)
    )


def _metal_query_eligible(total_nodes: int, n_query: int, mode: int) -> bool:
    """Measured automatic Metal crossover for deep-forest batch inference."""
    return (
        mode != _LEAVES
        and total_nodes >= 250_000
        and n_query >= 4096
        and total_nodes * n_query >= 4_000_000_000
    )


# Forests whose training paths average at least this many splits answer dense
# queries on the CPU, unless there are many rows (see _cpu_queries_faster).
_METAL_MAX_PATH_DEPTH = 40.0


class _QueryPlanCache:
    """Mutable holder for lazily compiled native query plans."""

    __slots__ = ("members", "trees", "edit", "cpu", "cpu_sparse", "metal", "metal_rows")

    def __init__(self, members=(), trees=()):
        self.members, self.trees = members, trees  # what the plans are compiled from
        self.edit = None  # the last edit of any member when these held the trees
        self.clear()

    def clear(self):
        self.cpu = None
        self.cpu_sparse = None
        self.metal = None
        self.metal_rows = None  # see _cpu_queries_faster

    def __reduce__(self):
        return (_QueryPlanCache, ())


@dataclass(frozen=True, slots=True)
class _FitWeights:
    """Sampling and arithmetic decisions shared by all trees in this fit."""

    sample_weight: np.ndarray | None
    n_bootstrap: int
    balanced_subsample: bool
    scaled_f32: bool
    use_integer_counts: bool
    bootstrap_bound: int
    needs_rounding: bool
    normalized: bool = False  # float32 draw weights are normalized in their own precision


@dataclass(frozen=True, slots=True)
class _TreeBatch:
    """Resolved limits and seeds for the trees added by one fit call."""

    seeds: np.ndarray
    max_depth: int
    min_split: int
    min_leaf: int
    max_features: int
    weights: _FitWeights
    n_threads: int
    single_tree: bool
    weight_sum_buffer: int
    # mlxlearn's exact_parity setting when the fit started (see Config).
    exact_parity: bool

    def native_args(self, forest):
        """Common positional arguments for the dense and general native builders."""
        # Values above the row count all prevent splitting. Cap them before
        # passing Python integers through the extension's signed int fields.
        limit = forest._n_samples + 1
        return (
            len(self.seeds),
            self.max_depth,
            min(self.min_split, limit),
            min(self.min_leaf, limit),
            self.max_features,
            float(forest.min_weight_fraction_leaf),
            float(forest.min_impurity_decrease),
            bool(forest.bootstrap),
            int(self.weights.n_bootstrap),
            self.seeds,
            forest._draw_probabilities()
            if forest.bootstrap and _WEIGHTED_BOOTSTRAP
            else self.weights.sample_weight,
            self.weights.balanced_subsample,
            self.n_threads,
        )


@dataclass(frozen=True, slots=True)
class _FitResult:
    """Packed trees, optional missing-value directions and fit diagnostics."""

    trees: tuple
    backend: str
    solver: str
    reason: str
    missing: list[bytes] | None = None


class _BaseForest(BackendMixin):
    """Shared forest training, fitted state and native query dispatch.

    Subclasses supply the target handling: ``_prepare_targets``,
    ``_resolve_builder``, ``_needs_general_builder``, ``_native_targets``,
    ``_same_targets``, the member hooks (``_new_member``, ``_member_targets``,
    ``_tree_n_classes``), ``_compute_oob`` and the query hooks
    (``_fused_dense_queries``, ``_native_request``, ``_decode``,
    ``_predict_portable``).
    """

    _random_splitter: bool
    _regression = False
    _oob_attributes: tuple[str, ...] = ()
    _warm_start_target_error = "warm_start requires the same outputs."
    _mlxlearn_supports_multi_output = True

    def _check_criterion(self):
        """Reject criteria the subclass cannot train."""

    def _try_metal_query(self, X, mode, operation):
        """Return ``(handled, result)``. Forests without Metal queries never handle one."""
        return False, None

    def _order_free(self, targets, batch):
        """Whether the general builder may ignore scikit-learn's sample order.

        Class counts need no flag: the builder decides from the tree weights.
        """
        return False

    def _general_solver(self, batch):
        """Diagnostic solver name of a fit on the general native builder."""
        return "random-native" if self._random_splitter else "exact-native"

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # Sparse CSR/CSC inputs train and predict natively; missing values are
        # supported for every criterion, as in sklearn's forests.
        tags.input_tags.sparse = True
        return tags

    def __sklearn_is_fitted__(self):
        return len(getattr(self, "estimators_", ())) > 0

    def _check_warm_start(self, previous):
        """Existing trees and their reconstructed draws must keep their meaning."""
        if self.n_features_in_ != previous.n_features_in_ or not np.array_equal(
            getattr(self, "feature_names_in_", None), getattr(previous, "feature_names_in_", None)
        ):
            raise ValueError("warm_start requires the same features in the same order.")
        if self.n_outputs_ != previous.n_outputs_ or not self._same_targets(previous):
            raise ValueError(self._warm_start_target_error)
        if (
            self._n_samples != previous._n_samples
            or self._n_samples_bootstrap != previous._n_samples_bootstrap
            or (self.bootstrap and not np.array_equal(self._draw_weight(), previous._draw_weight()))
        ):
            raise ValueError("warm_start requires the same sample count and bootstrap draws.")

    def _check_dense_features(self, X):
        """Reject infinities and report whether training needs NaN directions."""
        assert_all_finite(X, allow_nan=True, input_name="X", estimator_name=type(self).__name__)
        return bool(np.isnan(X).any())

    def _validate_fit_data(self, X, y, device, single_tree):
        """Validate dimensions and select which builder checks the coordinates."""
        for name in ("max_leaf_nodes", "monotonic_cst"):
            value = getattr(self, name)
            if value is not None:
                raise UnsupportedParameterError(
                    f"{type(self).__name__} supports {name}=None, got {value!r}.",
                    parameter=name,
                    value=value,
                )
        self._check_criterion()

        if is_sparse(y):
            raise ValueError("sparse multilabel-indicator for y is not supported.")

        if not self.bootstrap and self.max_samples is not None:
            raise ValueError(
                "`max_sample` cannot be set if `bootstrap=False`. "
                "Either switch to `bootstrap=True` or set `max_sample=None`."
            )
        if not self.bootstrap and self.oob_score:
            raise ValueError("Out of bag estimation only available if bootstrap=True")

        sparse_X = is_sparse(X)
        general = self._needs_general_builder(sparse_X, single_tree)
        missing_seen = False

        # Native engine validates every coordinate of X during blocked transpose.
        native_checks_X = not general and (_cpu_native is not None or device == "gpu")
        if (
            native_checks_X
            and type(X) is np.ndarray
            and X.ndim == 2
            and X.shape[0] > 0
            and X.shape[1] > 0
            and X.dtype == np.float32
            and X.flags.c_contiguous
            and X.flags.aligned
            and type(y) is np.ndarray
            and y.ndim == 1
            and y.shape[0] == X.shape[0]
            and y.dtype.kind in "biu"
            and y.flags.c_contiguous
            and y.flags.aligned
        ):
            self.n_features_in_ = X.shape[1]
            self.__dict__.pop("feature_names_in_", None)
        else:
            X, y = validate_data(
                self,
                X,
                y,
                multi_output=True,
                accept_sparse="csc" if sparse_X else False,
                dtype=np.float32,
                order=None if sparse_X else "C",
                ensure_all_finite=False if (general or native_checks_X) else "allow-nan",
            )
            y = np.atleast_1d(y)
            if y.ndim == 2 and y.shape[1] == 1:
                # Forests warn about a column vector, single trees accept it.
                if not single_tree:
                    warn(
                        "A column-vector y was passed when a 1d array was expected. Please change "
                        "the shape of y to (n_samples,), for example using ravel().",
                        DataConversionWarning,
                        stacklevel=3,
                    )
                y = y[:, 0]
            if y.ndim == 2:
                general = True
            if sparse_X:
                X = _canonical_sparse(X.tocsc())
                assert_all_finite(X.data, input_name="X", estimator_name=type(self).__name__)
            else:
                X = np.require(X, requirements=["A", "C"])
                if general:
                    missing_seen = self._check_dense_features(X)

        return X, y, general, missing_seen

    def _resolve_weights(self, n, combined_sw, balanced_subsample):
        """Preserve the installed splitter's draw probabilities and rounding."""
        if combined_sw is not None and not (0.0 < float(np.sum(combined_sw)) < np.inf):
            raise ValueError("sample_weight must have a finite, nonzero total weight.")

        n_samples_bootstrap = (
            _resolve_n_samples_bootstrap(n, self.max_samples, combined_sw) if self.bootstrap else 0
        )

        # Older versions multiplied the counts and per-tree class weights
        # into a copy of the input array, rounding after each operation.
        scaled_f32 = (
            self.bootstrap
            and not _WEIGHTED_BOOTSTRAP
            and combined_sw is not None
            and combined_sw.dtype == np.float32
        )
        normalized = False
        if combined_sw is not None:
            if self.bootstrap and _WEIGHTED_BOOTSTRAP and combined_sw.dtype == np.float32:
                combined_sw = combined_sw / combined_sw.sum()
                normalized = True
            # Native training, OOB and estimators_samples_ share this owned copy.
            combined_sw = np.array(combined_sw, dtype=np.float64, order="C", copy=True)

        sw_uniform = combined_sw is None or (
            combined_sw[0] > 0.0 and bool(np.all(combined_sw == combined_sw[0]))
        )
        # Largest total weight one bootstrap tree can hold on the integer engines.
        boot_weight_bound = n_samples_bootstrap
        if not self.bootstrap:
            integer_weights = sw_uniform
        elif _WEIGHTED_BOOTSTRAP or sw_uniform:
            integer_weights = True  # draw counts, scaled at most by one constant
        else:
            # sklearn < 1.9 fits each tree on sample_weight * counts.
            integer_weights = _integer_scaled_bootstrap(combined_sw, n_samples_bootstrap)
            if integer_weights:
                boot_weight_bound = int(np.max(combined_sw)) * n_samples_bootstrap
        integer_weight_path = not balanced_subsample and integer_weights
        # Only a power-of-two scale preserves the rounding of a unit-weight
        # split. Other constants need the actual sample weights at each node,
        # even for a hybrid fit with Metal traversal.
        weighted_uniform = (
            combined_sw is not None
            and sw_uniform
            and (not self.bootstrap or not _WEIGHTED_BOOTSTRAP)
            and frexp(float(combined_sw[0]))[0] != 0.5
        )
        needs_rounding = weighted_uniform or (scaled_f32 and not integer_weight_path)
        return _FitWeights(
            sample_weight=combined_sw,
            normalized=normalized,
            n_bootstrap=n_samples_bootstrap,
            balanced_subsample=balanced_subsample,
            scaled_f32=scaled_f32,
            use_integer_counts=integer_weight_path,
            bootstrap_bound=boot_weight_bound,
            needs_rounding=needs_rounding,
        )

    def _fit_general(self, X, targets, batch):
        """Train with the native best or random splitter.

        ``targets`` holds class codes for classifiers and float64 values for regressors.
        """
        n, d = X.shape
        if is_sparse(X):
            dense = None
            data, indices, indptr = _sparse_arrays(X)
        else:
            dense, data, indices, indptr = X, None, None, None
        packed, counts, depths, missing = _cpu_native.fit_forest_general(
            dense,
            data,
            indices,
            indptr,
            n,
            d,
            *self._native_targets(targets),
            *batch.native_args(self),
            _LEGACY_SPLITTER,
            _FAITHFUL_ORDER,
            _WEIGHTED_BOOTSTRAP,
            batch.weights.scaled_f32,
            self._random_splitter,
            _LEGACY_ZERO_TOLERANCE,
            batch.single_tree,
            batch.weight_sum_buffer,
            self._order_free(targets, batch),
            bool(batch.exact_parity),
        )
        return (packed, counts, depths, [True] * len(packed)), missing

    def _train_batch(self, X, targets, batch, *, device, general, missing_seen) -> _FitResult:
        """Train on the selected engine and retain learned NaN directions if needed."""
        if not general:
            try:
                # Only classifiers have dense engines; regressors always train on the general one.
                dense = self._fit_dense(X, targets, batch, device)
            except ValueError:
                if _cpu_native is None and device != "gpu":
                    raise
                # Dense engines validate during conversion. Only NaN allows
                # retrying on the general splitter. Infinity remains an error.
                if not self._check_dense_features(X):
                    raise
                if device == "gpu":
                    raise UnsupportedInputError(
                        "Metal forest training does not support missing values."
                    ) from None
                missing_seen = True
            else:
                if dense is not None:
                    return dense
                missing_seen = bool(np.isnan(X).any())

        raw, missing = self._fit_general(X, targets, batch)
        # With no missing training values, prediction follows the larger
        # child, which the tree structure already encodes.
        solver = self._general_solver(batch)
        reason = "unsupported-on-metal" if device == "auto" else "selected"
        return _FitResult(raw, "cpu", solver, reason, missing if missing_seen else None)

    def _append_trees(self, batch, result, device):
        """Wrap the new trees as member estimators."""
        member = type(self.estimator_)
        n_features = self.n_features_in_
        n_classes = np.atleast_1d(np.asarray(self._tree_n_classes(), dtype=np.intp))
        shared = {name: getattr(self, name) for name in self.estimator_params}
        # sklearn exposes the requested integer even if it exceeds n_features.
        exact_limit = isinstance(self.max_features, Integral)
        shared.update(
            self._member_targets(),
            splitter=self.estimator_.splitter,
            n_features_in_=n_features,
            n_outputs_=self.n_outputs_,
            max_features_=int(self.max_features) if exact_limit else batch.max_features,
            _tree_device=device,
            _execution_backend_=result.backend,
        )
        missing = repeat(None) if result.missing is None else result.missing
        trees = []
        for seed, packed, counts, depth, is_f64, missing_left in zip(
            batch.seeds.tolist(), *result.trees, missing, strict=False
        ):
            est = member.__new__(member)
            tree = _ForestTree(packed, counts, is_f64, depth, n_features, n_classes, missing_left)
            est.__dict__.update(shared, random_state=seed, tree_=tree)
            trees.append(est)
        if self.ccp_alpha > 0:
            prune_trees([e.tree_ for e in trees], self.ccp_alpha, _resolve_threads(self.n_jobs))
        self.estimators_.extend(trees)

    def _index_trees(self):
        """Drop the query plans when they belong to other trees than ``estimators_`` holds."""
        members = self.estimators_
        if type(members) is not list:
            members = list(members)
        cache = self.__dict__.get("_plan_cache")
        edit = _last_edit[0]
        if cache is not None and members == cache.members and edit is cache.edit:
            return
        trees = [e.tree_ for e in members]
        if cache is None or trees != cache.trees or members != cache.members:
            self._total_nodes = sum(t.node_count for t in trees)
            # Metal traversal does not handle learned missing-value directions.
            self._missing_splits = any(t._missing_left is not None for t in trees)
            self._plan_cache = cache = _QueryPlanCache(list(members), trees)
        # Members of other classes leave no mark, so their trees are compared every time.
        cache.edit = edit if all(isinstance(e, _ForestMember) for e in members) else None

    def fit(self, X, y, sample_weight=None):
        """Build a forest of trees from the training set.

        ``X`` may be dense (missing values encoded as NaN are supported) or a
        SciPy sparse matrix, and ``y`` may hold several outputs.
        """
        # Validation and OOB scoring can both fail. Publish the new fitted state
        # only once all trees, metadata and diagnostics are ready.
        previous = self if self.warm_start and self.__sklearn_is_fitted__() else None
        candidate = copy(self)
        candidate.estimators_ = list(previous.estimators_) if previous is not None else []
        if previous is None or not self.oob_score:
            for name in self._oob_attributes:
                candidate.__dict__.pop(name, None)
        event = candidate._fit(X, y, sample_weight, previous)
        record_event(
            type(self).__name__, "fit", **event, n_estimators=len(candidate.estimators_)
        )
        self.__dict__ = candidate.__dict__
        return self

    def _fit(self, X, y, sample_weight, previous, *, single_tree=False):
        self._validate_params()
        config = get_config()
        device = config.device

        X, y, general, missing_seen = self._validate_fit_data(X, y, device, single_tree)
        n, d = X.shape
        feature_limit = _resolve_max_features(self.max_features, d)
        targets, weights = self._prepare_targets(X, y, sample_weight, single_tree=single_tree)
        n_existing = len(self.estimators_)
        n_more = self.n_estimators - n_existing
        if n_more < 0:
            raise ValueError(
                f"n_estimators={self.n_estimators} must be larger or equal to "
                f"len(estimators_)={n_existing} when warm_start==True"
            )

        min_leaf = _sample_limit(self.min_samples_leaf, n)
        general, missing_seen = self._resolve_builder(
            X,
            weights,
            general=general,
            missing_seen=missing_seen,
            device=device,
            n_more=n_more,
            min_leaf=min_leaf,
            single_tree=single_tree,
        )

        self._n_samples = n
        self._n_samples_bootstrap = weights.n_bootstrap if self.bootstrap else None
        self._sample_weight = weights.sample_weight
        self._normalized_weight = weights.normalized
        self.estimator_ = self._new_member()
        if previous is not None:
            self._check_warm_start(previous)

        min_split = max(2, _sample_limit(self.min_samples_split, n), 2 * min_leaf)
        depth = n if self.max_depth is None else min(self.max_depth, n)
        n_threads = _resolve_threads(self.n_jobs)

        seed_source = resolve_seed(None) if self.random_state is None else self.random_state
        rng = check_random_state(seed_source)

        if n_more == 0:
            backend = getattr(self, "_execution_backend_", "cpu")
            solver = "warm-start-noop"
            reason = "selected"
            warn(
                "Warm-start fitting without increasing n_estimators does not fit new trees.",
                UserWarning,
                stacklevel=2,
            )
            if not general and (_cpu_native is not None or device == "gpu"):
                assert_all_finite(
                    X, allow_nan=True, input_name="X", estimator_name=type(self).__name__
                )
        else:
            if self.warm_start and n_existing > 0:
                rng.randint(_MAX_INT, size=n_existing)
            tree_seeds = np.ascontiguousarray(rng.randint(_MAX_INT, size=n_more), dtype=np.int32)
            weight_sum_buffer = 0
            if (
                _BUFFERED_WEIGHT_SUM and self.min_weight_fraction_leaf
                and (weights.sample_weight is not None or weights.balanced_subsample)
            ):
                weight_sum_buffer = np.getbufsize()
            batch = _TreeBatch(
                seeds=tree_seeds,
                max_depth=depth,
                min_split=min_split,
                min_leaf=min_leaf,
                max_features=feature_limit,
                weights=weights,
                n_threads=n_threads,
                single_tree=single_tree,
                weight_sum_buffer=weight_sum_buffer,
                exact_parity=config.exact_parity,
            )
            result = self._train_batch(
                X, targets, batch, device=device, general=general, missing_seen=missing_seen
            )
            self._append_trees(batch, result, device)
            backend, solver, reason = result.backend, result.solver, result.reason

        self._index_trees()  # even without new trees, the old ones may not be those of the last query
        self._forest_device = device
        if self.oob_score and (n_more or not hasattr(self, "oob_score_")):
            self._compute_oob(X, targets, n_threads)

        self._set_backend(backend)
        return {"backend": backend, "reason": reason, "shape": X.shape, "solver": solver}

    def _ensure_cpu_plan(self, sparse=False):
        cache = self._plan_cache
        slot = "cpu_sparse" if sparse else "cpu"
        if getattr(cache, slot) is None and _cpu_native is not None:
            setattr(
                cache,
                slot,
                _query_plan(
                    cache.trees,  # another thread may have changed estimators_ since _index_trees
                    self.n_features_in_,
                    self.n_outputs_,
                    _resolve_threads(self.n_jobs),
                    sparse,
                    self._regression,
                ),
            )
        return getattr(cache, slot)

    def _draw_weight(self):
        """Weights the bootstrap draws rows by: sklearn >= 1.9 only, else uniform."""
        return self._sample_weight if _WEIGHTED_BOOTSTRAP else None

    def _draw_probabilities(self):
        """The draw weights as scikit-learn normalizes them, to the last bit."""
        weight = self._draw_weight()
        if weight is None or getattr(self, "_normalized_weight", False):
            return weight
        return weight / np.sum(weight)

    def _bootstrap_indices(self, est):
        n_boot = int(self._n_samples_bootstrap)
        if _cpu_native is not None:
            return np.frombuffer(
                _cpu_native.bootstrap_indices(
                    int(est.random_state), self._n_samples, n_boot, self._draw_probabilities()
                ),
                dtype=np.int32,
            )
        return _generate_sample_indices_py(
            est.random_state, self._n_samples, n_boot, self._draw_probabilities()
        )

    def _oob_averages(self, X, width, n_threads):
        """Average each row's leaf values over the trees that did not draw it."""
        n = X.shape[0]
        if self._fused_dense_queries() and not is_sparse(X) and _cpu_native is not None:
            seeds = np.array([e.random_state for e in self.estimators_], dtype=np.int32)
            sums, n_oob = _cpu_native.oob_predict(
                self._ensure_cpu_plan(),
                X,
                seeds,
                int(self._n_samples_bootstrap),
                self._draw_probabilities(),
                n_threads,
                bool(np.isnan(X).any()),
            )
            sums = np.frombuffer(sums, dtype=np.float64).reshape(n, self.n_outputs_, width)
            n_oob = np.frombuffer(n_oob, dtype=np.int64)
        else:
            if is_sparse(X):
                X = _canonical_sparse(X.tocsr())
            leaves = self._predict_validated(X, _LEAVES) if _cpu_native is not None else None
            sums = np.zeros((n, self.n_outputs_, width), dtype=np.float64)
            n_oob = np.zeros(n, dtype=np.int64)
            for t, est in enumerate(self.estimators_):
                drawn = self._bootstrap_indices(est)
                unsampled = np.flatnonzero(np.bincount(drawn, minlength=n) == 0)
                if len(unsampled):
                    leaf = est.tree_.apply(X[unsampled]) if leaves is None else leaves[unsampled, t]
                    sums[unsampled] += est.tree_.value[leaf]
                    n_oob[unsampled] += 1
        if (n_oob == 0).any():
            warn(
                "Some inputs do not have OOB scores. This probably means too few trees "
                "were used to compute any reliable OOB estimates.",
                UserWarning,
                stacklevel=3,
            )
        return sums / np.maximum(n_oob, 1)[:, None, None]

    def _predict_portable(self, X, mode):
        """NumPy traversal for installations without the native extension."""
        # Keep only the current tree's leaves unless the caller requests all.
        if mode == _LEAVES:
            leaves = np.empty((X.shape[0], len(self.estimators_)), dtype=np.intp)
            for t, est in enumerate(self.estimators_):
                leaves[:, t] = est.tree_.apply(X)
            return leaves
        total = 0.0
        for est in self.estimators_:
            total += est.tree_.value[est.tree_.apply(X)]
        return self._decode_mean(total / len(self.estimators_), mode)

    def _query(self, X, mode: int, operation: str):
        if not hasattr(self, "estimators_"):
            check_is_fitted(self)
        self._index_trees()
        if self._fused_dense_queries() and not is_sparse(X):
            result = self._query_dense(X, mode, operation)
            if result is not None:
                return result
        return self._query_general(X, mode, operation)

    def _query_dense(self, X, mode: int, operation: str):
        """Fused validation and traversal for finite dense queries.

        Returns ``None`` when the query needs the general path (missing values,
        containers that need sklearn's validation, or no native extension).
        """
        handled, result = self._try_metal_query(X, mode, operation)
        if handled:
            return result

        if not (
            _cpu_native is not None
            and type(X) is np.ndarray
            and X.ndim == 2
            and X.shape[0] > 0
            and X.shape[1] == self.n_features_in_
            and X.dtype.kind in "buif"
            and not hasattr(self, "feature_names_in_")
        ):
            return None
        if not native_floats(X):
            X = np.require(X, dtype=np.float32, requirements=["C", "A"])
        plan = self._ensure_cpu_plan()
        native_mode, payload = self._native_request(mode)
        n_threads = _resolve_threads(self.n_jobs)
        raw = _cpu_native.predict_forest(
            plan, X, native_mode, payload and payload[0], True, X.dtype == np.float64, n_threads
        )
        if raw is None:
            return None  # Nonfinite coordinate: validate and traverse with NaN support.
        self._note_query(operation, X.shape)
        return self._decode(raw, len(X), mode, native_mode, payload)

    def _note_query(self, operation, shape):
        reason = "sticky" if self.execution_backend_ == "cpu" else "auto-query"
        record_event(
            type(self).__name__,
            operation,
            "cpu",
            reason=reason,
            shape=shape,
            solver="cpu-forest-traversal",
        )

    def _query_general(self, X, mode: int, operation: str):
        """Validated traversal with missing values, sparse rows and multi-output trees."""
        X = _validate_query(self, X)
        result = self._predict_validated(X, mode)
        self._note_query(operation, X.shape)
        return result

    def _predict_validated(self, X, mode):
        """CPU traversal shared by general queries and close Metal decisions."""
        n = X.shape[0]
        if _cpu_native is None:
            return self._predict_portable(X, mode)

        plan = self._ensure_cpu_plan(is_sparse(X))
        n_threads = _resolve_threads(self.n_jobs)
        native_mode, payload = self._native_request(mode)
        if is_sparse(X):
            raw = _cpu_native.predict_forest_csr(
                plan, *_sparse_arrays(X), n, native_mode, payload and payload[0], n_threads
            )
        else:
            raw = _cpu_native.predict_forest(
                plan, X, native_mode, payload and payload[0], False, False, n_threads
            )
        return self._decode(raw, n, mode, native_mode, payload)

    def apply(self, X):
        """Apply all trees in the forest to X and return leaf indices."""
        return self._query(X, _LEAVES, "apply")

    def decision_path(self, X):
        """Return a CSR node indicator matrix and per-tree column pointers."""
        leaves = self._query(X, _LEAVES, "decision_path")
        trees = [e.tree_ for e in self.estimators_]
        return decision_paths(trees, leaves, _resolve_threads(self.n_jobs))

    @property
    def feature_importances_(self):
        """Impurity-based feature importances averaged across non-trivial trees."""
        check_is_fitted(self)
        trees = [e.tree_ for e in self.estimators_ if e.tree_.node_count > 1]
        if not trees:
            return np.zeros(self.n_features_in_, dtype=np.float64)
        all_imp = tree_importances(trees, self.n_features_in_, _resolve_threads(self.n_jobs))
        mean_imp = np.mean(all_imp, axis=0, dtype=np.float64)
        total = float(np.sum(mean_imp))
        return mean_imp / total if total != 0.0 else mean_imp

    @property
    def estimators_samples_(self):
        """In-bag sample indices drawn for each base estimator."""
        check_is_fitted(self)
        if self._n_samples_bootstrap is None:
            return [np.arange(self._n_samples, dtype=np.int32) for _ in self.estimators_]
        return [self._bootstrap_indices(est).copy() for est in self.estimators_]


class _ForestClassifier(_BaseForest):
    """Label encoding, class weights, the dense Gini engines and class probabilities."""

    _oob_attributes = ("oob_score_", "oob_decision_function_")
    _warm_start_target_error = "warm_start requires the same outputs and classes."

    def _same_targets(self, previous):
        return all(
            np.array_equal(a, b)
            for a, b in zip(
                self.classes_ if self.n_outputs_ > 1 else [self.classes_],
                previous.classes_ if previous.n_outputs_ > 1 else [previous.classes_],
                strict=True,
            )
        )

    def _needs_general_builder(self, sparse_X, single_tree):
        # Detached trees use the general builder's direct splitter seed.
        return self.criterion != "gini" or sparse_X or (single_tree and _cpu_native is not None)

    def _native_targets(self, codes):
        return (
            np.ascontiguousarray(codes.reshape(self._n_samples, -1), dtype=np.int32),
            np.asarray(self.n_classes_, dtype=np.int32).reshape(-1),
            _CRITERIA[self.criterion],
        )

    def _new_member(self):
        return _ForestExtraTree() if self._random_splitter else _ForestEstimator()

    def _member_targets(self):
        """Members predict encoded classes. Only the forest owns the original labels."""
        if self.n_outputs_ == 1:
            classes, counts = np.arange(self.n_classes_, dtype=np.float64), self.n_classes_
        else:
            classes = [np.arange(k, dtype=np.float64) for k in self.n_classes_]
            counts = np.array(self.n_classes_, dtype=np.intp)
        return {"class_weight": None, "classes_": classes, "n_classes_": counts}

    def _tree_n_classes(self):
        return self.n_classes_

    def _fused_dense_queries(self):
        return self.n_outputs_ == 1

    @property
    def _class_payload(self):
        """The present labels as bytes for native code to copy and their dtype, or ``None`` if it cannot."""
        classes = self.classes_  # read once: another thread may assign it
        if (
            type(classes) is not np.ndarray  # several outputs, or another container assigned by the user
            or classes.ndim != 1
            or classes.dtype.kind not in "biufSU"
            or len(classes) != self.n_classes_
        ):
            return None
        return classes.tobytes(), classes.dtype

    def _native_request(self, mode):
        """Native query mode and label payload (see ``_class_payload``) for a public query mode."""
        native_mode = _PROBA if (mode == _LABELS and self.n_outputs_ > 1) else mode
        payload = self._class_payload if native_mode == _LABELS else None
        return native_mode, payload

    def _try_metal_query(self, X, mode, operation):
        """Run the query on Metal when the fitted policy selects it."""
        forest_device = getattr(self, "_forest_device", "cpu")
        if forest_device == "gpu" and not self._missing_splits:
            return True, self._query_metal(X, mode, operation)
        if (
            forest_device == "auto"
            and not getattr(self, "_missing_splits", False)
            and type(X) is np.ndarray
            and X.ndim == 2
            and _metal_query_eligible(getattr(self, "_total_nodes", 0), X.shape[0], mode)
            and not self._cpu_queries_faster(X.shape[0])
        ):
            metal = _metal_module(False)
            if metal is not None:
                if metal.ready():
                    result = self._query_metal(X, mode, operation)
                    if result is not None:
                        return True, result
                else:
                    metal.prepare()
        return False, None

    def _prepare_targets(self, X, y, sample_weight, *, single_tree):
        """Encode labels and combine class weights with per-row weights."""
        self.n_outputs_ = y.shape[1] if y.ndim == 2 else 1
        weights = _row_weights(X, sample_weight)
        # Standalone trees balance by label frequency even on sklearn 1.9.
        balance_weights = None if single_tree else weights
        balanced_subsample = self.bootstrap and self.class_weight == "balanced_subsample"
        expanded_cw = None

        if self.n_outputs_ > 1:
            codes, expanded_cw = _validate_multi_output_targets(self, y, balance_weights)
            codes = np.ascontiguousarray(codes, dtype=np.int32)
            self.classes_ = list(self.classes_)
            self.n_classes_ = [len(c) for c in self.classes_]
        else:
            self.classes_, codes = encode_labels(y, dtype=np.int32, native=native_encode_labels)
            self.n_classes_ = len(self.classes_)
            if isinstance(self.class_weight, list):
                expanded_cw = compute_sample_weight(self.class_weight, y)
            elif isinstance(self.class_weight, dict):
                expanded_cw = encoded_class_weight(self.class_weight, self.classes_, codes)[codes]
            elif self.class_weight is not None:
                if self.warm_start:
                    warn(
                        'class_weight presets "balanced" or "balanced_subsample" are '
                        "not recommended for warm_start if the fitted data differs from "
                        "the full dataset.",
                        UserWarning,
                        stacklevel=3,
                    )
                if not balanced_subsample:
                    # Forests before scikit-learn 1.9 balance by row counts alone.
                    expanded_cw = encoded_class_weight(
                        "balanced", self.classes_, codes,
                        balance_weights if _WEIGHTED_BOOTSTRAP else None,
                    )[codes]

        if expanded_cw is not None:
            combined_sw = expanded_cw if weights is None else weights * expanded_cw
            combined_sw = check_sample_weight(combined_sw, X, dtype=np.float64)
        else:
            combined_sw = weights

        return codes, self._resolve_weights(X.shape[0], combined_sw, balanced_subsample)

    def _resolve_builder(
        self, X, weights, *, general, missing_seen, device, n_more, min_leaf, single_tree
    ):
        """Check explicit GPU requests and identify fits requiring the general splitter."""
        n, d = X.shape
        n_classes = self.n_classes_
        # The compact random splitter shares the RF byte representation.
        # Non-byte values are detected by the native pass that builds it.
        if self._random_splitter and (_cpu_native is not None or device == "gpu"):
            specialized = (
                not general
                and not single_tree
                and not _FAITHFUL_ORDER
                and weights.sample_weight is None
                and not weights.balanced_subsample
                and _compact_fit_eligible(
                    n,
                    d,
                    n_classes,
                    min_leaf,
                    self.min_weight_fraction_leaf,
                    self.min_impurity_decrease,
                    weights.n_bootstrap,
                )
            )
            if not specialized and device == "gpu":
                raise UnsupportedInputError(
                    "Metal ExtraTrees training requires dense unweighted single-output "
                    "Gini data with 64–65535 rows, at most 2048 features, 2–12 classes, "
                    "unit minimum leaf size, zero minimum weight and impurity decrease, "
                    "and at most 65535 bootstrap draws."
                )
            if not specialized and not general:
                general = True
                missing_seen = self._check_dense_features(X)

        if device == "gpu":
            # Both native trainers validate every coordinate during conversion.
            # Warm-start no-ops and special weight paths may skip those trainers.
            check_missing = not general and (not n_more or weights.sample_weight is not None)
            if general or (check_missing and np.isnan(X).any()):
                raise UnsupportedInputError(
                    "Metal forest training supports the gini criterion on dense, finite, "
                    "single-output data. Use device='cpu' or 'auto' for entropy, missing "
                    "values, sparse inputs or multi-output targets."
                )
            if not weights.use_integer_counts:
                raise UnsupportedInputError(
                    "Metal forest training requires integer bootstrap weights or uniform positive weights."
                )
            if n_classes > 16:
                raise UnsupportedInputError("Metal forest training supports up to 16 classes.")
        if general and _cpu_native is None:
            raise UnsupportedInputError(
                "Entropy, missing values, sparse inputs and multi-output targets need the "
                "native forest extension _forest_cpu_native. Rebuild mlx-learn."
            )
        if weights.needs_rounding and not general and _cpu_native is not None:
            missing_seen = self._check_dense_features(X)
            if device == "gpu":
                _metal_module(True)
            general = True

        return general, missing_seen

    def _select_metal(self, device, batch, X):
        """Choose a ready Metal pipeline without waiting on automatic warmup."""
        if device == "gpu":
            return _metal_module(True), "selected"
        if (
            device != "auto"
            or not batch.weights.use_integer_counts
            or (self._random_splitter and _cpu_native is None)
        ):
            return None, "selected"
        if not _metal_fit_eligible(self, batch, X):
            return None, "selected"
        metal = _metal_module(False)
        if metal is None:
            return None, "selected"
        if metal.ready():
            return metal, "warm-crossover"
        return None, "preparing-metal" if metal.prepare() else "device-unavailable"

    def _fit_portable(self, X, codes, batch):
        """Build one tree at a time when the native extension is unavailable."""
        from .._kernels.tree_reference import fit_reference

        if np.isnan(X).any():
            raise UnsupportedInputError(
                "Missing values need the native forest extension "
                "_forest_cpu_native. Rebuild mlx-learn."
            )
        n = len(X)
        sample_weight = batch.weights.sample_weight
        if batch.weights.scaled_f32:
            sample_weight = sample_weight.astype(np.float32)
        draw_weight = self._draw_probabilities()
        results = []
        for seed_val in batch.seeds:
            tree_seed = int(seed_val)
            splitter_seed = (
                tree_seed
                if batch.single_tree
                else int(check_random_state(tree_seed).randint(0, _MAX_INT))
            )
            if self.bootstrap:
                indices = _generate_sample_indices_py(
                    tree_seed, n, batch.weights.n_bootstrap, draw_weight
                )
                w = np.bincount(indices, minlength=n).astype(np.float64)
                if sample_weight is not None and not _WEIGHTED_BOOTSTRAP:
                    w = (sample_weight * w).astype(sample_weight.dtype, copy=False)
                if batch.weights.balanced_subsample:
                    w *= compute_sample_weight("balanced", codes, indices=indices)
                w = w.astype(np.float64, copy=False)
            else:
                w = sample_weight
            total_w = float(n if w is None else np.sum(w))
            min_w_leaf = self.min_weight_fraction_leaf * total_w
            nodes, counts, max_d = fit_reference(
                X,
                codes,
                self.n_classes_,
                batch.max_depth,
                batch.min_split,
                batch.min_leaf,
                splitter_seed,
                self.min_impurity_decrease,
                w,
                min_w_leaf,
                max_features=batch.max_features,
                random_splitter=self._random_splitter,
                legacy_zero_tolerance=_LEGACY_ZERO_TOLERANCE,
            )
            packed = np.array(nodes, dtype=NODE_DTYPE).tobytes()
            raw_counts = np.asarray(counts, dtype=np.float64).tobytes()
            results.append((packed, raw_counts, max_d, True))
        return tuple(zip(*results, strict=True))

    def _fit_dense(self, X, codes, batch, device) -> _FitResult | None:
        """Try the dense engines in order. A declined fit reuses the same seeds."""
        metal, reason = self._select_metal(device, batch, X)
        args = (X, codes, self.n_classes_, *batch.native_args(self))
        flags = (_WEIGHTED_BOOTSTRAP, self._random_splitter, _LEGACY_ZERO_TOLERANCE)
        if metal is not None:
            result = metal.fit_forest(*args, int(device == "auto"), *flags)
            if result is not None:
                solver = "metal-forest-random" if self._random_splitter else "metal-forest-hist"
                return _FitResult(result, "mlx", solver, reason)
            if device == "gpu":
                if self._random_splitter and metal.ready():
                    raise UnsupportedInputError(
                        "Metal ExtraTrees training requires integer feature values "
                        "in [0, 255] and a supported forest size. Use device='auto' "
                        "to allow CPU training."
                    )
                raise DeviceError(f"Metal GPU execution is unavailable for {type(self).__name__}.")
            reason = "below-crossover"

        if _cpu_native is None:
            return _FitResult(self._fit_portable(X, codes, batch), "cpu", "numpy", reason)
        result = _cpu_native.fit_forest(*args, _FAITHFUL_ORDER, *flags, batch.weight_sum_buffer)
        if result is None:
            # ExtraTrees can decline non-byte features. Only the general
            # random splitter can continue training from these seeds.
            return None
        if self._random_splitter:
            solver = "random-byte-native"
        else:
            solver = "quantile-native" if batch.weights.use_integer_counts else "exact-native"
        if device == "auto" and reason == "selected":
            reason = "below-crossover"
        return _FitResult(result, "cpu", solver, reason)

    def _cpu_queries_faster(self, rows):
        """Whether long paths make the CPU faster than Metal for so many dense rows.

        On an M4 Max the CPU took 0.4-0.7 of Metal's time for 4,096 rows and
        1.5-2.9 for 40,000. The two tie later in deeper trees, because Metal
        waits for the longest path of each group of rows.
        """
        cache = self._plan_cache
        limit = cache.metal_rows
        if limit is None:
            limit = 0
            deepest = max(t.max_depth for t in cache.trees)
            if deepest >= _METAL_MAX_PATH_DEPTH and _cpu_native is not None:
                stats = _cpu_native.forest_path_stats(
                    [t._packed for t in cache.trees], _resolve_threads(self.n_jobs)
                )
                if stats["path_depth"] >= _METAL_MAX_PATH_DEPTH:
                    limit = 8_000 + 32 * deepest
            cache.metal_rows = limit
        return rows < limit

    def _ensure_metal_plan(self, payload):
        cache = self._plan_cache
        labels, plan = cache.metal or (None, None)  # a plan holds the labels
        if plan is None or labels != payload:
            metal = _metal_module(True)
            n_threads = _resolve_threads(self.n_jobs)
            packed, values, width, f64_flags = _query_buffers(cache.trees, self.n_outputs_)
            plan = metal.prepare_query(
                packed,
                values,
                payload and payload[0],
                self.n_features_in_,
                width,
                f64_flags is not None,
                f64_flags,
                n_threads,
            )
            if plan is None:
                raise DeviceError(f"Metal GPU execution is unavailable for {type(self).__name__}.")
            cache.metal = payload, plan
        return plan

    def _compute_oob(self, X, codes, n_threads):
        n = X.shape[0]
        n_outputs = self.n_outputs_
        if n_outputs == 1:
            width = self.n_classes_
        else:
            y_type = type_of_target(codes)
            if y_type == "unknown" or y_type == "multiclass-multioutput":
                raise ValueError(
                    "The type of target cannot be used to compute OOB "
                    f"estimates. Got {y_type} while only the following are "
                    "supported: continuous, continuous-multioutput, binary, "
                    "multiclass, multilabel-indicator."
                )
            width = self.n_classes_[0]
            if any(k != width for k in self.n_classes_):
                raise ValueError(
                    "Out-of-bag estimates for multi-output targets need the same number "
                    "of classes in every output."
                )

        oob = self._oob_averages(X, width, n_threads)
        # sklearn's layout: (n_samples, n_classes of the first output, n_outputs).
        oob = oob[:, 0] if n_outputs == 1 else np.ascontiguousarray(oob.transpose(0, 2, 1))
        self.oob_decision_function_ = oob

        scoring_fn = self.oob_score if callable(self.oob_score) else accuracy_score
        y_true = codes.reshape(n, -1).astype(np.float64)
        self.oob_score_ = scoring_fn(y_true, np.argmax(oob, axis=1))

    def _query_metal(self, X, mode: int, operation: str):
        if not (
            type(X) is np.ndarray
            and X.ndim == 2
            and X.shape[0] > 0
            and X.shape[1] == self.n_features_in_
            and native_floats(X)
            and not hasattr(self, "feature_names_in_")
        ):
            X = validate_data(
                self,
                X,
                reset=False,
                dtype=np.float32,
                order="C",
                accept_sparse=False,
                ensure_all_finite="allow-nan",
            )
            X = np.require(X, dtype=np.float32, requirements=["C", "A"])

        metal, class_payload = _metal_module(True), self._class_payload
        plan = self._ensure_metal_plan(class_payload)
        # The Metal reduction uses pairs of floats. Unless its sums are exact
        # (as with pure leaves), inspect the same probability totals for both
        # public methods so a rounded tie cannot change a label.
        exact = metal.sums_are_exact(plan)
        # The label kernel walks the trees once per 16 classes.
        direct = mode == _LEAVES or (exact and self.n_classes_ <= 16)
        native_mode = mode if direct else _PROBA
        payload = class_payload if native_mode == _LABELS else None
        labels = payload is not None
        raw = metal.predict_forest(plan, X, native_mode, labels, True, X.dtype == np.float64)
        if raw is None:
            X = validate_data(
                self,
                X,
                reset=False,
                dtype=np.float32,
                order="C",
                accept_sparse=False,
                ensure_all_finite="allow-nan",
            )
            if np.isnan(X).any():
                return None  # Missing values use the CPU traversal.
            raw = metal.predict_forest(plan, X, native_mode, labels, False, False)
        # Copy the result so the Metal buffer returns to its pool.
        result = np.array(self._decode(raw, len(X), native_mode, native_mode, payload))
        if native_mode == _PROBA and not exact and self.n_classes_ > 1:
            # Allow for accumulated rounding in the double-single sums.
            # Revisit only close decisions, in tree order and float64.
            tol = 32 * np.finfo(np.float32).eps ** 2 * len(self.estimators_)
            close = _tied_rows(result, tol)
            if close.size:
                result[close] = self._predict_validated(
                    np.ascontiguousarray(X[close], dtype=np.float32), _PROBA
                )
        if mode == _LABELS and native_mode == _PROBA:
            result = self.classes_.take(result.argmax(axis=1), axis=0)
        record_event(
            type(self).__name__, operation, "mlx", shape=X.shape, solver="metal-forest-traversal"
        )
        return result

    def _decode(self, raw, n, mode, native_mode, payload):
        if native_mode == _LEAVES:
            return np.frombuffer(raw, dtype=np.intp).reshape(n, -1)
        if self.n_outputs_ > 1:
            flat = np.frombuffer(raw, dtype=np.float64).reshape(n, -1)
            width = max(self.n_classes_)
            proba = [
                flat[:, k * width : k * width + n_k].copy() for k, n_k in enumerate(self.n_classes_)
            ]
            return proba if mode == _PROBA else _multi_output_labels(self.classes_, proba)
        if native_mode == _PROBA:
            return np.frombuffer(raw, dtype=np.float64).reshape(n, self.n_classes_)
        if payload is not None:
            return np.frombuffer(raw, dtype=payload[1])
        return self.classes_.take(np.frombuffer(raw, dtype=np.intp), axis=0)

    def _decode_mean(self, mean, mode):
        if self.n_outputs_ > 1:
            proba = [mean[:, k, :n_k] for k, n_k in enumerate(self.n_classes_)]
            return proba if mode == _PROBA else _multi_output_labels(self.classes_, proba)
        proba = mean[:, 0, :]
        return proba if mode == _PROBA else self.classes_.take(np.argmax(proba, axis=1), axis=0)

    def predict(self, X):
        """Predict class labels for X by averaging tree class probabilities."""
        return self._query(X, _LABELS, "predict")

    def predict_proba(self, X):
        """Predict averaged class probabilities across all trees in the forest.

        Returns one array per output for multi-output forests.
        """
        return self._query(X, _PROBA, "predict_proba")

    def predict_log_proba(self, X):
        """Predict class log-probabilities for X."""
        proba = self.predict_proba(X)
        if isinstance(proba, list):
            return [np.log(p) for p in proba]
        return np.log(proba)


class RandomForestClassifier(_ForestClassifier, SklearnRandomForestClassifier):
    """Exact CART random forest classifier for Apple Silicon.

    Builds exact scikit-learn-compatible CART trees. Dense, finite,
    single-output Gini forests use a shared finite-checked column-major dataset
    with 1-byte exact/quantile binning, exact coupled convexity upper-bound
    screening with exact bin refinement, and parallel MT19937 bootstrap
    sampling. Large uniform/bootstrap forests can coalesce histogram batches
    onto Metal GPU while preserving exact DFS node order and thresholds.

    The entropy (``"log_loss"``) criterion, missing values, sparse inputs and
    multi-output targets use a multithreaded native port of scikit-learn's
    best splitter, with per-node histograms for features with few distinct
    values. Inference packs all trees into one flat plan for fused
    multithreaded CPU or Metal traversal.

    Import directly from ``mlxlearn.ensemble`` to use this estimator.
    """

    _random_splitter = False


class ExtraTreesClassifier(_ForestClassifier, SklearnExtraTreesClassifier):
    """Extremely randomized trees for classification on Apple Silicon.

    Each node draws a random threshold per sampled nonconstant feature
    and keeps the best valid split. By default every tree uses all samples
    (``bootstrap=False``). Set ``random_state`` to reproduce the draws.

    The multithreaded CPU builder supports Gini, entropy, log loss, dense
    data with missing values, finite sparse inputs and multi-output targets.
    Eligible dense, unweighted Gini forests with integer features in [0, 255]
    can train on Metal. Automatic mode also accelerates large dense prediction
    batches. ``max_leaf_nodes`` and ``monotonic_cst`` are unsupported.
    """

    _random_splitter = True
