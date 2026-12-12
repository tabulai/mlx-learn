"""Random forest and extremely randomized tree classification for Apple Silicon CPU and Metal."""

from __future__ import annotations

import os
from copy import copy
from importlib import import_module
from inspect import signature
from math import ceil, frexp
from numbers import Integral
from warnings import warn

import numpy as np
import sklearn
from scipy.sparse import hstack as sparse_hstack
from sklearn.ensemble import ExtraTreesClassifier as SklearnExtraTreesClassifier
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForestClassifier
from sklearn.exceptions import DataConversionWarning
from sklearn.metrics import accuracy_score
from sklearn.tree import ExtraTreeClassifier as SklearnExtraTreeClassifier
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import (
    assert_all_finite,
    check_is_fitted,
    check_random_state,
    validate_data,
)

from .._common.base import BackendMixin
from .._common.config import get_config
from .._common.diagnostics import record_event
from .._common.rng import resolve_seed
from .._common.validation import check_sample_weight, is_sparse
from ..exceptions import DeviceError, UnsupportedInputError, UnsupportedParameterError
from ..tree._classification import DecisionTreeClassifier
from ..tree._structure import NODE_DTYPE, Tree, native_encode_labels

sklearn_version = sklearn.__version__
_MAX_INT = int(np.iinfo(np.int32).max)
_CRITERIA = {"gini": 0, "entropy": 1, "log_loss": 1}
_SKLEARN = tuple(int(p) for p in sklearn_version.split(".")[:2])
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


def _load_cpu_native():
    # ``from .._kernels import name`` reports a missing extension as a plain
    # ImportError, so import the module path to see ModuleNotFoundError.
    path = "mlxlearn._kernels._forest_cpu_native"
    try:
        return import_module(path)
    except ModuleNotFoundError as exc:
        if exc.name != path:
            raise
        return None


_cpu_native = _load_cpu_native()


def _metal_module(required: bool):
    path = "mlxlearn._kernels._forest_metal"
    try:
        return import_module(path)
    except ModuleNotFoundError as exc:
        if exc.name != path:
            raise
        if required:
            raise DeviceError(
                "The Metal forest extension _forest_metal is unavailable. Rebuild mlx-learn."
            ) from exc
        return None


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
            stacklevel=3,
        )
    return n_boot


def _compute_balanced_class_weight(classes, y, sample_weight):
    # scikit-learn < 1.9 forests balance classes by row counts, ignoring sample_weight.
    if not _WEIGHTED_BOOTSTRAP:
        return compute_class_weight("balanced", classes=classes, y=y)
    return compute_class_weight("balanced", classes=classes, y=y, sample_weight=sample_weight)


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
    """Bootstrap rows; ``sample_weight`` is the draw weight (None before sklearn 1.9)."""
    rng = check_random_state(int(seed))
    if sample_weight is None:
        return rng.randint(0, n_samples, n_boot).astype(np.int32)
    p = sample_weight / np.sum(sample_weight)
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
        # The general builder includes an extra column for fractional weights.
        # Summing class totals here would round differently from summing samples
        # in the splitter, affecting probabilities, pruning and importances.
        width = self.n_outputs * self.max_n_classes
        if self._is_f64 and len(raw_counts) == self.node_count * (width + 1) * 8:
            rows = np.frombuffer(raw_counts, dtype=np.float64).reshape(-1, width + 1)
            self._weighted_cache = rows[:, -1].copy()
            self._value_cache = (rows[:, :-1] / rows[:, -1:]).reshape(
                self.node_count, self.n_outputs, self.max_n_classes
            )
            # Query compilers must use these values, not renormalize counts.
            self._raw_counts = None

    def _materialize(self):
        if self._value_cache is None:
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
        self._weighted_cache = arr
        self._raw_counts = None

    @property
    def value(self):
        self._materialize()
        return self._value_cache

    @value.setter
    def value(self, arr):
        self._value_cache = arr
        self._raw_counts = None

    @property
    def missing_go_to_left(self):
        """Direction of missing values at each split, as in sklearn's ``Tree``."""
        if self._missing_left is not None:
            return np.frombuffer(self._missing_left, dtype=np.uint8)
        # Training saw no missing values: they follow the child with more samples.
        left, right, samples = self.children_left, self.children_right, self.n_node_samples
        direction = np.zeros(self.node_count, dtype=np.uint8)
        branch = left != -1
        direction[branch] = samples[left[branch]] > samples[right[branch]]
        return direction

    def _compact_nodes(self, keep):
        if self._missing_left is not None:
            self._missing_left = self.missing_go_to_left[keep].tobytes()

    def apply(self, X):
        """NumPy traversal that sends missing values the way sklearn does."""
        if is_sparse(X):
            X = X.toarray()
        nodes = self.nodes
        missing_left = self.missing_go_to_left.astype(bool)
        current = np.zeros(len(X), dtype=np.intp)
        rows = np.arange(len(X))
        while rows.size:
            rows = rows[nodes["left"][current[rows]] != -1]
            node = current[rows]
            branch = nodes[node]
            values = X[rows, branch["feature"]]
            go_left = np.where(np.isnan(values), missing_left[node], values <= branch["threshold"])
            current[rows] = np.where(go_left, branch["left"], branch["right"])
        return current

    def predict(self, X):
        value = self.value[self.apply(X)]
        return value[:, 0, :] if self.n_outputs == 1 else value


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
        ensure_all_finite=True if sparse else "allow-nan",
    )
    if sparse:
        return _canonical_sparse(X.tocsr())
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


# Native plan layouts: breadth-first, preorder, or chosen from the trees' depth.
_LAYOUT_PREORDER = 1
_LAYOUT_AUTO = 2


def _query_plan(trees, n_features, n_outputs, n_threads, sparse=False):
    """Compile a native CPU query plan for the given ``_ForestTree`` objects.

    Sparse CSR queries use a preorder plan, whose left children follow their
    parents in memory. Dense queries use a breadth-first plan, or the preorder
    plan when training samples' paths are long and mostly go left.
    """
    layout = _LAYOUT_PREORDER if sparse else _LAYOUT_AUTO
    packed_list = [t._packed for t in trees]
    missing = [t._missing_left for t in trees]
    missing = missing if any(m is not None for m in missing) else None
    if n_outputs == 1 and all(getattr(t, "_raw_counts", None) is not None for t in trees):
        n_classes = int(trees[0].max_n_classes)
        counts_list = [t._raw_counts for t in trees]
        f64_flags = [bool(t._is_f64) for t in trees]
        return _cpu_native.prepare_query(
            packed_list, counts_list, n_features, n_classes, True, f64_flags, n_threads, missing,
            layout,
        )
    width = _plan_width(trees[0], n_outputs)
    values_list = [_plan_values(t, width) for t in trees]
    return _cpu_native.prepare_query(
        packed_list, values_list, n_features, width, False, None, n_threads, missing, layout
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


class _ForestEstimator(DecisionTreeClassifier):
    """Lightweight DecisionTreeClassifier member that computes ``_node_labels`` lazily.

    Queries the specialized single-tree kernels cannot serve (missing values,
    sparse rows, multi-output trees and splits learned on missing values) use
    the forest's native traversal for this one tree.
    """

    @property
    def _node_labels(self):
        cached = self.__dict__.get("_cached_node_labels")
        if cached is None:
            classes = self.classes_
            node_labels = classes[np.argmax(self.tree_.value[:, 0, :], axis=1)]
            cached = node_labels.tobytes() if classes.dtype.kind in "biufSU" else node_labels
            self.__dict__["_cached_node_labels"] = cached
        return cached

    @_node_labels.setter
    def _node_labels(self, value):
        self.__dict__["_cached_node_labels"] = value

    def __getstate__(self):
        state = dict(super().__getstate__())
        state.pop("_member_plan", None)
        state.pop("_member_sparse_plan", None)
        return state

    def _general_leaves(self, X):
        X = _validate_query(self, X)
        if _cpu_native is None:
            return self.tree_.apply(X)
        sparse = is_sparse(X)
        key = "_member_sparse_plan" if sparse else "_member_plan"
        plan = self.__dict__.get(key)
        if plan is None:
            plan = _query_plan([self.tree_], self.n_features_in_, self.n_outputs_, 1, sparse)
            self.__dict__[key] = plan
        if sparse:
            raw = _cpu_native.predict_forest_csr(plan, *_sparse_arrays(X), X.shape[0], 2, None, 1)
        else:
            raw = _cpu_native.predict_forest(plan, X, 2, None, False, False, 1)
        return np.frombuffer(raw, dtype=np.intp)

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
        if not labels:
            return leaves
        node_labels = self._node_labels
        if isinstance(node_labels, bytes):
            return np.frombuffer(node_labels, dtype=self.classes_.dtype)[leaves]
        return node_labels[leaves]

    def predict_proba(self, X, check_input=True):
        """Return the weighted class fractions in each query row's leaf."""
        if self.n_outputs_ == 1:
            return super().predict_proba(X, check_input)
        value = self.tree_.value[self._traverse(X, check_input, "predict_proba")]
        return [value[:, k, :n] for k, n in enumerate(self.n_classes_)]

    def predict(self, X, check_input=True):
        """Return the most frequent class in the leaf reached by each row."""
        if self.n_outputs_ == 1:
            return super().predict(X, check_input)
        return _multi_output_labels(self.classes_, self.predict_proba(X, check_input))


class _ForestExtraTree(_ForestEstimator, SklearnExtraTreeClassifier):
    """ExtraTreeClassifier member with the same packed storage and traversal."""

    _mlxlearn_supports_multi_output = True

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = tags.input_tags.allow_nan = True
        return tags

    def fit(self, X, y, sample_weight=None, check_input=True):
        """Refit a detached member, including clones used to compute pruning paths."""
        self._validate_params()
        params = self.get_params(deep=False)
        if params.pop("splitter") != "random":
            raise UnsupportedParameterError(
                "ExtraTreesClassifier members require splitter='random'.",
                parameter="splitter", value=self.splitter,
            )
        forest = ExtraTreesClassifier(n_estimators=1, **params)
        forest.estimators_ = []
        # A standalone tree draws its splitter seed directly from random_state.
        # A forest draws tree seeds first, then each tree draws its splitter seed.
        forest._fit(X, y, sample_weight, previous=None, single_tree=True)
        member = forest.estimators_[0]
        member.classes_ = forest.classes_
        member.random_state = self.random_state
        member.class_weight = self.class_weight
        if hasattr(forest, "feature_names_in_"):
            member.feature_names_in_ = forest.feature_names_in_
        self.__dict__ = member.__dict__
        return self


def _multi_output_labels(classes, proba):
    out = np.empty((proba[0].shape[0], len(classes)), dtype=classes[0].dtype)
    for k, (cls, p) in enumerate(zip(classes, proba, strict=True)):
        out[:, k] = cls.take(np.argmax(p, axis=1), axis=0)
    return out


def _wrap_tree(
    packed: bytes,
    raw_counts: bytes,
    depth: int,
    is_f64: bool,
    n_features: int,
    classes,
    feature_limit: int,
    tree_seed: int,
    forest: _ForestClassifier,
    backend: str,
    device: str,
    missing_left: bytes | None = None,
) -> DecisionTreeClassifier:
    """Wrap a native packed tree as a lightweight fitted DecisionTreeClassifier."""
    multi = isinstance(classes, list)
    n_classes = [len(c) for c in classes] if multi else len(classes)
    tree = _ForestTree(packed, raw_counts, is_f64, int(depth), n_features, n_classes, missing_left)
    if forest.ccp_alpha > 0:
        tree.prune(forest.ccp_alpha)

    member = _ForestExtraTree if forest._random_splitter else _ForestEstimator
    est = member.__new__(member)
    est.criterion = forest.criterion
    est.splitter = forest.estimator_.splitter
    est.max_depth = forest.max_depth
    est.min_samples_split = forest.min_samples_split
    est.min_samples_leaf = forest.min_samples_leaf
    est.min_weight_fraction_leaf = forest.min_weight_fraction_leaf
    est.max_features = forest.max_features
    est.random_state = int(tree_seed)
    est.max_leaf_nodes = forest.max_leaf_nodes
    est.min_impurity_decrease = forest.min_impurity_decrease
    est.class_weight = None
    est.ccp_alpha = forest.ccp_alpha
    est.monotonic_cst = forest.monotonic_cst

    est.tree_ = tree
    est.classes_ = classes
    est.n_classes_ = np.array(n_classes, dtype=np.intp) if multi else n_classes
    est.n_features_in_ = n_features
    est.n_outputs_ = len(classes) if multi else 1
    # sklearn exposes the requested integer even if it exceeds n_features.
    est.max_features_ = (
        int(forest.max_features) if isinstance(forest.max_features, Integral) else feature_limit
    )
    est._tree_device = device
    est._execution_backend_ = backend
    return est


def _metal_fit_eligible(
    n: int,
    n_trees: int,
    feature_limit: int,
    n_classes: int,
    *,
    n_features: int | None = None,
    min_leaf: int = 1,
    min_weight_fraction_leaf: float = 0.0,
    min_impurity_decrease: float = 0.0,
    n_samples_bootstrap: int = 0,
) -> bool:
    """Measured automatic Metal crossover for exact hybrid GPU+CPU forest training.

    Uses multi-wave work-budgeted persistent Metal GPU execution overlapped
    with NEON multi-core CPU tree building and unified-memory DFS handoff on
    exact uint8-domain datasets (the native Metal precheck rejects continuous
    float32 inputs in ~50 ns with zero GPU launch overhead).
    """
    return (
        8000 <= n <= 65535
        and n_trees >= 16
        and feature_limit >= 1
        and 2 <= n_classes <= 12
        and min_leaf == 1
        and min_weight_fraction_leaf == 0.0
        and min_impurity_decrease == 0.0
        and (n_features is None or n_features <= 2048)
        and n_samples_bootstrap <= 65535
    )


def _metal_query_eligible(total_nodes: int, n_query: int, mode: int) -> bool:
    """Measured automatic Metal crossover for deep-forest batch inference."""
    return mode != 2 and total_nodes >= 250_000 and n_query >= 4096 and total_nodes * n_query >= 4_000_000_000


# Forests whose training paths average at least this many splits, and that the
# CPU walks with a preorder plan, answered 10,000 dense query rows 1.2-3.5x
# faster on the CPU than on Metal (M4 Max, depth 46-145). The two tied near
# depth 37, and Metal won below 30 (benchmarks/random_forest_layout.py --metal).
_METAL_MAX_PATH_DEPTH = 40.0


class _QueryPlanCache:
    """Mutable holder for lazily compiled native query plans."""

    __slots__ = ("cpu", "cpu_sparse", "metal", "cpu_faster")

    def __init__(self):
        self.clear()

    def clear(self):
        self.cpu = None
        self.cpu_sparse = None
        self.metal = None
        self.cpu_faster = None

    def __reduce__(self):
        return (_QueryPlanCache, ())


class _ForestClassifier(BackendMixin):
    """Shared forest training, fitted state and native query dispatch."""

    _random_splitter: bool
    _mlxlearn_supports_multi_output = True

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # Sparse CSR/CSC inputs train and predict natively; missing values are
        # supported for every criterion, as in sklearn's forests.
        tags.input_tags.sparse = True
        return tags

    def __sklearn_is_fitted__(self):
        return bool(getattr(self, "estimators_", None))

    def _check_warm_start(self, previous):
        """Existing trees and their reconstructed draws must keep their meaning."""
        if self.n_features_in_ != previous.n_features_in_ or not np.array_equal(
            getattr(self, "feature_names_in_", None), getattr(previous, "feature_names_in_", None)
        ):
            raise ValueError("warm_start requires the same features in the same order.")
        if self.n_outputs_ != previous.n_outputs_ or not all(
            np.array_equal(a, b)
            for a, b in zip(
                self.classes_ if self.n_outputs_ > 1 else [self.classes_],
                previous.classes_ if previous.n_outputs_ > 1 else [previous.classes_],
                strict=True,
            )
        ):
            raise ValueError("warm_start requires the same outputs and classes.")
        if (
            self._n_samples != previous._n_samples
            or self._n_samples_bootstrap != previous._n_samples_bootstrap
            or (self.bootstrap and not np.array_equal(self._draw_weight(), previous._draw_weight()))
        ):
            raise ValueError("warm_start requires the same sample count and bootstrap draws.")

    def _fit_portable(
        self,
        X,
        codes,
        classes,
        tree_seeds,
        depth,
        min_split,
        min_leaf,
        feature_limit,
        sample_weight,
        n_samples_bootstrap,
        balanced_subsample,
        single_tree,
    ):
        from .._kernels.tree_reference import fit_reference

        n = len(X)
        n_classes = len(classes)
        draw_weight = sample_weight if _WEIGHTED_BOOTSTRAP else None
        results = []
        for seed_val in tree_seeds:
            tree_seed = int(seed_val)
            splitter_seed = (
                tree_seed if single_tree else int(check_random_state(tree_seed).randint(0, _MAX_INT))
            )
            if self.bootstrap:
                indices = _generate_sample_indices_py(
                    tree_seed, n, n_samples_bootstrap, draw_weight
                )
                w = np.bincount(indices, minlength=n).astype(np.float64)
                if sample_weight is not None and not _WEIGHTED_BOOTSTRAP:
                    w = (sample_weight * w).astype(sample_weight.dtype, copy=False)
                if balanced_subsample:
                    w *= compute_sample_weight("balanced", codes, indices=indices)
                w = w.astype(np.float64, copy=False)
            else:
                w = sample_weight
            total_w = float(n if w is None else np.sum(w))
            min_w_leaf = self.min_weight_fraction_leaf * total_w
            nodes, counts, max_d = fit_reference(
                X,
                codes,
                n_classes,
                depth,
                min_split,
                min_leaf,
                splitter_seed,
                self.min_impurity_decrease,
                w,
                min_w_leaf,
                max_features=feature_limit,
                random_splitter=self._random_splitter,
            )
            packed = np.array(nodes, dtype=NODE_DTYPE).tobytes()
            raw_counts = np.asarray(counts, dtype=np.float64).tobytes()
            results.append((packed, raw_counts, max_d, True))
        return results

    def _fit_general(
        self,
        X,
        codes,
        n_classes,
        tree_seeds,
        depth,
        min_split,
        min_leaf,
        feature_limit,
        sample_weight,
        n_samples_bootstrap,
        balanced_subsample,
        n_threads,
        scaled_f32,
        single_tree,
    ):
        """Train with the native best or random splitter."""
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
            np.ascontiguousarray(codes.reshape(n, -1), dtype=np.int32),
            np.asarray(n_classes, dtype=np.int32),
            _CRITERIA[self.criterion],
            len(tree_seeds),
            depth,
            min(min_split, n + 1),
            min(min_leaf, n + 1),
            feature_limit,
            float(self.min_weight_fraction_leaf),
            float(self.min_impurity_decrease),
            bool(self.bootstrap),
            int(n_samples_bootstrap),
            tree_seeds,
            sample_weight,
            bool(balanced_subsample),
            n_threads,
            _LEGACY_SPLITTER,
            _FAITHFUL_ORDER,
            _WEIGHTED_BOOTSTRAP,
            scaled_f32,
            self._random_splitter,
            _SKLEARN < (1, 8),
            single_tree,
        )
        return packed, counts, depths, [True] * len(packed), missing

    def fit(self, X, y, sample_weight=None):
        """Build a forest of classification trees.

        ``X`` may be dense (missing values encoded as NaN are supported) or a
        SciPy sparse matrix, and ``y`` may hold several outputs.
        """
        # Validation and OOB scoring can both fail. Publish the new fitted state
        # only once all trees, metadata and diagnostics are ready.
        previous = self if self.warm_start and self.__sklearn_is_fitted__() else None
        candidate = copy(self)
        candidate.estimators_ = list(previous.estimators_) if previous is not None else []
        candidate.__dict__.pop("oob_score_", None)
        candidate.__dict__.pop("oob_decision_function_", None)
        candidate._fit(X, y, sample_weight, previous)
        self.__dict__ = candidate.__dict__
        return self

    def _fit(self, X, y, sample_weight, previous, *, single_tree=False):
        self._validate_params()
        device = get_config().device

        for name in ("max_leaf_nodes", "monotonic_cst"):
            value = getattr(self, name)
            if value is not None:
                raise UnsupportedParameterError(
                    f"{type(self).__name__} supports {name}=None, got {value!r}.",
                    parameter=name,
                    value=value,
                )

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
        # The specialized CPU and Metal builders search for the best threshold.
        # Random thresholds use the general engine, or the dense NumPy reference
        # on installations without the optional CPU extension.
        if self._random_splitter and device == "gpu":
            raise UnsupportedInputError(
                "ExtraTreesClassifier trains on the CPU. Use device='auto' to enable "
                "Metal prediction for eligible dense queries."
            )
        general = self.criterion != "gini" or sparse_X or (
            self._random_splitter and _cpu_native is not None
        )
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
                warn(
                    "A column-vector y was passed when a 1d array was expected. Please change "
                    "the shape of y to (n_samples,), for example using ravel().",
                    DataConversionWarning,
                    stacklevel=2,
                )
                y = y[:, 0]
            if y.ndim == 2:
                general = True
                native_checks_X = False
            name = type(self).__name__
            if sparse_X:
                X = _canonical_sparse(X.tocsc())
                assert_all_finite(X.data, input_name="X", estimator_name=name)
            else:
                X = np.require(X, requirements=["A", "C"])
                if general:
                    assert_all_finite(X, allow_nan=True, input_name="X", estimator_name=name)
                    missing_seen = bool(np.isnan(X).any())

        multi_output = y.ndim == 2
        n, d = X.shape
        feature_limit = _resolve_max_features(self.max_features, d)
        # An explicit 1.0 selects weighted sampling in sklearn 1.9, unlike None.
        # Preserve float32 until the draw count and probabilities are computed.
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight)
        weight_dtype = (
            np.float32 if sample_weight is not None and sample_weight.dtype == np.float32
            else np.float64
        )
        weights = check_sample_weight(sample_weight, X, dtype=weight_dtype)
        balanced_subsample = False
        expanded_cw = None

        if multi_output:
            self.n_outputs_ = y.shape[1]
            codes, expanded_cw = _validate_multi_output_targets(self, y, weights)
            codes = np.ascontiguousarray(codes, dtype=np.int32)
            classes = list(self.classes_)
            n_classes_list = [len(c) for c in classes]
            balanced_subsample = self.class_weight == "balanced_subsample" and self.bootstrap
        else:
            discrete = y.dtype.kind in "biuU"
            if not discrete:
                check_classification_targets(y)

            encoded = None
            if (
                native_encode_labels is not None
                and type(y) is np.ndarray
                and y.ndim == 1
                and y.dtype.kind in "biu"
                and y.dtype.isnative
                and y.flags.c_contiguous
                and y.flags.aligned
            ):
                encoded = native_encode_labels(y)
            if encoded is not None:
                raw_classes, raw_codes, _ = encoded
                classes = np.frombuffer(raw_classes, dtype=y.dtype).copy()
                codes = np.frombuffer(raw_codes, dtype=np.int32)
            else:
                classes, codes = np.unique(y, return_inverse=True)
                codes = np.asarray(codes, dtype=np.int32).ravel()
            if discrete and classes.size * 2 > y.size:
                check_classification_targets(y)
            n_classes_list = [len(classes)]

            if self.class_weight is not None:
                if isinstance(self.class_weight, (dict, list)):
                    expanded_cw = compute_sample_weight(self.class_weight, y)
                else:
                    if self.warm_start:
                        warn(
                            'class_weight presets "balanced" or "balanced_subsample" are '
                            "not recommended for warm_start if the fitted data differs from "
                            "the full dataset.",
                            UserWarning,
                            stacklevel=2,
                        )
                    if self.class_weight == "balanced_subsample" and self.bootstrap:
                        balanced_subsample = True
                    else:
                        cw_vec = _compute_balanced_class_weight(classes, y, weights)
                        expanded_cw = cw_vec[codes]

        n_classes = n_classes_list[0] if not multi_output else n_classes_list

        if expanded_cw is not None:
            combined_sw = expanded_cw if weights is None else weights * expanded_cw
            combined_sw = check_sample_weight(combined_sw, X, dtype=np.float64)
        else:
            combined_sw = weights

        if combined_sw is not None:
            if not (0.0 < float(np.sum(combined_sw)) < np.inf):
                raise ValueError("sample_weight must have a finite, nonzero total weight.")

        n_samples_bootstrap = (
            _resolve_n_samples_bootstrap(n, self.max_samples, combined_sw)
            if self.bootstrap
            else 0
        )

        # Older versions multiplied the counts and per-tree class weights
        # into a copy of the input array, rounding after each operation.
        scaled_f32 = (
            self.bootstrap and not _WEIGHTED_BOOTSTRAP and combined_sw is not None
            and combined_sw.dtype == np.float32
        )
        if combined_sw is not None:
            if self.bootstrap and _WEIGHTED_BOOTSTRAP and combined_sw.dtype == np.float32:
                combined_sw = combined_sw / combined_sw.sum()
            # Native training, OOB and estimators_samples_ share this owned copy.
            combined_sw = np.array(combined_sw, dtype=np.float64, order="C", copy=True)
        n_existing = len(self.estimators_)
        n_more = self.n_estimators - n_existing
        if n_more < 0:
            raise ValueError(
                f"n_estimators={self.n_estimators} must be larger or equal to "
                f"len(estimators_)={n_existing} when warm_start==True"
            )

        # Check explicit GPU capabilities up front.
        sw_uniform = (
            combined_sw is None
            or (combined_sw[0] > 0.0 and bool(np.all(combined_sw == combined_sw[0])))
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
        if device == "gpu":
            if general or (native_checks_X and np.isnan(X).any()):
                raise UnsupportedInputError(
                    "Metal forest training supports the gini criterion on dense, finite, "
                    "single-output data. Use device='cpu' or 'auto' for entropy, missing "
                    "values, sparse inputs or multi-output targets."
                )
            if not integer_weight_path:
                raise UnsupportedInputError(
                    "Metal forest training requires integer bootstrap weights or uniform positive weights."
                )
            if n_classes > 16:
                raise UnsupportedInputError(
                    "Metal forest training supports up to 16 classes."
                )
        if general and _cpu_native is None:
            raise UnsupportedInputError(
                "Entropy, missing values, sparse inputs and multi-output targets need the "
                "native forest extension _forest_cpu_native. Rebuild mlx-learn."
            )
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
        if needs_rounding and not general and _cpu_native is not None:
            assert_all_finite(X, allow_nan=True, input_name="X", estimator_name=type(self).__name__)
            missing_seen = bool(np.isnan(X).any())
            if device == "gpu":
                _metal_module(True)
            general = True
            native_checks_X = False

        self._n_samples = n
        self._n_samples_bootstrap = n_samples_bootstrap if self.bootstrap else None
        self._sample_weight = combined_sw
        self.estimator_ = _ForestExtraTree() if self._random_splitter else DecisionTreeClassifier()
        self.classes_ = classes
        self.n_classes_ = n_classes
        if not multi_output:
            self.n_outputs_ = 1
        if previous is not None:
            self._check_warm_start(previous)
        self._class_payload = (
            classes.tobytes() if not multi_output and classes.dtype.kind in "biufSU" else None
        )

        min_leaf = _sample_limit(self.min_samples_leaf, n)
        min_split = max(2, _sample_limit(self.min_samples_split, n), 2 * min_leaf)
        depth = n if self.max_depth is None else min(self.max_depth, n)
        n_threads = _resolve_threads(self.n_jobs)

        seed_source = resolve_seed(None) if self.random_state is None else self.random_state
        rng = check_random_state(seed_source)

        backend = getattr(self, "_execution_backend_", "cpu")
        solver = "warm-start-noop"
        reason = "selected"

        if n_more == 0:
            warn(
                "Warm-start fitting without increasing n_estimators does not fit new trees.",
                UserWarning,
                stacklevel=2,
            )
            if native_checks_X:
                assert_all_finite(
                    X, allow_nan=True, input_name="X", estimator_name=type(self).__name__
                )
        else:
            if self.warm_start and n_existing > 0:
                rng.randint(_MAX_INT, size=n_existing)
            tree_seeds = np.ascontiguousarray(rng.randint(_MAX_INT, size=n_more), dtype=np.int32)
            general_args = (
                codes,
                n_classes_list,
                tree_seeds,
                depth,
                min_split,
                min_leaf,
                feature_limit,
                combined_sw,
                n_samples_bootstrap,
                balanced_subsample,
                n_threads,
                scaled_f32,
                single_tree,
            )

            use_metal = False
            metal = None
            if general:
                pass
            elif device == "gpu":
                metal = _metal_module(True)
                use_metal = True
            elif (
                device == "auto"
                and not self._random_splitter
                and integer_weight_path
                and _metal_fit_eligible(
                    n,
                    n_more,
                    feature_limit,
                    n_classes,
                    n_features=d,
                    min_leaf=min_leaf,
                    min_weight_fraction_leaf=float(self.min_weight_fraction_leaf),
                    min_impurity_decrease=float(self.min_impurity_decrease),
                    n_samples_bootstrap=int(boot_weight_bound) if self.bootstrap else 0,
                )
            ):
                metal = _metal_module(False)
                if metal is not None:
                    if not metal.ready():
                        if not metal.prepare():
                            reason = "device-unavailable"
                        else:
                            reason = "preparing-metal"
                    else:
                        use_metal = True
                        reason = "warm-crossover"

            raw_result = None
            missing_list = None
            try:
                if general:
                    *raw_result, missing_list = self._fit_general(X, *general_args)
                    backend = "cpu"
                    solver = "random-native" if self._random_splitter else "exact-native"
                    if device == "auto":
                        reason = "unsupported-on-metal"
                if use_metal and metal is not None:
                    raw_result = metal.fit_forest(
                        X,
                        codes,
                        n_classes,
                        n_more,
                        depth,
                        min(min_split, n + 1),
                        min(min_leaf, n + 1),
                        feature_limit,
                        float(self.min_weight_fraction_leaf),
                        float(self.min_impurity_decrease),
                        bool(self.bootstrap),
                        int(n_samples_bootstrap),
                        tree_seeds,
                        combined_sw,
                        bool(balanced_subsample),
                        n_threads,
                        1 if device == "auto" else 0,
                        _WEIGHTED_BOOTSTRAP,
                    )
                    if raw_result is not None:
                        backend = "mlx"
                        solver = "metal-forest-hist"
                    elif device == "gpu":
                        raise DeviceError(
                            f"Metal GPU execution is unavailable for {type(self).__name__}."
                        )
                    else:
                        reason = "below-crossover"

                if raw_result is None:
                    if _cpu_native is not None:
                        raw_result = _cpu_native.fit_forest(
                            X,
                            codes,
                            n_classes,
                            n_more,
                            depth,
                            min(min_split, n + 1),
                            min(min_leaf, n + 1),
                            feature_limit,
                            float(self.min_weight_fraction_leaf),
                            float(self.min_impurity_decrease),
                            bool(self.bootstrap),
                            int(n_samples_bootstrap),
                            tree_seeds,
                            combined_sw,
                            bool(balanced_subsample),
                            n_threads,
                            _FAITHFUL_ORDER,
                            _WEIGHTED_BOOTSTRAP,
                        )
                        backend = "cpu"
                        # Fractional weights train on the port of sklearn's
                        # splitter, in sklearn's own sample order.
                        solver = "quantile-native" if integer_weight_path else "exact-native"
                        if device == "auto" and reason == "selected":
                            reason = "below-crossover"
                    else:
                        if np.isnan(X).any():
                            raise UnsupportedInputError(
                                "Missing values need the native forest extension "
                                "_forest_cpu_native. Rebuild mlx-learn."
                            )
                        portable = self._fit_portable(
                            X,
                            codes,
                            classes,
                            tree_seeds,
                            depth,
                            min_split,
                            min_leaf,
                            feature_limit,
                            combined_sw.astype(np.float32) if scaled_f32 else combined_sw,
                            n_samples_bootstrap,
                            balanced_subsample,
                            single_tree,
                        )
                        packed_l, counts_l, depths_l, flags_l = zip(*portable, strict=True)
                        raw_result = (list(packed_l), list(counts_l), list(depths_l), list(flags_l))
                        backend = "cpu"
                        solver = "numpy"
            except ValueError:
                if not native_checks_X:
                    raise
                # The specialized engines reject nonfinite coordinates. NaN marks
                # missing values, which the general engine handles; infinity is
                # an error.
                assert_all_finite(
                    X, allow_nan=True, input_name="X", estimator_name=type(self).__name__
                )
                if not np.isnan(X).any():
                    raise
                if device == "gpu":
                    raise UnsupportedInputError(
                        "Metal forest training does not support missing values."
                    ) from None
                missing_seen = True
                *raw_result, missing_list = self._fit_general(X, *general_args)
                backend = "cpu"
                solver = "exact-native"
                if device == "auto":
                    reason = "unsupported-on-metal"

            packed_list, counts_list, depths_list, f64_flags = raw_result
            if missing_list is None or not missing_seen:
                # Without missing values in training, NaN at prediction follows the
                # child with more samples, which the tree structure already encodes.
                missing_list = [None] * n_more
            # Member trees fit on encoded targets. Only the forest maps their
            # predictions back to the original classes and owns column names.
            member_classes = [np.arange(k, dtype=np.float64) for k in n_classes_list]
            new_trees = [
                _wrap_tree(
                    packed_list[i],
                    counts_list[i],
                    depths_list[i],
                    bool(f64_flags[i]),
                    d,
                    member_classes if multi_output else member_classes[0],
                    feature_limit,
                    int(tree_seeds[i]),
                    self,
                    backend,
                    device,
                    missing_list[i],
                )
                for i in range(n_more)
            ]
            self.estimators_.extend(new_trees)

        self._forest_device = device
        self._total_nodes = sum(e.tree_.node_count for e in self.estimators_)
        # Metal traversal knows neither learned missing-value directions nor the
        # infinite thresholds of splits that send only missing values right.
        self._missing_splits = any(e.tree_._missing_left is not None for e in self.estimators_)
        self._plan_cache = _QueryPlanCache()
        if self.oob_score:
            if multi_output:
                y_type = type_of_target(codes)
                if y_type == "unknown" or y_type == "multiclass-multioutput":
                    raise ValueError(
                        "The type of target cannot be used to compute OOB "
                        f"estimates. Got {y_type} while only the following are "
                        "supported: continuous, continuous-multioutput, binary, "
                        "multiclass, multilabel-indicator."
                    )
            self._compute_oob(X, codes, n_threads)

        self._set_backend(backend)
        record_event(
            type(self).__name__,
            "fit",
            backend,
            reason=reason,
            shape=X.shape,
            solver=solver,
            n_estimators=len(self.estimators_),
        )

        return self

    def _ensure_cpu_plan(self, sparse=False):
        cache = self._plan_cache
        slot = "cpu_sparse" if sparse else "cpu"
        if getattr(cache, slot) is None and _cpu_native is not None:
            setattr(cache, slot, _query_plan(
                [e.tree_ for e in self.estimators_],
                self.n_features_in_,
                self.n_outputs_,
                _resolve_threads(self.n_jobs),
                sparse,
            ))
        return getattr(cache, slot)

    def _cpu_queries_faster(self):
        """Whether dense queries run faster on the CPU preorder plan than on Metal."""
        cache = self._plan_cache
        if cache.cpu_faster is None:
            faster = False
            # Paths averaging _METAL_MAX_PATH_DEPTH splits need trees at least that deep.
            deep = any(e.tree_.max_depth >= _METAL_MAX_PATH_DEPTH for e in self.estimators_)
            if deep and _cpu_native is not None:
                stats = _cpu_native.forest_path_stats(
                    [e.tree_._packed for e in self.estimators_], _resolve_threads(self.n_jobs)
                )
                faster = bool(stats["preorder"]) and stats["path_depth"] >= _METAL_MAX_PATH_DEPTH
            cache.cpu_faster = faster
        return cache.cpu_faster

    def _ensure_metal_plan(self):
        cache = self._plan_cache
        plan = cache.metal
        if plan is None:
            metal = _metal_module(True)
            n_threads = _resolve_threads(self.n_jobs)
            packed_list = [e.tree_._packed for e in self.estimators_]
            if all(getattr(e.tree_, "_raw_counts", None) is not None for e in self.estimators_):
                counts_list = [e.tree_._raw_counts for e in self.estimators_]
                f64_flags = [bool(e.tree_._is_f64) for e in self.estimators_]
                plan = metal.prepare_query(
                    packed_list, counts_list, self._class_payload, self.n_features_in_, self.n_classes_,
                    True, f64_flags, n_threads,
                )
            else:
                values_list = [np.ascontiguousarray(e.tree_.value, dtype=np.float64) for e in self.estimators_]
                plan = metal.prepare_query(
                    packed_list, values_list, self._class_payload, self.n_features_in_, self.n_classes_,
                    False, None, n_threads,
                )
            if plan is None:
                raise DeviceError(f"Metal GPU execution is unavailable for {type(self).__name__}.")
            cache.metal = plan
        return plan

    def _all_leaves(self, X, n_threads):
        """Leaf index per tree for validated dense rows (NaN allowed) or canonical CSR."""
        if _cpu_native is None:
            return np.column_stack([e.tree_.apply(X) for e in self.estimators_])
        plan = self._ensure_cpu_plan(is_sparse(X))
        if is_sparse(X):
            raw = _cpu_native.predict_forest_csr(
                plan, *_sparse_arrays(X), X.shape[0], 2, None, n_threads
            )
        else:
            raw = _cpu_native.predict_forest(plan, X, 2, None, False, False, n_threads)
        return np.frombuffer(raw, dtype=np.intp).reshape(X.shape[0], len(self.estimators_))

    def _compute_oob(self, X, codes, n_threads):
        n = X.shape[0]
        n_outputs = self.n_outputs_
        plan = self._ensure_cpu_plan()
        if n_outputs == 1 and not is_sparse(X) and plan is not None:
            tree_seeds = np.ascontiguousarray(
                [int(e.random_state) for e in self.estimators_], dtype=np.int32
            )
            raw_pred, raw_cnt = _cpu_native.oob_predict(
                plan,
                X,
                tree_seeds,
                int(self._n_samples_bootstrap),
                self._draw_weight(),
                n_threads,
                bool(np.isnan(X).any()),
            )
            oob_pred = np.frombuffer(raw_pred, dtype=np.float64).reshape(n, self.n_classes_).copy()
            n_oob = np.frombuffer(raw_cnt, dtype=np.int64).copy()
        else:
            if is_sparse(X):
                X = _canonical_sparse(X.tocsr())
            leaves = self._all_leaves(X, n_threads)
            width = max(np.atleast_1d(self.n_classes_))
            sums = np.zeros((n, n_outputs, width), dtype=np.float64)
            n_oob = np.zeros(n, dtype=np.int64)
            for t, est in enumerate(self.estimators_):
                drawn = self._bootstrap_indices(est)
                unsampled = np.flatnonzero(np.bincount(drawn, minlength=n) == 0)
                if len(unsampled):
                    sums[unsampled] += est.tree_.value[leaves[unsampled, t]]
                    n_oob[unsampled] += 1
            if n_outputs == 1:
                oob_pred = sums[:, 0, :]
            else:
                # sklearn's layout: (n_samples, n_classes of the first output, n_outputs).
                first = int(self.n_classes_[0])
                if any(int(k) != first for k in self.n_classes_):
                    raise ValueError(
                        "Out-of-bag estimates for multi-output targets need the same number "
                        "of classes in every output."
                    )
                oob_pred = np.ascontiguousarray(sums[:, :, :first].transpose(0, 2, 1))

        if (n_oob == 0).any():
            warn(
                "Some inputs do not have OOB scores. This probably means too few trees "
                "were used to compute any reliable OOB estimates.",
                UserWarning,
                stacklevel=2,
            )
            n_oob[n_oob == 0] = 1
        oob_pred /= n_oob.reshape((n,) + (1,) * (oob_pred.ndim - 1))
        self.oob_decision_function_ = oob_pred

        scoring_fn = self.oob_score if callable(self.oob_score) else accuracy_score
        y_true = codes.reshape(n, -1).astype(np.float64)
        self.oob_score_ = scoring_fn(y_true, np.argmax(oob_pred, axis=1))

    def _draw_weight(self):
        """Weights the bootstrap draws rows by: sklearn >= 1.9 only, else uniform."""
        return self._sample_weight if _WEIGHTED_BOOTSTRAP else None

    def _bootstrap_indices(self, est):
        n_boot = int(self._n_samples_bootstrap)
        if _cpu_native is not None:
            return np.frombuffer(
                _cpu_native.bootstrap_indices(
                    int(est.random_state), self._n_samples, n_boot, self._draw_weight()
                ),
                dtype=np.int32,
            )
        return _generate_sample_indices_py(
            est.random_state, self._n_samples, n_boot, self._draw_weight()
        )

    def _query_metal(self, X, mode: int, operation: str):
        if not (
            type(X) is np.ndarray
            and X.ndim == 2
            and X.shape[0] > 0
            and X.shape[1] == self.n_features_in_
            and X.dtype in (np.float32, np.float64)
            and X.flags.aligned
            and X.flags.c_contiguous
            and not hasattr(self, "feature_names_in_")
        ):
            X = validate_data(
                self, X, reset=False, dtype=np.float32, order="C", accept_sparse=False,
                ensure_all_finite="allow-nan",
            )
            X = np.require(X, dtype=np.float32, requirements=["C", "A"])

        metal = _metal_module(True)
        plan = self._ensure_metal_plan()
        # The Metal reduction uses pairs of floats. Inspect the same probability
        # totals for both public methods so a rounded tie cannot change a label.
        native_mode = 2 if mode == 2 else 0
        raw = metal.predict_forest(plan, X, native_mode, False, True, X.dtype == np.float64)
        if raw is None:
            X = validate_data(
                self, X, reset=False, dtype=np.float32, order="C", accept_sparse=False,
                ensure_all_finite="allow-nan",
            )
            if np.isnan(X).any():
                return None  # Missing values use the CPU traversal.
            raw = metal.predict_forest(plan, X, native_mode, False, False, False)
        if mode == 2:
            result = np.frombuffer(raw, dtype=np.intp).reshape(len(X), len(self.estimators_)).copy()
        else:
            proba = np.frombuffer(raw, dtype=np.float64).reshape(len(X), self.n_classes_).copy()
            if self.n_classes_ > 1:
                # Allow for accumulated rounding in the double-single sums.
                # Revisit only close decisions, in tree order and float64.
                tol = 32 * np.finfo(np.float32).eps ** 2 * len(self.estimators_)
                top = proba if self.n_classes_ == 2 else np.partition(proba, -2, axis=1)
                close = np.flatnonzero(np.abs(top[:, -1] - top[:, -2]) <= tol)
                if close.size:
                    proba[close] = self._predict_validated(
                        np.ascontiguousarray(X[close], dtype=np.float32), 0
                    )
            result = proba if mode == 0 else self.classes_.take(proba.argmax(axis=1))
        record_event(
            type(self).__name__, operation, "mlx", shape=X.shape, solver="metal-forest-traversal"
        )
        return result

    def _query(self, X, mode: int, operation: str):
        if not hasattr(self, "estimators_"):
            check_is_fitted(self)
        if self.n_outputs_ == 1 and not is_sparse(X):
            result = self._query_dense(X, mode, operation)
            if result is not None:
                return result
        return self._query_general(X, mode, operation)

    def _query_dense(self, X, mode: int, operation: str):
        """Fused validation and traversal for finite dense single-output queries.

        Returns ``None`` when the query needs the general path (missing values,
        containers that need sklearn's validation, or no native extension).
        """
        forest_device = getattr(self, "_forest_device", "cpu")
        if forest_device == "gpu" and not self._missing_splits:
            return self._query_metal(X, mode, operation)
        if (
            forest_device == "auto"
            and not getattr(self, "_missing_splits", False)
            and type(X) is np.ndarray
            and X.ndim == 2
            and _metal_query_eligible(getattr(self, "_total_nodes", 0), X.shape[0], mode)
            and not self._cpu_queries_faster()
        ):
            metal = _metal_module(False)
            if metal is not None:
                if metal.ready():
                    result = self._query_metal(X, mode, operation)
                    if result is not None:
                        return result
                else:
                    metal.prepare()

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
        if X.dtype not in (np.float32, np.float64) or not (
            X.flags.c_contiguous and X.flags.aligned
        ):
            X = np.require(X, dtype=np.float32, requirements=["C", "A"])
        plan = self._ensure_cpu_plan()
        payload = self._class_payload if mode == 1 else None
        n_threads = _resolve_threads(self.n_jobs)
        raw = _cpu_native.predict_forest(
            plan, X, mode, payload, True, X.dtype == np.float64, n_threads
        )
        if raw is None:
            return None  # Nonfinite coordinate: validate and traverse with NaN support.
        self._note_query(operation, X.shape)
        return self._decode(raw, len(X), mode, mode, payload)

    def _note_query(self, operation, shape):
        reason = "sticky" if self.execution_backend_ == "cpu" else "auto-query"
        record_event(
            type(self).__name__, operation, "cpu", reason=reason, shape=shape,
            solver="cpu-forest-traversal",
        )

    def _decode(self, raw, n, mode, native_mode, payload):
        if native_mode == 2:
            return np.frombuffer(raw, dtype=np.intp).reshape(n, len(self.estimators_))
        if self.n_outputs_ > 1:
            flat = np.frombuffer(raw, dtype=np.float64).reshape(n, -1)
            width = max(self.n_classes_)
            proba = [
                flat[:, k * width:k * width + n_k].copy() for k, n_k in enumerate(self.n_classes_)
            ]
            return proba if mode == 0 else _multi_output_labels(self.classes_, proba)
        if native_mode == 0:
            return np.frombuffer(raw, dtype=np.float64).reshape(n, self.n_classes_)
        if payload is not None:
            return np.frombuffer(raw, dtype=self.classes_.dtype)
        return self.classes_.take(np.frombuffer(raw, dtype=np.intp), axis=0)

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
            # Portable fallback without native extension.
            leaves = self._all_leaves(X, 1)
            if mode == 2:
                return leaves
            total = np.zeros_like(self.estimators_[0].tree_.value[leaves[:, 0]])
            for t, e in enumerate(self.estimators_):
                total += e.tree_.value[leaves[:, t]]
            total /= len(self.estimators_)
            if self.n_outputs_ > 1:
                proba = [total[:, k, :n_k] for k, n_k in enumerate(self.n_classes_)]
                return proba if mode == 0 else _multi_output_labels(self.classes_, proba)
            proba = total[:, 0, :]
            return proba if mode == 0 else self.classes_.take(np.argmax(proba, axis=1), axis=0)

        plan = self._ensure_cpu_plan(is_sparse(X))
        n_threads = _resolve_threads(self.n_jobs)
        native_mode = 0 if (mode == 1 and self.n_outputs_ > 1) else mode
        payload = self._class_payload if native_mode == 1 else None
        if is_sparse(X):
            raw = _cpu_native.predict_forest_csr(
                plan, *_sparse_arrays(X), n, native_mode, payload, n_threads
            )
        else:
            raw = _cpu_native.predict_forest(plan, X, native_mode, payload, False, False, n_threads)
        return self._decode(raw, n, mode, native_mode, payload)

    def predict(self, X):
        """Predict class labels for X by averaging tree class probabilities."""
        return self._query(X, 1, "predict")

    def predict_proba(self, X):
        """Predict averaged class probabilities across all trees in the forest.

        Returns one array per output for multi-output forests.
        """
        return self._query(X, 0, "predict_proba")

    def predict_log_proba(self, X):
        """Predict class log-probabilities for X."""
        proba = self.predict_proba(X)
        if isinstance(proba, list):
            return [np.log(p) for p in proba]
        return np.log(proba)

    def apply(self, X):
        """Apply all trees in the forest to X and return leaf indices."""
        return self._query(X, 2, "apply")

    def decision_path(self, X):
        """Return a CSR node indicator matrix and per-tree column pointers."""
        leaves = self._query(X, 2, "decision_path")
        indicators = [
            est.tree_.decision_path_from_leaves(leaves[:, i])
            for i, est in enumerate(self.estimators_)
        ]
        n_nodes = [0]
        n_nodes.extend(ind.shape[1] for ind in indicators)
        n_nodes_ptr = np.array(n_nodes, dtype=np.intp).cumsum()
        return sparse_hstack(indicators).tocsr(), n_nodes_ptr

    @property
    def feature_importances_(self):
        """Impurity-based feature importances averaged across non-trivial trees."""
        check_is_fitted(self)
        all_imp = [
            est.tree_.compute_feature_importances(normalize=True)
            for est in self.estimators_
            if est.tree_.node_count > 1
        ]
        if not all_imp:
            return np.zeros(self.n_features_in_, dtype=np.float64)
        mean_imp = np.mean(all_imp, axis=0, dtype=np.float64)
        total = float(np.sum(mean_imp))
        return mean_imp / total if total > 0.0 else mean_imp

    @property
    def estimators_samples_(self):
        """In-bag sample indices drawn for each base estimator."""
        check_is_fitted(self)
        if self._n_samples_bootstrap is None:
            return [np.arange(self._n_samples, dtype=np.int32) for _ in self.estimators_]
        return [self._bootstrap_indices(est).copy() for est in self.estimators_]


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
    values. Inference packs all trees into a flat BFS plan for fused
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
    Automatic mode can use Metal for large dense prediction batches. Explicit
    GPU training, ``max_leaf_nodes`` and ``monotonic_cst`` are unsupported.
    """

    _random_splitter = True
