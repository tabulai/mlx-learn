"""Exact dense CART random forest classification for Apple Silicon CPU and Metal."""

from __future__ import annotations

import os
from importlib import import_module
from math import ceil
from numbers import Integral
from warnings import warn

import numpy as np
from scipy.sparse import hstack as sparse_hstack
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from sklearn.utils.multiclass import check_classification_targets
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

_MAX_INT = int(np.iinfo(np.int32).max)

try:
    from .._kernels import _forest_cpu_native as _cpu_native
except ModuleNotFoundError as _exc:
    if _exc.name != "mlxlearn._kernels._forest_cpu_native":
        raise
    _cpu_native = None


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
    if n_jobs is None or n_jobs == 0:
        return cores
    n_jobs = int(n_jobs)
    if n_jobs < 0:
        return max(1, cores + 1 + n_jobs)
    return n_jobs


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
    if max_samples is None:
        return n_samples
    if isinstance(max_samples, Integral):
        return int(max_samples)
    if sample_weight is None:
        weighted_n = n_samples
        msg = f"the number of samples is {weighted_n} "
    else:
        weighted_n = float(np.sum(sample_weight))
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
    try:
        return compute_class_weight("balanced", classes=classes, y=y, sample_weight=sample_weight)
    except TypeError:
        return compute_class_weight("balanced", classes=classes, y=y)


def _generate_sample_indices_py(seed: int, n_samples: int, n_boot: int, sample_weight):
    rng = check_random_state(int(seed))
    if sample_weight is None:
        return rng.randint(0, n_samples, n_boot).astype(np.int32)
    p = sample_weight / np.sum(sample_weight)
    return rng.choice(n_samples, n_boot, replace=True, p=p).astype(np.int32)


class _ForestTree(Tree):
    """Tree that defers float64 ``value`` normalization until explicitly read.

    Forest-level inference compiles directly from compact ``_raw_counts`` in
    parallel C++, avoiding eager O(total_nodes * n_classes) Python/NumPy work
    during ``fit()``. Accessing ``.value`` or ``.weighted_n_node_samples``
    materializes the exact same arrays lazily.
    """

    def __init__(self, packed: bytes, raw_counts: bytes, is_f64: bool, max_depth: int, n_features: int, n_classes: int):
        self._packed = packed
        self._raw_counts = raw_counts
        self._is_f64 = bool(is_f64)
        self.max_depth = int(max_depth)
        self.n_features = int(n_features)
        self.n_classes = np.array([n_classes], dtype=np.intp)
        self._weighted_cache = None
        self._value_cache = None

    def _materialize(self):
        if self._value_cache is None:
            n_classes = int(self.n_classes[0])
            counts = np.frombuffer(
                self._raw_counts, dtype=np.float64 if self._is_f64 else np.int32
            ).reshape(-1, n_classes)
            weighted = np.sum(counts, axis=1, dtype=np.float64)
            self._weighted_cache = weighted
            self._value_cache = (counts / weighted[:, None])[:, None, :]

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


class _ForestEstimator(DecisionTreeClassifier):
    """Lightweight DecisionTreeClassifier member that computes ``_node_labels`` lazily."""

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


def _wrap_tree(
    packed: bytes,
    raw_counts: bytes,
    depth: int,
    is_f64: bool,
    n_features: int,
    classes: np.ndarray,
    feature_limit: int,
    tree_seed: int,
    forest: RandomForestClassifier,
    backend: str,
    device: str,
    feature_names_in,
) -> DecisionTreeClassifier:
    """Wrap a native packed tree as a lightweight fitted DecisionTreeClassifier."""
    n_classes = len(classes)
    tree = _ForestTree(packed, raw_counts, is_f64, int(depth), n_features, n_classes)
    if forest.ccp_alpha > 0:
        tree.prune(forest.ccp_alpha)

    est = _ForestEstimator.__new__(_ForestEstimator)
    est.criterion = forest.criterion
    est.splitter = "best"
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
    est.n_classes_ = n_classes
    est.n_features_in_ = n_features
    if feature_names_in is not None:
        est.feature_names_in_ = feature_names_in
    est.n_outputs_ = 1
    est.max_features_ = feature_limit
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


class _QueryPlanCache:
    """Mutable holder for lazily compiled native query plans."""

    __slots__ = ("cpu", "metal")

    def __init__(self):
        self.cpu = None
        self.metal = None

    def clear(self):
        self.cpu = None
        self.metal = None

    def __reduce__(self):
        return (_QueryPlanCache, ())


class RandomForestClassifier(BackendMixin, SklearnRandomForestClassifier):
    """Exact dense CART random forest classifier for Apple Silicon.

    Builds exact scikit-learn-compatible CART trees using a shared finite-checked
    column-major dataset with 1-byte exact/quantile binning, exact coupled
    convexity upper-bound screening with exact bin refinement, and parallel
    MT19937 bootstrap sampling. Large uniform/bootstrap forests can coalesce
    histogram batches onto Metal GPU while preserving exact DFS node order and
    thresholds. Inference packs all trees into a flat BFS plan for fused
    multithreaded CPU or Metal traversal.

    Import directly from ``mlxlearn.ensemble`` to use this estimator.
    """

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = False
        return tags

    def __sklearn_is_fitted__(self):
        return hasattr(self, "estimators_")

    def _invalidate_plans(self):
        cache = self.__dict__.get("_plan_cache")
        if cache is not None:
            cache.clear()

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
    ):
        from .._kernels.tree_reference import fit_reference

        n = len(X)
        n_classes = len(classes)
        results = []
        for seed_val in tree_seeds:
            tree_seed = int(seed_val)
            splitter_seed = int(check_random_state(tree_seed).randint(0, _MAX_INT))
            if self.bootstrap:
                indices = _generate_sample_indices_py(
                    tree_seed, n, n_samples_bootstrap, sample_weight
                )
                w = np.bincount(indices, minlength=n).astype(np.float64)
                if balanced_subsample:
                    w = w * compute_sample_weight("balanced", codes, indices=indices)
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
            )
            packed = np.array(nodes, dtype=NODE_DTYPE).tobytes()
            raw_counts = np.asarray(counts, dtype=np.float64).tobytes()
            results.append((packed, raw_counts, max_d, True))
        return results

    def fit(self, X, y, sample_weight=None):
        """Build a forest of exact CART trees on dense, finite features."""
        self._invalidate_plans()
        if not self.warm_start:
            self._clear_backend()
            if hasattr(self, "estimators_"):
                del self.estimators_
        self._validate_params()
        device = get_config().device

        for name, supported in (
            ("criterion", "gini"),
            ("max_leaf_nodes", None),
            ("monotonic_cst", None),
        ):
            value = getattr(self, name)
            matches = value is None if supported is None else value == supported
            if not matches:
                raise UnsupportedParameterError(
                    f"RandomForestClassifier supports {name}={supported!r}, got {value!r}.",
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

        # Native engine validates every coordinate of X during blocked transpose.
        native_checks_X = _cpu_native is not None or device == "gpu"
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
                dtype=np.float32,
                order="C",
                accept_sparse=False,
                ensure_all_finite=not native_checks_X,
            )
            X = np.require(X, requirements=["A", "C"])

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

        n, d = X.shape
        n_classes = len(classes)
        feature_limit = _resolve_max_features(self.max_features, d)

        weights = check_sample_weight(sample_weight, X, dtype=np.float64)
        balanced_subsample = False
        expanded_cw = None
        if self.class_weight is not None:
            if isinstance(self.class_weight, dict):
                expanded_cw = compute_sample_weight(self.class_weight, y)
            elif isinstance(self.class_weight, list):
                if len(self.class_weight) != 1:
                    raise ValueError(
                        "class_weight must have length 1 for single-output classification."
                    )
                expanded_cw = compute_sample_weight(self.class_weight[0], y)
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

        if expanded_cw is not None:
            combined_sw = expanded_cw if weights is None else weights * expanded_cw
            combined_sw = check_sample_weight(combined_sw, X, dtype=np.float64)
        else:
            combined_sw = weights

        if combined_sw is not None:
            combined_sw = np.ascontiguousarray(combined_sw, dtype=np.float64)
            if not (0.0 < float(np.sum(combined_sw)) < np.inf):
                raise ValueError("sample_weight must have a finite, nonzero total weight.")

        n_samples_bootstrap = (
            _resolve_n_samples_bootstrap(n, self.max_samples, combined_sw)
            if self.bootstrap
            else 0
        )

        # Validate warm_start / estimator counts before any native work.
        if not self.warm_start or not hasattr(self, "estimators_"):
            self.estimators_ = []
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
        integer_weight_path = (not balanced_subsample) and (self.bootstrap or sw_uniform)
        if device == "gpu":
            if not integer_weight_path:
                raise UnsupportedInputError(
                    "Metal forest training requires integer bootstrap weights or uniform positive weights."
                )
            if n_classes > 16:
                raise UnsupportedInputError(
                    "Metal forest training supports up to 16 classes."
                )

        self._n_samples = n
        self._n_samples_bootstrap = n_samples_bootstrap if self.bootstrap else None
        self._sample_weight = combined_sw
        self.estimator_ = DecisionTreeClassifier()
        self.classes_ = classes
        self.n_classes_ = n_classes
        self.n_outputs_ = 1
        self._class_payload = (
            classes.tobytes() if classes.dtype.kind in "biufSU" else None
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
                assert_all_finite(X, input_name="X", estimator_name=type(self).__name__)
        else:
            if self.warm_start and n_existing > 0:
                rng.randint(_MAX_INT, size=n_existing)
            tree_seeds = np.ascontiguousarray(rng.randint(_MAX_INT, size=n_more), dtype=np.int32)

            use_metal = False
            metal = None
            if device == "gpu":
                metal = _metal_module(True)
                use_metal = True
            elif (
                device == "auto"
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
                    n_samples_bootstrap=int(n_samples_bootstrap) if self.bootstrap else 0,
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
            try:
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
                    )
                    if raw_result is not None:
                        backend = "mlx"
                        solver = "metal-forest-hist"
                    elif device == "gpu":
                        raise DeviceError(
                            "Metal GPU execution is unavailable for RandomForestClassifier."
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
                        )
                        backend = "cpu"
                        solver = "quantile-native"
                        if device == "auto" and reason == "selected":
                            reason = "below-crossover"
                    else:
                        portable = self._fit_portable(
                            X,
                            codes,
                            classes,
                            tree_seeds,
                            depth,
                            min_split,
                            min_leaf,
                            feature_limit,
                            combined_sw,
                            n_samples_bootstrap,
                            balanced_subsample,
                        )
                        packed_l, counts_l, depths_l, flags_l = zip(*portable, strict=True)
                        raw_result = (list(packed_l), list(counts_l), list(depths_l), list(flags_l))
                        backend = "cpu"
                        solver = "numpy"
            except ValueError:
                if native_checks_X:
                    assert_all_finite(X, input_name="X", estimator_name=type(self).__name__)
                raise

            packed_list, counts_list, depths_list, f64_flags = raw_result
            feature_names = getattr(self, "feature_names_in_", None)
            new_trees = [
                _wrap_tree(
                    packed_list[i],
                    counts_list[i],
                    depths_list[i],
                    bool(f64_flags[i]),
                    d,
                    classes,
                    feature_limit,
                    int(tree_seeds[i]),
                    self,
                    backend,
                    device,
                    feature_names,
                )
                for i in range(n_more)
            ]
            self.estimators_.extend(new_trees)

        self._forest_device = device
        self._total_nodes = sum(e.tree_.node_count for e in self.estimators_)
        self._plan_cache = _QueryPlanCache()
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

        if self.oob_score and (n_more > 0 or not hasattr(self, "oob_score_")):
            self._compute_oob(X, codes, n_threads)

        return self

    def _ensure_cpu_plan(self):
        cache = self._plan_cache
        plan = cache.cpu
        if plan is None and _cpu_native is not None:
            n_threads = _resolve_threads(self.n_jobs)
            packed_list = [e.tree_._packed for e in self.estimators_]
            if all(getattr(e.tree_, "_raw_counts", None) is not None for e in self.estimators_):
                counts_list = [e.tree_._raw_counts for e in self.estimators_]
                f64_flags = [bool(e.tree_._is_f64) for e in self.estimators_]
                plan = _cpu_native.prepare_query(
                    packed_list, counts_list, self.n_features_in_, self.n_classes_,
                    True, f64_flags, n_threads,
                )
            else:
                values_list = [np.ascontiguousarray(e.tree_.value, dtype=np.float64) for e in self.estimators_]
                plan = _cpu_native.prepare_query(
                    packed_list, values_list, self.n_features_in_, self.n_classes_,
                    False, None, n_threads,
                )
            cache.cpu = plan
        return plan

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
                raise DeviceError("Metal GPU execution is unavailable for RandomForestClassifier.")
            cache.metal = plan
        return plan

    def _compute_oob(self, X, codes, n_threads):
        n = len(X)
        n_classes = self.n_classes_
        plan = self._ensure_cpu_plan()
        if plan is not None and _cpu_native is not None:
            tree_seeds = np.ascontiguousarray(
                [int(e.random_state) for e in self.estimators_], dtype=np.int32
            )
            raw_pred, raw_cnt = _cpu_native.oob_predict(
                plan,
                X,
                tree_seeds,
                int(self._n_samples_bootstrap),
                self._sample_weight,
                n_threads,
            )
            oob_pred = np.frombuffer(raw_pred, dtype=np.float64).reshape(n, n_classes).copy()
            n_oob = np.frombuffer(raw_cnt, dtype=np.int64).copy()
        else:
            oob_pred = np.zeros((n, n_classes), dtype=np.float64)
            n_oob = np.zeros(n, dtype=np.int64)
            for est in self.estimators_:
                idx = _generate_sample_indices_py(
                    est.random_state, n, self._n_samples_bootstrap, self._sample_weight
                )
                counts = np.bincount(idx, minlength=n)
                unsampled = np.flatnonzero(counts == 0)
                if len(unsampled):
                    oob_pred[unsampled] += est.predict_proba(X[unsampled], check_input=False)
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
        self.oob_decision_function_ = oob_pred

        scoring_fn = self.oob_score if callable(self.oob_score) else accuracy_score
        self.oob_score_ = scoring_fn(
            codes[:, None].astype(np.float64), np.argmax(oob_pred, axis=1)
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
                self, X, reset=False, dtype=np.float32, order="C", accept_sparse=False
            )
            X = np.require(X, dtype=np.float32, requirements=["C", "A"])

        metal = _metal_module(True)
        plan = self._ensure_metal_plan()
        use_payload = (mode == 1) and (self._class_payload is not None)
        raw = metal.predict_forest(plan, X, mode, use_payload, True, X.dtype == np.float64)
        if raw is None:
            X = validate_data(
                self, X, reset=False, dtype=np.float32, order="C", accept_sparse=False
            )
            raw = metal.predict_forest(plan, X, mode, use_payload, False, False)
        record_event(
            type(self).__name__, operation, "mlx", shape=X.shape, solver="metal-forest-traversal"
        )
        if mode == 0:
            return np.frombuffer(raw, dtype=np.float64).reshape(len(X), self.n_classes_).copy()
        if mode == 1:
            if use_payload:
                return np.frombuffer(raw, dtype=self.classes_.dtype).copy()
            idx = np.frombuffer(raw, dtype=np.intp)
            return self.classes_.take(idx, axis=0)
        return np.frombuffer(raw, dtype=np.intp).reshape(len(X), len(self.estimators_)).copy()

    def _query(self, X, mode: int, operation: str):
        if not hasattr(self, "estimators_"):
            check_is_fitted(self)
        forest_device = getattr(self, "_forest_device", "cpu")
        if forest_device == "gpu":
            return self._query_metal(X, mode, operation)
        if (
            forest_device == "auto"
            and type(X) is np.ndarray
            and X.ndim == 2
            and _metal_query_eligible(getattr(self, "_total_nodes", 0), X.shape[0], mode)
        ):
            metal = _metal_module(False)
            if metal is not None:
                if metal.ready():
                    return self._query_metal(X, mode, operation)
                metal.prepare()

        if (
            _cpu_native is not None
            and type(X) is np.ndarray
            and X.ndim == 2
            and X.shape[0] > 0
            and X.shape[1] == self.n_features_in_
            and X.dtype.kind in "buif"
            and not hasattr(self, "feature_names_in_")
        ):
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
            if raw is not None:
                reason = "sticky" if self.execution_backend_ == "cpu" else "auto-query"
                record_event(
                    type(self).__name__,
                    operation,
                    "cpu",
                    reason=reason,
                    shape=X.shape,
                    solver="cpu-forest-traversal",
                )
                if mode == 0:
                    return np.frombuffer(raw, dtype=np.float64).reshape(len(X), self.n_classes_)
                if mode == 1:
                    if payload is not None:
                        return np.frombuffer(raw, dtype=self.classes_.dtype)
                    idx = np.frombuffer(raw, dtype=np.intp)
                    return self.classes_.take(idx, axis=0)
                return np.frombuffer(raw, dtype=np.intp).reshape(len(X), len(self.estimators_))
            # Nonfinite coordinate -> fall through to sklearn's validate_data error message.

        X = validate_data(
            self, X, reset=False, dtype=np.float32, order="C", accept_sparse=False
        )
        X = np.require(X, dtype=np.float32, requirements=["C", "A"])
        if _cpu_native is not None:
            plan = self._ensure_cpu_plan()
            payload = self._class_payload if mode == 1 else None
            n_threads = _resolve_threads(self.n_jobs)
            raw = _cpu_native.predict_forest(plan, X, mode, payload, False, False, n_threads)
            reason = "sticky" if self.execution_backend_ == "cpu" else "auto-query"
            record_event(
                type(self).__name__,
                operation,
                "cpu",
                reason=reason,
                shape=X.shape,
                solver="cpu-forest-traversal",
            )
            if mode == 0:
                return np.frombuffer(raw, dtype=np.float64).reshape(len(X), self.n_classes_)
            if mode == 1:
                if payload is not None:
                    return np.frombuffer(raw, dtype=self.classes_.dtype)
                idx = np.frombuffer(raw, dtype=np.intp)
                return self.classes_.take(idx, axis=0)
            return np.frombuffer(raw, dtype=np.intp).reshape(len(X), len(self.estimators_))

        # Portable fallback without native extension.
        record_event(type(self).__name__, operation, "cpu", reason="sticky", shape=X.shape)
        if mode == 2:
            return np.column_stack([e.tree_.apply(X) for e in self.estimators_])
        proba = np.zeros((len(X), self.n_classes_), dtype=np.float64)
        for e in self.estimators_:
            proba += e.tree_.predict(X)
        proba /= len(self.estimators_)
        if mode == 0:
            return proba
        return self.classes_.take(np.argmax(proba, axis=1), axis=0)

    def predict(self, X):
        """Predict class labels for X by averaging tree class probabilities."""
        return self._query(X, 1, "predict")

    def predict_proba(self, X):
        """Predict averaged class probabilities across all trees in the forest."""
        return self._query(X, 0, "predict_proba")

    def predict_log_proba(self, X):
        """Predict class log-probabilities for X."""
        return np.log(self.predict_proba(X))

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
        if not self.bootstrap:
            return [np.arange(self._n_samples, dtype=np.int32) for _ in self.estimators_]
        n_boot = int(self._n_samples_bootstrap)
        if _cpu_native is not None:
            return [
                np.frombuffer(
                    _cpu_native.bootstrap_indices(
                        int(est.random_state), self._n_samples, n_boot, self._sample_weight
                    ),
                    dtype=np.int32,
                ).copy()
                for est in self.estimators_
            ]
        return [
            _generate_sample_indices_py(
                est.random_state, self._n_samples, n_boot, self._sample_weight
            )
            for est in self.estimators_
        ]
