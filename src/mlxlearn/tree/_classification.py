"""Exact dense CART classification with Apple Silicon CPU and Metal kernels."""

from __future__ import annotations

from importlib import import_module
from math import ceil
from numbers import Integral
from time import perf_counter_ns

import numpy as np
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier as SklearnTree
from sklearn.utils import Bunch
from sklearn.utils.class_weight import compute_sample_weight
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
from .._common.validation import check_sample_weight
from ..exceptions import DeviceError, UnsupportedInputError, UnsupportedParameterError
from ._fit_policy import intermediate_choice
from ._structure import (
    NODE_DTYPE,
    Tree,
    native_encode_labels,
    native_fit,
    native_predict,
    native_prepare_query,
)


def _sample_limit(value, n_samples):
    return int(value) if isinstance(value, Integral) else ceil(value * n_samples)


def _histogram_bins(X, classes):
    """Propose an integer range cheaply. The Metal kernel verifies every value."""
    if classes > 8:
        return 0
    sample = X[::max(1, len(X) // 16)]
    lo, hi = sample.min(), sample.max()
    if not (lo >= 0 and hi <= 255) or not np.all(sample == np.trunc(sample)):
        return 0
    return 1 << max(1, int(hi).bit_length())


def _metal_module(name, required):
    path = f"mlxlearn._kernels.{name}"
    try:
        return import_module(path)
    except ModuleNotFoundError as exc:
        if exc.name != path:
            raise
        if required:
            raise DeviceError(f"The Metal tree extension {name} is unavailable. Rebuild mlx-learn.") from exc
        return None


def _continuous_fit_work(X, codes, classes, depth, min_split, min_leaf, min_gain):
    """Estimate coordinate visits saved by batching independent descendants."""
    n, d = X.shape
    if not (2 <= classes <= 16 and n >= 16_384 and d >= 8 and X.size < 2**32):
        return 0
    if n < max(min_split, 2 * min_leaf) or depth < 1:
        return 0
    # A balanced tree reaches the minimum child size in this many levels.
    # The total achievable impurity decrease is at most one.
    levels = min(depth, (n // max(min_split, 2 * min_leaf)).bit_length())
    if min_gain > 1. / n:
        levels = min(levels, max(1, int(1. / min_gain).bit_length()))
    visits = X.size * levels
    # The blocked presort pays for itself on wide matrices, even for stumps.
    sort_pays = d >= 32 and X.size >= 5_000_000
    if visits < 6_000_000 and not sort_pays:
        return 0
    # The dimensional estimate overstates work when the root is already a
    # good classifier. A bounded sample also covers strongly imbalanced y.
    stride = max(1, n // 192)
    sample_y = codes[::stride][:192]
    counts = np.bincount(sample_y, minlength=classes)
    if counts.max() >= 0.98 * len(sample_y):
        levels = 1
    elif classes == 2 and levels > 1:
        col_stride = max(1, (d + 255) // 256)
        sample_X = X[::stride, ::col_stride][:192]
        zero = sample_X[sample_y == 0]
        one = sample_X[sample_y == 1]
        if np.any((zero.max(axis=0) < one.min(axis=0)) | (one.max(axis=0) < zero.min(axis=0))):
            levels = 1
    visits = X.size * levels
    return visits if sort_pays or visits >= 6_000_000 else 0


def _fit_intermediate(args, work, metal, ready):
    history, gpu, reason, detail = intermediate_choice(args, work, ready)
    if not ready and not metal.prepare_split():
        reason = "device-unavailable"
    if gpu:
        start = perf_counter_ns()
        tree = metal.fit(*args)
        if tree is not None:
            history.record(True, perf_counter_ns() - start)
            return tree, "metal-split", "mlx", reason, detail
        reason = "device-unavailable"
    start = perf_counter_ns()
    tree = native_fit(*args)
    if ready and reason != "device-unavailable":
        history.record(False, perf_counter_ns() - start)
    return tree, "presorted-native", "cpu", reason, detail


def _fit_uniform(args, device):
    X, codes, classes, depth, min_split, min_leaf, _, min_gain = args
    n = len(X)
    explicit = device == "gpu"
    histogram_candidate = (n >= 65_536 and X.size >= 2**21 and classes == 2 and depth <= 16)
    bins = _histogram_bins(X, classes) if explicit or (device == "auto" and histogram_candidate) else 0
    use_histogram = bins > 0 and (explicit or bins <= 16)
    metal = None
    reason = "selected"
    if use_histogram:
        metal = _metal_module("_tree_fit_metal", explicit)
        if metal is not None:
            hist_ready = getattr(metal, "hist_ready", None)
            prepare_hist = getattr(metal, "prepare_hist", None)
            if (
                not explicit
                and hist_ready is not None
                and not hist_ready()
                and X.size * min(depth, 16) < 2**27
            ):
                if prepare_hist is not None and not prepare_hist():
                    reason = "device-unavailable"
                else:
                    reason = "preparing-metal"
                return native_fit(*args), "presorted-native", "cpu", reason, {}
            tree = metal.fit_hist(*args, bins)
            if tree is not None:
                return tree, "metal-histogram", "mlx", reason, {}

    work = _continuous_fit_work(X, codes, classes, depth, min_split, min_leaf, min_gain) if device == "auto" else 0
    if explicit or work:
        if metal is None:
            metal = _metal_module("_tree_fit_metal", explicit)
        if metal is not None:
            ready = metal.split_ready()
            if not explicit and work < 2**27:
                return _fit_intermediate(args, work, metal, ready)
            tree = metal.fit(*args)
            if tree is not None:
                if classes == 1 or n < max(min_split, 2 * min_leaf):
                    return tree, "host-stump", "cpu", reason, {}
                reason = "selected" if explicit else ("warm-crossover" if ready else "cold-crossover")
                return tree, "metal-split", "mlx", reason, {}
            if explicit:
                raise DeviceError("Metal GPU execution is unavailable for DecisionTreeClassifier.")
            reason = "device-unavailable"
        else:
            reason = "device-unavailable"
    elif device == "auto":
        reason = "below-crossover"
    return native_fit(*args), "presorted-native", "cpu", reason, {}


class DecisionTreeClassifier(BackendMixin, SklearnTree):
    """Single-output CART classifier for dense, finite data.

    Uniform-weight best-split Gini training supports fused CPU and Metal kernels.
    Metal uses exact histograms for bounded integer coordinates and screened
    split searches for general coordinates. CPU and auto fits also support
    nonuniform sample or class weights. Class probabilities use float64.

    Supports depth and sample limits, minimum weighted leaf mass, impurity
    decrease, and cost-complexity pruning. Splits consider all features.
    Input coordinates are converted to float32, as in scikit-learn.
    Import directly from `mlxlearn.tree` to use this estimator.
    """

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = False
        return tags

    def __sklearn_is_fitted__(self):
        return hasattr(self, "tree_")

    def fit(self, X, y, sample_weight=None, check_input=True):
        """Build the tree on dense features and a one-dimensional class target."""
        self._clear_backend()
        self.__dict__.pop("_metal_plan", None)
        self.__dict__.pop("_cpu_plan", None)
        if hasattr(self, "tree_"):
            del self.tree_
        self._validate_params()
        device = get_config().device

        for name, supported in [
            ("criterion", "gini"), ("splitter", "best"),
            ("max_leaf_nodes", None), ("monotonic_cst", None),
        ]:
            value = getattr(self, name)
            matches = value is None if supported is None else value == supported
            if not matches:
                raise UnsupportedParameterError(
                    f"DecisionTreeClassifier supports {name}={supported!r}, got {value!r}.",
                    parameter=name, value=value,
                )

        # Native presort checks each coordinate as it loads it. All other fits
        # keep sklearn's finite check, including the weighted NumPy splitter.
        native_checks_X = native_fit is not None and sample_weight is None and self.class_weight is None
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
                self, X, y, dtype=np.float32, order="C", accept_sparse=False,
                ensure_all_finite=not native_checks_X,
            )
            X = np.require(X, requirements=["A", "C"])
        # Both paths produce a nonempty 1-D target. Integer, boolean and
        # Unicode vectors are always discrete classification labels.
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
        if discrete and classes.size * 2 > y.size:
            # Keep the installed sklearn version's high-cardinality warning.
            check_classification_targets(y)
        n, d = X.shape
        max_features = self.max_features
        if max_features is None:
            feature_limit = d
        elif max_features == "sqrt":
            feature_limit = max(1, int(np.sqrt(d)))
        elif max_features == "log2":
            feature_limit = max(1, int(np.log2(d)))
        elif isinstance(max_features, Integral):
            feature_limit = int(max_features)
        else:
            feature_limit = max(1, int(max_features * d))
        if feature_limit < d:
            raise UnsupportedParameterError(
                "The dense Gini splitter requires max_features to include all features.",
                parameter="max_features", value=max_features,
            )

        weights = check_sample_weight(sample_weight, X, dtype=np.float64)
        if self.class_weight is not None:
            cw = compute_sample_weight(self.class_weight, y)
            weights = check_sample_weight(cw if weights is None else weights * cw, X, dtype=np.float64)
        if weights is not None and not (0 < weights.sum() < np.inf):
            raise ValueError("sample_weight must have a finite, nonzero total weight.")

        seed_source = resolve_seed(None) if self.random_state is None else self.random_state
        seed = int(check_random_state(seed_source).randint(0, 2147483647))
        min_leaf = _sample_limit(self.min_samples_leaf, n)
        min_split = max(2, _sample_limit(self.min_samples_split, n), 2 * min_leaf)
        depth = n if self.max_depth is None else min(self.max_depth, n)
        codes = np.asarray(codes, dtype=np.int32).ravel()
        uniform = weights is None or (weights[0] > 0 and np.all(weights == weights[0]))
        if device == "gpu":
            if not uniform:
                raise UnsupportedInputError("Metal tree training requires uniform positive weights.")
            if len(classes) > 16:
                raise UnsupportedInputError("Metal tree training supports up to 16 classes.")
        backend = "cpu"
        reason = "selected"
        fit_detail = {}
        if uniform and (native_fit is not None or device == "gpu"):
            # The C++ interface uses int32 indices. Any limit above n has the
            # same effect as n + 1, including arbitrarily large Python integers.
            leaf_limit = max(min_leaf, ceil(self.min_weight_fraction_leaf * n))
            try:
                result, solver, backend, reason, fit_detail = _fit_uniform(
                    (X, codes, len(classes), depth, min(min_split, n + 1), min(leaf_limit, n + 1),
                     seed, self.min_impurity_decrease),
                    device,
                )
                packed, raw_counts, depth = result
            except ValueError:
                if native_checks_X:
                    assert_all_finite(X, input_name="X", estimator_name=type(self).__name__)
                raise
            counts = np.frombuffer(raw_counts, dtype=np.int32).reshape(-1, len(classes))
            if weights is not None:
                counts = counts * weights[0]
        else:
            from .._kernels.tree_reference import fit_reference

            weight_limit = self.min_weight_fraction_leaf * (n if weights is None else weights.sum())
            nodes, counts, depth = fit_reference(
                X, codes, len(classes), depth, min_split, min_leaf, seed,
                self.min_impurity_decrease, weights, weight_limit,
            )
            packed = np.array(nodes, dtype=NODE_DTYPE).tobytes()
            counts = np.asarray(counts, dtype=np.float64)
            solver = "numpy"

        tree = Tree(packed, counts, depth, d)
        if self.ccp_alpha > 0:
            tree.prune(self.ccp_alpha)
        self.tree_ = tree
        self.classes_ = classes
        self.n_classes_ = len(classes)
        self.n_outputs_ = 1
        self.max_features_ = feature_limit
        node_labels = classes[np.argmax(tree.value[:, 0, :], axis=1)]
        # Only fixed-width, pointer-free dtypes can be copied directly from a
        # leaf into the output. Python objects keep their NumPy-managed owners.
        self._node_labels = node_labels.tobytes() if classes.dtype.kind in "biufSU" else node_labels
        self._tree_device = device
        self._set_backend(backend)
        record_event(type(self).__name__, "fit", backend, reason=reason, shape=X.shape, solver=solver, **fit_detail)
        return self

    def __getstate__(self):
        state = dict(super().__getstate__())
        state.pop("_metal_plan", None)
        state.pop("_cpu_plan", None)
        return state

    def _traverse_metal(self, X, check_input, operation, labels, payload):
        # Preserve the original contiguous doubles for the exact float32
        # rounding performed by the shader. Named/non-numeric inputs use
        # sklearn's checks and conversion before entering Metal.
        if not (
            type(X) is np.ndarray and X.ndim == 2 and X.shape[0] and X.shape[1] == self.n_features_in_
            and X.dtype in (np.float32, np.float64) and X.flags.aligned and X.flags.c_contiguous
            and not hasattr(self, "feature_names_in_")
        ):
            X = validate_data(self, X, reset=False, dtype=np.float32, order="C", accept_sparse=False,
                              ensure_all_finite=check_input)
            X = np.require(X, dtype=np.float32, requirements=["C", "A"])
        metal = _metal_module("_tree_metal_query", True)
        if getattr(self, "_metal_plan", None) is None:
            values = self._node_labels if isinstance(self._node_labels, bytes) else None
            self._metal_plan = metal.prepare(self.tree_._packed, values, self.n_features_in_)
        raw = metal.predict(self._metal_plan, X, payload is not None, check_input, X.dtype == np.float64)
        if raw is None:
            # Include overflow during conversion to the tree's float32 coordinates.
            X = validate_data(self, X, reset=False, dtype=np.float32, order="C", accept_sparse=False)
            raw = metal.predict(self._metal_plan, X, payload is not None, False, False)
        record_event(type(self).__name__, operation, "mlx", shape=X.shape, solver="metal-traversal")
        if payload is not None:
            return np.frombuffer(raw, dtype=self.classes_.dtype)
        leaves = np.frombuffer(raw, dtype=np.intp)
        return self._node_labels[leaves] if labels else leaves

    def _note_cpu_query(self, operation, shape):
        reason = "sticky" if self.execution_backend_ == "cpu" else "auto-query"
        record_event(type(self).__name__, operation, "cpu", reason=reason, shape=shape)

    def _traverse(self, X, check_input, operation, *, labels=False):
        if not hasattr(self, "tree_"):
            check_is_fitted(self)
        payload = self._node_labels if labels and isinstance(self._node_labels, bytes) else None
        if getattr(self, "_tree_device", "cpu") == "gpu":
            return self._traverse_metal(X, check_input, operation, labels, payload)
        # Ordinary arrays can go straight to the fused validation/traversal
        # kernel. Other containers still receive sklearn's feature-name checks.
        if (
            native_predict is not None and type(X) is np.ndarray and X.ndim == 2 and X.shape[0] > 0
            and X.shape[1] == self.n_features_in_ and X.dtype.kind in "buif"
            and not hasattr(self, "feature_names_in_")
        ):
            if X.dtype not in (np.float32, np.float64) or not (X.flags.c_contiguous and X.flags.aligned):
                X = np.require(X, dtype=np.float32, requirements=["C", "A"])
            plan = None
            if native_prepare_query is not None:
                node_count = self.tree_.node_count
                if node_count >= 16:
                    plan = getattr(self, "_cpu_plan", None)
                    if plan is None and (len(X) >= 64 or node_count <= 2 * len(X)):
                        values = self._node_labels if isinstance(self._node_labels, bytes) else None
                        plan = native_prepare_query(self.tree_._packed, values, self.n_features_in_)
                        if plan is not None:
                            self._cpu_plan = plan
            if plan is not None:
                raw = native_predict(X, self.tree_._packed, payload, check_input, X.dtype == np.float64, plan)
            else:
                raw = native_predict(X, self.tree_._packed, payload, check_input, X.dtype == np.float64)
            if raw is not None:
                self._note_cpu_query(operation, X.shape)
                if payload is not None:
                    return np.frombuffer(raw, dtype=self.classes_.dtype)
                leaves = np.frombuffer(raw, dtype=np.intp)
                return self._node_labels[leaves] if labels else leaves
            # A nonfinite coordinate takes sklearn's ordinary error path.
        if not check_input and type(X) is np.ndarray and X.ndim == 2:
            X = validate_data(self, X, reset=False, skip_check_array=True)
        else:
            X = validate_data(self, X, reset=False, dtype=np.float32, order="C", accept_sparse=False)
        X = np.require(X, dtype=np.float32, requirements=["C", "A"])
        self._note_cpu_query(operation, X.shape)
        leaves = self.tree_.apply(X)
        if payload is not None:
            return np.frombuffer(payload, dtype=self.classes_.dtype)[leaves]
        return self._node_labels[leaves] if labels else leaves

    def predict(self, X, check_input=True):
        """Return the most frequent class in the leaf reached by each row."""
        return self._traverse(X, check_input, "predict", labels=True)

    def predict_proba(self, X, check_input=True):
        """Return the weighted class fractions in each query row's leaf."""
        leaves = self._traverse(X, check_input, "predict_proba")
        return self.tree_.value[leaves, 0, :]

    def apply(self, X, check_input=True):
        """Return the leaf node index for each query row."""
        return self._traverse(X, check_input, "apply")

    def decision_path(self, X, check_input=True):
        """Return a CSR indicator matrix of the nodes visited by each row."""
        leaves = self._traverse(X, check_input, "decision_path")
        return self.tree_.decision_path_from_leaves(leaves)

    def cost_complexity_pruning_path(self, X, y, sample_weight=None):
        """Return effective alphas and total leaf impurities along the pruning path."""
        model = clone(self).set_params(ccp_alpha=0.0).fit(X, y, sample_weight=sample_weight)
        alphas, impurities = model.tree_.prune(None)
        return Bunch(ccp_alphas=alphas, impurities=impurities)
