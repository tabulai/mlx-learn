"""Shared neighbor-estimator machinery.

The neighbor estimators differ only in what they do with the indices they
get back, so everything up to and including ``kneighbors`` and
``radius_neighbors`` lives here.

The direct estimators use scikit-learn's public BaseEstimator and task mixins, with
matching constructors, parameters and tags. They support cloning, pipelines,
metadata routing and serialization without eagerly importing sklearn.neighbors.
They are not subclasses of its concrete neighbor classes: genuine isinstance
checks against a captured stock neighbor class intentionally differ. Stock
classes load only for uncommon parameter validation or an explicitly permitted
capability fallback. Patched twins additionally
inherit the original stock classes because patching already imports them.

Layer 1 never calls that fallback. ``_mlxlearn_allow_fallback`` is ``False`` here,
so a capability mismatch raises. Layer 2 flips the flag to permit an original
sklearn delegate on capability mismatches; owned numerical search is unchanged.
"""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from sklearn import get_config as get_sklearn_config

from .._common.arrays import NUMPY_FLOAT
from .._common.base import BackendMixin, mlx_guard
from .._common.config import get_config, get_tuning
from .._common.diagnostics import record_event
from .._common.labels import encode_labels
from .._common.preparation import prepare_float32, record_columns
from .._common.validation import (
    check_is_fitted,
    matrix_shape,
    plain_values,
    require_dense,
    require_supported_params,
    validate_data,
)
from .._kernels.distance import build_index
from .._kernels.radius import prefer_integer_host_storage
from .._kernels.radius_router import METAL_MAX_FEATURES
from ..exceptions import CapabilityError, UnsupportedInputError, UnsupportedParameterError
from ._stock import capability_reason, stock_model, stock_query

__all__ = ["MLXNeighborsMixin", "MLXRadiusMixin", "SUPPORTED_METRICS"]

#: Metrics whose squared-distance form is exactly what the blocked Gram kernel
#: computes. Anything else is a capability mismatch, not an approximation
#: opportunity: returning Euclidean results for a Manhattan request would be a
#: wrong answer delivered quickly.
SUPPORTED_METRICS = ("euclidean", "l2", "minkowski")

_SUPPORTED_ALGORITHMS = ("auto", "brute")

_STOCK_NEIGHBORS = {}


def _register_sklearn_neighbor_class(name, original):
    """Capture originals before the patching layer rebinds public sklearn names."""
    _STOCK_NEIGHBORS.setdefault(name, original)


def _stock_neighbor_class(name):
    if name not in _STOCK_NEIGHBORS:
        from importlib import import_module

        original = getattr(import_module("sklearn.neighbors"), name)
        if issubclass(original, MLXNeighborsMixin):
            raise RuntimeError("The original sklearn neighbor class was not captured before patching")
        _STOCK_NEIGHBORS[name] = original
    return _STOCK_NEIGHBORS[name]


class _ParameterConstraints:
    """Retain sklearn's version-specific constraints without eager tree imports."""

    def __get__(self, instance, owner):
        return _stock_neighbor_class(owner._sklearn_class_name)._parameter_constraints


_DEFAULT_PARAMETER_CONSTRAINTS = _ParameterConstraints()


class MLXNeighborsMixin(BackendMixin):
    """``fit`` and ``kneighbors`` for the MLX brute-force neighbor path."""

    _parameter_constraints = _DEFAULT_PARAMETER_CONSTRAINTS

    def _validate_params(self):
        # Extensions can replace the private constraints on an instance or any
        # class in its MRO, including after construction. Only the exact default
        # descriptor justifies the stock-valid whitelist; never cache this check.
        if "_parameter_constraints" in self.__dict__:
            return super()._validate_params()
        for cls in type(self).__mro__:
            if "_parameter_constraints" in cls.__dict__:
                if cls.__dict__["_parameter_constraints"] is not _DEFAULT_PARAMETER_CONSTRAINTS:
                    return super()._validate_params()
                break
        # Accept only forms known to satisfy sklearn's constraints. Other
        # values use its own validator, preserving version-specific errors.
        weights = getattr(self, "weights", "uniform")
        radius = getattr(self, "radius", None)
        outlier_label = getattr(self, "outlier_label", None)
        if (
            (self.n_neighbors is None or isinstance(self.n_neighbors, Integral) and self.n_neighbors >= 1)
            and isinstance(self.algorithm, str) and self.algorithm in {"auto", "brute", "kd_tree", "ball_tree"}
            and isinstance(self.leaf_size, Integral) and self.leaf_size >= 1
            and (self.p is None or isinstance(self.p, Real) and self.p > 0)
            and isinstance(self.metric, str) and self.metric in SUPPORTED_METRICS
            and (self.metric_params is None or isinstance(self.metric_params, dict))
            and (self.n_jobs is None or isinstance(self.n_jobs, Integral))
            and isinstance(weights, str) and weights in {"uniform", "distance"}
            and (radius is None or isinstance(radius, Real) and radius >= 0)
            and (outlier_label is None or isinstance(outlier_label, (Integral, str)))
        ):
            return
        return super()._validate_params()

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = self._mlxlearn_allow_fallback
        tags.input_tags.pairwise = self.metric == "precomputed"
        tags.input_tags.positive_only = tags.input_tags.pairwise
        tags.input_tags.allow_nan = self.metric == "nan_euclidean"
        tags.target_tags.multi_output = self._mlxlearn_allow_fallback
        if tags.classifier_tags is not None:
            tags.classifier_tags.multi_label = self._mlxlearn_allow_fallback
        return tags

    def _forget_fit(self):
        """Drop what belongs to an earlier fit alone, also if this one changes backend or fails."""
        self._clear_backend()
        for name in ("_knn_policy_", "_knn_query_state_", "_y_device_", "_y_checked_", "_sklearn_model_"):
            self.__dict__.pop(name, None)

    def _fit_sklearn(self, X, y=None):
        model = _stock_neighbor_class(self._sklearn_class_name)(**self.get_params(deep=False))
        model.fit(X, y)
        self.__dict__.pop("_index_", None)
        self.__dict__.update(model.__dict__)
        self._sklearn_model_ = model
        self._set_backend("sklearn")
        return self

    def _sklearn_delegate(self):
        model = self.__dict__.get("_sklearn_model_")
        if model is None:
            model = self._knn_query_state_.get("fallback")
        if model is None:
            # Old sklearn-fitted pickles stored the stock fitted attributes on
            # this object, as does code that sets them by hand. Recover their
            # behavior without refitting.
            model = _stock_neighbor_class(self._sklearn_class_name)(**self.get_params(deep=False))
            model.__dict__.update({key: value for key, value in self.__dict__.items()
                                   if key not in {"_index_", "_knn_query_state_", "_sklearn_model_"}})
            self._knn_query_state_["fallback"] = model
        # Parameter updates affect inference, but the fit backend stays sticky.
        model.set_params(**self.get_params(deep=False))
        return model

    @property
    def execution_policy_(self):
        if "_execution_backend_" not in self.__dict__:
            raise AttributeError("execution_policy_")
        return self.__dict__.get("_knn_policy_", "fixed")

    @property
    def last_query_backend_(self):
        backend = self.__dict__.get("_knn_query_state_", {}).get("backend")
        if "_execution_backend_" not in self.__dict__ or backend is None:
            raise AttributeError("last_query_backend_")
        return backend

    def _set_query_backend(self, backend):
        # Diagnostics and lazy search caches live inside fitted state; inference
        # does not add or replace estimator attributes (sklearn's contract).
        self.__dict__.setdefault("_knn_query_state_", {})["backend"] = backend

    def _set_backend(self, backend):
        super()._set_backend(backend)
        self._knn_query_state_ = {"backend": None}

    @property
    def _fit_X(self):
        # Upstream sklearn writes this attribute during fallback fits. On an
        # MLX fit, defer its independent host mirror until pickling or explicit
        # private-state access needs it.
        if "_fit_X" in self.__dict__:
            return self.__dict__["_fit_X"]
        index = self.__dict__.get("_index_")
        if index is None:
            raise AttributeError("_fit_X")
        return index.X

    @_fit_X.setter
    def _fit_X(self, value):
        self.__dict__["_fit_X"] = value

    # --------------------------------------------------------------- capability

    def _check_neighbors_capability(self, X, y=None):
        """Raise :class:`CapabilityError` for anything the MLX path cannot serve.

        Runs before ``validate_data``, so a float64 value that overflows float32
        is reported as a capability limit — which scikit-learn's float64 path can
        serve, and therefore which patched mode can fall back on — rather than as
        scikit-learn's generic post-conversion "contains infinity" ``ValueError``.
        """
        require_dense(X, estimator=type(self).__name__)
        if self._mlxlearn_allow_fallback and _is_fitted_search(X):
            raise UnsupportedInputError(
                f"{type(self).__name__} was given a {type(X).__name__} instead of an array.")
        prepared, finite = prepare_float32(X, scan=True)

        require_supported_params(
            {"algorithm": self.algorithm, "metric": self.metric},
            {"algorithm": _SUPPORTED_ALGORITHMS, "metric": SUPPORTED_METRICS},
            estimator=type(self).__name__,
        )

        # 'minkowski' is only Euclidean at p == 2. The ancestor short-circuited
        # this check whenever the metric was spelled 'euclidean' or 'l2' and then
        # ignored p entirely; here p is checked against the metric that will
        # actually be used.
        if self.metric == "minkowski" and self.p != 2:
            raise UnsupportedParameterError(
                f"{type(self).__name__} implements metric='minkowski' only at p=2 "
                f"(Euclidean) on the MLX path; got p={self.p!r}.",
                parameter="p",
                value=self.p,
            )

        # metric_params was accepted and silently ignored by the ancestor, so a
        # weighted-Minkowski request returned unweighted Euclidean answers with no
        # warning. Wrong answers are worse than a fallback.
        if getattr(self, "metric_params", None):
            raise UnsupportedParameterError(
                f"{type(self).__name__} does not implement metric_params on the MLX "
                f"path; got {self.metric_params!r}. mlxlearn will not ignore it and "
                "return unweighted Euclidean distances.",
                parameter="metric_params",
                value=self.metric_params,
            )

        if callable(getattr(self, "weights", None)):
            self._check_weights()

        if y is not None:
            y_arr = np.asarray(y)
            if y_arr.ndim > 1 and y_arr.shape[1] > 1:
                raise UnsupportedParameterError(
                    f"{type(self).__name__} supports single-output targets only on the "
                    f"MLX path; got y with shape {y_arr.shape}.",
                    parameter="y",
                    value=y_arr.shape,
                )
        return prepared, finite

    # --------------------------------------------------------------------- fit

    def _fit_neighbors(self, X, y=None, *, target: str | None = None):
        """Validate and own training data, deferring search preparation as needed.

        Validation and private storage are eager. Automatic host fits can defer
        device selection and GPU preparation until a query requires them.

        Parameters
        ----------
        target : {"classification", "regression"}, optional
            What ``y`` is. ``None`` means unsupervised and ``y`` is ignored.
            Passed through to scikit-learn's own validation so that a continuous
            target given to a classifier, a target containing NaN, and a missing
            ``y`` all produce scikit-learn's error rather than an ``IndexError``
            from somewhere further in.

        Returns
        -------
        str
            The chosen backend, or ``"sklearn"`` (Layer 2 only), in which case
            the caller must run scikit-learn's own ``fit``.
        """
        self._forget_fit()
        self._validate_params()
        automatic = get_config().device == "auto" and not get_tuning().force_backend
        prepared_X, finite_checked = X, False

        def check_capability():
            nonlocal prepared_X, finite_checked
            prepared_X, finite_checked = self._check_neighbors_capability(X, y)

        if automatic:
            # An owned host fit does not need a usable GPU yet. Capability
            # policy still runs before validation, but the real device probe
            # can wait until a validated workload actually needs GPU storage.
            try:
                check_capability()
            except CapabilityError as exc:
                return self._handle_capability_error(exc, "fit", shape=matrix_shape(X))
        else:
            backend = self._select_backend(
                "fit",
                capability_check=check_capability,
                shape=matrix_shape(X),
            )
            if backend == "sklearn":
                return "sklearn"

        y_checked = plain_values(y)
        if (_canonical_float32_matrix(prepared_X, finite_checked)
                and (target is None or _plain_target(y_checked, len(prepared_X)))):
            # Generic validation has nothing left to convert or to refuse, as for
            # queries. scikit-learn still resets the feature metadata.
            X_checked = validate_data(self, prepared_X, skip_check_array=True, reset=True)
        else:
            options = {} if target is None else {
                "y": y, "multi_output": False, "y_numeric": target == "regression"}
            X_checked = validate_data(
                self, prepared_X, accept_sparse=False, dtype=NUMPY_FLOAT, order="C",
                ensure_min_samples=1, ensure_all_finite=not finite_checked, reset=True, **options,
            )
            if target is not None:
                X_checked, y_checked = X_checked
        if target is not None:
            self._y_checked_ = encode_labels(y_checked) if target == "classification" else y_checked
        record_columns(self, X, prepared_X)

        if automatic:
            n_samples, n_features = X_checked.shape
            # At up to eight features auto radius queries run on the host for
            # every batch size. A later k-neighbor query can still select Metal.
            host_radius_fit = isinstance(self, MLXRadiusMixin) and (
                (self.algorithm == "auto" and n_features <= 8 and n_samples < 2**31)
                or prefer_integer_host_storage(X_checked))
            # Beyond the screen's width limit both automatic searches use the host.
            if (n_features > METAL_MAX_FEATURES or host_radius_fit
                    or (n_samples <= 2048 and n_features <= 64)
                    or (n_samples <= 16384 and n_features <= 32)):
                backend = "cpu"
                gpu_available = None
                record_event(type(self).__name__, "fit", backend,
                             reason="auto-fit-storage", shape=X_checked.shape)
            else:
                backend = self._select_backend("fit", shape=X_checked.shape)
                gpu_available = backend == "mlx"
        else:
            gpu_available = backend == "mlx"

        with mlx_guard(type(self).__name__, "fit"):
            # A checked wide-float cast already allocated private contiguous
            # storage. Transfer it when validation returned that same buffer;
            # ordinary float32/user containers still require an owned copy.
            owns_cast = finite_checked and prepared_X is not X and X_checked is prepared_X
            self._index_ = build_index(
                X_checked, backend=backend, _owned=owns_cast,
                _auto=automatic, _gpu_available=gpu_available,
            )

        self.n_samples_fit_ = int(X_checked.shape[0])
        self.effective_metric_ = "euclidean"
        self.effective_metric_params_ = {}
        # Preserve the state sklearn's brute-force path reads, including the
        # float32 compatibility mirror, for private readers and old pickles.
        self._fit_method = "brute"
        self.__dict__.pop("_fit_X", None)
        self._tree = None
        self._set_backend(backend)
        self._knn_policy_ = "auto" if automatic else "fixed"
        if self._mlxlearn_allow_fallback:
            # A patched query delegated to scikit-learn is answered by a stock
            # twin configured as this fit was (sklearn's fit-time parameters do
            # not follow later set_params calls).
            self._stock_fit_params_ = {name: value for name, value in vars(self).items()
                                       if name[0] != "_" and name[-1] != "_"}
        return backend

    # -------------------------------------------------------------- kneighbors

    def kneighbors(self, X=None, n_neighbors=None, return_distance=True):
        """Find the k nearest neighbors of each point.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features), default=None
            Query points. ``None`` means "the training data", and each point's own
            index is excluded from its neighbors.
        n_neighbors : int, default=None
            Defaults to the estimator's ``n_neighbors``.
        return_distance : bool, default=True
            Whether to return distances alongside indices.

        Returns
        -------
        neigh_dist : ndarray of shape (n_queries, n_neighbors)
            Euclidean distances, float64, ascending. Only when
            ``return_distance=True``.
        neigh_ind : ndarray of shape (n_queries, n_neighbors)
            Training indices, int64, ordered by ``(distance, index)``.
        """
        check_is_fitted(self)
        if self._fitted_backend("kneighbors") == "sklearn":
            self._note_inference("kneighbors")
            self._set_query_backend("sklearn")
            return self._sklearn_delegate().kneighbors(X, n_neighbors, return_distance)

        try:
            Q, k, query_is_train = self._prepare_neighbor_query(X, n_neighbors)
        except CapabilityError as error:
            twin, X = self._stock_for_query("kneighbors", X, error)
            return twin.kneighbors(X, n_neighbors, return_distance)
        with mlx_guard(type(self).__name__, "kneighbors"):
            dist, idx = self._index_.query(
                Q, k, return_distance=return_distance, exclude_self=query_is_train
            )
        self._record_neighbor_query("kneighbors", Q.shape)
        return (dist, idx) if return_distance else idx

    def kneighbors_graph(self, X=None, n_neighbors=None, mode="connectivity"):
        """Return the CSR graph of selected neighbors, excluding self for X=None."""
        check_is_fitted(self)
        if mode not in ("connectivity", "distance"):
            raise ValueError('Unsupported mode, must be one of "connectivity", '
                             f'or "distance" but got "{mode}" instead')
        if mode == "distance":
            distances, indices = self.kneighbors(X, n_neighbors, return_distance=True)
            values = distances.ravel()
        else:
            indices = self.kneighbors(X, n_neighbors, return_distance=False)
            values = np.ones(indices.size)
        from scipy import sparse

        count, k = indices.shape
        indptr = np.arange(0, indices.size + 1, k)
        constructor = (sparse.csr_array if get_sklearn_config().get("sparse_interface") == "sparray"
                       else sparse.csr_matrix)
        return constructor((values, indices.ravel(), indptr), shape=(count, self.n_samples_fit_))

    def _prepare_neighbor_query(self, X, n_neighbors=None):
        """Validate once before either public or device-resident inference."""
        query_is_train = X is None
        k = self._resolve_n_neighbors(n_neighbors, query_is_train)
        if query_is_train:
            Q = self._index_.training_data
        else:
            require_dense(X, estimator=type(self).__name__, operation="kneighbors")
            Q = _validate_neighbor_query(self, X)
        return Q, k, query_is_train

    def _stock_for_query(self, operation, X, error):
        """A patched estimator's scikit-learn twin and the query to give it.

        For a query outside the owned search, such as a sparse one. A direct
        estimator raises ``error``, as does ``fallback_policy="raise"``.
        """
        try:
            self._handle_capability_error(error, operation, shape=matrix_shape(X))
        finally:
            del error  # its traceback refers to this frame, and so to the query
        self._set_query_backend("sklearn")
        return stock_model(self), stock_query(X)

    def _check_weights(self):
        """Raise for ``weights`` set after the fit that the owned vote does not know."""
        weights = self.weights
        if callable(weights):
            raise UnsupportedParameterError(
                f"{type(self).__name__} does not implement a callable weights "
                "function on the MLX path.", parameter="weights", value=weights)
        if weights not in (None, "uniform", "distance"):
            raise ValueError("weights not recognized: should be 'uniform' or 'distance', "
                             f"got {weights!r}")

    def _record_neighbor_query(self, operation, shape):
        backend = self._index_.last_query_backend
        self._set_query_backend(backend)
        if self.execution_policy_ == "auto":
            record_event(type(self).__name__, operation, backend,
                         reason="auto-query", shape=shape, fallback=backend == "sklearn")
        else:
            self._note_inference(operation, shape=shape)

    def _resolve_n_neighbors(self, n_neighbors, query_is_train: bool) -> int:
        """Validate ``n_neighbors`` with scikit-learn's exact error messages."""
        if n_neighbors is None:
            n_neighbors = self.n_neighbors
        if not isinstance(n_neighbors, Integral):
            raise TypeError(
                f"n_neighbors does not take {type(n_neighbors)} value, "
                "enter integer value"
            )
        if n_neighbors <= 0:
            raise ValueError(f"Expected n_neighbors > 0. Got {n_neighbors}")

        n_samples_fit = self.n_samples_fit_
        limit = n_samples_fit - int(query_is_train)
        if n_neighbors > limit:
            inequality = "n_neighbors < n_samples_fit" if query_is_train else (
                "n_neighbors <= n_samples_fit"
            )
            raise ValueError(
                f"Expected {inequality}, but n_neighbors = {n_neighbors}, "
                f"n_samples_fit = {n_samples_fit}"
            )
        return int(n_neighbors)

    # ------------------------------------------------------------------ helpers

    def _query_indices(self, X, *, need_distance: bool):
        """One neighbor-acquisition path for ``predict`` and ``predict_proba``.

        The ancestor had three — a prefix-cached ordered query for small k, an
        unordered query for large k, and a distance-returning query for
        ``weights='distance'`` — with nothing asserting they agreed on the
        candidate set. One path cannot disagree with itself.
        """
        if need_distance:
            return self.kneighbors(X, return_distance=True)
        return None, self.kneighbors(X, return_distance=False)

    def __getstate__(self):
        # Encoded labels remain in _y; device copies can be rebuilt lazily, just
        # like the search index, without embedding GPU buffers in the pickle.
        # Copy first: BackendMixin may return the live __dict__ itself.
        state = dict(super().__getstate__())
        state.pop("_y_device_", None)
        # The mirrored stock state is sufficient to recover fallback inference.
        # Do not serialize a second estimator or rely on its public binding
        # remaining unchanged while sklearn is patched.
        state.pop("_sklearn_model_", None)
        if "_knn_query_state_" in state:
            state["_knn_query_state_"] = {
                "backend": state["_knn_query_state_"].get("backend")
            }
        index = state.get("_index_")
        if index is not None and "_fit_X" not in state and index._host_X is not None:
            # A mirror that was handed out may have been edited. An untouched one
            # equals the training matrix, which the index stores.
            state["_fit_X"] = index.X
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        # Older fitted estimators predate per-query diagnostics.
        if "_execution_backend_" in self.__dict__:
            self.__dict__.setdefault("_knn_query_state_", {"backend": None})


class MLXRadiusMixin:
    """``radius_neighbors`` and ``radius_neighbors_graph`` on the owned engines.

    Kept off :class:`MLXNeighborsMixin` so :class:`KNeighborsClassifier` and
    :class:`KNeighborsRegressor` do not grow a method scikit-learn's k-neighbor
    estimators do not have. :class:`NearestNeighbors` and the radius estimators
    opt in.

    Neighbor sets are exact for the float32 training and query coordinates:
    a row is returned iff its exact squared distance is at most
    ``fl64(radius ** 2)`` on every owned engine. Patched estimators delegate
    unsupported calls to scikit-learn. The router can also select a faster
    scikit-learn brute search with proven exact
    membership. An explicitly forced stock route also delegates the whole call.
    """

    def _radius_parts(self, X, radius, *, need_distance, sort_results, operation, raw=False,
                      ordered=True):
        """Return ``(parts, None)`` from the owned engines, or ``(None, (kind, reason))``.

        ``kind`` is ``"capability"`` when the call uses something the owned
        engines do not implement (patched layer only), or ``"router"`` when the
        state-free router predicts that scikit-learn is faster.
        """
        from .._kernels.radius import StockRoute

        patched = self._mlxlearn_allow_fallback
        value = self.radius if radius is None else radius
        if patched:
            reason = capability_reason(self, X, value)
            if reason is not None:
                return None, ("capability", reason)
        query_is_train = X is None
        if query_is_train:
            Q = self._index_.training_data
        else:
            from scipy import sparse

            if sparse.issparse(X):
                # Layer 1 densifies sparse queries, as its radius methods did
                # before they were accelerated.
                X = X.toarray()
            try:
                Q = _validate_neighbor_query(self, X)
            except CapabilityError:
                if patched:
                    return None, ("capability", "query values outside float32")
                raise
        with mlx_guard(type(self).__name__, operation):
            try:
                parts = self._index_.query_radius_csr(
                    Q, value, need_distance=need_distance, exclude_self=query_is_train,
                    sort_results=sort_results, algorithm=self.algorithm, n_jobs=self.n_jobs,
                    patched=patched, raw=raw, ordered=ordered,
                )
            except StockRoute as stock:
                return None, ("router", stock.reason)
        self._record_neighbor_query(operation, Q.shape)
        return parts, None

    def _radius_stock(self, operation, stock):
        """The fitted stock twin for a delegated call, honoring ``fallback_policy``.

        Capability delegations are fallbacks: ``"raise"`` refuses them and
        ``"warn"`` warns. Router delegations are ordinary dispatch.
        """
        kind, reason = stock
        name = type(self).__name__
        if kind == "capability":
            policy = get_config().fallback_policy
            if policy == "raise":
                record_event(name, operation, "sklearn", reason=f"radius: {reason}",
                             fallback=True)
                raise CapabilityError(
                    f"{name}.{operation}: {reason} is not implemented on the MLX path, and "
                    "fallback_policy='raise' is set, so mlxlearn did not hand this call to "
                    "scikit-learn. Set fallback_policy='warn' or 'silent' to allow it.",
                    reason="radius-" + reason.replace(" ", "-"),
                )
            record_event(name, operation, "sklearn", reason=f"radius: {reason}",
                         fallback=True, warn=True)
        else:
            record_event(name, operation, "sklearn", reason=f"radius: {reason}")
        self._set_query_backend("sklearn")
        return stock_model(self)

    def radius_neighbors(self, X=None, radius=None, return_distance=True, sort_results=False):
        """Find every training row within ``radius`` of each query.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features), default=None
            Query points. ``None`` means "the training data", and each point's
            own index is excluded from its neighbors (duplicates are kept).
        radius : float, default=None
            Inclusive Euclidean radius. Defaults to the estimator's ``radius``.
        return_distance : bool, default=True
            Whether to return distances alongside indices.
        sort_results : bool, default=False
            If True, each row is ordered by distance, then training index.
            ``True`` with ``return_distance=False`` is an error, matching
            scikit-learn. Otherwise rows hold ascending training indices.

        Returns
        -------
        neigh_dist : ndarray of shape (n_queries,) of arrays
            Euclidean distances, float64. Only when ``return_distance=True``.
        neigh_ind : ndarray of shape (n_queries,) of arrays
            Training indices, int64.
        """
        check_is_fitted(self)
        if self._fitted_backend("radius_neighbors") == "sklearn":
            self._note_inference("radius_neighbors")
            self._set_query_backend("sklearn")
            return self._sklearn_delegate().radius_neighbors(
                X, radius, return_distance, sort_results
            )
        if sort_results and not return_distance:
            raise ValueError("return_distance must be True if sort_results is True.")
        parts, stock = self._radius_parts(X, radius, need_distance=return_distance,
                                          sort_results=sort_results,
                                          operation="radius_neighbors")
        if stock is not None:
            return self._radius_stock("radius_neighbors", stock).radius_neighbors(
                stock_query(X), radius, return_distance, sort_results)
        from .._kernels.radius_result import to_ragged

        return to_ragged(parts, return_distance=return_distance)

    def radius_neighbors_graph(self, X=None, radius=None, mode="connectivity", sort_results=False):
        """Return the CSR graph of neighbors within ``radius``, excluding self for X=None."""
        check_is_fitted(self)
        if self._fitted_backend("radius_neighbors") == "sklearn":
            self._note_inference("radius_neighbors")
            self._set_query_backend("sklearn")
            return self._sklearn_delegate().radius_neighbors_graph(X, radius, mode, sort_results)
        if mode not in ("connectivity", "distance"):
            raise ValueError('Unsupported mode, must be one of "connectivity", '
                             f'or "distance" but got "{mode}" instead')
        distance = mode == "distance"
        parts, stock = self._radius_parts(X, radius, need_distance=distance,
                                          sort_results=distance and sort_results,
                                          operation="radius_neighbors_graph")
        if stock is not None:
            return self._radius_stock("radius_neighbors_graph", stock).radius_neighbors_graph(
                stock_query(X), radius, mode, sort_results)
        from .._kernels.radius_result import to_graph

        return to_graph(parts, self.n_samples_fit_, mode=mode)


def _is_fitted_search(X):
    """Whether ``X`` is a tree or a fitted neighbors model, which scikit-learn's ``fit`` also takes."""
    return not isinstance(X, np.ndarray) and (hasattr(X, "query_radius") or hasattr(X, "n_samples_fit_"))


def _canonical_float32_matrix(X, finite=False):
    return (type(X) is np.ndarray and X.dtype == NUMPY_FLOAT and X.dtype.metadata is None
            and X.ndim == 2 and X.shape[0] > 0 and X.shape[1] > 0
            and X.flags.c_contiguous and (finite or np.isfinite(X).all()))


def _plain_target(y, rows):
    """Whether scikit-learn's validation returns the values of ``y`` unchanged."""
    return (type(y) is np.ndarray and y.ndim == 1 and len(y) == rows and y.dtype.isnative
            and (y.dtype.kind in "iub" or (y.dtype.kind == "f" and np.isfinite(y).all())))


def _validate_neighbor_query(estimator, X):
    """Check an already canonical array without repeating generic conversion.

    A native float32 matrix in C order, with two nonempty dimensions and finite
    coordinates, satisfies every array requirement of the query boundary; so
    does a checked cast of a wider float array or a DataFrame. sklearn still
    reports feature names and a wrong feature count. All other inputs keep its
    ordinary conversion, validation and error messages.
    """
    canonical = _canonical_float32_matrix(X)
    prepared, finite = (X, True) if canonical else prepare_float32(X, scan=True)
    if canonical or (finite and prepared is not X and prepared.ndim == 2 and prepared.size):
        # A checked cast is a private canonical matrix: nothing is left to scan.
        if (type(X) is not np.ndarray or prepared.shape[1] != estimator.n_features_in_
                or hasattr(estimator, "feature_names_in_")):
            validate_data(estimator, X, skip_check_array=True, reset=False)
        return prepared
    return validate_data(
        estimator, prepared, accept_sparse=False, dtype=NUMPY_FLOAT, order="C",
        ensure_all_finite=not finite, reset=False,
    )


def compute_weights(dist: np.ndarray | None, weights) -> np.ndarray | None:
    """Turn neighbor distances into per-neighbor weights.

    Reimplements the ~15 lines of ``sklearn.neighbors._base._get_weights`` that
    mlxlearn needs, rather than importing a private symbol whose rename in any
    scikit-learn release would make the module unimportable.

    ``'distance'`` weighting is ``1/d``. A query that coincides exactly with a
    training point would give that neighbor infinite weight, so — matching
    scikit-learn — any row containing a zero distance is replaced by the 0/1
    indicator of its zero entries: coincident points get all the weight and every
    other neighbor gets none.
    """
    if weights in (None, "uniform"):
        return None
    if weights != "distance":
        raise ValueError(f"weights not recognized: should be 'uniform' or 'distance', got {weights!r}")
    if dist is None:
        raise ValueError("weights='distance' requires neighbor distances.")

    with np.errstate(divide="ignore"):
        w = 1.0 / np.asarray(dist, dtype=np.float64)

    coincident = np.isinf(w)
    rows_with_coincident = np.any(coincident, axis=1)
    if np.any(rows_with_coincident):
        w[rows_with_coincident] = coincident[rows_with_coincident].astype(np.float64)

    if np.any(np.all(w == 0, axis=1)):
        raise ValueError(
            "All neighbors of some sample are getting zero weights. Please modify "
            "'weights' to avoid this case if you are using a user-defined function."
        )
    return w
