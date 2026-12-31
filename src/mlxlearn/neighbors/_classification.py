"""k-nearest-neighbors classification."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .._common.base import mlx_guard
from .._common.device import use_device
from .._common.validation import check_is_fitted
from ..exceptions import CapabilityError
from ._base import MLXNeighborsMixin, compute_weights

__all__ = ["KNeighborsClassifier"]


class KNeighborsClassifier(MLXNeighborsMixin, ClassifierMixin, BaseEstimator):
    """k-nearest-neighbors classifier, accelerated with MLX.

    A drop-in replacement for :class:`sklearn.neighbors.KNeighborsClassifier` for
    exact brute-force Euclidean search on dense, single-output data.
    Concrete sklearn neighbor subclass identity is preserved only by patched
    variants; direct instances expose their own ``kneighbors_graph`` method.

    Parameters
    ----------
    n_neighbors : int, default=5
    weights : {"uniform", "distance"}, default="uniform"
        A callable is not implemented on the MLX path.
    algorithm : {"auto", "brute"}, default="auto"
    leaf_size : int, default=30
        Accepted for signature compatibility; unused by brute-force search.
    p : float, default=2
    metric : {"euclidean", "l2", "minkowski"}, default="minkowski"
        ``"minkowski"`` at ``p=2`` only.
    metric_params : dict, default=None
        Not implemented; raises rather than being silently ignored.
    n_jobs : int, default=None
        Accepted and ignored.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    n_features_in_ : int
    n_samples_fit_ : int
    execution_backend_ : {"mlx", "cpu", "sklearn"}

    Notes
    -----
    Neighbors are ordered by true distance and then training index. A tied vote
    goes to the smallest class code, i.e. the class that sorts first in
    ``classes_``. scikit-learn may choose different members when equal-distance
    candidates cross the kth-neighbor boundary.

    ``weights="distance"`` gives a query that coincides exactly with training
    points all of its weight on those points, matching scikit-learn, rather than
    producing an infinity.

    Examples
    --------
    >>> import numpy as np
    >>> from mlxlearn.neighbors import KNeighborsClassifier
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array([0, 0, 1, 1])
    >>> clf = KNeighborsClassifier(n_neighbors=3).fit(X, y)
    >>> clf.predict([[1.1]])
    array([0])
    """

    _sklearn_class_name = "KNeighborsClassifier"

    def __init__(self, n_neighbors=5, *, weights="uniform", algorithm="auto", leaf_size=30,
                 p=2, metric="minkowski", metric_params=None, n_jobs=None):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.p = p
        self.metric = metric
        self.metric_params = metric_params
        self.n_jobs = n_jobs

    def fit(self, X, y):
        """Fit the classifier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        self : KNeighborsClassifier
        """
        if self._fit_neighbors(X, y, target="classification") == "sklearn":
            return self._fit_sklearn(X, y)

        self.classes_, self._y = self.__dict__.pop("_y_checked_")
        self.outputs_2d_ = False
        if self.execution_backend_ == "mlx":
            with mlx_guard(type(self).__name__, "fit"):
                self._ensure_device_targets()
        return self

    @property
    def _y_device_(self):
        return self.__dict__.get("_knn_query_state_", {}).get("targets")

    @_y_device_.setter
    def _y_device_(self, value):
        self._knn_query_state_["targets"] = value

    def _ensure_device_targets(self):
        """Upload encoded labels once per fit, rebuilding only after pickle."""
        import mlx.core as mx

        if getattr(self, "_y_device_", None) is None:
            with use_device("gpu"):
                self._y_device_ = mx.array(self._y, dtype=mx.int32)
                mx.eval(self._y_device_)
        return self._y_device_

    def _predict_owned(self, X, *, probabilities):
        """Search and vote where the policy puts the query, host or GPU."""
        operation = "predict_proba" if probabilities else "predict"
        try:
            self._check_weights()
            Q, k, query_is_train = self._prepare_neighbor_query(X)
        except CapabilityError as error:
            twin, X = self._stock_for_query(operation, X, error)
            return twin.predict_proba(X) if probabilities else twin.predict(X)
        policy = self._index_._query_policy(Q.shape[0], k, Q)
        with mlx_guard(type(self).__name__, operation):
            if policy[0] == "mlx":
                output = self._vote_on_device(Q, k, query_is_train, probabilities)
            else:
                output = self._vote(*self._index_.query(
                    Q, k, return_distance=self.weights == "distance",
                    exclude_self=query_is_train, _policy=policy,
                ), probabilities)
        self._record_neighbor_query(operation, Q.shape)
        return output if probabilities else self.classes_.take(output)

    def _vote(self, dist, idx, probabilities):
        """Class probabilities, or the codes of the winners, on the host."""
        weights = compute_weights(dist, self.weights)
        n_classes = len(self.classes_)
        output = np.empty((len(idx), n_classes) if probabilities else len(idx),
                          np.float64 if probabilities else np.intp)
        step = max(1, 2**22 // n_classes)
        for start in range(0, len(idx), step):
            block = slice(start, start + step)
            codes = self._y[idx[block]]
            votes = np.zeros((len(codes), n_classes), dtype=np.float64)
            np.add.at(votes, (np.arange(len(codes))[:, None], codes),
                      1.0 if weights is None else weights[block])
            output[block] = (votes / votes.sum(axis=1, keepdims=True) if probabilities
                             else votes.argmax(axis=1))
        return output

    def _vote_on_device(self, Q, k, query_is_train, probabilities):
        """Search and vote in one GPU graph, without moving the neighbors."""
        from mlxlearn_device._neighbors_votes import class_predictions, class_probabilities

        weighted = self.weights == "distance"
        with use_device("gpu"):
            fresh = []
            dist, idx = self._index_.query_device(
                Q, k, return_distance=weighted, exclude_self=query_is_train,
                _squared=True, _fresh=fresh,
            )
            aggregate = class_probabilities if probabilities else class_predictions
            result = aggregate(
                idx, self._ensure_device_targets(), len(self.classes_), distances=dist,
                squared_distances=True,
            )
            self._index_.device_index.publish(fresh, result, *((dist, idx) if weighted else ()))
        output = np.array(result, dtype=np.float64 if probabilities else np.intp)
        if weighted and len(output):
            idx = np.asarray(idx)
            rows, squared = self._index_.rows_outside_float32(Q, np.asarray(dist), idx)
            if len(rows):
                output[rows] = self._vote(np.sqrt(squared), idx[rows], probabilities)
        return output

    def predict(self, X):
        """Predict class labels.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)

        Returns
        -------
        y : ndarray of shape (n_queries,)
            Labels drawn from ``classes_``.
        """
        check_is_fitted(self)
        if self._fitted_backend("predict") == "sklearn":
            self._note_inference("predict")
            self._set_query_backend("sklearn")
            return self._sklearn_delegate().predict(X)

        return self._predict_owned(X, probabilities=False)

    def predict_proba(self, X):
        """Predict class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)

        Returns
        -------
        p : ndarray of shape (n_queries, n_classes)
            Rows sum to 1, float64, columns ordered by ``classes_``.
        """
        check_is_fitted(self)
        if self._fitted_backend("predict_proba") == "sklearn":
            self._note_inference("predict_proba")
            self._set_query_backend("sklearn")
            return self._sklearn_delegate().predict_proba(X)

        return self._predict_owned(X, probabilities=True)
