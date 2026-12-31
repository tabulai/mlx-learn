"""Prediction shared by the linear models: scikit-learn's own, minus its input-validation overhead."""

from __future__ import annotations

import numpy as np

from .._common.arrays import apply_row
from .._common.base import BackendMixin, quiet_products
from .._common.config import get_config
from .._common.diagnostics import record_event
from .._common.threads import check_process, serialize_blas_after_fork
from .._common.validation import matrix_shape, plain_product

__all__ = ["LinearPredictor", "direct_scores", "note_prediction"]

def note_prediction(model, operation, X):
    """Record an inference call.

    A model whose ``coef_`` and ``intercept_`` were set by hand has no backend to
    record. scikit-learn predicts from it, and so do these estimators. After a refit
    that raised, the ``coef_`` and ``classes_`` of a classifier may belong to
    different fits, so it raises an error.
    """
    serialize_blas_after_fork()
    backend = getattr(model, "_execution_backend_", None)
    if backend is None:
        if getattr(model, "_fit_incomplete", False) and hasattr(model, "classes_"):
            model._fitted_backend(operation)  # raises
    elif get_config().diagnostics:
        record_event(type(model).__name__, operation, backend, reason="sticky", shape=matrix_shape(X),
                     fallback=backend == "sklearn")


def direct_scores(model, X):
    """``X @ coef_.T + intercept_`` where scikit-learn's validation can be skipped, or ``None``."""
    scores = plain_product(model, X, getattr(model, "coef_", None))
    return None if scores is None else apply_row(np.add, scores, model.intercept_)


class LinearPredictor(BackendMixin):
    """``predict`` for the linear regressors."""

    def predict(self, X):
        """Predict using the linear model.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)

        Returns
        -------
        y : ndarray of shape (n_queries,) or (n_queries, n_targets)
        """
        check_process(type(self).__name__)
        note_prediction(self, "predict", X)
        with quiet_products():
            scores = direct_scores(self, X)
            return super().predict(X) if scores is None else scores
