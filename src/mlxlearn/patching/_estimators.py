"""Layer 2 estimator classes: Layer 1, plus permission to fall back.

The classes enable capability fallback while reusing Layer 1 numerical work.
Neighbor twins also inherit the original stock class to preserve captured-class
identity checks and sklearn's graph helpers. Patching already imports those
classes; direct neighbor estimators avoid that dependency until it is needed.

A Layer 1 estimator raises when it cannot serve a request, because a library that
quietly does something other than what was asked is worse than one that says no.
A Layer 2 estimator, installed by :func:`~mlxlearn.patch_sklearn` into
scikit-learn's own namespace, is standing in for a class the user never chose,
so raising would break working code; for *capability* mismatches it hands the
work to scikit-learn instead. The whole difference is
``_mlxlearn_allow_fallback``, read by the backend-selection policy.

What this flag does **not** do is make failures disappear. An unexpected MLX error
still raises under every policy, because rerunning a crash on scikit-learn turns a
bug into a silent success and guarantees nobody ever fixes it.

These are real module-level classes rather than ones synthesized with ``type()``
so that a fitted model pickles. ``__name__`` is set to the scikit-learn name so
that ``repr`` reads ``SVC(C=1.0)`` and not ``PatchedSVC(C=1.0)``; ``__qualname__``
is left alone, because that is what :mod:`pickle` looks up.
"""

from __future__ import annotations

import sys

from sklearn.neighbors import KNeighborsClassifier as _StockKNeighborsClassifier
from sklearn.neighbors import KNeighborsRegressor as _StockKNeighborsRegressor
from sklearn.neighbors import NearestNeighbors as _StockNearestNeighbors
from sklearn.neighbors import RadiusNeighborsClassifier as _StockRadiusNeighborsClassifier
from sklearn.neighbors import RadiusNeighborsRegressor as _StockRadiusNeighborsRegressor

from ..decomposition import PCA as _PCA
from ..linear_model import LogisticRegression as _LogisticRegression
from ..neighbors import KNeighborsClassifier as _KNeighborsClassifier
from ..neighbors import KNeighborsRegressor as _KNeighborsRegressor
from ..neighbors import NearestNeighbors as _NearestNeighbors
from ..neighbors import RadiusNeighborsClassifier as _RadiusNeighborsClassifier
from ..neighbors import RadiusNeighborsRegressor as _RadiusNeighborsRegressor
from ..neighbors._base import _register_sklearn_neighbor_class
from ..svm import SVC as _SVC

# Keep these names available for pickles made before linear models had their own module.
from ._linear import ElasticNet, Lasso, LinearRegression, Ridge
from ._registry import _patched

__all__ = [
    "NearestNeighbors",
    "KNeighborsClassifier",
    "KNeighborsRegressor",
    "RadiusNeighborsClassifier",
    "RadiusNeighborsRegressor",
    "ElasticNet",
    "Lasso",
    "LinearRegression",
    "LogisticRegression",
    "Ridge",
    "PCA",
    "SVC",
]

# Patching already loads sklearn.neighbors. Retain genuine stock inheritance
# here so captured-class checks and sklearn's graph helpers still recognize
# patched estimators, without imposing that import on the direct interface.
for _name, _original in (
    ("NearestNeighbors", _StockNearestNeighbors),
    ("KNeighborsClassifier", _StockKNeighborsClassifier),
    ("KNeighborsRegressor", _StockKNeighborsRegressor),
    ("RadiusNeighborsClassifier", _StockRadiusNeighborsClassifier),
    ("RadiusNeighborsRegressor", _StockRadiusNeighborsRegressor),
):
    _register_sklearn_neighbor_class(_name, _original)


#: scikit-learn modules that compare the distances of a search, or the data it holds, with
#: float64 values of their own. A search of float32 coordinates makes their results wrong.
_NEED_FLOAT64 = frozenset({"sklearn.feature_selection._mutual_info", "sklearn.manifold._locally_linear"})


@_patched
class NearestNeighbors(_NearestNeighbors, _StockNearestNeighbors):
    _mlxlearn_allow_fallback = True

    def fit(self, X, y=None):
        if sys._getframe(1).f_globals.get("__name__") in _NEED_FLOAT64:
            self._forget_fit()
            self._backend_event("fit", "sklearn", reason="float64-caller")
            return self._fit_sklearn(X, y)
        return super().fit(X, y)


@_patched
class KNeighborsClassifier(_KNeighborsClassifier, _StockKNeighborsClassifier):
    _mlxlearn_allow_fallback = True


@_patched
class KNeighborsRegressor(_KNeighborsRegressor, _StockKNeighborsRegressor):
    _mlxlearn_allow_fallback = True


@_patched
class RadiusNeighborsClassifier(_RadiusNeighborsClassifier, _StockRadiusNeighborsClassifier):
    _mlxlearn_allow_fallback = True


@_patched
class RadiusNeighborsRegressor(_RadiusNeighborsRegressor, _StockRadiusNeighborsRegressor):
    _mlxlearn_allow_fallback = True


@_patched
class LogisticRegression(_LogisticRegression):
    _mlxlearn_allow_fallback = True


@_patched
class PCA(_PCA):
    _mlxlearn_allow_fallback = True


@_patched
class SVC(_SVC):
    _mlxlearn_allow_fallback = True
