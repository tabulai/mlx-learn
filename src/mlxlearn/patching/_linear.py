"""Patched least-squares and penalized regression estimators."""

from ..linear_model import ElasticNet as _ElasticNet
from ..linear_model import Lasso as _Lasso
from ..linear_model import LinearRegression as _LinearRegression
from ..linear_model import Ridge as _Ridge
from ._registry import _patched


@_patched
class ElasticNet(_ElasticNet):
    _mlxlearn_allow_fallback = True


@_patched
class Lasso(_Lasso):
    _mlxlearn_allow_fallback = True


@_patched
class LinearRegression(_LinearRegression):
    _mlxlearn_allow_fallback = True


@_patched
class Ridge(_Ridge):
    _mlxlearn_allow_fallback = True
