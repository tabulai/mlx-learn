"""Linear classifiers and regressors with Metal and host solvers."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._coordinate_descent import ElasticNet, Lasso
    from ._linear import LinearRegression
    from ._logistic import LogisticRegression
    from ._ridge import Ridge

__all__ = ["ElasticNet", "Lasso", "LinearRegression", "LogisticRegression", "Ridge"]

_MODULES = {
    "ElasticNet": "._coordinate_descent",
    "Lasso": "._coordinate_descent",
    "LinearRegression": "._linear",
    "LogisticRegression": "._logistic",
    "Ridge": "._ridge",
}


def __getattr__(name: str):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    estimator = getattr(import_module(_MODULES[name], __name__), name)
    globals()[name] = estimator
    return estimator


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
