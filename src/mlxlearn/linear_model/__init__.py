"""Linear classifiers and regressors with Metal and host solvers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._coordinate_descent import ElasticNet, Lasso
from ._linear import LinearRegression
from ._ridge import Ridge

if TYPE_CHECKING:
    from ._logistic import LogisticRegression

__all__ = ["ElasticNet", "Lasso", "LinearRegression", "LogisticRegression", "Ridge"]



def __getattr__(name: str):
    if name == "LogisticRegression":
        from ._logistic import LogisticRegression

        globals()[name] = LogisticRegression
        return LogisticRegression
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
