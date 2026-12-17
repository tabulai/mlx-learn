"""Decision trees for Apple Silicon."""

from typing import TYPE_CHECKING

from ._classification import DecisionTreeClassifier

if TYPE_CHECKING:
    from ._regression import DecisionTreeRegressor

__all__ = ["DecisionTreeClassifier", "DecisionTreeRegressor"]


def __getattr__(name: str):
    if name == "DecisionTreeRegressor":
        # The forest regression builder imports this package's tree structure.
        from ._regression import DecisionTreeRegressor

        globals()[name] = DecisionTreeRegressor
        return DecisionTreeRegressor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
