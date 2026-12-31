"""MLX kernels: the array-level operations estimators are built from.

Private. Nothing here knows what an estimator is; everything takes and returns
arrays and typed plain-data objects.
"""

from __future__ import annotations

__all__ = ["NeighborIndex", "build_index", "resolve_blocks"]


def __getattr__(name):
    # Loading any other kernel module must not load the neighbor search.
    if name in __all__:
        from . import distance

        return getattr(distance, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
