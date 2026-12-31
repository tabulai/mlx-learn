"""Loading of the optional compiled extensions."""

from __future__ import annotations

import importlib
import warnings
from types import ModuleType

__all__ = ["load_extension"]


def load_extension(name: str, interface: int) -> ModuleType | None:
    """Import the extension ``name``, or return ``None`` where it was not built.

    ``interface`` is the version of the functions the caller expects. A binary built
    from other sources, as in an editable install that was updated but not rebuilt,
    counts as missing. A binary that exists but fails to load is an error.
    """
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return None
    if getattr(module, "INTERFACE", None) == interface:
        return module
    warnings.warn(
        f"{name} was built from a different version of mlx-learn and is not used. "
        "Reinstall mlx-learn to build it again.",
        RuntimeWarning,
        stacklevel=2,
    )
    return None
