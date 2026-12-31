"""Row orders of mini-batch passes, drawn one pass ahead of the training that uses them."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .._common.native import load_extension
from .._common.threads import dispatch_lost, in_background


@lru_cache(maxsize=1)
def _native_permutation():
    """The extension's ``legacy_permutation``, or ``None`` where it was not built."""
    native = load_extension("mlxlearn._kernels._forest_cpu_native", 2)
    return None if native is None else native.legacy_permutation


def load_orders_in_background():
    """Overlap the optional extension's first import with Metal initialization.

    Only the importing thread touches the module loader. Row draws still
    happen at the usual point in training, with the same seeds and fallback.
    """
    if not dispatch_lost() and not _native_permutation.cache_info().currsize:
        return in_background(_native_permutation)
    return None


def row_order(seed, n):
    """``np.random.RandomState(seed).permutation(n)`` as int32."""
    native = _native_permutation()
    if native is None:
        return np.random.RandomState(seed).permutation(n).astype(np.int32)
    return np.frombuffer(native(seed, n), dtype=np.int32)


def pass_orders(seeds, n):
    """Yield the row order of each pass; a helper thread draws the next one meanwhile.

    NumPy would hold the GIL while it shuffles, so without the extension every
    order is drawn when its pass begins.
    """
    seeds = list(seeds)
    if len(seeds) == 1 or _native_permutation() is None:
        for seed in seeds:
            yield row_order(seed, n)
        return
    ahead = in_background(row_order, seeds[0], n)
    for seed in seeds[1:]:
        order, ahead = ahead(), in_background(row_order, seed, n)
        yield order
    yield ahead()
