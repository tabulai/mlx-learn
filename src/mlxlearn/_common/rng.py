"""The seed a fit uses, resolved in one place.

A given ``random_state`` produces the same fit whichever device it runs on. An
estimator's own ``random_state`` wins over the library-level
``mlxlearn.set_config(random_state=...)``, and nothing here touches MLX's *global*
random state: ``mx.random.seed`` is process-global, so a library that called it
would reach into unrelated code running in the same process.
"""

from __future__ import annotations

import numpy as np

from .config import get_config

__all__ = ["resolve_seed"]

_SEED_MASK = 0xFFFF_FFFF


def resolve_seed(random_state: int | np.random.RandomState | np.random.Generator | None) -> int:
    """Resolve an estimator's ``random_state`` to a concrete 32-bit seed.

    ``None`` falls through to the library-level configuration, and only if that
    is also ``None`` is a nondeterministic seed drawn — and even then, only when
    ``deterministic=False``. Under the default ``deterministic=True``, a
    ``random_state`` of ``None`` resolves to 0, so that repeating a run repeats
    its result. That differs from scikit-learn, which draws from global entropy;
    the deviation is deliberate, documented, and switchable.
    """
    if isinstance(random_state, (int, np.integer)):
        return int(random_state) & _SEED_MASK
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(0, _SEED_MASK, dtype=np.int64)) & _SEED_MASK
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, _SEED_MASK)) & _SEED_MASK
    if random_state is not None:
        raise TypeError(
            "random_state must be an int, a numpy RandomState or Generator, or None; "
            f"got {type(random_state).__name__}."
        )

    config = get_config()
    if config.random_state is not None:
        return int(config.random_state) & _SEED_MASK
    if config.deterministic:
        return 0
    return int(np.random.SeedSequence().entropy) & _SEED_MASK  # type: ignore[arg-type]
