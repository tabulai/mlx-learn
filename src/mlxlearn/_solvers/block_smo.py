"""Native hierarchical C-SVC optimization with double-precision certification.

Working-set decomposition follows the algorithmic idea described by Wen et al.
(ThunderSVM, JMLR 2018). The implementation
is independent: analytic float64 diagonals, float32 kernel rows, float64 optimizer
state, true pair-update budgets, and a reconstructed full KKT stopping test retain
mlxlearn's numerical contract. No upstream implementation code is incorporated.
"""

from __future__ import annotations

import numpy as np

from .._common.native import load_extension
from .smo import SMOConfig, SMOState, contiguous

_smo_block_native = load_extension(f"{__package__}._smo_block_native", 2)
#: Beyond this size the joint updates cost more than they save.
_WIDEST = 256


def available() -> bool:
    return _smo_block_native is not None


def all_finite(gram) -> bool:
    """One finiteness scan, for a Gram that several pairs then share."""
    if _smo_block_native is None:
        return bool(np.isfinite(gram).all())
    return _smo_block_native.all_finite(contiguous(gram, np.float32))


def _wide(rank) -> int:
    """Working-set size for a slow problem: room for every free coefficient and new ones."""
    return rank + 34 if rank is not None and rank + 34 <= _WIDEST else 0


def solve_c_svc(
    y, C, k_diag, fetch_rows, config: SMOConfig, *, gram=None, working_set_size=128, rank=None, span=None, start=None,
    samples=None,
) -> SMOState | None:
    """Solve with native local subproblems and one global update per subproblem.

    ``fetch_rows(indices)`` receives a Python list of row indices and returns a
    C-contiguous float32 matrix shaped ``(len(indices), len(y))``. Missing rows
    are batched and copied into an LRU as needed. The estimator reserves one
    working set of ``config.cache_rows`` for the callback and uses the remaining
    rows for the LRU. An explicitly requested working set always has room for
    its own rows. A supplied ``gram`` bypasses the row cache and callback.
    ``rank`` is the largest rank a centred kernel matrix can have, when known. An
    optimum then has at most ``rank + 1`` free coefficients, and a slow problem
    gets a working set that holds them all.
    ``span=(first, count, second)`` solves the pair whose ``count`` positive rows
    start at ``first`` and whose negative rows start at ``second`` of a larger
    Gram that :func:`all_finite` has already accepted.

    ``start`` is an ``alpha`` to continue from. Pair updates between unequal bounds can
    round a coefficient past its own, so the start is clipped.

    ``samples`` holds the rows behind a linear kernel, in two blocks.
    Gradients that decide on convergence then come from these float64 rows, which also
    replace the float32 entries where those no longer lead to the solution.

    ``max_iter`` counts pair updates, including a stalled attempted update, and the
    joint updates of all free coefficients in a working set that follow when pair
    updates alone make slow progress.
    Convergence requires a freshly reconstructed gradient on every sample; final
    residuals and rho also use a fresh gradient at exhausted/zero budgets. Where
    rounding in that gradient exceeds ``tol``, a violation within the rounding is
    accepted after repeated attempts. Any other numerical stall returns
    ``converged=False`` rather than weakening the tolerance.
    Fixed zero-width bounds are excluded from feasible-direction selection.
    """
    if _smo_block_native is None:
        return None
    labels, bounds, diagonal = (contiguous(x, np.float64) for x in (y, C, k_diag))
    alpha = np.zeros(labels.shape) if start is None else np.clip(start, 0.0, bounds)
    width = min(len(labels), int(working_set_size))
    retained = width
    if gram is not None:
        gram = contiguous(gram, np.float32)
    else:
        retained = min(len(labels), max(width, int(config.cache_rows) - width))
    rho, iterations, converged, gap = _smo_block_native.solve(
        labels, bounds, diagonal, alpha, gram, fetch_rows, float(config.tol), int(config.max_iter),
        width, float(config.tau), retained, _wide(rank), getattr(config, "stop", None), span or (0, 0, 0),
        *(() if samples is None else (contiguous(rows, np.float64) for rows in samples)),
    )
    return SMOState(alpha, rho, iterations, converged, gap)
