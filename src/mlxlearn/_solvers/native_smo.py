"""Optional native SMO: fused scans and updates, with double-precision state.

The full-Gram path enters native code once for the entire optimization. The
bounded row-cache path returns to Python only on a missing row, never for
working-set arithmetic. NumPy is used here only for buffer conversion and output
allocation; the optimizer has no NumPy C API dependency.
"""

from __future__ import annotations

import numpy as np

from .._common.native import load_extension
from .smo import SMOConfig, SMOState, contiguous

_smo_native = load_extension(f"{__package__}._smo_native", 2)


def available() -> bool:
    """Whether the optional native extension was built for this installation."""
    return _smo_native is not None


def solve_c_svc(y, C, k_diag, fetch_row, config: SMOConfig, *, gram=None, max_iter=None) -> SMOState | None:
    """Solve one binary C-SVC problem, or return ``None`` without the extension.

    ``gram`` optionally supplies the already budgeted dense float32 kernel
    matrix. Otherwise ``fetch_row(i)`` must return a contiguous float32 vector;
    the native LRU owns copies so callbacks may safely reuse a scratch buffer.
    The reported KKT violation is evaluated on the returned iterate, including
    zero and exhausted budgets. ``converged`` retains the existing convention:
    it is true only when an iteration's stopping test ran before budget expiry.
    With ``config.shrinking``, bound coordinates are provisionally screened;
    all gradients are reconstructed before convergence or a budgeted return.
    A violation within the rounding of that reconstruction then counts as
    converged after repeated attempts, as no iterate can do better.
    ``max_iter`` replaces the configured budget.
    """
    if _smo_native is None:
        return None
    labels, bounds, diagonal = (contiguous(x, np.float64) for x in (y, C, k_diag))
    alpha = np.empty(labels.shape, dtype=np.float64)
    if gram is not None:
        gram = contiguous(gram, np.float32)
    rho, n_iter, converged, violation = _smo_native.solve(
        labels, bounds, diagonal, alpha, gram, fetch_row,
        float(config.tol), int(config.max_iter if max_iter is None else max_iter), int(config.cache_rows),
        float(config.tau),
        bool(getattr(config, "shrinking", False)), getattr(config, "stop", None),
    )
    return SMOState(
        alpha=alpha, rho=rho, n_iter=n_iter, converged=converged,
        max_kkt_violation=violation,
    )
