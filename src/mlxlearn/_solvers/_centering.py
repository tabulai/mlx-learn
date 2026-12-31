"""Center and weight dense designs for Ridge and coordinate descent."""

import numpy as np

from .._kernels.ridge_host import column_mean


def _mean(x, weights):
    """Center before summation if translation obscures the variation in a feature."""
    active = None if weights is None else np.flatnonzero(weights)
    count = len(x) if active is None else len(active)
    rows = np.arange(8) * (count - 1) // 7    # some twice if there are fewer
    probes = x[rows if active is None else active[rows]].astype(np.float64)
    translated = np.abs(probes[0]) > (1 << 16) * np.ptp(probes, axis=0)
    anchor = None
    if np.any(translated):
        anchor = np.where(translated, probes[0], 0.0)
        x = np.subtract(x, anchor, dtype=np.float64)
    mean = column_mean(x, weights)
    if mean is not None:
        return x, mean, anchor
    if weights is None:
        mean = x.mean(axis=0, dtype=np.float64)
    else:
        mean = (weights @ x) / weights.sum()
    return x, mean, anchor


def checked_center(x):
    # Each feature sum visits every row in IEEE float64. A finite sum proves
    # that this unweighted column contained no NaN or infinity. Overflow on
    # finite inputs goes back through sklearn's regular validation.
    with np.errstate(all="ignore"):
        centered = _mean(x, None)
    return centered if np.isfinite(centered[1]).all() else None


def _units_differ(x, offset, alpha):
    """Whether a row sample shows feature scales a binary32 Gram cannot resolve.

    Shifted diagonal entries that far apart make the Metal solvers slower than the
    host factorization, or put their certificate out of reach. Features far below
    the penalty do not matter.
    """
    # A failed attempt costs as much as the host factorization below 512 columns.
    # Wider fits try Metal unless the binary64 certificate is out of reach.
    if x.shape[1] >= 512 and x.dtype == np.float32:
        return False
    limit = 3e7 if x.shape[1] < 512 else 1e10
    step = max(1, len(x) // 32)  # every fit on the GPU pays for this estimate
    sample = x[::step].astype(np.float64)
    if offset is not None:
        sample -= offset
    energy = np.einsum("ij,ij->j", sample, sample)
    energy = energy[energy > 0] * step + alpha
    return energy.size > 0 and energy.max() / limit > energy.min()


def _working(x, offset, root):
    if offset is None:
        if root is None:
            return np.asarray(x, dtype=np.float64)
        return np.multiply(x, root[:, None], dtype=np.float64)
    out = np.subtract(x, offset, dtype=np.float64)
    if root is not None:
        out *= root[:, None]
    return out
