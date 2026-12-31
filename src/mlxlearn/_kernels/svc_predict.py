"""Owned SVC inference data on the GPU with exact mutation checks at the host boundary.

Only immutable preparation is reused: original float32 support coordinates,
their resident centered representation, and their squared norms. Query results,
weights, and bias are never cached. Public support-vector/center mutations are
checked against the owned snapshots before a caller reuses this object.
"""

from __future__ import annotations

import numpy as np

from .._common.device import use_device
from . import svc_cpu
from .kernels import _block_rows, device_array, device_tile, fits_float32


def _same_float32(source, snapshot):
    source = np.asarray(source)
    if source.shape != snapshot.shape:
        return False
    # The native checker accepts matrices, including the center as one row.
    matched = svc_cpu.matches_float32(source.reshape(1, -1), snapshot.reshape(1, -1))
    if matched is not None:
        return matched
    # ascontiguousarray promotes a scalar center to shape (1,); restore its
    # original shape so exact matching agrees with the native flat comparison.
    converted = np.ascontiguousarray(source, dtype=np.float32).reshape(snapshot.shape)
    return bool(np.array_equal(converted.view(np.uint32), snapshot.view(np.uint32)))


class PreparedKernel:
    """Owned support vectors on the GPU for one resolved kernel.

    Construction prepares the device arrays immediately. Pickling keeps only
    owned host snapshots and restores device state on the next use.
    ``matches`` must be called with current public model data before reuse.
    """

    def __init__(self, B, spec, *, center=None):
        snapshot = np.array(B, dtype=np.float32, order="C", copy=True)
        if snapshot.ndim != 2 or not snapshot.size:
            raise ValueError("support vectors must be a nonempty two-dimensional matrix")
        self.spec = spec
        self._snapshot = snapshot
        self._center = None
        if spec.uses_center and center is not None:
            self._center = np.array(center, dtype=np.float32, order="C", copy=True)
            try:
                centered_shape = np.broadcast_shapes(self._center.shape, snapshot.shape)
            except ValueError as exc:
                raise ValueError("center must broadcast over support vectors") from exc
            if centered_shape != snapshot.shape:
                raise ValueError("center must broadcast over support vectors")
        self._freeze_snapshots()
        self._drop_device_state()
        self._ensure_prepared()

    def _freeze_snapshots(self):
        self._snapshot.flags.writeable = False
        if self._center is not None:
            self._center.flags.writeable = False

    def _drop_device_state(self):
        self._right = None
        self._norms = None
        self._largest = None
        self._verdict = None, False

    def _ensure_prepared(self):
        if self._right is not None:
            return
        import mlx.core as mx

        with use_device("gpu"):
            right = device_array(mx, self.spec, self._snapshot, self._center)
            norms = mx.sum(right * right, axis=1)
            largest = mx.max(norms)
            mx.eval(right, norms, largest)
        # Publish evaluated arrays, the tested one last; immutable prepared data can
        # then be read by simultaneous prediction calls without scratch sharing.
        self._norms = norms
        self._largest = largest.item()
        self._right = right

    def matches(self, B, spec, center):
        """Whether current model data has exactly the prepared float32 values."""
        if self.spec != spec or not _same_float32(B, self._snapshot):
            return False
        effective_center = center if spec.uses_center else None
        if self._center is None:
            return effective_center is None
        return effective_center is not None and _same_float32(effective_center, self._center)

    def accurate(self, weights) -> bool:
        """Whether float32 is accurate enough for these support vectors and weights.

        Fitting checks the kernel for the training data, but models saved by mlx-learn
        0.1.12 and earlier were not checked. Weights are large where classes lie close
        together, and rounding errors grow with them.
        """
        self._ensure_prepared()
        if not fits_float32(self.spec, self._largest, self._center):
            return False
        seen, verdict = self._verdict
        if seen is not weights:
            estimate = self._estimated_error(weights)
            verdict = estimate <= 2.0**-8 or estimate <= 2.0**-4 and self._measured_error(weights) <= 2.0**-9
            self._verdict = weights, verdict
        return verdict

    def _estimated_error(self, weights) -> float:
        """What rounding errors change a decision value by at most, as a rule.

        ``Expansion::accurate`` in ``_svc_cpu_native.cpp`` uses the same estimate. For most
        models it is ten times too large, but where one column dominates all others, the
        errors of the GPU can be three times larger.
        """
        spec, reach = self.spec, self.spec.gamma * self._largest
        growth = 1.0 + 2.0 * reach
        if spec.kernel == "poly":
            with np.errstate(over="ignore"):
                growth = spec.degree * float(np.float64(reach + abs(spec.coef0)) ** spec.degree)
        norm = float(np.sqrt(np.einsum("ij,ij->j", weights, weights).max()))
        return 2.0**-24 * growth * (1.0 + self._snapshot.shape[1] ** 0.5 / 3.0) * norm

    def _measured_error(self, weights) -> float:
        """The largest error in the decision values of up to 31 support vectors."""
        rows, bias = self._snapshot[::-(-len(self._snapshot) // 31)], np.zeros(weights.shape[1])
        exact = svc_cpu.decision(rows, self._snapshot, weights, bias, self.spec)
        return float(np.abs(self.combine(rows, weights, bias) - exact).max())

    def combine(self, A, weights, bias, *, block_rows=None):
        """Evaluate ``K(A, support vectors) @ weights - bias`` in bounded tiles."""
        import mlx.core as mx

        A = np.asarray(A)
        if A.ndim != 2 or A.shape[1] != self._snapshot.shape[1]:
            raise ValueError("query and support vectors must agree in feature count")
        support = self._snapshot.shape[0]
        if weights.ndim != 2 or weights.shape[0] != support:
            raise ValueError("weights must have one row per support vector")
        self._ensure_prepared()
        with np.errstate(over="ignore"):
            query = np.ascontiguousarray(A, dtype=np.float32)
        output = np.empty((len(A), weights.shape[1]), dtype=np.float64)
        rows = _block_rows(len(A), support, block_rows)
        with use_device("gpu"):
            for start in range(0, len(A), rows):
                block = slice(start, start + rows)
                left = device_array(mx, self.spec, query[block], self._center)
                # Queries far outside the training data can leave the float32 range. The
                # squared norm tells; a polynomial shows it in the result as well.
                norms = None if self.spec.kernel == "poly" else mx.sum(left * left, axis=1)
                tile = device_tile(self.spec, left, norms, self._right, self._norms)
                mx.eval(tile, *([] if norms is None else [norms]))
                values = svc_cpu.contract(np.asarray(tile), weights, bias)
                kept = np.isfinite(values).all(axis=1)
                if norms is not None:
                    kept &= np.isfinite(np.asarray(norms))
                if not kept.all():
                    values[~kept] = svc_cpu.decision(
                        A[block][~kept], self._snapshot, weights, bias, self.spec)
                output[block] = values
        return output

    def __getstate__(self):
        # mlx-learn 0.1.12 and earlier read the backend.
        return {"spec": self.spec, "backend": "mlx", "_snapshot": self._snapshot, "_center": self._center}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._freeze_snapshots()
        self._drop_device_state()
