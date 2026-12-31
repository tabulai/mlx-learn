"""Compatibility boundary and memory planning for exact Euclidean neighbors.

Fixed device search uses ``mlxlearn_device._neighbors``. Automatic NumPy
estimators can instead use the certified host search for latency-sensitive
workloads, while retaining the same owned training coordinates on both devices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mlxlearn_common._mlx import FORKED, dispatch_lost
from mlxlearn_common._neighbors_plan import BlockPlan, PlanSettings, distance_budget_bytes
from mlxlearn_common._neighbors_plan import resolve_blocks as _resolve_blocks

from .._common.arrays import INDEX_DTYPE, NUMPY_FLOAT
from .._common.config import get_tuning
from .._common.device import physical_memory_bytes, use_device
from ..exceptions import DeviceError
from .neighbors_cpu import CPUIndex
from .radius import RadiusSearch
from .radius_contract import validate_radius
from .radius_result import RadiusCSR, to_ragged
from .radius_router import METAL_MAX_FEATURES

__all__ = ["NeighborIndex", "build_index", "resolve_blocks"]

#: Extra candidates carried per tile beyond ``k``. Cheap insurance against a
#: candidate that residual float32 noise in the Gram identity ranked just outside
#: the cut; the refinement pass then orders the enlarged set exactly.
_OVERSELECT = 4


def _plan_settings() -> PlanSettings:
    tuning = get_tuning()
    return PlanSettings(
        distance_block_bytes=tuning.distance_block_bytes,
        distance_block_bytes_max=tuning.distance_block_bytes_max,
        query_block_rows=tuning.query_block_rows,
        query_block_align=tuning.query_block_align,
        cpu_distance_block_bytes=tuning.cpu_distance_block_bytes,
        cpu_query_block_rows=tuning.cpu_query_block_rows,
    )


def _distance_budget_bytes(backend: str) -> int:
    return distance_budget_bytes(backend, _plan_settings(), physical_memory_bytes())


def resolve_blocks(
    n_query: int,
    n_train: int,
    *,
    backend: str,
    k_search: int,
    query_block_size: int | None = None,
    train_block_size: int | None = None,
) -> BlockPlan:
    """Use the shared planner with the current host interface's scoped tuning."""
    return _resolve_blocks(
        n_query, n_train, backend=backend, k_search=k_search,
        query_block_size=query_block_size, train_block_size=train_block_size,
        settings=_plan_settings(), budget_bytes=_distance_budget_bytes(backend),
    )


@dataclass(init=False, slots=True)
class NeighborIndex:
    """Owned search state and the sklearn compatibility boundary.

    A fit for the GPU keeps the training matrix in an MLX buffer, which NumPy
    can read in place. Smaller automatic fits keep it in host memory and copy
    it when a query first needs the GPU; fits fixed to the CPU use only the
    certified host index. ``X`` is a separate mirror for sklearn's private
    fitted state, made on request.
    """

    backend: str
    auto_policy: bool = False
    last_query_backend: str | None = None
    _host_X: np.ndarray | None = None
    _cpu_X: np.ndarray | None = None
    _device_index: object = None
    _gpu_available: bool | None = True
    _cpu_index: object = None
    _radius_search: RadiusSearch | None = None

    def __init__(self, X, backend, _device_index=None, *, _auto=False, _gpu_available=True):
        self._reset(X, backend, _auto, _gpu_available)
        self._device_index = _device_index
        if backend == "mlx":
            self._ensure_device()

    def _reset(self, X, backend, auto, gpu_available):
        self.backend, self.auto_policy, self._gpu_available = backend, auto, gpu_available
        self._cpu_X = X
        self._host_X = self._device_index = self._cpu_index = self._radius_search = None
        self.last_query_backend = None

    @property
    def training_data(self):
        """The private training matrix, a NumPy or MLX array. Never hand it out."""
        host = self._cpu_X  # one read: another thread may move the matrix
        if host is None:
            self._check_memory()
            return self._device_index.X
        return host

    def _check_memory(self):
        """Raise where the matrix lies in MLX memory, which a forked process cannot read."""
        if self._cpu_X is None and dispatch_lost():
            raise DeviceError(FORKED)

    def _host_training(self):
        data = self.training_data
        if not isinstance(data, np.ndarray):
            data = np.asarray(data, dtype=NUMPY_FLOAT)  # a view of the MLX buffer
            data.flags.writeable = False
        return data

    def _ensure_cpu(self):
        self._check_memory()
        index = self._cpu_index
        if index is None:
            index = self._cpu_index = CPUIndex(self._host_training())
        return index

    def _query_policy(self, n_query, k, Q=None):
        if not self.auto_policy:
            return self.backend, None
        if self._gpu_available is False:
            return "cpu", None
        n, features = self.n_samples, self.n_features
        if features > METAL_MAX_FEATURES:
            # Metal bounds the error of float32 distances only up to this width.
            # Beyond it, every pair would be compared in integer arithmetic.
            return "cpu", None
        if k <= 32 and features <= 32:
            if ((n_query <= 4 and n * n_query <= 16384)
                    or (n <= 256 and n_query <= 64)
                    or (n <= 512 and n_query <= 32)):
                return "cpu", None
            if 256 <= n <= 512 and 16 <= n_query <= 128 and 8 < features <= 32:
                cpu = self._ensure_cpu()
                cpu._prepare_native_train(n_query)
                if cpu._native_concentrated:
                    return "cpu", None
        if k <= 8 and n <= 2048 and 32 < features <= 64 and n_query <= 256:
            cpu = self._ensure_cpu()
            if cpu.sparse_integer_batch(None if Q is None else np.asarray(Q, dtype=NUMPY_FLOAT)):
                return "cpu", True if Q is not None else None
        return ("mlx" if self._gpu() else "cpu"), None

    def _gpu(self):
        """Whether an automatic index can use the GPU, probed when a query needs it."""
        if self._gpu_available is None:
            from .._common.device import gpu_available

            self._gpu_available = gpu_available()
        return self._gpu_available and not dispatch_lost()

    def backend_for_query(self, n_query, k, Q=None):
        return self._query_policy(n_query, k, Q)[0]

    @property
    def X(self):
        if self._host_X is None:
            # A separate copy preserves the historical isolation between
            # sklearn's mutable private _fit_X and resident search state.
            self._host_X = np.array(
                self._host_training(), dtype=NUMPY_FLOAT, order="C", copy=True,
            )
        return self._host_X

    @X.setter
    def X(self, value):
        self._host_X = value

    def _ensure_device(self):
        if self._device_index is not None:
            return
        import mlx.core as mx

        from mlxlearn_device import DeviceNeighborIndex

        X = self.training_data
        if X.ndim != 2 or 0 in X.shape:
            raise ValueError("X must be a nonempty two-dimensional matrix")
        if X.shape[0] >= 2**31:
            raise ValueError("training row count must fit int32 indices")
        # mx.array copies the matrix at once, on every device and MLX release.
        self._device_index = DeviceNeighborIndex(
            mx.array(X, dtype=mx.float32),
            device="gpu" if self.auto_policy or self.backend == "mlx" else "cpu",
        )
        if self.backend == "mlx":
            self._cpu_X = None  # NumPy reads the MLX buffer from now on

    @property
    def device_index(self):
        self._ensure_device()
        return self._device_index

    @property
    def n_samples(self):
        return int(self.training_data.shape[0])

    @property
    def n_features(self):
        return int(self.training_data.shape[1])

    def __getstate__(self):
        return {"X": self._host_training(), "backend": self.backend,
                "auto_policy": self.auto_policy, "gpu_available": self._gpu_available}

    def __setstate__(self, state):
        # An automatic pickle can move to a CPU-only machine. Re-probe only
        # when a GPU-sized query actually arrives; small queries remain host-only.
        # Legacy pickles may contain a host center, now derived on the device.
        available = None if state.get("gpu_available", True) is not False else False
        self._reset(state["X"], state["backend"], state.get("auto_policy", False), available)

    def query_device(
        self, Q, k, *, return_distance=True, exclude_self=False,
        query_block_size=None, train_block_size=None, _squared=False, _fresh=None,
    ):
        """Return MLX results, without an intermediate host transfer.

        With ``_fresh``, the caller evaluates its final results through
        ``device_index.publish(_fresh, ...)``, in one graph with the search.
        """
        import mlx.core as mx

        from mlxlearn_device._neighbors import _use_fused_search

        self._ensure_device()
        backend = "mlx" if self.auto_policy else self.backend
        self.last_query_backend = backend
        with use_device("gpu" if backend == "mlx" else "cpu"):
            if Q is self._cpu_X:  # the training rows, which the device already holds
                Q = self._device_index.X
            query = Q if isinstance(Q, mx.array) else mx.array(Q, dtype=mx.float32)
            # Keep the existing memory policy, allowing the fused kernel to own
            # its reference partitions unless tiling is explicitly requested.
            plan = resolve_blocks(
                query.shape[0], self.n_samples, backend=backend,
                k_search=min(self.n_samples, int(k) + _OVERSELECT),
                query_block_size=query_block_size, train_block_size=train_block_size,
            )
            fused = backend == "mlx" and _use_fused_search(self.n_features, k)
            cols = train_block_size if fused else (plan.train_cols or None)
            return self._device_index.query(
                query, k, return_distance=return_distance, exclude_self=exclude_self,
                query_block_size=plan.query_rows or None, train_block_size=cols,
                _validated=True, _squared=_squared,
                _auto_train_tiling=train_block_size is None,
                _gram_tile=plan.tight_gram_tile, _fresh=_fresh,
            )

    def query(
        self, Q, k, *, return_distance=True, exclude_self=False,
        query_block_size=None, train_block_size=None, _policy=None,
    ):
        """Return float64 distances and int64 indices at the sklearn boundary."""
        policy = _policy or self._query_policy(Q.shape[0], k, Q)
        if policy[0] == "cpu":
            if exclude_self and Q.shape[0] != self.n_samples:
                raise ValueError("exclude_self requires the query matrix to be the training matrix")
            limit = self.n_samples - int(exclude_self)
            if k > limit:
                raise ValueError(f"n_neighbors must be <= {limit}, got {k}.")
            plan = resolve_blocks(
                Q.shape[0], self.n_samples, backend="cpu", k_search=k,
                query_block_size=query_block_size, train_block_size=train_block_size,
            )
            result = self._ensure_cpu().query(
                np.asarray(Q, dtype=NUMPY_FLOAT), k, return_distance=return_distance,
                exclude_self=exclude_self, query_block_size=plan.query_rows,
                train_block_size=plan.train_cols, _integer_exact=policy[1],
            )
            self.last_query_backend = "cpu"
            return result
        import mlx.core as mx

        with use_device("gpu"):
            distances, indices = self.query_device(
                Q, k, return_distance=return_distance, exclude_self=exclude_self,
                query_block_size=query_block_size, train_block_size=train_block_size,
                _squared=True,
            )
            mx.eval(indices, *([] if distances is None else [distances]))
        indices = np.asarray(indices, dtype=INDEX_DTYPE)
        if distances is None:
            return None, indices
        squared = np.asarray(distances, dtype=np.float64)
        rows, values = self.rows_outside_float32(Q, squared, indices)
        if len(rows):
            squared[rows] = values
        return np.sqrt(squared, out=squared), indices

    def rows_outside_float32(self, Q, squared, indices):
        """Rows of a GPU result that need float64, with their squared distances.

        The GPU orders neighbors exactly at any scale, but reports their squared
        distances in float32: infinity from separations of about 1.8e19 on, and
        too little (or zero) where the squares of tiny differences are flushed.
        Rows are sorted, so their two ends tell.
        """
        # The squares lost from a larger sum are below its rounding error.
        low = self.n_features * 2.0**-102
        rows = squared[:, -1] == np.inf
        small = squared[:, 0] < low
        if small.any():
            if not self.device_index.has_small_values():
                # Then only a tiny query value can be that close to a training value.
                tiny = np.abs(np.asarray(Q, dtype=NUMPY_FLOAT)[small])
                small[small] = ((tiny > 0) & (tiny < 2.0**-39)).any(axis=1)
            rows |= small
        rows = np.flatnonzero(rows)
        if not len(rows):
            return rows, None
        values = squared[rows].astype(np.float64)
        row, column = np.nonzero((values < low) | (values == np.inf))
        train, queries = self._host_training(), np.asarray(Q, dtype=NUMPY_FLOAT)
        step = max(1, 2**20 // self.n_features)
        for start in range(0, len(row), step):
            cell = row[start:start + step], column[start:start + step]
            delta = train[indices[rows[cell[0]], cell[1]]].astype(np.float64)
            delta -= queries[rows[cell[0]]]
            values[cell] = np.einsum("ij,ij->i", delta, delta)
        return rows, np.maximum.accumulate(values, axis=1)

    def _radius(self) -> RadiusSearch:
        self._check_memory()
        search = self._radius_search
        if search is None:
            search = self._radius_search = RadiusSearch(self.training_data)
        return search

    def query_radius_csr(
        self,
        Q: np.ndarray,
        radius: float,
        *,
        need_distance: bool = True,
        exclude_self: bool = False,
        sort_results: bool = False,
        algorithm: str = "auto",
        n_jobs=None,
        patched: bool = False,
        query_block_size: int | None = None,
        raw: bool = False,
        ordered: bool = True,
    ) -> list[RadiusCSR]:
        """Neighborhoods within an inclusive Euclidean radius, as CSR batches.

        Membership is exact for the owned float32 coordinates: a training row is
        returned iff its exact squared distance is at most ``fl64(radius**2)``,
        whichever engine runs. Rows hold ascending training indices, or
        ``(distance, index)`` order when ``sort_results`` is set. Raises
        :class:`~.radius.StockRoute` when a patched plan prefers scikit-learn.
        """
        radius = validate_radius(radius)
        n_query = int(Q.shape[0])
        if exclude_self and n_query != self.n_samples:
            raise ValueError(
                "exclude_self requires the query matrix to be the training matrix: "
                f"got {n_query} query rows and {self.n_samples} training rows."
            )
        search = self._radius()
        fixed = None if self.auto_policy else self.backend
        forced = get_tuning().radius_route
        options = {
            "exclude_self": exclude_self, "need_distance": need_distance,
            "sort_results": sort_results, "algorithm": algorithm, "n_jobs": n_jobs,
            "patched": patched, "fixed": fixed, "forced": forced,
            "has_gpu": (lambda: False) if fixed == "cpu" else self._gpu,
            "device_index": lambda: self.device_index,
            "raw": raw, "ordered": ordered,
        }
        queries = np.require(Q, dtype=NUMPY_FLOAT, requirements=("C", "A"))
        step = n_query if not query_block_size else max(1, int(query_block_size))
        parts: list[RadiusCSR] = []
        route = "brute"
        for start in range(0, max(n_query, 1), max(step, 1)):
            block = queries[start:start + step] if n_query else queries
            batch, plan = search.query_with_plan(block, radius, q_offset=start, **options)
            parts.extend(batch)
            route = plan.route
        # Taken from this call's own plan, not the shared ``last_plan``.
        self.last_query_backend = "mlx" if route == "metal" else "cpu"
        return parts

    def query_radius(
        self,
        Q: np.ndarray,
        radius: float,
        *,
        return_distance: bool = True,
        exclude_self: bool = False,
        sort_results: bool = False,
        query_block_size: int | None = None,
        train_block_size: int | None = None,
        algorithm: str = "auto",
    ):
        """scikit-learn's ragged form of :meth:`query_radius_csr`.

        ``train_block_size`` is accepted for compatibility; engines tile the
        training rows themselves.
        """
        if Q.shape[0] == 0:
            empty = np.empty(0, dtype=object)
            return (np.empty(0, dtype=object), empty) if return_distance else empty
        parts = self.query_radius_csr(
            Q, radius, need_distance=return_distance or sort_results,
            exclude_self=exclude_self, sort_results=sort_results, algorithm=algorithm,
            query_block_size=query_block_size,
        )
        return to_ragged(parts, return_distance=return_distance)


def build_index(X: np.ndarray, *, backend: str, _owned: bool = False,
                _auto: bool = False, _gpu_available: bool | None = True) -> NeighborIndex:
    """Own training storage eagerly, deferring automatic CPU search preparation.

    ``_owned`` transfers a freshly allocated, validated conversion buffer from
    the wrapper. It must never be used for a borrowed user input array.
    """
    # The MLX index copies the matrix itself.
    Xf = (np.asarray(X, dtype=NUMPY_FLOAT, order="C") if _owned or backend == "mlx"
          else np.array(X, dtype=NUMPY_FLOAT, order="C", copy=True))
    return NeighborIndex(X=Xf, backend=backend, _auto=_auto, _gpu_available=_gpu_available)
