"""Dense FP32 Lloyd k-means on Metal, with bounded assignment/statistics tiles.

The resident interface keeps input preparation outside a timed optimization.
All centroid statistics and updates stay on the GPU. Lloyd shares the dense
assignment kernels with e-means and can certify previous labels against the
current centers before issuing a dense search.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass
from numbers import Integral, Real

import mlx.core as mx
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted

from .._common.device import use_device
from .._kernels.e_means import (
    _scratch_budget,
    _streaming_fp32_device,
    assign,
    batch_stats,
    center_distances,
    direct_rows,
    direct_search,
    selected_distances,
    statistics_scale,
)
from .._kernels.e_means_bf16 import _UINT32_MAX
from .._kernels.lloyd_bounds import reusable_labels, separation_lower
from ._inputs import (
    DeviceClusterer,
    check_features,
    configuration_signature,
    host_distances,
    resident_matrix,
)
from ._plusplus import plusplus_indices


@dataclass(frozen=True)
class PreparedKMeansFit:
    """Owned raw FP32 input and initializations, reusable for independent fits."""

    data: mx.array
    initial: tuple[mx.array, ...]
    offset: mx.array
    tolerance: float
    signature: tuple
    scale: mx.array  # fixed-point scale of the centered features (``statistics_scale``)


@dataclass(frozen=True)
class DeviceKMeansFit:
    """Resident outputs from the best restart; labels are freshly reassigned."""

    centers: mx.array
    labels: mx.array
    inertia: mx.array
    n_iter: int
    history: tuple
    convergence_reason: str
    restart_index: int
    seconds: float
    restart_inertias: tuple[float, ...]

    @property
    def assignments(self):
        return self.labels


def _positive_integer(value, name, *, optional=False):
    if optional and value is None:
        return
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _range_check(maximum, n, d):
    # Centering can double the coordinate magnitude; differences double it
    # again. Also bound full-iteration sums, inertia and variance reductions.
    largest = float(np.finfo(np.float32).max)
    bound = min(largest / (8 * n), math.sqrt(largest / (64 * n * d)))
    if not math.isfinite(maximum) or maximum > bound:
        raise ValueError("input or initial centroid magnitude is too large for safe float32 distances and accumulation; rescale the data")


def _matrix(X, *, name="X", own=False):
    return resident_matrix(X, name=name, kind="dense matrix", indices="cluster/index arrays", own=own)


def _means(sums, counts):
    """Cluster means; an empty cluster receives the largest cluster's mean."""
    means = sums / mx.maximum(counts[:, None], 1)
    return mx.where((counts > 0)[:, None], means, means[mx.argmax(counts)])


def _relocate_empty(data, offset, labels, distances, sums, counts, empty_count):
    """Move the farthest assigned rows into ``empty_count`` empty clusters.

    As in sklearn Lloyd, remove each row from its old cluster's sum/count and
    insert it into an empty cluster. Current labels are not changed. Farthest
    point ties and their mapping to empty IDs can differ from NumPy argpartition.
    """
    if float(mx.max(distances).item()) > 0:
        k = counts.shape[0]
        ids = mx.arange(k, dtype=mx.int32)
        empty = mx.argsort(mx.where(counts == 0, ids, ids + k))[:empty_count]
        far = mx.argpartition(-distances, kth=empty_count - 1)[:empty_count]
        # Order selected rows by distance; equal-distance choices are not a
        # promise of sklearn's version-dependent argpartition ordering.
        far = far[mx.argsort(-distances[far])]
        donors = labels[far]
        values = data[far] - offset
        removed_sums, removed_counts = batch_stats(values, donors, k)
        sums = (sums - removed_sums).at[empty].add(values)
        counts = (counts - removed_counts).at[empty].add(mx.ones((empty_count,), mx.float32))
    # Relocation can empty a donor. With coincident data, relocation is skipped
    # and every empty center also receives the largest occupied cluster's mean.
    return _means(sums, counts)


def _pruned_tile(x, centers, old, radii, max_norm):
    keep, distances = reusable_labels(x, centers, old, radii[old], max_norm)
    uncertain = len(x) - int(mx.sum(keep).item())
    if uncertain == 0:
        return old, distances, len(x)
    # Only compact rows on shapes with the streaming kernel's fixed dot order;
    # it takes batches of at least 128 rows.
    rows = max(uncertain, 128)
    if x.shape[1] > 512 or rows >= len(x):
        labels, distances = assign(x, centers)
        return labels, distances, 0
    ids = mx.argsort(keep.astype(mx.int32))[:uncertain]
    work = x[ids]
    if rows > uncertain:
        work = mx.concatenate([work, mx.broadcast_to(work[:1], (rows - uncertain, x.shape[1]))])
    labels, updated = assign(work, centers)
    return (mx.put_along_axis(old, ids, labels[:uncertain], axis=0),
            mx.put_along_axis(distances, ids, updated[:uncertain], axis=0), len(x) - uncertain)


# Largest n * d * k whose Lloyd iteration costs less than about a third of a GPU round trip.
_LOOKAHEAD_WORK = 2**24


class KMeans(DeviceClusterer):
    """Full-batch Lloyd clustering using FP32 Metal assignment and updates.

    Parameters follow sklearn KMeans where supported: ``init`` accepts
    ``'k-means++'``, ``'random'``, or an explicit center matrix; ``n_init='auto'``
    means one run for k-means++/explicit init and ten for random init. Explicit
    initialization always uses one run. K-means++ selects the centers that
    ``sklearn.cluster.kmeans_plusplus`` selects for the float32 input and the
    same ``random_state``. Only ``algorithm='lloyd'`` is supported.
    ``copy_x=False`` is accepted but inputs are still preserved. Sample weights,
    sparse data and callable initializers are unsupported.

    ``assignment_batch_size`` bounds the rows of one assignment dispatch and
    ``statistics_batch_size`` (default 65536) the rows of one training tile.
    With few features or clusters, where the search needs no scratch memory,
    tiles are larger unless ``assignment_batch_size`` is set. The complete
    input remains resident; rows are centered as they are read. Coordinate
    sums are exact, so a fixed ``random_state`` repeats a fit bit for bit.
    Empty-cluster tie choices can differ from sklearn's.

    The convergence threshold is ``tol * mean(feature_variances)``. Labels
    unchanged from the preceding iteration are checked before squared center
    shift. Even ``tol=0`` can stop on unchanged labels or exactly zero shift.
    Every restart always ends with fresh labels and direct residual inertia
    against the returned original-coordinate FP32 centers.
    """

    def __init__(self, n_clusters=8, *, init="k-means++", n_init="auto", max_iter=300,
                 tol=1e-4, verbose=False, random_state=None, copy_x=True, algorithm="lloyd",
                 assignment_batch_size=None, statistics_batch_size=65536):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.random_state = random_state
        self.copy_x = copy_x
        self.algorithm = algorithm
        self.assignment_batch_size = assignment_batch_size
        self.statistics_batch_size = statistics_batch_size

    def _validate_parameters(self):
        _positive_integer(self.n_clusters, "n_clusters")
        _positive_integer(self.max_iter, "max_iter")
        _positive_integer(self.assignment_batch_size, "assignment_batch_size", optional=True)
        _positive_integer(self.statistics_batch_size, "statistics_batch_size")
        if self.n_init != "auto":
            _positive_integer(self.n_init, "n_init")
        if isinstance(self.tol, bool) or not isinstance(self.tol, Real) or not math.isfinite(self.tol) or self.tol < 0:
            raise ValueError("tol must be finite and nonnegative")
        if self.algorithm != "lloyd":
            raise ValueError("only algorithm='lloyd' is supported")
        if not isinstance(self.copy_x, (bool, np.bool_)):
            raise ValueError("copy_x must be a boolean")
        if isinstance(self.init, str) and self.init not in {"random", "k-means++"} or callable(self.init):
            raise ValueError("init must be 'random', 'k-means++', or an initial center matrix")

    def _tile_rows(self, n, d):
        return min(n, int(self.statistics_batch_size), 2**24, _UINT32_MAX // d)

    def prepare_device(self, X, *, sample_weight=None):
        """Validate and own input/init storage before resident optimization.

        This includes upload, initialization and the global mean and tolerance.
        K-means++ initialization selects the centers of sklearn's public helper
        for the same ``random_state``; a Metal screen leaves the host only the
        rows a candidate center can change (see ``_plusplus``). Preparation
        can be reused by a model with the same configuration; non-scalar init
        and RandomState parameters must be the same objects. Input mutation
        after this call cannot change the prepared snapshots.
        """
        if sample_weight is not None:
            raise ValueError("sample_weight is not supported by Metal KMeans")
        self._validate_parameters()
        if not mx.metal.is_available():
            raise RuntimeError("KMeans requires an available Apple Silicon Metal GPU")
        with use_device("gpu"):
            data, maximum = _matrix(X, own=True)
            n, d = data.shape
            k = int(self.n_clusters)
            if k > n:
                raise ValueError(f"n_samples={n} must be >= n_clusters={k}")
            if k * d > _UINT32_MAX:
                raise ValueError("centroid matrix exceeds 32-bit Metal indexing capacity")
            _range_check(maximum, n, d)
            offset = mx.mean(data, axis=0)
            rng = check_random_state(self.random_state)
            explicit = not isinstance(self.init, str)
            restarts = self.n_init
            if self.n_init == "auto":
                restarts = 10 if not explicit and self.init == "random" else 1
            if explicit and restarts != 1:
                warnings.warn("Explicit initial center position passed: performing only one init instead of n_init="
                              f"{restarts}.", RuntimeWarning, stacklevel=2)
                restarts = 1
            initials = []
            if explicit:
                centers, bound = _matrix(self.init, name="init", own=True)
                if centers.shape != (k, d):
                    raise ValueError(f"init must have shape {(k, d)}")
                _range_check(max(maximum, bound), n, d)
                initials.append(centers)
            else:
                # k-means++ is preparation, not part of timed resident Lloyd.
                # Explicit/random initialization never exports the full input.
                host = np.asarray(data) if self.init == "k-means++" else None
                for _ in range(int(restarts)):
                    if self.init == "random":
                        indices = rng.choice(n, size=k, replace=False)
                        centers = data[mx.array(indices, mx.int32)]
                    else:
                        indices = plusplus_indices(data, host, k, rng)
                        centers = data[mx.array(indices, mx.int32)]
                    initials.append(centers)
            tolerance = 0.0
            if self.tol:
                total = mx.array(0, mx.float32)
                rows = self._tile_rows(n, d)
                for start in range(0, n, rows):
                    centered = data[start:start + rows] - offset
                    total = total + mx.sum(centered * centered)
                    mx.eval(total)
                tolerance = float(total.item()) / (n * d) * float(self.tol)
            peak = mx.maximum(mx.max(data, axis=0) - offset, offset - mx.min(data, axis=0))
            scale = statistics_scale(peak, self._pass_rows(n, d, k))
            mx.eval(data, offset, scale, *initials)
            return PreparedKMeansFit(data, tuple(initials), offset, tolerance, configuration_signature(self), scale)

    def _exclusion_radii(self, data, centers, offset, previous):
        # The full radii cost k² center pairs. First try a small deterministic
        # sample of point/center pairs; dense embeddings often fail this test.
        n, d = data.shape
        k = len(centers)
        if (previous is None or k < 4096 or n < 8 * k or not 64 <= d <= 1024
                or self.assignment_batch_size is not None or not _streaming_fp32_device()):
            return None
        sample = mx.arange(128) * (n // 128)
        ids = previous[sample]
        norms = mx.sum(centers * centers, axis=1)
        max_norm = mx.max(norms)
        sample_radii = separation_lower(centers, ids, norms, max_norm)
        keep, _ = reusable_labels(data[sample] - offset, centers, ids, sample_radii, max_norm)
        if int(mx.sum(keep).item()) < 96:
            return None
        return separation_lower(centers, mx.arange(k), norms, max_norm), max_norm

    def _pass_rows(self, n, d, k):
        """Rows per tile of a Lloyd pass; a direct search has no scratch memory to bound."""
        if self.assignment_batch_size is None and direct_search(k, d, n):
            return min(n, direct_rows(k, d), 2**24)
        return self._tile_rows(n, d)

    def _assignment(self, data, centered_centers, offset, *, original_centers=None, previous=None, scale=None):
        """Labels, squared distances and number of pruned rows, tile by tile.

        With ``original_centers`` the distances are residuals in the original
        coordinates. ``scale`` adds the centered coordinate sums and counts of
        the clusters to the result.
        """
        n, d = data.shape
        k = len(centered_centers)
        rows = self._pass_rows(n, d, k)
        tile_rows = min(rows, int(self.assignment_batch_size or rows))
        direct = direct_search(k, d, tile_rows)
        bounds = self._exclusion_radii(data, centered_centers, offset, previous)
        # Up to three tiles in flight keep the GPU busy, as long as their
        # scratch memory fits one GEMM budget.
        window = 3 if direct else max(1, min(3, _scratch_budget() // (4 * rows * (k + 2 * d))))
        labels, distances, pending, pruned = [], [], [], 0
        totals = None
        for start in range(0, n, rows):
            stop = min(start + rows, n)
            points = data if n == rows else data[start:stop]
            direct = direct_search(k, d, min(stop - start, tile_rows))
            if bounds is not None:
                centered, old = points - offset, previous[start:stop]
                tile = max(1, _scratch_budget() // (4 * k))
                found = [_pruned_tile(centered[i:i + tile], centered_centers, old[i:i + tile], *bounds)
                         for i in range(0, stop - start, tile)]
                indices, squared, reused = zip(*found, strict=True)
                indices, squared, pruned = mx.concatenate(indices), mx.concatenate(squared), pruned + sum(reused)
            elif direct and original_centers is not None:
                # One search in the original coordinates gives labels and residuals.
                indices, squared = assign(points, original_centers, batch_size=self.assignment_batch_size)
            else:
                indices, squared = assign(points, centered_centers, batch_size=self.assignment_batch_size, offset=offset)
            if original_centers is not None and not direct:
                squared = selected_distances(points, original_centers, indices)
            if scale is not None:
                batch = batch_stats(points, indices, k, scale=scale, offset=offset)
                totals = batch if totals is None else tuple(a + b for a, b in zip(totals, batch, strict=True))
            labels.append(indices)
            distances.append(squared)
            if n > rows:
                pending.append([indices, squared, *(totals or ())])
                mx.async_eval(*pending[-1])
                if len(pending) == window:
                    mx.eval(*pending.pop(0))
        if n > rows:
            labels, distances = [mx.concatenate(labels)], [mx.concatenate(distances)]
        result = labels[0], distances[0], pruned
        return result if scale is None else (*result, *totals)

    def train_device(self, prepared):
        """Run all restarts, returning synchronized resident best-fit outputs.

        No upload, full validation, initialization or NumPy output export occurs
        here. This method records ``fit_result_`` but does not populate the
        sklearn host fitted attributes; use ``fit`` for that boundary.
        """
        if not isinstance(prepared, PreparedKMeansFit) or prepared.signature != configuration_signature(self):
            raise ValueError("prepared inputs do not match this estimator configuration")
        started = time.perf_counter()
        best = None
        restart_inertias = []
        with use_device("gpu"):
            data, offset = prepared.data, prepared.offset
            for restart, initial in enumerate(prepared.initial):
                centers = initial - offset
                previous = None
                history = []
                reason = "max_iter"
                iteration, width, done = -1, 1, False
                while not done and iteration + 1 < int(self.max_iter):
                    round_start = time.perf_counter()
                    steps, ahead, before = [], centers, previous
                    for _ in range(min(width, int(self.max_iter) - iteration - 1)):
                        labels, distances, pruned, sums, counts = self._assignment(
                            data, ahead, offset, previous=before, scale=prepared.scale)
                        updated = _means(sums, counts)
                        steps.append((labels, distances, pruned, sums, counts, updated,
                                      mx.sum((updated - ahead) ** 2),
                                      mx.array(False) if before is None else mx.all(labels == before),
                                      mx.sum(distances), mx.sum(counts == 0)))
                        ahead, before = updated, labels
                    mx.eval([[value for value in step if isinstance(value, mx.array)] for step in steps])
                    seconds = (time.perf_counter() - round_start) / len(steps)
                    for labels, distances, pruned, sums, counts, updated, shift, unchanged, objective, empty in steps:
                        iteration += 1
                        empty_count = int(empty.item())
                        if empty_count:
                            updated = _relocate_empty(data, offset, labels, distances, sums, counts, empty_count)
                            shift = mx.sum((updated - centers) ** 2)
                            mx.eval(updated, shift)
                        shift_value = float(shift.item())
                        history.append({"iteration": iteration + 1, "rows": data.shape[0], "inertia_before_update": float(objective.item()),
                                        "center_shift_squared": shift_value, "empty_clusters": empty_count,
                                        "pruned_rows": pruned, "seconds": seconds})
                        centers = updated
                        if self.verbose:
                            print(f"KMeans restart {restart + 1}, iteration {iteration + 1}: "
                                  f"inertia={history[-1]['inertia_before_update']:.8g}, shift={shift_value:.8g}", flush=True)
                        if bool(unchanged.item()):
                            reason, done = "labels", True
                            break
                        if shift_value <= prepared.tolerance:
                            reason, done = "tolerance", True
                            break
                        previous = labels
                        if empty_count:
                            break  # the steps after this one started from other centers
                    # Later steps are discarded when a step stops the run, so look
                    # ahead only while a step costs less than the round trip.
                    width = min(2 * width, 8) if data.size * len(centers) <= _LOOKAHEAD_WORK else 1
                restored = centers + offset
                # Fresh assignment also accounts for FP32 restoration rounding.
                labels, distances, _ = self._assignment(data, restored - offset, offset,
                                                        original_centers=restored, previous=labels)
                labels = labels.astype(mx.int64)
                inertia = mx.sum(distances)
                mx.eval(restored, labels, inertia)
                value = float(inertia.item())
                restart_inertias.append(value)
                if best is None or value < best[0]:
                    best = (value, restored, labels, inertia, iteration + 1, tuple(history), reason, restart)
        _, centers, labels, inertia, iterations, history, reason, restart = best
        result = DeviceKMeansFit(centers, labels, inertia, iterations, history, reason, restart,
                                time.perf_counter() - started, tuple(restart_inertias))
        self.fit_result_ = result
        return result

    def fit(self, X, y=None, sample_weight=None):
        """Fit and expose NumPy centers, labels and inertia, preserving inputs."""
        started = time.perf_counter()
        prepared = self.prepare_device(X, sample_weight=sample_weight)
        result = self.train_device(prepared)
        self.cluster_centers_ = np.array(result.centers)
        self.labels_ = np.array(result.labels, dtype=np.int64)
        self.inertia_ = float(result.inertia.item())
        self.n_iter_ = result.n_iter
        self.n_features_in_ = prepared.data.shape[1]
        self.offset_ = np.array(prepared.offset)
        self._offset_mx = prepared.offset
        self.iteration_stats_ = list(result.history)
        self.convergence_reason_ = result.convergence_reason
        self.n_init_ = len(prepared.initial)
        self.best_restart_ = result.restart_index
        self.execution_backend_ = "metal"
        self.optimization_time_ = result.seconds
        self.fit_time_ = time.perf_counter() - started
        distinct = np.count_nonzero(np.bincount(self.labels_, minlength=self.n_clusters))
        if distinct < self.n_clusters:
            warnings.warn(f"Number of distinct clusters ({distinct}) found smaller than n_clusters ({self.n_clusters}). "
                          "Possibly due to duplicate points in X.", ConvergenceWarning, stacklevel=2)
        return self

    def _inference(self, X):
        check_is_fitted(self, "cluster_centers_")
        data, maximum = _matrix(X)
        check_features(self, data)
        centers, center_maximum = _matrix(self.cluster_centers_, name="cluster_centers_")
        origin = max(abs(float(self.offset_.min())), abs(float(self.offset_.max())))
        _range_check(max(maximum, center_maximum, origin), data.shape[0], data.shape[1])
        return data, centers

    def predict(self, X):
        """Return the nearest final center index for every input row."""
        with use_device("gpu"):
            data, centers = self._inference(X)
            labels, _, _ = self._assignment(data, centers - self._offset_mx, self._offset_mx, original_centers=centers)
            return np.array(labels, dtype=np.int64)

    def transform(self, X):
        """Return Euclidean distances to every center, tile by tile.

        The returned dense n_samples by n_clusters NumPy matrix is necessarily
        unbounded in total size.
        """
        with use_device("gpu"):
            data, centers = self._inference(X)
            k, d = centers.shape
            rows = min(direct_rows(k, d), max(1, 2**24 // k))
            return host_distances(data, k, rows, lambda tile: center_distances(tile, centers))

    def score(self, X, y=None, sample_weight=None):
        """Return negative fresh-assignment inertia; sample weights unsupported."""
        if sample_weight is not None:
            raise ValueError("sample_weight is not supported by Metal KMeans")
        with use_device("gpu"):
            data, centers = self._inference(X)
            _, distances, _ = self._assignment(data, centers - self._offset_mx, self._offset_mx,
                                               original_centers=centers)
            return -float(mx.sum(distances).item())

    def fit_predict(self, X, y=None, sample_weight=None):
        """Fit and return final fresh nearest-center labels."""
        return self.fit(X, y, sample_weight=sample_weight).labels_
