"""o-means on Apple Silicon: e-means with a two-level assignment.

o-means keeps e-means' objective, starting centroids, mini-batch EMA update,
batch and step laws, cosine schedule and split revival. During training each
row is compared only with the centroids of a few nearby coarse cells instead
of with every centroid, and fits shorter than two epochs end with a
recency-weighted mean. The algorithm follows ``contrib/o_means`` of
owlgebra-ai/faiss (MIT), accessed 2026-11-18; the Metal implementation is
separate from its CUDA kernels.

Cost-based revival (``revival="cost"``) is e-means' rule with each row's
margin taken among the centroids the two-level search compared it with, as
the reference's IVF training takes it within the probed lists
(facebookresearch/faiss, pull requests 5915, 5918 and 5965, accessed
2026-11-24). Both closing means are taken over rows sorted out as in e-means
once training ends; see ``docs/o-means.md``.
"""

from __future__ import annotations

import time
from functools import lru_cache
from numbers import Integral

import mlx.core as mx
import numpy as np

from .._kernels.e_means import (
    assign,
    batch_stats,
    ema_update,
    gather_bf16,
    removal_stats,
    removal_update,
    selected_distances,
)
from .._kernels.o_means import (
    MAX_PROBES,
    UNCOUNTED,
    build_cells,
    histogram,
    record_splits,
    reroute_stats,
    sorted_mirror,
    tiled_scan_available,
    two_level_assign,
)
from ._e_means import (
    REMOVAL_THRESHOLD,
    ClosingLog,
    DeviceEMeansFit,
    EMeans,
    PreparedEMeansFit,
    _normalize,
    _search_chunks,
    epoch_seed,
    removal_plan,
    revive,
    revive_by_cost,
    split_plan,
)
from ._o_schedule import closing_weight, expected_fraction, resolve_schedule
from ._recipe import scheduled_alpha

# Largest centroid count of the two-level search: its cell sort stays inside
# MLX's verified sort widths, and no larger table has been evaluated.
MAX_TWO_LEVEL_CLUSTERS = 2**16
# ``auto`` searches cells only while that at least halves the comparisons:
# the tiled scan evaluates a distance at roughly 70% of the dense rate and
# adds probing and bucketing, so it stops paying somewhat above one half.
_AUTO_MAX_FRACTION = 0.5
# A fit shorter than two epochs has less to save: it uses smaller batches under
# the default batch law and never leaves the first pass, where the cells are
# re-filed every five batches. Per GPU, the largest expected share of centroids
# at which such a fit was still measured faster than e-means (207 fits on M4
# Max and M5 Ultra, 2026-11-19). On M5 Ultra, one-epoch fits whose probes
# covered 36-50% of the centroids ran at 0.93-1.45x of e-means' speed; every
# other group was at least 1.06x. M1 Ultra was not measured there and takes
# the stricter value. The keys are also the GPUs on which whole two-level
# fits were measured faster than dense ones (MLX 0.32.4, 2026-11-18); other
# GPUs keep the dense search under ``auto``.
_SHORT_FIT_EPOCHS = 2.0
_SHORT_FIT_FRACTION = {"Apple M1 Ultra": 0.36, "Apple M4 Max": 0.5, "Apple M5 Ultra": 0.36}
_VALIDATED_DEVICES = frozenset(_SHORT_FIT_FRACTION)


def _device_name():
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    return info.get("device_name")


@lru_cache(maxsize=1)
def _two_level_device():
    """Whether the fast two-level scan is validated on this GPU."""
    return _device_name() in _VALIDATED_DEVICES and tiled_scan_available()


@lru_cache(maxsize=1)
def _short_fit_fraction():
    """Largest expected share of centroids for a two-level fit under two epochs."""
    return _SHORT_FIT_FRACTION.get(_device_name(), min(_SHORT_FIT_FRACTION.values()))


def split_closing(close_sums, close_counts, plan):
    """Give a donor and its new child half of the donor's closing mass each.

    The child's own closing sums are dropped: the rows behind them are no
    longer its own. Both halves keep the donor's closing mean, which suits
    the small multiplicative split of mass-based revival.
    """
    is_child, is_donor, source = plan[:3]
    sums = mx.where(is_child[:, None], close_sums[source] * 0.5,
                    mx.where(is_donor[:, None], close_sums * 0.5, close_sums))
    counts = mx.where(is_child, close_counts[source] * 0.5,
                      mx.where(is_donor, close_counts * 0.5, close_counts))
    return sums, counts


class OMeans(EMeans):
    """e-means with a two-level nearest-centroid search on the Metal GPU.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of centroids.
    max_iter : float, default=3
        Epoch budget, including fractional epochs. Below one epoch the batch
        and step sizes of a one-epoch fit are used.
    batch_size : int or None
        Statistical mini-batch size. None uses the fitted batch-size law.
    alpha0 : float or None
        Initial EMA step in (0,1]. None uses the fitted step-size law.
    batch_law : {'auto', 'throughput', 'quality'}, default='auto'
        ``auto`` selects the throughput law up to two million rows and the
        quality law above.
    n_cells : int or None
        Coarse cells over the centroids. None uses ``n_clusters // 128``
        rounded up to a multiple of 16, at least 16.
    n_probe : int or None
        Cells each row searches, at most 128. None uses 16, 12 from 512
        features, and 24 above 16,384 centroids.
    random_state : int, RandomState or None, default=1234
        Initialization, epoch shuffling, donor sampling and cell seed.
    init : {'random'} or array of shape (n_clusters, n_features)
        Initial centroids. Random initialization samples without replacement.
    unused_threshold : float or None
        Revival threshold as a fraction of mean mass; 0 disables revival.
        It applies to ``revival='mass'`` only.
    revival : {'mass', 'cost'}, default='mass'
        Rule that reuses poorly placed centroids, every five mini-batches, as
        in :class:`EMeans`. ``mass`` refills centroids short of mass next to
        donors drawn in proportion to their mass. ``cost`` moves the
        centroids that are cheapest to remove onto the clusters with the
        longest axes and splits those along the axis. Under the two-level
        search a row's removal margin is taken among the centroids it was
        compared with, those of its probed cells and the split links of its
        best match, which needs at least two probes; see ``docs/o-means.md``.
    assignment : {'auto', 'two_level', 'dense'}, default='auto'
        Search used while training. ``two_level`` searches the nearest cells
        only and is approximate. ``dense`` compares every row with every
        centroid, as e-means does. ``auto`` selects ``two_level`` where it is
        validated to be faster and ``dense`` elsewhere. It also returns to
        ``dense`` for the rest of a fit whose cells turn out so uneven that
        rows are compared with more than half of the centroids.
    precision : {'float32', 'bfloat16'}, default='float32'
        Assignment arithmetic. EMA state and accumulated sums remain float32.
    assignment_batch_size : int or None
        Maximum rows in a dense assignment tile.
    compute_labels : bool, default=True
        Reassign all input rows after training with a full search.
    verbose : bool, default=False
        Print one progress line per pass.

    Notes
    -----
    The recipe is the Faiss e-means recipe. Fits shorter than two epochs end
    with a mean over the whole run in which each batch is weighted by
    ``exp(-(rows processed afterwards) / n_samples)``; longer fits end with
    the mean of the last pass, as e-means does. ``recipe_`` records the
    resolved cells, probes, rebuild cadence and closing mean.

    With ``revival='cost'`` centroids keep moving to the end of a fit, so
    rows behind the closing mean were assigned to centroids that moved later.
    They are sorted out as in e-means when training ends, for the
    recency-weighted mean, whose rows are those of the whole fit, as for the
    mean of the last pass: a row whose centroid was moved onto a donor
    afterwards is assigned again to the final centroids, and a row whose
    centroid was split afterwards follows the splits in turn, at each one to
    the nearer of its centroid and the one that took the other half. The
    rows of moved centroids are assigned again with the search of the fit:
    the two-level search, once the final centroids are filed in the cells
    again, or the full search. This keeps the labels and the order of the
    closing rows on the GPU, about ten bytes per row while training and 37
    to 45 for a moment when it ends, and reads the revival checks and one
    mask of the rows back to the host.

    Labels captured during training come from the approximate search against
    moving centroids. ``labels_``, ``predict`` and ``score`` always use a full
    search. Batch sums use float32 atomics, so repeated fits can differ in
    the last bits. This estimator requires MLX's Metal GPU.
    """

    recipe = "faiss"
    finalization = "last_epoch"
    slow_ema_half_life = None
    slow_ema_multiplier = 1.0
    spherical = False

    def __init__(
        self,
        n_clusters=8,
        *,
        max_iter=3,
        batch_size=None,
        alpha0=None,
        batch_law="auto",
        n_cells=None,
        n_probe=None,
        random_state=1234,
        init="random",
        unused_threshold=None,
        revival="mass",
        assignment="auto",
        precision="float32",
        assignment_batch_size=None,
        compute_labels=True,
        verbose=False,
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.alpha0 = alpha0
        self.batch_law = batch_law
        self.n_cells = n_cells
        self.n_probe = n_probe
        self.random_state = random_state
        self.init = init
        self.unused_threshold = unused_threshold
        self.revival = revival
        self.assignment = assignment
        self.precision = precision
        self.assignment_batch_size = assignment_batch_size
        self.compute_labels = compute_labels
        self.verbose = verbose

    def _validate_parameters(self):
        if self.assignment not in {"auto", "two_level", "dense"}:
            raise ValueError("assignment must be 'auto', 'two_level', or 'dense'")
        if self.precision not in {"float32", "bfloat16"}:
            raise ValueError("precision must be 'float32' or 'bfloat16'")
        if self.revival not in {"mass", "cost"}:
            raise ValueError("revival must be 'mass' or 'cost'")
        if self.revival == "cost" and self.unused_threshold is not None:
            raise ValueError("unused_threshold applies to revival='mass'; leave it None with revival='cost'")
        if self.assignment_batch_size is not None and (
            isinstance(self.assignment_batch_size, bool)
            or not isinstance(self.assignment_batch_size, Integral)
            or self.assignment_batch_size < 1
        ):
            raise ValueError("assignment_batch_size must be a positive integer or None")

    def _assign(self, data, centers, *, second=False):
        """Full search over every centroid, used outside the training search."""
        if self.precision != "bfloat16":
            data, centers = data - self._offset_mx, centers - self._offset_mx
        return assign(data, centers, batch_size=self.assignment_batch_size,
                      method="auto", precision=self.precision,
                      **({"second": True} if second else {}))

    def _resolve_recipe(self, n, d):
        recipe = resolve_schedule(
            n, self.n_clusters, d, self.max_iter, self.batch_size, self.alpha0,
            self.batch_law, self.n_cells, self.n_probe, self.unused_threshold,
        )
        k, cells, probes = int(self.n_clusters), recipe["n_cells"], recipe["n_probe"]
        supported = (k <= MAX_TWO_LEVEL_CLUSTERS and probes <= MAX_PROBES
                     and cells * k <= 2**31 - 1)
        fraction = expected_fraction(k, cells, probes)
        cost = self.revival == "cost"
        # A row that searches one cell can meet a single centroid. That
        # centroid's removal cost is then not measured, it counts as free to
        # remove, and it moves at every check.
        unmeasured = cost and probes < 2 <= cells
        if self.assignment == "two_level":
            if not supported:
                raise ValueError(
                    f"two-level assignment supports at most {MAX_TWO_LEVEL_CLUSTERS} centroids "
                    f"and {MAX_PROBES} probes; use assignment='dense'")
            if unmeasured:
                raise ValueError("revival='cost' needs n_probe >= 2 for the two-level search; "
                                 "use more probes, or assignment='dense' or 'auto'")
            search, reason = "two_level", "requested"
        elif self.assignment == "dense":
            search, reason = "dense", "requested"
        elif not supported:
            search, reason = "dense", "outside the two-level limits"
        elif unmeasured:
            search, reason = "dense", "cost-based revival needs two probes"
        elif fraction > _AUTO_MAX_FRACTION:
            search, reason = "dense", "probes cover most centroids"
        elif not _two_level_device():
            search, reason = "dense", "two-level scan not validated on this GPU"
        elif float(self.max_iter) < _SHORT_FIT_EPOCHS and fraction > _short_fit_fraction():
            search, reason = "dense", "short fit: probes cover too many centroids on this GPU"
        else:
            search, reason = "two_level", "validated"
        recipe.update(search=search, search_reason=reason, expected_fraction=fraction)
        if cost:
            # Neither the mass threshold nor the multiplicative split applies.
            recipe.update(unused_threshold=None, split_epsilon=None,
                          removal_threshold=REMOVAL_THRESHOLD)
        return recipe

    def _cost_closing(self):
        """Recipe entry naming what a move does to the closing mean ``closing`` names."""
        return {"closing_moves": "rerouted_rows"}

    def _sort_out_closing(self, data, order, log, centers, batches, search, padded):
        """Sort out the closing rows of a fit whose centroids moved while they were assigned.

        ``order`` lists the closing rows in the order of assignment and
        ``batches`` the ``(weight, rows)`` of their training batches, or None
        where every row counts alike. The rule is e-means'
        (:class:`ClosingLog`): a stale row is assigned again to the final
        centroids, with ``search``, and a row whose centroid was split
        afterwards follows the splits, each time to the nearer of the two
        centroids. The closing sums hold every row under the centroid it was
        assigned to, except the stale rows, which were dropped when their
        centroid moved. So only a row that is stale or has a split to follow
        is read again, only a row whose centroid changes is moved between the
        sums, and the rows each centroid holds in the end are counted batch
        by batch with integer atomics, as exactly as training counts them.
        The host reads the revival checks and one row mask, which finds the
        stale rows. The full search and the
        BF16 gather are compiled per number of rows: ``padded`` pads the calls
        that assign the stale rows to sizes that recur, and the two-level
        search, which takes any number of rows, gathers them without that
        kernel. Returns what :func:`reroute_stats` returns for the moved rows,
        the weight each centroid holds, and the final labels.
        """
        bf16, k = self.precision == "bfloat16", int(self.n_clusters)
        labels, stale, since, splits = log.finish()
        counted = current = labels
        positions = np.flatnonzero(np.asarray(stale))
        if positions.size:
            batch_size = self.recipe_["batch_size"]
            chunks = (_search_chunks(positions.size, batch_size) if padded else
                      [(min(batch_size, positions.size - start),) * 2
                       for start in range(0, positions.size, batch_size)])
            found, start = [], 0
            for taken, size in chunks:
                rows = order[mx.array(np.resize(positions[start:start + taken], size).astype(np.int32))]
                batch = data[rows].astype(mx.bfloat16) if bf16 and not padded else (
                    gather_bf16(data, rows) if bf16 else data[rows])
                found.append(search(batch)[:taken])
                mx.eval(found[-1])
                start += taken
            found = (found[0] if len(found) == 1 else mx.concatenate(found)).astype(mx.uint32)
            # The stale rows take what was found for them, in their order.
            rank = mx.cumsum(stale.astype(mx.int32)) - 1
            current = mx.where(stale, found[mx.maximum(rank, 0)], labels)
            counted = mx.where(stale, mx.array(UNCOUNTED, mx.uint32), labels)
        weights = None if batches is None else mx.array(np.repeat(
            np.array([weight for weight, _ in batches], np.float32), [rows for _, rows in batches]))
        moved, routed = reroute_stats(data, order, counted, current, since, splits, centers, weights, half=bf16)
        if batches is None:
            return moved, histogram(routed, k).astype(mx.float32), routed
        # One float32 accumulator per centroid over the whole fit would round
        # every added weight the same way: count each batch, then weigh it.
        held, start = mx.zeros((k,), mx.float32), 0
        for index, (weight, rows) in enumerate(batches):
            held = held + weight * histogram(routed[start:start + rows], k).astype(mx.float32)
            start += rows
            if index % 32 == 31:
                mx.async_eval(held)
        return moved, held, routed

    def train_device(self, prepared, *, capture_assignments=False):
        """Run a complete fit from prepared inputs, returning resident outputs.

        Reusing ``prepared`` restarts from the same initial centers and seed.
        Nothing is read back from the GPU between batches, but for the
        revival checks named below. Optional labels are captured during the
        final pass with the training search; rows it did not visit have
        label -1. With ``revival='cost'`` a fit in which
        centroids moved while its closing rows were assigned ends by sorting
        those rows out (see the class notes): the revival checks and one row
        mask are read back, the mask to find the rows of moved centroids,
        which are assigned again. The captured labels are then those the
        closing means were taken over. The checks are kept on the GPU until
        then, one int32 per centroid each; where they would exceed 128 MiB
        (512 checks at 65,536 centroids) they are read back during training.
        """
        if not isinstance(prepared, PreparedEMeansFit) or prepared.signature != self._configuration_signature():
            raise ValueError("prepared inputs do not match this estimator configuration")
        started = time.perf_counter()
        with mx.stream(mx.gpu):
            data, centers = prepared.data, prepared.initial
            n, d = data.shape
            k = int(self.n_clusters)
            recipe = self.recipe_ = dict(prepared.recipe)
            self._offset_mx = prepared.offset
            bf16 = self.precision == "bfloat16"
            two_level = recipe["search"] == "two_level"
            # ``auto`` verifies the saving it expected: after the first batch,
            # after the first revival check, and at every pass boundary.
            guarded = two_level and self.assignment == "auto"
            recipe["search_fallback_step"] = None
            recency = recipe["closing"] == "recency_weighted"
            cell_count, n_probe = recipe["n_cells"], recipe["n_probe"]
            batch_size = recipe["batch_size"]
            mass = mx.full((k,), recipe["init_usage"], dtype=mx.float32)
            split_rng = np.random.RandomState(prepared.seed)
            cell_rng = np.random.RandomState((prepared.seed * 7919 + 17) % 2**32)
            total_splits = mx.array(0, dtype=mx.int32)
            close_sums, close_counts = mx.zeros((k, d), mx.float32), mx.zeros((k,), mx.float32)
            child = mx.full((k,), -1, dtype=mx.int32)
            cells, since_build, builds = None, 0, 0
            history, final_labels = [], []
            step = rows_done = 0
            last_epoch = len(recipe["epoch_rows"]) - 1
            cost = recipe["revival"] == "cost"
            if cost:
                # Unit starting axes from a fixed key, so that a seed's fit repeats.
                axes = _normalize(mx.random.normal((k, d), key=mx.random.key(prepared.seed)))
                long_axis, removal = mx.zeros((k, d), mx.float32), mx.zeros((k,), mx.float32)
                # The rows behind the closing mean are sorted out when training ends.
                closing_log, window, weights = ClosingLog(k), [], []
            for epoch, rows in enumerate(recipe["epoch_rows"]):
                epoch_start = time.perf_counter()
                order = mx.array(np.random.RandomState(
                    epoch_seed(prepared.seed, epoch, distinct=cost)).permutation(n), dtype=mx.int32)
                objectives, evaluations = [], []
                # Comparisons of the searches alone; cell builds are amortized.
                scans, scanned_rows = [], 0
                searched = "two_level" if two_level else "dense"
                for start in range(0, rows, batch_size):
                    batch_order = order[start:min(start + batch_size, rows)]
                    count = batch_order.shape[0]
                    batch = gather_bf16(data, batch_order) if bf16 else data[batch_order]
                    pending = []
                    if two_level:
                        # Most splits happen during the first pass: re-file the
                        # centroids after every revival check there, so that new
                        # children land in their own cells.
                        first_pass = rows_done < n
                        every = recipe["check_unused_every"] if first_pass else recipe["rebuild_every"]
                        if cells is None or since_build >= every:
                            iterations = (recipe["first_build_iterations"] if cells is None else
                                          recipe["first_pass_rebuild_iterations"] if first_pass else
                                          recipe["rebuild_iterations"])
                            search_centers = centers if bf16 else centers - self._offset_mx
                            cells = build_cells(search_centers, cell_count, iterations,
                                                previous=cells, rng=cell_rng)
                            child = mx.full((k,), -1, dtype=mx.int32)
                            evaluations.append(mx.array(float(k * cell_count * (iterations + 1))))
                            since_build, builds = 0, builds + 1
                            pending.extend(cells.arrays())
                        since_build += 1
                        mirror, norms = sorted_mirror(
                            centers, cells, offset=None if bf16 else self._offset_mx,
                            precision=self.precision)
                        search_batch = batch if bf16 else batch - self._offset_mx
                        if cost:
                            labels, _, evaluated, margins = two_level_assign(
                                search_batch, mirror, norms, cells, n_probe, child, second=True)
                        else:
                            labels, _, evaluated = two_level_assign(
                                search_batch, mirror, norms, cells, n_probe, child)
                        distances = selected_distances(
                            batch, centers.astype(mx.bfloat16) if bf16 else centers, labels)
                        evaluations.append(evaluated)
                        scans.append(evaluated)
                        scanned_rows += count
                    else:
                        if cost:
                            labels, distances, margins = self._assign(batch, centers, second=True)
                        else:
                            labels, distances = self._assign(batch, centers)
                        evaluations.append(mx.array(float(count * k)))
                    rows_done += count
                    sums, counts = batch_stats(batch, labels, k)
                    if cost:
                        axis_sums, costs = removal_stats(batch, labels, margins, centers, axes)
                    objectives.append(mx.sum(distances))
                    omega = closing_weight(recipe, n, epoch, rows_done)
                    if omega is not None:
                        close_sums = close_sums + (sums if omega == 1.0 else omega * sums)
                        close_counts = close_counts + (counts if omega == 1.0 else omega * counts)
                        if cost:
                            closing_log.rows(labels)
                            weights.append((omega, count))
                    recorded = []
                    if capture_assignments and epoch == last_epoch:
                        final_labels.append(labels)
                    alpha = scheduled_alpha(recipe["alpha0"], step, recipe["total_steps"])
                    previous_mass = mass
                    if bf16:
                        centers, mass = ema_update(centers, mass, sums, counts, alpha, decay=1.0 - alpha)
                    else:
                        centers, mass = ema_update(centers, mass, sums, counts, alpha)
                    if alpha == 1.0:
                        mass = mx.where(counts > 0, mass, previous_mass)
                    if cost:
                        long_axis, removal, axes, lengths = removal_update(
                            long_axis, removal, axis_sums, costs, axes, alpha)
                    check = (step + 1) % recipe["check_unused_every"] == 0
                    if check and cost:
                        plan = removal_plan(removal, mass, lengths)
                        centers, mass, long_axis, removal, axes, nsplit, _ = revive_by_cost(
                            centers, mass, long_axis, removal, axes, lengths, plan, prepared.bounds,
                            precision=self.precision)
                        total_splits = total_splits + nsplit
                        if two_level:
                            # A moved centroid stays filed in its old cell until
                            # the next build; its donor links to it meanwhile.
                            child = record_splits(child, plan)
                        if omega is not None:
                            recorded = closing_log.check(plan)
                            # The closing rows of a moved centroid are no longer its
                            # own: they are assigned again when training ends.
                            close_sums = mx.where(plan[0][:, None], 0.0, close_sums)
                            close_counts = mx.where(plan[0], 0.0, close_counts)
                    elif check and recipe["revival"] == "mass":
                        uniform = mx.array(split_rng.random_sample(k), dtype=mx.float32)
                        plan = split_plan(mass, uniform, recipe["unused_threshold"])
                        centers, mass, nsplit, _ = revive(
                            centers, mass, uniform, recipe["unused_threshold"],
                            recipe["split_epsilon"], precision=self.precision, plan=plan)
                        total_splits = total_splits + nsplit
                        if two_level:
                            child = record_splits(child, plan)
                        if recency:
                            close_sums, close_counts = split_closing(close_sums, close_counts, plan)
                    pending.extend((centers, mass, objectives[-1], evaluations[-1], total_splits,
                                    close_sums, close_counts, child))
                    if cost:
                        pending.extend((long_axis, removal, axes))
                        pending.extend(recorded)
                    if (capture_assignments and epoch == last_epoch) or (cost and omega is not None):
                        pending.append(labels)
                    mx.async_eval(*pending)
                    step += 1
                    if guarded and two_level and step in (1, recipe["check_unused_every"]):
                        if float(mx.sum(mx.stack(scans)).item()) > _AUTO_MAX_FRACTION * scanned_rows * k:
                            two_level, recipe["search_fallback_step"] = False, step
                objective = float(mx.sum(mx.stack(objectives)).item()) if objectives else 0.0
                evaluated = float(np.asarray(mx.stack(evaluations)).sum(dtype=np.float64)) if evaluations else 0.0
                mx.eval(centers, mass, total_splits)
                stat = {"epoch": epoch + 1, "rows": rows, "steps": step,
                        "moving_objective": objective, "moving_mse": objective / rows if rows else 0.,
                        "seconds": time.perf_counter() - epoch_start,
                        "cumulative_seconds": time.perf_counter() - started,
                        "splits": int(total_splits.item()),
                        "evaluated_distances": evaluated,
                        "evaluated_fraction": evaluated / (rows * k) if rows else 0.,
                        "cell_builds": builds, "search": searched}
                history.append(stat)
                if cost and (recency or epoch == last_epoch):
                    window.append(order[:rows])
                if guarded and two_level and scans and (
                        float(mx.sum(mx.stack(scans)).item()) > _AUTO_MAX_FRACTION * scanned_rows * k):
                    two_level, recipe["search_fallback_step"] = False, step
                if self.verbose:
                    print(f"o-means pass {epoch + 1}: {rows} rows, moving MSE={stat['moving_mse']:.7g}, "
                          f"{stat['evaluated_fraction']:.3f} of dense, {stat['seconds']:.3f}s", flush=True)
            rerouted = None
            if cost and int(closing_log.moves.item()) > 0:
                # Centroids moved while the closing rows were assigned: the rows
                # are sorted out before the means are taken.
                if two_level:
                    # Moved centroids are still filed where they came from:
                    # file the final centroids again, and search without links.
                    filed = build_cells(centers if bf16 else centers - self._offset_mx, cell_count, 0,
                                        previous=cells, rng=cell_rng)
                    mirror, norms = sorted_mirror(
                        centers, filed, offset=None if bf16 else self._offset_mx, precision=self.precision)
                    unlinked = mx.full((k,), -1, dtype=mx.int32)

                    def search(batch):
                        return two_level_assign(batch if bf16 else batch - self._offset_mx,
                                                mirror, norms, filed, n_probe, unlinked)[0]
                else:
                    def search(batch):
                        return self._assign(batch, centers)[0]
                moved, held, rerouted = self._sort_out_closing(
                    data, window[0] if len(window) == 1 else mx.concatenate(window), closing_log, centers,
                    weights if recency else None, search, padded=not two_level)
                # A centroid's sums follow its rows: what moved, measured from
                # its position, and its position times the weight it gained.
                close_sums = close_sums + moved + centers * (held - close_counts)[:, None]
                close_counts = held
            # A centroid with no closing mass, or a negligible weighted mass,
            # keeps its EMA position.
            closed = close_counts > (1e-3 if recency else 0)
            closing = mx.where(closed[:, None],
                               close_sums / mx.where(closed, close_counts, 1)[:, None], centers)
            captured = None
            if capture_assignments:
                if rerouted is not None:
                    # The labels the closing means were taken over, for the last pass.
                    final_labels = [rerouted[rerouted.shape[0] - history[-1]["rows"]:]]
                moving_labels = mx.concatenate(final_labels).astype(mx.int32)
                captured = mx.full((n,), -1, dtype=mx.int32)
                captured[order[:len(moving_labels)]] = moving_labels
                captured = captured.astype(mx.int64)
            pending = [closing, centers, total_splits]
            if captured is not None:
                pending.append(captured)
            mx.eval(*pending)
            return DeviceEMeansFit(closing, centers, closing, None, captured,
                                   tuple(history), total_splits, step, len(history),
                                   time.perf_counter() - started)
