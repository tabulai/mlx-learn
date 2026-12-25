"""Which closing mean should cost-based revival use in o-means?

One training run per (data, seed, budget, revival rule) keeps what every
closing rule needs side by side, so the rules are compared on identical
centroid trajectories. The loop below repeats ``OMeans.train_device`` for
float32 operands (``library_check`` compares the two).

O-means closes with a mean over the whole run, each batch weighted by its
recency, below two epochs, and with the mean of the last pass from two epochs
up. Centroids keep moving under the cost rule, so the rows behind a closing
mean were partly assigned to centroids that moved later. Two families of
rules deal with that.

Rules that adjust the closing sums at each move, with nothing kept per row:

  plain     nothing: every row counts for the centroid it was assigned to
  halve     donor and moved centroid receive half of the donor's closing sums
            (the library's rule for mass-based splits in a recency-weighted mean)
  shift     as ``halve``, and each half's closing mean is displaced by the
            vector from the donor's position before the split to that
            centroid's position after it ("displaced halves")
  clear     both start again from the rows assigned afterwards
  mover     only the moved centroid starts again
  first     ``plain``, with the EMA position for every centroid a move of the
            closing rows involved (the first rule of e-means, replaced there)

Rules that keep the labels of the closing rows and sort them out at the end
(``ClosingLog`` of e-means):

  search    a row whose centroid moved afterwards (a stale row) is assigned
            again to the final centroids with a full search; nothing else
  reroute   as ``search``, and a row whose centroid was split afterwards goes
            to the nearer of that centroid and the one that took the other
            half at the first such split, unless that one moved again (the
            library's closing until the lineage replaced it)
  lineage   as ``search``, and a row whose centroid was split afterwards
            follows the splits in turn: at each one it goes to the nearer of
            its centroid and the other half, and then follows the later
            splits of the centroid it went to; a split whose other half moved
            again is passed over (what ``EMeans`` does for its last pass, and
            ``OMeans`` under the full search)
  .../2level
            the stale rows assigned again with the two-level search over the
            cells and links as training left them
  .../refiled
            the same after filing the final centroids in the cells again,
            without links (``lineage/refiled`` is what ``OMeans`` does under
            the two-level search)
  lineage/all
            as ``lineage``, but a row takes the nearest of all the centroids
            its splits lead to, down every branch, where ``lineage`` decides
            at each split and follows one branch (a kernel of this script;
            not implemented in the library)
  again     every closing row is assigned again to the final centroids with a
            full search (one more assignment of the closing rows: the bound)

Below two epochs each of these is the recency-weighted mean of its rows, and
``.../uniform`` is the same rule with every closing row counting alike.
``ema`` returns the EMA positions.

The ``lineage`` rules walk the splits with the library's kernel. The same
walk written on the host from the recorded checks (``lineage`` below) is
compared with it row by row; a record's ``lineage_host_differs`` counts the
rows on which the two end at different centroids.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "emeans-cost-revival-2026-11-24"))

import assess  # noqa: E402
from assess import base  # noqa: E402

from mlxlearn._kernels.e_means import (  # noqa: E402
    assign,
    batch_stats,
    ema_update,
    lineage_route,
    removal_stats,
    removal_update,
)
from mlxlearn._kernels.o_means import (  # noqa: E402
    build_cells,
    record_splits,
    sorted_mirror,
    two_level_assign,
)
from mlxlearn.cluster import OMeans  # noqa: E402
from mlxlearn.cluster._e_means import (  # noqa: E402
    ClosingLog,
    _normalize,
    epoch_seed,
    removal_plan,
    revive,
    revive_by_cost,
    split_plan,
)
from mlxlearn.cluster._o_means import split_closing  # noqa: E402
from mlxlearn.cluster._o_schedule import closing_weight  # noqa: E402
from mlxlearn.cluster._recipe import scheduled_alpha  # noqa: E402

FAMILIES = ("plain", "halve", "shift", "clear", "mover")
SEARCH_ROWS = 32768
SHOWN = ("ema", "plain", "halve", "shift", "first", "search", "reroute", "reroute/refiled", "lineage",
         "lineage/2level", "lineage/refiled", "lineage/uniform", "lineage/all", "lineage/all/refiled", "again",
         "again/uniform")
# Deepest chain of splits ``lineage/all`` walks down; deeper branches are not entered.
TREE_DEPTH = 24


def displaced(sums, counts, plan, before, after):
    """Halves of the donor's closing sums, displaced with the two centroids."""
    is_child, is_donor, source = plan[:3]
    # Both ends take the donor's half: a child from its donor, a donor from itself.
    donor = mx.where(is_child, source, mx.arange(source.shape[0], dtype=source.dtype))
    half = (counts * 0.5)[donor]
    moved = (sums * 0.5)[donor] + half[:, None] * (after - before[donor])
    involved = is_child | is_donor
    return mx.where(involved[:, None], moved, sums), mx.where(involved, half, counts)


def after_move(name, pair, plan, before, after):
    sums, counts = pair
    is_child, is_donor = plan[0], plan[1]
    if name == "plain":
        return pair
    if name == "halve":
        return split_closing(sums, counts, plan)
    if name == "shift":
        return displaced(sums, counts, plan, before, after)
    cleared = is_child | is_donor if name == "clear" else is_child
    return mx.where(cleared[:, None], 0.0, sums), mx.where(cleared, 0.0, counts)


def _by_donor(events, span):
    """The splits of ``events`` sorted by donor and time: donors, children, times, and their sort key."""
    source = np.concatenate([donors for _, donors, _ in events]).astype(np.int64)
    target = np.concatenate([children for _, _, children in events]).astype(np.int64)
    born = np.concatenate([np.full(len(donors), time) for time, donors, _ in events]).astype(np.int64)
    by = np.argsort(source * span + born, kind="stable")
    return source[by], target[by], born[by], (source * span + born)[by]


def first_twins(labels, stale, events, moved_at):
    """The other half of the first later split of each row's centroid, or -1.

    A stale row has none, and neither has a row whose first later split gave
    its other half to a centroid that moved again: the rule of ``reroute``.
    """
    twins = np.full(len(labels), -1, np.int64)
    if not sum(len(donors) for _, donors, _ in events):
        return twins
    span = len(labels) + 1
    source, target, born, key = _by_donor(events, span)
    position = np.searchsorted(key, labels * span + np.arange(len(labels)), side="right")
    inside = position < len(key)
    position = np.minimum(position, len(key) - 1)
    follows = inside & (source[position] == labels) & ~stale
    child, time = target[position], born[position]
    return np.where(follows & (moved_at[child] == time), child, twins)


def nearer(batch, labels, twins, centers):
    """Each row's label, or its twin where that one is nearer (the lower index at equal distance)."""
    other = mx.where(twins < 0, labels.astype(mx.int32), twins)
    near = mx.sum(mx.square(batch - centers[labels]), axis=1)
    far = mx.sum(mx.square(batch - centers[other]), axis=1)
    return mx.where((far < near) | ((far == near) & (other < labels.astype(mx.int32))), other,
                    labels.astype(mx.int32)).astype(mx.uint32)


def tree_route(x, labels, since, splits, centers):
    """The nearest of all the centroids each row's later splits lead to.

    Where :func:`mlxlearn._kernels.e_means.lineage_route` decides at each
    split and follows the half it took, this walks down every branch: the
    row's centroid, the other half of each of its later splits, the other
    halves of their later splits, and so on. Returns uint32 labels and the
    number of centroids each row was compared with.
    """
    n, d = x.shape
    kernel = mx.fast.metal_kernel(
        name="omeans_study_tree_route",
        input_names=["x", "labels", "since", "offsets", "times", "children", "centers", "shape"],
        output_names=["routed", "visited"], source=r"""
        const uint row = thread_position_in_grid.x / 32;
        const uint lane = thread_index_in_simdgroup;
        if (row >= uint(shape[0])) return;
        const uint own = uint(labels[row]);
        uint best = own, seen = 0;
        float nearest = 0;
        uint event = uint(offsets[own]), last = uint(offsets[own + 1]);
        while (event < last && int(times[event]) <= int(since[row])) ++event;
        if (event < last) {
            for (uint f = lane; f < D; f += 32) {
                const float a = float(x[row * D + f]) - centers[own * D + f];
                nearest += a * a;
            }
            nearest = metal::simd_sum(nearest);
        }
        uint kept_event[DEPTH], kept_last[DEPTH];
        uint depth = 0;
        while (true) {
            if (event >= last) {
                if (depth == 0) break;
                --depth;
                event = kept_event[depth];
                last = kept_last[depth];
                continue;
            }
            const uint other = uint(children[event]);
            const int born = int(times[event]);
            ++event;
            float far = 0;
            for (uint f = lane; f < D; f += 32) {
                const float b = float(x[row * D + f]) - centers[other * D + f];
                far += b * b;
            }
            far = metal::simd_sum(far);
            ++seen;
            if (far < nearest || (far == nearest && other < best)) {
                best = other;
                nearest = far;
            }
            // The other half's own later splits.
            uint next = uint(offsets[other]);
            const uint stop = uint(offsets[other + 1]);
            while (next < stop && int(times[next]) <= born) ++next;
            if (next < stop && depth < DEPTH) {
                kept_event[depth] = event;
                kept_last[depth] = last;
                ++depth;
                event = next;
                last = stop;
            }
        }
        if (lane == 0) {
            routed[row] = best;
            visited[row] = seen;
        }
        """)
    return kernel(inputs=[x, labels, since, *splits, centers, mx.array([n] + [0] * 7, mx.int32)],
                  template=[("D", d), ("DEPTH", TREE_DEPTH)], grid=(n * 32, 1, 1), threadgroup=(256, 1, 1),
                  output_shapes=[(n,), (n,)], output_dtypes=[mx.uint32, mx.uint32], stream=mx.gpu)


class Finished:
    """A closing log after training, from which several closings start alike."""

    def __init__(self, log, events):
        labels, stale, since, splits = log.finish()
        mx.eval(labels, stale, since, *splits)
        self.done = log.done
        self.labels = np.array(labels).astype(np.int64)
        self.stale = np.array(stale)
        self.since, self.splits = since, splits
        self.moved_at = np.array(log.moved_at).astype(np.int64)
        self.twins = first_twins(self.labels, self.stale, events, self.moved_at)
        self.visited = 0  # centroids ``lineage/all`` compared rows with


def rebuild(data, window, centers, k, finished, spans, search, step):
    """Closing sums of the rows under their sorted-out labels (e-means' closing, written out).

    The stale rows are assigned again with ``search``. With ``step``
    ``"lineage"`` the other rows follow the later splits of their centroid,
    with ``"all"`` they take the nearest of all the centroids those splits
    lead to, with ``"first"`` they go to the nearer of their centroid and the
    other half of the first later split, and with ``"none"`` they stay. The sums
    are taken batch by batch with the weights of ``spans``. Returns the sums,
    the counts and the final labels.
    """
    labels = finished.labels.copy()
    positions = np.flatnonzero(finished.stale)
    for begin in range(0, len(positions), SEARCH_ROWS):
        part = positions[begin:begin + SEARCH_ROWS]
        # Pad by repetition: assignment kernels are compiled per number of rows.
        padded = mx.array(np.resize(part, SEARCH_ROWS).astype(np.int32))
        labels[part] = np.asarray(search(data[window[padded]])[:len(part)])
    labels, twins = mx.array(labels.astype(np.uint32)), mx.array(finished.twins.astype(np.int32))
    sums, counts = mx.zeros((k, data.shape[1]), mx.float32), mx.zeros((k,), mx.float32)
    start, routed = 0, []
    for stop, weight in spans:
        batch = data[window[start:stop]]
        if step == "lineage":
            final = lineage_route(batch, labels[start:stop], finished.since[start:stop], finished.splits, centers)
        elif step == "all":
            final, visited = tree_route(batch, labels[start:stop], finished.since[start:stop], finished.splits,
                                        centers)
            finished.visited += int(mx.sum(visited).item())
        elif step == "first":
            final = nearer(batch, labels[start:stop], twins[start:stop], centers)
        else:
            final = labels[start:stop]
        batch_sums, batch_counts = batch_stats(batch, final, k)
        if weight is not None:
            batch_sums, batch_counts = weight * batch_sums, weight * batch_counts
        sums, counts = sums + batch_sums, counts + batch_counts
        routed.append(final)
        mx.eval(sums, counts, final)
        start = stop
    return sums, counts, np.concatenate([np.asarray(part) for part in routed]).astype(np.int64)


def lineage(labels, stale, events, moved_at, route, rounds=64):
    """Follow every later split of each row's centroid on the host, one split per round.

    ``labels`` are the closing rows' labels in the order of assignment, the
    stale ones already assigned again. ``events`` lists ``(time, donors,
    children)`` of the checks, ``moved_at`` the time each centroid last moved
    and ``route(labels, twins)`` returns the nearer of each row's centroid and
    its twin. Returns the final labels and the number of rounds that moved a row.
    """
    labels = labels.astype(np.int64).copy()
    if not sum(len(donors) for _, donors, _ in events):
        return labels, 0
    span = len(labels) + 1
    source, target, born, key = _by_donor(events, span)
    # A row follows the splits after the moment it was assigned; a stale row follows none.
    since = np.where(stale, span, np.arange(len(labels)))
    used = 0
    for _ in range(rounds):
        position = np.searchsorted(key, labels * span + since, side="right")
        inside = position < len(key)
        position = np.minimum(position, len(key) - 1)
        follows = inside & (source[position] == labels) & (since < span)
        if not follows.any():
            break
        child, time = target[position], born[position]
        twins = np.where(follows & (moved_at[child] == time), child, -1)
        if (twins >= 0).any():
            labels = route(labels, twins)
            used += 1
        # The next round looks at the splits after this one, of whichever half the row took.
        since = np.where(follows, time, span)
    return labels, used


def fit(x, k, epochs, seed, revival, *, assignment="two_level", options=None, misses=False,
        refile="schedule", time_routes=False):
    """One float32 fit; returns the closing rules' centroids and details.

    ``refile="schedule"`` is the library's cadence for the cells. ``"check"``
    also files the centroids again after every revival check of the later
    passes, as the first pass does (an experiment, not a library option).
    """
    model = OMeans(k, max_iter=epochs, random_state=seed, revival=revival, assignment=assignment,
                   compute_labels=False, **(options or {}))
    prepared = model.prepare_device(x)
    recipe = dict(prepared.recipe)
    data, centers, offset = prepared.data, prepared.initial, prepared.offset
    n, d = data.shape
    cost = recipe["revival"] == "cost"
    recency = recipe["closing"] == "recency_weighted"
    two_level = recipe["search"] == "two_level"
    cell_count, n_probe, batch_size = recipe["n_cells"], recipe["n_probe"], recipe["batch_size"]
    every_check = recipe["check_unused_every"]
    mass = mx.full((k,), recipe["init_usage"], dtype=mx.float32)
    split_rng = np.random.RandomState(prepared.seed)
    cell_rng = np.random.RandomState((prepared.seed * 7919 + 17) % 2**32)
    families = FAMILIES if cost else ("plain", "halve")
    acc = {name: (mx.zeros((k, d), mx.float32), mx.zeros((k,), mx.float32)) for name in families}
    touched = mx.zeros((k,), mx.bool_)
    child = mx.full((k,), -1, dtype=mx.int32)
    cells, since_build, since_lloyd, builds = None, 0, 0, 0
    step = rows_done = 0
    if cost:
        axes = _normalize(mx.random.normal((k, d), key=mx.random.key(prepared.seed)))
        long_axis, removal = mx.zeros((k, d), mx.float32), mx.zeros((k,), mx.float32)
    log, window, spans, events = ClosingLog(k), [], [], []
    moves, miss, evaluated_total = [], [], []
    for epoch, rows in enumerate(recipe["epoch_rows"]):
        order = mx.array(np.random.RandomState(
            epoch_seed(prepared.seed, epoch, distinct=cost)).permutation(n), dtype=mx.int32)
        miss.append([])
        closing_pass = False
        for start in range(0, rows, batch_size):
            batch_order = order[start:min(start + batch_size, rows)]
            count = batch_order.shape[0]
            batch = data[batch_order]
            pending = []
            if two_level:
                first_pass = rows_done < n
                lloyd = not first_pass and (
                    since_lloyd if refile == "check" else since_build) >= recipe["rebuild_every"]
                again = since_build >= every_check and (first_pass or refile == "check")
                if cells is None or lloyd or again:
                    iterations = (recipe["first_build_iterations"] if cells is None else
                                  recipe["rebuild_iterations"] if lloyd else
                                  recipe["first_pass_rebuild_iterations"])
                    cells = build_cells(centers - offset, cell_count, iterations, previous=cells, rng=cell_rng)
                    child = mx.full((k,), -1, dtype=mx.int32)
                    since_build, builds = 0, builds + 1
                    if lloyd or first_pass:
                        since_lloyd = 0
                    pending.extend(cells.arrays())
                since_build += 1
                since_lloyd += 1
                mirror, norms = sorted_mirror(centers, cells, offset=offset, precision="float32")
                search_batch = batch - offset
                if cost:
                    labels, _, evaluated, margins = two_level_assign(
                        search_batch, mirror, norms, cells, n_probe, child, second=True)
                else:
                    labels, _, evaluated = two_level_assign(search_batch, mirror, norms, cells, n_probe, child)
                if misses:
                    full = assign(search_batch, centers - offset)[0]
                    miss[-1].append(mx.mean((full != labels).astype(mx.float32)))
                    pending.append(miss[-1][-1])
                evaluated_total.append(evaluated)
            elif cost:
                labels, _, margins = model._assign(batch, centers, second=True)
                evaluated_total.append(mx.array(float(count * k)))
            else:
                labels, _ = model._assign(batch, centers)
                evaluated_total.append(mx.array(float(count * k)))
            rows_done += count
            sums, counts = batch_stats(batch, labels, k)
            if cost:
                axis_sums, costs = removal_stats(batch, labels, margins, centers, axes)
            omega = closing_weight(recipe, n, epoch, rows_done)
            if omega is not None:
                closing_pass = True
                acc = {name: (s + omega * sums, c + omega * counts) for name, (s, c) in acc.items()}
                log.rows(labels)
                spans.append((log.done, omega))
                pending.append(labels)
            alpha = scheduled_alpha(recipe["alpha0"], step, recipe["total_steps"])
            previous_mass = mass
            centers, mass = ema_update(centers, mass, sums, counts, alpha)
            if alpha == 1.0:
                mass = mx.where(counts > 0, mass, previous_mass)
            if cost:
                long_axis, removal, axes, lengths = removal_update(
                    long_axis, removal, axis_sums, costs, axes, alpha)
            check = (step + 1) % every_check == 0
            plan = None
            if check and cost:
                plan = removal_plan(removal, mass, lengths)
                before = centers
                centers, mass, long_axis, removal, axes, number, _ = revive_by_cost(
                    centers, mass, long_axis, removal, axes, lengths, plan, prepared.bounds)
            elif check and recipe["revival"] == "mass":
                uniform = mx.array(split_rng.random_sample(k), dtype=mx.float32)
                plan = split_plan(mass, uniform, recipe["unused_threshold"])
                before = centers
                centers, mass, number, _ = revive(centers, mass, uniform, recipe["unused_threshold"],
                                                  recipe["split_epsilon"], plan=plan)
            if plan is not None:
                if two_level:
                    child = record_splits(child, plan)
                if omega is not None:
                    acc = {name: after_move(name, pair, plan, before, centers) for name, pair in acc.items()}
                    touched = touched | plan[0] | plan[1]
                    if cost:
                        pending.extend(log.check(plan))
                        donors = np.flatnonzero(np.asarray(plan[1]))
                        events.append((log.done, donors, np.asarray(plan[3])[donors].astype(np.int64)))
                moves.append((epoch, rows_done, number, omega is not None))
            pending += [centers, mass, child, touched, evaluated_total[-1]]
            pending += [value for pair in acc.values() for value in pair]
            if cost:
                pending.extend((long_axis, removal, axes))
            mx.eval(*pending)
            step += 1
        if closing_pass:
            window.append(order[:rows])
    window = window[0] if len(window) == 1 else mx.concatenate(window)
    weighted = [(stop, None if omega == 1.0 else omega) for stop, omega in spans]
    alike = [(stop, None) for stop, _ in spans]
    ema = np.array(centers)
    involved = np.array(touched)
    floor = 1e-3 if recency else 0.0
    model.recipe_ = recipe

    def close(pair, *, above=floor, prefer_ema=None):
        sums, counts = np.array(pair[0]).astype(np.float64), np.array(pair[1]).astype(np.float64)
        used = counts > above
        closing = np.where(used[:, None], sums / np.where(used, counts, 1.0)[:, None], ema)
        if prefer_ema is not None:
            closing = np.where(prefer_ema[:, None], ema, closing)
        return closing.astype(np.float32)

    out = {"ema": ema}
    for name, pair in acc.items():
        out[name] = close(pair)
    if cost:
        out["first"] = close(acc["plain"], prefer_ema=involved)

    # Every closing row assigned again to the final EMA centroids.
    again = [mx.zeros((k, d), mx.float32), mx.zeros((k,), mx.float32),
             mx.zeros((k, d), mx.float32), mx.zeros((k,), mx.float32)]
    start = 0
    for stop, omega in spans:
        batch = data[window[start:stop]]
        sums, counts = batch_stats(batch, model._assign(batch, centers)[0], k)
        again = [again[0] + omega * sums, again[1] + omega * counts, again[2] + sums, again[3] + counts]
        mx.eval(*again)
        start = stop
    out["again"] = close(again[:2])
    if recency:
        out["again/uniform"] = close(again[2:], above=0.0)

    detail = {"window_rows": log.done, "stale": 0, "twins": 0}
    closing_moves = int(sum(int(number.item()) for _, _, number, inside in moves if inside))
    if cost:
        finished = Finished(log, events)
        listed = int(np.asarray(finished.splits.offsets)[k])
        detail.update(stale=int(finished.stale.sum()), twins=int((finished.twins >= 0).sum()),
                      splits_followed=listed)

        def full_search(batch):
            return model._assign(batch, centers)[0]

        def rerouted(step, spans, search=full_search, *, labels=False):
            found = rebuild(data, window, centers, k, finished, spans, search, step)
            return found if labels else found[:2]

        out["search"] = close(rerouted("none", weighted))
        out["reroute"] = close(rerouted("first", weighted))
        *sums, walked = rerouted("lineage", weighted, labels=True)
        out["lineage"] = close(sums)
        *sums, nearest = rerouted("all", weighted, labels=True)
        out["lineage/all"] = close(sums)
        detail.update(all_visited=finished.visited, all_differs=int((nearest != walked).sum()))
        if time_routes:
            # Seconds of the two walks over the closing rows, next to gathering the rows alone.
            searched_labels = mx.array(rerouted("none", weighted, labels=True)[2].astype(np.uint32))

            def walk_seconds(step):
                best = float("inf")
                for _ in range(5):
                    mx.synchronize()
                    started, begin = time.perf_counter(), 0
                    for stop, _ in spans:
                        batch = data[window[begin:stop]]
                        part = (searched_labels[begin:stop], finished.since[begin:stop], finished.splits, centers)
                        mx.eval(batch if step == "gather" else lineage_route(batch, *part) if step == "lineage"
                                else tree_route(batch, *part)[0])
                        begin = stop
                    mx.synchronize()
                    best = min(best, time.perf_counter() - started)
                return best

            detail["walk_seconds"] = {step: walk_seconds(step) for step in ("gather", "lineage", "all")}
        if recency:
            out["reroute/uniform"] = close(rerouted("first", alike), above=0.0)
            out["lineage/uniform"] = close(rerouted("lineage", alike), above=0.0)
        if two_level:
            mirror, norms = sorted_mirror(centers, cells, offset=offset, precision="float32")

            def two_level_search(batch):
                return two_level_assign(batch - offset, mirror, norms, cells, n_probe, child)[0]

            refiled = build_cells(centers - offset, cell_count, 0, previous=cells, rng=cell_rng)
            refiled_mirror, refiled_norms = sorted_mirror(centers, refiled, offset=offset, precision="float32")
            unlinked = mx.full((k,), -1, dtype=mx.int32)

            def refiled_search(batch):
                return two_level_assign(batch - offset, refiled_mirror, refiled_norms, refiled, n_probe, unlinked)[0]

            out["reroute/2level"] = close(rerouted("first", weighted, two_level_search))
            out["reroute/refiled"] = close(rerouted("first", weighted, refiled_search))
            out["lineage/2level"] = close(rerouted("lineage", weighted, two_level_search))
            out["lineage/refiled"] = close(rerouted("lineage", weighted, refiled_search))
            out["lineage/all/refiled"] = close(rerouted("all", weighted, refiled_search))

        # The same walk on the host, from the recorded checks: the stale rows
        # assigned again with a full search, then every later split in turn.
        searched = rerouted("none", weighted, labels=True)[2]

        def route(labels, twins):
            routed, begin = [], 0
            for stop, _ in spans:
                routed.append(nearer(data[window[begin:stop]], mx.array(labels[begin:stop].astype(np.uint32)),
                                     mx.array(twins[begin:stop].astype(np.int32)), centers))
                mx.eval(routed[-1])
                begin = stop
            return np.concatenate([np.asarray(part) for part in routed]).astype(np.int64)

        host, detail["lineage_rounds"] = lineage(searched, finished.stale, events, finished.moved_at, route)
        detail["lineage_host_differs"] = int((host != walked).sum())
        detail["lineage_moved"] = int((walked != searched).sum())
        detail["first_moved"] = int((rerouted("first", weighted, labels=True)[2] != searched).sum())
    total_rows = sum(recipe["epoch_rows"])
    checks = [(epoch, int(number.item())) for epoch, _, number, _ in moves]
    detail.update({
        "steps": step, "batch_size": batch_size, "closing": recipe["closing"], "search": recipe["search"],
        "builds": builds, "n_cells": cell_count, "n_probe": n_probe, "refile": refile,
        "moves": int(sum(number for _, number in checks)), "closing_moves": closing_moves,
        "moves_by_pass": [int(sum(number for e, number in checks if e == epoch))
                          for epoch in range(len(recipe["epoch_rows"]))],
        "moves_by_check": [number for _, number in checks],
        "involved": int(involved.sum()),
        "evaluated_fraction": float(np.asarray(mx.stack(evaluated_total)).sum(dtype=np.float64)
                                    / (total_rows * k)),
        "missed_by_pass": [float(mx.mean(mx.stack(values)).item()) if values else None for values in miss],
    })
    return out, detail


def own_rule(mode, closing, search):
    """The loop's rule that the library applies."""
    if mode == "mass":
        return "halve" if closing == "recency_weighted" else "plain"
    return "lineage/refiled" if search == "two_level" else "lineage"


def library_check(x, score, k, epochs, seed, revival, assignment, options=None):
    """Held-out error of the library fit next to the loop's rule for it, and their largest difference."""
    model = OMeans(k, max_iter=epochs, random_state=seed, revival=revival, assignment=assignment,
                   compute_labels=False, **(options or {})).fit(x)
    closings, detail = fit(x, k, epochs, seed, revival, assignment=assignment, options=options)
    rule = own_rule(revival, detail["closing"], detail["search"])
    return (rule, score(model.cluster_centers_), score(closings[rule]),
            float(np.abs(model.cluster_centers_ - closings[rule]).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["deep1b-1M"])
    parser.add_argument("--k", type=int, default=16384)
    parser.add_argument("--seeds", nargs="+", type=int, default=[10])
    parser.add_argument("--epochs", nargs="+", type=float, default=[1.0, 2.0])
    parser.add_argument("--modes", nargs="+", default=["mass", "cost"])
    parser.add_argument("--assignment", default="two_level", choices=["two_level", "dense"])
    parser.add_argument("--misses", action="store_true", help="also count rows that miss their nearest centroid")
    parser.add_argument("--refile", default="schedule", choices=["schedule", "check"],
                        help="'check' files the centroids again after every revival check of the later passes")
    parser.add_argument("--time-walks", action="store_true",
                        help="also time the two walks down the splits over the closing rows")
    parser.add_argument("--check-library", action="store_true",
                        help="compare the library's fits with the loop's rule for them, and stop")
    parser.add_argument("--faiss-source", type=Path, default=assess.FAISS_SOURCE)
    parser.add_argument("--cache", type=Path, default=assess.CACHE)
    parser.add_argument("--output")
    args = parser.parse_args()
    assess.FAISS_SOURCE, assess.CACHE = args.faiss_source, args.cache
    done = set()
    if args.output and Path(args.output).exists():
        # A run resumes by key: finished configurations are not repeated.
        with open(args.output) as handle:
            for line in handle:
                r = json.loads(line)
                done.add((r["dataset"], r["k"], r["seed"], r["epochs"], r["mode"], r["assignment"], r["refile"]))
    with mx.stream(mx.gpu):
        for name in args.datasets:
            x, test = assess.load(name)
            # A dataset given as ``<name>-train.npy`` is recorded by its name.
            label = Path(name).name.removesuffix("-train.npy")
            for seed in args.seeds:
                for epochs in args.epochs:
                    if args.check_library:
                        for revival in ("mass", "cost"):
                            rule, lib, loop, gap = library_check(x, partial(base.mse, vectors=test), args.k, epochs,
                                                                 seed, revival, args.assignment)
                            print(f"{label} seed={seed} epochs={epochs:g} {revival}: library {lib:.7g}, "
                                  f"loop rule {rule} {loop:.7g} ({100 * (loop / lib - 1):+.4f}%), "
                                  f"largest coordinate difference {gap:.2e}", flush=True)
                        continue
                    for mode in args.modes:
                        if (label, args.k, seed, epochs, mode, args.assignment, args.refile) in done:
                            continue
                        started = time.perf_counter()
                        closings, detail = fit(x, args.k, epochs, seed, mode, assignment=args.assignment,
                                               misses=args.misses, refile=args.refile, time_routes=args.time_walks)
                        record = {"dataset": label, "n": len(x), "d": x.shape[1], "k": args.k,
                                  "seed": seed, "epochs": epochs, "mode": mode, "assignment": args.assignment,
                                  **detail, "device": mx.device_info()["device_name"], "mlx": mx.__version__,
                                  "rules": {rule: {"test_mse": base.mse(centers, test)}
                                            for rule, centers in closings.items()}}
                        record["seconds"] = time.perf_counter() - started
                        if args.output:
                            with open(args.output, "a") as handle:
                                handle.write(json.dumps(record) + "\n")
                        own = "halve" if detail["closing"] == "recency_weighted" else "plain"
                        reference = record["rules"][own]["test_mse"]
                        print(f"{label} seed={seed} epochs={epochs:g} {mode}: "
                              + " ".join(f"{rule}={100 * (record['rules'][rule]['test_mse'] / reference - 1):+.2f}%"
                                         for rule in SHOWN if rule in record["rules"])
                              + f" | {own}={reference:.6g} moves={detail['moves_by_pass']}"
                              f" involved={detail['involved']} stale={detail['stale'] / detail['window_rows']:.2%}"
                              f" twins={detail['twins'] / detail['window_rows']:.2%}"
                              f" missed={detail['missed_by_pass']}", flush=True)


if __name__ == "__main__":
    main()
