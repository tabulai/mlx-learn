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

  reroute   a row whose centroid moved afterwards is assigned again to the
            final centroids with a full search; a row whose centroid was split
            afterwards goes to the nearer of that centroid and the one that
            took the other half (what ``EMeans`` does for its last pass, and
            ``OMeans`` under the full search)
  reroute/2level
            as ``reroute``, the rows of moved centroids assigned again with
            the two-level search over the final cells and links
  reroute/refiled
            as ``reroute/2level`` after filing the final centroids in the
            cells again, without links (what ``OMeans`` does under the
            two-level search)
  search    as ``reroute`` without the second step
  lineage   as ``reroute``, but a row follows every later split of its
            centroid in turn, not only the first: after each split it goes to
            the nearer half and then follows that centroid's next split
            (evaluated on the host; not implemented in the library)
  again     every closing row is assigned again to the final centroids with a
            full search (one more assignment of the closing rows: the bound)

Below two epochs each of these is the recency-weighted mean of its rows, and
``.../uniform`` is the same rule with every closing row counting alike.
``ema`` returns the EMA positions.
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
    removal_stats,
    removal_update,
    twin_route,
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
SHOWN = ("ema", "plain", "halve", "shift", "first", "search", "reroute", "reroute/2level", "reroute/refiled",
         "reroute/uniform", "lineage", "again", "again/uniform")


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


class Finished:
    """A closing log after training, from which several closings start alike."""

    def __init__(self, log, *, twins=True):
        labels, stale, twin = log.finish()
        mx.eval(labels, stale, twin)
        self.done = log.done
        self._labels = np.array(labels)
        self.stale = stale
        self.twins = twin if twins else mx.full(twin.shape, -1, mx.int32)

    def finish(self):
        # The closing writes into the labels: hand out a copy.
        return mx.array(self._labels), self.stale, self.twins


def rebuild(data, window, centers, k, finished, spans, search):
    """Closing sums of the rows under their sorted-out labels (e-means' closing, written out).

    The stale rows are assigned again with ``search``, the twin rows go to the
    nearer of their centroid and its twin, and the sums are taken batch by
    batch with the weights of ``spans``.
    """
    labels, stale, twins = finished.finish()
    positions = np.flatnonzero(np.asarray(stale))
    if positions.size:
        found = []
        for begin in range(0, len(positions), SEARCH_ROWS):
            part = positions[begin:begin + SEARCH_ROWS]
            # Pad by repetition: assignment kernels are compiled per number of rows.
            padded = mx.array(np.resize(part, SEARCH_ROWS).astype(np.int32))
            found.append(search(data[window[padded]])[:len(part)])
            mx.eval(found[-1])
        labels[mx.array(positions.astype(np.int32))] = found[0] if len(found) == 1 else mx.concatenate(found)
    sums, counts = mx.zeros((k, data.shape[1]), mx.float32), mx.zeros((k,), mx.float32)
    start = 0
    for stop, weight in spans:
        batch = data[window[start:stop]]
        batch_sums, batch_counts = batch_stats(
            batch, twin_route(batch, labels[start:stop], twins[start:stop], centers), k)
        if weight is not None:
            batch_sums, batch_counts = weight * batch_sums, weight * batch_counts
        sums, counts = sums + batch_sums, counts + batch_counts
        mx.eval(sums, counts)
        start = stop
    return sums, counts


def lineage(labels, stale, events, moved_at, route, rounds=12):
    """Follow every later split of each row's centroid, one split per round.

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
    source = np.concatenate([donors for _, donors, _ in events]).astype(np.int64)
    target = np.concatenate([children for _, _, children in events]).astype(np.int64)
    born = np.concatenate([np.full(len(donors), time) for time, donors, _ in events]).astype(np.int64)
    by = np.argsort(source * span + born, kind="stable")
    source, target, born = source[by], target[by], born[by]
    key = source * span + born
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
        refile="schedule"):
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
        finished = Finished(log)
        detail.update(stale=int(mx.sum(finished.stale).item()), twins=int(mx.sum(finished.twins >= 0).item()))

        def full_search(batch):
            return model._assign(batch, centers)[0]

        def rerouted(log, spans, search=full_search):
            return rebuild(data, window, centers, k, log, spans, search)

        out["reroute"] = close(rerouted(finished, weighted))
        out["search"] = close(rerouted(Finished(log, twins=False), weighted))
        if recency:
            out["reroute/uniform"] = close(rerouted(finished, alike), above=0.0)
        if two_level:
            mirror, norms = sorted_mirror(centers, cells, offset=offset, precision="float32")

            def two_level_search(batch):
                return two_level_assign(batch - offset, mirror, norms, cells, n_probe, child)[0]

            out["reroute/2level"] = close(rerouted(finished, weighted, two_level_search))
            refiled = build_cells(centers - offset, cell_count, 0, previous=cells, rng=cell_rng)
            refiled_mirror, refiled_norms = sorted_mirror(centers, refiled, offset=offset, precision="float32")
            unlinked = mx.full((k,), -1, dtype=mx.int32)

            def refiled_search(batch):
                return two_level_assign(batch - offset, refiled_mirror, refiled_norms, refiled, n_probe, unlinked)[0]

            out["reroute/refiled"] = close(rerouted(finished, weighted, refiled_search))

        # Lineage: the stale rows assigned again, then every later split in turn.
        searched = np.array(finished.finish()[0]).astype(np.int64)
        positions = np.flatnonzero(np.asarray(finished.stale))
        for begin in range(0, len(positions), 32768):
            part = positions[begin:begin + 32768]
            searched[part] = np.asarray(model._assign(data[window[mx.array(part.astype(np.int32))]], centers)[0])

        def route(labels, twins):
            routed, begin = [], 0
            for stop, _ in spans:
                routed.append(twin_route(data[window[begin:stop]], mx.array(labels[begin:stop].astype(np.uint32)),
                                         mx.array(twins[begin:stop].astype(np.int32)), centers))
                mx.eval(routed[-1])
                begin = stop
            return np.concatenate([np.asarray(part) for part in routed]).astype(np.int64)

        final, detail["lineage_rounds"] = lineage(searched, np.asarray(finished.stale), events,
                                                   np.asarray(log.moved_at).astype(np.int64), route)
        sums = [mx.zeros((k, d), mx.float32), mx.zeros((k,), mx.float32)]
        begin = 0
        for stop, omega in spans:
            batch_sums, batch_counts = batch_stats(data[window[begin:stop]],
                                                   mx.array(final[begin:stop].astype(np.uint32)), k)
            sums = [sums[0] + omega * batch_sums, sums[1] + omega * batch_counts]
            mx.eval(*sums)
            begin = stop
        out["lineage"] = close(sums)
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
    return "reroute/refiled" if search == "two_level" else "reroute"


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
                                               misses=args.misses, refile=args.refile)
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
