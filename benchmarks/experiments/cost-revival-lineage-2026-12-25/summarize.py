"""Print the tables of this folder's README from its result files.

The cost-rule records here are those of the closing that follows every later
split. The mass-rule records, and the cost-rule records of the closing that
looked at the first later split alone, are read from the two experiments of
2026-11-24, whose file layouts this script shares.

    .venv/bin/python benchmarks/experiments/cost-revival-lineage-2026-12-25/summarize.py
    .venv/bin/python benchmarks/experiments/cost-revival-lineage-2026-12-25/summarize.py study mixtures
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "results"
BEFORE = {"omeans": HERE.parents[1] / "omeans-cost-revival-2026-11-24" / "results",
          "emeans": HERE.parents[1] / "emeans-cost-revival-2026-11-24" / "results"}
NAMES = {"deep1b-1M": "DEEP 1M", "spacev-1M": "SPACEV 1M", "fb-ssnpp-1M": "FB-SSNPP 1M",
         "imagenet-clip-512-normalized": "ImageNet-CLIP", "vibe-glove": "GloVe-200"}
ORDER = list(NAMES)
# Study rules: (name of the rule under the full search, under the two-level search, description).
STUDY = [
    ("shift", "shift", "Displaced halves at each move (first version below two epochs)"),
    ("first", "first", "EMA position for the centroids of a move (first version from two epochs)"),
    ("search", "search", "Stale rows assigned again; nothing else"),
    ("reroute", "reroute/refiled", "The same, and the first later split (the closing until now)"),
    ("lineage", "lineage/refiled", "The same, and every later split in turn (implemented)"),
    ("lineage/all", "lineage/all/refiled", "The same, the nearest centroid down every branch"),
    ("again", "again", "Every closing row assigned again (one more pass)"),
]


def lines(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pct(value, digits=2):
    return f"{value:+.{digits}f}%".replace("-", "−")


def needs(curve, target):
    """Epoch budget at which the mass rule's mean error reaches ``target``."""
    points = sorted(curve.items())
    if target >= points[0][1]:
        return f"≤{points[0][0]:g}"
    for (e0, m0), (e1, m1) in zip(points, points[1:], strict=False):
        if m1 <= target <= m0 and m0 != m1:
            return f"{e0 + (e1 - e0) * (m0 - target) / (m0 - m1):.2f}"
    return f">{points[-1][0]:g}"


def grid(estimator, name, title, budgets):
    """Cost rule against the mass rule: before, now, and the budget the mass rule needs."""
    before = lines(BEFORE[estimator] / f"{name}.jsonl")
    now = {(r["dataset"], r["seed"], r["epochs"]): r["test_mse"] for r in lines(HERE / f"{estimator}_{name}_cost.jsonl")}
    if not now:
        print(f"\n({estimator} {name}: no records yet)")
        return
    mass = {(r["dataset"], r["seed"], r["epochs"]): r["test_mse"] for r in before if r["mode"] == "lib"}
    old = {(r["dataset"], r["seed"], r["epochs"]): r["test_mse"] for r in before if r["mode"] == "libcost"}
    seeds = sorted({key[1] for key in now})
    print(f"\n### {title}: seeds {seeds}, {len(now)} cost records")
    print("| Dataset | " + " | ".join(f"{e:g} epoch{'s' if e != 1 else ''} | Needs" for e in budgets) + " |")
    print("|---|" + "---:|" * (2 * len(budgets)))
    means, olds, favour, pairs, exceptions = defaultdict(list), defaultdict(list), 0, 0, []
    for dataset in ORDER:
        cells = []
        curve = defaultdict(list)
        for (d, _, e), value in mass.items():
            if d == dataset:
                curve[e].append(value)
        curve = {e: float(np.mean(v)) for e, v in curve.items() if len(v) == len(seeds)}
        for e in budgets:
            keys = [(dataset, s, e) for s in seeds]
            if not all(key in now and key in mass for key in keys):
                cells = None
                break
            change = [100 * (now[key] / mass[key] - 1) for key in keys]
            favour += sum(c < 0 for c in change)
            pairs += len(change)
            exceptions += [(NAMES[dataset], e, s, round(c, 2)) for s, c in zip(seeds, change, strict=True) if c >= 0]
            means[e].append(np.mean(change))
            if all(key in old for key in keys):
                olds[e].append((dataset, np.mean([100 * (old[key] / mass[key] - 1) for key in keys])))
            cells.append(f"{pct(np.mean(change))} | {needs(curve, float(np.mean([now[key] for key in keys])))}")
        if cells:
            print(f"| {NAMES[dataset]} | " + " | ".join(cells) + " |")
    print("| Mean | " + " | ".join(f"{pct(np.mean(means[e]))} | " for e in budgets) + " |")
    print(f"{favour} of {pairs} seed-level comparisons favour the cost rule; not: {exceptions}")
    print("\nFirst later split alone → every later split:")
    print("| Dataset | " + " | ".join(f"{e:g}" for e in budgets) + " |")
    print("|---|" + "---:|" * len(budgets))
    for dataset in ORDER:
        row = []
        for e in budgets:
            was = dict(olds[e]).get(dataset)
            keys = [(dataset, s, e) for s in seeds]
            if was is None or not all(key in now for key in keys):
                row = None
                break
            row.append(f"{pct(was)} → {pct(np.mean([100 * (now[key] / mass[key] - 1) for key in keys]))}")
        if row:
            print(f"| {NAMES[dataset]} | " + " | ".join(row) + " |")
    print("| Mean | " + " | ".join(
        f"{pct(np.mean([v for _, v in olds[e]]))} → {pct(np.mean(means[e]))}" if olds[e] else "" for e in budgets) + " |")
    # The trajectories repeat on the M4 Max: the change of each fit is the closing's alone.
    better = [(key, 100 * (now[key] / old[key] - 1)) for key in now if key in old]
    for e in budgets:
        part = [c for key, c in better if key[2] == e]
        if part:
            print(f"  {e:g} epochs: {sum(c < 0 for c in part)} of {len(part)} fits lower than before, "
                  f"{sum(c > 0 for c in part)} higher; change {np.min(part):+.3f}% to {np.max(part):+.3f}%, "
                  f"mean {np.mean(part):+.3f}%")


def study():
    rows = lines(HERE / "omeans_closing_study.jsonl")
    if not rows:
        return
    own = {(r["dataset"], r["seed"], r["epochs"]): r["rules"]["halve" if r["closing"] == "recency_weighted"
                                                             else "plain"]["test_mse"]
           for r in rows if r["mode"] == "mass"}
    cost = [r for r in rows if r["mode"] == "cost"]
    budgets = sorted({r["epochs"] for r in cost})
    print(f"\n### O-means closing study: {len(rows)} records, seeds {sorted({r['seed'] for r in rows})}, "
          f"{sorted({r['device'] for r in rows})}")
    table = defaultdict(lambda: defaultdict(list))
    for r in cost:
        for rule, value in r["rules"].items():
            table[(r["epochs"], r["dataset"])][rule].append(100 * (value["test_mse"] / own[(r["dataset"], r["seed"],
                                                                                           r["epochs"])] - 1))
    print("| Closing rule | " + " | ".join(f"{e:g}" for e in budgets) + " |")
    print("|---|" + "---:|" * len(budgets))
    shown = [("plain", "Nothing done at a move"), ("ema", "EMA centroids, no closing mean")] + [
        (two_level, text) for _, two_level, text in STUDY] + [
        ("lineage", "Every later split in turn, stale rows by a full search"),
        ("lineage/2level", "The same through the cells as training left them"),
        ("lineage/uniform", "Every later split in turn, every closing row counting alike")]
    for rule, text in shown:
        cells = []
        for e in budgets:
            values = [np.mean(table[(e, d)][rule]) for d in ORDER if rule in table[(e, d)]]
            cells.append(pct(np.mean(values)) if len(values) == len(ORDER) else "")
        print(f"| `{rule}`: {text} | " + " | ".join(cells) + " |")
    print("\nBy dataset below two epochs (first later split, every later split, every branch, one more pass):")
    print("| Dataset, epochs | `reroute/refiled` | `lineage/refiled` | `lineage/all/refiled` | `again` | Stale "
          "| First split | Leave, first | Leave, every | Splits followed / moves | Rounds |")
    print("|---|" + "---:|" * 10)
    for e in budgets:
        if e >= 2:
            continue
        for d in ORDER:
            cell, part = table[(e, d)], [r for r in cost if r["epochs"] == e and r["dataset"] == d]

            def share(key, part=part):
                return f"{100 * np.mean([r[key] / r['window_rows'] for r in part]):.1f}%"

            print(f"| {NAMES[d]}, {e:g} | " + " | ".join(pct(np.mean(cell[rule])) for rule in (
                "reroute/refiled", "lineage/refiled", "lineage/all/refiled", "again"))
                + f" | {share('stale')} | {share('twins')} | {share('first_moved')} | {share('lineage_moved')} | "
                f"{np.mean([r['splits_followed'] for r in part]):,.0f} / "
                f"{np.mean([r['closing_moves'] for r in part]):,.0f} | "
                f"{'–'.join(str(v) for v in sorted({r['lineage_rounds'] for r in part}))} |")
    wins = defaultdict(lambda: [0, 0, 0])
    for r in cost:
        first, one, every = (r["rules"][rule]["test_mse"] for rule in ("reroute/refiled", "lineage/refiled",
                                                                       "lineage/all/refiled"))
        wins[r["epochs"]][0] += one < first
        wins[r["epochs"]][1] += every < one
        wins[r["epochs"]][2] += 1
    for e, (a, b, n) in sorted(wins.items()):
        print(f"  {e:g} epochs: every later split lower than the first alone in {a} of {n} fits; "
              f"every branch lower than one branch in {b} of {n}")
    differs = [r["lineage_host_differs"] for r in cost]
    print(f"  rows on which the host's walk and the kernel's end differently: {sum(differs)} in "
          f"{sum(r['window_rows'] for r in cost):,} ({max(differs)} at most in one fit)")
    visits = defaultdict(list)
    for r in cost:
        visits[(r["epochs"], r["dataset"])].append(r["all_visited"] / r["window_rows"])
    print("  centroids compared per closing row down every branch: " + ", ".join(
        f"{NAMES[d]} {np.mean(v):.2f}" for (e, d), v in sorted(visits.items()) if e == 1.0))


def mixtures():
    rows = lines(HERE / "omeans_surplus_rules.jsonl")
    if not rows:
        return
    groups = defaultdict(list)
    for r in rows:
        groups[(r["modes"], r["k"], r["spread"], r["assignment"], r["epochs"])].append(r)
    print(f"\n### O-means closing rules on the mixtures: {len(rows)} records, {sorted({r['device'] for r in rows})}")
    print("| Modes / centroids | Search | Epochs | `shift` | `first` | First later split | Every later split "
          "| Every branch | `again` | Seeds better than first split | Stale | Leave, first | Leave, every |")
    print("|---|---|---:|" + "---:|" * 10)
    gains, branch = defaultdict(list), defaultdict(list)
    for (modes, k, spread, assignment, epochs), group in groups.items():
        own = "halve" if group[0]["mass"]["closing"] == "recency_weighted" else "plain"
        two_level = assignment == "two_level"

        def change(rule, group=group, own=own):
            return np.array([100 * (r["cost"]["rules"][rule] / r["mass"]["rules"][own] - 1) for r in group])

        first, every, all_ = (change(STUDY[index][1 if two_level else 0]) for index in (3, 4, 5))
        kind = ("overlapping" if spread == 1 else "more modes" if modes > k else "small" if k < 1000 else "large")
        gains[kind].append((every - first).mean())
        branch[kind].append((all_ - every).mean())

        def share(key, group=group):
            return f"{100 * np.mean([r['cost'][key] / r['cost']['window_rows'] for r in group]):.1f}%"

        label = f"{modes:,} / {k:,}" + (", spread 1" if spread == 1 else "")
        print(f"| {label} | {'two-level' if two_level else 'full'} | {epochs:g} | "
              f"{pct(change('shift').mean(), 1)} | {pct(change('first').mean(), 1)} | {pct(first.mean())} | "
              f"**{pct(every.mean())}** | {pct(all_.mean())} | {pct(change('again').mean())} | "
              f"{int((every < first).sum())} of {len(group)} | {share('stale')} | {share('first_moved')} | "
              f"{share('lineage_moved')} |")
    for kind in gains:
        print(f"  {kind} mixtures, {len(gains[kind])} cells: every later split against the first alone "
              f"{np.min(gains[kind]):+.2f} to {np.max(gains[kind]):+.2f} points (mean {np.mean(gains[kind]):+.2f}); "
              f"every branch against one {np.min(branch[kind]):+.2f} to {np.max(branch[kind]):+.2f} "
              f"(mean {np.mean(branch[kind]):+.2f})")
    differs = [r["cost"]["lineage_host_differs"] for r in rows]
    print(f"  rows on which the host's walk and the kernel's end differently: {sum(differs)} in "
          f"{sum(r['cost']['window_rows'] for r in rows):,}")


def prototype():
    """The e-means prototype loop: every closing rule on one trajectory."""
    rows = lines(HERE / "emeans_closing_study.jsonl")
    if not rows:
        return
    mass = {(r["dataset"], r["seed"], r["epochs"]): r["rules"]["none"]["test_mse"] for r in rows if r["mode"] == "mass"}
    cost = [r for r in rows if r["mode"] == "cost" and (r["dataset"], r["seed"], r["epochs"]) in mass]
    budgets = sorted({r["epochs"] for r in cost})
    print(f"\n### E-means prototype loop: {len(rows)} records, seeds {sorted({r['seed'] for r in rows})}")
    table = defaultdict(lambda: defaultdict(list))
    for r in cost:
        for rule, value in r["rules"].items():
            table[(r["epochs"], r["dataset"])][rule].append(
                100 * (value["test_mse"] / mass[(r["dataset"], r["seed"], r["epochs"])] - 1))
    print("| Closing rule | " + " | ".join(f"{e:g}" for e in budgets) + " |")
    print("|---|" + "---:|" * len(budgets))
    for rule, text in (("ema", "EMA centroids, no closing mean"), ("none", "Mean of the closing rows, no correction"),
                       ("twin", "Twin step alone"), ("handover", "Hand-over (the reference's default, reimplemented)"),
                       ("searchtwin", "Stale rows assigned again; the first later split alone (0.1.8 to 0.1.12)"),
                       ("lineage", "Stale rows assigned again; every later split in turn (implemented)"),
                       ("fresh", "Every closing row assigned again (one more pass)")):
        cells = []
        for e in budgets:
            values = [np.mean(table[(e, d)][rule]) for d in ORDER if rule in table[(e, d)]]
            cells.append(pct(np.mean(values)) if len(values) == len(ORDER) else "")
        print(f"| `{rule}`: {text} | " + " | ".join(cells) + " |")
    print("\nBy dataset at one epoch:")
    print("| Dataset | `searchtwin` | `lineage` | `fresh` | Rounds |")
    print("|---|---:|---:|---:|---:|")
    for d in ORDER:
        cell = table[(1.0, d)]
        rounds = sorted({r["lineage_rounds"] for r in cost if r["dataset"] == d and r["epochs"] == 1.0})
        print(f"| {NAMES[d]} | " + " | ".join(pct(np.mean(cell[rule])) for rule in ("searchtwin", "lineage", "fresh"))
              + f" | {'–'.join(str(v) for v in rounds)} |")
    for e in budgets:
        part = [r for r in cost if r["epochs"] == e]
        lower = sum(r["rules"]["lineage"]["test_mse"] < r["rules"]["searchtwin"]["test_mse"] for r in part)
        print(f"  {e:g} epochs: every later split lower than the first alone in {lower} of {len(part)} fits")


def library_mixtures(estimator):
    """Library fits on the mixtures: now, and with the first-split closing."""
    now, before = lines(HERE / f"{estimator}_surplus.jsonl"), lines(BEFORE[estimator] / "surplus.jsonl")
    if not now:
        print(f"\n({estimator} mixtures: no records yet)")
        return

    def grouped(rows):
        groups = defaultdict(list)
        for r in rows:
            groups[(r["modes"], r["k"], r["spread"], r.get("assignment", "dense"), r["epochs"])].append(
                100 * (r["cost"]["closing"] / r["mass"]["closing"] - 1))
        return groups

    new, old = grouped(now), grouped(before)
    budgets = sorted({key[4] for key in new})
    print(f"\n### {estimator} on the mixtures: {len(now)} records, {sorted({r['device'] for r in now})}; "
          f"first later split alone → every later split, seeds that favour the cost rule, range over the seeds")
    print("| Modes / centroids | Search | " + " | ".join(f"{e:g}" for e in budgets) + " |")
    print("|---|---|" + "---:|" * len(budgets))
    cases, improved = sorted({key[:4] for key in new}, key=lambda c: (c[2] != 3.0, c[0] > c[1], -c[1], c[3])), []
    for case in cases:
        cells = []
        for e in budgets:
            values, was = np.array(new[(*case, e)]), old.get((*case, e))
            head = f"{pct(np.mean(was))} → " if was else ""
            cells.append(f"{head}{pct(values.mean())} ({int((values < 0).sum())}; {pct(values.min(), 1)} to "
                         f"{pct(values.max(), 1)})")
            if was and case[2] == 3.0 and case[0] < case[1]:
                improved.append(values.mean() - np.mean(was))
        label = f"{case[0]:,} / {case[1]:,}" + (", spread 1" if case[2] == 1 else "")
        print(f"| {label} | {'two-level' if case[3] == 'two_level' else 'full'} | " + " | ".join(cells) + " |")
    if improved:
        print(f"  mixtures with more centroids than modes, {len(improved)} cells: change of the mean "
              f"{min(improved):+.2f} to {max(improved):+.2f} points, mean {np.mean(improved):+.2f}; lower in "
              f"{sum(v < 0 for v in improved)}")
    if estimator == "emeans" and "prototype" in now[0]:
        rules = ("ema", "none", "post", "twin", "handover", "searchtwin", "lineage", "fresh")
        print("  prototype loop, mean over the five mixtures with more centroids than modes, by budget:")
        for rule in rules:
            cells = []
            for e in budgets:
                per = defaultdict(list)
                for r in now:
                    if r["epochs"] == e and r["spread"] == 3.0 and r["modes"] < r["k"] and rule in r["prototype"]["rules"]:
                        per[(r["modes"], r["k"])].append(100 * (r["prototype"]["rules"][rule] / r["prototype"]["mass"] - 1))
                cells.append(pct(np.mean([np.mean(v) for v in per.values()]), 1) if per else "")
            print(f"    | `{rule}` | " + " | ".join(cells) + " |")


def timings():
    """Whole fits of both rules, before and after the change, in alternating runs on the M5 Ultra."""
    for estimator in ("omeans", "emeans"):
        runs = {when: lines(HERE / f"fit_time_m5_ultra_{estimator}_{when}.jsonl") for when in ("before", "after")}
        if not runs["after"]:
            continue
        table = defaultdict(lambda: defaultdict(list))
        for when, rows in runs.items():
            for r in rows:
                table[(Path(r["dataset"]).name.removesuffix("-train.npy"), r["precision"], r["epochs"])][when].append(r)
        print(f"\n### Fit time, {estimator}, M5 Ultra: cost rule / mass rule, median of {len(runs['after']) // len(table)} "
              f"runs of {runs['after'][0]['rounds']} rounds; thermal pressure up to "
              f"{max(r['thermal_pressure'] for rows in runs.values() for r in rows)}")
        print("| Dataset | Precision | 1 epoch, before | after | 2 epochs, before | after | Mass rule → cost rule now, 1 epoch |")
        print("|---|---|---:|---:|---:|---:|---:|")
        spans = defaultdict(list)
        for dataset in ORDER:
            for precision in ("float32", "bfloat16"):
                if (dataset, precision, 1.0) not in table:
                    continue
                cells = []
                for e in (1.0, 2.0):
                    for when in ("before", "after"):
                        ratio = float(np.median([r["ratio"] for r in table[(dataset, precision, e)][when]]))
                        spans[(e, when)].append(ratio)
                        cells.append(f"{ratio:.3f}")
                after = table[(dataset, precision, 1.0)]["after"]
                print(f"| {NAMES[dataset]} | {'BF16' if precision == 'bfloat16' else precision} | " + " | ".join(cells)
                      + f" | {np.median([r['mass_median'] for r in after]):.3f} → "
                      f"{np.median([r['cost_median'] for r in after]):.3f} s |")
        for e in (1.0, 2.0):
            before, after = np.array(spans[(e, "before")]), np.array(spans[(e, "after")])
            print(f"  {e:g} epochs: {before.min():.3f}–{before.max():.3f} before, {after.min():.3f}–{after.max():.3f} "
                  f"after; change {100 * (after - before).min():+.1f} to {100 * (after - before).max():+.1f} points, "
                  f"mean {100 * (after - before).mean():+.1f}")


def profiles():
    """The closing's time and parts, before and after the change, from the profile logs."""
    pattern = re.compile(r"(\S+) (\S+) epochs=(\S+?)(?: \(\S+ search\))?: mass ([0-9.]+) s, cost ([0-9.]+) s; "
                         r"closing ([0-9.]+) ms \(([0-9.]+)% of the fit\): (.*?); ")

    names = []

    def parse(path):
        runs = defaultdict(list)
        if path.exists():
            for line in path.read_text().splitlines():
                found = pattern.match(line)
                if found:
                    parts = [float(value) for value in re.findall(r" ([0-9.]+) ms", found.group(8))]
                    names[:] = re.findall(r"(?:^|, )(.*?) [0-9.]+ ms", found.group(8))
                    runs[(found.group(1), found.group(2), float(found.group(3)))].append(
                        (float(found.group(6)), float(found.group(7)), parts))
        # The median of a configuration's runs, part by part.
        return {key: (float(np.median([r[0] for r in values])), float(np.median([r[1] for r in values])),
                      [float(np.median([r[2][i] for r in values])) for i in range(len(values[0][2]))], len(values))
                for key, values in runs.items()}

    print("\n### Closing profile, M5 Ultra: median of a configuration's runs; ranges over datasets and precisions")
    print("| Estimator, epochs | First later split alone | Every later split | Change |")
    print("|---|---:|---:|---:|")
    notes = []
    for estimator, label in (("omeans", "`OMeans`"), ("emeans", "`EMeans`")):
        before = parse(HERE / f"closing_profile_m5_ultra_{estimator}_before.log")
        after = parse(HERE / f"closing_profile_m5_ultra_{estimator}_after.log")
        if not before or not after:
            continue
        for e in (1.0, 2.0):
            keys = [key for key in after if key[2] == e and key in before]

            def span(runs, index, keys=keys):
                values = [runs[key][index] for key in keys]
                return min(values), max(values)

            change = [after[key][0] - before[key][0] for key in keys]
            print(f"| {label}, {e:g} | {span(before, 0)[0]:.1f}–{span(before, 0)[1]:.1f} ms "
                  f"({span(before, 1)[0]:.1f}–{span(before, 1)[1]:.1f}% of the fit) | "
                  f"{span(after, 0)[0]:.1f}–{span(after, 0)[1]:.1f} ms ({span(after, 1)[0]:.1f}–{span(after, 1)[1]:.1f}%) | "
                  f"{pct(min(change), 1)[:-1]} to {pct(max(change), 1)[:-1]} ms, mean {pct(float(np.mean(change)), 1)[:-1]} |")
            parts = []
            for index in range(len(after[keys[0]][2])):
                was = [before[key][2][index] for key in keys]
                now = [after[key][2][index] for key in keys]
                parts.append(f"{names[index]} {min(was):.1f}–{max(was):.1f} → {min(now):.1f}–{max(now):.1f} ms")
            notes.append(f"  {estimator}, {e:g} epochs, {len(keys)} configurations of {after[keys[0]][3]} runs: " + "; ".join(parts))
    print("\n".join(notes))


def repeats():
    """Spread of repeated fits of one configuration, from the log of ``repeat.py``."""
    path = HERE / "repeatability_m5_ultra.log"
    if not path.exists():
        return
    pattern = re.compile(r"(\S+) (\S+) (\S+) epoch\(s\) (\S+): \d+ distinct results in (\d+) fits, spread ([0-9.]+)%: (.*)")
    table = defaultdict(dict)
    for line in path.read_text().splitlines():
        found = pattern.match(line)
        if found:
            dataset, estimator, epochs, revival, fits, spread, errors = found.groups()
            table[(dataset, estimator, epochs, fits)][revival] = (float(spread), len(set(errors.split())))
    print("\n### Repeated fits, M5 Ultra: spread of the held-out error, (largest − smallest) / smallest, "
          "with the number of results distinct to seven digits")
    print("| Dataset, estimator, epochs | Fits | Mass rule | Cost rule |")
    print("|---|---:|---:|---:|")
    for (dataset, estimator, epochs, fits), cells in table.items():
        shown = [f"{cells[revival][0]:.3f}% ({cells[revival][1]})" if cells[revival][1] > 1 else "one result"
                 for revival in ("mass", "cost")]
        print(f"| {NAMES[dataset]}, `{estimator}`, {epochs} | {fits} | {shown[0]} | {shown[1]} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tables", nargs="*",
                        default=["grids", "study", "mixtures", "prototype", "library", "timings", "profiles", "repeats"],
                        choices=["grids", "study", "mixtures", "prototype", "library", "timings", "profiles", "repeats"])
    args = parser.parse_args()
    if "grids" in args.tables:
        grid("omeans", "library_grid", "OMeans, M4 Max, float32", (1.0, 1.5, 2.0, 3.0))
        grid("emeans", "library_grid", "EMeans, M4 Max, float32", (1.0, 2.0, 3.0))
        grid("omeans", "library_bf16", "OMeans, BF16", (1.0, 2.0))
        grid("emeans", "library_bf16", "EMeans, BF16", (1.0, 2.0))
        grid("omeans", "library_grid_m5_ultra", "OMeans, M5 Ultra", (1.0, 2.0, 3.0))
        grid("emeans", "library_grid_m5_ultra", "EMeans, M5 Ultra", (1.0, 2.0, 3.0))
    if "study" in args.tables:
        study()
    if "mixtures" in args.tables:
        mixtures()
    if "prototype" in args.tables:
        prototype()
    if "library" in args.tables:
        library_mixtures("omeans")
        library_mixtures("emeans")
    if "timings" in args.tables:
        timings()
    if "profiles" in args.tables:
        profiles()
    if "repeats" in args.tables:
        repeats()


if __name__ == "__main__":
    main()
