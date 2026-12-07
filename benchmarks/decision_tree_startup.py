"""Measure first-process and repeat public CART fits on Apple Silicon.

    python -m benchmarks.decision_tree_startup --output results.json

Every (dataset, implementation, round) gets a separate Python interpreter.
Workers import the public estimator, load NumPy inputs into RAM, then time the
first fit and a fresh estimator's second fit. Auto workers record three natural
consecutive fits and a further fit with the GPU ready. No query, device probe,
or MLX import is performed by the benchmark before fitting. Workers retain the
normal persistent OS and driver caches.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE / "reference/decision-tree-pre-startup-2026-12-01.zip"
CPU_REFERENCE = HERE / "reference/decision-tree-fused-cpu-2026-12-01.zip"
PRIOR_PANEL = HERE / "results/decision-tree-continuous-m5-ultra-2026-12-01.json"
VARIANTS = ("cpu", "sklearn", "previous_gpu", "gpu", "auto")
CONTROLS = {"small": (2_000, 16, 2048, 6), "medium": (25_000, 32, 8192, 8)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def host_cpu_counters():
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    return lib, lib.mach_host_self()


def host_sample():
    lib, host = host_cpu_counters()
    ticks, count = (ctypes.c_uint32*4)(), ctypes.c_uint32(4)
    # Darwin HOST_CPU_LOAD_INFO. The counters are aggregate user, system,
    # idle and nice ticks across the entire host, including the benchmark.
    if lib.host_statistics(host, 3, ticks, ctypes.byref(count)) or count.value != 4:
        raise RuntimeError("Darwin host CPU counters unavailable")
    return {"utc": datetime.now(timezone.utc).isoformat(), "load_1m_5m_15m": os.getloadavg(),
            "cpu_ticks": list(ticks)}


def candidate_hashes():
    from benchmarks.decision_tree_fusion import SOURCE
    from benchmarks.decision_tree_metal import source_hashes

    hashes = source_hashes()
    for rel in ("_common/device.py", "_common/config.py"):
        hashes[rel] = sha(SOURCE / rel)
    return hashes


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(arrays):
    import numpy as np

    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(repr((a.shape, a.dtype.str)).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def fingerprints(model, query):
    tree = model.tree_
    return {
        "tree": digest([model.classes_, tree.children_left, tree.children_right,
                        tree.feature, tree.threshold, tree.impurity, tree.n_node_samples,
                        tree.weighted_n_node_samples, tree.value]),
        "leaves": digest([model.apply(query)]),
        "probabilities": digest([model.predict_proba(query)]),
        "labels": digest([model.predict(query)]),
    }


def worker(variant, case_dir, package):
    # Keep this entrance independent of the controller and its profiling imports.
    import numpy as np

    start_import = perf_counter_ns()
    if package:
        spec = importlib.util.spec_from_file_location("mlxlearn", package / "__init__.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    if variant == "sklearn":
        from sklearn.tree import DecisionTreeClassifier
    else:
        from mlxlearn import config_context, get_last_backend_event
        from mlxlearn.tree import DecisionTreeClassifier
        estimator_root = Path(sys.modules[DecisionTreeClassifier.__module__].__file__).resolve().parents[1]
        if package and estimator_root != package.resolve():
            raise RuntimeError("Control estimator came from a different package")
    import_ms = (perf_counter_ns() - start_import) / 1e6

    params = json.loads((case_dir / "case.json").read_text())["params"]
    X, y = (np.load(case_dir / (name + ".npy")) for name in ("train", "y"))
    device = {"previous_gpu": "gpu", "gpu": "gpu", "auto": "auto", "cpu": "cpu"}.get(variant)
    before = {"mlx_imported": "mlx.core" in sys.modules,
              "native_metal_imported": "mlxlearn._kernels._tree_fit_metal" in sys.modules}

    def fit(device):
        model = DecisionTreeClassifier(**params)
        with config_context(device=device) if device else nullcontext():
            start = perf_counter_ns()
            model.fit(X, y)
            elapsed = (perf_counter_ns() - start) / 1e6
        if device:
            event = get_last_backend_event()
            if event.operation != "fit" or event.backend != model.execution_backend_:
                raise RuntimeError(f"Unexpected fit diagnostic: {event}")
            if device == "gpu" and event.backend != "mlx":
                raise RuntimeError(f"Explicit Metal fit did not run: {event}")
            if device == "cpu" and event.backend != "cpu":
                raise RuntimeError(f"Frozen CPU fit did not run: {event}")
            route = {"backend": event.backend, "reason": event.reason, **event.extra}
        else:
            route = {"backend": "sklearn", "solver": "best"}
        return model, {"ms": elapsed, "route": route}

    chain_start = perf_counter_ns()
    first, cold = fit(device)
    first_done = perf_counter_ns()
    second, warm = fit(device)
    second_done = perf_counter_ns()
    records = {"cold": cold, "warm": warm}
    models = [first, second]
    if variant == "auto":
        third, records["third"] = fit("auto")
        third_done = perf_counter_ns()
        records["cumulative_fit_sequence_ms"] = [(t - chain_start) / 1e6
                                                   for t in (first_done, second_done, third_done)]
        if all(r["route"]["backend"] == "cpu" for r in (cold, warm, records["third"])):
            _, priming = fit("gpu")
            records["priming_solver"] = priming["route"]["solver"]
        ready, records["auto_gpu_ready"] = fit("auto")
        models.extend((third, ready))
    query = np.load(case_dir / "query.npy")
    result = fingerprints(first, query)
    for model in models[1:]:
        if fingerprints(model, query) != result:
            raise RuntimeError("Fit phase changed the tree or held-out results")
    # Capture actual cross-backend agreement, including dtype-insensitive labels.
    np.save(case_dir / (variant + "-pred.npy"), second.predict(query))
    return {"pid": os.getpid(), "prefit_runtime": before, "estimator_import_ms": import_ms,
            "estimator_import_plus_cold_fit_ms": import_ms + cold["ms"],
            **records, "fingerprints": result,
            "nodes": first.tree_.node_count, "depth": first.get_depth()}


def prepare_controls(directory, cpu, previous):
    from benchmarks.decision_tree_fusion import SOURCE, before_estimator

    original = json.loads(PREVIOUS.with_suffix(".manifest.json").read_text())
    if sha(PREVIOUS) != original["archive_sha256"] or sha(PRIOR_PANEL) != original["previous_results_sha256"]:
        raise ValueError("Pre-startup reference fingerprint mismatch")
    cpu_class = before_estimator(directory, cpu, reference=CPU_REFERENCE)
    cpu_package = Path(sys.modules[cpu_class.__module__].__file__).resolve().parents[1]
    if previous is None:
        previous = directory / "pre_startup" / "mlxlearn"
        shutil.copytree(SOURCE, previous, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        with ZipFile(PREVIOUS) as archive:
            for rel in original["sources_sha256"]:
                (previous / rel).write_bytes(archive.read(rel))
        native = previous / "_kernels"
        for module, sources in (
            ("_tree_cpu_native", ["_tree_cpu_native.cpp"]),
            ("_tree_fit_metal", ["_tree_fit_metal.mm", "_tree_hist_metal.mm"]),
            ("_tree_metal_query", ["_tree_metal_query.mm"]),
        ):
            flags = shlex.split(sysconfig.get_config_var("CFLAGS") or "")
            if any(s.endswith(".mm") for s in sources):
                flags += ["-fobjc-arc", "-framework", "Metal", "-framework", "Foundation"]
            subprocess.run(["clang++", *flags, "-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off",
                            "-mmacosx-version-min=11.0", "-arch", "arm64", "-bundle", "-undefined",
                            "dynamic_lookup", "-I" + sysconfig.get_path("include"),
                            *(str(native / s) for s in sources), "-o",
                            str(native / (module + sysconfig.get_config_var("EXT_SUFFIX")))], check=True)
    if any(sha(previous / name) != h for name, h in original["sources_sha256"].items()):
        raise ValueError("Pre-startup package sources differ from the frozen reference")
    ext = sysconfig.get_config_var("EXT_SUFFIX")
    binaries = {"cpu": sha(cpu_package / ("_kernels/_tree_cpu_native" + ext)),
                "previous_gpu": {str(p.relative_to(previous)): sha(p) for p
                                 in sorted((previous / "_kernels").glob("_tree*" + ext))}}
    return cpu_package, previous.resolve(), binaries


def prepare_data(cache, name, seed, expected):
    import numpy as np
    from sklearn.datasets import make_classification

    from benchmarks.decision_tree_metal import CASES, fixture

    out = cache / name
    names = ("train_input", "query_input", "train_labels", "test_labels")
    files = ("train", "query", "y", "target")
    description = out / "case.json"
    if description.exists():
        saved = json.loads(description.read_text())
        if saved["seed"] == seed and saved["name"] == name:
            for key, fname in zip(names, files, strict=True):
                actual = hashlib.sha256(np.load(out / (fname + ".npy"), mmap_mode="r")).hexdigest()
                if actual != saved[key + "_sha256"] or (
                    name in expected and actual != expected[name][key + "_sha256"]
                ):
                    raise ValueError(f"Cached {name} {fname} fingerprint mismatch")
            return saved
    if name in CONTROLS:
        n, d, q, depth = CONTROLS[name]
        features, labels = make_classification(n_samples=n+q, n_features=d, n_informative=d//2,
                                               n_redundant=4, random_state=seed)
        features = np.ascontiguousarray(features, dtype=np.float32)
        arrays = (features[:n], features[n:], labels[:n], labels[n:])
    else:
        arrays = fixture(name, seed)
        depth = CASES[name].depth
    train, query, y, target = arrays
    out.mkdir(exist_ok=True, parents=True)
    item = {"name": name, "seed": seed, "train_shape": list(train.shape), "query_shape": list(query.shape),
            "params": {"max_depth": depth, "random_state": seed}, "dtype": str(train.dtype)}
    for key, fname, array in zip(names, files, arrays, strict=True):
        item[key + "_sha256"] = hashlib.sha256(array).hexdigest()
        np.save(out / (fname + ".npy"), array)
    if name in expected and any(item[k] != expected[name][k] for k in item if k.endswith("_sha256")):
        raise ValueError("Input does not match earlier panel")
    write_json(out / "case.json", item)
    return item


def case_orders(rounds, seed):
    rng = random.Random(seed)
    orders = []
    while len(orders) < rounds:
        base = list(VARIANTS)
        rng.shuffle(base)
        shifts = list(range(len(base)))
        rng.shuffle(shifts)
        # Rotate a spaced ordering to balance positions and vary predecessors.
        orders.extend([base[(i+j) % 5] for j in (0, 1, 3, 2, 4)] for i in shifts)
    return orders[:rounds]


def collect(case_dir, desc, packages, rounds, order_seed):
    import numpy as np

    samples = {key: [] for key in VARIANTS}
    orders = case_orders(rounds, order_seed)
    for order in orders:
        for variant in order:
            args = [sys.executable, str(Path(__file__).resolve()), "--worker", variant,
                    "--case-directory", str(case_dir)]
            if variant in packages:
                args += ["--package", str(packages[variant])]
            start = host_sample()
            child = subprocess.run(args, check=True, text=True, stdout=subprocess.PIPE)
            end = host_sample()
            sample = json.loads(child.stdout)
            ticks = [(y-x) % (1 << 32) for x, y in zip(start["cpu_ticks"], end["cpu_ticks"], strict=True)]
            sample["host"] = {"start": start, "end": end, "busy_fraction_including_worker":
                              1 - ticks[2]/sum(ticks) if sum(ticks) else None}
            if samples[variant] and samples[variant][0]["fingerprints"] != sample["fingerprints"]:
                raise RuntimeError("Fresh processes produced different outputs")
            samples[variant].append(sample)
    cpu = samples["cpu"][0]["fingerprints"]
    if any(samples[v][0]["fingerprints"] != cpu for v in ("gpu", "auto", "previous_gpu")):
        raise RuntimeError("Frozen CPU and Metal/auto disagree on the fitted tree or queries")
    nprocess = len({s["pid"] for rows in samples.values() for s in rows})
    if nprocess != len(VARIANTS)*rounds:
        raise RuntimeError("Worker processes are not distinct")
    truth = np.load(case_dir / "target.npy")
    pred = {v: np.load(case_dir / (v + "-pred.npy")) for v in VARIANTS}
    assert all(np.array_equal(pred[v], pred["cpu"]) for v in ("auto", "gpu", "previous_gpu"))
    phases = {}
    for phase in ("cold", "warm"):
        values = {v: [s[phase]["ms"] for s in samples[v]] for v in VARIANTS}
        meds = {v: statistics.median(x) for v, x in values.items()}
        phases[phase] = {
            "median_ms": meds, "iqr_ms": {v: float(np.diff(np.percentile(x, [25, 75]))[0])
                                          for v, x in values.items()},
            "auto_speedup_vs_cpu": meds["cpu"]/meds["auto"],
            "auto_speedup_vs_sklearn": meds["sklearn"]/meds["auto"],
            "gpu_speedup_vs_previous_gpu": meds["previous_gpu"]/meds["gpu"],
            "gpu_speedup_vs_cpu": meds["cpu"]/meds["gpu"],
            "auto_routes": [s[phase]["route"] for s in samples["auto"]],
        }
    ready = [s["auto_gpu_ready"] for s in samples["auto"]]
    ready_ms = statistics.median(r["ms"] for r in ready)
    phases["auto_gpu_ready"] = {"median_ms": ready_ms, "routes": [r["route"] for r in ready],
                                "speedup_vs_warm_cpu": phases["warm"]["median_ms"]["cpu"] / ready_ms,
                                "speedup_vs_warm_sklearn": phases["warm"]["median_ms"]["sklearn"] / ready_ms}
    phases["natural_auto_cumulative_median_ms"] = np.median(
        [s["cumulative_fit_sequence_ms"] for s in samples["auto"]], axis=0).tolist()
    phases["import_plus_cold_fit_median_ms"] = {
        v: statistics.median(s["estimator_import_plus_cold_fit_ms"] for s in rows)
        for v, rows in samples.items()}
    return {**desc, "orders": orders, "summary": phases, "samples": samples,
            "exact_trees_leaves_probabilities_and_labels_vs_fused_cpu": True,
            "agreement_with_sklearn": float(np.mean(pred["auto"] == pred["sklearn"])),
            "accuracy": {v: float(np.mean(x == truth)) for v, x in pred.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--case-directory", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--package", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--case", action="append")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cache", type=Path, help="Preserve materialized fixtures in this directory")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frozen-cpu-package", type=Path)
    parser.add_argument("--previous-gpu-package", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.case_directory, args.package)))
        return
    from benchmarks._harness import environment
    from benchmarks.decision_tree_metal import CASES

    cases = args.case or [*CONTROLS, *CASES]
    if args.rounds < 1 or any(c not in (CONTROLS | CASES) for c in cases):
        parser.error("Use a positive round count and known case names")
    prior = json.loads(PRIOR_PANEL.read_text())
    expected = {c["case"]: c for c in prior["cases"]} if args.seed == prior["seed"] else {}
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        cache = (args.cache or directory / "inputs").resolve()
        data = {c: prepare_data(cache, c, args.seed, expected) for c in cases}
        if args.prepare_only:
            return
        cpu, prev, control = prepare_controls(directory, args.frozen_cpu_package, args.previous_gpu_package)
        orig = json.loads(PREVIOUS.with_suffix(".manifest.json").read_text())
        report = {
            "environment": environment(), "logical_cpus": os.cpu_count(), "host_start": host_sample(),
            "seed": args.seed, "rounds": args.rounds,
            "protocol": ("One newly launched Python interpreter per case/variant/round, inputs fully loaded, "
                         "public estimator imported, fresh estimator before each fit. Timed fits include "
                         "native/MLX lazy imports, validation, synchronization and fitted state construction. "
                         "Cold is first fit in that interpreter, warm is the immediate second fit. "
                         "Auto also records a natural third fit and cumulative wall time for the sequence. "
                         "GPU-ready auto is timed separately after a successful GPU fit in the same process; "
                         "workers explicitly prime the GPU only when all three auto fits used CPU. "
                         "Public cold auto ends when its model is ready and background preparation may continue. "
                         "No predictions between timed fits. Normal persistent macOS/Metal driver cache and "
                         "filesystem cache, no simulated machine reboot."),
            "order": "Randomized, balanced cyclic positions per group of five independent process rounds",
            "benchmark_sha256": sha(Path(__file__)), "previous_reference_sha256": sha(PREVIOUS),
            "candidate_build_script_sha256": sha(HERE.parent / "setup.py"),
            "cpu_reference_sha256": sha(CPU_REFERENCE), "candidate_sha256": candidate_hashes(),
            "control_binaries_sha256": control,
            "cpu_matches_original_binary": control["cpu"] == prior["cpu_build"]["extension_sha256"],
            "previous_gpu_matches_original_binaries": control["previous_gpu"] == orig["captured_binaries_sha256"],
            "cases": [],
        }
        for i, name in enumerate(cases):
            rec = collect(cache / name, data[name], {"cpu": cpu, "previous_gpu": prev},
                          args.rounds, args.seed + i)
            report["cases"].append(rec)
            report["host_end"] = host_sample()
            if report["candidate_sha256"] != candidate_hashes():
                raise RuntimeError("Candidate changed during timing")
            print(name, "cold", rec["summary"]["cold"]["median_ms"],
                  "warm", rec["summary"]["warm"]["median_ms"], flush=True)
            if args.output:
                write_json(args.output, report)


if __name__ == "__main__":
    main()
