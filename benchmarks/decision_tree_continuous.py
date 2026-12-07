"""Benchmark synchronous, public CART operations on the five large Metal fixtures.

    python -m benchmarks.decision_tree_continuous --output results.json

The default compiles the previous Metal and fused CPU controls from their frozen
sources. Four timed rounds balance estimator position and immediate predecessor.
The initialization round is reported separately. All variants see the same
in-memory NumPy inputs, and each timed fit starts with a fresh estimator. A second
seed checks CPU and current Metal fit times on the three continuous synthetic cases.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import mlx.core as mx
import numpy as np

from benchmarks._harness import environment
from benchmarks.decision_tree_fusion import SOURCE, before_estimator, identity, sha
from benchmarks.decision_tree_metal import (
    CASES,
    OPERATIONS,
    DecisionTreeClassifier,
    SklearnTree,
    assert_same_tree,
    benchmark_once,
    fixture,
    source_hashes,
    summary,
)
from benchmarks.decision_tree_metal import (
    REFERENCE as CPU_REFERENCE,
)
from mlxlearn import config_context, get_backend_diagnostics

HERE = Path(__file__).resolve().parent
METAL_REFERENCE = HERE / "reference/decision-tree-previous-metal-2026-12-01.zip"
PRIOR_RESULTS = HERE / "results/decision-tree-metal-m5-ultra-2026-12-01.json"
VARIANTS = ("cpu", "previous_metal", "metal", "sklearn")
ORDERS = [tuple(VARIANTS[(i + j) % 4] for j in (0, 1, 3, 2)) for i in range(4)]


def previous_metal(directory, package):
    manifest = json.loads(METAL_REFERENCE.with_suffix(".manifest.json").read_text())
    if sha(METAL_REFERENCE) != manifest["archive_sha256"]:
        raise ValueError("Previous Metal archive checksum mismatch")
    if sha(PRIOR_RESULTS) != manifest["previous_results_sha256"]:
        raise ValueError("Previous benchmark report checksum mismatch")
    names = ("_tree_cpu_native", "_tree_fit_metal", "_tree_metal_query")
    if package is None:
        package = Path(directory) / "mlxlearn_previous_metal"
        shutil.copytree(SOURCE, package, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        with ZipFile(METAL_REFERENCE) as archive:
            for rel in manifest["sources_sha256"]:
                (package / rel).write_bytes(archive.read(rel))
        kernel_dir = package / "_kernels"
        for name in names:
            flags = [*shlex.split(sysconfig.get_config_var("CFLAGS") or ""), "-O3", "-std=c++17", "-DNDEBUG", "-fno-fast-math", "-ffp-contract=off",
                     "-mmacosx-version-min=11.0", "-arch", "arm64", "-bundle",
                     "-undefined", "dynamic_lookup", "-I" + sysconfig.get_path("include")]
            if name == "_tree_cpu_native":
                inputs = [kernel_dir / (name + ".cpp")]
            else:
                flags += ["-fobjc-arc", "-framework", "Metal", "-framework", "Foundation"]
                inputs = [kernel_dir / (name + ".mm")]
                if name == "_tree_fit_metal":
                    inputs.append(kernel_dir / "_tree_hist_metal.mm")
            subprocess.run(["clang++", *flags, *inputs, "-o",
                            kernel_dir / (name + sysconfig.get_config_var("EXT_SUFFIX"))], check=True)
    package = package.resolve()
    if any(sha(package / rel) != h for rel, h in manifest["sources_sha256"].items()):
        raise ValueError("Previous Metal source fingerprint mismatch")
    spec = importlib.util.spec_from_file_location("mlxlearn_previous_metal", package / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    wrapper = importlib.import_module(spec.name + ".tree._classification")
    # The original estimator imports its optional Metal extensions by absolute
    # name. Resolve those two imports in the isolated baseline package.
    wrapper.import_module = lambda name: importlib.import_module(
        name.replace("mlxlearn.", spec.name + ".", 1)
    )
    binaries = {}
    for name in names:
        extension = importlib.import_module(spec.name + "._kernels." + name)
        binary = Path(extension.__file__).resolve()
        assert binary.parent == package / "_kernels"
        if name != "_tree_cpu_native":
            assert wrapper._metal_module(name, True) is extension
        binaries[str(binary.relative_to(package))] = sha(binary)
    return module, wrapper.DecisionTreeClassifier, binaries


def metal_events(get_events):
    events = {}
    for event in get_events():
        if event.estimator == "DecisionTreeClassifier" and event.operation in ("fit", "predict"):
            events[event.operation] = {"backend": event.backend, "solver": event.extra.get("solver")}
    if set(events) != {"fit", "predict"} or any(v["backend"] != "mlx" for v in events.values()):
        raise RuntimeError(f"Missing Metal execution diagnostic: {events}")
    return events


def run_case(name, variants, previous, rounds, batches, seed):
    train, query, y, target = fixture(name, seed)
    params = {"max_depth": CASES[name].depth, "random_state": seed}
    times = {op: {v: [] for v in VARIANTS} for op in OPERATIONS}
    initial, examples, models, events = {}, {}, {}, {}
    for i in range(-1, rounds):
        for key in ORDERS[i % 4]:
            policy = nullcontext()
            if key == "metal":
                policy = config_context(device="gpu")
            elif key == "previous_metal":
                policy = previous.config_context(device="gpu")
            with policy:
                model, pred, ms = benchmark_once(variants[key], train, query, y, params, batches)
            models[key] = model
            if i == -1:
                initial[key], examples[key] = ms, pred
            else:
                np.testing.assert_array_equal(pred, examples[key])
                for op in OPERATIONS:
                    times[op][key].append(ms[op])
            if key in ("metal", "previous_metal"):
                events[key] = metal_events(get_backend_diagnostics if key == "metal"
                                           else previous.get_backend_diagnostics)
            elif key == "cpu" and model.execution_backend_ != "cpu":
                raise RuntimeError("The fused CPU control switched backends")
    cpu = models["cpu"]
    leaves, probabilities = cpu.apply(query), cpu.predict_proba(query)
    for key in ("previous_metal", "metal"):
        assert_same_tree(cpu, models[key])
        np.testing.assert_array_equal(examples["cpu"], examples[key])
        np.testing.assert_array_equal(leaves, models[key].apply(query))
        np.testing.assert_array_equal(probabilities, models[key].predict_proba(query))
    summaries = {op: summary(t) for op, t in times.items()}
    for op, rec in summaries.items():
        medians = rec["median_ms"]
        rec["metal_speedup_vs_previous_metal"] = medians["previous_metal"] / medians["metal"]
        rec["rounds_faster_than_previous_metal"] = int(
            np.sum(np.asarray(times[op]["metal"]) < times[op]["previous_metal"])
        )
    return {
        "case": name, "train_shape": train.shape, "query_shape": query.shape, "dtype": str(train.dtype),
        "classes": len(cpu.classes_), "params": params, "node_count": cpu.tree_.node_count,
        "tree_depth": cpu.get_depth(), "metal_events": events,
        "train_input_sha256": hashlib.sha256(train).hexdigest(), "query_input_sha256": hashlib.sha256(query).hexdigest(),
        "train_labels_sha256": hashlib.sha256(y).hexdigest(), "test_labels_sha256": hashlib.sha256(target).hexdigest(),
        "exact_cpu_and_both_metal_nodes_probabilities_leaves_and_labels": True,
        "sklearn_prediction_agreement": float(np.mean(examples["metal"] == examples["sklearn"])),
        "test_accuracy": {v: float(np.mean(p == target)) for v, p in examples.items()},
        "initial_ms": initial, "samples_ms": times, "summary": summaries,
    }


def heldout_fit_case(name, variants, rounds, seed):
    train, query, y, _ = fixture(name, seed)
    params = {"max_depth": CASES[name].depth, "random_state": seed}
    order = ("cpu", "metal")
    samples, first, models = {k: [] for k in order}, {}, {}
    for i in range(-1, rounds):
        for key in order if i % 2 == 0 else reversed(order):
            with config_context(device="gpu") if key == "metal" else nullcontext():
                model = variants[key](**params)
                t = perf_counter_ns()
                model.fit(train, y)
                ms = (perf_counter_ns() - t) / 1e6
            if i == -1:
                first[key] = ms
            else:
                samples[key].append(ms)
            models[key] = model
            if model.execution_backend_ != {"cpu": "cpu", "metal": "mlx"}[key]:
                raise RuntimeError(f"Unexpected backend in held-out fit: {key}")
    cpu, gpu = models["cpu"], models["metal"]
    assert_same_tree(cpu, gpu)
    np.testing.assert_array_equal(cpu.predict(query), gpu.predict(query))
    np.testing.assert_array_equal(cpu.apply(query), gpu.apply(query))
    np.testing.assert_array_equal(cpu.predict_proba(query), gpu.predict_proba(query))
    medians = {k: float(np.median(v)) for k, v in samples.items()}
    return {"case": name, "seed": seed, "train_shape": train.shape, "query_shape": query.shape,
            "train_sha256": hashlib.sha256(train).hexdigest(), "query_sha256": hashlib.sha256(query).hexdigest(),
            "train_labels_sha256": hashlib.sha256(y).hexdigest(),
            "nodes": cpu.tree_.node_count, "exact_cpu_metal_tree_probabilities_leaves_and_labels": True,
            "metal_events": metal_events(get_backend_diagnostics), "initial_ms": first,
            "samples_ms": samples, "median_ms": medians, "speedup_vs_cpu": medians["cpu"] / medians["metal"],
            "rounds_faster_than_cpu": int(np.sum(np.asarray(samples["metal"]) < samples["cpu"]))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=CASES, action="append")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--prediction-batches", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--heldout-seed", type=int, default=73)
    p.add_argument("--frozen-cpu-package", type=Path)
    p.add_argument("--previous-metal-package", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.rounds < 1 or args.prediction_batches < 1:
        p.error("Rounds and prediction batches must be positive")
    if args.heldout_seed == args.seed:
        p.error("Use a distinct held-out seed")
    with tempfile.TemporaryDirectory() as directory:
        cpu = before_estimator(directory, args.frozen_cpu_package, reference=CPU_REFERENCE)
        prev, previous_estimator, binaries = previous_metal(directory, args.previous_metal_package)
        estimators = dict(zip(VARIANTS, (cpu, previous_estimator, DecisionTreeClassifier, SklearnTree),
                              strict=True))
        prior = json.loads(PRIOR_RESULTS.read_text())
        prior_cases = {r["case"]: r for r in prior["cases"]}
        report = {
            "environment": environment(), "metal_device": mx.device_info(),
            "rounds": args.rounds, "warmup_rounds": 1, "prediction_batches": args.prediction_batches,
            "seed": args.seed, "heldout_seed": args.heldout_seed, "selected_cases": args.case or list(CASES),
            "timing": "Fresh public fit, first prediction and repeated synchronized NumPy predictions",
            "round_orders": ORDERS, "benchmark_sha256": sha(Path(__file__)),
            "cpu_reference_sha256": sha(CPU_REFERENCE), "previous_metal_reference_sha256": sha(METAL_REFERENCE),
            "prior_panel_sha256": sha(PRIOR_RESULTS), "cpu_build": identity(cpu),
            "previous_metal_binaries_sha256": binaries, "candidate_sha256": source_hashes(), "cases": [],
        }
        report["cpu_matches_original_binary"] = report["cpu_build"] == prior["cpu_build"]
        report["previous_metal_matches_original_binaries"] = all(
            prior["current_build_sha256"].get(n) == h for n, h in binaries.items()
        )
        for name in report["selected_cases"]:
            item = run_case(name, estimators, prev, args.rounds, args.prediction_batches, args.seed)
            if args.seed == prior["seed"] and name in prior_cases:
                assert all(item[k] == prior_cases[name][k] for k in item if k.endswith("_sha256"))
            if report["candidate_sha256"] != source_hashes():
                raise RuntimeError("Candidate changed during benchmark")
            report["cases"].append(item)
            print(name, item["summary"]["fit"], flush=True)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
        report["heldout_continuous_fits"] = []
        for name in report["selected_cases"]:
            if name in ("binary", "wide", "multiclass"):
                item = heldout_fit_case(name, estimators, args.rounds, args.heldout_seed)
                report["heldout_continuous_fits"].append(item)
                print("held-out", name, item["median_ms"], flush=True)
        if report["candidate_sha256"] != source_hashes():
            raise RuntimeError("Candidate changed during held-out fits")
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
