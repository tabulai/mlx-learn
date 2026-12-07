"""Paired public CART timings before and after fusion, with scikit-learn as a control.

Run on an idle Apple Silicon Mac with the current project installed from source::

    python -m benchmarks.decision_tree_fusion --output results.json

The default builds the pre-fusion code from its frozen source reference.
--before-package can point at a previously built mlxlearn package directory
from the same snapshot. The runner checks its sources and loads its extension
under a separate module name. Fit and first predict use fresh estimators. A
second prediction timing measures repeated public calls on the same batch.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import itertools
import json
import shutil
import statistics
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from sklearn.tree import DecisionTreeClassifier as SklearnTree

from benchmarks._harness import environment
from benchmarks.decision_tree import CASES, fixture
from mlxlearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference/decision-tree-pre-fusion-2026-12-01.zip"
SOURCE = HERE.parent / "src/mlxlearn"
VARIANTS = ("before", "fused", "sklearn")
OPERATIONS = ("fit", "first_predict", "warm_predict")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def before_estimator(directory, package, *, reference=REFERENCE):
    manifest = json.loads(reference.with_suffix(".manifest.json").read_text())
    if sha(reference) != manifest["archive_sha256"]:
        raise ValueError("Frozen reference archive hash mismatch")
    native = "_kernels/_tree_cpu_native"
    if package is None:
        package = Path(directory) / "mlxlearn_before"
        shutil.copytree(SOURCE, package, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        with ZipFile(reference) as archive:
            for rel in manifest["sources_sha256"]:
                (package / rel).write_bytes(archive.read(rel))
        if sha(package / "_kernels/_radius_common.h") != manifest["shared_header_sha256"]:
            raise ValueError("The shared native header differs from the pre-fusion build")
        subprocess.run([
            "c++", "-O3", "-std=c++17", "-DNDEBUG", "-fno-fast-math", "-ffp-contract=off",
            "-mmacosx-version-min=11.0", "-arch", "arm64", "-bundle", "-undefined", "dynamic_lookup",
            "-I" + sysconfig.get_path("include"), str(package / (native + ".cpp")),
            "-o", str(package / (native + sysconfig.get_config_var("EXT_SUFFIX"))),
        ], check=True)
    package = package.resolve()
    if any(sha(package / rel) != digest for rel, digest in manifest["sources_sha256"].items()):
        raise ValueError("Pre-fusion source hash mismatch")
    spec = importlib.util.spec_from_file_location("mlxlearn_before", package / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return importlib.import_module("mlxlearn_before.tree").DecisionTreeClassifier


def identity(model):
    package = model.__module__.split(".")[0]
    kernel = importlib.import_module(package + "._kernels._tree_cpu_native")
    library = Path(kernel.__file__).resolve()
    wrapper = Path(sys.modules[model.__module__].__file__).resolve()
    if wrapper.parents[1] != library.parents[1]:
        raise ValueError("Estimator and kernel were loaded from different packages")
    return {
        "native_module": kernel.__name__, "extension_sha256": sha(library),
        "fused_predict_kernel": hasattr(kernel, "predict"),
        "native_source_sha256": sha(library.with_name("_tree_cpu_native.cpp")),
        "classifier_sha256": sha(wrapper), "structure_sha256": sha(wrapper.with_name("_structure.py")),
    }


def run_case(case, estimators, seed, rounds, batches):
    train, query, labels, target, depth = fixture(case, seed)
    params = {"max_depth": depth, "random_state": seed}
    timings = {op: {name: [] for name in VARIANTS} for op in OPERATIONS}
    orders = list(itertools.permutations(VARIANTS))
    models, predictions = {}, {}
    for i in range(-1, rounds):
        for name in orders[i % len(orders)]:
            model = estimators[name](**params)
            t0 = perf_counter_ns()
            model.fit(train, labels)
            t1 = perf_counter_ns()
            pred = model.predict(query)
            t2 = perf_counter_ns()
            for _ in range(batches):
                model.predict(query)
            t3 = perf_counter_ns()
            if i >= 0:
                elapsed_ns = (t1 - t0, t2 - t1, (t3 - t2) / batches)
                for op, ns in zip(OPERATIONS, elapsed_ns, strict=True):
                    timings[op][name].append(ns / 1e6)
            models[name], predictions[name] = model, pred

    before, fused = models["before"], models["fused"]
    np.testing.assert_array_equal(before.classes_, fused.classes_)
    for attr in ("children_left", "children_right", "feature", "threshold", "impurity",
                 "n_node_samples", "weighted_n_node_samples", "value"):
        np.testing.assert_array_equal(getattr(before.tree_, attr), getattr(fused.tree_, attr))
    np.testing.assert_array_equal(before.apply(query), fused.apply(query))
    np.testing.assert_array_equal(before.predict_proba(query), fused.predict_proba(query))
    np.testing.assert_array_equal(predictions["before"], predictions["fused"])
    summaries = {}
    for op, variants in timings.items():
        medians = {name: statistics.median(ms) for name, ms in variants.items()}
        paired = np.asarray(variants["before"]) / variants["fused"]
        summaries[op] = {
            "median_ms": medians,
            "speedup_vs_before": medians["before"] / medians["fused"],
            "speedup_vs_sklearn": medians["sklearn"] / medians["fused"],
            "median_paired_speedup_vs_before": float(np.median(paired)),
            "rounds_faster_than_before": int(np.sum(paired > 1.0)),
        }
    return {
        "case": case, "train_shape": list(train.shape), "query_rows": len(query),
        "dtype": str(train.dtype), "params": params, "n_nodes": fused.tree_.node_count,
        "before_fused_tree_and_inference_identical": True,
        "sklearn_prediction_agreement": float(np.mean(predictions["sklearn"] == predictions["fused"])),
        "accuracy": {name: float(np.mean(p == target)) for name, p in predictions.items()},
        "summary": summaries, "samples_ms": timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-package", type=Path)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--rounds", type=int, default=12, help="Six rounds cover every execution order.")
    parser.add_argument("--prediction-batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or args.prediction_batches < 1:
        parser.error("Round and batch counts must be positive")
    with tempfile.TemporaryDirectory() as directory:
        before = before_estimator(directory, args.before_package)
        variants = {"before": before, "fused": DecisionTreeClassifier, "sklearn": SklearnTree}
        report = {
            "environment": environment(), "seed": args.seed, "rounds": args.rounds,
            "warmup_rounds": 1, "prediction_batches": args.prediction_batches,
            "round_orders": list(itertools.permutations(VARIANTS)), "reference_sha256": sha(REFERENCE),
            "builds": {name: identity(variants[name]) for name in ("before", "fused")}, "cases": [],
        }
        controls = report["builds"]
        if (controls["fused"]["extension_sha256"] == controls["before"]["extension_sha256"]
                or controls["before"]["fused_predict_kernel"] or not controls["fused"]["fused_predict_kernel"]):
            raise ValueError("Fusion comparison requires distinct pre-fusion and fused native builds")
        for case in args.case or CASES:
            record = run_case(case, variants, args.seed, args.rounds, args.prediction_batches)
            report["cases"].append(record)
            print(case, {k: round(v["speedup_vs_before"], 3) for k, v in record["summary"].items()},
                  flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
