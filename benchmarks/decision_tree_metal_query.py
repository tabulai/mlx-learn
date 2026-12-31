"""Measure Metal query tuning on the same fitted tree, NumPy inputs and labels.

The initial kernel validates one coordinate per lane per loop and copies the
finished shared output into a Python bytearray. The tuned kernel validates four
coordinates per lane and returns a writable view of the shared Metal buffer.

    python -m benchmarks.decision_tree_metal_query --output results.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import subprocess
import sysconfig
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks._harness import environment
from benchmarks.decision_tree_fusion import sha
from benchmarks.decision_tree_metal import CASES, fixture
from mlxlearn import config_context
from mlxlearn._kernels import _tree_metal_query as tuned
from mlxlearn.tree import DecisionTreeClassifier

KERNELS = Path(__file__).resolve().parents[1] / "src/mlxlearn/_kernels"
SOURCE = KERNELS / "_tree_metal_query.mm"
REFERENCE = Path(__file__).parent / "reference/decision-tree-previous-metal-2026-12-01.zip"
PATCH = Path(__file__).parent / "reference/decision-tree-metal-query-initial.patch"


def build_initial(directory):
    source = directory / SOURCE.name
    with zipfile.ZipFile(REFERENCE) as archive:
        source.write_bytes(archive.read(f"_kernels/{SOURCE.name}"))
    subprocess.run(["patch", "-s", "-i", str(PATCH)], cwd=directory, check=True)
    library = directory / ("_tree_metal_query" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run([
        "clang++", "-O3", "-std=c++17", "-fobjc-arc", "-mmacosx-version-min=11.0",
        "-arch", "arm64", "-bundle", "-undefined", "dynamic_lookup",
        "-framework", "Metal", "-framework", "Foundation",
        "-I" + sysconfig.get_path("include"), "-I" + str(KERNELS), str(source), "-o", str(library),
    ], check=True)
    spec = importlib.util.spec_from_file_location("initial._tree_metal_query", library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, sha(source)


def measure(case_name, modules, rounds, batches):
    X, query, y, _ = fixture(case_name, 42)
    with config_context(device="cpu"):
        model = DecisionTreeClassifier(max_depth=CASES[case_name].depth, random_state=42).fit(X, y)
    expected = model.predict(query)
    plans = {name: mod.prepare(model.tree_._packed, model._node_labels[1], X.shape[1])
             for name, mod in modules.items()}
    samples = {name: [] for name in modules}
    dtype = model.classes_.dtype
    doubles = query.dtype == np.float64
    for i in range(-1, rounds):
        for name in (list(modules) if i % 2 else reversed(modules)):
            predict, plan = modules[name].predict, plans[name]
            t0 = perf_counter_ns()
            for _ in range(batches):
                output = np.frombuffer(predict(plan, query, True, True, doubles), dtype=dtype)
            elapsed = (perf_counter_ns() - t0) * 1e-6 / batches
            if i >= 0:
                samples[name].append(elapsed)
            np.testing.assert_array_equal(output, expected)

    medians = {name: statistics.median(ms) for name, ms in samples.items()}
    return {
        "case": case_name, "query_shape": query.shape, "query_dtype": str(query.dtype),
        "nodes": model.tree_.node_count, "labels_match_cpu": True,
        "median_ms": medians, "samples_ms": samples, "speedup": medians["initial"] / medians["tuned"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.rounds, args.batches) < 1:
        parser.error("Round and batch counts must be positive")
    with tempfile.TemporaryDirectory() as directory:
        initial, initial_hash = build_initial(Path(directory))
        result = {
            "environment": environment(), "rounds": args.rounds, "batches": args.batches,
            "warmup_rounds": 1, "initial_source_sha256": initial_hash,
            "reference_archive_sha256": sha(REFERENCE),
            "tuned_source_sha256": sha(SOURCE), "tuned_binary_sha256": sha(Path(tuned.__file__)),
            "reference_patch_sha256": sha(PATCH), "cases": [],
        }
        for case in args.case or CASES:
            record = measure(case, {"initial": initial, "tuned": tuned}, args.rounds, args.batches)
            result["cases"].append(record)
            print(case, record["median_ms"], f"{record['speedup']:.2f}x", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
