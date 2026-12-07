"""Time the original Metal splitter's native phases on fixed continuous-feature fixtures.

    python -m benchmarks.decision_tree_continuous_profile --output profile.json

A temporary instrumented copy of the previous Metal splitter records wall time
around native phases. GPU execution timestamps cover time already counted in
submit-and-wait. CPU child work includes the instrumented child timers, which
can be noticeable on deep trees with many tiny nodes. Use the separate public
four-way benchmark for uninstrumented end-to-end estimator timings.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shlex
import statistics
import subprocess
import sysconfig
import tempfile
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

from benchmarks._harness import environment
from benchmarks.decision_tree_continuous import METAL_REFERENCE, PRIOR_RESULTS
from benchmarks.decision_tree_fusion import sha
from benchmarks.decision_tree_metal import CASES, fixture

PATCH = Path(__file__).parent / "reference/decision-tree-continuous-profile.patch"


def build_profile(directory):
    manifest = json.loads(METAL_REFERENCE.with_suffix(".manifest.json").read_text())
    if sha(METAL_REFERENCE) != manifest["archive_sha256"]:
        raise ValueError("Metal archive checksum mismatch")
    with ZipFile(METAL_REFERENCE) as archive:
        for name in ("_tree_builder.h", "_tree_fit_metal.mm", "_tree_fit_shaders.h",
                     "_tree_hist_metal.mm", "_radius_common.h"):
            path = directory / name
            path.write_bytes(archive.read("_kernels/" + name))
            assert sha(path) == manifest["sources_sha256"]["_kernels/" + name]
    subprocess.run(["patch", "-s", "-p0", "-i", str(PATCH.resolve())], cwd=directory, check=True)
    return compile_fit_module(directory, "profile")


def compile_fit_module(directory, package):
    library = directory / ("_tree_fit_metal" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run([
        "clang++", *shlex.split(sysconfig.get_config_var("CFLAGS") or ""), "-O3", "-std=c++17", "-DNDEBUG", "-fno-fast-math", "-ffp-contract=off",
        "-fobjc-arc", "-mmacosx-version-min=11.0", "-arch", "arm64", "-bundle", "-undefined",
        "dynamic_lookup", "-framework", "Foundation", "-framework", "Metal",
        "-I" + sysconfig.get_path("include"), str(directory / "_tree_fit_metal.mm"),
        str(directory / "_tree_hist_metal.mm"), "-o", str(library),
    ], check=True)
    spec = importlib.util.spec_from_file_location(package + "._tree_fit_metal", library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, library


def native_inputs(case, prior, cached):
    if cached:
        with np.load(cached / (case + ".npz")) as arrays:
            X, codes = arrays["x"], arrays["y"]
    else:
        X, _, labels, _ = fixture(case, 42)
        codes = np.unique(labels, return_inverse=True)[1].ravel().astype(np.int32)
    assert hashlib.sha256(X).hexdigest() == prior["train_input_sha256"]
    # Every panel case uses contiguous integer class labels (0-based, or
    # 1-based for Covertype). Verify the encoded cached fixture as well.
    y = codes + 1 if case == "covertype" else codes.astype(np.int64)
    assert hashlib.sha256(y).hexdigest() == prior["train_labels_sha256"]
    depth = CASES[case].depth or len(X)
    seed = int(np.random.RandomState(42).randint(0, 2147483647))
    return X, codes, int(codes.max()) + 1, depth, 2, 1, seed, 0.0


def profile_case(case, native, rounds, prior, cached):
    args = native_inputs(case, prior, cached)
    samples = []
    for i in range(-1, rounds):
        start = perf_counter_ns()
        nodes, counts, tree_depth = native.fit(*args)
        wrapper_ms = (perf_counter_ns() - start) / 1e6
        data = native.profile()
        data["native_call_ms"] = wrapper_ms
        data["other_native_host_ms"] = data["native_ms"] - sum(
            data[k] for k in ("allocation_ms", "root_sort_ms", "submit_and_wait_ms",
                              "exact_cut_certification_ms", "cpu_child_partition_and_scoring_ms")
        )
        assert len(nodes) // 32 == prior["node_count"] and tree_depth == prior["tree_depth"]
        if i < 0:
            first = data
            expected = (nodes, counts)
        else:
            assert (nodes, counts) == expected
            samples.append(data)
    return {"case": case, "train_shape": args[0].shape, "initial": first, "samples": samples,
            "median": {k: statistics.median(s[k] for s in samples) for k in samples[0]}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--cached-fixtures", type=Path, help="Directory with checksummed X/codes NPZs")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.rounds < 1:
        p.error("Positive round count required")
    prior = json.loads(PRIOR_RESULTS.read_text())
    with tempfile.TemporaryDirectory() as directory:
        native, library = build_profile(Path(directory))
        report = {
            "environment": environment(), "seed": 42, "rounds": args.rounds,
            "reference_archive_sha256": sha(METAL_REFERENCE), "instrumentation_sha256": sha(PATCH),
            "driver_sha256": sha(Path(__file__)), "instrumented_binary_sha256": sha(library),
            "method": "Native fit after label encoding. Times are milliseconds. GPU execution is "
                      "included in submit-and-wait. Other host time is the residual within native_ms.",
            "cases": [],
        }
        for baseline in prior["cases"]:
            if baseline["case"] == "quantized":
                continue
            item = profile_case(baseline["case"], native, args.rounds, baseline, args.cached_fixtures)
            report["cases"].append(item)
            print(item["case"], item["median"], flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
