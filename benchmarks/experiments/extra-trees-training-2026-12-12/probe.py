"""Build temporary copies of the native extension and compare ExtraTrees fits on Apple Silicon."""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sysconfig
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from benchmarks.random_forest import fixture
from benchmarks.random_forest_mnist import load_mnist

from mlxlearn import config_context
from mlxlearn.ensemble import ExtraTreesClassifier, _forest

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[2] / "src/mlxlearn/_kernels"
VARIANTS = {"control": (), "row": ("row",), "simd": ("simd",), "both": ("row", "simd")}


def build(folder, name, patches):
    dst = folder / name
    dst.mkdir()
    for file in ("_forest_cpu_native.cpp", "_forest_general.h"):
        shutil.copyfile(KERNELS / file, dst / file)
    for patch in patches:
        subprocess.run(["patch", "-s", "-p1", "-i", HERE / f"{patch}.patch"], cwd=dst, check=True)
    lib = dst / "_forest_cpu_native.so"
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-mcpu=apple-m1",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-DNDEBUG",
            "-fPIC",
            "-bundle",
            "-undefined",
            "dynamic_lookup",
            "-I",
            sysconfig.get_path("include"),
            "-I",
            KERNELS,
            dst / "_forest_cpu_native.cpp",
            "-o",
            lib,
        ],
        check=True,
    )
    spec = importlib.util.spec_from_file_location(name + "._forest_cpu_native", lib)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def digest(model):
    h = hashlib.sha256()
    for estimator in model.estimators_:
        tree = estimator.tree_
        for item in (
            tree._packed,
            tree.weighted_n_node_samples,
            tree.value,
            tree.missing_go_to_left,
        ):
            h.update(item)
    return h.hexdigest()


def measure(builds, X, y, depth, repeats):
    measurements = {k: {"fit_ms": []} for k in builds}
    for r in range(repeats + 1):
        for k in list(builds) if r % 2 == 0 else list(builds)[::-1]:
            _forest._cpu_native = builds[k]
            start = perf_counter_ns()
            model = ExtraTreesClassifier(
                n_estimators=100, max_depth=depth, n_jobs=-1, random_state=42
            ).fit(X, y)
            ms = (perf_counter_ns() - start) * 1e-6
            if r:
                measurements[k]["fit_ms"].append(ms)
            else:
                measurements[k]["sha256"] = digest(model)
            del model
    if len({m["sha256"] for m in measurements.values()}) != 1:
        raise ValueError(f"Tree mismatch at depth {depth}")
    for name, m in measurements.items():
        m["median_ms"] = median(m["fit_ms"])
        print(name, depth, round(m["median_ms"], 2), flush=True)
    return measurements


def profile(builds, X, y, depth, log):
    # Capture only this process's native counters. Restore stderr even if fitting fails.
    with log.open("w") as f:
        saved = os.dup(2)
        try:
            os.dup2(f.fileno(), 2)
            result = measure(builds, X, y, depth, 4)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
    lines = log.read_text().splitlines()
    if len(lines) != 5 or not all(s.startswith("profile ") for s in lines):
        raise RuntimeError(lines)
    runs = [list(map(int, s.split()[1:])) for s in lines[1:]]
    phases = ("setup_ns", "grow_ns", "copy_ns", "workers_ns")
    fields = (
        "split_calls",
        "rows",
        "split_ns",
        "range_scans",
        "range_values",
        "score_scans",
        "score_values",
    )
    labels = ("2-8", "9-32", "33-128", "129-512", "513-2048", "2049-8192", "8193+")
    result["phase_samples"] = [dict(zip(phases, r[:4], strict=True)) for r in runs]
    counts = list(map(median, zip(*runs, strict=True)))[4:]
    result["buckets_median"] = {
        label: dict(zip(fields, counts[i * 7 : (i + 1) * 7], strict=True))
        for i, label in enumerate(labels)
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["variants", "profile", "other"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    variants = {"profile": ("profile",)} if args.mode == "profile" else VARIANTS
    with TemporaryDirectory() as tmp, config_context(device="cpu"):
        folder = Path(tmp)
        builds = {"installed": _forest._cpu_native}
        builds.update({k: build(folder, k, patches) for k, patches in variants.items()})
        results = {}
        try:
            if args.mode == "other":
                for case in ("digits", "quantized"):
                    X, _, y, _, depth = fixture(case, 42)
                    # Restrict the dense fixture to the byte splitter's supported size.
                    results[case] = measure(builds, X[:60000], y[:60000], depth, 6)
            else:
                X, _, y, _ = load_mnist()
                for depth in (None, 8, 12):
                    if args.mode == "profile":
                        results[str(depth)] = profile(builds, X, y, depth, folder / "counters")
                    else:
                        results[str(depth)] = measure(builds, X, y, depth, 6)
        finally:
            _forest._cpu_native = builds["installed"]
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
