"""Time descendant Metal batches against the same CPU breadth-first planning.

    python -m benchmarks.decision_tree_continuous_ablation --output ablation.json

Both builds keep the same Metal root splitter. The control disables the
descendant offload selector in a temporary source copy. This paired comparison
times the synchronous native training call after class encoding; the separate
public benchmark includes input preparation and tree object construction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import sysconfig
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks._harness import environment
from benchmarks.decision_tree_continuous import PRIOR_RESULTS
from benchmarks.decision_tree_continuous_profile import compile_fit_module, native_inputs
from benchmarks.decision_tree_fusion import sha
from benchmarks.decision_tree_metal import source_hashes
from mlxlearn._kernels import _tree_fit_metal

# This selector controls only offloading batches of descendants. CPU planning
# and host/GPU work at the root remain identical on both sides.
SELECTOR_FILE = "_tree_fit_metal.mm"
SELECTOR = "if (on_gpu.size()*d < 512 || gpu_entries < 1000000) {"
CONTROL = "if (true) {"


def build_control(directory):
    root = Path(_tree_fit_metal.__file__).resolve().parent
    for pattern in ("*.h", "*.inc", "_tree*.mm"):
        for source in root.glob(pattern):
            shutil.copyfile(source, directory / source.name)
    source = directory / SELECTOR_FILE
    old = source.read_text()
    if old.count(SELECTOR) != 1:
        raise ValueError(f"Expected exactly one reference to the descendant selector in {source}")
    source.write_text(old.replace(SELECTOR, CONTROL))
    native, library = compile_fit_module(directory, "cpu_descendants")
    return native, library, sha(source)


def run_case(case, prior, variants, rounds, cached):
    args = native_inputs(case, prior, cached)
    samples = {k: [] for k in variants}
    initial = {}
    expected = None
    for i in range(-1, rounds):
        for k in variants if i % 2 == 0 else reversed(variants):
            start = perf_counter_ns()
            outcome = variants[k].fit(*args)
            elapsed = (perf_counter_ns() - start) / 1e6
            if expected is None:
                expected = outcome
            if outcome != expected:
                raise AssertionError(f"Different packed tree or class counts on {case}, round {i}")
            if i < 0:
                initial[k] = elapsed
            else:
                samples[k].append(elapsed)
    assert len(expected[0]) // 32 == prior["node_count"] and expected[2] == prior["tree_depth"]
    medians = {k: statistics.median(ms) for k, ms in samples.items()}
    return {"case": case, "train_shape": args[0].shape, "train_sha256": prior["train_input_sha256"],
            "node_count": prior["node_count"], "tree_depth": expected[2],
            "packed_nodes_sha256": hashlib.sha256(expected[0]).hexdigest(),
            "class_counts_sha256": hashlib.sha256(expected[1]).hexdigest(),
            "packed_trees_and_counts_identical": True, "initial_ms": initial, "samples_ms": samples,
            "median_ms": medians, "descendant_offload_speedup": medians["cpu_descendants"] / medians["tuned"],
            "rounds_faster_with_offload": int(np.sum(np.asarray(samples["cpu_descendants"]) > samples["tuned"]))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--cached-fixtures", type=Path, help="Directory with checksummed X/codes NPZs")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.rounds < 1:
        p.error("Positive round count required")
    with tempfile.TemporaryDirectory() as directory:
        candidate = source_hashes()
        control, library, control_source = build_control(Path(directory))
        report = {"environment": environment(), "seed": 42, "rounds": args.rounds, "warmup_rounds": 1,
                  "timing": "Full native fit, alternating order; class encoding and public tree construction excluded",
                  "tuned_files_sha256": candidate, "control_binary_sha256": sha(library), "python_cflags": sysconfig.get_config_var("CFLAGS"),
                  "patched_control_source_sha256": control_source, "driver_sha256": sha(Path(__file__)),
                  "selector": {"file": SELECTOR_FILE, "tuned": SELECTOR, "control": CONTROL}, "cases": []}
        for prior in json.loads(PRIOR_RESULTS.read_text())["cases"]:
            if prior["case"] == "quantized":
                continue
            item = run_case(prior["case"], prior, {"cpu_descendants": control, "tuned": _tree_fit_metal},
                            args.rounds, args.cached_fixtures)
            report["cases"].append(item)
            print(item["case"], item["median_ms"], round(item["descendant_offload_speedup"], 3), flush=True)
        if candidate != source_hashes():
            raise RuntimeError("Candidate changed during benchmark")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
