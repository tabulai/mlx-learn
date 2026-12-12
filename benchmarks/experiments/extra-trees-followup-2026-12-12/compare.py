"""Compare a separately built CPU/Metal extension pair with the current library."""

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from statistics import median

from benchmarks._harness import environment
from benchmarks.random_forest import fixture
from benchmarks.random_forest_mnist import load_mnist

from mlxlearn import config_context, get_last_backend_event
from mlxlearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, _forest


def load_extension(path):
    name = path.name.split(".")[0]
    spec = importlib.util.spec_from_file_location("candidate." + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(model):
    h = hashlib.sha256()
    for member in model.estimators_:
        tree = member.tree_
        for buf in (
            tree._packed,
            tree.value,
            tree.weighted_n_node_samples,
            tree.missing_go_to_left,
        ):
            h.update(buf)
    return h.hexdigest()


def measure(train, labels, depth, boot, modules, repeats):
    keys = list(modules)
    stats = {k: {"fit_ms": []} for k in keys}
    for i in range(repeats + 1):
        for k in keys if i % 2 == 0 else keys[::-1]:
            ctor, _forest._cpu_native, metal = modules[k]
            _forest._metal_module = lambda *_, mod=metal: mod
            model = ctor(
                max_depth=depth, n_estimators=100, random_state=42, n_jobs=-1, bootstrap=boot
            )
            tic = time.perf_counter_ns()
            model.fit(train, labels)
            ms = (time.perf_counter_ns() - tic) * 1e-6
            s = stats[k]
            solver = get_last_backend_event().extra["solver"]
            if i:
                assert s["solver"] == solver
                s["fit_ms"].append(ms)
            else:
                s["solver"] = solver
                s["sha256"] = digest(model)
            del model
    assert stats["et"]["sha256"] == stats["candidate"]["sha256"]
    for s in stats.values():
        s["median_ms"] = median(s["fit_ms"])
    return stats


def main(cpu, metal, output):
    library = _forest._cpu_native, _forest._metal_module
    current = library[0], library[1](True)
    candidate = load_extension(cpu), load_extension(metal)
    for mod in (current[1], candidate[1]):
        if not mod.prepare():
            raise RuntimeError("Metal unavailable")
        limit = time.monotonic() + 60
        while not mod.ready():
            if time.monotonic() > limit:
                raise RuntimeError("Metal preparation timed out")
            time.sleep(0.01)
    report = {"environment": environment(), "results": {}}
    try:
        with config_context(device="auto"):
            modules = {
                "rf": (RandomForestClassifier, *current),
                "et": (ExtraTreesClassifier, *current),
                "candidate": (ExtraTreesClassifier, *candidate),
            }
            train, _, labels, _ = load_mnist()
            for boot in (False, True):
                key = "mnist-boot" if boot else "mnist-full"
                report["results"][key] = measure(train, labels, None, boot, modules, 6)
                print(
                    key,
                    [round(v["median_ms"], 2) for v in report["results"][key].values()],
                    flush=True,
                )
            del modules["rf"]
            for case in ("digits", "quantized"):
                train, _, labels, _, depth = fixture(case, 42)
                for n in [60000, 100000] if case == "quantized" else [len(train)]:
                    key = f"{case}-{n}"
                    report["results"][key] = measure(
                        train[:n], labels[:n], depth, False, modules, 8
                    )
                    print(
                        key,
                        [round(v["median_ms"], 2) for v in report["results"][key].values()],
                        flush=True,
                    )
    finally:
        _forest._cpu_native, _forest._metal_module = library
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
