"""Alternate a saved pair of forest extensions with the current build on the same data."""

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
import sysconfig
import time
from pathlib import Path

from benchmarks._harness import environment
from benchmarks.random_forest import fixture
from benchmarks.random_forest_mnist import load_mnist

from mlxlearn import config_context, get_last_backend_event
from mlxlearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, _forest


def load(directory, name):
    path = directory / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    spec = importlib.util.spec_from_file_location("baseline." + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_wrapper(path):
    spec = importlib.util.spec_from_file_location("mlxlearn.ensemble._baseline_forest", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def digest(model):
    h = hashlib.sha256()
    for member in model.estimators_:
        t = member.tree_
        for buf in (t._packed, t.value, t.weighted_n_node_samples, t.missing_go_to_left):
            h.update(buf)
    return h.hexdigest()


def measure(modules, repeats, X, y, dataset, device, cls, trees, depth, boot, fraction=None):
    params = {
        "n_estimators": trees,
        "max_depth": depth,
        "bootstrap": boot,
        "n_jobs": -1,
        "random_state": 42,
    }
    if fraction is not None:
        params["max_samples"] = fraction
    result = {"dataset": dataset, "device": device, "classifier": cls.__name__, "params": params}
    result.update(before={"fit_ms": []}, after={"fit_ms": []})
    with config_context(device=device):
        for i in range(repeats + 1):
            for key in modules if i % 2 == 0 else reversed(modules):
                wrapper, cpu, metal = modules[key]
                wrapper._cpu_native = cpu
                wrapper._metal_module = lambda *_, mod=metal: mod
                model = getattr(wrapper, cls.__name__)(**params)
                start = time.perf_counter_ns()
                model.fit(X, y)
                ms = (time.perf_counter_ns() - start) / 1e6
                solver = get_last_backend_event().extra["solver"]
                if i == 0:
                    result[key].update(solver=solver, sha256=digest(model))
                else:
                    assert result[key]["solver"] == solver
                    result[key]["fit_ms"].append(ms)
                del model
    for key in modules:
        result[key]["median_ms"] = statistics.median(result[key]["fit_ms"])
    before, after = result["before"], result["after"]
    assert before["sha256"] == after["sha256"], result
    assert before["solver"] == after["solver"], result
    result["speedup"] = before["median_ms"] / after["median_ms"]
    print(
        dataset,
        device,
        cls.__name__,
        trees,
        depth,
        boot,
        round(before["median_ms"], 2),
        round(after["median_ms"], 2),
        flush=True,
    )
    return result


def workloads(suite):
    classifiers = (ExtraTreesClassifier, RandomForestClassifier)
    if suite == "digits":
        X, _, y, _, depth = fixture("digits", 42)
        for cls in reversed(classifiers):
            yield X, y, "digits", "auto", cls, 100, depth, cls().bootstrap
        return

    if suite == "shallow":
        X, _, y, _ = load_mnist()
        for trees, depth in [(16, 5), (100, 8)]:
            for device in ("auto", "cpu", "gpu"):
                for cls in classifiers:
                    yield X, y, "mnist", device, cls, trees, depth, cls().bootstrap
        return

    if suite == "shapes":
        X, _, y, _, _ = fixture("quantized", 42)
        for n, trees, depth in [(60000, 100, 10), (60000, 100, None), (12000, 32, None)]:
            for cls in reversed(classifiers):
                yield X[:n], y[:n], f"quantized-{n}", "auto", cls, trees, depth, cls().bootstrap
        X, _, y, _ = load_mnist()
        for cls in reversed(classifiers):
            for fraction in (0.2, 0.5):
                yield X, y, "mnist", "auto", cls, 100, None, True, fraction
        return

    X, _, y, _ = load_mnist()
    for device, trees, depth in [
        ("auto", 100, None),
        ("auto", 100, 8),
        ("auto", 100, 12),
        ("auto", 16, None),
        ("auto", 32, None),
        ("auto", 200, None),
        ("cpu", 100, None),
        ("gpu", 32, 8),
        ("gpu", 32, None),
    ]:
        for cls in classifiers:
            default = cls().bootstrap
            yield X, y, "mnist", device, cls, trees, depth, default
            if trees == 100 and depth is None:
                yield X, y, "mnist", device, cls, trees, depth, not default
    for case in ("quantized", "digits"):
        X, _, y, _, depth = fixture(case, 42)
        for cls in classifiers:
            yield X, y, case, "auto", cls, 100, depth, cls().bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline", type=Path, help="Directory containing the old CPU and Metal modules"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--suite", choices=("main", "shapes", "digits", "shallow"), default="main")
    parser.add_argument("--baseline-wrapper", type=Path, help="Earlier ensemble/_forest.py")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    original = _forest._cpu_native, _forest._metal_module
    modules = {
        "before": (
            load_wrapper(args.baseline_wrapper) if args.baseline_wrapper else _forest,
            load(args.baseline, "_forest_cpu_native"),
            load(args.baseline, "_forest_metal"),
        ),
        "after": (_forest, original[0], original[1](True)),
    }
    for _, _, metal in modules.values():
        if not metal.prepare():
            raise RuntimeError("Metal unavailable")
        deadline = time.monotonic() + 60
        while not metal.ready():
            if time.monotonic() > deadline:
                raise RuntimeError("Metal preparation timed out")
            time.sleep(0.01)

    report = {"environment": environment(), "repeats": args.repeats, "results": []}
    try:
        for params in workloads(args.suite):
            report["results"].append(measure(modules, args.repeats, *params))
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        _forest._cpu_native, _forest._metal_module = original


if __name__ == "__main__":
    main()
