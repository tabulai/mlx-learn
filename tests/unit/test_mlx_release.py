"""The allowances for the supported MLX releases."""

import re
import threading
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mlxlearn_device import _mlx_release as release  # noqa: E402


class _Kernels:
    """Stands in for ``mx.fast.metal_kernel`` and records what it is asked for."""

    def __init__(self):
        self.built, self.called = [], []

    def __call__(self, *, name, **arguments):
        self.built.append((name, arguments))
        return lambda **options: self.called.append((name, options)) or [name]


def test_current_releases_get_the_kernel_itself(monkeypatch):
    kernels = _Kernels()
    monkeypatch.setattr(mx.fast, "metal_kernel", kernels)
    for version in ("0.32.0", "0.32.5", "0.40.1.dev7", "1.0.0", "unknown"):
        kernels.built.clear()
        monkeypatch.setattr(mx, "__version__", version, raising=False)
        release.metal_kernel(name="k", input_names=["x"], output_names=["y"], source="")
        assert kernels.built == [("k", {"input_names": ["x"], "output_names": ["y"], "source": "",
                                        "compile_options": {"math_mode": "safe"}})]


@pytest.mark.parametrize("version", ["0.29.0", "0.31.2"])
def test_earlier_releases_never_rebuild_a_kernel_under_the_same_name(monkeypatch, version):
    """They free the previous build at once, even if the GPU still runs it."""
    kernels = _Kernels()
    monkeypatch.setattr(mx.fast, "metal_kernel", kernels)
    monkeypatch.setattr(mx, "__version__", version, raising=False)
    kernel = release.metal_kernel(name="k", input_names=["a", "b"], output_names=["y"], source="")
    short, long = mx.zeros((7,)), mx.zeros((2, 4))
    for inputs in ([short, long], [long, long], [short, long], [long, 3.0], [long, long]):
        kernel(inputs=inputs, grid=(1, 1, 1))
    names = [name for name, _ in kernels.built]
    assert len(names) == len(set(names)) == 3
    assert all("compile_options" not in arguments for _, arguments in kernels.built)
    called = [name for name, _ in kernels.called]
    assert called[0] == called[2] and called[1] == called[4] and len(set(called)) == 3
    assert all(options["grid"] == (1, 1, 1) for _, options in kernels.called)


@pytest.mark.gpu
@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
def test_kernels_use_ieee_arithmetic_whatever_the_input_sizes():
    kernel = release.metal_kernel(
        name="mlxlearn_test_ieee_arithmetic", input_names=["x"], output_names=["out"],
        source="out[0] = ((x[0] + x[1]) - x[0]) - x[1]; out[1] = metal::isnan(x[2]) ? 1.0f : 0.0f;")
    for size in (3, 8, 5, 40):
        values = np.zeros(size, np.float32)
        values[:3] = 1e8, 3.0, np.nan
        out = kernel(inputs=[mx.array(values)], grid=(1, 1, 1), threadgroup=(1, 1, 1),
                     output_shapes=[(2,)], output_dtypes=[mx.float32], stream=mx.gpu)[0]
        assert out.tolist() == [(np.float32(1e8) + np.float32(3) - np.float32(1e8)) - 3.0, 1.0]


@pytest.mark.parametrize("version, fused", [("0.29.0", False), ("0.29.2", False), ("0.29.3", True), ("0.32.4", True)])
def test_functions_are_fused_only_where_kernels_have_unique_names(monkeypatch, version, fused):
    monkeypatch.setattr(mx, "compile", lambda function: (function, "fused"))
    monkeypatch.setattr(mx, "__version__", version, raising=False)

    def function(x):
        return x

    assert release.compiled(function) == ((function, "fused") if fused else function)


def test_no_result_shares_its_operation_with_a_dropped_value(monkeypatch):
    """MLX 0.29.4 and 0.30 crash on such functions."""
    monkeypatch.setattr(mx, "__version__", "0.30.0", raising=False)
    separated, identity = [], mx.stop_gradient
    monkeypatch.setattr(mx, "stop_gradient", lambda value: separated.append(value) or identity(value))
    x = mx.arange(8, dtype=mx.float32)
    assert release.compiled(lambda x: mx.split(x, 4)[1])(x).tolist() == [2.0, 3.0]
    assert len(separated) == 1
    quotient, last = release.compiled(lambda x, scale: (mx.divmod(x, scale)[0], x[-1]))(x, mx.array(3.0))
    assert quotient.tolist() == [0, 0, 0, 1, 1, 1, 2, 2] and last.item() == 7
    assert len(separated) == 3


def test_threads_run_no_fused_functions_where_that_aborts(monkeypatch):
    """MLX 0.31.2 aborts the process when such a thread ends."""
    monkeypatch.setattr(mx, "compile", lambda function: lambda x: ("fused", function(x)))
    monkeypatch.setattr(mx, "__version__", "0.31.2", raising=False)
    function = release.compiled(lambda x: x)
    results = [function(1)]
    thread = threading.Thread(target=lambda: results.append(function(2)))
    thread.start()
    thread.join()
    assert results == [("fused", 1), 2]


def test_sources_build_kernels_only_through_these_helpers():
    package = Path(release.__file__).parents[1]
    sources = [path for name in ("mlxlearn", "mlxlearn_device") for path in (package / name).rglob("*.py")]
    direct = re.compile(r"^@mx\.compile|\bmx\.compile\(|\bmx\.fast\.metal_kernel\(", re.MULTILINE)
    assert len(sources) > 50
    assert [path.name for path in sources if direct.search(path.read_text())] == ["_mlx_release.py"]
