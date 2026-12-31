"""Differences between the MLX releases this package supports."""

from __future__ import annotations

import re
import threading

import mlx.core as mx

from mlxlearn_common._mlx import mlx_release as _release


def supports_metal_dlpack():
    """Whether DLPack exports of this MLX release own Metal buffers.

    MLX 0.29–0.31 can report a Metal device while exporting a host pointer;
    treating that pointer as an MTLBuffer is unsafe. Only the inspected 0.32.x
    and 0.33.x release series are enabled; prereleases, unknown and future
    versions use MLX alone until their export format has been verified.
    """
    version = getattr(mx, "__version__", None)
    return isinstance(version, str) and re.fullmatch(r"0\.3[23]\.(?:0|[1-9]\d{0,2})", version) is not None


def gpu_info():
    """MLX's description of the GPU, which releases before 0.31 keep under ``mx.metal``."""
    return mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()


def metal_kernel(*, name, **arguments):
    """``mx.fast.metal_kernel`` with IEEE arithmetic, safe on every supported release.

    MLX before 0.32 differs in two ways. It has no option for the math mode and
    always compiles without fast math. And it declares an input of fewer than
    eight elements in another address space: once a call crosses that size, it
    rebuilds the kernel under the same name and frees the old one, even while
    the GPU still runs it. That faults and resets the GPU. There, each
    combination of short inputs gets a kernel of its own name.
    """
    if _release() >= (0, 32):
        return mx.fast.metal_kernel(name=name, compile_options={"math_mode": "safe"}, **arguments)
    kernels = {}

    def call(*, inputs, **options):
        short = "".join("c" if getattr(value, "size", 1) < 8 else "d" for value in inputs)
        if short not in kernels:
            kernels[short] = mx.fast.metal_kernel(name=f"{name}_{short}", **arguments)
        return kernels[short](inputs=inputs, **options)
    return call


def compiled(function):
    """``mx.compile``, around the defects it has in some supported MLX releases.

    * Before 0.29.3 a fused kernel is named after its operations, but not after
      its outputs. Two functions can then share a kernel, through a cache on disk
      even across processes, and one of them returns wrong values or crashes.
      There, functions run as written.
    * From 0.29.4 to 0.30 (fixed in 0.30.6 at the latest) it crashes on functions
      that return one output of an operation and drop another. An identity
      between the two avoids that.
    * With 0.31.2 the process aborts when a thread that ran a compiled function
      ends. There, only the main thread uses it.
    """
    release = _release()
    if release < (0, 29, 3):
        return function
    if (0, 29, 3) < release < (0, 30, 6):
        def separated(*arguments, **keywords):
            results = function(*arguments, **keywords)
            if isinstance(results, (list, tuple)):
                return tuple(map(mx.stop_gradient, results))
            return mx.stop_gradient(results)
        return mx.compile(separated)
    fused = mx.compile(function)
    if release != (0, 31, 2):
        return fused

    def call(*arguments, **keywords):
        main = threading.current_thread() is threading.main_thread()
        return (fused if main else function)(*arguments, **keywords)
    return call
