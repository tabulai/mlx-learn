"""Build the optional Apple Silicon Metal and exact CPU search extensions."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

_RIDGE_LIBRARY = "mlxlearn._kernels._ridge"
_KERNELS = Path("src/mlxlearn/_kernels")


class MetalBuildExt(build_ext):
    """Build native modules and a Metal library using the macOS SDK."""

    def build_extensions(self):
        if ".mm" not in self.compiler.src_extensions:
            self.compiler.src_extensions.append(".mm")
        super().build_extensions()

    def get_ext_filename(self, fullname):
        # Model the generated metallib as a build_ext output. Setuptools then
        # installs or copies it alongside the modules, including editable builds.
        if fullname in ("_ridge", _RIDGE_LIBRARY):
            return os.path.join(*fullname.split(".")) + ".metallib"
        return super().get_ext_filename(fullname)

    def build_extension(self, ext):
        if ext.name == "mlxlearn._kernels._tree_fit_metal":
            self._embed_tree_library(ext)
        elif ext.name == "mlxlearn._kernels._tree_metal_query":
            self._embed_tree_query_library(ext)
        elif ext.name == "mlxlearn._kernels._forest_metal":
            self._embed_forest_library(ext)
        if ext.name != _RIDGE_LIBRARY:
            return super().build_extension(ext)
        out = Path(self.get_ext_fullpath(ext.name))
        xcrun = shutil.which("xcrun")
        if xcrun is None or subprocess.run(
            [xcrun, "-sdk", "macosx", "metal", "--version"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode:
            self.warn("Metal compiler unavailable; Ridge will use the runtime fallback")
            out.unlink(missing_ok=True)
            ext.optional = True
            self._ridge_library_skipped = True
            return

        temp = Path(self.build_temp) / "ridge-metal"
        self.mkpath(str(temp))
        self.mkpath(str(out.parent))
        sdk = [xcrun, "-sdk", "macosx"]
        objects = []
        for source in ext.sources:
            air = str(temp / (Path(source).stem + ".air"))
            self.spawn([*sdk, "metal", "-std=macos-metal2.3", "-target", "air64-apple-macos11.0",
                        "-fno-fast-math", f"-fmodules-cache-path={temp}/modules",
                        "-c", source, "-o", air])
            objects.append(air)
        ir = temp / "_ridge_ir.metallib"
        self.spawn([*sdk, "metallib", *objects, "-o", str(ir)])
        # The portable AIR works across OS versions. Add ready-to-load native
        # pipelines for Apple silicon GPUs known to the build SDK. The driver
        # can fall back to AIR when its pipeline keys differ from that SDK.
        script = temp / "ridge.mtlp-json"
        archive = temp / "ridge_gpu.metallib"
        combined = temp / "ridge_universal.metallib"
        try:
            signature = subprocess.check_output([xcrun, "metal-objdump", "--syms", str(ir)], text=True)
            functions = [line.split()[-1] for line in signature.splitlines() if " FUNCTION_LIST " in line]
            if not functions:
                raise ValueError("Metal toolchain did not list any Ridge compute functions")
            script.write_text(json.dumps({
                "libraries": {"paths": [{"label": "ridge", "path": str(ir.resolve())}]},
                "pipelines": {"compute_pipelines": [
                    {"compute_function": "alias:ridge#" + name} for name in functions
                ]},
            }))
            version = subprocess.check_output([*sdk, "--show-sdk-version"], text=True).strip()
            # Apple7 is the first Apple silicon Mac GPU family. This filter
            # avoids also shipping Intel and AMD graphics binaries.
            subprocess.run([*sdk, "metal-tt", "-target", "air64-apple-macos" + version,
                            "-gpu-family", "apple7", str(ir), str(script), "-o", str(archive)], check=True)
            subprocess.run([xcrun, "metal-lipo", "-create", str(ir), str(archive),
                            "-output", str(combined)], check=True)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            self.warn(f"Ridge GPU binary archive unavailable; bundling portable Metal IR ({exc})")
            self.copy_file(str(ir), str(out))
        else:
            self.copy_file(str(combined), str(out))

    def copy_extensions_to_source(self):
        if getattr(self, "_ridge_library_skipped", False):
            (_KERNELS / "_ridge.metallib").unlink(missing_ok=True)
        super().copy_extensions_to_source()

    def get_output_mapping(self):
        mapping = super().get_output_mapping()
        if getattr(self, "_ridge_library_skipped", False):
            # Strict editable mode links each declared output into its package tree.
            mapping = {out: src for out, src in mapping.items() if not out.endswith("/_ridge.metallib")}
        return mapping

    def _embed_metallib(self, extension, *, label, programs, header_name, symbol, macro):
        """Compile embedded Metal shaders to portable AIR plus an Apple Silicon binary archive."""
        xcrun = shutil.which("xcrun")
        if xcrun is None:
            self.warn(f"Building {label} kernels with runtime MSL compilation: xcrun unavailable")
            return
        directory = Path(self.build_temp, "tree-metallib").resolve()
        directory.mkdir(parents=True, exist_ok=True)
        sdk = [xcrun, "-sdk", "macosx"]
        objects = []
        try:
            for item in programs:
                name, delimiter = item[0], item[1]
                fast_math = bool(item[2]) if len(item) > 2 else False
                # The raw C++ literals also serve as the runtime compiler fallback.
                source = (_KERNELS / name).read_text().split(f'R"{delimiter}(', 1)[1].split(f'){delimiter}"', 1)[0]
                shader = directory / (Path(name).stem + ".metal")
                obj = shader.with_suffix(".air")
                shader.write_text(source)
                cmd = [*sdk, "metal", "-std=macos-metal2.3", "-mmacosx-version-min=11.0"]
                if not fast_math:
                    cmd.append("-fno-fast-math")
                cmd.extend([f"-fmodules-cache-path={directory}/modules", "-c", str(shader), "-o", str(obj)])
                subprocess.run(cmd, check=True, capture_output=True)
                objects.append(str(obj))
            library = directory / f"{label}.metallib"
            subprocess.run([*sdk, "metallib", *objects, "-o", str(library)],
                           check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", b"")
            if isinstance(detail, bytes):
                detail = detail.decode(errors="replace")
            self.warn(f"Building {label} kernels with runtime MSL compilation: {detail.strip() or exc}")
            return
        # Mirror Ridge's universal library pipeline: keep portable AIR for older
        # or newer drivers and append precompiled Apple Silicon GPU pipelines.
        script = directory / f"{label}.mtlp-json"
        archive = directory / f"{label}_gpu.metallib"
        combined = directory / f"{label}_universal.metallib"
        archive.unlink(missing_ok=True)
        combined.unlink(missing_ok=True)
        embedded_path = library
        try:
            signature = subprocess.check_output(
                [xcrun, "metal-objdump", "--syms", str(library)],
                text=True, stderr=subprocess.PIPE,
            )
            functions = list(dict.fromkeys(
                line.split()[-1] for line in signature.splitlines() if " FUNCTION_LIST " in line
            ))
            if not functions:
                raise ValueError(f"Metal toolchain did not list any {label} compute functions")
            script.write_text(json.dumps({
                "libraries": {"paths": [{"label": label, "path": str(library.resolve())}]},
                "pipelines": {"compute_pipelines": [
                    {"compute_function": f"alias:{label}#" + name} for name in functions
                ]},
            }))
            version = subprocess.check_output(
                [*sdk, "--show-sdk-version"], text=True, stderr=subprocess.PIPE,
            ).strip()
            # Apple7 is the first Apple silicon Mac GPU family. This filter
            # avoids also shipping Intel and AMD graphics binaries.
            subprocess.run(
                [*sdk, "metal-tt", "-target", "air64-apple-macos" + version,
                 "-gpu-family", "apple7", str(library), str(script), "-o", str(archive)],
                check=True, capture_output=True,
            )
            subprocess.run(
                [xcrun, "metal-lipo", "-create", str(library), str(archive), "-output", str(combined)],
                check=True, capture_output=True,
            )
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", b"")
            if isinstance(detail, bytes):
                detail = detail.decode(errors="replace")
            self.warn(
                f"{label} GPU binary archive unavailable; bundling portable Metal IR "
                f"({detail.strip() or exc})"
            )
        else:
            embedded_path = combined
        # Keeping the metallib in the extension works for editable installs, ordinary
        # wheels and installations without an on-machine Metal command-line tool.
        data = embedded_path.read_bytes()
        table = tuple(f"\\x{byte:02x}" for byte in range(256))
        chunks = ('"' + "".join(table[byte] for byte in data[i:i+32]) + '"'
                  for i in range(0, len(data), 32))
        header = directory / header_name
        contents = f"static const char {symbol}[] =\n" + "\n".join(chunks) + ";\n"
        if not header.exists() or header.read_text() != contents:
            header.write_text(contents)
        if str(directory) not in extension.include_dirs:
            extension.include_dirs.append(str(directory))
        if str(header) not in extension.depends:
            extension.depends.append(str(header))
        macro_entry = (macro, "1")
        if macro_entry not in extension.define_macros:
            extension.define_macros.append(macro_entry)

    def _embed_tree_library(self, extension):
        """Compile both training shaders to AIR plus an Apple Silicon binary archive."""
        self._embed_metallib(
            extension,
            label="tree",
            programs=(("_tree_fit_shaders.h", "METAL"), ("_tree_hist_metal.mm", "MSL")),
            header_name="_tree_metallib.h",
            symbol="tree_metallib",
            macro="MLX_TREE_EMBEDDED_LIBRARY",
        )

    def _embed_tree_query_library(self, extension):
        """Compile the query shader to AIR plus an Apple Silicon binary archive."""
        self._embed_metallib(
            extension,
            label="tree_query",
            programs=(("_tree_metal_query.mm", "MSL"),),
            header_name="_tree_query_metallib.h",
            symbol="tree_query_metallib",
            macro="MLX_TREE_QUERY_EMBEDDED_LIBRARY",
        )

    def _embed_forest_library(self, extension):
        """Compile the forest training and query shaders to AIR plus an Apple Silicon archive."""
        self._embed_metallib(
            extension,
            label="forest",
            programs=(
                ("_forest_shaders.h", "FOREST"),
                ("_forest_train_shaders.h", "FOREST_TRAIN", True),
            ),
            header_name="_forest_metallib.h",
            symbol="forest_metallib",
            macro="MLX_FOREST_EMBEDDED_LIBRARY",
        )


extensions = []
if sys.platform == "darwin" and platform.machine() == "arm64":
    # The framework Python may advertise a universal2 / macOS 10.13 target
    # even when building on Apple silicon. The native backend targets arm64,
    # whose minimum macOS version is 11; do not emit a misleading wheel tag.
    os.environ.setdefault("ARCHFLAGS", "-arch arm64")
    deployment_target = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
    if not deployment_target or tuple(map(int, deployment_target.split("."))) < (11, 0):
        os.environ["MACOSX_DEPLOYMENT_TARGET"] = "11.0"
    # Universal Python distributions report a universal2 platform even when
    # ARCHFLAGS selects only arm64. Keep the wheel tag aligned with the actual
    # native binary, rather than advertising an unavailable x86_64 extension.
    os.environ.setdefault(
        "_PYTHON_HOST_PLATFORM", f"macosx-{os.environ['MACOSX_DEPLOYMENT_TARGET']}-arm64"
    )
    extensions.append(
        Extension(
            "mlxlearn._solvers._metal_loop",
            ["src/mlxlearn/_solvers/_metal_loop.mm"],
            depends=["src/mlxlearn/_solvers/_metal_cg.h"],
            language="c++",
            define_macros=[("Py_LIMITED_API", "0x030A0000")],
            py_limited_api=True,
            extra_compile_args=["-std=c++17", "-fobjc-arc"],
            extra_link_args=["-framework", "Foundation", "-framework", "Metal"],
            optional=True,
        )
    )
    extensions.append(Extension(
        _RIDGE_LIBRARY,
        sources=[str(_KERNELS / name) for name in ("_ridge_single.metal", "_ridge_sketch.metal", "_ridge_gram.metal")],
    ))
    extensions.append(
        Extension(
            "mlxlearn._kernels._ridge_cpu_native",
            [str(_KERNELS / name) for name in ("_ridge_cpu_native.cpp", "_ridge_metal_native.mm")],
            depends=[str(_KERNELS / name) for name in (
                "_ridge_block.h", "_ridge_small.h", "_ridge_stream.h", "_coordinate_descent.h",
                "_coordinate_gram.h", "_coordinate_metal.h", "_gram_product.h", "_ridge_pipeline.h",
                "_ridge_sketch_factor.h",
            )],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc", "-fno-fast-math", "-ffp-contract=off"],
            extra_link_args=["-framework", "Foundation", "-framework", "Metal", "-framework", "Accelerate"],
            optional=True,
        )
    )
    extensions.append(
        Extension(
            "mlxlearn._kernels._neighbors_cpu_native",
            ["src/mlxlearn/_kernels/_neighbors_cpu_native.cpp"],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off"],
            optional=True,
        )
    )
    # Exact multithreaded radius engine (KD-tree, brute force, candidate
    # finisher, fused reductions); GCD threads, no NumPy C API.
    extensions.append(
        Extension(
            "mlxlearn._kernels._radius_cpu_native",
            [
                "src/mlxlearn/_kernels/_radius_cpu_native.cpp",
                "src/mlxlearn/_kernels/_radius_tree.cpp",
            ],
            depends=["src/mlxlearn/_kernels/_radius_common.h"],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off"],
            optional=True,
        )
    )
    tree_headers = [
        "_radius_common.h", "_sorting.h", "_forest_sort_networks.h", "_tree_builder.h", "_tree_query.h",
    ]
    for module, source in (
        ("mlxlearn._kernels._tree_cpu_native", "src/mlxlearn/_kernels/_tree_cpu_native.cpp"),
        ("mlxlearn._kernels._forest_cpu_native", "src/mlxlearn/_kernels/_forest_cpu_native.cpp"),
        ("mlxlearn._solvers._smo_native", "src/mlxlearn/_solvers/_smo_native.cpp"),
        ("mlxlearn._solvers._smo_block_native", "src/mlxlearn/_solvers/_smo_block_native.cpp"),
        ("mlxlearn._kernels._svc_cpu_native", "src/mlxlearn/_kernels/_svc_cpu_native.cpp"),
    ):
        depends = []
        if module == "mlxlearn._kernels._tree_cpu_native":
            depends = ["src/mlxlearn/_kernels/" + header for header in tree_headers]
        elif module == "mlxlearn._kernels._forest_cpu_native":
            depends = [
                "src/mlxlearn/_kernels/" + header
                for header in [
                    *tree_headers, "_forest_builder.h", "_forest_fast_cpu.h", "_forest_general.h", "_forest_query.h",
                ]
            ]
        elif "._solvers._smo_" in module:
            depends = ["src/mlxlearn/_solvers/_smo_common.h"]
        extra_compile_args = ["-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off"]
        if module == "mlxlearn._kernels._forest_cpu_native":
            extra_compile_args.append("-mcpu=apple-m1")
        extensions.append(
            Extension(
                module,
                [source],
                depends=depends,
                language="c++",
                extra_compile_args=extra_compile_args,
                extra_link_args=["-framework", "Accelerate"]
                if module == "mlxlearn._kernels._svc_cpu_native" else [],
                optional=True,
            )
        )
    for module, sources, headers in (
        ("_tree_fit_metal", ["_tree_fit_metal.mm", "_tree_hist_metal.mm"],
         [*tree_headers, "_tree_fit_shaders.h"]),
        ("_tree_metal_query", ["_tree_metal_query.mm"], ["_radius_common.h"]),
        ("_forest_metal", ["_forest_metal.mm"],
         [*tree_headers, "_forest_builder.h", "_forest_fast_cpu.h", "_forest_shaders.h", "_forest_train_shaders.h"]),
    ):
        directory = "src/mlxlearn/_kernels/"
        extensions.append(Extension(
            f"mlxlearn._kernels.{module}",
            [directory + source for source in sources],
            depends=[directory + header for header in headers],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fobjc-arc", "-fno-fast-math", "-ffp-contract=off",
                                *(["-mcpu=apple-m1"] if module == "_forest_metal" else [])],
            extra_link_args=["-framework", "Foundation", "-framework", "Metal"],
            optional=True,
        ))

# There is no bdist_wheel py_limited_api option here: only the logistic Metal loop
# uses the limited API, so the wheel must carry the actual CPython ABI tag.
setup(ext_modules=extensions, cmdclass={"build_ext": MetalBuildExt})
