"""Check the linked Ridge extension and its portable and GPU-native pipelines."""
import subprocess
import sys
import tempfile
import zipfile


def main(wheel_path):
    with zipfile.ZipFile(wheel_path) as wheel, tempfile.TemporaryDirectory() as directory:
        native = [
            name for name in wheel.namelist()
            if name.startswith(("mlxlearn/_kernels/_ridge_cpu_native.", "mlxlearn/_kernels/_ridge_metal_native."))
            and name.endswith(".so")
        ]
        if len(native) != 1 or not native[0].startswith("mlxlearn/_kernels/_ridge_cpu_native."):
            raise SystemExit(f"Expected a single linked Ridge extension in {wheel_path}, found {native}")
        library = wheel.extract("mlxlearn/_kernels/_ridge.metallib", directory)
        archs = subprocess.check_output(
            ["xcrun", "metal-lipo", library, "-archs"], text=True
        ).split()
    if not any(a.startswith("air64") for a in archs) or not any(a.startswith("applegpu_") for a in archs):
        raise SystemExit(f"Missing portable IR or native Apple GPU binaries in {wheel_path}: {archs}")
    print(f"{wheel_path}: {' '.join(archs)}")


if __name__ == "__main__":
    main(sys.argv[1])
