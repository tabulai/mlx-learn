"""Check a distribution wheel for portable and GPU-native Ridge pipelines."""
import subprocess
import sys
import tempfile
import zipfile


def main(wheel_path):
    with zipfile.ZipFile(wheel_path) as wheel, tempfile.TemporaryDirectory() as directory:
        library = wheel.extract("mlxlearn/_kernels/_ridge.metallib", directory)
        archs = subprocess.check_output(
            ["xcrun", "metal-lipo", library, "-archs"], text=True
        ).split()
    if not any(a.startswith("air64") for a in archs) or not any(a.startswith("applegpu_") for a in archs):
        raise SystemExit(f"Missing portable IR or native Apple GPU binaries in {wheel_path}: {archs}")
    print(f"{wheel_path}: {' '.join(archs)}")


if __name__ == "__main__":
    main(sys.argv[1])
