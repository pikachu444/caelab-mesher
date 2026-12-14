#!/usr/bin/env python3
"""Configure and build the caelab-mesher native components with CMake.

    python tools/build_native.py               # kernel library only
    python tools/build_native.py --occt        # also OCCT tools and medial library
    python tools/build_native.py --version     # print the native source version

The kernel library is written to native/build/reconstruction/, where
caelab_mesher.reconstruction.native finds it in a source checkout. Set
CAELAB_MESHER_NATIVE_LIBRARY to use a library elsewhere.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"


def native_version() -> str:
    match = re.search(r"project\(caelab_mesher_native VERSION ([0-9.]+)", (NATIVE / "CMakeLists.txt").read_text())
    if not match:
        raise SystemExit("Cannot find the native project version")
    return match.group(1)


def library_path(build: Path) -> Path:
    name = ("caelab_mesher_kernels.dll" if sys.platform == "win32" else
            "libcaelab_mesher_kernels.dylib" if sys.platform == "darwin" else "libcaelab_mesher_kernels.so")
    for candidate in (build / "reconstruction" / name, build / "reconstruction" / "Release" / name):
        if candidate.is_file():
            return candidate
    return build / "reconstruction" / name


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="store_true", help="print the native source version and exit")
    parser.add_argument("--build-dir", type=Path, default=NATIVE / "build")
    parser.add_argument("--occt", action="store_true", help="build the Open CASCADE tools and medial library")
    parser.add_argument("--occt-prefix", type=Path, help="Open CASCADE install prefix (CMake package search path)")
    parser.add_argument("--if-needed", action="store_true", help="skip when the kernel library already exists")
    parser.add_argument("--config", default="Release")
    parser.add_argument("--jobs", type=int, default=max(1, min(2, os.cpu_count() or 1)))
    args = parser.parse_args(argv)
    if args.version:
        print(f"caelab-mesher native {native_version()}")
        return 0
    build = args.build_dir.resolve()
    if args.if_needed and library_path(build).is_file() and not args.occt:
        print(library_path(build))
        return 0
    cmake = shutil.which("cmake")
    if cmake is None:
        raise SystemExit("CMake 3.20 or newer is required")
    configure = [cmake, "-S", str(NATIVE), "-B", str(build), f"-DCMAKE_BUILD_TYPE={args.config}",
                 f"-DCAELAB_MESHER_WITH_OCCT={'ON' if args.occt else 'OFF'}"]
    if args.occt_prefix:
        configure.append(f"-DCMAKE_PREFIX_PATH={args.occt_prefix.resolve()}")
    subprocess.run(configure, check=True)
    subprocess.run([cmake, "--build", str(build), "--config", args.config, "--parallel", str(args.jobs)], check=True)
    print(library_path(build))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
