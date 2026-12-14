"""Locate and load the optional ``caelab_mesher_kernels`` shared library.

Search order: ``CAELAB_MESHER_NATIVE_LIBRARY`` (an explicit file), the
package directory (installed wheels), then the CMake build trees produced by
``python tools/build_native.py`` in a source checkout. Every wrapper treats a
missing library as "use the NumPy implementation".
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys

LIBRARY_ENV = "CAELAB_MESHER_NATIVE_LIBRARY"
BASENAME = "caelab_mesher_kernels"


def library_name(basename: str = BASENAME) -> str:
    if sys.platform == "win32":
        return f"{basename}.dll"
    if sys.platform == "darwin":
        return f"lib{basename}.dylib"
    return f"lib{basename}.so"


def candidate_paths():
    explicit = os.environ.get(LIBRARY_ENV)
    if explicit:
        return [Path(explicit)]
    name = library_name()
    here = Path(__file__).resolve().parent
    paths = [here / name]
    # src/caelab_mesher/reconstruction/native -> repository root.
    if len(here.parents) > 3:
        root = here.parents[3]
        for build in ("native/build", "native/build/Release", "build/native", "build/native/Release"):
            paths += [root / build / name, root / build / "reconstruction" / name,
                      root / build / "reconstruction" / "Release" / name]
    return paths


@lru_cache(maxsize=1)
def load_native() -> ctypes.CDLL:
    """Return the loaded kernel library or raise ``RuntimeError``."""
    for path in candidate_paths():
        if path.is_file():
            return ctypes.CDLL(str(path))
    raise RuntimeError("The caelab-mesher native kernels are not built. Run: python tools/build_native.py")


def native_version():
    """Version string compiled into the kernel library, or ``None`` if absent."""
    try:
        fn = load_native().caelab_mesher_kernels_version
    except (OSError, AttributeError, RuntimeError):
        return None
    fn.restype = ctypes.c_char_p
    fn.argtypes = []
    return fn().decode("ascii")
