"""Shared fixtures. Optional SDK tests skip cleanly when the SDK is absent."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if importlib.util.find_spec("caelab_mesher") is None:
    # Source checkout without an install: make the package visible to this
    # process and to the worker subprocesses that tests start.
    sys.path.insert(0, str(SRC))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")]))

PACKAGE = SRC / "caelab_mesher"


def have(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


@pytest.fixture
def gmsh_sdk():
    if not have("gmsh"):
        pytest.skip("Gmsh Python SDK is not installed")
    import gmsh
    return gmsh


@pytest.fixture
def native_library():
    from caelab_mesher.reconstruction.native._loader import load_native
    load_native.cache_clear()
    try:
        return load_native()
    except RuntimeError:
        pytest.skip("native kernels are not built (python tools/build_native.py)")


@pytest.fixture(scope="session")
def netgen_python():
    python = os.environ.get("CAELAB_NETGEN_PYTHON")
    if not python and have("netgen"):
        python = sys.executable
    if not python:
        pytest.skip("No Netgen Python runtime (set CAELAB_NETGEN_PYTHON)")
    return python


def write_box_step(gmsh, path, size=(20.0, 10.0, 6.0)):
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("box")
        gmsh.model.occ.addBox(0, 0, 0, *size)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path
