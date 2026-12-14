"""Paths used to start a worker module in another Python interpreter.

A CAD runtime may be a separate interpreter (for example a Netgen or OCCT
environment) without caelab-mesher installed. The worker is then started as
``python <module file> ...`` with the package's import root on ``PYTHONPATH``.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import caelab_mesher


def source_root() -> Path:
    """Directory that contains the ``caelab_mesher`` package."""
    return Path(caelab_mesher.__file__).resolve().parent.parent


def worker_script(module: str) -> Path:
    """Absolute path of the source file implementing ``module``."""
    if not module.startswith("caelab_mesher."):
        raise ValueError("Workers must be caelab_mesher modules")
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None or not spec.origin.endswith(".py"):
        raise ValueError(f"Cannot locate the worker module {module}")
    return Path(spec.origin).resolve()


def module_arguments(module: str, *arguments) -> list[str]:
    """``-m`` style arguments for an interpreter that already imports the package."""
    return ["-m", module, *map(str, arguments)]
