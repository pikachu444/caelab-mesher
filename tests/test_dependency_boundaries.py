"""AST dependency boundaries of the caelab_mesher package.

* no GUI toolkit, solver-deck, preprocessor-application or legacy-repository
  imports anywhere in the package;
* layering: base modules < reconstruction < adapters < application < pipeline < cli;
* modules excluded by the provenance audit are absent and never imported;
* every ``caelab_mesher.*`` module named in source text (worker ``-m``
  commands) exists.
"""
from __future__ import annotations

import ast
import importlib.util
import re

import pytest

from conftest import PACKAGE

FORBIDDEN_TOP_LEVEL = {
    "vtk", "vtkmodules",
    "PySide2", "PySide6", "PyQt4", "PyQt5", "PyQt6", "qtpy", "shiboken2", "shiboken6", "sip",
    "radioss", "caelab_prep", "cae_core", "product_identity", "rea", "REA",
}
EXCLUDED_MODULES = {
    "caelab_mesher.reconstruction.structured_surface",
    "caelab_mesher.reconstruction.netgen_fill",
    "caelab_mesher.reconstruction.native.quad",
    "caelab_mesher.reconstruction.native.tetra",
    "caelab_mesher.application.generated_mesh_adoption",
    "caelab_mesher.application.mesher_solver_gate",
    "caelab_mesher.application.solver_capabilities",
}
LAYER = {"errors": 0, "assets": 0, "reconstruction": 1, "adapters": 2, "application": 3,
         "reports": 3, "pipeline": 4, "cli": 5, "__main__": 5, "__init__": 0}


def modules():
    for path in sorted(PACKAGE.rglob("*.py")):
        parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        yield name, path


def imports(name, path):
    tree = ast.parse(path.read_text(encoding="utf8"), str(path))
    package = name if path.name == "__init__.py" else name.rsplit(".", 1)[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                base = ".".join(parts + ([base] if base else []))
            yield base, node.lineno
            for alias in node.names:
                yield f"{base}.{alias.name}", node.lineno


ALL = list(modules())


def layer(module):
    parts = module.split(".")
    if parts[0] != "caelab_mesher":
        return None
    return LAYER.get(parts[1] if len(parts) > 1 else "__init__", 0)


def test_package_has_expected_size():
    assert len(ALL) >= 158  # 155 through C1, two pure kernels and one OCC adapter in C2
    assert {"caelab_mesher.reconstruction.quad_recombination",
            "caelab_mesher.reconstruction.sweep_topology",
            "caelab_mesher.adapters.occ_sweep"} <= {name for name, _ in ALL}


@pytest.mark.parametrize("name,path", ALL, ids=[n for n, _ in ALL])
def test_no_forbidden_imports(name, path):
    bad = [(target, line) for target, line in imports(name, path)
           if target.split(".")[0] in FORBIDDEN_TOP_LEVEL]
    assert not bad, f"{name} imports {bad}"


@pytest.mark.parametrize("name,path", ALL, ids=[n for n, _ in ALL])
def test_layering(name, path):
    own = layer(name)
    violations = []
    for target, line in imports(name, path):
        other = layer(target)
        if other is not None and other > own:
            violations.append((target, line))
    assert not violations, f"{name} (layer {own}) imports higher layers: {violations}"


def test_excluded_modules_are_absent():
    for module in EXCLUDED_MODULES:
        assert importlib.util.find_spec(module) is None, module
    for name, path in ALL:
        for target, line in imports(name, path):
            assert not any(target == m or target.startswith(m + ".") for m in EXCLUDED_MODULES), (name, target, line)


def _module_file(dotted):
    parts = dotted.split(".")[1:]
    base = PACKAGE.joinpath(*parts) if parts else PACKAGE
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def test_worker_module_strings_resolve():
    """Every dotted ``caelab_mesher.*`` string names a module (optionally plus an attribute)."""
    pattern = re.compile(r"caelab_mesher(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
    missing = set()
    for name, path in ALL:
        for match in pattern.findall(path.read_text(encoding="utf8")):
            head, _, tail = match.rpartition(".")
            if tail.startswith("__"):
                continue
            if not (_module_file(match) or (head.count(".") >= 1 and _module_file(head))):
                missing.add((name, match))
    assert not missing


def test_import_without_optional_sdks():
    import subprocess
    import sys

    code = ("import sys, importlib, pkgutil, caelab_mesher\n"
            "for m in ['caelab_mesher.errors','caelab_mesher.assets','caelab_mesher.cli',"
            "'caelab_mesher.reports','caelab_mesher.pipeline','caelab_mesher.application.pyramid_free',"
            "'caelab_mesher.application.mesh_candidates','caelab_mesher.reconstruction.cad_mesh_job']:\n"
            "    importlib.import_module(m)\n"
            "bad=[k for k in sys.modules if k.split('.')[0] in ('gmsh','netgen','OCP','PySide6','PyQt5','PyQt6')]\n"
            "assert not bad, bad\n")
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(PACKAGE.parent)
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
