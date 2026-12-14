"""End-to-end pyramid-free meshing with the public Gmsh SDK."""
from __future__ import annotations

import re

import numpy as np
import pytest

from conftest import write_box_step

pytestmark = pytest.mark.gmsh


@pytest.fixture(scope="module")
def candidate(tmp_path_factory):
    pytest.importorskip("gmsh")
    import gmsh

    from caelab_mesher.application.pyramid_free import generate_pyramid_free_candidate

    work = tmp_path_factory.mktemp("pyramid-free")
    step = write_box_step(gmsh, work / "box.step")
    return generate_pyramid_free_candidate(step, work / "out", size_mm=4.0, generator="gmsh", timeout=600)


def test_generate_and_reopen(candidate):
    from caelab_mesher import reports
    from caelab_mesher.application.pyramid_free import load_pyramid_free_candidate

    folder = candidate.folder
    reopened = load_pyramid_free_candidate(folder)
    assert reopened.admissible and reopened.element_count > 0
    assert reopened.report["seed"] == "Gmsh Delaunay"
    assert reopened.report["method"] == reports.PYRAMID_FREE_METHOD
    summary = reports.reopen_report(folder, verify_assets=True).summary()
    assert summary["kind"] == "pyramid_free_report" and len(summary["verified_assets"]) == 3


def test_calculix_export(candidate, tmp_path):
    from caelab_mesher.application.pyramid_free import write_calculix_include

    path = write_calculix_include(candidate, tmp_path / "mesh.inp")
    text = path.read_text()
    assert text.count("*NODE") == 1
    types = set(re.findall(r"\*ELEMENT,\s*TYPE=(\w+)", text, flags=re.I))
    assert types and types <= {"C3D8", "C3D6", "C3D4"}
    assert "C3D5" not in text  # pyramid-free


def test_surface_from_gmsh(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    from caelab_mesher.adapters.surface_tet import load_closed_surface

    path = tmp_path / "skin.msh"
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("s")
        gmsh.model.occ.addSphere(0, 0, 0, 5)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 1.5)
        gmsh.model.mesh.generate(2)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.SaveAll", 1)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    surface = load_closed_surface(path, length_unit="mm")
    assert surface.signed_volume == pytest.approx(4 / 3 * np.pi * 125, rel=0.05)
