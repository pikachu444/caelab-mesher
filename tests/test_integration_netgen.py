"""CAD surface and volume meshing through an isolated Netgen worker."""
from __future__ import annotations

import subprocess

import pytest

pytestmark = pytest.mark.netgen

MODES = [(2, "tri-only"), (2, "quad-dom"), (2, "quad-only"), (3, "tri-only")]


@pytest.fixture(scope="module")
def box_step(tmp_path_factory, request):
    python = request.getfixturevalue("netgen_python")
    path = tmp_path_factory.mktemp("netgen") / "box.step"
    subprocess.run([python, "-c", "import sys\nfrom netgen.occ import Box, Pnt\n"
                    "Box(Pnt(0, 0, 0), Pnt(20, 10, 6)).WriteStep(sys.argv[1])", str(path)], check=True)
    return path


@pytest.fixture
def netgen_env(netgen_python, monkeypatch):
    monkeypatch.setenv("CAELAB_NETGEN_PYTHON", netgen_python)
    monkeypatch.setenv("CAELAB_MESHER_GEOMETRY_CONFIG", "/nonexistent/caelab-mesher-runtimes.json")


@pytest.mark.parametrize("dimension,mode", MODES)
def test_box(box_step, netgen_env, dimension, mode, tmp_path):
    from caelab_mesher.reconstruction.cad_meshing import mesh_cad

    mesh = mesh_cad(box_step, size=3.0, dimension=dimension, surface_mode=mode, timeout=300,
                    output=tmp_path / "out")
    report = mesh.report
    assert report["face_count"] == 6 and report["solid_count"] == 1
    assert report["mesh_area"] == pytest.approx(2 * (200 + 120 + 60), rel=1e-9)
    if dimension == 3:
        assert report["mesh_volume"] == pytest.approx(1200, rel=1e-9) and len(mesh.tetrahedra)
    else:
        assert not len(mesh.tetrahedra)
    if mode != "tri-only":
        assert len(mesh.quads) > len(mesh.triangles)
        assert all("not available" in r for r in report["structured_reasons"].values())


def test_rejects_unsupported_options(box_step, netgen_env):
    from caelab_mesher.reconstruction.cad_meshing import mesh_cad

    with pytest.raises(Exception, match="Boundary layers"):
        mesh_cad(box_step, size=3.0, dimension=3, wall_layers=2, timeout=120)
