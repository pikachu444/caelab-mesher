from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import caelab_mesher
from caelab_mesher.reconstruction.cad_meshing import CadMesh, _audit
from caelab_mesher.reconstruction.cad_thickness import map_constant_thickness, validate_field


def test_cli_version():
    out = subprocess.run([sys.executable, "-m", "caelab_mesher", "--version"], capture_output=True,
                         text=True, check=True).stdout
    assert out.splitlines()[0] == f"caelab-mesher {caelab_mesher.__version__}"
    assert "native kernels" in out


def test_build_tool_version():
    from pathlib import Path

    tool = Path(__file__).resolve().parents[1] / "tools" / "build_native.py"
    out = subprocess.run([sys.executable, str(tool), "--version"], capture_output=True, text=True, check=True)
    assert caelab_mesher.__version__ in out.stdout


FIELD = {"schema": 1, "state": "current", "geometry_sha256": "a" * 64, "coordinate_space": "cad",
         "length_unit": "mm", "faces": [{"face_id": 0, "value_kind": "constant", "thickness": 2.0,
                                         "value_method": "measured"}]}


def test_thickness_mapping():
    assert validate_field(FIELD, source_sha256="a" * 64, length_unit="mm") is FIELD
    with pytest.raises(ValueError):
        validate_field(FIELD, source_sha256="b" * 64, length_unit="mm")
    with pytest.raises(ValueError):
        validate_field(dict(FIELD, faces=[{"face_id": 0, "value_kind": "constant", "thickness": -1}]),
                       source_sha256="a" * 64, length_unit="mm")
    values, report = map_constant_thickness(FIELD, [0, 0, 1], [0])
    assert np.isnan(values["triangle"][2]) and values["quad"].tolist() == [2.0]
    assert report == {"method": "exact_constant_faces", "mapped_face_ids": [0], "unmapped_face_ids": [1],
                      "adoptable": False}


def unit_cube_mesh(**report):
    points = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], float)
    triangles = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)])
    base = {"dimension": 3, "face_count": 4, "solid_count": 1}
    base.update(report)
    return CadMesh(points, triangles, np.arange(4), np.array([(0, 1, 2, 3)]), np.array([0]),
                   np.empty((0, 2), np.int64), base)


def test_cad_mesh_audit():
    mesh = _audit(unit_cube_mesh())
    assert mesh.report["mesh_volume"] == pytest.approx(1 / 6)
    assert mesh.report["mesh_area"] == pytest.approx(1.5 + np.sqrt(3) / 2)
    assert set(mesh.blocks()) == {"tetra"}
    with pytest.raises(RuntimeError, match="selected CAD face"):
        _audit(unit_cube_mesh(selected_face_ids=[0, 1, 2]))
    bad = unit_cube_mesh()
    inverted = CadMesh(bad.points, bad.triangles, bad.face_ids, np.array([(0, 2, 1, 3)]), bad.body_ids,
                       bad.boundary_edges, bad.report)
    with pytest.raises(RuntimeError, match="positive volume"):
        _audit(inverted)
    surface = unit_cube_mesh(dimension=2)
    with pytest.raises(RuntimeError, match="cannot contain tetrahedra"):
        _audit(surface)


def test_worker_rejects_unsupported_requests(tmp_path, monkeypatch):
    from caelab_mesher.reconstruction import cad_meshing

    pytest.importorskip("netgen")
    (tmp_path / "request.json").write_text(json.dumps({"wall_layers": [1]}))
    with pytest.raises(ValueError, match="Boundary layers"):
        cad_meshing._worker(tmp_path)
