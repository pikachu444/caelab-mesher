from __future__ import annotations

import json
import subprocess
import sys

import pytest

from caelab_mesher.adapters.msh_worker import MshFormatError, read_msh

TETRA = """$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
2
2 1 "skin"
3 2 "CAD solid"
$EndPhysicalNames
$Entities
0 0 1 1
1 0 0 0 1 1 1 1 1 0
1 0 0 0 1 1 1 1 2 1 1
$EndEntities
$Nodes
2 4 1 4
2 1 0 3
1
2
3
0 0 0
1 0 0
0 1 0
3 1 0 1
4
0 0 1
$EndNodes
$Elements
2 2 1 2
2 1 2 1
1 1 3 2
3 1 4 1
2 1 2 3 4
$EndElements
"""


def write(tmp_path, text, name="m.msh"):
    path = tmp_path / name
    path.write_text(text, encoding="utf8")
    return path


def test_read_complete_msh(tmp_path):
    data = read_msh(write(tmp_path, TETRA))
    assert data["format_version"] == "4.1"
    assert data["physical_groups"] == [{"dimension": 2, "tag": 1, "name": "skin"},
                                       {"dimension": 3, "tag": 2, "name": "CAD solid"}]
    assert data["nodes"]["ids"] == [1, 2, 3, 4]
    assert data["nodes"]["coordinates"][3] == [0.0, 0.0, 1.0]
    assert data["node_entities"]["4"] == [3, 1]
    solid = next(e for e in data["entities"] if e["dimension"] == 3)
    assert solid["boundary_tags"] == [1] and solid["physical_tags"] == [2]
    tet = data["blocks"][1]
    assert (tet["element_type"], tet["element_name"], tet["order"], tet["physical_tags"]) == (4, "Tetrahedron 4", 1, [2])
    assert tet["ids"] == [2] and tet["connectivity"] == [[1, 2, 3, 4]]


@pytest.mark.parametrize("mutation", [
    ("4.1 0 8", "2.2 0 8"),
    ("4.1 0 8", "4.1 1 8"),
    ("2 1 2 3 4\n", "2 1 2 3 9\n"),
    ("2 4 1 4", "2 5 1 5"),
    ("$EndElements\n", ""),
])
def test_rejects_inconsistent_files(tmp_path, mutation):
    with pytest.raises(MshFormatError):
        read_msh(write(tmp_path, TETRA.replace(*mutation, 1)))


def test_worker_cli(tmp_path):
    path = write(tmp_path, TETRA)
    out = subprocess.run([sys.executable, "-m", "caelab_mesher.adapters.msh_worker", str(path)],
                         capture_output=True, text=True, check=True)
    result = json.loads(out.stdout)
    assert result["ok"] and result["mesh"]["blocks"][1]["connectivity"] == [[1, 2, 3, 4]]
    bad = write(tmp_path, "garbage", "bad.msh")
    out = subprocess.run([sys.executable, "-m", "caelab_mesher.adapters.msh_worker", str(bad)],
                         capture_output=True, text=True)
    assert out.returncode == 1 and json.loads(out.stdout)["ok"] is False


def test_round_trip_with_gmsh(tmp_path, gmsh_sdk):
    gmsh = gmsh_sdk
    path = tmp_path / "box.msh"
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5)
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [1], name="CAD solid")
        gmsh.model.mesh.generate(3)
        gmsh.write(str(path))
        tags, _, _ = gmsh.model.mesh.getNodes()
        types, element_tags, _ = gmsh.model.mesh.getElements(3)
    finally:
        gmsh.finalize()
    data = read_msh(path)
    assert sorted(data["nodes"]["ids"]) == sorted(map(int, tags))
    tets = [b for b in data["blocks"] if b["element_type"] == 4]
    assert sum(len(b["ids"]) for b in tets) == len(element_tags[0])


TETRA_V2 = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
2
2 1 "skin"
3 2 "CAD solid"
$EndPhysicalNames
$Nodes
4
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
$EndNodes
$Elements
2
1 2 2 1 10 1 3 2
2 4 2 2 20 1 2 3 4
$EndElements
"""


def test_read_msh_v22_ascii_with_physical_groups(tmp_path):
    data = read_msh(write(tmp_path, TETRA_V2, "m22.msh"))
    assert data["format_version"] == "2.2"
    assert data["physical_groups"] == [
        {"dimension": 2, "tag": 1, "name": "skin"},
        {"dimension": 3, "tag": 2, "name": "CAD solid"},
    ]
    assert data["entities"] == []
    assert data["nodes"]["ids"] == [1, 2, 3, 4]
    assert data["nodes"]["coordinates"][3] == [0.0, 0.0, 1.0]
    tri, tet = data["blocks"]
    assert (tri["dimension"], tri["entity_tag"], tri["element_type"], tri["physical_tags"]) == (2, 10, 2, [1])
    assert (tet["dimension"], tet["entity_tag"], tet["element_type"], tet["physical_tags"]) == (3, 20, 4, [2])
    assert tet["connectivity"] == [[1, 2, 3, 4]]


@pytest.mark.parametrize("mutation", [
    ("2.2 0 8", "2.2 1 8"),
    ("2 4 2 2 20 1 2 3 4\n", "2 4 2 2 20 1 2 3 9\n"),
    ("4\n1 0 0 0", "5\n1 0 0 0"),
])
def test_rejects_invalid_msh_v22_files(tmp_path, mutation):
    with pytest.raises(MshFormatError):
        read_msh(write(tmp_path, TETRA_V2.replace(*mutation, 1), "bad22.msh"))


def test_round_trip_msh_v22_with_gmsh(tmp_path, gmsh_sdk):
    gmsh = gmsh_sdk
    path = tmp_path / "box22.msh"
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5)
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [1], name="CAD solid")
        gmsh.model.mesh.generate(3)
        gmsh.write(str(path))
        tags, _, _ = gmsh.model.mesh.getNodes()
        types, element_tags, _ = gmsh.model.mesh.getElements(3)
    finally:
        gmsh.finalize()
    data = read_msh(path)
    assert data["format_version"] == "2.2"
    assert sorted(data["nodes"]["ids"]) == sorted(map(int, tags))
    tets = [b for b in data["blocks"] if b["element_type"] == 4]
    assert sum(len(b["ids"]) for b in tets) == len(element_tags[0])
