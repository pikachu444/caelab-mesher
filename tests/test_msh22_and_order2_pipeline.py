"""Serialized Stage 5/6 contracts. CAD tests run the isolated generator."""
import json
from pathlib import Path

import numpy as np
import pytest

from caelab_mesher import cli, reports
from caelab_mesher.adapters.msh_worker import ELEMENT_TYPES, MshFormatError, read_msh
from caelab_mesher.adapters.msh_writer import read_msh_package, write_msh22
from caelab_mesher.adapters.tet10_geometry import native_tet10_nodes
from caelab_mesher.errors import MesherError
from caelab_mesher.pipeline import MeshRequest, Sizing, mesh
from caelab_mesher.reconstruction.high_order_quality import EDGES, element_quality
from conftest import write_box_step


def test_msh41_to_msh22_retains_ownership_and_block_partitions(tmp_path):
    original = tmp_path/"source.msh"
    original.write_text("""$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
2
2 9 "outer wall"
2 7 "set B"
$EndPhysicalNames
$Entities
1 1 1 0
5 1 0 0 0
6 0 0 0 1 1 0 0 2 5 -5
8 0 0 0 1 1 0 2 9 7 1 -6
$EndEntities
$Nodes
3 6 3 42
0 5 0 1
3
1 0 0
1 6 0 2
12 5
0 1 0
0 0 0
2 8 0 3
42 14 30
0.5000000000000001 0.5 0
0 .5 0
.5 0 0
$EndNodes
$Elements
4 3 2 800
1 6 8 1
2 3 12 42
2 8 9 1
800 3 12 5 42 14 30
2 8 9 0
2 8 9 1
99 12 5 3 14 30 42
$EndElements
""", encoding="ascii")
    data = read_msh_package(original)
    assert data == read_msh(original)
    path = tmp_path/"mesh.msh"
    meta = write_msh22(path, data)
    assert meta.name == "mesh.msh22.meta.json"
    assert json.loads(meta.read_bytes())["schema"] == "caelab-msh22-sidecar-v1"
    assert read_msh(path)["blocks"][1]["physical_tags"] == [9]
    assert read_msh_package(path) == {**data, "format_version": "2.2"}
    saved = meta.read_bytes()
    bad = json.loads(saved)
    bad["blocks"][-1]["ids"] = [800]
    meta.write_text(json.dumps(bad))
    with pytest.raises(MshFormatError):
        read_msh_package(path)
    meta.write_bytes(saved)
    path.write_bytes(path.read_bytes()+b"\n")
    with pytest.raises(MshFormatError, match="Mismatched"):
        read_msh_package(path)
    with path.open("a") as stream:
        stream.write("$Entities\n0 0 0 0\n$EndEntities\n")
    with pytest.raises(MshFormatError, match="only supported in MSH 4.1"):
        read_msh(path)


def test_all_ascii_element_widths(tmp_path):
    path = tmp_path/"types.msh"
    ids = list(range(1, 28))
    data = {"nodes": {"ids": ids, "coordinates": [[i, 0., 0.] for i in ids]},
            "entities": [], "physical_groups": [], "node_entities": {str(i): [3, 7] for i in ids},
            "blocks": [{"element_type": kind, "element_name": name, "order": order, "dimension": dim,
                        "entity_tag": 7, "physical_tags": [], "ids": [kind], "connectivity": [ids[:width]]}
                       for kind, (name, dim, order, width) in ELEMENT_TYPES.items()]}
    meta = write_msh22(path, data)
    assert read_msh_package(path) == {**data, "format_version": "2.2"}
    meta.unlink()
    with pytest.raises(MshFormatError, match="companion"):
        read_msh_package(path)


def _inspect(path, summary):
    data = read_msh_package(path)
    xyz = dict(zip(data["nodes"]["ids"], data["nodes"]["coordinates"]))
    shared, corners = {}, set()
    count = 0
    for block in data["blocks"]:
        d = block["dimension"]
        if not d:
            continue
        assert block["element_type"] == (0, 8, 9, 11)[d]
        family = ("", "line3", "tri6", "tet10")[d]
        for row in block["connectivity"]:
            corners.update(row[:d+1])
            for (a, b), mid in zip(EDGES[family], row[d+1:], strict=True):
                edge = tuple(sorted([row[a], row[b]]))
                assert shared.setdefault(edge, mid) == mid
        if d >= 2:
            p = np.array([[xyz[i] for i in row] for row in block["connectivity"]])
            n = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]) if d == 2 else None
            assert element_quality(family, p, normal=n).certified_positive.all()
            count += len(p)
    mids = set(shared.values())
    assert not mids & corners and mids | corners == set(xyz)
    assert len(mids) == len(shared) == summary["high_order"]["shared_edges"]
    assert summary["high_order"]["certified_cells"] == count
    return data, shared


@pytest.mark.gmsh
def test_quadratic_cli_and_c3d10_package(tmp_path, gmsh_sdk, capsys):
    source = write_box_step(gmsh_sdk, tmp_path/"domain.step")
    out = tmp_path/"run"
    assert cli.main(["mesh", str(source), "-o", str(out), "--order", "2", "--h-max-rel", ".16",
                     "--msh-version", "2.2", "--calculix", "--criteria-profile", "general_linear"]) == 0
    result = json.loads(capsys.readouterr().out)
    sidecar = Path(result["sidecar_path"])
    assert sidecar == out/"mesh.msh22.meta.json"
    summary = result["summary"]
    data, _ = _inspect(result["mesh_path"], summary)
    assert data["format_version"] == "2.2"
    assert summary["counts"] == summary["calculix"]["counts"]
    assert summary["high_order"]["certified_cells"] == summary["calculix"]["high_order"]["certified_cells"]
    inp = Path(result["calculix_path"]).read_text().splitlines()
    rows = inp[inp.index("*ELEMENT, TYPE=C3D10")+1:]
    assert [tuple(map(int, line.split(","))) for line in rows] == [
        (tag, *native_tet10_nodes(row)) for b in data["blocks"] if b["dimension"] == 3
        for tag, row in zip(b["ids"], b["connectivity"])]
    assert reports.reopen_report(out, verify_assets=True).accepted
    sidecar.write_bytes(sidecar.read_bytes()+b" ")
    with pytest.raises(MesherError):
        reports.reopen_report(out, verify_assets=True)


@pytest.mark.gmsh
@pytest.mark.parametrize("shape", ["disk", "sphere", "cone"])
def test_trim_and_pole_projection(tmp_path, gmsh_sdk, shape):
    gmsh = gmsh_sdk
    source = tmp_path/"domain.brep"
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("curved")
        occ = gmsh.model.occ
        if shape == "disk":
            occ.addDisk(0, 0, 0, 2, 2)
        elif shape == "sphere":
            occ.addSphere(0, 0, 0, 2)
        else:
            occ.addCone(0, 0, 0, 0, 0, 4, 2, 0)
        occ.synchronize()
        gmsh.write(str(source))
    finally:
        gmsh.finalize()
    sheet = shape == "disk"
    result = mesh(MeshRequest(source, tmp_path/"out", dimension=2 if sheet else 3, order=2,
                              strategy="tri" if sheet else "tet", sizing=Sizing(.12),
                              seed=17, declared_unit="mm"))
    assert result.sidecar_path is None
    data, shared = _inspect(result.mesh_path, result.summary)
    assert set(result.summary["counts"]) == ({"tri6"} if sheet else {"tri6", "tet10"})
    xyz = dict(zip(data["nodes"]["ids"], map(np.array, data["nodes"]["coordinates"])))
    curved = []
    for (a, b), mid in shared.items():
        d, _ = data["node_entities"][str(mid)]
        offset = np.linalg.norm(xyz[mid]-(xyz[a]+xyz[b])/2)/result.summary["h"]
        if d == 3:
            assert offset < 1e-12
        if offset > 1e-6 and (not sheet or d == 1):
            curved.append(mid)
            point = xyz[mid]
            if shape == "cone":
                assert np.linalg.norm(point[:2]) == pytest.approx(2-point[2]/2, abs=1e-7)
            else:
                assert np.linalg.norm(point) == pytest.approx(2., abs=1e-7)
    assert curved
    if not sheet:
        assert json.loads(result.report_path.read_bytes())["support"]["collapsed"]
    if shape == "cone":
        audit = result.summary["high_order"]
        assert audit["backtracking_steps"] > 0 and audit["redistributed_nodes"] > 0
        assert audit["max_carrier_residual_over_h"] <= 1e-7


@pytest.mark.gmsh
def test_forced_invalid_projection_backtracks_on_live_shared_mesh(tmp_path, gmsh_sdk, monkeypatch):
    from caelab_mesher.adapters import quadratic_elevation as elevation
    from caelab_mesher.adapters.gmsh_linear import generate_linear

    gmsh = gmsh_sdk
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("solid")
        gmsh.model.occ.addBox(0, 0, 0, 4, 3, 5)
        gmsh.model.occ.synchronize()
        original = elevation._face_targets
        injected = []

        def perturb(model, tag, chords, *, incident=None):
            target = original(model, tag, chords, incident=incident)
            if not injected:
                target[0] = target[-1]
                injected.append(True)
            return target

        monkeypatch.setattr(elevation, "_face_targets", perturb)
        request = {"dimension": 3, "sizing": vars(Sizing(.16)), "order": 2, "seed": 17,
                   "output_dir": str(tmp_path)}
        raw = generate_linear(gmsh, request, {})
    finally:
        gmsh.finalize()
    evidence = raw["elevation"]
    assert injected and evidence["steps"] > 0
    assert evidence["redistributed"] or min(evidence["factors"].values()) < 1
    data = read_msh(tmp_path/"mesh.msh")
    xyz = dict(zip(data["nodes"]["ids"], data["nodes"]["coordinates"]))
    for block in data["blocks"]:
        if block["dimension"] == 3:
            assert block["element_type"] == 11
            p = [[xyz[i] for i in row] for row in block["connectivity"]]
            assert element_quality("tet10", p).certified_positive.all()


def test_invalid_affine_limit_is_not_published():
    from caelab_mesher.adapters.quadratic_elevation import _backtrack
    from caelab_mesher.reconstruction.high_order_quality import reference_nodes

    xyz = reference_nodes("tet10") * [-1, 1, 1]
    rows = np.arange(10).reshape(1, -1)
    with pytest.raises(ValueError, match="straight midpoints"):
        _backtrack(xyz, 4, xyz[4:].copy(), xyz[4:].copy(), [("tet10", rows, None)], 1.)


@pytest.mark.gmsh
def test_linear_22_and_unsupported_profiles(tmp_path, gmsh_sdk):
    source = write_box_step(gmsh_sdk, tmp_path/"input.step")
    result = mesh(MeshRequest(source, tmp_path/"linear", sizing=Sizing(.16), msh_version="2.2"))
    assert result.sidecar_path.exists() and result.summary["counts"]["tet4"] > 0
    assert read_msh_package(result.mesh_path)["format_version"] == "2.2"
    for profile in (dict(order=3), dict(interfaces="independent"), dict(msh_version="4.0"),
                    dict(strategy="quad-dominant"), dict(dimension=2, strategy="tri", calculix=True)):
        with pytest.raises(MesherError) as exc:
            mesh(MeshRequest(source, tmp_path/"rejected", **profile))
        assert exc.value.code == "unsupported_profile"
