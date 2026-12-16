"""Public contract checks. Only CAD integration needs the optional SDK at test time."""
from dataclasses import FrozenInstanceError, replace
import json
import subprocess
import sys
from threading import Event

import numpy as np
import pytest

from conftest import write_box_step
from caelab_mesher import cli, pipeline, reports
from caelab_mesher.adapters.gmsh_backend import GmshBackend, DependencyError
from caelab_mesher.assets import sha256_file
from caelab_mesher.errors import MesherError
from caelab_mesher.pipeline import CancelledError, MeshRequest, Sizing, mesh


@pytest.fixture
def request_data(tmp_path):
    source = tmp_path / "domain.step"
    source.write_bytes(b"not CAD")
    return MeshRequest(source, tmp_path / "published")


@pytest.mark.parametrize("changes", [
    {"dimension": True}, {"dimension": 1}, {"dimension": 2}, {"dimension": 2, "strategy": "tet"},
    {"dimension": 2, "strategy": "hex-dominant"}, {"strategy": "tri"}, {"strategy": "quad-dominant"},
    {"strategy": "other"}, {"interfaces": "independent"}, {"interfaces": "unknown"},
    {"strategy": "hybrid"}, {"allow_pyramids": 1}, {"strategy": "tri", "dimension": 2, "allow_pyramids": True},
    {"order": False}, {"order": 3}, {"msh_version": "4.0"},
    {"dimension": 2, "strategy": "tri", "calculix": True}, {"calculix": 1}, {"seed": -1},
    {"budget": 0}, {"declared_unit": "m"}, {"declared_unit": "ft"}, {"sizing": Sizing(h_min_rel=.1)},
    *({"sizing": replace(Sizing(), **{key: x})} for key in vars(Sizing())
      for x in (True, 0, -1., float("inf"), float("nan"))),
])
def test_invalid_before_worker(request_data, monkeypatch, changes):
    monkeypatch.setattr(GmshBackend, "generate_linear", lambda *a, **kw: pytest.fail("Worker started"))
    with pytest.raises(MesherError) as error:
        mesh(replace(request_data, **changes))
    assert error.value.code in ("invalid_request", "unsupported_profile", "cad_coordinate_unit")
    assert not request_data.output.exists()


def test_units_fresh_output_and_immutability(request_data):
    with pytest.raises(FrozenInstanceError):
        request_data.strategy = "tet"
    source = request_data.source.rename(request_data.source.with_suffix(".brep"))
    with pytest.raises(MesherError, match="explicit"):
        mesh(replace(request_data, source=source))
    request_data.output.mkdir()
    with pytest.raises(MesherError, match="fresh"):
        mesh(replace(request_data, source=source, declared_unit="cm"))


def test_cancel_and_backend_failure(request_data, monkeypatch, capsys):
    event = Event()
    event.set()
    with pytest.raises(CancelledError):
        mesh(request_data, cancel=event)
    with pytest.raises(CancelledError):
        mesh(request_data, cancel=lambda: True)
    assert not request_data.output.exists()

    def fail(*args, **kwargs):
        raise DependencyError("dependency_error", "SDK not installed")

    monkeypatch.setattr(GmshBackend, "generate_linear", fail)
    args = ["mesh", str(request_data.source), "-o", str(request_data.output)]
    assert cli.main(args) == 4
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "dependency_error"

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "mesh", interrupt)
    assert cli.main(args) == 130
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "cancelled"
    assert not request_data.output.exists()


@pytest.mark.parametrize("arguments", [[], ["bad.step", "-o", "x", "--dimension", "x"],
                                       ["bad.step", "-o", "x", "--order", "3"]])
def test_invalid_cli_json(capsys, arguments):
    assert cli.main(["mesh", *arguments]) == 2
    captured = capsys.readouterr()
    expected = "unsupported_profile" if "--order" in arguments else "invalid_request"
    assert json.loads(captured.out)["error"]["code"] == expected


def _cli(*args):
    proc = subprocess.run([sys.executable, "-m", "caelab_mesher", *map(str, args)],
                          capture_output=True, text=True, timeout=120)
    return proc.returncode, json.loads(proc.stdout), proc.stderr


@pytest.mark.gmsh
def test_cli_geometry_failure(request_data):
    pytest.importorskip("gmsh")
    code, payload, _ = _cli("mesh", request_data.source, "-o", request_data.output)
    assert code == 3 and not payload["ok"] and not request_data.output.exists()


@pytest.mark.gmsh
def test_linear_round_trip_and_tamper(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    source = write_box_step(gmsh, tmp_path/"domain.step", (12., 7., 4.))
    r = MeshRequest(source, tmp_path/"first", sizing=Sizing(.16), calculix=True)
    events = []
    result = mesh(r, progress=lambda *event: events.append(event))
    assert [x[1] for x in events] == list(range(7))
    assert result.manifest_sha256 == sha256_file(result.report_path)
    assert result.calculix_path.read_text().startswith("*NODE\n")
    assert result.summary["calculix"]["counts"] == result.summary["counts"]
    with pytest.raises(TypeError):
        result.summary["counts"]["tet4"] = 0
    code, payload, stderr = _cli("mesh", source, "--output", tmp_path/"second",
                                "--h-max-rel", ".16", "--calculix")
    assert code == 0 and payload["ok"] and "verified" in stderr
    assert payload["manifest_sha256"] == result.manifest_sha256
    assert payload["summary"] == result.to_dict()["summary"]
    assert mesh(replace(r, output=tmp_path/"third")).manifest_sha256 == result.manifest_sha256
    code, reopened, _ = _cli("reopen", "--verify-assets", result.report_path)
    assert code == 0 and reopened["accepted"] and len(reopened["verified_assets"]) == 3
    for file in r.output.iterdir():
        data = file.read_bytes()
        file.write_bytes(data + b" ")
        with pytest.raises(MesherError):
            reports.reopen_report(r.output, verify_assets=True)
        file.write_bytes(data)
    data = result.report_path.read_bytes()
    result.report_path.write_text("{}")
    assert _cli("reopen", "--verify-assets", r.output)[0] == 1
    result.report_path.write_bytes(data)
    result.mesh_path.unlink()
    assert _cli("reopen", "--verify-assets", r.output)[0] == 1
    assert _cli("reopen", "--verify-assets", tmp_path/"second")[0] == 0


@pytest.mark.gmsh
def test_sheet_and_atomic_cancellation(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    source = write_box_step(gmsh, tmp_path/"surface.brep")
    r = MeshRequest(source, tmp_path/"surface", dimension=2, strategy="tri",
                    declared_unit="cm", sizing=Sizing(.2))
    event = Event()
    with pytest.raises(CancelledError):
        mesh(r, progress=lambda stage, *_: event.set() if stage == "verified" else None, cancel=event)
    assert not r.output.exists()
    with pytest.raises(MesherError, match="budget"):
        mesh(replace(r, budget=1))
    assert not r.output.exists()
    result = mesh(r)
    report = json.loads(result.report_path.read_text())
    assert "stage4" not in report["certification"]["optimization"]
    assert report["length_unit"] == "cm" and set(result.summary["counts"]) == {"tri3"}
    assert report["support"]["diameter"] == pytest.approx((20**2+10**2+6**2)**.5)


@pytest.mark.gmsh
@pytest.mark.parametrize("separation", [0., -.2])
def test_region_ownership(tmp_path, separation):
    gmsh = pytest.importorskip("gmsh")
    source = tmp_path / "regions.brep"
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("regions")
        for offset, width in ((0., 5.), (5.+separation, 3.)):
            gmsh.model.occ.addBox(offset, 0, 0, width, 6., 7.)
        gmsh.model.occ.synchronize()
        gmsh.write(str(source))
    finally:
        gmsh.finalize()
    r = MeshRequest(source, tmp_path/"out", declared_unit="m", sizing=Sizing(.16))
    if separation < 0:
        with pytest.raises(MesherError) as error:
            mesh(r)
        assert error.value.code == "topology_mapping" and not r.output.exists()
    else:
        topology = mesh(r).summary["topology"]
        assert topology["regions"] == 2 and topology["interfaces"] == 1


def test_non_sdk_report_binding(tmp_path):
    for file in ("mesh.msh", "input.step"):
        (tmp_path/file).write_bytes(file.encode())
    assets = {p.name: sha256_file(p) for p in tmp_path.iterdir()}
    report = {"stage": "complete", "accepted": True, "options": {"calculix": False},
              "summary": {}, "source_cad": "input.step", "source_sha256": assets["input.step"],
              "assets": assets, "length_unit": "mm"}
    reports.write_linear_report(tmp_path, report)
    assert reports.reopen_report(tmp_path, verify_assets=True).accepted
    (tmp_path/"manifest.sha256").unlink()
    with pytest.raises(MesherError):
        reports.reopen_report(tmp_path, verify_assets=True)


@pytest.mark.gmsh
@pytest.mark.parametrize("curved", [False, True])
def test_trimmed_sheet_profile(tmp_path, curved):
    gmsh = pytest.importorskip("gmsh")
    source = tmp_path / "sheet.brep"
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("sheet")
        occ = gmsh.model.occ
        outside = occ.addRectangle(0, 0, 0, 8., 6.)
        inside = occ.addDisk(4, 3, 0, 1., 1.) if curved else occ.addRectangle(3, 2, 0, 2., 2.)
        occ.cut([(2, outside)], [(2, inside)])
        occ.synchronize()
        gmsh.write(str(source))
    finally:
        gmsh.finalize()
    r = MeshRequest(source, tmp_path/"out", dimension=2, strategy="tri", declared_unit="mm",
                    sizing=Sizing(.12))
    result = mesh(r)
    summary = result.summary
    assert tuple(summary["topology"]["euler"]["surfaces"].values()) == (0,)
    assert summary["max_carrier_residual_over_h"] <= 1e-7
    if curved:
        assert 0 < summary["max_sampled_deviation_over_h"] <= r.sizing.deviation_over_h
        report = json.loads(result.report_path.read_text())
        assert any(a == b for a, b in report["support"]["edges"].values())


@pytest.mark.gmsh
@pytest.mark.parametrize("shape", ["extrusion", "cone", "fillet", "sphere"])
def test_curved_solids(tmp_path, shape):
    gmsh = pytest.importorskip("gmsh")
    source = tmp_path / ("solid.step" if shape == "fillet" else "solid.brep")
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("solid")
        occ = gmsh.model.occ
        if shape == "extrusion":
            outer = occ.addRectangle(0, 0, 0, 8, 6)
            hole = occ.addDisk(4, 3, 0, 1, 1)
            cut, _ = occ.cut([(2, outer)], [(2, hole)])
            occ.extrude(cut, 0, 0, 2)
        elif shape == "cone":
            occ.addCone(0, 0, 0, 0, 0, 4, 2, 0)
        elif shape == "sphere":
            occ.addSphere(0, 0, 0, 2)
        else:
            solid = occ.addBox(0, 0, 0, 5, 4, 3)
            occ.synchronize()
            occ.fillet([solid], [gmsh.model.getEntities(1)[0][1]], [.55])
        occ.synchronize()
        gmsh.write(str(source))
    finally:
        gmsh.finalize()
    r = MeshRequest(source, tmp_path/"out", declared_unit="mm", sizing=Sizing(.12),
                    seed=17, calculix=shape == "extrusion")
    result = mesh(r)
    report = json.loads(result.report_path.read_text())
    summary = result.summary
    assert summary["counts"]["tet4"] > 0
    stage = report["certification"]["optimization"]["stage4"]
    q, = summary["quality"]["tet4"].values()
    assert stage["tetrahedra_after"] == q["count"]
    assert 0 < stage["work_units"] <= 192
    assert stage["smoothed_nodes"] > 0
    for metric in ("sj", "sicn"):
        assert stage[f"raw_{metric}_min_after"] == pytest.approx(q[metric]["minimum"], abs=1e-9)
        assert stage[f"raw_{metric}_median_after"] == pytest.approx(q[metric]["quantiles"][2], abs=1e-9)
    assert stage["raw_sj_min_after"] >= stage["raw_sj_min_before"]-1e-10
    assert stage["raw_sj_median_after"] > stage["raw_sj_median_before"]
    assert tuple(summary["topology"]["euler"]["regions"].values()) == (0 if shape == "extrusion" else 1,)
    assert summary["max_carrier_residual_over_h"] <= 1e-7
    assert 0 < summary["max_sampled_deviation_over_h"] <= r.sizing.deviation_over_h
    assert report["certification"]["orientation"] == "every_triangle_at_projected_centroid"
    assert report["certification"]["deviation_denominator"] == "entity_size_cap"
    assert report["support"]["min_cap_rel"] < r.sizing.h_max_rel
    if shape == "cone":
        assert report["support"]["collapsed"]
        assert report["support"]["radial_faces"]
    assert reports.reopen_report(result.report_path, verify_assets=True).accepted


@pytest.mark.gmsh
def test_periodic_fans_share_one_interface_mesh(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    source = tmp_path / "interface.brep"
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("interface")
        occ = gmsh.model.occ
        occ.addCone(0, 0, 0, 0, 0, 4, 2, 0)
        occ.addCone(0, 0, -4, 0, 0, 4, 0, 2)
        occ.synchronize()
        gmsh.write(str(source))
    finally:
        gmsh.finalize()
    result = mesh(MeshRequest(source, tmp_path/"out", declared_unit="mm", sizing=Sizing(.12), seed=17))
    report = json.loads(result.report_path.read_text())
    support = report["support"]
    assert result.summary["topology"]["interfaces"] == 1
    assert len(result.summary["quality"]["tet4"]) == 2
    stage = report["certification"]["optimization"]["stage4"]
    assert stage["tetrahedra_after"] == result.summary["counts"]["tet4"]
    assert stage["raw_sj_median_after"] > stage["raw_sj_median_before"]
    assert stage["smoothed_nodes"] > 0
    assert stage["raw_sj_min_after"] == pytest.approx(
        min(q["sj"]["minimum"] for q in result.summary["quality"]["tet4"].values()), abs=1e-9)
    assert len(support["collapsed"]) == 2
    assert len(support["radial_faces"]) == len(result.summary["quality"]["tri3"]) == 3
    assert len(support["planes"]) == 1
    shared = str(support["planes"][0])
    assert result.summary["quality"]["tri3"][shared]["relative_measure_error"] < .005


@pytest.mark.gmsh
def test_acute_cad_corner(tmp_path):
    import math
    gmsh = pytest.importorskip("gmsh")
    source = tmp_path / "sector.brep"
    angle = math.radians(1.2)
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("sector")
        occ = gmsh.model.occ
        ids = [occ.addPoint(*p) for p in [(0, 0, 0), (10, 0, 0),
                                          (10*math.cos(angle), 10*math.sin(angle), 0)]]
        loop = occ.addCurveLoop([occ.addLine(ids[i-1], ids[i]) for i in range(3)])
        occ.addPlaneSurface([loop])
        occ.synchronize()
        gmsh.write(str(source))
    finally:
        gmsh.finalize()
    r = MeshRequest(source, tmp_path/"out", dimension=2, strategy="tri",
                    declared_unit="mm", sizing=Sizing(.12))
    result = mesh(r)
    report = json.loads(result.report_path.read_text())
    assert result.summary["counts"]["tri3"] > 1
    record, = report["certification"]["cad_angle_limits"]
    assert record["passed"] and record["limited"] and record["metric"] == "sj"
    assert 0 < record["raw"] <= record["ceiling"] < .025
    assert record["angle_rad"] == pytest.approx(angle)
    assert .8 <= record["attainment"] <= 1
    assert record["method"] == "forced_straight_rays"


@pytest.mark.gmsh
def test_acute_cad_dihedral(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    source = tmp_path / "sector.brep"
    angle = np.deg2rad(1.2)
    # Offset the two other vertices along the edge so no planar face
    # angle can explain the low SJ. Only the dihedral proof applies.
    xyz = [(0, 0, -.25), (0, 0, .25), (1, 0, -.09), (np.cos(angle), np.sin(angle), .09)]
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("sector")
        occ = gmsh.model.occ
        ids = [occ.addPoint(*p) for p in xyz]
        edges, faces = {}, []
        for loop in ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)):
            wire = []
            for i, j in zip(loop, loop[1:]+loop[:1]):
                if (j, i) in edges:
                    wire.append(-edges[j, i])
                else:
                    edges[i, j] = occ.addLine(ids[i], ids[j])
                    wire.append(edges[i, j])
            faces.append(occ.addPlaneSurface([occ.addCurveLoop(wire)]))
        occ.addVolume([occ.addSurfaceLoop(faces)])
        occ.synchronize()
        gmsh.write(str(source))
    finally:
        gmsh.finalize()
    result = mesh(MeshRequest(source, tmp_path/"out", declared_unit="mm", sizing=Sizing(1.1), seed=17))
    records = result.summary["cad_angle_limits"]
    assert len(records) == 2
    for record in records:
        assert record["method"] == "convex_planar_dihedral" and record["family"] == "tet4"
        assert record["angle_rad"] == pytest.approx(angle)
        assert 0 < record["raw"] < record["ceiling"] < .025
        assert record["passed"] and .8 <= record["attainment"] <= 1.


def test_dihedral_proof_is_local_and_preserves_sicn():
    from caelab_mesher.application.linear_verification import _admit, _limits
    from caelab_mesher.reconstruction.linear_quality import element_quality

    angle = np.deg2rad(1.2)
    cells = np.array([[0, 1, 2, 3]])
    vertices = np.array([[0., 0., -.25], [0., 0., .25], [1., 0., 0.],
                         [np.cos(angle), np.sin(angle), 0.]])
    wedge = {"edge": 7, "faces": [4, 5], "degrees": 1.2}
    support = {"sectors": [], "wedges": [wedge], "regions": {"1": [4, 5, 6, 8], "2": [-4, -5, 9]}}
    rows = {(1, 7): np.array([[0, 1]])}
    proofs = _limits(support, rows, 3, 1, cells, vertices, 1., {4, 5, 6, 8})
    assert not _limits(support, rows, 3, 2, cells, vertices, 1., {9})
    q = element_quality("tet4", vertices)
    assert 0 < q.sj[0] < .025 < q.sicn[0]
    records = []
    _admit(q, proofs, [23], "tet4", 1, records)
    assert {r["corner"] for r in records} == {0, 1}
    assert all(r["method"] == "convex_planar_dihedral" and r["attainment"] >= .8 for r in records)
    for inadequate in ({}, {(0, 0): proofs[0, 0]}):
        with pytest.raises(ValueError, match="Invalid tet4"):
            _admit(q, inadequate, [23], "tet4", 1, [])
    with pytest.raises(ValueError, match="Invalid tet4"):
        _admit(replace(q, sicn=np.array([.01])), proofs, [23], "tet4", 1, [])
    vertices[:2, 2] *= 3
    with pytest.raises(ValueError, match="Invalid tet4"):
        _admit(element_quality("tet4", vertices), proofs, [23], "tet4", 1, [])


def test_periodic_fan_link_and_unequal_rings():
    from collections import Counter
    from caelab_mesher.adapters.occ_fans import _strip

    inner = list(range(1, 8))
    outer = list(range(8, 21))
    rows = _strip([0], inner) + _strip(inner, outer)
    assert len({tuple(sorted(row)) for row in rows}) == len(rows)
    uses = Counter((i, j) for row in rows for i, j in zip(row, row[1:]+row[:1]))
    assert max(uses.values()) == 1
    assert {(i, j) for i, j in uses if (j, i) not in uses} == set(zip(outer, outer[1:]+outer[:1]))


def test_periodic_interpolant_retains_harmonics_on_coarse_rings():
    from caelab_mesher.adapters.occ_fans import _PeriodicTrace

    def points(n):
        t = np.arange(n)*2*np.pi/n
        return np.column_stack((np.cos(t), np.sin(t), .03*np.cos(4*t)))

    trace = _PeriodicTrace(points(8), 12)
    for n in (5, 8, 17):
        np.testing.assert_allclose(trace(n), points(n), atol=1e-12)


def test_orientation_checks_nonfirst_triangle_against_its_own_normal():
    from caelab_mesher.adapters.occ_carriers import oriented_triangles

    class OppositeCharts:
        def getClosestPoint(self, dim, tag, xyz):
            assert len(xyz) == 6
            return xyz, np.zeros(4)

        def getParametrization(self, dim, tag, xyz):
            return np.array([0., 0., np.pi, 0.])

        def isInside(self, dim, tag, uv, parametric):
            return len(uv)//2

        def getNormal(self, tag, uv):
            np.testing.assert_array_equal(uv, [0., 0., np.pi, 0.])
            return np.array([0., 0., 1., 0., 0., -1.])

    nodes = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.],
                      [0., 0., -1.], [1., 0., -1.], [0., 1., -1.]])
    rows = np.array([[0, 1, 2], [3, 5, 4]])
    np.testing.assert_array_equal(oriented_triangles(OppositeCharts(), 1, rows, nodes), rows)
    rows[1] = [3, 4, 5]
    with pytest.raises(ValueError, match="orientation"):
        oriented_triangles(OppositeCharts(), 1, rows, nodes)


@pytest.mark.parametrize("changes", [
    {"controls": False}, {"controls": {"edge_divisions": [{"edge_tags": [1], "divisions": True}]}},
    {"criteria": "missing"}, {"criteria": {"name": "empty", "thresholds": []}},
    {"criteria": {"name": "bad", "strict": 1, "thresholds": [{}]}},
])
def test_invalid_controls_and_criteria_before_worker(monkeypatch, request_data, changes):
    monkeypatch.setattr(GmshBackend, "generate_linear", lambda *a, **kw: pytest.fail("Worker started"))
    with pytest.raises(MesherError) as exc:
        mesh(replace(request_data, **changes))
    assert exc.value.code == "invalid_request"


@pytest.mark.parametrize("flag,content", [
    ("--controls-file", "{"), ("--criteria-file", "null"), ("--criteria-file", '"general_linear"'),
    ("--controls-file", '{"curvature":[{"chord_over_h":NaN}]}'),
    ("--criteria-file", '{"name":"bad","thresholds":[]}'), ("--controls-file", None),
])
def test_bad_cli_file(request_data, capsys, flag, content):
    path = request_data.source.with_suffix(".json")
    if content is not None:
        path.write_text(content, encoding="utf8")
    args = ["mesh", str(request_data.source), "-o", str(request_data.output)]
    for extra in ([flag, str(path)], ["--criteria-profile", "general_linear", "--criteria-file", str(path)]):
        assert cli.main(args+extra) == 2
        assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_request"
    assert not request_data.output.exists()


@pytest.mark.gmsh
@pytest.mark.parametrize("name", ["general_linear", "radioss_explicit", "calculix_structural"])
def test_criteria_preset_cli_api_parity(gmsh_sdk, tmp_path, name):
    from caelab_mesher.reconstruction.quality_criteria import criteria_preset

    source = write_box_step(gmsh_sdk, tmp_path/"source.brep")
    controls = {"edge_divisions": [{"edge_tags": [1], "divisions": 4}]}
    path = tmp_path/"controls.json"
    path.write_text(json.dumps(controls))
    request = MeshRequest(source, tmp_path/"api", sizing=Sizing(.15), declared_unit="mm",
                          controls=controls, criteria=name, calculix=True)
    result = mesh(request)
    code, data, _ = _cli("mesh", source, "-o", tmp_path/"cli", "--unit", "mm", "--h-max-rel", ".15",
                         "--controls-file", path, "--criteria-profile", name, "--calculix")
    assert code == 0, data
    assert result.manifest_sha256 == data["manifest_sha256"]
    report = json.loads(result.report_path.read_text())
    assert report["options"]["criteria"] == criteria_preset(name).to_dict()
    assert reports.reopen_report(result.report_path, verify_assets=True).accepted
    for summary in (result.summary, result.summary["calculix"]):
        evaluation = summary["criteria_evaluation"]
        assert evaluation["criteria_name"] == name
        assert evaluation["element_count"] == summary["counts"]["tet4"]
        assert evaluation["off_count"] == len(evaluation["failing_element_ids"])


@pytest.mark.gmsh
def test_custom_criteria_strict_and_warning(gmsh_sdk, tmp_path):
    from caelab_mesher.reconstruction.quality_criteria import CriterionThreshold, QualityCriteria

    source = write_box_step(gmsh_sdk, tmp_path/"source.brep")
    rule = CriterionThreshold("sj", "min", 1., .99, .9, .8)
    profile = QualityCriteria("screen", (rule,))
    request = MeshRequest(source, tmp_path/"advisory", sizing=Sizing(.15), declared_unit="mm", criteria=profile)
    result = mesh(request)
    summary = result.summary["criteria_evaluation"]
    assert summary["off_count"] == result.summary["counts"]["tet4"]
    assert any(d["code"] == "criteria_off" and d["severity"] == "warning" for d in result.diagnostics)
    path = tmp_path/"criteria.json"
    args = ("--unit", "mm", "--h-max-rel", ".15", "--criteria-file", path)
    path.write_text(json.dumps(profile.to_dict()))
    code, data, _ = _cli("mesh", source, "-o", tmp_path/"advisory-cli", *args)
    assert code == 0 and data["manifest_sha256"] == result.manifest_sha256
    strict = replace(profile, strict=True).to_dict()
    path.write_text(json.dumps(strict))
    with pytest.raises(MesherError) as exc:
        mesh(replace(request, output=tmp_path/"strict", criteria=strict))
    assert exc.value.code == "verification_failed"
    assert exc.value.details["metrics"]["sj"]["fail_count"] == summary["off_count"]
    code, data, _ = _cli("mesh", source, "-o", tmp_path/"strict-cli", *args)
    assert code == 3 and data["error"]["code"] == "verification_failed"
    assert data["error"]["details"]["failing_element_ids"] == list(summary["failing_element_ids"])
    assert not (tmp_path/"strict").exists() and not (tmp_path/"strict-cli").exists()
