"""Public contract checks. Only CAD integration needs the optional SDK at test time."""
from dataclasses import FrozenInstanceError, replace
import json
import subprocess
import sys
from threading import Event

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
    {"dimension": 2, "strategy": "quad-dominant"}, {"strategy": "tri"}, {"strategy": "hex-dominant"},
    {"strategy": "other"}, {"interfaces": "independent"}, {"interfaces": "unknown"},
    {"order": 2}, {"order": False}, {"order": 3}, {"msh_version": "2.2"}, {"msh_version": "4.0"},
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
    assert json.loads(captured.out)["error"]["code"] == "invalid_request"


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
    if curved:
        with pytest.raises(MesherError, match="straight trims"):
            mesh(r)
        assert not r.output.exists()
    else:
        summary = mesh(r).summary
        assert tuple(summary["topology"]["euler"]["surfaces"].values()) == (0,)
