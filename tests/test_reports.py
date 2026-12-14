"""Saved report compatibility: labels, schemas and asset bindings."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile

import pytest

from caelab_mesher import reports
from caelab_mesher.adapters.pyramid_free_package import package_assets
from caelab_mesher.errors import PrepError


def sha(data):
    return hashlib.sha256(data).hexdigest()


FILES = {"mesh.msh": b"$MeshFormat\n4.1 0 8\n$EndMeshFormat\n", "source.step": b"ISO-10303-21;",
         "seed.msh": b"seed"}


def package_report(seed="Gmsh Delaunay", **extra):
    report = {"accepted": True, "method": reports.PYRAMID_FREE_METHOD, "stage": "complete", "seed": seed,
              "source_cad": "source.step", "seed_checkpoint": "seed.msh",
              "seed_checkpoint_sha256": sha(FILES["seed.msh"]), "sha256": sha(FILES["source.step"]),
              "mesh_sha256": sha(FILES["mesh.msh"]), "gmsh_size_mm": 4.0}
    report.update(extra)
    return report


def write_package(folder, report):
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in FILES.items():
        (folder / name).write_bytes(data)
    (folder / "report.json").write_text(json.dumps(report))
    return folder


def test_persisted_identifiers_unchanged():
    from caelab_mesher.adapters import pyramid_free_assembly, pyramid_free_resume

    assert reports.COMPLETED_STREAM_SCHEMA == pyramid_free_resume._SCHEMA
    assert pyramid_free_assembly._GMSH_SEEDS <= reports.KNOWN_SEED_LABELS
    assert {"Gmsh Delaunay", "Netgen OCC", "Gmsh placed Tet4", "Gmsh two-face section sweep",
            "REA Tet4 checkpoint"} <= reports.KNOWN_SEED_LABELS
    assert reports._json_digest({"b": 1, "a": [1.5]}) == pyramid_free_resume._json_digest({"a": [1.5], "b": 1})


@pytest.mark.parametrize("seed", sorted(reports.KNOWN_SEED_LABELS))
def test_every_seed_label_reopens(tmp_path, seed):
    folder = write_package(tmp_path / "pkg", package_report(seed))
    opened = reports.reopen_report(folder, verify_assets=True)
    assert opened.kind == "pyramid_free_report" and opened.seed == seed and opened.owner == "mesher"
    by_kind = {a.kind: a.sha256 for a in opened.assets}
    expected = {a.kind: a.sha256 for a in package_assets(folder)[2] if a.kind != "pyramid_free_report"}
    assert by_kind == expected
    assert opened.summary()["checks"][-1] == "asset_digests"


def test_unknown_label_and_tampering(tmp_path):
    folder = write_package(tmp_path / "pkg", package_report("Some other mesher"))
    with pytest.raises(reports.ReportCompatibilityError):
        reports.reopen_report(folder)
    folder = write_package(tmp_path / "pkg2", package_report())
    (folder / "seed.msh").write_bytes(b"changed")
    assert reports.reopen_report(folder).kind == "pyramid_free_report"
    with pytest.raises(PrepError) as raised:
        reports.reopen_report(folder, verify_assets=True)
    assert raised.value.code == "candidate_changed"
    with pytest.raises(reports.ReportCompatibilityError):
        reports.reopen_document(package_report(source_cad="../escape.step"))
    with pytest.raises(reports.ReportCompatibilityError):
        reports.reopen_document(package_report(gmsh_size_mm=-1))


def test_rejected_reports_do_not_need_bindings():
    opened = reports.reopen_document({"accepted": False, "method": reports.PYRAMID_FREE_METHOD,
                                      "seed": "Netgen OCC", "stage": "rejected", "netgen_size_mm": 2.5})
    assert opened.accepted is False and "bindings" not in opened.checks


def stream_checkpoint(snapshot):
    assets = {role: {"name": name, "sha256": sha(FILES[name]), "bytes": len(FILES[name])}
              for role, name in (("msh", "mesh.msh"), ("source", "source.step"), ("seed", "seed.msh"))}
    # The writer records the mesh before its audit renames it to mesh.msh.
    assets["msh"]["name"] = reports.PENDING_MESH
    return {"schema": reports.COMPLETED_STREAM_SCHEMA, "writer_complete": True, "assets": assets,
            "checkpoint_cad_volume": 1.0, "previous_report_sha256": "0" * 64,
            "report_snapshot": snapshot, "report_snapshot_sha256": reports._json_digest(snapshot)}


def test_archive_reopen_streams_members(tmp_path):
    snapshot = package_report("Gmsh two-face section sweep", accepted=None, stage="awaiting_saved_mesh_audit")
    documents = {
        "case/pkg/report.json": package_report("Gmsh two-face section sweep"),
        "case/pkg/stream-write-complete.json": stream_checkpoint(snapshot),
        "case/pkg/audit-resume.json": {"schema": reports.AUDIT_RESUME_SCHEMA, "attempt": "a" * 32,
                                       "stage": "complete", "ok": True,
                                       "assets_sha256": {"msh": sha(FILES["mesh.msh"])},
                                       "mesh_sha256": sha(FILES["mesh.msh"])},
        "case/pkg/gmsh-assembly-map.json": {"assets": {"msh": sha(FILES["mesh.msh"]),
                                                       "seed": sha(FILES["seed.msh"])},
                                            "gmsh": {"edges": {}}, "netgen": None},
        "case/review.json": {"accepted": True, "manifest_sha256": "0" * 64, "open_seconds": 1.0,
                             "preview_only": False},
        "case/notes.json": [1, 2, 3],
    }
    path = tmp_path / "saved.tar"
    with tarfile.open(path, "w") as archive:
        for name, payload in [*((f"case/pkg/{k}", v) for k, v in FILES.items()),
                              *((k, json.dumps(v).encode()) for k, v in documents.items())]:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    result = reports.reopen_report(path, verify_assets=True)
    assert isinstance(result, reports.ArchiveReopen)
    assert result.counts() == {"auxiliary": 1, "gmsh_assembly_map": 1, "pyramid_free_audit_resume": 1,
                               "pyramid_free_report": 1, "pyramid_free_stream_checkpoint": 1,
                               "viewer_review": 1}
    summary = result.summary()
    assert summary["documents"] == 6 and summary["mesher_documents"] == 4
    assert summary["seed_labels"] == {"Gmsh two-face section sweep": 2}
    assert summary["verified_assets"] == 3 + 3 + 1 + 2
    broken = dict(documents["case/pkg/stream-write-complete.json"])
    broken["report_snapshot"] = dict(snapshot, seed="Gmsh Delaunay")
    with pytest.raises(reports.ReportCompatibilityError):
        reports.reopen_document(broken)


def test_manifest_archives(tmp_path):
    (tmp_path / "source-tet").mkdir()
    (tmp_path / "hex.npz").write_bytes(b"hex")
    (tmp_path / "source-tet" / "mesh.npz").write_bytes(b"tet")
    manifest = {"format": reports.TET_HEX_FORMAT, "version": 2,
                "sha256": {"hex.npz": sha(b"hex"), "source-tet/mesh.npz": sha(b"tet")}}
    (tmp_path / "archive.json").write_text(json.dumps(manifest))
    opened = reports.reopen_report(tmp_path / "archive.json", verify_assets=True)
    assert opened.kind == "tet_hex_archive" and len(opened.assets) == 2
    manifest["sha256"]["../outside"] = "0" * 64
    with pytest.raises(reports.ReportCompatibilityError):
        reports.reopen_document(manifest)
    cad = {"format": reports.CAD_MESH_FORMAT, "version": 2, "sha256": {"mesh.npz": "0" * 64}}
    with pytest.raises(reports.ReportCompatibilityError):
        reports.reopen_document(cad)


def test_cli_reopen(tmp_path, capsys):
    from caelab_mesher.cli import main

    folder = write_package(tmp_path / "pkg", package_report("Netgen OCC", netgen_size_mm=3.0))
    assert main(["reopen", "--verify-assets", str(folder)]) == 0
    line = json.loads(capsys.readouterr().out)
    assert line["ok"] and line["seed"] == "Netgen OCC" and len(line["verified_assets"]) == 3
    (folder / "mesh.msh").write_bytes(b"x")
    assert main(["reopen", "--verify-assets", str(folder)]) == 1
    assert json.loads(capsys.readouterr().out)["code"] == "candidate_changed"
