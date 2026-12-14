"""Resume the complete audit of a written, source-bound mixed-mesh package.

No meshing is repeated and no preview is copied. The saved CAD and Tet seed
reconstruct the expected coordinates and skin; the actual MSH bytes then pass
the same complete native, topology and volume checks as package reopening.
Run ``python -m caelab_mesher.adapters.pyramid_free_resume PACKAGE``. A stop
before the writer checkpoint exists still resumes from the saved Tet seed.
Use the CLI in a disposable process. Importing this module loads no CAD SDK
and changes no process limits.
"""
from __future__ import annotations

import argparse
from contextlib import suppress
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PureWindowsPath
import stat
import tempfile
from time import monotonic
from uuid import uuid4

from ..reconstruction.worker_limits import MEMORY_ENV, arm_worker_limits, with_worker_deadline


def _arm_cli_limits():
    # Apply these before any NumPy/Gmsh imports. An earlier inherited deadline
    # or smaller process/memory limit remains in force.
    environment = with_worker_deadline(os.environ, 240.)
    try:
        memory = int(environment.get(MEMORY_ENV, "3072"))
    except (TypeError, ValueError) as error:
        raise ValueError("The mesh worker memory limit must be a positive integer MiB") from error
    if memory <= 0:
        raise ValueError("The mesh worker memory limit must be a positive integer MiB")
    environment[MEMORY_ENV] = str(min(memory, 3072))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = "1"
    os.environ.update(environment)
    arm_worker_limits()


if __name__ == "__main__":
    _arm_cli_limits()


CHECKPOINT = "stream-write-complete.json"
PROGRESS = "audit-resume.json"
LOCK = "audit-resume.lock"
_SCHEMA = "rea-pyramid-free-completed-stream-v1"
_PENDING = "mesh-unverified.msh"
_FINAL = "mesh.msh"
_VOLATILE_REPORT = frozenset((
    "stage", "type", "entity", "elements_written", "family", "checked_cells",
    "accepted", "error", "seconds",
))


def _sync_directory(folder):
    if os.name == "posix":
        descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _local_path(folder, name, *, required=True):
    if (not isinstance(name, str) or not name or name in {".", ".."}
            or Path(name).name != name or PureWindowsPath(name).name != name):
        raise ValueError("Package assets must be local file names, without path traversal")
    path = folder / name
    if path.is_symlink() or path.resolve().parent != folder:
        raise ValueError("Package assets cannot be symbolic links or escape their folder")
    if path.exists():
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("Package assets must be regular files")
    elif required:
        raise ValueError("Missing package asset: " + name)
    return path


def _atomic_json(path, value):
    path = Path(path)
    _local_path(path.parent, path.name, required=False)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".pending", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        _sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _json_copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _json_digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf8")).hexdigest()


def _read_json(path):
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("Package audit metadata exceeds 64 MiB")
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("Expected an object in package audit metadata")
    # Reject nonfinite JSON values as well as non-JSON Python values.
    _json_digest(value)
    return value, sha256(raw).hexdigest()


def _hash_file(path, cancel=None):
    from ..reconstruction.meshing_process import check_cancelled
    before = path.stat()
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            check_cancelled(cancel)
            value.update(block)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("A package asset changed while being read")
    check_cancelled(cancel)
    return {"sha256": value.hexdigest(), "bytes": after.st_size}


def _valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive " + label)
    return value


def _stable_report(report):
    return {key: value for key, value in _json_copy(report).items() if key not in _VOLATILE_REPORT}


def _before_write_checkpoint(report):
    return {key: value for key, value in _stable_report(report).items()
            if key not in {"stream_manifest", "stream_write_checkpoint"}}


def save_completed_stream_checkpoint(folder, report, manifest, *, checkpoint_cad_volume):
    """Durably anchor a completed writer before its first expensive audit.

    ``manifest`` must be the return value of the completed binary writer, which
    already fsyncs and hashes the complete MSH. A source-less legacy build can
    still retain this checkpoint, but cannot use source-bound audit recovery.
    The caller's report is updated and saved together with its full snapshot.
    """
    folder = Path(folder).resolve()
    candidate = _local_path(folder, _PENDING)
    _local_path(folder, CHECKPOINT, required=False)
    if (folder / CHECKPOINT).exists():
        raise ValueError("The completed writer checkpoint already exists")
    manifest = _json_copy(manifest)
    if (Path(manifest.get("path", "")).resolve() != candidate
            or not _valid_digest(manifest.get("sha256"))
            or type(manifest.get("bytes")) is not int
            or candidate.stat().st_size != manifest["bytes"]):
        raise ValueError("The completed writer manifest does not match its saved MSH")
    _positive(checkpoint_cad_volume, "checkpoint CAD volume")
    _positive(report.get("seed_mesh_volume"), "seed mesh volume")
    manifest["path"] = _PENDING
    assets = {"msh": {"name": _PENDING, "sha256": manifest["sha256"], "bytes": manifest["bytes"]}}
    for role, name, expected in (
        ("seed", report.get("seed_checkpoint"), report.get("seed_checkpoint_sha256")),
        ("source", report.get("source_cad"), report.get("reference_cad", {}).get("sha256", report.get("sha256"))),
    ):
        if role == "source" and name is None:
            assets[role] = None
            continue
        path = _local_path(folder, name)
        observed = _hash_file(path)
        if not _valid_digest(expected) or observed["sha256"] != expected:
            raise ValueError("The saved " + role + " differs from its generation report")
        assets[role] = {"name": name, **observed}
    report.update(stream_manifest=manifest, stream_write_checkpoint=CHECKPOINT,
                  stage="awaiting_saved_mesh_audit")
    snapshot = _json_copy(report)
    previous, previous_hash = _read_json(_local_path(folder, "report.json"))
    if _before_write_checkpoint(previous) != _before_write_checkpoint(snapshot):
        raise ValueError("The generation report changed before the writer checkpoint")
    checkpoint = {"schema": _SCHEMA, "writer_complete": True, "assets": assets,
                  "checkpoint_cad_volume": checkpoint_cad_volume,
                  "previous_report_sha256": previous_hash,
                  "report_snapshot": snapshot, "report_snapshot_sha256": _json_digest(snapshot)}
    # The exact prior report hash closes the anchor -> report interruption
    # window without accepting any other old or policy-modified report.
    _atomic_json(folder / CHECKPOINT, checkpoint)
    _atomic_json(folder / "report.json", snapshot)
    return checkpoint


def _load_checkpoint(folder, cancel):
    report_path = _local_path(folder, "report.json")
    checkpoint_path = _local_path(folder, CHECKPOINT)
    report, report_hash = _read_json(report_path)
    checkpoint, checkpoint_hash = _read_json(checkpoint_path)
    if report.get("accepted") is True:
        raise ValueError("This package is already accepted; use pyramid_free_archive --audit-only")
    if report.get("accepted") not in (None, False):
        raise ValueError("Invalid pending package acceptance state")
    if (checkpoint.get("schema") != _SCHEMA or checkpoint.get("writer_complete") is not True
            or not isinstance(checkpoint.get("report_snapshot"), dict)):
        raise ValueError("The MSH writer did not leave a complete audit checkpoint")
    snapshot = checkpoint["report_snapshot"]
    if _json_digest(snapshot) != checkpoint.get("report_snapshot_sha256"):
        raise ValueError("The completed writer report snapshot changed")
    if report_hash == checkpoint.get("previous_report_sha256"):
        if _before_write_checkpoint(report) != _before_write_checkpoint(snapshot):
            raise ValueError("The writer checkpoint changed the previous report policy")
        report = deepcopy(snapshot)
    elif _stable_report(report) != _stable_report(snapshot):
        raise ValueError("The package report differs from the completed writer snapshot")
    if (report.get("method") != "ordered-simplex-thirding"
            or report.get("storage_backend") != "chunked_msh41"
            or report.get("stream_write_checkpoint") != CHECKPOINT):
        raise ValueError("Only a completed pyramid-free stream writer can be resumed")
    paths = {"report": report_path, "checkpoint": checkpoint_path}
    hashes = {"report": report_hash, "checkpoint": checkpoint_hash}
    if any((folder / name).exists() or (folder / name).is_symlink()
           for name in (_PENDING + ".pending", _FINAL + ".pending")):
        raise ValueError("An incomplete MSH writer file is still present")
    mesh_names = [name for name in (_PENDING, _FINAL)
                  if (folder / name).exists() or (folder / name).is_symlink()]
    if len(mesh_names) != 1:
        raise ValueError("Expected exactly one completed MSH, pending or renamed")
    assets = checkpoint.get("assets")
    if not isinstance(assets, dict) or not isinstance(assets.get("source"), dict):
        raise ValueError("Audit recovery requires the original source CAD and bound Tet seed")
    for role in ("source", "seed", "msh"):
        asset = assets.get(role)
        if (not isinstance(asset, dict) or not _valid_digest(asset.get("sha256"))
                or type(asset.get("bytes")) is not int or asset["bytes"] <= 0):
            raise ValueError("Incomplete " + role + " fingerprint in writer checkpoint")
        if role == "msh" and asset.get("name") != _PENDING:
            raise ValueError("Unexpected completed writer MSH name")
        path = _local_path(folder, mesh_names[0] if role == "msh" else asset.get("name"))
        if _hash_file(path, cancel) != {key: asset[key] for key in ("sha256", "bytes")}:
            raise ValueError("The saved " + role + " asset changed after writing")
        paths[role], hashes[role] = path, asset["sha256"]
    if (paths["source"].suffix.lower() not in {".brep", ".step", ".stp"}
            or paths["seed"].suffix.lower() not in {".npz", ".msh"}
            or report.get("source_cad") != paths["source"].name
            or report.get("seed_checkpoint") != paths["seed"].name
            or report.get("seed_checkpoint_sha256") != hashes["seed"]
            or report.get("reference_cad", {}).get("sha256", report.get("sha256")) != hashes["source"]):
        raise ValueError("The completed writer assets disagree with the saved report")
    manifest = report.get("stream_manifest")
    if (not isinstance(manifest, dict) or manifest.get("path") != _PENDING
            or manifest.get("sha256") != hashes["msh"]
            or manifest.get("bytes") != assets["msh"]["bytes"]):
        raise ValueError("The completed writer manifest disagrees with its MSH fingerprint")
    exact = _positive(checkpoint.get("checkpoint_cad_volume"), "checkpoint CAD volume")
    _positive(report.get("seed_mesh_volume"), "seed mesh volume")
    if "checkpoint_cad_volume" in report and report["checkpoint_cad_volume"] != exact:
        raise ValueError("The checkpoint CAD volume policy changed")
    return report, checkpoint, paths, hashes


def _verify_unchanged(folder, paths, hashes, cancel):
    for role, path in paths.items():
        _local_path(folder, path.name)
        if _hash_file(path, cancel)["sha256"] != hashes[role]:
            raise ValueError("The package changed during audit recovery: " + role)
    other = folder / (_FINAL if paths["msh"].name == _PENDING else _PENDING)
    if other.exists() or other.is_symlink():
        raise ValueError("A second MSH appeared during audit recovery")


def resume_package(folder, *, cancel=None, progress=None, staged=False, preview_output=None):
    """Audit and promote one completed stream under a nonblocking OS file lock.

    The original report and MSH bytes are unchanged on inspection failure or
    cancellation. A killed process releases its lock. If the same MSH was
    already renamed but its report was not committed, a new complete audit
    finishes that transaction. No existing acceptance result is trusted.
    """
    from filelock import FileLock, Timeout
    from ..reconstruction.meshing_process import check_cancelled, current_cancellation, meshing_cancellation_scope

    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError("Select the saved mixed-mesh package directory")
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    lock = FileLock(_local_path(folder, LOCK, required=False), timeout=0)
    try:
        lock.acquire()
    except Timeout as error:
        raise ValueError("Another process is already resuming this package") from error
    started = monotonic()
    state = {"schema": "rea-pyramid-free-audit-resume-v1", "attempt": uuid4().hex,
             "pid": os.getpid(), "ok": False, "audit_only": preview_output is None}
    last_write, last_stage = 0., None

    def update(values):
        nonlocal last_write, last_stage
        check_cancelled(cancel)
        state.update(values, seconds=round(monotonic() - started, 3))
        now = monotonic()
        if state["stage"] != last_stage or now - last_write >= 1.:
            _atomic_json(folder / PROGRESS, state)
            last_write, last_stage = now, state["stage"]
        if progress is not None:
            progress(deepcopy(state))
        check_cancelled(cancel)

    try:
        with meshing_cancellation_scope(cancel):
            update({"stage": "validating_completed_write"})
            report, checkpoint, paths, hashes = _load_checkpoint(folder, cancel)
            state["assets_sha256"] = dict(hashes)
            from .pyramid_free_provenance import read_seed_geometry_provenance, validate_seed_source
            binding = validate_seed_source(paths["seed"], paths["source"], record=report)
            geometry = read_seed_geometry_provenance(paths["seed"])
            if geometry != report.get("geometry_provenance"):
                raise ValueError("The saved geometry repair policy differs from its Tet seed")
            update({"stage": "reconstructing_bound_seed"})
            from .pyramid_free_stream_inspect import expected_from_saved_seed, inspect_stream_mesh
            if staged:
                from .pyramid_free_stages import reconstruct as expected_from_saved_seed
            expected, reference, seed_volume, binding = expected_from_saved_seed(
                paths["seed"], paths["source"], record=report)
            check_cancelled(cancel)
            if "cad_volume_reference" in report and checkpoint["checkpoint_cad_volume"] != reference["volume"]:
                raise ValueError("Completed writer does not match the independently measured OCCT volume")
            manifest = report["stream_manifest"]
            # Entity bounding boxes can be serialized more tightly by a CAD
            # SDK. The complete saved entity incidence is checked against the
            # reconstructed seed by inspect_stream_mesh, not this producer.
            for key in ("nodes", "seed_tets", "expected_node_coordinates_sha256", "source_face_counts",
                        "expected_skin", "expected_curves", "cad_vertex_positions"):
                if _json_copy(expected.get(key)) != manifest.get(key):
                    raise ValueError("The completed writer differs from its bound Tet seed: " + key)
            if abs(seed_volume / report["seed_mesh_volume"] - 1) > 1e-9:
                raise ValueError("The reconstructed seed volume differs from its completed write")
            result = inspect_stream_mesh(paths["msh"], expected, reference, seed_volume,
                                         output=preview_output, progress=update, **({"staged": True} if staged else {}))
            audit = result["audit"]
            volume = sum(value["volume"] for value in audit["quality"].values())
            exact = checkpoint["checkpoint_cad_volume"]
            _positive(volume, "mixed mesh volume")
            audit["relative_checkpoint_volume_error"] = abs(volume / exact - 1)
            if audit["relative_checkpoint_volume_error"] > .03:
                audit["failed"].append("checkpoint CAD volume")
                audit["accepted"] = False
            for kind, label, ratio in (("4", "tet4", 3), ("5", "hex8", 1), ("6", "wedge6", 6)):
                count = audit["quality"][label]["count"]
                if count != expected["seed_tets"] * ratio or count != manifest.get("families", {}).get(kind):
                    raise ValueError("The saved mixed cell inventory differs from its completed write")
            if not result["ok"] or audit["accepted"] is not True:
                raise ValueError("The saved mesh does not satisfy: " + ", ".join(audit["failed"]))
            audit["source_binding"] = binding
            if geometry is not None:
                audit["geometry_provenance"] = geometry
            if preview_output is not None:
                # Only the owned generation process receives this transfer.
                # The caller also requires a successful exit and a complete,
                # matching report before loading any arrays.
                result.update(mesh_sha256=hashes["msh"],
                              compact_sha256=_hash_file(preview_output / "mesh.npz", cancel)["sha256"])
                _atomic_json(preview_output / "result.json", result)
            update({"stage": "rechecking_package_fingerprints"})
            _verify_unchanged(folder, paths, hashes, cancel)
            final = deepcopy(report)
            final.update(audit, stage="complete", mesh_sha256=hashes["msh"], seed_source_binding=binding,
                         audit_resume_seconds=round(monotonic() - started, 3))
            final["stream_manifest"]["path"] = _FINAL
            final["audit_resume"] = {"checkpoint": CHECKPOINT, "checkpoint_sha256": hashes["checkpoint"],
                                     "previous_report_sha256": hashes["report"], "audit_only": preview_output is None}
            for key in ("error", "family", "checked_cells", "type", "entity", "elements_written"):
                final.pop(key, None)
            update({"stage": "publishing_verified_mesh"})
            # Recheck after an observer callback as well: it is not permitted
            # to substitute inputs between the audit and final publication.
            _verify_unchanged(folder, paths, hashes, cancel)
            check_cancelled(cancel)
            if paths["msh"].name == _PENDING:
                paths["msh"].rename(folder / _FINAL)
                _sync_directory(folder)
            _atomic_json(folder / "report.json", final)
            # No cancellation callback after publication: acceptance is now
            # durable, even if the auxiliary progress write is interrupted.
            state.update(stage="complete", ok=True, mesh_sha256=hashes["msh"], audit=audit,
                         seconds=round(monotonic() - started, 3))
            try:
                _atomic_json(folder / PROGRESS, state)
            except Exception as error:
                # Acceptance is already fsynced in report.json. A failed
                # auxiliary progress write cannot turn it back into failure.
                state["progress_write_error"] = str(error)
            return state
    except BaseException as error:
        state.update(stage="cancelled" if isinstance(error, (InterruptedError, KeyboardInterrupt)) else "failed",
                     ok=False, error=str(error), seconds=round(monotonic() - started, 3))
        with suppress(OSError, ValueError):
            _atomic_json(folder / PROGRESS, state)
        raise
    finally:
        lock.release()


def main():
    _arm_cli_limits()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Package with a completed stream writer checkpoint")
    args = parser.parse_args()
    try:
        result = resume_package(args.folder)
        reply = {key: result[key] for key in ("ok", "audit_only", "stage", "seconds", "mesh_sha256")}
    except Exception as error:
        reply = {"ok": False, "error": str(error)}
    print(json.dumps(reply, allow_nan=False))
    raise SystemExit(0 if reply["ok"] else 1)


if __name__ == "__main__":
    main()
