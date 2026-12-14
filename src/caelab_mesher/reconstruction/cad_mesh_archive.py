"""Portable, audited Netgen CAD mesh packages, independent of Qt and meshing.

The legacy ``report.json``/``mesh.npz``/``source.*`` layout remains readable.
New packages add an archive manifest containing the actual generation options
and file digests. A missing manifest means that generation options are unknown;
partial diagnostic parameters in an old report are not a generation recipe.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

import numpy as np

from .cad_meshing import CadMesh, _audit


ARRAYS = ("points", "triangles", "face_ids", "quads", "quad_face_ids",
          "tetrahedra", "body_ids", "boundary_edges", "boundary_edge_ids",
          "triangle_thickness", "quad_thickness")
_CORE_ARRAYS = set(ARRAYS) - {"triangle_thickness", "quad_thickness"}
_CAD_SUFFIXES = {".step", ".stp", ".iges", ".igs", ".brep", ".brp"}


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("Saved CAD mesh operation cancelled.")


def _digest(path, cancel=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while data := stream.read(1024 * 1024):
            _check_cancel(cancel)
            digest.update(data)
    _check_cancel(cancel)
    return digest.hexdigest()


def _options(options, mesh):
    if options is None:
        return None
    if not isinstance(options, dict):
        raise ValueError("Saved generation options must be an object or null.")
    result = deepcopy(options)
    # JSON keys are strings; the public meshing request uses integer CAD IDs.
    for key in ("face_sizes", "edge_seeds"):
        if result.get(key) is not None:
            result[key] = {int(identity): value for identity, value in result[key].items()}
    from .cad_mesh_job import CadMeshRequest
    request = CadMeshRequest.create(mesh.report["source_path"], **result)
    if request._settings["dimension"] != mesh.dimension:
        raise ValueError("Saved generation dimension does not match the mesh.")
    unit = result.get("brep_unit", "mm") if request.suffix == ".brep" else "mm"
    if unit != mesh.report["coordinate_unit"]:
        raise ValueError("Saved generation units do not match the mesh.")
    return result


def _validate(mesh, cancel=None):
    """Validate preserved arrays and the ownership used by region adoption."""
    _check_cancel(cancel)
    report = mesh.report
    if report.get("dimension") not in (2, 3) or report.get("display_only") is not False:
        raise ValueError("The package must contain an analysis surface or tetrahedral mesh.")
    if report.get("coordinate_unit") not in {"m", "mm", "cm", "um", "in"}:
        raise ValueError("The saved mesh has no supported coordinate unit.")
    faces = report.get("face_count")
    solids = report.get("solid_count")
    if type(faces) is not int or faces < 1 or type(solids) is not int or solids < 0:
        raise ValueError("The saved mesh has invalid CAD region counts.")
    selected = report.get("selected_face_ids")
    if (not isinstance(selected, list) or not selected or
            any(type(i) is not int or not 0 <= i < faces for i in selected) or
            len(set(selected)) != len(selected)):
        raise ValueError("The saved mesh has invalid selected CAD faces.")
    bodies = report.get("cad_bodies")
    owners = report.get("cad_face_bodies")
    if not isinstance(bodies, dict) or not isinstance(owners, list) or len(owners) != faces:
        raise ValueError("The saved mesh is missing CAD face/body ownership.")
    for identity, body in bodies.items():
        ids = body.get("face_ids") if isinstance(body, dict) else None
        if (not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < faces for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError(f"Invalid CAD faces for body {identity}.")
    body_faces = {identity: set(body["face_ids"]) for identity, body in bodies.items()}
    for face, identities in enumerate(owners):
        if (not isinstance(identities, list) or not identities or len(set(identities)) != len(identities)
                or any(identity not in body_faces or face not in body_faces[identity] for identity in identities)):
            raise ValueError(f"Invalid CAD ownership for face {face}.")
    for identity, ids in body_faces.items():
        if any(identity not in owners[face] for face in ids):
            raise ValueError(f"Inconsistent CAD face/body ownership for {identity}.")
    if (len(report.get("cad_face_areas", [])) != faces or
            len(report.get("cad_body_volumes", [])) != solids):
        raise ValueError("The saved mesh is missing CAD area/volume measurements.")
    for values in (report["cad_face_areas"], report["cad_body_volumes"]):
        if not np.isfinite(values).all() or np.any(np.asarray(values) < 0):
            raise ValueError("Invalid saved CAD measurements.")
    if mesh.dimension == 3:
        if len(mesh.quads) or set(selected) != set(range(faces)):
            raise ValueError("A tetrahedral mesh requires the complete triangular CAD boundary.")
        if any(f"solid:{i}" not in bodies for i in range(solids)):
            raise ValueError("The saved tetrahedral mesh is missing solid ownership.")
    elif len(mesh.tetrahedra) or len(mesh.body_ids):
        raise ValueError("A surface package cannot silently discard volume elements.")
    for values in (mesh.face_ids, mesh.quad_face_ids, mesh.body_ids, mesh.boundary_edge_ids):
        if values.ndim != 1 or values.dtype.kind not in "iu":
            raise ValueError("Saved CAD region IDs must be integer vectors.")
    edges = mesh.boundary_edges
    if (edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu" or
            (len(edges) and (edges.min() < 0 or edges.max() >= len(mesh.points)))):
        raise ValueError("Invalid saved CAD boundary edges.")
    # Some historical packages recorded segments but no CAD edge IDs. Preserve
    # that absence instead of inventing ownership or dropping the segments.
    if len(mesh.boundary_edge_ids) not in (0, len(edges)):
        raise ValueError("Saved CAD edge ownership does not match boundary segments.")
    if len(mesh.boundary_edge_ids) and (mesh.boundary_edge_ids.min() < 0 or
            mesh.boundary_edge_ids.max() >= report.get("edge_count", 0)):
        raise ValueError("Saved CAD edge IDs are outside the CAD topology.")
    for values, cells in ((mesh.triangle_thickness, mesh.triangles), (mesh.quad_thickness, mesh.quads)):
        if values.ndim != 1 or len(values) not in (0, len(cells)):
            raise ValueError("Invalid saved per-element thickness arrays.")
        if len(values) and report.get("thickness_mapping") is None:
            raise ValueError("Saved thickness arrays have no thickness mapping metadata.")
    _audit(mesh)
    _check_cancel(cancel)


@dataclass(frozen=True)
class CadMeshArchive:
    mesh: CadMesh
    options: dict | None = None

    @classmethod
    def load(cls, report_or_folder, cancel=None):
        """Read a complete saved candidate without invoking a CAD mesher."""
        selected = Path(report_or_folder).expanduser().resolve()
        folder = selected if selected.is_dir() else selected.parent
        if not selected.is_dir() and selected.name not in {"report.json", "archive.json"}:
            raise ValueError("Choose report.json or archive.json from a saved CAD mesh package.")
        _check_cancel(cancel)
        manifest_path = folder / "archive.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf8")) if manifest_path.exists() else None
        if manifest is not None:
            if manifest.get("format") != "caelab-cad-mesh" or manifest.get("version") != 1:
                raise ValueError("Unsupported saved CAD mesh package format.")
            source_name = manifest.get("source")
            if (not isinstance(source_name, str) or Path(source_name).name != source_name or
                    Path(source_name).suffix.lower() not in _CAD_SUFFIXES):
                raise ValueError("Invalid CAD source asset in the saved package.")
            for name in ("report.json", "mesh.npz", source_name):
                if _digest(folder / name, cancel) != manifest.get("sha256", {}).get(name):
                    raise ValueError(f"Saved package file does not match its recorded hash: {name}.")
            source = folder / source_name
        else:
            sources = [p for p in folder.glob("source.*") if p.is_file() and p.suffix.lower() in _CAD_SUFFIXES]
            if len(sources) != 1:
                raise ValueError("The saved package needs exactly one source STEP, IGES or BREP file.")
            source = sources[0]
        report = json.loads((folder / "report.json").read_text(encoding="utf8"))
        if _digest(source, cancel) != report.get("source_sha256"):
            raise ValueError("The packaged CAD source does not match the mesh source hash.")
        report.setdefault("source_original_path", report.get("source_path"))
        report["source_path"] = str(source.resolve())
        arrays = {}
        with np.load(folder / "mesh.npz", allow_pickle=False) as saved:
            missing = _CORE_ARRAYS - set(saved.files)
            extra = set(saved.files) - set(ARRAYS)
            if missing or extra:
                raise ValueError(f"Incomplete or unsupported mesh arrays: missing {sorted(missing)}; unexpected {sorted(extra)}.")
            if report.get("thickness_mapping") is not None and not {"triangle_thickness", "quad_thickness"} <= set(saved.files):
                raise ValueError("Saved CAD thickness mapping is missing its per-element arrays.")
            for name in saved.files:
                _check_cancel(cancel)
                arrays[name] = saved[name]
        mesh = CadMesh(**arrays, report=report)
        _validate(mesh, cancel)
        return cls(mesh, _options(manifest.get("options"), mesh) if manifest else None)

    def save(self, parent_folder, cancel=None):
        """Publish a new complete package; never overwrite an existing package."""
        parent = Path(parent_folder).expanduser().resolve()
        if not parent.is_dir():
            raise ValueError("Choose an existing folder for the saved mesh package.")
        mesh = replace(self.mesh, report=deepcopy(self.mesh.report))
        _validate(mesh, cancel)
        source = Path(mesh.report["source_path"])
        if source.suffix.lower() not in _CAD_SUFFIXES or _digest(source, cancel) != mesh.report["source_sha256"]:
            raise ValueError("The CAD source changed since mesh generation.")
        options = _options(self.options, mesh)
        destination = parent / ("cad-mesh-" + uuid4().hex)
        source_name = "source" + source.suffix.lower()
        published = False
        reservation = parent / ("." + destination.name + ".lock")
        reserved = False
        try:
            with tempfile.TemporaryDirectory(prefix=".cad-mesh-", dir=parent) as temporary:
                staged = Path(temporary) / "package"
                staged.mkdir()
                np.savez_compressed(staged / "mesh.npz", **{name: getattr(mesh, name) for name in ARRAYS})
                _check_cancel(cancel)
                shutil.copyfile(source, staged / source_name)
                if _digest(staged / source_name, cancel) != mesh.report["source_sha256"]:
                    raise ValueError("The CAD source changed while saving the mesh.")
                (staged / "report.json").write_text(json.dumps(mesh.report, indent=2), encoding="utf8")
                manifest = {"format": "caelab-cad-mesh", "version": 1, "source": source_name,
                            "options": options, "sha256": {name: _digest(staged / name, cancel)
                                for name in ("report.json", "mesh.npz", source_name)}}
                (staged / "archive.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
                _check_cancel(cancel)
                # Reserve the name separately: Windows cannot replace an
                # existing directory, even when it is our empty reservation.
                with reservation.open("x"):
                    pass
                reserved = True
                if destination.exists():
                    raise FileExistsError(f"A mesh package already exists at {destination}.")
                os.rename(staged, destination)
                published = True
                _check_cancel(cancel)
            return destination
        except Exception:
            if published:
                shutil.rmtree(destination)
            raise
        finally:
            if reserved:
                reservation.unlink()
