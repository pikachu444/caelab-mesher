"""Netgen OCC CAD surface/volume meshing worker and its result record.

The worker is started by :class:`~caelab_mesher.reconstruction.cad_mesh_job.CadMeshJob`
as ``python cad_meshing.py --worker FOLDER`` inside the configured Netgen
runtime. It reads ``FOLDER/request.json`` and writes ``mesh.npz`` and
``report.json`` (or ``failure.json`` when CAD faces cannot be triangulated).

Meshing uses only the public Netgen Python API (``netgen.occ.OCCGeometry``,
``GenerateMesh`` with ``MeshingParameters`` keywords, ``Edge.partition`` and
``SetFaceMeshsize``) through the CAD topology, seeding and conversion objects in
:mod:`caelab_mesher.reconstruction.cad_mesh_pipeline`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


class CadMeshingError(RuntimeError):
    """CAD faces could not be triangulated; ``diagnostics`` names them."""

    def __init__(self, diagnostics, *, worker_output=""):
        self.diagnostics = dict(diagnostics)
        self.failed_face_ids = list(self.diagnostics.get("failed_face_ids", []))
        self.worker_output = worker_output
        faces = ", ".join(map(str, self.failed_face_ids[:20]))
        more = len(self.failed_face_ids) - 20
        super().__init__(f"Netgen could not triangulate CAD face(s) {faces}"
                         + (f" and {more} more" if more > 0 else "") + ".")


@dataclass(frozen=True)
class CadMesh:
    points: np.ndarray
    triangles: np.ndarray
    face_ids: np.ndarray
    tetrahedra: np.ndarray
    body_ids: np.ndarray
    boundary_edges: np.ndarray
    report: dict
    quads: np.ndarray = field(default_factory=lambda: np.empty((0, 4), np.int64))
    quad_face_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    boundary_edge_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    triangle_thickness: np.ndarray = field(default_factory=lambda: np.empty(0, float))
    quad_thickness: np.ndarray = field(default_factory=lambda: np.empty(0, float))

    @property
    def dimension(self):
        return self.report["dimension"]

    def blocks(self):
        if self.dimension == 3:
            return {"tetra": self.tetrahedra}
        return {"triangle": self.triangles, "quad": self.quads}


def _cells(values, width, count, label):
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != width or values.dtype.kind not in "iu":
        raise RuntimeError(f"Invalid {label} connectivity.")
    if len(values) and (values.min() < 0 or values.max() >= count):
        raise RuntimeError(f"{label.capitalize()} reference a missing node.")
    return values


def _owners(values, cells, label):
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype.kind not in "iu" or len(values) != len(cells):
        raise RuntimeError(f"Invalid {label} ownership.")
    return values


def _audit(mesh):
    """Check array shapes, indices, ownership and geometry; record area/volume."""
    points = np.asarray(mesh.points)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise RuntimeError("The CAD mesh has no valid finite node coordinates.")
    n = len(points)
    triangles = _cells(mesh.triangles, 3, n, "triangle")
    quads = _cells(mesh.quads, 4, n, "quad")
    tetrahedra = _cells(mesh.tetrahedra, 4, n, "tetrahedron")
    edges = _cells(mesh.boundary_edges, 2, n, "boundary edge")
    triangle_faces = _owners(mesh.face_ids, triangles, "triangle face")
    quad_faces = _owners(mesh.quad_face_ids, quads, "quad face")
    bodies = _owners(mesh.body_ids, tetrahedra, "tetrahedron body")
    if len(mesh.boundary_edge_ids) not in (0, len(edges)):
        raise RuntimeError("Invalid boundary edge ownership.")
    report = mesh.report
    if report.get("thickness_mapping") is not None:
        for values, cells in ((mesh.triangle_thickness, triangles), (mesh.quad_thickness, quads)):
            values = np.asarray(values, dtype=float)
            if values.shape != (len(cells),) or np.any(values[np.isfinite(values)] <= 0):
                raise RuntimeError("Invalid per-element CAD thickness field.")
            if report["thickness_mapping"].get("adoptable") and not np.isfinite(values).all():
                raise RuntimeError("An adoptable CAD thickness field must cover every element.")
    face_count = report["face_count"]
    for faces in (triangle_faces, quad_faces):
        if len(faces) and (faces.min() < 0 or faces.max() >= face_count):
            raise RuntimeError("A surface element references a missing CAD face.")
    expected = set(report.get("selected_face_ids", range(face_count)))
    present = set(map(int, triangle_faces)) | set(map(int, quad_faces))
    if present != expected:
        raise RuntimeError("Every selected CAD face needs surface elements, and no other face may have any.")
    for cells in (triangles, quads):
        if len(cells) and len(np.unique(np.sort(cells, axis=1), axis=0)) != len(cells):
            raise RuntimeError("Repeated surface element.")
    tri = points[triangles]
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    if len(quads):
        q = points[quads]
        areas = np.concatenate([areas, (np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
                                        + np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 0]), axis=1)) / 2])
    if np.any(~np.isfinite(areas) | (areas <= 0)):
        raise RuntimeError("A surface element has zero area.")
    if mesh.dimension == 3:
        if not len(tetrahedra):
            raise RuntimeError("A volume mesh needs tetrahedra.")
        p = points[tetrahedra]
        volumes = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6
        if np.any(~np.isfinite(volumes) | (volumes <= 0)):
            raise RuntimeError("Every tetrahedron must have a positive volume.")
        if set(map(int, bodies)) != set(range(report["solid_count"])):
            raise RuntimeError("Tetrahedra must cover every CAD solid exactly by its index.")
        report["mesh_volume"] = float(volumes.sum())
    elif len(tetrahedra) or len(bodies):
        raise RuntimeError("A surface mesh cannot contain tetrahedra.")
    report["mesh_area"] = float(areas.sum())
    return mesh


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mesh_cad(path, *, size, dimension=2, output=None, cancel=None, **options):
    """Validate a request, run the isolated worker and return the audited mesh."""
    from .cad_mesh_job import CadMeshJob, CadMeshRequest

    request = CadMeshRequest.create(path, size=size, dimension=dimension, **options)
    return CadMeshJob(request).run(cancel=cancel, output=output)


_UNSUPPORTED = {
    "optimizer_checkpoint": "Resumable optimizer checkpoints are not supported by this worker.",
    "wall_layers": "Boundary layers are not supported by this worker.",
}


def _failure(folder, request, topology, failed, reasons):
    details = {"schema_version": 1, "kind": "cad_triangulation_failed", "face_id_base": 0,
               "source_sha256": _digest(request["path"]), "face_count": int(topology.face_count),
               "failed_face_ids": sorted(map(int, failed)), "occt_reasons": [str(r) for r in reasons]}
    (folder / "failure.json").write_text(json.dumps(details), encoding="utf8")
    return details


def _worker(folder):
    from netgen.meshing import MeshingStep

    from caelab_mesher.reconstruction.cad_mesh_pipeline import (
        CadSurfaceConverter, CadSurfacePlan, CadTopology, generate_native_mesh, read_netgen_mesh)

    folder = Path(folder)
    request = json.loads((folder / "request.json").read_text(encoding="utf8"))
    for key, message in _UNSUPPORTED.items():
        if request.get(key):
            raise ValueError(message)
    topology = CadTopology(request)
    plan = CadSurfacePlan(request, topology)
    plan.apply()
    parameters = dict(maxh=request["size"], grading=request["grading"],
                      segmentsperedge=request["segmentsperedge"],
                      curvaturesafety=request["curvaturesafety"], nthreads=request["threads"])
    if request["dimension"] == 2:
        parameters["perfstepsend"] = MeshingStep.MESHSURFACE
    try:
        generated = generate_native_mesh(topology.geometry, parameters)
    except Exception as error:
        _failure(folder, request, topology, topology.chosen, [str(error)])
        raise
    arrays, uv_rows = read_netgen_mesh(generated, topology)
    missing = sorted(set(topology.chosen) - set(map(int, arrays["face_ids"])))
    if missing:
        _failure(folder, request, topology, missing, ["Netgen produced no triangles on these faces."])
        return 2
    volume_optimization = None
    if request["dimension"] == 3:
        from caelab_mesher.reconstruction.cad_volume_quality import improve_volume_mesh

        volume_parameters = {k: v for k, v in parameters.items() if k != "perfstepsend"}
        arrays, uv_rows, volume_optimization = improve_volume_mesh(
            generated, topology, arrays, uv_rows, volume_parameters)
    arrays, face_diagnostics = CadSurfaceConverter(topology, plan).convert(arrays, uv_rows)
    thickness_report = None
    if request.get("thickness_field") is not None:
        from caelab_mesher.reconstruction.cad_thickness import map_constant_thickness

        values, thickness_report = map_constant_thickness(
            request["thickness_field"], arrays["face_ids"], arrays["quad_face_ids"])
        arrays.update(triangle_thickness=values["triangle"], quad_thickness=values["quad"])
    else:
        arrays.update(triangle_thickness=np.empty(0, float), quad_thickness=np.empty(0, float))
    complete = topology.complete
    try:
        import netgen
        version = getattr(netgen, "__version__", None) or getattr(netgen, "version", None)
    except ImportError:  # pragma: no cover - netgen is imported above
        version = None
    report = {
        "dimension": request["dimension"], "display_only": False, "backend": "netgen-occ",
        "netgen_version": str(version) if version else None,
        "face_count": int(topology.face_count), "solid_count": int(topology.solid_count),
        "edge_count": len(complete.edges), "selected_face_ids": list(map(int, topology.chosen)),
        "cad_bodies": topology.cad_bodies, "cad_face_bodies": topology.cad_face_bodies,
        "cad_face_areas": [float(face.mass) for face in complete.faces],
        "cad_body_volumes": [float(solid.mass) for solid in complete.solids],
        "parameters": {k: v for k, v in parameters.items() if k != "perfstepsend"},
        "surface_mode": request.get("surface_mode", "tri-only"),
        "structured_reasons": {str(k): v for k, v in plan.structured_reasons.items()},
        "effective_edge_seeds": plan.effective_seeds, "seed_backends": plan.seed_backends,
        "face_diagnostics": face_diagnostics, "volume_optimization": volume_optimization,
        "thickness_mapping": thickness_report,
        "counts": {name: int(len(arrays[name])) for name in ("points", "triangles", "quads", "tetrahedra")},
    }
    result = CadMesh(**arrays, report=report)
    _audit(result)
    np.savez(folder / "mesh.npz", **{name: getattr(result, name) for name in (
        "points", "triangles", "face_ids", "quads", "quad_face_ids", "tetrahedra", "body_ids",
        "boundary_edges", "boundary_edge_ids", "triangle_thickness", "quad_thickness")})
    (folder / "report.json").write_text(json.dumps(report, default=_json_default), encoding="utf8")
    return 0


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Netgen OCC CAD meshing worker")
    parser.add_argument("--worker", type=Path, required=True, help="Job folder containing request.json")
    args = parser.parse_args(argv)
    from caelab_mesher.reconstruction.worker_limits import arm_worker_limits

    arm_worker_limits()
    return _worker(args.worker)


if __name__ == "__main__":
    # Started as a script: drop this file's directory so sibling module names
    # cannot shadow top-level packages; the package root is on PYTHONPATH.
    if sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
        sys.path.pop(0)
    raise SystemExit(main())
