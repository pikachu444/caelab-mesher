"""Run the Gmsh field filler, HXTCombine and conforming transition in isolation."""

from hashlib import sha256
from itertools import chain
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from ..errors import PrepError
from .field_hex_transition import audit_solid, conform_cells
from .hybrid_cad_ownership import certify_boundary_aliases
from .gmsh_quality import inspect_mesh_quality


_ARITY = {15: 1, 1: 2, 2: 3, 3: 4, 4: 4, 5: 8, 7: 5, 140: 4}


def _elements(model, dimension, tag):
    types, ids, connections = model.mesh.getElements(dimension, tag)
    blocks = {}
    for typ, tags, conn in zip(map(int, types), ids, connections):
        if typ not in _ARITY:
            raise ValueError(f"Unrecognized Gmsh family {typ}")
        rows = np.asarray(conn).reshape(-1, _ARITY[typ])
        blocks[typ] = (list(map(int, tags)), [tuple(map(int, row)) for row in rows])
    return blocks


def _signature(blocks):
    """Keep all original element IDs, oriented connectivity and CAD classifications."""
    cert = {}
    for (dim, entity, typ), (ids, rows) in sorted(blocks.items()):
        records = sorted(zip(ids, rows))
        values = np.asarray([(tag, *row) for tag, row in records], dtype="<u8")
        cert[f"{dim}/{entity}/{typ}"] = {"count": len(ids), "sha256": sha256(values.tobytes()).hexdigest()}
    return cert


def _inventory(model, dimensions):
    return {(dim, tag, typ): block for dim in dimensions for _, tag in model.getEntities(dim)
            for typ, block in _elements(model, dim, tag).items()}


def _flux(faces, nodes):
    """Oriented surface-volume integral; bilinear quads average the two diagonals."""
    origin = np.mean(list(nodes.values()), axis=0)
    grouped = {3: [], 4: []}
    for face in faces:
        grouped[len(face)].append([nodes[i] for i in face])
    volume = 0.
    for size, elements in grouped.items():
        if not elements:
            continue
        p = np.asarray(elements) - origin
        tilings = ((0, 1, 2),) if size == 3 else ((0, 1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 3))
        for a, b, c in tilings:
            volume += np.einsum("ij,ij->i", p[:, a], np.cross(p[:, b], p[:, c])).sum() / (6 if size == 3 else 12)
    return float(volume)


def _build(gmsh, source, destination, request, size):
    gmsh.clear()
    model = gmsh.model
    model.add("field-hex")
    model.occ.importShapes(str(source), highestDimOnly=False)
    model.occ.synchronize()
    solids = model.getEntities(3)
    if len(solids) != 1:
        raise PrepError("single_solid_required", "Field-aligned meshing requires a single closed CAD solid")
    aliases = certify_boundary_aliases(gmsh, solids, True)
    solid = solids[0][1]
    cad_volume = model.occ.getMass(3, solid)
    if not math.isfinite(cad_volume) or cad_volume <= 0:
        raise ValueError("The OCC solid has no positive finite volume")
    for name, value in {"Mesh.MeshSizeMax": size, "Mesh.MeshSizeMin": size,
                        "Mesh.Algorithm": 6, "Mesh.Algorithm3D": 9, "Mesh.Recombine3DAll": 1,
                        "Mesh.Smoothing": 1, "Mesh.RandomSeed": 1, "Mesh.ElementOrder": 1,
                        "Mesh.SaveAll": 1, "Mesh.Renumber": 0, "Mesh.MshFileVersion": 4.1, "Mesh.Binary": 0,
                        "Mesh.MaxNumThreads1D": 1, "Mesh.MaxNumThreads2D": 1, "Mesh.MaxNumThreads3D": 1}.items():
        gmsh.option.setNumber(name, value)
    try:
        model.mesh.generate(3)
    except Exception as error:  # The native Python SDK raises plain Exception for meshing errors.
        raise ValueError(f"Gmsh field fill failed: {error}") from error
    # Gmsh 4.15.2's Filler writes one SP record per inserted front point.
    # Some thin/coarse domains admit none and rely on native tet recombination.
    debug_view = Path("new_points.pos")
    inserted = None
    if debug_view.is_file():
        with debug_view.open(encoding="ascii") as lines:
            inserted = sum(line.startswith("SP(") for line in lines)
    cad_blocks = _inventory(model, (0, 1, 2))
    if {key[1] for key in cad_blocks if key[0] == 2} != {tag for _, tag in model.getBoundary(solids, oriented=False)}:
        raise ValueError("The field fill did not mesh every original CAD face")
    original_skin = list(chain.from_iterable(rows for (dim, _, _), (_, rows) in cad_blocks.items() if dim == 2))
    cad_signature = _signature(cad_blocks)
    raw = _elements(model, 3, solid)
    if not raw.get(5):
        raise ValueError("The native HXT combination selected no hexahedron")
    tags, xyz, _ = model.mesh.getNodes()
    nodes = {int(tag): tuple(point) for tag, point in zip(tags, np.asarray(xyz).reshape(-1, 3))}
    added_nodes = {}
    next_tag = max(nodes) + 1

    def add(point):
        nonlocal next_tag
        tag = next_tag
        next_tag += 1
        added_nodes[tag] = nodes[tag] = tuple(point)
        return tag

    cells, statistics = conform_cells(nodes, {typ: rows for typ, (_, rows) in raw.items()}, add,
                                     minimum_sj=request["min_scaled_jacobian"],
                                     minimum_tet_sicn=request["min_tet_sicn"])
    if not cells.get(5):
        raise ValueError("The conforming transition retained no hexahedron")
    used = {node for rows in cells.values() for row in rows for node in row}
    if used != nodes.keys():
        raise ValueError("Orphaned or missing geometric node in the conforming mesh")
    face_audit, exterior = audit_solid(cells, original_skin)
    shell_volume = _flux(exterior, nodes)
    model.mesh.removeElements(3, solid)
    if added_nodes:
        model.mesh.addNodes(3, solid, list(added_nodes), list(chain.from_iterable(added_nodes.values())))
    for typ, rows in cells.items():
        if rows:
            model.mesh.addElementsByType(solid, typ, [], list(chain.from_iterable(rows)))
    group = model.addPhysicalGroup(3, [solid])
    model.setPhysicalName(3, group, "CAD solid")
    amount = inspect_mesh_quality(gmsh, cad_volumes={solid: cad_volume})
    quality = {}
    for family, row in amount["by_type"].items():
        if row["invalid_element_ids"]:
            raise ValueError(f"Invalid {family} geometry in {len(row['invalid_element_ids'])} cells")
        if family not in {"tet4", "hex8", "pyramid5"}:
            continue
        if row["min_scaled_jacobian"] < request["min_scaled_jacobian"] or (
                family == "tet4" and row["min_sicn"] < request["min_tet_sicn"]):
            raise ValueError(f"{family} quality below requested floor: SJ {row['min_scaled_jacobian']:.6g}, SICN {row['min_sicn']:.6g}")
        quality[family] = {"count": row["count"], "minimum_scaled_jacobian": row["min_scaled_jacobian"],
                           "minimum_sdk_scaled_jacobian": row["min_sdk_scaled_jacobian"],
                           "minimum_sicn": row["min_sicn"], "minimum_determinant": row["min_det_jacobian"],
                           "volume": row["measure"], "max_edge_aspect_ratio": row["max_edge_aspect_ratio"],
                           "max_face_skewness": row["max_face_skewness"], "min_dihedral_degrees": row["min_dihedral_degrees"]}
    volume = amount["by_volume"][str(solid)]
    if not math.isclose(volume["mesh_volume"], shell_volume, rel_tol=1e-8):
        raise ValueError(f"Integrated mesh volume differs from its oriented CAD surface flux: {volume['mesh_volume']}, {shell_volume}")
    if volume["relative_error"] > request["relative_volume_tolerance"]:
        raise ValueError(f"CAD volume error {volume['relative_error']:.6g} exceeds tolerance")
    all_blocks = _inventory(model, (0, 1, 2, 3))
    if _signature({key: block for key, block in all_blocks.items() if key[0] < 3}) != cad_signature:
        raise ValueError("Transition changed an original CAD point, curve or surface element")
    signature = _signature(all_blocks)
    output = destination / "mesh.msh"
    gmsh.write(str(output))
    gmsh.clear()
    gmsh.open(str(output))
    if _signature(_inventory(model, (0, 1, 2, 3))) != signature:
        raise ValueError("Gmsh MSH reopen changed an entity tag, element ID or oriented connectivity")
    reopened_tags, reopened_xyz, _ = model.mesh.getNodes()
    restored = {int(i): p for i, p in zip(reopened_tags, np.asarray(reopened_xyz).reshape(-1, 3))}
    if restored.keys() != nodes.keys() or any(any(abs(a-b) > 8*math.ulp(b) for a, b in zip(restored[i], p)) for i, p in nodes.items()):
        raise ValueError("Gmsh MSH reopen changed node numbers or coordinates")
    statistics.update(hex_volume_fraction=quality["hex8"]["volume"]/volume["mesh_volume"], effective_size=size,
                      native_field_inserted_points=inserted, engine="gmsh_rtree_hxt_combine")
    return {"source_boundary_aliases": aliases, "field_backend": "gmsh_rtree_hxt_combine", "backend_version": gmsh.__version__,
            "ok": True, "face_audit": face_audit, "core_audit": statistics, "quality": quality, "solid": solid,
            "cad_element_signature": cad_signature, "volume_element_signature": {
                k: value for k, value in signature.items() if k.startswith("3/")},
            "cad_volume": cad_volume, "faceted_volume": shell_volume, "mesh_volume": volume["mesh_volume"],
            "sdk_reopen_verified": True, "fallback_reason": None}


def run(source, destination, request):
    import gmsh
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        attempts = []
        for scale in (1., .8, .64, .5):
            size = scale * request["mesh_size"]
            started = time.monotonic()
            try:
                report = _build(gmsh, source, destination, request, size)
            except (ValueError, RuntimeError) as exc:
                attempts.append({"size": size, "reason": str(exc), "seconds": time.monotonic() - started})
                continue
            attempts.append({"size": size, "accepted": True, "seconds": time.monotonic() - started})
            report["core_audit"]["attempts"] = attempts
            return report
        raise ValueError("Field/HXT candidates exhausted: " + " | ".join(a["reason"] for a in attempts))
    finally:
        gmsh.finalize()


def main():
    source, destination, settings = (Path(arg).resolve() for arg in sys.argv[1:])
    # The native filler unconditionally writes a debug view "new_points.pos".
    # Keep its entire working directory private and remove it before publication.
    from tempfile import TemporaryDirectory
    try:
        previous = Path.cwd()
        with TemporaryDirectory(prefix=".gmsh-", dir=destination) as scratch:
            try:
                os.chdir(scratch)
                result = run(source, destination, json.loads(settings.read_text(encoding="utf-8")))
            finally:
                os.chdir(previous)
    except Exception as error:
        result = {"ok": False, "error": str(error), "error_code": getattr(error, "code", "field_hex")}
    (destination / "report.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
