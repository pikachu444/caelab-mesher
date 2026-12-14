"""Disposable SDK reader for portable pyramid-free mesh packages."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ..reconstruction.worker_limits import arm_worker_limits

if __name__ == "__main__":
    arm_worker_limits()

import gmsh
import numpy as np

from .pyramid_free_mesh import audit_reopened_model, refine_tetrahedral_model
from .pyramid_free_worker import checkpoint_seed, original_cad_reference
from .pyramid_free_provenance import read_seed_geometry_provenance, validate_seed_source
from .pyramid_free_package import FAMILIES, package_assets


def inspect_package(folder, output, *, coordinates=False, audit_only=False, staged=False):
    """Validate a complete saved package, optionally without a preview copy.

    ``audit_only`` retains every source, geometry, topology and quality check.
    It only suppresses the derived ``mesh.npz`` preview, which can be large.
    """
    folder, report, before = package_assets(folder)
    assets = {a.kind: Path(a.path) for a in before}
    binding = validate_seed_source(assets["seed"], assets["source"], record=report)
    geometry = read_seed_geometry_provenance(assets["seed"])
    if geometry != report.get("geometry_provenance"):
        raise ValueError("The saved geometry repair policy differs from its Tet seed")
    if report.get("storage_backend") == "chunked_msh41":
        from .pyramid_free_stream_inspect import expected_from_saved_seed, inspect_stream_mesh
        if staged:
            from .pyramid_free_stages import reconstruct as expected_from_saved_seed
        expected, reference, seed_volume, binding = expected_from_saved_seed(
            assets["seed"], assets["source"], record=report)
        values = np.load(output / "coordinates.npy", allow_pickle=False) if coordinates else None
        result = inspect_stream_mesh(assets["msh"], expected, reference, seed_volume,
                                     coordinates=values, output=None if audit_only else output, staged=staged,
                                     coordinate_path=output / "coordinates.npy" if coordinates else None)
        result["audit"]["source_binding"] = binding
        if geometry is not None:
            result["audit"]["geometry_provenance"] = geometry
        if package_assets(folder)[2] != before:
            raise ValueError("The package changed during the SDK inspection")
        if not result["ok"]:
            raise ValueError("The saved mesh no longer satisfies: " + ", ".join(result["audit"]["failed"]))
        if audit_only:
            result["audit_only"] = True
        return result
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        from .gmsh_volume_reference import read_receipt
        reference = original_cad_reference(assets["source"], volume_reference=read_receipt(assets["seed"], report))
        gmsh.model.add("saved-seed")
        if assets["seed"].suffix == ".npz":
            checkpoint_seed(assets["seed"])
        elif assets["seed"].suffix == ".msh":
            gmsh.open(str(assets["seed"]))
        else:
            raise ValueError("A saved Tet4 NPZ or MSH seed is required")
        face_counts = {tag: len(gmsh.model.mesh.getElementsByType(2, tag)[0])
                       for _, tag in gmsh.model.getEntities(2)}
        if len(face_counts) != reference["faces"]:
            raise ValueError("The saved seed does not retain every original CAD face")
        seed_info, skin = refine_tetrahedral_model(gmsh.model)
        curves = seed_info["oriented_curves"]
        boundary_ids = np.unique(np.concatenate([gmsh.model.mesh.getElementsByType(typ)[1] for typ in (2, 3)]))
        expected_ids, expected_xyz, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(expected_ids)
        expected_boundary = expected_xyz.reshape(-1, 3)[order][np.searchsorted(expected_ids[order], boundary_ids)]
        gmsh.clear()
        gmsh.open(str(assets["msh"]))
        solids = gmsh.model.getEntities(3)
        if len(solids) != 1:
            raise ValueError("Expected the complete single-solid mesh")
        node_ids, xyz, _ = gmsh.model.mesh.getNodes()
        ordering = np.argsort(node_ids)
        node_ids = node_ids[ordering]
        points = xyz.reshape(-1, 3)[ordering]
        if len(np.unique(node_ids)) != len(node_ids):
            raise ValueError("Duplicate saved node IDs")
        positions = np.searchsorted(node_ids, boundary_ids)
        if (np.any(positions >= len(node_ids)) or not np.array_equal(node_ids[positions], boundary_ids)
                or not np.array_equal(points[positions], expected_boundary)):
            raise ValueError("The saved mesh moved the original CAD boundary")
        if coordinates:
            values = np.load(output / "coordinates.npy", allow_pickle=False)
            if values.shape != points.shape or not np.isfinite(values).all():
                raise ValueError("Native coordinates are incomplete or nonfinite")
            for node, point in zip(node_ids, values):
                gmsh.model.mesh.setNode(int(node), point, [])
        audit = audit_reopened_model(gmsh.model, cad_volume=reference["volume"], source_face_counts=face_counts,
                                    expected_skin=skin, expected_curves=curves)
        audit["source_binding"] = binding
        if geometry is not None:
            audit["geometry_provenance"] = geometry
        if not audit["accepted"]:
            raise ValueError("The saved mesh no longer satisfies: " + ", ".join(audit["failed"]))
        if not coordinates:
            arrays = {"node_ids": node_ids.astype(np.int64), "points": points}
            used = np.zeros(len(node_ids), dtype=bool)
            all_ids = []
            for typ, name, _ in FAMILIES:
                ids, connectivity = gmsh.model.mesh.getElementsByType(typ)
                width = {4: 4, 5: 8, 6: 6}[typ]
                positions = np.searchsorted(node_ids, connectivity)
                arrays[name] = positions.reshape(-1, width).astype(np.int32 if len(node_ids) < 2**31 else np.int64)
                arrays[name + "_ids"] = ids.astype(np.int64)
                used[positions] = True
                all_ids.append(ids)
            if not used.all() or len(np.unique(np.concatenate(all_ids))) != sum(map(len, all_ids)):
                raise ValueError("Unused nodes or duplicate physical element IDs in saved MSH")
            for typ, name, width in ((2, "triangles", 3), (3, "quads", 4)):
                blocks, tags = [], []
                for _, tag in gmsh.model.getEntities(2):
                    ids, connectivity = gmsh.model.mesh.getElementsByType(typ, tag)
                    blocks.append(np.searchsorted(node_ids, connectivity).reshape(-1, width))
                    tags.append(np.full(len(ids), tag, dtype=np.int32))
                arrays[name] = np.concatenate(blocks).astype(np.int32 if len(node_ids) < 2**31 else np.int64)
                arrays[name + "_tags"] = np.concatenate(tags)
            if not audit_only:
                np.savez_compressed(output / "mesh.npz", **arrays)
        if package_assets(folder)[2] != before:
            raise ValueError("The package changed during the SDK inspection")
        result = {"ok": True, "audit": audit, "solid_tag": solids[0][1]}
        if audit_only:
            result["audit_only"] = True
        return result
    finally:
        gmsh.finalize()


def main():
    arm_worker_limits()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--coordinates", action="store_true")
    parser.add_argument("--staged", action="store_true", help="Use resource-limited child workers for large MSH streams")
    parser.add_argument("--audit-only", action="store_true",
                        help="Validate the complete package without creating a mesh.npz preview")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        result = inspect_package(args.folder, args.output, coordinates=args.coordinates,
                                 audit_only=args.audit_only, staged=args.staged)
    except Exception as error:
        result = {"ok": False, "error": str(error)}
    pending = args.output / "result.json.pending"
    with pending.open("w", encoding="utf8") as stream:
        json.dump(result, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(args.output / "result.json")
    raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
