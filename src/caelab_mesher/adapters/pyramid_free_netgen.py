"""Isolated stock Netgen worker for a single-solid tetrahedral seed."""

import argparse
from hashlib import sha256
import json
import math
import os
import re
from pathlib import Path

from ..reconstruction.worker_limits import arm_worker_limits

if __name__ == "__main__":
    arm_worker_limits()

import numpy as np

from ..reconstruction.cad_mesh_pipeline import CadTopology, read_netgen_mesh
from ..reconstruction.cad_feature_sizing import preserve_trimmed_features
from ..reconstruction.cad_solid_domain import select_single_solid_domain, validate_seed_domain
from ..reconstruction.cad_surface_width import (
    apply_surface_width_plan, measure_width_retry_curves, plan_surface_width_retry,
)
from ..reconstruction.tet_seed_repair import (
    apply_edge_retry_plan, measure_curve_discretization, plan_boundary_edge_retry, plan_tangent_edge_retry,
)


def seed_version(netgen):
    """Read the native build identifier even when the package omits __version__."""
    value = getattr(netgen, "__version__", None) or getattr(
        getattr(netgen, "config", None), "version", None
    )
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing Netgen build identifier")
    return value


def summarize_netgen_log(path):
    """Report native observations; a last face is not itself a failed face."""
    face_pattern = re.compile(r"Face (\d+) / (\d+) \(([^)]+)\)")
    last_face = None
    surface_errors = []
    reason = ""
    last_line = ""
    with path.open(encoding="utf8", errors="replace") as stream:
        for raw in stream:
            line = raw.strip()
            if not line:
                continue
            last_line = line[-600:]
            face = face_pattern.fullmatch(line)
            if face:
                last_face = dict(number=int(face[1]), total=int(face[2]), projection=face[3])
            elif "Problem in Surface mesh generation" in line and last_face is not None:
                surface_errors.append(last_face["number"])
            elif ("failed with error:" in line or "OCC-Triangulation could not be built" in line
                  or line.startswith("Fatal Python error:")):
                reason = last_line
    return dict(last_reported_face=last_face, surface_error_faces=sorted(set(surface_errors)),
                kernel_message=reason or last_line)


def _save_seed(destination, arrays):
    """Publish the complete archive; interrupted writes keep their pending name."""
    pending = destination.with_name(destination.name + ".pending")
    try:
        with pending.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


def _save_plan(destination, plan):
    path = destination.with_suffix(".plan.json")
    pending = path.with_suffix(".json.pending")
    with pending.open("x", encoding="utf8") as stream:
        json.dump(plan, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def _seed_metadata(arrays, topology, source_sha256, version, plan=None):
    arrays.update(hexahedra=np.empty((0, 8), int), wedges=np.empty((0, 6), int), pyramids=np.empty((0, 5), int),
                  netgen_version=np.asarray(version), source_sha256=np.asarray(source_sha256),
                  cad_face_areas=np.asarray([face.mass for face in topology.complete.faces]),
                  cad_body_volumes=np.asarray([solid.mass for solid in topology.complete.solids]))
    if hasattr(topology, "solid_domain_selection"):
        arrays["cad_domain_selection"] = np.asarray(json.dumps(topology.solid_domain_selection, allow_nan=False))
    if plan is not None:
        arrays["seed_retry_plan"] = np.asarray(json.dumps(plan, allow_nan=False))
    return arrays


def _parametric_patch_error(face, points, triangles, uv):
    xyz = points[np.asarray(triangles)]
    parameters = np.asarray(uv)
    physical = np.concatenate((xyz.mean(1), ((xyz[:, (0, 1, 2)]+xyz[:, (1, 2, 0)])/2).reshape(-1, 3)))
    samples = np.concatenate((parameters.mean(1), ((parameters[:, (0, 1, 2)]+parameters[:, (1, 2, 0)])/2).reshape(-1, 2)))
    exact = np.array([tuple(face.surf.Value(float(u), float(v))) for u, v in samples])
    errors = np.linalg.norm(exact-physical, axis=1)
    return dict(centroid_deviations_mm=errors[:2].tolist(), edge_midpoint_deviations_mm=errors[2:].tolist(),
                sampled_maximum_mm=float(errors.max()),
                scope="Linear interpolation versus exact CAD at matching UV samples; not a closest-point or continuous maximum")


def _boundary_quality_gate(surface, diagnosis, *, defer=False):
    """Permit a bounded closed candidate only for a later explicit tolerance audit."""
    count = diagnosis["deficient_facets_after"]
    if not count:
        return None
    if not defer:
        raise ValueError("The repaired surface still precludes the unchanged Tet SICN floor")
    minimum = diagnosis["minimum_fixed_facet_bound"]
    if count > 128 or not math.isfinite(minimum) or minimum <= 0:
        raise ValueError("The deficient surface exceeds the bounded deferred-quality seed contract")
    triangles = surface["triangles"]
    edges = triangles[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2)
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    winding = np.bincount(inverse, weights=np.where(edges[:, 0] < edges[:, 1], 1, -1))
    if np.any(counts != 2) or np.any(winding != 0):
        raise ValueError("Cannot defer quality for an open or inconsistently directed surface")
    return dict(deficient_facets=int(count), minimum_fixed_facet_bound=float(minimum),
                maximum_deficient_facets=128, closed_oriented_skin=True,
                final_parent_quality_and_geometry_audit_required=True,
                source_CAD_geometry_modified=False,
                reason="Explicit tolerance may repair the completed Tet seed; this candidate is not accepted yet")


def _junction_seed(topology, destination, size, source_sha256, version, plan, *, defer_boundary_quality=False):
    """Keep staged surface/volume checkpoints around the bounded repairs."""
    from netgen.meshing import Element2D, ElementId2D, MeshingStep
    from ..reconstruction.cad_surface_quality import canonical_oriented_triangles, repair_surface_diagonals
    from ..reconstruction.tet_seed_smoothing import repair_seed_interior

    options = dict(maxh=size, grading=.3, curvaturesafety=2, segmentsperedge=1, quad_dominated=False)
    plan["checkpoints"] = []

    def checkpoint(label, arrays, uv=None):
        path = destination.with_name(destination.stem+"-"+label+".npz")
        saved = _seed_metadata(dict(arrays), topology, source_sha256, version, plan)
        if uv is not None:
            saved["surface_uv"] = np.asarray(uv)
        _save_seed(path, saved)
        plan["checkpoints"].append(path.name)
        _save_plan(destination, plan)
        print(f"Completed boundary retry checkpoint: {path.name}", flush=True)

    mesh = topology.geometry.GenerateMesh(perfstepsend=MeshingStep.MESHSURFACE, **options)
    before, uv = read_netgen_mesh(mesh, topology)
    checkpoint("surface-before", before, uv)
    triangles, parameters, swaps = repair_surface_diagonals(
        before["points"], before["triangles"], before["face_ids"], before["boundary_edges"], np.asarray(uv))
    descriptors = [int(element.index) for element in mesh.Elements2D()]
    for change in swaps["changes"]:
        if len({descriptors[i] for i in change["triangle_indices"]}) != 1:
            raise ValueError("A proposed surface exchange crosses native face descriptors")
        face = topology.complete.faces[change["face_id"]]
        change["before_cad_sampling"] = _parametric_patch_error(face, before["points"], change["old_triangles"], change["old_uv"])
        change["after_cad_sampling"] = _parametric_patch_error(face, before["points"], change["new_triangles"], change["new_uv"])
    changed = np.flatnonzero(np.any(triangles != before["triangles"], axis=1))
    for index in changed:
        mesh.DeleteSurfaceElement(ElementId2D(int(index)))
    for index in changed:
        mesh.Add(Element2D(descriptors[index], list(map(int, triangles[index]+1)), uv=parameters[index].tolist()))
    if len(changed):
        mesh.Compress()
    surface, surface_uv = read_netgen_mesh(mesh, topology)
    if (not np.array_equal(before["points"], surface["points"])
            or not np.array_equal(before["boundary_edges"], surface["boundary_edges"])
            or not np.array_equal(before["boundary_edge_ids"], surface["boundary_edge_ids"])
            or not np.array_equal(canonical_oriented_triangles(triangles, before["face_ids"]),
                                  canonical_oriented_triangles(surface["triangles"], surface["face_ids"]))):
        raise ValueError("Native surface update did not preserve the proposed oriented CAD-owned mesh")
    plan["surface_repair"] = swaps
    plan["actual_curve_discretization"] = (measure_width_retry_curves(topology, surface, plan)
        if plan.get("kind") == "surface_width" else
        measure_curve_discretization(topology, surface, plan["affected_edge_ids"]))
    checkpoint("surface-after", surface, surface_uv)
    deferred = _boundary_quality_gate(surface, swaps, defer=defer_boundary_quality)
    if deferred is not None:
        plan["boundary_quality_deferred"] = deferred
        _save_plan(destination, plan)
    # The public MESHSURFACE enum is the final surface-optimization stage (4).
    # Stage 5 fills the volume without rerunning or undoing the repaired skin.
    mesh = topology.geometry.GenerateMesh(mesh=mesh, perfstepsstart=int(MeshingStep.MESHSURFACE)+1, **options)
    arrays, _ = read_netgen_mesh(mesh, topology)
    preserved = dict(boundary_coordinates_unchanged=np.array_equal(surface["points"], arrays["points"][:len(surface["points"])]),
                     oriented_owned_triangles_unchanged=np.array_equal(
                         canonical_oriented_triangles(surface["triangles"], surface["face_ids"]),
                         canonical_oriented_triangles(arrays["triangles"], arrays["face_ids"])),
                     oriented_curve_segments_unchanged=np.array_equal(surface["boundary_edges"], arrays["boundary_edges"]),
                     curve_ownership_unchanged=np.array_equal(surface["boundary_edge_ids"], arrays["boundary_edge_ids"]))
    plan["volume_fill_preservation"] = preserved
    checkpoint("volume", arrays)
    if not all(preserved.values()):
        raise ValueError("Volume generation changed the repaired oriented boundary; its checkpoint is retained")
    arrays["points"], smoothing = repair_seed_interior(arrays["points"], arrays["tetrahedra"], arrays["triangles"])
    plan["interior_smoothing"] = smoothing
    checkpoint("smoothed", arrays)
    return arrays


def write_seed(source, destination, size, *, feature_sizing=False, repair_seed=None, repair_kind="tangent",
               defer_boundary_quality=False):
    import netgen
    from netgen.meshing import SetMessageImportance
    from pyngcore import SetNumThreads

    if not math.isfinite(size) or size <= 0:
        raise ValueError("Netgen target size must be finite and positive (mm)")
    if destination.exists():
        raise FileExistsError(destination)
    if repair_kind not in {"tangent", "boundary", "cavity"} or (repair_kind in {"boundary", "cavity"} and repair_seed is None):
        raise ValueError("A boundary or cavity retry requires a completed seed")
    if type(defer_boundary_quality) is not bool or (defer_boundary_quality and
            (repair_kind != "boundary" or repair_seed is None)):
        raise ValueError("Deferred boundary quality requires an explicit boundary retry")
    source_sha256 = sha256(source.read_bytes()).hexdigest()
    if repair_seed is not None:
        with np.load(repair_seed, allow_pickle=False) as original:
            if "source_sha256" not in original or str(original["source_sha256"]) != source_sha256:
                raise ValueError("Retry requires a Tet seed from these exact original CAD bytes")
    SetNumThreads(1)
    SetMessageImportance(4)
    print("Reading CAD topology", flush=True)
    topology = select_single_solid_domain(CadTopology({"path": str(source), "dimension": 3}))
    if repair_seed is not None:
        with np.load(repair_seed, allow_pickle=False) as original:
            validate_seed_domain(topology, original)
    excluded = topology.solid_domain_selection["excluded_lower_dimensional_entities"]
    if any(excluded.values()):
        print("Selected the original single solid; independent lower-dimensional context retained in provenance: "
              + json.dumps(excluded, sort_keys=True), flush=True)
    if repair_kind == "cavity":
        from ..reconstruction.tet_topology_repair import repair_three_to_two

        with np.load(repair_seed, allow_pickle=False) as original:
            arrays = {key: original[key] for key in original}
        old = arrays["tetrahedra"]
        if (arrays["cad_body_volumes"].shape != (1,) or arrays["body_ids"].shape != (len(old),)
                or np.any(arrays["body_ids"] != 0)):
            raise ValueError("Cavity retry requires one complete original CAD body")
        cells, plan = repair_three_to_two(arrays["points"], old, arrays["triangles"])
        _save_plan(destination, plan)
        if np.array_equal(cells, old):
            raise ValueError("No improving fixed-boundary three-to-two cavity was found")
        arrays.update(tetrahedra=cells, body_ids=np.zeros(len(cells), dtype=arrays["body_ids"].dtype),
                      seed_retry_plan=np.asarray(json.dumps(plan, allow_nan=False)))
        _save_seed(destination, arrays)
        print("Published a boundary-preserving three-to-two Tet seed retry", flush=True)
        return
    if feature_sizing:
        sizing = preserve_trimmed_features(topology, size)
        print(f"Trim sizing applied to {len(sizing['edge_size_bounds'])} CAD edges. "
              f"Unsampled curve IDs: {sizing['unsampled_curve_edge_ids']}", flush=True)
    retry_plan = None
    if repair_seed is not None:
        with np.load(repair_seed, allow_pickle=False) as original:
            planner = plan_boundary_edge_retry if repair_kind == "boundary" else plan_tangent_edge_retry
            retry_plan = planner(topology, original, size)
            if repair_kind == "boundary" and not retry_plan.get("eligible"):
                previous = retry_plan
                retry_plan = plan_surface_width_retry(topology, original, size)
                retry_plan["previous_boundary_diagnosis"] = previous
        # Keep the diagnosis even when there is no eligible local retry.
        _save_plan(destination, retry_plan)
        print(retry_plan["reason"], flush=True)
        if retry_plan.get("kind") == "surface_width":
            apply_surface_width_plan(topology, retry_plan)
        else:
            apply_edge_retry_plan(topology, retry_plan)
    print("Generating Netgen mesh", flush=True)
    if retry_plan is not None and retry_plan.get("kind") in {"junction", "surface_width"}:
        arrays = _junction_seed(topology, destination, size, source_sha256, seed_version(netgen), retry_plan,
                                defer_boundary_quality=defer_boundary_quality)
    else:
        mesh = topology.geometry.GenerateMesh(
            maxh=size, grading=0.3, curvaturesafety=2, segmentsperedge=1, quad_dominated=False
        )
        arrays, _ = read_netgen_mesh(mesh, topology)
    # The shared reader accepts only Tri3 skin, Tet4 volume and linear CAD edges.
    _seed_metadata(arrays, topology, source_sha256, seed_version(netgen), retry_plan)
    # A finished Tet seed is an expensive reusable result, even if the later
    # mixed-element audit rejects it. Publish only a complete archive.
    _save_seed(destination, arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("size", type=float)
    parser.add_argument("--feature-sizing", action="store_true")
    parser.add_argument("--repair-seed", type=Path,
                        help="Repair a completed seed from the same CAD using the selected bounded method")
    parser.add_argument("--repair-kind", choices=("tangent", "boundary", "cavity"), default="tangent")
    parser.add_argument("--defer-boundary-quality", action="store_true",
                        help="Keep a bounded closed boundary candidate for a subsequent explicit tolerance audit")
    args = parser.parse_args()
    write_seed(args.source, args.destination, args.size, feature_sizing=args.feature_sizing,
               repair_seed=args.repair_seed, repair_kind=args.repair_kind,
               defer_boundary_quality=args.defer_boundary_quality)
