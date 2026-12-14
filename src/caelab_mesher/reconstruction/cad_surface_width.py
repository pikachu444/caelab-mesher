"""Bounded quality-driven size bounds for thin original CAD faces.

A long thin face can receive skinny boundary triangles even when its curves
are nearly straight. Curvature sizing alone then has no reason to subdivide
them. Use the diagnosed face's 2A/P width as a local size hint and retain the
user's global maximum and the native curvature restrictions. This is a retry,
not a certificate: the complete surface and volume still require their audit.
"""
from __future__ import annotations

import math
import numpy as np

from .tet_seed_repair import diagnose_seed_boundary, measure_curve_discretization


def plan_surface_width_retry(topology, arrays, size, *, minimum_sicn=.08,
                             locked_edge_ids=(), maximum_intervals=4096,
                             maximum_deficient_facets=128):
    if not math.isfinite(size) or size <= 0:
        raise ValueError("The maximum mesh size must be finite and positive")
    if type(maximum_intervals) is not int or not 1 <= maximum_intervals <= 4096:
        raise ValueError("The width retry interval budget must be in [1,4096]")
    if type(maximum_deficient_facets) is not int or not 1 <= maximum_deficient_facets <= 128:
        raise ValueError("The width retry deficient-facet budget must be in [1,128]")
    diagnosis = diagnose_seed_boundary(arrays, minimum_sicn)
    plan = dict(kind="surface_width", eligible=False, diagnosis=diagnosis, maximum_size=float(size),
                width_factor=4., maximum_intervals=maximum_intervals,
                maximum_deficient_facets=maximum_deficient_facets, source_boundary_changed=True,
                cad_geometry_modified=False, native_curvature_restrictions_retained=True,
                reason="No bounded thin-face sizing retry is available")
    faces = diagnosis["face_ids"]
    if not 1 <= diagnosis["deficient_facets"] <= maximum_deficient_facets or not 1 <= len(faces) <= 8:
        return plan
    if any(i >= len(topology.complete.faces) for i in faces):
        raise ValueError("A diagnosed surface owner is outside the original CAD")
    bounds, edge_bounds = [], {}
    for i in faces:
        face = topology.complete.faces[i]
        edge_ids = sorted({topology.original_edges[e] for e in face.edges})
        lengths = [float(topology.complete.edges[k].mass) for k in edge_ids]
        area, perimeter = float(face.mass), sum(lengths)
        if (not math.isfinite(area) or area <= 0 or not all(math.isfinite(v) and v >= 0 for v in lengths)
                or not perimeter > 0):
            raise ValueError("A diagnosed CAD face has invalid area or boundary length")
        width = 2*area/perimeter
        maximum = min(float(size), 4*width)
        if not 0 < maximum < size:
            plan["reason"] = "A diagnosed face is not thin relative to the requested maximum size"
            return plan
        bounds.append(dict(face_id=i, original_area=area, original_perimeter=perimeter,
                           face_width=width, maximum_size=maximum))
        for k in edge_ids:
            edge_bounds[k] = min(edge_bounds.get(k, math.inf), maximum)
    prescribed = {i for i in edge_bounds if topology.complete.edges[i].partition is not None
                  and len(topology.complete.edges[i].partition)}
    if len(edge_bounds) > 64 or set(edge_bounds).intersection(locked_edge_ids) or prescribed:
        plan["reason"] = "The width retry exceeds its local edge scope or intersects a locked curve"
        return plan
    count = sum(max(1, math.ceil(float(topology.complete.edges[k].mass)/h)) for k, h in edge_bounds.items())
    if count > maximum_intervals:
        plan.update(estimated_intervals=count, reason="Thin-face sizing exceeds the bounded curve interval estimate")
        return plan
    plan.update(eligible=True, reason="Diagnosed thin-face width bounds are available; full mesh audit is required",
                face_size_bounds=bounds, affected_edge_ids=sorted(edge_bounds),
                edge_size_bounds={str(k): h for k, h in sorted(edge_bounds.items())},
                original_edge_lengths={str(k): float(topology.complete.edges[k].mass) for k in edge_bounds},
                estimated_intervals=count)
    return plan


def apply_surface_width_plan(topology, plan):
    if plan.get("kind") != "surface_width" or plan.get("eligible") is not True:
        raise ValueError("No eligible thin-face sizing retry")
    updates = []
    for bound in plan["face_size_bounds"]:
        i = bound["face_id"]
        if type(i) is not int or not 0 <= i < len(topology.complete.faces):
            raise ValueError("A retry face is outside the source CAD")
        face = topology.complete.faces[i]
        perimeter = sum(float(e.mass) for e in dict.fromkeys(face.edges))
        if (not math.isclose(float(face.mass), bound["original_area"], rel_tol=1e-12, abs_tol=1e-12)
                or not math.isclose(perimeter, bound["original_perimeter"], rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError("The width retry does not match the original CAD face")
        updates.append((face, bound["maximum_size"], float(face.maxh)))
    for key, maximum in plan["edge_size_bounds"].items():
        i = int(key)
        if not 0 <= i < len(topology.complete.edges):
            raise ValueError("A retry curve is outside the source CAD")
        edge = topology.complete.edges[i]
        if not math.isclose(float(edge.mass), plan["original_edge_lengths"][key], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("The width retry does not match the original CAD curve")
        updates.append((edge, maximum, float(edge.maxh)))
    if any(not math.isfinite(h) or not 0 < h <= plan["maximum_size"] for _, h, _ in updates):
        raise ValueError("Invalid thin-face mesh-size bound")
    try:
        for entity, maximum, previous in updates:
            entity.maxh = min(maximum, previous)
        topology.rebuild()
    except Exception:
        for entity, _, previous in updates:
            entity.maxh = previous
        topology.rebuild()
        raise


def measure_width_retry_curves(topology, arrays, plan):
    """Check actual owned native segments; report unavailable CAD samples honestly.

    Native size hints do not replace any CAD parameter or vertex. CAD models
    whose tolerated curve endpoints differ from their shared vertex can fail
    strict parameter recovery. Keep that observation separate from the direct
    parameter-editing retry, which still requires exact recovery before edits.
    """
    points = np.asarray(arrays["points"])
    edges, owners = np.asarray(arrays["boundary_edges"]), np.asarray(arrays["boundary_edge_ids"])
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu"
            or owners.shape != (len(edges),) or owners.dtype.kind not in "iu"
            or len(edges) and (edges.min() < 0 or edges.max() >= len(points))):
        raise ValueError("Invalid native CAD curve mesh")
    result = {}
    for edge_id in plan["affected_edge_ids"]:
        rows = edges[owners == edge_id]
        if not len(rows):
            if float(topology.complete.edges[edge_id].mass) > 0:
                raise ValueError("A source CAD curve is missing from the native retry")
            result[str(edge_id)] = dict(intervals=0, degenerate_unmeshed_curve=True)
            continue
        if len(np.unique(np.sort(rows, axis=1), axis=0)) != len(rows) or np.any(rows[:, 0] == rows[:, 1]):
            raise ValueError("Duplicate or degenerate native CAD curve segment")
        nodes, counts = np.unique(rows, return_counts=True)
        if np.any(counts > 2) or np.count_nonzero(counts == 1) not in (0, 2):
            raise ValueError("The native CAD curve mesh is not a chain or closed loop")
        neighbors = {int(node): [] for node in nodes}
        for a, b in rows:
            neighbors[int(a)].append(int(b)); neighbors[int(b)].append(int(a))
        reached, pending = set(), [int(nodes[0])]
        while pending:
            node = pending.pop()
            if node not in reached:
                reached.add(node); pending.extend(neighbors[node])
        if len(reached) != len(nodes):
            raise ValueError("Disconnected segments on an original CAD curve")
        maximum = float(np.linalg.norm(points[rows[:, 1]]-points[rows[:, 0]], axis=1).max())
        if maximum > plan["maximum_size"]*(1+1e-10):
            raise ValueError("A native curve chord exceeds the user's maximum size")
        observation = dict(intervals=len(rows), maximum_native_chord_mm=maximum,
                           native_curve_id=int(edge_id), complete_connected_native_chain=True)
        try:
            observation.update(measure_curve_discretization(topology, arrays, [edge_id])[str(edge_id)])
            observation["exact_cad_parameter_recovery"] = True
        except ValueError as error:
            observation.update(exact_cad_parameter_recovery=False,
                               parameter_recovery_unavailable_reason=str(error))
        result[str(edge_id)] = observation
    return result
