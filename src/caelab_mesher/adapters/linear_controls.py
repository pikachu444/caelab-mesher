"""Resolve declarative constraints on the original conformal CAD before changing charts."""
from itertools import combinations
import math

import numpy as np

from ..errors import MesherError


def _circle(model, tag, norm):
    """Fit a plane, then a circle in that plane. Require closure and one full turn."""
    lo, hi = model.getParametrizationBounds(1, tag)
    points = model.getValue(1, tag, np.linspace(lo[0], hi[0], 65)).reshape(-1, 3)
    p = norm.normalize(points)
    x = p[:-1]-p[:-1].mean(axis=0)
    _, _, axes = np.linalg.svd(x, full_matrices=False)
    uv = x @ axes[:2].T
    design = np.column_stack((2*uv, np.ones(len(uv))))
    fit, _, rank, _ = np.linalg.lstsq(design, (uv**2).sum(axis=1), rcond=None)
    radii = np.linalg.norm(uv-fit[:2], axis=1)
    radius = radii.mean()
    if (rank != 3 or radius <= 0 or np.linalg.norm(p[0]-p[-1]) >= 1e-5*radius
            or abs(x @ axes[2]).max() >= 1e-5*radius or abs(radii-radius).max() >= 1e-5*radius
            or abs(model.occ.getMass(1, tag)/norm.diameter - 2*math.pi*radius) >= 1e-5*radius):
        return None
    return float(f"{radius:.10g}")


def _creases(model, support, threshold):
    """Maximum sampled normal turn between distinct incident faces in each region."""
    incident = {}
    for face, trims in support["trims"].items():
        for edge in set(map(abs, trims)):
            incident.setdefault(edge, set()).add(face)
    result = []
    for edge, faces in incident.items():
        if len(faces) < 2 or edge in support["collapsed"]:
            continue
        lo, hi = model.getParametrizationBounds(1, edge)
        points = model.getValue(1, edge, np.linspace(lo[0], hi[0], 11)[1:-1])
        normals = {}
        for face in faces:
            uv = model.getParametrization(2, face, points)
            n = model.getNormal(face, uv).reshape(-1, 3)
            if not np.isfinite(n).all() or np.any(np.linalg.norm(n, axis=1) == 0):
                raise ValueError(f"Undefined crease normal on face {face}")
            normals[face] = n
        for shell in support["regions"].values():
            uses = [f for f in shell if abs(f) in faces]
            for a, b in combinations(uses, 2):
                u, v = np.sign(a)*normals[abs(a)], np.sign(b)*normals[abs(b)]
                angle = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u*v).sum(axis=1))
                if round(math.degrees(angle.max()), 9) >= threshold:
                    result.append(edge)
    return sorted(set(result))


def resolve_controls(model, support, norm, controls):
    """One transfinite constraint per physical trace, including matched washer rims."""
    entities = [support[name] for name in ("vertices", "edges", "trims", "regions")]

    def check(dim, tag):
        if tag not in entities[dim]:
            raise MesherError("invalid_request", "Unknown CAD entity", {"dimension": dim, "tag": tag})

    def seed(tag, n, distribution, bias, length):
        if tag in seeds or tag in support["collapsed"]:
            raise MesherError("invalid_request", "Conflicting or collapsed CAD trace", {"edge": tag})
        # A matched automatic washer reserves the edge until sizing has
        # propagated all face and region caps to its trace.
        if n is not None and not 1 <= n < 2**31-1:
            raise MesherError("invalid_request", "Division count outside SDK range", {"edge": tag})
        seeds[tag] = {"divisions": n, "distribution": distribution, "bias": bias, "arc_length_rel": length}

    seeds, washers = {}, []
    applied = {"edge_divisions": seeds, "washers": washers}
    for spec in controls.entity_sizing + controls.curvature:
        for tag in spec.entity_tags or ():
            check(spec.dimension, tag)
    for spec in controls.edge_divisions:
        for tag in spec.edge_tags:
            check(1, tag)
            length = model.occ.getMass(1, tag)/norm.diameter
            n = spec.divisions
            if n is None:
                intervals = length/spec.h_rel
                if not math.isfinite(intervals):
                    raise MesherError("invalid_request", "Nonfinite edge interval count", {"edge": tag})
                n = max(1, round(intervals))
            seed(tag, n, spec.distribution, spec.bias, length)
    for index, spec in enumerate(controls.washers):
        for tag in spec.edge_tags or support["edges"]:
            check(1, tag)
            if tag in support["collapsed"] or tag in support["lines"]:
                radius = None
            else:
                radius = _circle(model, tag, norm)
            if radius is None:
                if spec.edge_tags:
                    raise MesherError("invalid_request", "Expected a closed circular CAD edge", {"edge": tag})
                continue
            if ((spec.min_radius_rel is not None and radius < spec.min_radius_rel)
                    or (spec.max_radius_rel is not None and radius > spec.max_radius_rel)):
                continue
            seed(tag, spec.circumferential_divisions, "uniform", 1., model.occ.getMass(1, tag)/norm.diameter)
            washers.append({"control_index": index, "edge_tag": tag, "radius_rel": radius,
                            "circumferential_divisions": spec.circumferential_divisions,
                            "layers": spec.layers, "width_over_radius": spec.width_over_radius,
                            "width_rel": radius*spec.width_over_radius,
                            "incident_faces": sorted(f for f, uses in support["trims"].items()
                                                     if tag in map(abs, uses))})
    protection = controls.protection
    if protection:
        for dim, tag in protection.locked_entities:
            check(dim, tag)
        applied["protection"] = {**protection.to_dict(), "crease_edges":
                                 _creases(model, support, protection.feature_angle_deg)}
    support["applied_controls"] = applied


def apply_seeds(model, support):
    seeds = support.get("applied_controls", {}).get("edge_divisions", {})
    for tag, spec in seeds.items():
        distribution = "Bump" if spec["distribution"] == "bump" else "Progression"
        model.mesh.setTransfiniteCurve(tag, spec["divisions"]+1, distribution, spec["bias"])
    protection = support.get("applied_controls", {}).get("protection", {})
    locked = {tag for dim, tag in protection.get("locked_entities", ()) if dim == 1}
    return set(seeds).union(locked, protection.get("crease_edges", ()))
