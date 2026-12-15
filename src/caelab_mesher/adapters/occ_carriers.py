"""OCC carrier sampling, sizing and projection witnesses for first-order meshes."""
import math

import numpy as np

from ..errors import MesherError
from ..reconstruction.dimensionless_core import sizing_envelope
from ..reconstruction.mesh_controls import MeshControls


def acute_sectors(model, support):
    """Prove a convex incident sector using exact straight CAD rays on a plane."""
    result = []
    for face in support["planes"]:
        incident = {}
        for edge in map(abs, support["trims"][face]):
            if edge not in support["lines"]:
                continue
            a, b = support["edges"][edge]
            for origin, end in ((a, b), (b, a)):
                delta = np.subtract(support["vertices"][end], support["vertices"][origin])
                length = np.linalg.norm(delta)
                incident.setdefault(origin, []).append((edge, delta/length, length))
        for vertex, rays in incident.items():
            if len(rays) != 2:
                continue
            (left, u, a), (right, v, b) = rays
            angle = math.atan2(np.linalg.norm(np.cross(u, v)), u @ v)
            if not 0 < angle < math.asin(.025):
                continue
            # Distinguish the material sector from the reflex side of a hole.
            origin = support["vertices"][vertex]
            step = min(a, b)*(u+v)/100
            if model.isInside(2, face, origin+step) and not model.isInside(2, face, origin-step):
                result.append({"vertex": vertex, "face": face, "edges": [left, right], "angle": angle})
    return result


def grade_acute_traces(model, sectors, fixed=()):
    """Balance the first two straight intervals before triangulating a thin fan.

    With equal first radii r and next radius R, the sine rule gives
    r/R = sin(beta)/sin(beta+theta) for the first *free* angle beta.
    Aim above the floor by a quarter of the sector aperture. This is a
    proposal only. All unconstrained corners still undergo the raw check.
    """
    if not sectors:
        return
    model.mesh.generate(1)
    proposals = {}
    for sector in sectors:
        theta = sector["angle"]
        beta = math.asin(.025) + theta/4
        fraction = math.sin(beta)/math.sin(beta+theta)
        vertex = sector["vertex"]
        origin = model.mesh.getNodes(0, vertex)[0][0]
        for edge in sector["edges"]:
            if edge in fixed:
                continue
            rows = model.mesh.getElementsByType(1, edge)[1].reshape(-1, 2)
            if len(rows) < 2:
                continue
            if rows[0, 0] != origin:
                rows = rows[::-1, ::-1]
            start, end = (model.mesh.getNode(i)[0] for i in (origin, rows[1, 1]))
            node = int(rows[0, 1])
            proposals.setdefault(node, []).append((edge, start + fraction*(end-start)))
    for node, candidates in proposals.items():
        if len(candidates) == 1:
            edge, p = candidates[0]
            model.mesh.setNode(node, p, model.getParametrization(1, edge, p))


def samples(model, dim, tag):
    """Deterministic regular probes, excluding UV box points outside a trim."""
    lo, hi = model.getParametrizationBounds(dim, tag)
    if dim == 1:
        params = np.linspace(lo[0], hi[0], 65)
    else:
        grids = [np.linspace(a, b, 9) for a, b in zip(lo, hi)]
        uv = np.array(np.meshgrid(*grids)).reshape(2, -1).T
        params = np.array([p for p in uv if model.isInside(2, tag, p, True)]).ravel()
    if not len(params):
        return np.empty((0, 3)), 0.
    points = model.getValue(dim, tag, params).reshape(-1, 3)
    # At a collapsed chart endpoint use the adjacent regular section. The
    # generated fan is checked independently against the physical support.
    if dim == 2:
        uv = params.reshape(-1, 2)
        regular = np.all((uv > lo) & (uv < hi), axis=1)
        params = uv[regular].ravel()
    curvature = model.getCurvature(dim, tag, params) if len(params) else []
    return points, float(np.median(np.abs(curvature))) if len(curvature) else 0.


def _size_constraints(support, sizing, curvature, controls):
    h = sizing["h_max_rel"]
    caps, floors, slopes, sources = {}, {}, {}, {}

    def cone(dim, tag, cap, slope, width=0.):
        if cap < h:
            sources.setdefault((cap, slope, width), set()).add((dim, tag))

    def constrain(dim, tag, cap, floor, slope):
        key = dim, tag
        caps[key] = min(cap, caps.get(key, h))
        floors[key] = max(floor, floors.get(key, sizing["h_min_rel"] or 0.))
        slopes[key] = min(slope, slopes.get(key, slope))
        if caps[key] < floors[key]:
            raise MesherError("invalid_request", "Infeasible CAD sizing bounds",
                              {"dimension": dim, "tag": tag, "minimum": floors[key], "cap": caps[key]})
        if dim:
            for child in support[("vertices", "edges", "trims", "regions")[dim]][tag]:
                constrain(dim-1, abs(child), cap, floor, slope)

    for spec in controls.entity_sizing:
        slope = spec.gradation or sizing["gradation"]
        for tag in spec.entity_tags:
            constrain(spec.dimension, tag, spec.h_max_rel, spec.h_min_rel or 0., slope)
            # The field inside a volume uses the callback. Continue its cap
            # across each boundary patch into the neighbouring regions.
            faces = support["regions"][tag] if spec.dimension == 3 else [tag]
            for face in faces:
                cone(2, abs(face), spec.h_max_rel, slope)

    applied = support.get("applied_controls")
    limits = {}
    for (dim, tag), k in curvature.items():
        key = dim, tag
        local_turn, chord, requested = controls.curvature_limits(sizing["deviation_over_h"], key)
        limits[f"{dim}:{tag}"] = {"turn_rad": local_turn, "chord_over_h": chord,
                                  "requested_turn_rad": requested}
        cap = sizing_envelope(h, curvature=float(f"{k*support['diameter']:.10g}"),
                              epsilon=h*chord, theta_max=local_turn,
                              h_min=None if applied is not None else sizing["h_min_rel"])
        slope = slopes.get(key, sizing["gradation"])
        constrain(dim, tag, cap, 0., slope)
        cone(dim, tag, cap, slope)

    if applied is not None:
        applied["curvature"] = limits
        applied["entity_sizing"] = [s.to_dict() for s in controls.entity_sizing]
        applied["entity_min_rel"] = {f"{d}:{t}": v for (d, t), v in floors.items() if v}
        applied["entity_gradation"] = {f"{d}:{t}": v for (d, t), v in slopes.items()}
        for washer in applied["washers"]:
            edge = washer["edge_tag"]
            cap = caps[1, edge]
            limit = limits[f"1:{edge}"]
            spec = controls.washers[washer["control_index"]]
            try:
                count = spec.resolved_divisions(washer["radius_rel"], cap, limit["turn_rad"],
                                                limit["chord_over_h"])
            except ValueError as exc:
                raise MesherError("invalid_request", str(exc), {"edge": edge}) from exc
            washer["circumferential_divisions"] = count
            applied["edge_divisions"][edge]["divisions"] = count
            width = washer["width_rel"]
            floor = floors.get((1, edge), sizing["h_min_rel"] or 0.)
            target = max(floor, min(cap, width/washer["layers"]))
            slope = slopes.get((1, edge), sizing["gradation"])
            washer["target_rel"] = target
            cone(1, edge, target, slope, width)
    return caps, floors, sources


def configure_sizing(gmsh, support, sizing, curvature, controls=None):
    """Apply the same normalized constraints to polygonal and OCC charts."""
    h = sizing["h_max_rel"]
    controls = controls or MeshControls()
    global_turn, _, _ = controls.curvature_limits(sizing["deviation_over_h"])
    caps, floors, sources = _size_constraints(support, sizing, curvature, controls)
    fields = gmsh.model.mesh.field
    cones = []
    for (cap, slope, width), entities in sorted(sources.items()):
        distance = fields.add("Distance")
        for d, name in ((1, "CurvesList"), (2, "SurfacesList")):
            tags = sorted(t for dim, t in entities if d == dim)
            if tags:
                fields.setNumbers(distance, name, tags)
        if width:
            # Resolve the constant-size annulus with at least one distance
            # sample per radial step along each circumference.
            loops = support["applied_controls"]["washers"]
            radius = max(w["radius_rel"] for w in loops if (1, w["edge_tag"]) in entities)
            fields.setNumber(distance, "Sampling", max(100, math.ceil(2*math.pi*radius/cap)))
        cone = fields.add("Threshold")
        for option, value in (("InField", distance), ("SizeMin", cap),
                              ("SizeMax", h), ("DistMin", width),
                              ("DistMax", width+(h-cap)/slope)):
            fields.setNumber(cone, option, value)
        cones.append(cone)
    support["min_cap_rel"] = min([h, *caps.values(), *(key[0] for key in sources)])
    support["entity_caps_rel"] = {f"{d}:{t}": value for (d, t), value in caps.items()}
    # Two dyadic levels below a regular cap. At rank loss terminate the
    # smooth curvature estimate at the local floor, without a point sink.
    lower = max(sizing["h_min_rel"] or 0., support["min_cap_rel"]/4)
    singular = set()
    seams = set()
    for face, uses in support["trims"].items():
        if set(map(abs, uses)).intersection(support["collapsed"]):
            singular.add((2, face))
            seams.update(e for e in uses if e > 0 and -e in uses)
            for edge in map(abs, uses):
                singular.add((1, edge))
                singular.update((0, v) for v in support["edges"][edge])
    if cones:
        field = fields.add("Min")
        fields.setNumbers(field, "FieldsList", cones)
        fields.setAsBackgroundMesh(field)
    gmsh.option.setNumber("Mesh.MeshSizeMin", lower)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", math.ceil(math.tau/global_turn) if curvature else 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)

    def local_size(dim, tag, x, y, z, lc):
        key = dim, tag
        cap = caps.get(key, h)
        floor = floors.get(key, 0.)
        if key not in singular:
            return max(floor, min(cap, lc))
        # Reserve one dyadic level for the smooth lift and its paired
        # seam. Physical rims keep their independent chord sizing.
        target = cap/2 if dim == 2 or (dim == 1 and tag in seams) else cap
        return max(floor, min(target, max(lc, cap/4)))

    gmsh.model.mesh.setSizeCallback(local_size)
    return lower


def _project(model, tag, points):
    projected, uv = model.getClosestPoint(2, tag, points.ravel())
    # Some OCC builds return valid projections with empty (all zero)
    # parameter pairs. Recover the parameters before any normal/trim query.
    if not np.any(uv):
        uv = model.getParametrization(2, tag, projected)
    return projected.reshape(-1, 3), uv


def face_normals(model, tag, triangles):
    """Project every triangle independently. OCC returns a UV pair per centroid."""
    centers = triangles.mean(axis=1)
    projected, uv = _project(model, tag, centers)
    if model.isInside(2, tag, uv, True) != len(centers):
        raise ValueError(f"Projected triangle centroid outside CAD trim on face {tag}")
    normals = model.getNormal(tag, uv).reshape(-1, 3)
    if not np.isfinite(normals).all() or np.any(np.linalg.norm(normals, axis=1) == 0):
        raise ValueError(f"Undefined oriented CAD normal on face {tag}")
    return normals, projected


def oriented_triangles(model, tag, rows, nodes):
    xyz = np.asarray([[nodes[i] for i in row] for row in rows])
    normals, _ = face_normals(model, tag, xyz)
    areas = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    signed = np.sum(areas*normals, axis=1)
    if not np.isfinite(signed).all() or np.any(signed == 0):
        raise ValueError(f"Singular projected triangle on face {tag}")
    # Only the parameterization convention may be reversed as a whole.
    # A mixed sign is a fold or inconsistent connectivity, never a convention.
    if np.all(signed < 0):
        return rows[:, [0, *range(rows.shape[1]-1, 0, -1)]]
    if np.any(signed < 0):
        raise ValueError(f"Inconsistent CAD orientation on face {tag}")
    return rows


def projection_witnesses(model, nodes, support):
    """Keep verification data out of the public report. Recheck serialized points against it."""
    edges, faces = {}, {}
    for tag in support["edges"]:
        if tag in support["collapsed"]:
            continue
        lines = model.mesh.getElementsByType(1, tag)[1].reshape(-1, 2)
        if not len(lines):
            raise ValueError(f"Missing trace on CAD curve {tag}")
        chain = np.r_[lines[:, 0], lines[-1, 1]]
        xyz = np.array([nodes[i] for i in chain])
        lo, hi = model.getParametrizationBounds(1, tag)
        # The two occurrences of a periodic seam point must receive distinct parameters.
        interior = model.getParametrization(1, tag, xyz[1:-1].ravel()) if len(chain) > 2 else []
        t = np.r_[lo, interior, hi]
        if not np.all(np.diff(t) > 0):
            raise ValueError(f"Nonmonotone CAD parameters on curve {tag}")
        mid = (t[1:]+t[:-1])/2
        values = model.getValue(1, tag, t).reshape(-1, 3)
        midpoint = model.getValue(1, tag, mid).reshape(-1, 3)
        tangents = model.getDerivative(1, tag, mid).reshape(-1, 3)
        # Transfinite traces override the size field. Reject a prescribed
        # spacing that contradicts an explicit turning constraint.
        applied = support.get("applied_controls", {})
        limit = applied.get("curvature", {}).get(f"1:{tag}", {}).get("requested_turn_rad")
        inferred = tag in support.get("hybrid", {}).get("edge_divisions", {})
        if limit is not None and (tag in applied["edge_divisions"] or inferred):
            derivatives = model.getDerivative(1, tag, t).reshape(-1, 3)
            a, b = derivatives[:-1], derivatives[1:]
            angles = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a*b).sum(axis=1))
            # Account for the angular resolution of projected endpoints.
            if not np.isfinite(angles).all() or angles.max() > limit + 1e-7:
                if tag not in applied["edge_divisions"]:
                    raise ValueError(f"Sweep divisions exceed requested turning angle on curve {tag}")
                raise MesherError("invalid_request", "Fixed divisions exceed requested turning angle",
                                  {"edge": tag, "turn_rad": limit})
        edges[tag] = {"chain": chain.tolist(), "points": values.tolist(),
                      "tangents": tangents.tolist(), "midpoints": midpoint.tolist()}
    for tag in support["areas"]:
        for kind in (2, 3):
            rows = model.mesh.getElementsByType(kind, tag)[1].reshape(-1, kind+1)
            if not len(rows):
                continue
            ids = np.unique(rows)
            points = np.array([nodes[i] for i in ids])
            projected, uv = _project(model, tag, points)
            if model.isInside(2, tag, uv, True) != len(ids):
                raise ValueError(f"Projected mesh vertex outside CAD trim on face {tag}")
            patch = np.array([[nodes[i] for i in row] for row in rows])
            normals, centers = face_normals(model, tag, patch)
            faces[f"{tag}:{kind}"] = {"ids": ids.tolist(), "points": projected.tolist(),
                                      "normals": normals.tolist(), "centers": centers.tolist()}
    return {"edges": edges, "faces": faces}
