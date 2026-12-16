"""OCC carrier sampling, sizing and projection witnesses for first-order meshes."""
import math
from itertools import combinations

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


def transverse_pitch(support, shell):
    """Spacing on a complete family of transverse paths between disjoint caps."""
    seeds = support.get("applied_controls", {}).get("edge_divisions", {})
    if not seeds:
        return None
    rims = [{abs(e) for e in support["trims"][abs(f)]} for f in shell]
    edges = set.union(*rims)
    fixed = edges & seeds.keys()
    if not fixed or any(seeds[e]["distribution"] != "uniform" for e in fixed):
        return None
    ends = support["edges"]
    vertices = {v for e in edges for v in ends[e]}
    if vertices != {v for e in fixed for v in ends[e]}:
        return None
    # More than one transverse direction may have been prescribed. Each
    # cap pair must still account for every vertex and every off-rim edge.
    bases = [(rim, {v for e in rim for v in ends[e]}) for rim in rims]
    pitches = []
    for (a, left), (b, right) in combinations(
            (item for item in bases if 2*len(item[1]) == len(vertices)), 2):
        links = edges-a-b
        if left & right or len(links) != len(left) or not links <= fixed:
            continue
        if ({v for e in links for v in ends[e]} == vertices
                and all(len(set(ends[e]) & left) == 1 for e in links)):
            pitches.extend(seeds[e]["arc_length_rel"]/seeds[e]["divisions"] for e in links)
    return min(pitches, default=None)


def _cylindrical_grids(model, support, caps, sources, sizing, controls):
    """On regular cylinders sample curvature across, not along, the rulings."""
    if (not support["regions"] or sizing["h_min_rel"] or controls.entity_sizing or controls.washers
            or controls.protection or support["collapsed"]):
        return
    fixed = support.get("applied_controls", {}).get("edge_divisions", {})
    lines = set(support["lines"])
    grids = {}
    for face, trims in support["trims"].items():
        if (len(trims) != 4 or support["loop_counts"][face] != 1
                or model.getType(2, face) != "Cylinder"):
            continue
        edges = set(map(abs, trims))
        arcs, links = edges-lines, edges & lines
        if (len(arcs) != 2 or not links or edges & fixed.keys()
                or any(model.getType(1, e) != "Circle" for e in arcs)):
            continue
        cap = caps[2, face]
        lengths = {e: model.occ.getMass(1, e) for e in edges}
        if (max(lengths[e] for e in arcs) > (1+1e-7)*min(lengths[e] for e in arcs)
                or min(lengths[e] for e in links) < 4*cap):
            continue
        count = max(math.ceil(round(lengths[e]/caps[1, e], 8)) for e in arcs)
        span = min(lengths[e] for e in arcs)/count
        # Along a ruling the normal curvature vanishes. Match the
        # near-wall volume pitch, bounding triangle aspect as well.
        pitch = min(3*span, sizing["h_max_rel"])
        layers = max(math.ceil(round(lengths[e]/pitch, 8)) for e in links)
        grids[face] = arcs, links, count, layers
    # A trace has exactly one discretization. Leave incompatible neighbours
    # on the original isotropic field before mutating any SDK constraints.
    proposals = {}
    for arcs, links, count, layers in grids.values():
        for edges, n in ((arcs, count), (links, layers)):
            for e in edges:
                proposals.setdefault(e, set()).add(n)
    grids = {f: grid for f, grid in grids.items()
             if all(len(proposals[e]) == 1 for e in grid[0] | grid[1])}
    if not grids:
        return
    # The small circumferential spacing is installed explicitly on the
    # cylinder. Grade into the volume from the two rims, not every ruling.
    for entities in sources.values():
        entities.difference_update((2, f) for f in grids)
    for face, (arcs, links, count, layers) in grids.items():
        # A volume point too far behind a narrow triangle produces a
        # small solid angle even when its SICN is acceptable.
        wall = min(3*caps[2, face], sizing["h_max_rel"])
        if wall < sizing["h_max_rel"]:
            sources.setdefault((wall, sizing["gradation"], 0.), set()).add((2, face))
        for edge in arcs:
            model.mesh.setTransfiniteCurve(edge, count+1)
        for edge in links:
            model.mesh.setTransfiniteCurve(edge, layers+1)
        if len(links) == 2:
            model.mesh.setTransfiniteSurface(face, "AlternateLeft")
    support["ruled_grids"] = {f: [n, m] for f, (_, _, n, m) in grids.items()}


def periodic_grids(gmsh, support):
    """Close each periodic strip on the very same physical seam chain."""
    model = gmsh.model
    mesh = model.mesh
    for face, (count, layers) in support.get("ruled_grids", {}).items():
        uses = support["trims"][face]
        seams = [e for e in uses if e > 0 and -e in uses]
        if not seams:
            continue
        gmsh.option.setNumber("Mesh.MeshOnlyEmpty", 1)
        mesh.generate(1)
        seam, = seams
        segments = mesh.getElementsByType(1, seam)[1].reshape(-1, 2)
        column = np.r_[segments[:, 0], segments[-1, 1]]
        rims = {rows[0, 0]: rows[:, 0] for e in sorted(set(map(abs, uses))-{seam})
                for rows in [mesh.getElementsByType(1, e)[1].reshape(-1, 2)]}
        bottom, top = rims[column[0]], rims[column[-1]]
        if len(column) != layers+1 or len(bottom) != count or len(top) != count:
            raise ValueError("Incompatible periodic grid divisions")
        a, b = (np.array([mesh.getNode(i)[0] for i in rim]) for rim in (bottom, top))
        if (a[1]-a[0]) @ (b[1]-b[0]) < 0:
            top = np.r_[top[0], top[:0:-1]]
            b = np.r_[b[:1], b[:0:-1]]
        grid = np.empty((layers+1, count+1), int)
        grid[0, :-1], grid[-1, :-1] = bottom, top
        grid[:, 0] = grid[:, -1] = column
        start = int(mesh.getMaxNodeTag())+1
        ids = np.arange(start, start+(layers-1)*(count-1))
        grid[1:-1, 1:-1] = ids.reshape(layers-1, count-1)
        p = np.linspace(a[1:], b[1:], layers+1)[1:-1].reshape(-1, 3)
        p, uv = _project(model, face, p)
        mesh.addNodes(2, face, ids, p.ravel(), uv)
        quads = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), -1).reshape(-1, 4)
        tris = quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
        tags, xyz, _ = mesh.getNodes()
        tris = oriented_triangles(model, face, tris, dict(zip(tags, xyz.reshape(-1, 3))))
        mesh.addElementsByType(face, 2, [], tris.ravel())


def configure_sizing(gmsh, support, sizing, curvature, controls=None, *, targets=None):
    """Apply the same normalized constraints to polygonal and OCC charts."""
    h = sizing["h_max_rel"]
    controls = controls or MeshControls()
    global_turn, _, _ = controls.curvature_limits(sizing["deviation_over_h"])
    caps, floors, sources = _size_constraints(support, sizing, curvature, controls)
    targets = {} if targets is None else targets
    _cylindrical_grids(gmsh.model, support, caps, sources, sizing, controls)
    # A prescribed short interval resolves a transverse feature. Propagate
    # its spacing through the incident material, retaining the original
    # entity caps as the independent denominators for CAD verification.
    if support["regions"]:
        for region, shell in support["regions"].items():
            faces = {abs(f) for f in shell}
            edges = {abs(e) for f in faces for e in support["trims"][f]}
            interval = transverse_pitch(support, shell)
            # A product with matching transverse constraints on both ends
            # has a persistent gap. An isolated trim seed is local only.
            if interval:
                pitch = min(2*interval, h)
                for dim, tags in ((1, edges), (2, faces), (3, [region])):
                    for tag in tags:
                        targets[dim, tag] = min(pitch, targets.get((dim, tag), h))
    support["min_cap_rel"] = min([h, *caps.values(), *(key[0] for key in sources)])
    support["entity_caps_rel"] = {f"{d}:{t}": value for (d, t), value in caps.items()}
    if not caps and not sources and not targets:
        # apply_seeds installs the transfinite counts separately. Without a
        # sizing field, keep Gmsh's boundary interpolation and uniform bounds.
        return h

    fields = gmsh.model.mesh.field
    cones = []
    for (cap, slope, width), entities in sorted(sources.items()):
        if not entities:
            continue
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
    # Two dyadic levels below a regular cap. At rank loss terminate the
    # smooth curvature estimate at the local floor, without a point sink.
    lower = max(sizing["h_min_rel"] or 0., min([support["min_cap_rel"], *targets.values()])/4)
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
        cap = min(caps.get(key, h), targets.get(key, h))
        floor = floors.get(key, 0.)
        if key not in singular:
            return max(floor, min(cap, lc))
        # Reserve one dyadic level for the smooth lift and its paired
        # seam. Physical rims keep their independent chord sizing.
        target = cap/2 if dim == 2 or (dim == 1 and tag in seams) else cap
        return max(floor, min(target, max(lc, cap/4)))

    gmsh.model.mesh.setSizeCallback(local_size)
    return lower


def seed_regular_sheet(model, support, targets):
    """Pair opposite arc lengths on a free four-sided curved chart."""
    from ..reconstruction.sweep_topology import four_sides

    face, = support["areas"]
    sides = four_sides(support, face)
    if not sides or any(len(side) != 1 for side in sides):
        return
    # Exclude reflex and near-degenerate corners before prescribing a
    # tensor chart. Compare oriented tangents in the local tangent plane.
    turns = []
    for prev, curr in zip(sides[-1:]+sides[:-1], sides):
        tangents = []
        for edge, end in ((prev[0], 1), (curr[0], 0)):
            bounds = model.getParametrizationBounds(1, abs(edge))
            param = bounds[end if edge > 0 else 1-end]
            tangent = model.getDerivative(1, abs(edge), param)*np.sign(edge)
            length = np.linalg.norm(tangent)
            if not length:
                return
            tangents.append(tangent/length)
        corner = model.getValue(1, abs(edge), param)
        uv = model.getParametrization(2, face, corner)
        turns.append(np.cross(*tangents) @ model.getNormal(face, uv))
    if not (min(turns) > .25 or max(turns) < -.25):
        return
    lengths = [model.occ.getMass(1, abs(side[0])) for side in sides]
    if any(max(a, b) > 4*min(a, b) for a, b in zip(lengths[:2], lengths[2:])):
        return
    caps = support["entity_caps_rel"]
    for a, b in zip(sides[:2], sides[2:]):
        pair = (abs(a[0]), abs(b[0]))
        counts = []
        for e in pair:
            cap = min(caps[f"1:{e}"], targets.get((1, e), math.inf))
            counts.append(round(round(model.occ.getMass(1, e)/cap, 8)))
        for e in pair:
            model.mesh.setTransfiniteCurve(e, max(1, *counts)+1)
    model.mesh.setTransfiniteSurface(face, "AlternateLeft")


def surface_feedback(model, support, sizing, targets, fixed):
    """Measure the provisional linear skin in the unit-diameter chart.

    A chord's sag is second order in its span. Reduce only the failing
    carrier and its shared traces, then remesh before any volume fill.
    Original-CAD and serialized checks remain authoritative.
    """
    tags, xyz, _ = model.mesh.getNodes()
    order = np.argsort(tags)
    tags, xyz = tags[order], xyz.reshape(-1, 3)[order]
    caps = support["entity_caps_rel"]
    applied = support.get("applied_controls", {})
    corrections = {}
    for dim, entities, flat in ((1, support["edges"], support["lines"]),
                                (2, support["trims"], support["planes"])):
        for tag in sorted(entities.keys()-set(flat)):
            if dim == 1 and (tag in fixed or tag in support["collapsed"]):
                continue
            rows = model.mesh.getElementsByType(dim, tag)[1].reshape(-1, dim+1)
            if not len(rows):
                continue
            mean = xyz[np.searchsorted(tags, rows)].mean(axis=1)
            projected = model.getClosestPoint(dim, tag, mean.ravel())[0].reshape(-1, 3)
            key = f"{dim}:{tag}"
            chord = applied.get("curvature", {}).get(key, {}).get("chord_over_h", sizing["deviation_over_h"])
            ratio = np.linalg.norm(projected-mean, axis=1).max() / (caps[key]*chord)
            if ratio <= 1:
                continue
            # Half-octave reductions avoid transferring small SDK
            # triangulation differences into every incident arc count.
            level = max(1, math.ceil(math.log2(ratio)))
            pitch = min(targets.get((dim, tag), caps[key]), caps[key]) * 2.**(-level/2)
            # The field callback enforces the requested floor even on retry.
            corrections[dim, tag] = float(pitch)
            if dim == 2:
                for edge in map(abs, entities[tag]):
                    if edge not in fixed:
                        corrections[1, edge] = min(pitch, corrections.get((1, edge), math.inf))
    for key, pitch in corrections.items():
        targets[key] = min(pitch, targets.get(key, math.inf))
    if corrections:
        support.setdefault("surface_refinements", []).append(
            {f"{d}:{t}": float(targets[d, t]) for d, t in corrections})
    return bool(corrections)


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
        inferred = (tag in support.get("hybrid", {}).get("edge_divisions", {})
                    or tag in support.get("tet_edge_divisions", {}))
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


def validate_sheet_incidence(model, support):
    """Certify an edge-connected complex of strictly convex planar polygons.

    Only CAD identity establishes incidence. A separating plane for each
    pair proves that the polygons meet nowhere beyond the declared feature.
    Several sheets may use the same edge, with no two-sided manifold rule.
    """
    faces = support["trims"]
    if set(faces) != set(support["planes"]) or set(support["edges"]) != set(support["lines"]):
        raise ValueError("Multi-patch sheets require planar faces and straight trims")
    # The normalized polygonal chart rounds to at least nine decimals.
    # Leave room for rounding both sides of every separating plane.
    tol = 4e-9
    origin = np.asarray(next(iter(support["vertices"].values())))
    points = {v: (np.asarray(p)-origin)/support["diameter"] for v, p in support["vertices"].items()}
    if set(points) != {abs(v) for pair in support["edges"].values() for v in pair}:
        raise ValueError("Unowned sheet vertex")
    owners = {edge: set() for edge in support["edges"]}
    polygons = {}
    for face, trims in faces.items():
        edges = list(map(abs, trims))
        if len(set(edges)) != len(trims) or len(edges) < 3 or support["loop_counts"][face] != 1:
            raise ValueError("Multi-patch sheets require one simple loop per face")
        ends = np.array([[abs(v) for v in support["edges"][e]] for e in edges])
        ids, degree = np.unique(ends, return_counts=True)
        if ends.shape != (len(edges), 2) or np.any(degree != 2):
            raise ValueError("Broken sheet boundary loop")
        xyz = np.array([points[i] for i in ids])
        normal = np.asarray(support["normals"][face])
        if not np.all(np.abs((xyz-xyz[0]) @ normal) <= tol):
            raise ValueError("Nonplanar sheet boundary")
        directions = []
        for e, (a, b) in zip(edges, ends):
            owners[e].add(face)
            direction = points[b]-points[a]
            length = np.linalg.norm(direction)
            if length <= tol:
                raise ValueError("Collapsed sheet edge")
            directions.append(direction/length)
            # Every edge must be an exposed edge of the entire convex hull.
            other = xyz[(ids != a) & (ids != b)]
            side = (other-points[a]) @ np.cross(normal, directions[-1])
            if not (np.all(side > tol) or np.all(side < -tol)):
                raise ValueError("Sheet faces must be strictly convex with unsplit sides")
        polygons[face] = set(edges), ids, xyz, normal, np.array(directions)

    neighbours = {face: set() for face in faces}
    for edge, incident in owners.items():
        if not incident or incident != set(model.getAdjacencies(1, edge)[0]):
            raise ValueError("Inconsistent sheet edge ownership")
        for face in incident:
            neighbours[face].update(incident)
    seen, pending = set(), {next(iter(faces))}
    while pending:
        face = pending.pop()
        seen.add(face)
        pending.update(neighbours[face]-seen)
    if seen != set(faces):
        raise ValueError("Disconnected sheets require shared CAD edges")

    for first, second in combinations(polygons.values(), 2):
        ea, ia, a, na, da = first
        eb, ib, b, nb, db = second
        common = set(ia) & set(ib)
        if len(common) > 1 and (len(common) != 2 or len(ea & eb) != 1):
            raise ValueError("Sheet contact must be one complete shared CAD edge")
        # Face normals, in-plane edge normals (coplanar case) and edge
        # cross products supply separating axes for convex polygons in 3D.
        axes = np.vstack((na, nb, np.cross(na, da), np.cross(nb, db),
                          np.cross(da[:, None], db).reshape(-1, 3)))
        if common:
            anchor = points[next(iter(common))]
            if len(common) == 2:
                u, v = common
                tangent = points[u]-points[v]
                tangent /= np.linalg.norm(tangent)
                axes -= (axes @ tangent)[:, None]*tangent
        lengths = np.linalg.norm(axes, axis=1)
        axes = axes[lengths > tol]/lengths[lengths > tol, None]
        if not common:
            pa, pb = a @ axes.T, b @ axes.T
            if np.any(pa.min(0) > pb.max(0)+tol) or np.any(pb.min(0) > pa.max(0)+tol):
                continue
        else:
            # Combine weak supports, then require a single strict separator
            # through the common vertex or edge for all remaining vertices.
            rays = np.vstack((a[~np.isin(ia, list(common))]-anchor,
                              anchor-b[~np.isin(ib, list(common))]))
            projections = axes @ rays.T
            axis = axes[projections.min(1) >= -tol].sum(0) - axes[projections.max(1) <= tol].sum(0)
            if len(common) == 2:
                axis -= (axis @ tangent)*tangent
            norm = np.linalg.norm(axis)
            if norm > tol and np.all(rays @ axis > tol*norm):
                continue
        raise ValueError("Overlapping or unimprinted sheet contact")
