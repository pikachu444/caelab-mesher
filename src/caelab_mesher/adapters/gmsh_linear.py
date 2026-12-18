"""Worker-only conformal generation on OCC supports and exact polygonal charts."""
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..errors import MesherError
from ..reconstruction.dimensionless_core import normalization, sizing_envelope
from ..reconstruction.mesh_complex import TetComplex
from ..reconstruction.mesh_controls import MeshControls
from ..reconstruction.tet_optimizer import optimize_complex
from .gmsh_quality import inspect_mesh_quality
from .gmsh_wedge import planar_wedges
from .linear_controls import apply_seeds, resolve_controls
from .occ_fans import mesh_fans
from .occ_layers import Layers
from .occ_sweep import build_hybrid, plan_sweeps
from .quadratic_elevation import ELEVATION, elevate
from .occ_carriers import (
    acute_sectors, configure_sizing, grade_acute_traces, oriented_triangles,
    periodic_grids, projection_witnesses, samples, seed_regular_sheet, surface_feedback,
    validate_sheet_incidence,
)


def _basis(p):
    """Orient by diameter-scale chords, resolving indistinguishable ties by CAD ID."""
    def longest(v):
        lengths = np.linalg.norm(v, axis=1)
        i = np.flatnonzero(lengths >= lengths.max() - 1e-10)[0]
        if lengths[i] <= 0:
            raise ValueError("Degenerate support frame")
        return v[i] / lengths[i]

    chords = p - p[0]
    first = longest(chords)
    third = longest(np.cross(first, chords))
    return np.stack((first, np.cross(third, first), third))


def _chart(model, dimension, sizing, controls=None, *, sweep=False):
    tags = [[int(t) for _, t in model.getEntities(d)] for d in range(4)]
    vertices, edges, faces, solids = tags
    if not faces or (dimension == 3 and not solids):
        raise ValueError("Missing CAD support for requested dimension")
    lines = [t for t in edges if model.getType(1, t) == "Line"]
    planes = [t for t in faces if model.getType(2, t) == "Plane"]

    def boundary(dim, tag):
        return [int(t) for _, t in model.getBoundary([(dim, tag)], combined=False, oriented=True)]

    links = {t: boundary(1, t) for t in edges}
    wires = {t: model.occ.getCurveLoops(t)[1] for t in faces}
    shells = {t: model.occ.getSurfaceLoops(t)[1] for t in solids}
    owners = {t: boundary(3, t) for t in solids}
    if solids and {abs(f) for uses in owners.values() for f in uses} != set(faces):
        raise ValueError("Unowned CAD surface")
    areas = [model.occ.getMass(2, t) for t in faces]
    centers = [model.occ.getCenterOfMass(2, t) for t in faces]
    normals = {t: model.getNormal(t, [0., 0.]).tolist() for t in planes}
    points = np.array([model.getValue(0, t, []) for t in vertices])
    # STEP round-tripping can leave a positive residual arc length on a
    # collapsed parameter line. Never classify an ordinary closed circle by size.
    collapsed = [t for t in edges if model.getType(1, t) == "Unknown" and len(set(links[t])) == 1]
    probes = [points.reshape(-1, 3)]
    curvature = {}
    for dim, tags, flat in ((1, edges, lines), (2, faces, planes)):
        for t in tags:
            if t in flat or (dim == 1 and t in collapsed):
                continue
            pts, curvature[dim, t] = samples(model, dim, t)
            probes.append(pts)
    norm = normalization(np.vstack(probes), areas=areas, centers=centers)
    # Remove sub-resolution import noise in *intrinsic*, unit-diameter space.
    # The restored nodes are checked against the original planes and measures.
    # Reserve at most a quarter of the carrier allowance for vertex rounding.
    allowance = min(1e-7, sizing["deviation_over_h"]) * sizing["h_max_rel"]
    if any(model.occ.getMass(1, t)/norm.diameter > allowance for t in collapsed):
        raise ValueError("Unresolved closed trace exceeds the CAD carrier allowance")
    if allowance <= 4*np.finfo(float).eps:
        raise ValueError("Insufficient coordinate precision for the requested carrier tolerance")
    decimals = max(9, math.ceil(-math.log10(allowance/4)))
    support = {"centroid": norm.centroid, "diameter": norm.diameter,
               "diameter_method": "sampled_occ_support" if curvature else "polyhedral_vertices",
               "lines": lines, "planes": planes, "collapsed": collapsed,
               "vertices": dict(zip(vertices, points.tolist())), "edges": links,
               "trims": {t: boundary(2, t) for t in faces},
               "loop_counts": {t: len(loops) for t, loops in wires.items()},
               "areas": dict(zip(faces, areas)), "centers": dict(zip(faces, centers)),
               "normals": normals, "regions": owners,
               "volumes": {t: model.occ.getMass(3, t) for t in solids}}
    if not solids and len(faces) > 1:
        validate_sheet_incidence(model, support)
    if sweep or controls:
        support["lengths_rel"] = {t: model.occ.getMass(1, t)/norm.diameter for t in edges}
    support["sectors"] = acute_sectors(model, support)
    if controls is not None:
        resolve_controls(model, support, norm, controls)
    if curvature:
        return norm, _basis(norm.normalize(np.vstack(probes))), support, curvature
    support["chart_decimals"] = decimals
    frame = _basis(norm.normalize(points))
    local = np.round(norm.normalize(points) @ frame.T, decimals=decimals)
    local[local == 0] = 0.
    model.add("polyhedral")
    geo = model.geo
    for t, point in zip(vertices, local):
        geo.addPoint(*point, tag=t)
    for t, ends in links.items():
        geo.addLine(*map(abs, ends), tag=t)
    # Synchronize the normalized support before the SDK fits plane charts.
    geo.synchronize()
    for t, loops in wires.items():
        boundaries = [geo.addCurveLoop(list(map(int, loop)), reorient=True) for loop in loops]
        geo.addPlaneSurface(boundaries, tag=t)
    if dimension == 3:
        for t, loops in shells.items():
            geo.addVolume([geo.addSurfaceLoop(list(map(int, loop))) for loop in loops], tag=t)
    geo.synchronize()
    return norm, frame, support, curvature


def _restore(model, source, norm, frame, support):
    """Retain original entity tags and physical CAD metadata on the exported MSH."""
    entities = []
    nodes = {}
    owners = {}
    for dim, tag in model.getEntities():
        ids, xyz, _ = model.mesh.getNodes(dim, tag)
        physical = norm.restore(xyz.reshape(-1, 3) @ frame)
        nodes.update(zip(ids, physical))
        owners.update((int(i), [dim, tag]) for i in ids)
        entities.append((dim, tag, ids, physical, model.mesh.getElements(dim, tag)))
    model.setCurrent(source)
    edges = {abs(e) for f in support.get("radial_faces", ()) for e in support["trims"][f]}
    vertices = {v for e in edges for v in support["edges"][e]}
    for dim, tag, ids, xyz, _ in entities:
        if len(ids):
            # Restore the exact trim before testing the adjacent UV domains.
            # Even sub-tolerance rounding can put a rim just outside a trim.
            if dim == 0 and tag in vertices:
                xyz[:] = model.getValue(0, tag, [])
            elif dim == 1 and tag in edges:
                xyz[:] = model.getClosestPoint(1, tag, xyz.ravel())[0].reshape(-1, 3)
            model.mesh.addNodes(dim, tag, ids, xyz.ravel())
    for dim, tag, _, _, (types, groups, connectivity) in entities:
        for typ, ids, conn in zip(types, groups, connectivity):
            if dim == 2:
                if typ not in (2, 3):
                    raise ValueError("Unexpected surface family")
                rows = conn.reshape(-1, int(typ)+1)
                oriented = oriented_triangles(model, tag, rows, nodes)
                conn = oriented.ravel()
            model.mesh.addElementsByType(tag, typ, ids, conn)
    return {int(i): p.tolist() for i, p in nodes.items()}, owners


def _occ_chart(gmsh, path, norm, frame, support):
    model = gmsh.model
    gmsh.write(str(path))
    model.add("normalized")
    gmsh.option.setNumber("Geometry.OCCScaling", 1/norm.diameter)
    top = model.occ.importShapes(str(path))
    gmsh.option.setNumber("Geometry.OCCScaling", 1.)
    model.occ.translate(top, *(-np.asarray(norm.centroid)/norm.diameter))
    axis = Rotation.from_matrix(frame).as_rotvec()
    angle = np.linalg.norm(axis)
    if angle:
        model.occ.rotate(top, 0., 0., 0., *(axis/angle), angle)
    model.occ.synchronize()
    # Transforming shared OCC entities can reassign their tags. Reimport
    # the normalized shape in traversal order when that happens, without
    # quantizing a singular chart's pole or seam parameters.
    retagged = any({t for _, t in model.getEntities(d)} != set(support[name])
                   for d, name in enumerate(("vertices", "edges", "trims", "regions")))
    if retagged or not support["collapsed"]:
        gmsh.write(str(path))
        if not support["collapsed"]:
            _canonical_coefficients(path)
        model.remove()
        model.add("canonical")
        model.occ.importShapes(str(path))
        model.occ.synchronize()
    for dim, name in ((1, "edges"), (2, "trims"), (3, "regions")):
        actual = {t: [abs(b) for _, b in model.getBoundary([(dim, t)], combined=False)]
                  for _, t in model.getEntities(dim)}
        if actual != {t: list(map(abs, uses)) for t, uses in support[name].items()}:
            raise ValueError("Normalized OCC chart changed carrier incidence")


def _canonical_coefficients(path):
    """Quantize analytic data of the SDK's private unit-diameter BREP copy.

    Leave topology, tolerances and spline knots/weights intact. The original
    import remains authoritative for all incidence and projection checks.
    """
    lines = path.read_text(encoding="ascii").splitlines()
    if "Locations 0" not in lines or not any(line.startswith("CASCADE Topology V1,") for line in lines):
        return
    # Only rewrite complete, single-line analytic records from this format.
    # A spline, a location transform or an unfamiliar encoding keeps the
    # entire copy at OCC precision, including all related edge parameters.
    widths = {"Curve2ds": {"1": 5, "2": 8, "3": 9},
              "Curves": {"1": 7, "2": 14, "3": 15},
              "Surfaces": {"1": 13, "2": 14}}

    def rounded(line):
        values = [round(float(item), 10) for item in line.split()]
        return " ".join(str(x or 0.) for x in values)

    for i, line in enumerate(lines):
        if line.startswith(("Curves ", "Surfaces ", "Curve2ds ")):
            section, count = line.split()
            stop = i + 1 + int(count)
            records = lines[i+1:stop]
            for j, row in enumerate(records, i+1):
                fields = row.split()
                if not fields or widths[section].get(fields[0]) != len(fields):
                    return
                kind, data = row.split(maxsplit=1)
                lines[j] = kind + " " + rounded(data)
        elif line == "Ve":
            lines[i+2] = rounded(lines[i+2])
        elif line == "Ed":
            j = i+2
            while j < len(lines) and lines[j].strip() != "0":
                fields = lines[j].split()
                if not fields or fields[0] not in ("1", "2", "3"):
                    return
                lines[j] = " ".join(fields[:-2]) + " " + rounded(" ".join(fields[-2:]))
                j += 1
            if j == len(lines):
                return
    path.write_text("\n".join(lines)+"\n", encoding="ascii")


def _stage4(model, controls, swept=(), *, chart=None, interiors=()):
    """Optimize in the intrinsic chart. Only volume blocks and free nodes can change."""
    regions_to_fill = [tag for _, tag in sorted(model.getEntities(3)) if tag not in swept]
    if not regions_to_fill:
        return {"tetrahedra_before": 0, "tetrahedra_after": 0}
    sdk = model.mesh
    ids, coordinates, _ = sdk.getNodes()
    order = np.argsort(ids)
    tags = ids[order]
    xyz = coordinates.reshape(-1, 3)[order]
    if chart is not None:
        norm, frame, restored = chart
        xyz = norm.normalize(xyz) @ frame.T

    def local(nodes):
        indices = np.searchsorted(tags, nodes)
        if np.any(indices >= len(tags)) or not np.array_equal(tags[indices], nodes):
            raise ValueError("Missing normalized mesh node")
        return indices

    blocks, regions, element_tags = [], [], []
    tet_ids = {}
    for tag in regions_to_fill:
        types, groups, connectivity = sdk.getElements(3, tag)
        if sorted(types) != ([4, 5, 7] if tag in interiors else [4]) or not all(map(len, groups)):
            raise ValueError("Expected normalized Tet4 coverage")
        index = list(types).index(4)
        tet_ids[tag] = groups[index]
        blocks.append(local(connectivity[index]).reshape(-1, 4))
        regions.append(np.full(len(groups[index]), tag, dtype=np.int64))
        element_tags.extend(groups[index].tolist())
    skin_faces = {abs(f) for tag in regions_to_fill for _, f in model.getBoundary([(3, tag)], combined=False)}
    skin = local(np.concatenate([sdk.getElementsByType(2, f)[1] for f in sorted(skin_faces)])).reshape(-1, 3)
    locks = set()
    if controls and controls.protection:
        for dim, tag in controls.protection.locked_entities:
            locks.update(local(sdk.getNodes(dim, tag, includeBoundary=True)[0]).tolist())
    mesh = TetComplex(xyz, np.vstack(blocks), np.concatenate(regions),
                      locked_faces=skin, locked_vertices=locks)
    result = optimize_complex(mesh, max_work=192, targets=(.45, .65), preserve_volume_ranks=True)
    changed = np.flatnonzero(np.any(mesh.points != xyz, axis=1))
    if set(changed) & mesh.locked_vertices:
        raise ValueError("Stage 4 moved a fixed CAD node")
    for i in changed:
        point = mesh.points[i]
        if chart is not None:
            point = norm.restore(point @ frame)
            restored[int(tags[i])] = point.tolist()
        sdk.setNode(int(tags[i]), point, [])
    if result.flips_2_3 + result.flips_3_2 + result.flips_4_4 + result.ring_flips:
        # Retain the lower-dimensional element tags. Allocate any extra
        # tetrahedra above the entire SDK inventory before clearing volumes.
        extra = len(mesh.tetrahedra)-len(element_tags)
        if extra > 0:
            first = int(sdk.getMaxElementTag())+1
            element_tags.extend(range(first, first+extra))
        for tag in regions_to_fill:
            sdk.removeElements(3, tag, tet_ids[tag])
        offset = 0
        for tag in regions_to_fill:
            cells = mesh.tetrahedra[mesh.region_ids == tag]
            sdk.addElementsByType(tag, 4, element_tags[offset:offset+len(cells)], tags[cells].ravel())
            offset += len(cells)
    stats = {k: v for k, v in result.to_dict().items() if not k.endswith("_evaluation")}
    for phase, evaluation in (("before", result.before_evaluation), ("after", result.after_evaluation)):
        stats[f"tetrahedra_{phase}"] = evaluation["element_count"]
        for metric in ("sj", "sicn"):
            values = evaluation["metrics"][metric]
            stats[f"raw_{metric}_min_{phase}"] = values["min"]
            stats[f"raw_{metric}_median_{phase}"] = values["nearest_rank_median"]
    return stats


def generate_linear(gmsh, request, preparation):
    model = gmsh.model
    source = model.getCurrent()
    dimension, sizing = request["dimension"], request["sizing"]
    try:
        controls = MeshControls.from_dict(request["controls"]) if "controls" in request else None
    except ValueError as exc:
        raise MesherError("invalid_request", str(exc)) from exc
    strategy = request.get("strategy", "auto")
    sweep = strategy == "hex-dominant"
    hybrid = sweep or strategy == "quad-dominant"
    norm, frame, support, curvature = _chart(model, dimension, sizing, controls,
                                             sweep=sweep or strategy == "tet")
    h = sizing_envelope(sizing["h_max_rel"], h_min=sizing["h_min_rel"])
    optimization = {"Mesh.Optimize": 1, "Mesh.OptimizeNetgen": 0, "Mesh.OptimizeThreshold": .5}
    for option, value in optimization.items():
        gmsh.option.setNumber(option, value)
    for key, value in (("MeshSizeMin", h), ("MeshSizeMax", h), ("RandomSeed", request["seed"]),
                       ("SaveAll", 1), ("Binary", 0), ("MshFileVersion", 4.1)):
        gmsh.option.setNumber("Mesh." + key, value)
    if curvature:
        _occ_chart(gmsh, Path(request["output_dir"])/"support.brep", norm, frame, support)
    targets = {}
    if curvature or (controls and (controls.entity_sizing or controls.edge_divisions)):
        lower = configure_sizing(gmsh, support, sizing, curvature, controls, targets=targets)
    fixed = apply_seeds(model, support)
    simplex = (strategy == "tet" and bool(curvature) and not support["collapsed"]
               and not (controls and (controls.entity_sizing or controls.washers)))
    plans = (plan_sweeps(model, support, sizing, request.get("fallback", {}),
                         simplex=simplex, curvature=curvature)
             if sweep or simplex else {})
    simplex = simplex and bool(plans)
    interiors = (sorted(support["regions"].keys() - plans.keys())
                 if sweep and request.get("allow_pyramids") is True else [])
    if interiors and request["order"] != 1:
        raise MesherError("unsupported_profile", "Quadratic pyramid transitions are unsupported",
                          {"regions": interiors})
    if strategy == "tet" and request.get("fallback"):
        support["product_rejections"] = request["fallback"]
    try:
        if curvature:
            mesh_fans(gmsh, support, sizing, lower)
            if not plans:
                periodic_grids(gmsh, support)
        grade_acute_traces(model, support["sectors"], fixed)
        if curvature and not plans and not support.get("radial_faces"):
            for attempt in range(4):
                if (dimension == 2 and not support["regions"] and len(support["areas"]) == 1
                        and not support["planes"] and not controls and not sizing["h_min_rel"]):
                    seed_regular_sheet(model, support, targets)
                model.mesh.generate(2)
                if attempt == 3 or not surface_feedback(model, support, sizing, targets, fixed):
                    break
                model.mesh.clear()
                periodic_grids(gmsh, support)
                grade_acute_traces(model, support["sectors"], fixed)
        # Complete four-sided products use only their shared CAD traces.
        # Generating and immediately discarding an isotropic wall mesh can
        # otherwise dominate both memory and time on long thin products.
        if (plans and len(plans) == len(support["regions"])
                and all(isinstance(p, Layers) for p in plans.values())):
            # Imprinted trims acquire new intersections. Only the CAD
            # vertices survive unchanged from the independent charts.
            for i, tag in enumerate(support["vertices"], 1):
                model.mesh.addNodes(0, tag, [i], model.getValue(0, tag, []))
                model.mesh.addElementsByType(tag, 15, [i], [i])
        elif plans and len(plans) == len(support["regions"]):
            model.mesh.generate(1)
            free = {face for plan in plans.values() if not isinstance(plan, Layers)
                    for face, sides in zip(plan.source_faces, plan.patches) if not sides}
            if free:
                model.setVisibility([(2, tag) for tag in support["areas"] if tag not in free], 0)
                gmsh.option.setNumber("Mesh.MeshOnlyVisible", 1)
                model.mesh.generate(2)
                gmsh.option.setNumber("Mesh.MeshOnlyVisible", 0)
        elif interiors:
            from .solid_interior import fill_interiors

            model.mesh.generate(2)
            chart = model.getCurrent()
            # Polyhedral surfaces use the rounded GEO chart. Keep their exact
            # nodes but use a separate, normalized OCC copy for solid queries.
            if not curvature:
                model.setCurrent(source)
                _occ_chart(gmsh, Path(request["output_dir"])/"support.brep", norm, frame, support)
            cad = model.getCurrent()
            model.setCurrent(chart)
            fill_interiors(gmsh, cad, interiors, support, sizing, targets)
        else:
            model.mesh.generate(dimension)
        if dimension == 3 and support.get("radial_faces") and not interiors:
            # Nearly coplanar pairs of ring edges can bound sliver tetrahedra.
            # Revisit the volume cavities with the same fixed-boundary optimizer.
            optimization["volume_iterations"] = 3
            model.mesh.optimize("", niter=optimization["volume_iterations"])
        if dimension == 3 and not simplex:
            optimization["stage4"] = _stage4(model, controls, plans, interiors=interiors)
        if not hybrid and not simplex:
            quality = inspect_mesh_quality(gmsh)
        quadratic = request.get("order", 1) == 2
        nodes, owners = _restore(model, source, norm, frame, support)
        if hybrid or simplex:
            build_hybrid(gmsh, nodes, owners, support, sizing, plans, dimension, simplex=simplex)
            if simplex:
                optimization["stage4"] = _stage4(model, controls, chart=(norm, frame, nodes))
                product = support.pop("hybrid")
                support["tet_products"] = product["products"]
                support["tet_edge_divisions"] = product["edge_divisions"]
            quality = inspect_mesh_quality(gmsh)
        if any(q["invalid_element_ids"] for q in quality["by_type"].values()):
            raise ValueError("Nonpositive SDK quality on mesh")
        witnesses = projection_witnesses(model, nodes, support) if curvature else None
        support["wedges"] = planar_wedges(model, length=norm.diameter) if dimension == 3 else []
        elevation = None
        if quadratic:
            elevation = elevate(model, nodes, owners, support, witnesses, dimension,
                                norm.diameter*sizing["h_max_rel"])
    except Exception as exc:
        # Gmsh reports OCC and mesh failures as bare Exception. Do not turn
        # input, resource, programming or cancellation errors into a retry.
        if not plans or (type(exc) is not Exception and not isinstance(exc, (ValueError, RuntimeError))):
            raise
        raise MesherError("sweep_rejected", f"Sweep certification failed: {exc}",
                          {"regions": list(map(str, plans))}) from exc
    blocks = []
    allowed = {value[0] for value in ELEVATION.values()} if quadratic else {*ELEVATION, 7}
    for d in range(1, dimension+1):
        for _, tag in model.getEntities(d):
            types, groups, connectivity = model.mesh.getElements(d, tag)
            if d == 1 and tag in support["collapsed"] and not len(types):
                continue
            if not len(types) or not set(types) <= allowed or not all(len(ids) for ids in groups):
                raise ValueError(f"Missing or invalid coverage on entity {(d, tag)}")
            for kind, ids, rows in zip(types, groups, connectivity):
                blocks.append({"dimension": d, "entity_tag": tag, "element_type": int(kind),
                               "ids": ids.tolist(), "connectivity": rows.reshape(len(ids), -1).tolist()})
    gmsh.write(str(Path(request["output_dir"]) / "mesh.msh"))
    return {"schema_version": 1, "backend": {"name": "gmsh", "version": gmsh.__version__, "threads": 1},
            "support": support, "preparation": preparation, "sdk_quality": quality,
            "optimization": optimization, "elevation": elevation,
            "nodes": nodes, "node_entities": owners, "blocks": blocks, "witnesses": witnesses}
