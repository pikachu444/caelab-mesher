"""Worker-only transfer of a straight-edged planar B-rep to an intrinsic chart."""
import math
from pathlib import Path

import numpy as np

from ..reconstruction.dimensionless_core import normalization, sizing_envelope
from .gmsh_quality import inspect_mesh_quality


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


def _chart(model, dimension, sizing):
    tags = [[int(t) for _, t in model.getEntities(d)] for d in range(4)]
    vertices, edges, faces, solids = tags
    if not faces or (dimension == 3 and not solids):
        raise ValueError("Missing CAD support for requested dimension")
    if (any(model.getType(1, t) != "Line" for t in edges)
            or any(model.getType(2, t) != "Plane" for t in faces)):
        raise ValueError("The linear profile requires planar faces with straight trims")
    if not solids and len(faces) > 1:
        raise ValueError("Unimprinted multi-patch sheets require a shared trace proof")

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
    normals = {t: model.getNormal(t, [0., 0.]).tolist() for t in faces}
    points = np.array([model.getValue(0, t, []) for t in vertices])
    norm = normalization(points, areas=areas, centers=centers)
    frame = _basis(norm.normalize(points))
    # Remove sub-resolution import noise in *intrinsic*, unit-diameter space.
    # The restored nodes are checked against the original planes and measures.
    # Reserve at most a quarter of the carrier allowance for vertex rounding.
    allowance = min(1e-7, sizing["deviation_over_h"]) * sizing["h_max_rel"]
    if allowance <= 4*np.finfo(float).eps:
        raise ValueError("Insufficient coordinate precision for the requested carrier tolerance")
    decimals = max(9, math.ceil(-math.log10(allowance/4)))
    local = np.round(norm.normalize(points) @ frame.T, decimals=decimals)
    local[local == 0] = 0.  # canonicalize signed zero at chart origins
    support = {"centroid": norm.centroid, "diameter": norm.diameter,
               "chart_decimals": decimals,
               "vertices": dict(zip(vertices, points.tolist())), "edges": links,
               "trims": {t: boundary(2, t) for t in faces},
               "loop_counts": {t: len(loops) for t, loops in wires.items()},
               "areas": dict(zip(faces, areas)), "centers": dict(zip(faces, centers)),
               "normals": normals, "regions": owners,
               "volumes": {t: model.occ.getMass(3, t) for t in solids}}
    model.add("normalized")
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
    return norm, frame, support


def _restore(model, source, norm, frame, normals):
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
    for dim, tag, ids, xyz, _ in entities:
        if len(ids):
            model.mesh.addNodes(dim, tag, ids, xyz.ravel())
    for dim, tag, _, _, (types, groups, connectivity) in entities:
        for typ, ids, conn in zip(types, groups, connectivity):
            if dim == 2:
                if typ != 2:
                    raise ValueError("Unexpected surface family")
                rows = conn.reshape(-1, 3)
                a, b, c = (nodes[i] for i in rows[0])
                if np.cross(b-a, c-a) @ normals[tag] < 0:
                    conn = rows[:, [0, 2, 1]].ravel()
            model.mesh.addElementsByType(tag, typ, ids, conn)
    return {int(i): p.tolist() for i, p in nodes.items()}, owners


def generate_linear(gmsh, request, preparation):
    model = gmsh.model
    source = model.getCurrent()
    dimension, sizing = request["dimension"], request["sizing"]
    norm, frame, support = _chart(model, dimension, sizing)
    # Zero curvature, no additional feature caps. The cone envelope of a
    # constant cap is that cap everywhere for every positive gradation.
    h = sizing_envelope(sizing["h_max_rel"], h_min=sizing["h_min_rel"])
    for key, value in (("MeshSizeMin", h), ("MeshSizeMax", h), ("RandomSeed", request["seed"]),
                       ("SaveAll", 1), ("Binary", 0), ("MshFileVersion", 4.1)):
        gmsh.option.setNumber("Mesh." + key, value)
    model.mesh.generate(dimension)
    quality = inspect_mesh_quality(gmsh)
    if any(q["invalid_element_ids"] for q in quality["by_type"].values()):
        raise ValueError("Nonpositive SDK quality on normalized mesh")
    nodes, owners = _restore(model, source, norm, frame, support["normals"])
    blocks = []
    for d in range(2, dimension+1):
        for _, tag in model.getEntities(d):
            types, groups, connectivity = model.mesh.getElements(d, tag)
            if list(types) != [2 if d == 2 else 4] or not len(groups[0]):
                raise ValueError(f"Missing simplex coverage on entity {(d, tag)}")
            blocks.append({"dimension": d, "entity_tag": tag, "ids": groups[0].tolist(),
                           "connectivity": connectivity[0].reshape(-1, d+1).tolist()})
    gmsh.write(str(Path(request["output_dir"]) / "mesh.msh"))
    return {"schema_version": 1, "backend": {"name": "gmsh", "version": gmsh.__version__, "threads": 1},
            "support": support, "preparation": preparation, "sdk_quality": quality,
            "nodes": nodes, "node_entities": owners, "blocks": blocks}
