"""Opt-in diagnostic CAD candidate for opposing, inconsistent two-edge trims.

Uses cadquery-ocp-novtk (tested 7.9.3.1.1) in a separate process. Uses the original
vertices and permits a local adjustment of the two 3D boundary curves. The new ruled face changes geometry. The sampled
bidirectional distance is not a continuous Hausdorff bound.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from .surface import atomic_json, configure_limits, digest


def _entities(shape, kind):
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    entities = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, entities)
    return [entities.FindKey(i + 1) for i in range(entities.Extent())]


def _edges(face):
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS
    edges = [TopoDS.Edge_s(item) for item in _entities(face, TopAbs_EDGE)]
    return [edge for edge in edges if not BRep_Tool.Degenerated_s(edge)]


def _separation(face, edges):
    import numpy as np
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    def samples(edge):
        curve = BRepAdaptor_Curve(edge)
        trim = BRepAdaptor_Curve(edge, face)
        ts = np.linspace(curve.FirstParameter(), curve.LastParameter(), 19)
        return [np.array([path.Value(t).Coord() for t in ts]) for path in (curve, trim)]

    p, u = samples(edges[0])
    q, v = samples(edges[1])
    if np.linalg.norm(p[0] - q[-1]) < np.linalg.norm(p[0] - q[0]):
        q, v = q[::-1], v[::-1]
    return float(np.sum((p - q) * (u - v)))


def _distance(source, target, count=73):
    import numpy as np
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepTools import BRepTools
    from OCP.gp import gp_Pnt2d
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON

    u0, u1, v0, v1 = BRepTools.UVBounds_s(source)
    surface = BRepAdaptor_Surface(source)
    distances = []
    peak = None
    for u in np.linspace(u0, u1, count):
        for v in np.linspace(v0, v1, count):
            state = BRepClass_FaceClassifier(source, gp_Pnt2d(u, v), 1.e-9).State()
            if state not in (TopAbs_IN, TopAbs_ON):
                continue
            vertex = BRepBuilderAPI_MakeVertex(surface.Value(u, v)).Vertex()
            dist = BRepExtrema_DistShapeShape(vertex, target)
            if not dist.IsDone() or not math.isfinite(dist.Value()):
                raise ValueError("Unresolved trimmed face distance")
            if not distances or dist.Value() > max(distances):
                peak = np.subtract(dist.PointOnShape1(1).Coord(), dist.PointOnShape2(1).Coord())
            distances.append(dist.Value())
    if not distances:
        raise ValueError("Empty sampled trim")
    return dict(samples=len(distances), max_mm=max(distances), peak_delta=peak.tolist())


def _adjust_edges(edges, delta, limit):
    """Common quartic offset. Its value and derivative vanish at both ends."""
    import numpy as np
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAPI import GeomAPI_Interpolate
    from OCP.TColgp import TColgp_HArray1OfPnt
    from OCP.TColStd import TColStd_HArray1OfReal
    from OCP.gp import gp_Vec

    result = []
    for edge in edges:
        curve = BRepAdaptor_Curve(edge)
        lo, hi = curve.FirstParameter(), curve.LastParameter()
        params = TColStd_HArray1OfReal(1, 19)
        points = TColgp_HArray1OfPnt(1, 19)
        for i, x in enumerate(np.linspace(0, 1, 19), 1):
            t = lo + (hi - lo) * x
            shift = np.array(delta) * 16 * x**2 * (1 - x)**2
            points.SetValue(i, curve.Value(t).Translated(gp_Vec(*shift)))
            params.SetValue(i, t)
        interp = GeomAPI_Interpolate(points, params, False, 1.e-10)
        interp.Load(curve.DN(lo, 1), curve.DN(hi, 1), False)
        interp.Perform()
        if not interp.IsDone():
            raise ValueError("Boundary interpolation failed")
        replacement = interp.Curve()
        ts = np.linspace(lo, hi, 257)
        maximum = max(curve.Value(t).Distance(replacement.Value(t)) for t in ts)
        tolerance = BRep_Tool.Tolerance_s(edge)
        if maximum > min(limit, tolerance):
            raise ValueError("Curve adjustment exceeds the existing CAD tolerance")
        BRep_Builder().UpdateEdge(edge, replacement, tolerance)
        result.append(dict(samples=len(ts), max_mm=maximum, original_tolerance_mm=tolerance))
    return result


def _volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    value = props.Mass()
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Nonpositive CAD volume")
    return value


def generate(source, output, limit=.025, *, allow_ruled_template=False):
    """Replay only. The historical physical limit belongs to this compatibility route."""
    from .pipeline import require_ruled_opt_in
    require_ruled_opt_in(True, allow_ruled_template)
    if not 0 < limit <= .025:
        raise ValueError("Expected a positive ruling limit of at most 0.025 mm")
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepFill import BRepFill
    from OCP.BRepTools import BRepTools, BRepTools_ReShape
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_SOLID, TopAbs_VERTEX
    from OCP.TopoDS import TopoDS

    reader = STEPControl_Reader()
    if reader.ReadFile(str(source)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError("Cannot import STEP source")
    original = reader.OneShape()
    if len(_entities(original, TopAbs_SOLID)) != 1:
        raise ValueError("Expected one solid")
    original_volume = _volume(original)
    faces = _entities(original, TopAbs_FACE)
    reshaper = BRepTools_ReShape()
    patches = []
    for index, raw in enumerate(faces, 1):
        face = TopoDS.Face_s(raw)
        edges = _edges(face)
        if len(edges) != 2 or _separation(face, edges) >= 0:
            continue
        pristine = TopoDS.Face_s(BRepBuilderAPI_Copy(face).Shape())
        forward = [TopoDS.Edge_s(e.Oriented(TopAbs_FORWARD)) for e in edges]
        new = BRepFill.Face_s(*forward)
        initial = _distance(pristine, new, 25)
        changes = []
        if initial["max_mm"] > limit:
            changes = _adjust_edges(edges, [.12 * x for x in initial["peak_delta"]], limit)
            new = BRepFill.Face_s(*forward)
        used = _edges(new)
        if len(used) != 2 or not all(any(e.IsSame(x) for x in used) for e in edges):
            raise ValueError("Ruled patch changed a nondegenerate edge")
        if next(x for x in used if x.IsSame(edges[0])).Orientation() != edges[0].Orientation():
            new.Reverse()
        out = _distance(pristine, new)
        back = _distance(new, pristine)
        if max(out["max_mm"], back["max_mm"]) > limit:
            raise ValueError(f"Ruled candidate exceeds {limit} mm on the verification grid")
        patches.append(dict(original_face=index, initial_source_to_ruled=initial,
                            adjusted_edges=changes, source_to_candidate=out, candidate_to_source=back))
        reshaper.Replace(face, new)
    if not patches:
        raise ValueError("No opposing two-edge trims detected")
    candidate = reshaper.Apply(original)
    if not BRepCheck_Analyzer(candidate).IsValid():
        raise ValueError("Invalid ruled BREP")
    if len(faces) != len(_entities(candidate, TopAbs_FACE)):
        raise ValueError("Unexpected face inventory")
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape
    vertices = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(candidate, TopAbs_VERTEX, vertices)
    before = _entities(original, TopAbs_VERTEX)
    if len(before) != vertices.Extent() or not all(vertices.Contains(v) for v in before):
        raise ValueError("CAD vertex identities changed")
    pending = output / "candidate.pending.brep"
    path = output / "candidate.brep"
    if not BRepTools.Write_s(candidate, str(pending)):
        raise IOError("BREP export failed")
    with pending.open("rb") as stream:
        os.fsync(stream.fileno())
    pending.replace(path)
    return dict(original_sha256=digest(source), candidate_sha256=digest(path), requested_tolerance_mm=limit,
                exact_original_geometry=False, original_cad_vertices_unchanged=True,
                original_volume_mm3=original_volume, candidate_volume_mm3=_volume(candidate),
                original_edges=len(_entities(original, TopAbs_EDGE)),
                candidate_edges=len(_entities(candidate, TopAbs_EDGE)), vertices=len(before),
                faces=len(faces), patches=patches)


def _unique_trim(model, endpoints):
    """Identify a two-edge patch from original 3D endpoint coordinates.

    OCC face numbers are local to a model. A replacement may insert a
    degenerate pole edge or reorder the face inventory on serialization.
    """
    import numpy as np

    tags = [tag for _, tag in model.getEntities(0)]
    xyz = np.array([model.getValue(0, tag, []) for tag in tags]).reshape(-1, 3)

    def lookup(point):
        found = np.flatnonzero(np.linalg.norm(xyz - point, axis=1) <= 1.e-9)
        if len(found) != 1:
            raise ValueError("Missing or ambiguous CAD endpoint")
        return tags[found[0]]

    wanted = sorted(tuple(sorted(map(lookup, edge))) for edge in endpoints)
    if not wanted or any(len(pair) != 2 or pair[0] == pair[1] for pair in wanted):
        raise ValueError("Expected open trim edges with two distinct endpoints")
    candidates = []
    for _, tag in model.getEntities(2):
        edges = model.getBoundary([(2, tag)], combined=False, oriented=False)
        if len(edges) < len(wanted):
            continue
        actual = []
        for _, edge in edges:
            pair = tuple(sorted(vertex for _, vertex in model.getBoundary(
                [(1, edge)], combined=False, oriented=False)))
            # An OCC pole can carry a nonzero pcurve span. Require its
            # sole endpoint to belong to the two original edges and no
            # physical Line2 on this one-face, collapsed topological use.
            if (len(set(pair)) == 1 and pair[0] in wanted[0]
                    and model.getType(1, edge) == "Unknown"
                    and list(model.getAdjacencies(1, edge)[0]) == [tag]
                    and not len(model.mesh.getElementsByType(1, edge)[0])):
                continue
            if pair not in wanted:
                break
            actual.append(pair)
        else:
            if sorted(actual) == wanted:
                candidates.append(tag)
    if len(candidates) != 1:
        raise ValueError("Missing or ambiguous candidate face correspondence")
    return candidates[0]


def changed_faces(model, source, record):
    """Match patched CAD surfaces by their original physical trim endpoints."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_VERTEX
    from OCP.BRep import BRep_Tool
    from OCP.TopoDS import TopoDS

    if digest(source) != record["original_sha256"]:
        raise ValueError("Original STEP changed since candidate generation")
    reader = STEPControl_Reader()
    if reader.ReadFile(str(source)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError("Cannot reimport original STEP")
    faces = _entities(reader.OneShape(), TopAbs_FACE)
    for patch in record["patches"]:
        face = TopoDS.Face_s(faces[patch["original_face"] - 1])
        edges = _edges(face)
        endpoints = [[BRep_Tool.Pnt_s(TopoDS.Vertex_s(v)).Coord()
                      for v in _entities(edge, TopAbs_VERTEX)] for edge in edges]
        yield _unique_trim(model, endpoints), face, edges


def node_distances(model, source, record):
    """Project only nonvertex nodes supported by the changed trims and edges."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    changed = set()
    curve_max = face_max = 0.
    for tag, face, edges in changed_faces(model, source, record):
        ids, xyz, _ = model.mesh.getNodes(2, tag, includeBoundary=True)
        for node, p in zip(ids, xyz.reshape(-1, 3)):
            dim = model.mesh.getNode(int(node))[2]
            if dim == 0:
                continue
            vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex()

            def distance(shape):
                result = BRepExtrema_DistShapeShape(vertex, shape)
                if not result.IsDone() or not math.isfinite(result.Value()):
                    raise ValueError("Unresolved original CAD node distance")
                return result.Value()

            d = distance(face)
            face_max = max(face_max, d)
            if dim == 1:
                edge_distance = min(map(distance, edges))
                curve_max = max(curve_max, edge_distance)
                d = max(d, edge_distance)
            if d > 1.e-9:
                changed.add(int(node))
    return len(changed), curve_max, face_max


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--tolerance-mm", type=float, default=.025)
    parser.add_argument("--allow-ruled-template", action="store_true", required=True)
    args = parser.parse_args()
    configure_limits(args.seconds)
    args.work.mkdir(parents=True)
    result = generate(args.step, args.work, args.tolerance_mm,
                      allow_ruled_template=args.allow_ruled_template)
    atomic_json(args.work / "candidate.json", result)


if __name__ == "__main__":
    main()
