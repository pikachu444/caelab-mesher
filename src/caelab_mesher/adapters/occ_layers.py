"""Common planar subdivision for piecewise translational CAD sweeps."""
from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np

from ..reconstruction.linear_quality import cell_measures, element_quality, sweep_distortion


# Bound pairwise OCC intersection work, patch/height incidence, and the
# worst-case number of extruded columns independently of the worker clock.
_MAX_RIMS = 512
_MAX_PATCH_LEVELS = 8192
_MAX_CELLS = 500_000


@dataclass
class Layers:
    frame: np.ndarray
    levels: np.ndarray
    station: dict
    caps: dict
    rims: dict
    links: dict
    lines: set


def layer_plan(model, support, group):
    """Seek a plane normal along which every lateral support is a ruling."""
    faces = sorted({abs(f) for tag in group for f in support["regions"][tag]})
    edges = sorted({abs(e) for f in faces for e in support["trims"][f]})
    # A different face component can still touch this one along a curve.
    # Replacing its trace independently would create a hanging node.
    other_faces = support["trims"].keys()-set(faces)
    if set(edges).intersection(abs(e) for f in other_faces for e in support["trims"][f]):
        return
    lines = set(support["lines"])
    planes = support["normals"]
    if any(model.getType(2, f) != "Cylinder" for f in faces if f not in planes):
        return
    vertices = {v for e in edges for v in support["edges"][e]}
    origin = np.asarray(support["centroid"])
    points = {v: (support["vertices"][v]-origin)/support["diameter"] for v in vertices}
    # Fusing coaxial cylinders can leave a trimmed straight seam. Accept
    # it only when the entire arc length agrees with its endpoint chord.
    for e in edges:
        if e not in lines and model.getType(1, e) != "Circle":
            a, b = support["edges"][e]
            if abs(np.linalg.norm(points[b]-points[a])-support["lengths_rel"][e]) > 1e-10:
                return
            lines.add(e)
    axes = []
    for f in sorted((f for f in faces if f in planes), key=lambda f: -round(
            support["areas"][f]/support["diameter"]**2, 10)):
        axis = np.array(planes[f])
        if any(abs(axis @ other) > 1-1e-12 for other in axes):
            continue
        caps = {t for t in faces if t in planes and abs(axis @ planes[t]) > 1-1e-12}
        if any(abs(axis @ planes[t]) > 1e-8 for t in faces if t in planes and t not in caps):
            continue
        axes.append(axis)
        heights = {v: p @ axis for v, p in points.items()}
        levels = []
        station = {}
        for v in sorted(vertices, key=heights.get):
            if not levels or heights[v]-levels[-1] > 1e-9:
                levels.append(heights[v])
            station[v] = len(levels)-1
        if len(levels) < 3:
            continue
        rims, links = {}, {}
        directions = defaultdict(set)
        for e in edges:
            a, b = support["edges"][e]
            i, j = station[a], station[b]
            if i == j:
                rims[e] = i
            elif e in lines and np.linalg.norm(np.cross(points[b]-points[a], axis)) < 1e-9:
                links[e] = i, j
                directions[a].add(i < j)
                directions[b].add(j < i)
            else:
                break
        else:
            boundaries = {t: {abs(e) for e in support["trims"][t]} for t in faces}
            if (any(not boundaries[t] <= rims.keys() for t in caps)
                    or any(not boundaries[t].intersection(links) for t in set(faces)-caps)):
                continue
            cuts = {t: rims[min(boundaries[t])] for t in sorted(caps)}
            # A step connects traces on both sides of an intermediate cap.
            # An isolated blind recess terminating on a disk is left to the
            # general solid fill. Keep tensor products on their cheaper path.
            def step(t):
                signs = {sign for e in boundaries[t] for v in support["edges"][e] for sign in directions[v]}
                return len(signs) == 2 or support["loop_counts"][t] > 1

            def supported(tag):
                local = caps.intersection(map(abs, support["regions"][tag]))
                stations = {cuts[t] for t in local}
                if len(stations) < 2:
                    return False
                low, high = min(stations), max(stations)
                return len(stations) == 2 or any(step(t) for t in local if low < cuts[t] < high)

            if (not all(map(supported, group))
                    or not any(0 < i < len(levels)-1 and step(t) for t, i in cuts.items())):
                continue
            if len(group) > 1 and all(len(boundaries[t]) == 4 and boundaries[t] <= lines
                                      for t in faces):
                continue
            x = max((p-axis*(p @ axis) for _, p in sorted(points.items())),
                    key=lambda p: round(p @ p, 12))
            x /= np.linalg.norm(x)
            return Layers(np.array([x, np.cross(axis, x), axis]), np.array(levels),
                          station, cuts, rims, links, lines)


def _cap_patches(model, plan, support, pieces):
    """Crossing a projected trim toggles membership in its original cap."""
    borders = defaultdict(set)
    for face in plan.caps:
        for edge in support["trims"][face]:
            for line in pieces[abs(edge)]:
                borders[line].symmetric_difference_update([face])
    incident = defaultdict(list)
    for _, patch in model.getEntities(2):
        for _, line in model.getBoundary([(2, patch)], oriented=False):
            incident[line].append(patch)
    dual = defaultdict(list)
    for line, uses in incident.items():
        a, b = uses if len(uses) == 2 else (0, *uses)
        dual[a].append((b, line))
        dual[b].append((a, line))
    coverage = {0: set()}
    pending = [0]
    while pending:
        patch = pending.pop()
        for other, line in dual[patch]:
            value = coverage[patch] ^ borders[line]
            if other not in coverage:
                coverage[other] = value
                pending.append(other)
            elif coverage[other] != value:
                raise ValueError("Inconsistent projected cap boundaries")
    return {p: fs for p, fs in coverage.items() if fs}


def _footprint(gmsh, plan, support, h):
    """Imprint original analytic rims in a private, unit-diameter plane."""
    model = gmsh.model
    origin, scale = np.asarray(support["centroid"]), support["diameter"]

    def local(points):
        return np.round(((points-origin) @ plan.frame.T/scale)[..., :2], 11)

    curves = {}
    for e in plan.rims:
        lo, hi = model.getParametrizationBounds(1, e)
        xyz = model.getValue(1, e, np.linspace(lo[0], hi[0], 5)).reshape(-1, 3)
        if np.ptp((xyz-origin) @ plan.frame[2]) > 1e-9*scale:
            raise ValueError("Nonplanar trace in layered chart")
        curves[e] = local(xyz)
    previous = model.getCurrent()
    # Subdivide Delaunay triangles into three quads, refining every shared
    # curve once. Never carry temporary mesh options into the source model.
    options = {"MeshOnlyVisible": 1, "MeshSizeMin": 0., "MeshSizeMax": 2*h,
               "MeshSizeFromCurvature": 0, "MeshSizeExtendFromBoundary": 1,
               "Algorithm": 5, "SubdivisionAlgorithm": 1}
    saved = {key: gmsh.option.getNumber("Mesh."+key) for key in options}
    model.add("footprint")
    try:
        occ = model.occ
        # The exterior rectangle provides a known empty seed for the dual.
        # All projected supports lie within one diameter of the centroid.
        outer = occ.addRectangle(-1.-h, -1.-h, 0., 2+2*h, 2+2*h)
        tools = []
        for e, (a, _, mid, _, b) in curves.items():
            if e in plan.lines:
                tag = occ.addLine(occ.addPoint(*a, 0.), occ.addPoint(*b, 0.))
            elif len(set(support["edges"][e])) == 1:
                center = (a+mid)/2
                tag = occ.addCircle(*center, 0., np.linalg.norm(a-center),
                                    zAxis=[0., 0., 1.], xAxis=[*(a-center), 0.])
            else:
                tag = occ.addCircleArc(*(occ.addPoint(*p, 0.) for p in (a, mid, b)), center=False)
            tools.append((1, tag))
        _, mapping = occ.fragment([(2, outer)], tools)
        occ.synchronize()
        pieces = {e: {t for d, t in parts if d == 1}
                  for e, parts in zip(curves, mapping[1:], strict=True)}
        coverage = _cap_patches(model, plan, support, pieces)
        if not coverage or len(coverage)*len(plan.levels) > _MAX_PATCH_LEVELS:
            raise ValueError("Empty or excessive layered footprint")
        pitches = {}
        for e, lines in pieces.items():
            pitch = support.get("entity_caps_rel", {}).get(f"1:{e}", h)
            for line in lines:
                pitches[line] = min(pitch, pitches.get(line, h))
        lengths = {line: occ.getMass(1, line) for line in pitches}
        for patch in coverage:
            rim = [e for _, e in model.getBoundary([(2, patch)], oriented=False)]
            # 2A/P approaches the gap in a long strip. Resolve it along
            # both sides before subdivision, including the neighbouring cap.
            pitch = 2*occ.getMass(2, patch)/sum(lengths[e] for e in rim)
            for e in rim:
                pitches[e] = min(pitches[e], pitch)
        counts = {e: max(1, math.ceil(round(lengths[e]/(2*pitch), 8))) for e, pitch in pitches.items()}
        if 2*sum(counts.values())*len(plan.levels) > _MAX_CELLS:
            raise ValueError("Layered boundary work budget exceeded")
        for line, count in counts.items():
            model.mesh.setTransfiniteCurve(line, count+1)
        model.setVisibility([(2, t) for _, t in model.getEntities(2) if t not in coverage], 0)
        for key, value in options.items():
            gmsh.option.setNumber("Mesh."+key, value)
        model.mesh.generate(2)
        ids, points, _ = model.mesh.getNodes()
        xy = dict(zip(ids.tolist(), points.reshape(-1, 3)[:, :2]))
        quads = {p: model.mesh.getElementsByType(3, p)[1].reshape(-1, 4).astype(int) for p in coverage}
        segments = {line: model.mesh.getElementsByType(1, line)[1].reshape(-1, 2).astype(int)
                    for line in pitches}
        return xy, quads, coverage, pieces, segments, curves
    finally:
        model.remove()
        model.setCurrent(previous)
        for key, value in saved.items():
            gmsh.option.setNumber("Mesh."+key, value)


def _ordered_trace(curve, segments, xy):
    """Walk the imprinted pieces from the original CAD start, including seams."""
    adjacent = defaultdict(list)
    for a, b in segments:
        adjacent[a].append(b)
        adjacent[b].append(a)
    starts = [i for i in adjacent if np.linalg.norm(xy[i]-curve[0]) < 1e-9]
    if len(starts) != 1:
        raise ValueError("Missing or ambiguous projected trim endpoint")
    start, = starts
    trace = [start]
    for _ in range(len(segments)):
        choices = adjacent[trace[-1]]
        if len(trace) == 1 and len(choices) == 2:
            # The first quarter point determines the sense of a closed arc.
            step = max(choices, key=lambda i: (xy[i]-curve[0]) @ (curve[1]-curve[3]))
        else:
            forward = [v for v in choices if len(trace) == 1 or v != trace[-2]]
            if len(forward) != 1:
                raise ValueError("Non-manifold projected trim")
            step, = forward
        trace.append(step)
    if np.linalg.norm(xy[trace[-1]]-curve[-1]) > 1e-9:
        raise ValueError("Incomplete projected trim")
    return trace


def build_layers(gmsh, charts, group, plan):
    """Lift one mesh by (planar ID, station). Artificial cuts own no CAD skin."""
    support = charts.support
    h = charts.sizing["h_max_rel"]
    # Balance the worst log aspect ratio between the finest curved rim
    # and the broadest interior cell without imposing isotropic bore sizing.
    caps = support.get("entity_caps_rel", {})
    pitch = math.sqrt(h*min(caps.get(f"1:{e}", h) for e in plan.rims))
    intervals = [max(1, math.ceil(round(length/pitch, 8))) for length in np.diff(plan.levels)]
    area = sum(support["areas"][f] for f in plan.caps)/support["diameter"]**2
    if len(plan.rims) > _MAX_RIMS or area/(2*h*h)*sum(intervals) > _MAX_CELLS:
        raise ValueError("Layered imprint or column estimate exceeds work budget")
    xy, quads, coverage, pieces, segments, curves = _footprint(gmsh, plan, support, h)
    if sum(map(len, quads.values()))*(1+sum(intervals)) > _MAX_CELLS:
        raise ValueError("Layered column work budget exceeded")
    heights = [plan.levels[0]]
    offsets = [0]
    for a, b, count in zip(plan.levels, plan.levels[1:], intervals):
        heights.extend(np.linspace(a, b, count+1)[1:])
        offsets.append(len(heights)-1)
    # Sparse allocation keeps void sections and unused footprint vertices out
    # of the original model. Lower-dimensional carriers claim their nodes first.
    assigned = {}
    origin = np.asarray(support["centroid"])

    def node(i, level, dim, tag):
        key = i, level
        if key not in assigned:
            pos = origin + np.array([*xy[i], heights[level]]) @ plan.frame*support["diameter"]
            assigned[key] = charts.next
            charts.nodes[charts.next] = pos.tolist()
            charts.owners[charts.next] = [dim, tag]
            charts.next += 1
        return assigned[key]

    traces = {}
    vertex = {}
    for e, parts in pieces.items():
        trace = _ordered_trace(curves[e], np.vstack([segments[p] for p in sorted(parts)]), xy)
        traces[e] = trace
        for v, i in zip(support["edges"][e], (trace[0], trace[-1])):
            if vertex.setdefault(v, i) != i:
                raise ValueError("Split projected CAD vertex")
            key = i, offsets[plan.station[v]]
            original = int(charts.model.mesh.getNodes(0, v)[0][0])
            if assigned.setdefault(key, original) != original:
                raise ValueError("Coincident independent CAD vertices")

    def line(e, ids):
        charts.blocks[1, e] = {1: np.column_stack((ids[:-1], ids[1:]))}
        support["hybrid"]["edge_divisions"][e] = len(ids)-1

    for e, trace in traces.items():
        line(e, [node(i, offsets[plan.rims[e]], 1, e) for i in trace])
    for e, (a, b) in plan.links.items():
        start, end = support["edges"][e]
        if start not in vertex or vertex[start] != vertex.get(end):
            raise ValueError("Missing common footprint vertex on ruling")
        step = 1 if b > a else -1
        line(e, [node(vertex[start], j, 1, e) for j in range(offsets[a], offsets[b]+step, step)])

    def sheet(patch, level, dim, tag):
        return np.array([[node(i, level, dim, tag) for i in row] for row in quads[patch]])

    for face, station in plan.caps.items():
        rows = [sheet(p, offsets[station], 2, face) for p, uses in coverage.items() if face in uses]
        charts.orient(face, {3: np.vstack(rows)})
    faces = {abs(f) for tag in group for f in support["regions"][tag]}
    for face in sorted(faces-plan.caps.keys()):
        # Horizontal trims toggle lateral coverage at their own height.
        events = defaultdict(set)
        for e in map(abs, support["trims"][face]):
            if e in plan.rims:
                events[offsets[plan.rims[e]]].symmetric_difference_update(pieces[e])
        active, strips = set(), []
        for level in range(len(heights)-1):
            active ^= events[level]
            for part in sorted(active):
                strip = np.array([[node(i, j, 2, face) for i, j in
                                   ((a, level), (b, level), (b, level+1), (a, level+1))]
                                  for a, b in segments[part]])
                charts.orient(face, {3: strip})
                strips.append(charts.blocks[2, face][3])
        if active ^ events[len(heights)-1] or not strips:
            raise ValueError("Unclosed lateral chart")
        charts.blocks[2, face] = {3: np.vstack(strips)}

    for tag in group:
        shell = set(map(abs, support["regions"][tag]))
        bricks = []
        for patch, uses in coverage.items():
            crossings = sorted(offsets[plan.caps[f]] for f in uses & shell)
            if len(crossings) % 2:
                raise ValueError("Unpaired cap crossing")
            for lower, upper in zip(crossings[::2], crossings[1::2]):
                bottom = sheet(patch, lower, 3, tag)
                for level in range(lower+1, upper+1):
                    top = sheet(patch, level, 3, tag)
                    bricks.append(np.column_stack((bottom, top)))
                    bottom = top
        cells = np.vstack(bricks)
        points = charts.points(cells.ravel()).reshape(-1, 8, 3)
        sweep_distortion("hex8", points, element_quality("hex8", points))
        if abs(cell_measures("hex8", points).sum()/support["volumes"][tag]-1) > .005:
            raise ValueError(f"Linear swept volume outside CAD budget on region {tag}")
        charts.blocks[3, tag] = {5: cells}
        support["hybrid"]["region_strategies"][tag] = "swept_hex"
