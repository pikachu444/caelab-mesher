"""Closed TRI3 surface admission and linear tetrahedron quality measures.

Independent implementation based on public definitions:

* a closed, consistently oriented 2-manifold has every edge used exactly twice
  with opposite directions (half-edge pairing);
* the enclosed signed volume follows from the divergence theorem,
  ``V = sum(dot(a, cross(b, c))) / 6`` over the oriented triangles;
* triangle/triangle and segment/triangle intersection tests use exact rational
  orientation predicates (``fractions.Fraction``) after an axis-aligned
  bounding-box sweep;
* the corner scaled Jacobian of a linear tetrahedron is the minimum over its
  four corners of ``det(e1, e2, e3) / (|e1| |e2| |e3|)`` scaled by ``sqrt(2)``
  so that the regular tetrahedron scores exactly one (the Verdict library
  definition).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import math
from pathlib import Path

from ..errors import PrepError
from .msh_worker import read_msh

RELATIVE_DEGENERACY = 1e-12
_SQRT2 = math.sqrt(2.0)
_TET_CORNERS = ((0, 1, 2, 3), (1, 2, 0, 3), (2, 0, 1, 3), (3, 0, 2, 1))


@dataclass(frozen=True)
class SurfaceGroup:
    dimension: int
    tag: int
    name: str
    triangle_ids: tuple[int, ...]


@dataclass(frozen=True)
class ClosedSurface:
    node_ids: tuple[int, ...]
    coordinates: tuple[tuple[float, float, float], ...]
    triangle_ids: tuple[int, ...]
    triangles: tuple[tuple[int, int, int], ...]
    length_unit: str
    signed_volume: float
    physical_groups: tuple[SurfaceGroup, ...]


def _fail(code, message, **details):
    raise PrepError(code, message, details)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _fraction_point(point):
    """Exact rational copy of a binary64 point."""
    return tuple(Fraction(float(value)) for value in point)


def _orient(a, b, c, d):
    """Sign of det(b - a, c - a, d - a) in exact arithmetic."""
    value = _dot(_sub(b, a), _cross(_sub(c, a), _sub(d, a)))
    return (value > 0) - (value < 0)


def _check_topology(triangles):
    """Require one closed, consistently oriented, edge-manifold shell."""
    rows = [tuple(int(v) for v in row) for row in triangles]
    if not rows:
        _fail("empty_surface", "The surface has no triangles.")
    keys = set()
    for index, row in enumerate(rows):
        if len(row) != 3 or len(set(row)) != 3:
            _fail("degenerate_triangle", "A surface triangle repeats a node.", triangle=index)
        key = tuple(sorted(row))
        if key in keys:
            _fail("duplicate_triangle", "Two surface triangles share the same three nodes.", triangle=index)
        keys.add(key)
    directed = defaultdict(list)
    for index, (a, b, c) in enumerate(rows):
        for edge in ((a, b), (b, c), (c, a)):
            directed[edge].append(index)
    for (a, b), owners in directed.items():
        if len(owners) != 1:
            _fail("inconsistent_orientation", "A directed surface edge is used twice.", edge=[a, b])
        if (b, a) not in directed:
            _fail("open_surface", "The surface has a boundary edge.", edge=[a, b])
    # Edge-connected components: a single shell is required.
    neighbours = defaultdict(set)
    for (a, b), owners in directed.items():
        other = directed[(b, a)][0]
        neighbours[owners[0]].add(other)
    seen, stack = {0}, [0]
    while stack:
        for nxt in neighbours[stack.pop()]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    if len(seen) != len(rows):
        _fail("disconnected_surface", "The surface has more than one connected shell.")
    # Vertex manifoldness: the triangles around each node form one fan.
    fans = defaultdict(list)
    for index, row in enumerate(rows):
        for node in row:
            fans[node].append(index)
    for node, around in fans.items():
        around_set = set(around)
        start = around[0]
        seen, stack = {start}, [start]
        while stack:
            for nxt in neighbours[stack.pop()] & around_set:
                if nxt not in seen and node in rows[nxt]:
                    seen.add(nxt)
                    stack.append(nxt)
        if len(seen) != len(around):
            _fail("nonmanifold_vertex", "Surface triangles meet at a pinched vertex.", node=node)


def _segment_hits_triangle(p, q, a, b, c):
    """Closed segment p-q meets closed triangle a-b-c (exact, coplanar aware)."""
    sp, sq = _orient(a, b, c, p), _orient(a, b, c, q)
    if sp == sq != 0:
        return False
    if sp == 0 and sq == 0:
        return _coplanar_segment_triangle(p, q, a, b, c)
    s1, s2, s3 = _orient(p, q, a, b), _orient(p, q, b, c), _orient(p, q, c, a)
    return not ((s1 > 0 or s2 > 0 or s3 > 0) and (s1 < 0 or s2 < 0 or s3 < 0))


def _drop_axis(a, b, c):
    n = _cross(_sub(b, a), _sub(c, a))
    axis = max(range(3), key=lambda i: abs(n[i]))
    keep = [i for i in range(3) if i != axis]
    return lambda p: (p[keep[0]], p[keep[1]])


def _orient2(a, b, c):
    value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (value > 0) - (value < 0)


def _segments_meet2(p, q, a, b):
    d1, d2 = _orient2(p, q, a), _orient2(p, q, b)
    d3, d4 = _orient2(a, b, p), _orient2(a, b, q)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return True

    def on(u, v, w):
        return (min(u[0], v[0]) <= w[0] <= max(u[0], v[0]) and min(u[1], v[1]) <= w[1] <= max(u[1], v[1]))

    return ((d1 == 0 and on(p, q, a)) or (d2 == 0 and on(p, q, b))
            or (d3 == 0 and on(a, b, p)) or (d4 == 0 and on(a, b, q)))


def _inside2(p, a, b, c):
    s = (_orient2(a, b, p), _orient2(b, c, p), _orient2(c, a, p))
    return not (min(s) < 0 < max(s))


def _coplanar_segment_triangle(p, q, a, b, c):
    project = _drop_axis(a, b, c)
    p2, q2, a2, b2, c2 = map(project, (p, q, a, b, c))
    if _inside2(p2, a2, b2, c2) or _inside2(q2, a2, b2, c2):
        return True
    return any(_segments_meet2(p2, q2, u, v) for u, v in ((a2, b2), (b2, c2), (c2, a2)))


def _triangles_intersect(t, u):
    """Closed triangles intersect (exact)."""
    return (any(_segment_hits_triangle(t[i], t[(i + 1) % 3], *u) for i in range(3))
            or any(_segment_hits_triangle(u[i], u[(i + 1) % 3], *t) for i in range(3)))


def _shared_only(left, right, points):
    """Triangles sharing nodes may touch only along their shared simplex."""
    shared = set(left) & set(right)
    if len(shared) == 2:
        # Edge neighbours: the opposite vertices must not fold onto each other.
        a, b = sorted(shared)
        x = next(n for n in left if n not in shared)
        y = next(n for n in right if n not in shared)
        pa, pb, px, py = (points[n] for n in (a, b, x, y))
        if _orient(pa, pb, px, py) != 0:
            return True
        project = _drop_axis(pa, pb, px)
        sx, sy = _orient2(project(pa), project(pb), project(px)), _orient2(project(pa), project(pb), project(py))
        return sx * sy < 0
    if len(shared) == 1:
        (s,) = shared
        tri_l = tuple(points[n] for n in left)
        tri_r = tuple(points[n] for n in right)
        l_rest = [points[n] for n in left if n != s]
        r_rest = [points[n] for n in right if n != s]
        if _segment_hits_triangle(*r_rest, *tri_l) or _segment_hits_triangle(*l_rest, *tri_r):
            return False
        return not (any(_edge_enters(points[s], end, l_rest) for end in r_rest)
                    or any(_edge_enters(points[s], end, r_rest) for end in l_rest))
    return not _triangles_intersect(tuple(points[n] for n in left), tuple(points[n] for n in right))


def _edge_enters(apex, end, others):
    """Edge apex-end runs into the triangle (apex, *others) beyond the apex."""
    u, v = others
    if _orient(apex, u, v, end) != 0:
        return False
    project = _drop_axis(apex, u, v)
    a, b, c, e = map(project, (apex, u, v, end))
    if _orient2(a, b, c) < 0:
        b, c = c, b
    return _orient2(a, b, e) >= 0 and _orient2(a, e, c) >= 0


def _check_intersections(triangles, coordinates, exact, triangle_ids):
    """Reject any pair of triangles that meet outside their shared simplex."""
    rows = [tuple(int(v) for v in row) for row in triangles]
    ids = list(triangle_ids)
    boxes = []
    for index, row in enumerate(rows):
        xyz = [coordinates[n] for n in row]
        boxes.append((min(p[0] for p in xyz), max(p[0] for p in xyz), index,
                      tuple(min(p[k] for p in xyz) for k in (1, 2)), tuple(max(p[k] for p in xyz) for k in (1, 2))))
    boxes.sort()
    active = []
    for low_x, high_x, index, low, high in boxes:
        active = [item for item in active if item[1] >= low_x]
        for _, _, other, olow, ohigh in active:
            if any(low[k] > ohigh[k] or olow[k] > high[k] for k in range(2)):
                continue
            if not _shared_only(rows[index], rows[other], exact):
                _fail("self_intersection", "Surface triangles intersect.",
                      triangle_ids=sorted((ids[index], ids[other])))
        active.append((low_x, high_x, index, low, high))


def _signed_volume(triangles, points):
    return math.fsum(_dot(points[a], _cross(points[b], points[c])) for a, b, c in triangles) / 6.0


def load_closed_surface(path, *, length_unit):
    """Admit one outward, closed, non-self-intersecting TRI3 shell from MSH 4.1."""
    if length_unit not in ("mm", "cm", "m"):
        _fail("unknown_length_unit", "Declare the source length unit explicitly: mm, cm or m.")
    try:
        data = read_msh(Path(path).expanduser().resolve())
    except (OSError, ValueError, UnicodeError) as exc:
        raise PrepError("invalid_surface_mesh", "Cannot read the complete MSH surface.", {"reason": str(exc)}) from exc
    coordinates = dict(zip(data["nodes"]["ids"], map(tuple, data["nodes"]["coordinates"])))
    triangle_ids, triangles, memberships = [], [], defaultdict(list)
    for block in data["blocks"]:
        if block["element_type"] in (15, 1):
            continue
        if block["element_type"] != 2:
            _fail("unsupported_surface_element", "Only TRI3 surface triangles are accepted.",
                  element_type=block["element_type"])
        for identifier, row in zip(block["ids"], block["connectivity"]):
            triangle_ids.append(int(identifier))
            triangles.append(tuple(int(v) for v in row))
            for tag in block["physical_tags"]:
                memberships[tag].append(int(identifier))
    _check_topology(triangles)
    used = sorted({n for row in triangles for n in row})
    xyz = {n: coordinates[n] for n in used}
    if any(not math.isfinite(v) for p in xyz.values() for v in p):
        _fail("nonfinite_geometry", "Surface coordinates must be finite.")
    scale = max((abs(v) for p in xyz.values() for v in p), default=0.0) or 1.0
    for index, (a, b, c) in enumerate(triangles):
        normal = _cross(_sub(xyz[b], xyz[a]), _sub(xyz[c], xyz[a]))
        if math.sqrt(_dot(normal, normal)) <= RELATIVE_DEGENERACY * scale * scale:
            _fail("degenerate_triangle", "A surface triangle has zero area.", triangle_id=triangle_ids[index])
    exact = {n: _fraction_point(p) for n, p in xyz.items()}
    _check_intersections(triangles, xyz, exact, triangle_ids)
    volume = _signed_volume(triangles, xyz)
    if not volume > 0:
        _fail("inward_surface", "The closed surface must be oriented with outward normals.", signed_volume=volume)
    names = {(g["dimension"], g["tag"]): g["name"] for g in data["physical_groups"]}
    groups = tuple(SurfaceGroup(2, tag, names.get((2, tag), ""), tuple(sorted(ids)))
                   for tag, ids in sorted(memberships.items()))
    return ClosedSurface(tuple(used), tuple(xyz[n] for n in used), tuple(triangle_ids), tuple(triangles),
                         length_unit, volume, groups)


def _coordinates(values, code):
    try:
        points = tuple(tuple(float(v) for v in point) for point in values)
    except (TypeError, ValueError):
        _fail(code, "Coordinates must be numeric 3D points.")
    if any(len(point) != 3 for point in points):
        _fail(code, "Coordinates must be 3D points.")
    return points


def tetra_metrics(points):
    """Signed volume, corner scaled Jacobian and longest/shortest edge ratio of a Tet4."""
    points = _coordinates(points, "invalid_tetrahedron")
    if len(points) != 4:
        _fail("invalid_tetrahedron", "TET4 metrics require exactly four points; higher-order nodes cannot be ignored.")
    result = {"signed_volume": None, "corner_scaled_jacobian": None, "edge_aspect_ratio": None, "problem": None}
    if any(not math.isfinite(v) for p in points for v in p):
        return {**result, "problem": "nonfinite_geometry"}
    lengths = [math.dist(points[i], points[j]) for i, j in combinations(range(4), 2)]
    if min(lengths) <= 0:
        return {**result, "problem": "zero_length_edge"}
    a, b, c, d = points
    det = _dot(_sub(b, a), _cross(_sub(c, a), _sub(d, a)))
    volume = det / 6.0
    aspect = max(lengths) / min(lengths)
    scaled = []
    for o, i, j, k in _TET_CORNERS:
        e1, e2, e3 = _sub(points[i], points[o]), _sub(points[j], points[o]), _sub(points[k], points[o])
        scaled.append(_SQRT2 * _dot(e1, _cross(e2, e3))
                      / (math.sqrt(_dot(e1, e1)) * math.sqrt(_dot(e2, e2)) * math.sqrt(_dot(e3, e3))))
    jacobian = max(-1.0, min(1.0, min(scaled)))
    result.update(signed_volume=volume, corner_scaled_jacobian=jacobian, edge_aspect_ratio=aspect)
    if abs(det) <= RELATIVE_DEGENERACY * max(lengths) ** 3:
        result["problem"] = "degenerate_tetrahedron"
    elif det < 0:
        result["problem"] = "inverted_tetrahedron"
    return result


def _star_quality(star, coordinates):
    worst = math.inf
    for tet in star:
        metrics = tetra_metrics([coordinates[n] for n in tet])
        if metrics["problem"] or metrics["signed_volume"] <= 0:
            return -math.inf
        worst = min(worst, metrics["corner_scaled_jacobian"])
    return worst


def smooth_tet4(node_ids, coordinates, tetrahedra, boundary_node_ids, *, iterations=2, relaxation=.5):
    """Laplacian smoothing of interior nodes in ascending ID order.

    A node moves toward the centroid of its edge neighbours by ``relaxation``
    times the full step; a step that inverts an incident tetrahedron or lowers
    the incident minimum scaled Jacobian is halved, up to six times, and
    otherwise skipped. Boundary nodes never move. Returns the new coordinates in
    ``node_ids`` order and a report.
    """
    if type(iterations) is not int or iterations < 0:
        _fail("invalid_smoothing", "Iterations must be a nonnegative integer.")
    if type(relaxation) not in (int, float) or not math.isfinite(relaxation) or not 0 < relaxation <= 1:
        _fail("invalid_smoothing", "Relaxation must be finite and in (0, 1].")
    ids = [int(i) for i in node_ids]
    xyz = dict(zip(ids, _coordinates(coordinates, "invalid_smoothing")))
    if len(xyz) != len(ids):
        _fail("invalid_smoothing", "Node IDs must be unique and match the coordinates.")
    tets = [tuple(int(n) for n in row[:4]) for row in tetrahedra]
    if any(n not in xyz for tet in tets for n in tet):
        _fail("invalid_smoothing", "A tetrahedron references an unknown node.")
    fixed = {int(n) for n in boundary_node_ids}
    stars, neighbours = defaultdict(list), defaultdict(set)
    for tet in tets:
        for n in tet:
            stars[n].append(tet)
            neighbours[n].update(m for m in tet if m != n)
    moved = rejected = 0
    for _ in range(iterations):
        for node in sorted(n for n in stars if n not in fixed):
            around = sorted(neighbours[node])
            target = tuple(math.fsum(xyz[m][k] for m in around) / len(around) for k in range(3))
            origin = xyz[node]
            before = _star_quality(stars[node], xyz)
            step = float(relaxation)
            for _attempt in range(7):
                candidate = tuple(o + step * (t - o) for o, t in zip(origin, target))
                xyz[node] = candidate
                if candidate != origin and _star_quality(stars[node], xyz) >= before:
                    moved += 1
                    break
                xyz[node] = origin
                step /= 2
            else:
                rejected += 1
    report = {"method": "interior_laplacian", "iterations": iterations, "relaxation": float(relaxation),
              "accepted_moves": moved, "rejected_moves": rejected, "fixed_nodes": len(fixed & set(xyz))}
    return [xyz[i] for i in ids], report


__all__ = ["ClosedSurface", "SurfaceGroup", "load_closed_surface", "smooth_tet4", "tetra_metrics"]
