"""Intrinsic product decompositions of labelled CAD shells and integer trace constraints."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


@dataclass(frozen=True)
class Wall:
    face: int
    bottom: tuple
    top: tuple
    left: tuple
    right: tuple


@dataclass(frozen=True)
class Product:
    source: int
    target: int
    walls: tuple
    sides: tuple

    def reversed(self):
        return Product(self.target, self.source,
                       tuple(Wall(w.face, w.top, w.bottom, _reverse(w.left), _reverse(w.right))
                             for w in self.walls), self.sides)


def components(regions):
    """One transaction per face-connected component of the material adjacency graph."""
    incident = defaultdict(set)
    for tag, shell in regions.items():
        for face in shell:
            incident[abs(face)].add(tag)
    remaining = set(regions)
    while remaining:
        pending = {min(remaining)}
        group = set()
        while pending:
            tag = pending.pop()
            group.add(tag)
            for face in regions[tag]:
                pending.update(incident[abs(face)]-group)
        remaining -= group
        yield sorted(group)


def _path(edges, ends, start=None):
    """Order a non-branching topological path, allowing a closed rim."""
    todo = set(edges)
    degrees = Counter(v for e in todo for v in ends[e])
    tips = sorted(v for v, degree in degrees.items() if degree == 1)
    if not todo or max(degrees.values()) > 2 or len(tips) not in (0, 2):
        return ()
    if start is None:
        start = min(tips or degrees)
    result = []
    while todo:
        edge = min((e for e in todo if start in ends[e]), default=None)
        if edge is None:
            return ()
        a, b = ends[edge]
        result.append(edge if a == start else -edge)
        start = b if a == start else a
        todo.remove(edge)
    return tuple(result)


def _ends(path, ends):
    return ends[abs(path[0])][int(path[0] < 0)], ends[abs(path[-1])][int(path[-1] > 0)]


def _reverse(path):
    return tuple(-e for e in reversed(path))


def four_sides(support, face):
    """Suppress degree-two straight trim splits only for the logical chart."""
    edges = list(map(abs, support["trims"][face]))
    if support["loop_counts"][face] != 1 or len(edges) != len(set(edges)) or len(edges) < 4:
        return ()
    ends = support["edges"]
    loop = _path(edges, ends)
    if not loop or _ends(loop, ends)[0] != _ends(loop, ends)[1]:
        return ()
    lines = set(support["lines"])
    points = support["vertices"]
    corners = []
    for i, edge in enumerate(loop):
        prev = loop[i-1]
        if abs(prev) in lines and abs(edge) in lines:
            a, b = _ends((prev,), ends)
            _, c = _ends((edge,), ends)
            u, v = np.subtract(points[b], points[a]), np.subtract(points[c], points[b])
            if u @ v > 0 and np.linalg.norm(np.cross(u, v)) <= 1e-7*(u @ v):
                continue
        corners.append(i)
    if len(corners) != 4:
        return ()
    return tuple((loop+loop)[a:b] for a, b in zip(corners, corners[1:]+[corners[0]+len(loop)]))


def _wall(face, rim, base, roof, ends, trims):
    lower, upper = rim & base, rim & roof
    links = rim-lower-upper
    joints = {v for e in links for v in ends[e]}

    def cap_path(edges):
        # A subdivided periodic rim must start where the two seam uses meet it.
        anchors = joints.intersection(v for e in edges for v in ends[e])
        return _path(edges, ends, min(anchors)) if anchors else ()

    bottom, top = cap_path(lower), cap_path(upper)
    if not bottom or not top:
        return None
    start, finish = _ends(bottom, ends)
    targets = set(_ends(top, ends))

    def follow(origin):
        first = origin
        route = []
        while origin not in targets:
            choices = [e for e in links if origin in ends[e] and e not in route]
            if len(choices) != 1:
                return ()
            e = choices[0]
            route.append(e)
            origin = ends[e][int(ends[e][0] == origin)]
        return _path(route, ends, first)

    left, right = follow(start), follow(finish)
    if not left or not right or set(map(abs, left+right)) != links:
        return None
    paired = _ends(left, ends)[1], _ends(right, ends)[1]
    if start == finish:
        # Opposite wall traces run in opposite senses in the oriented wire.
        if (bottom[0] in trims) == (top[0] in trims):
            top = _reverse(top)
    elif paired == _ends(top, ends)[::-1]:
        top = _reverse(top)
    if paired != _ends(top, ends):
        return None
    return Wall(face, bottom, top, left, right)


def product_candidates(support, region):
    """The wall correspondence must cover both caps and pair all linking paths."""
    faces = sorted(map(abs, support["regions"][region]))
    rims = {f: set(map(abs, support["trims"][f])) for f in faces}
    ends = support["edges"]
    if not rims or set(support["collapsed"]) & set.union(*rims.values()):
        return []
    vertices = {f: {v for e in rim for v in ends[e]} for f, rim in rims.items()}
    plans = []
    for source, target in combinations(faces, 2):
        if (vertices[source] & vertices[target] or
                support["loop_counts"][source] != support["loop_counts"][target]):
            continue
        walls = []
        for face in faces:
            if face in (source, target):
                continue
            wall = _wall(face, rims[face], rims[source], rims[target], ends, support["trims"][face])
            if not wall or support["loop_counts"][face] != 1:
                break
            walls.append(wall)
        else:
            if not walls:
                continue
            caps = Counter(abs(e) for wall in walls for e in wall.bottom+wall.top)
            links = Counter(path for wall in walls for path in (wall.left, wall.right))
            if (caps != Counter(rims[source] | rims[target]) or set(links.values()) != {2}
                    or len({_ends(path, ends)[0] for path in links}) != len(links)
                    or len({_ends(path, ends)[1] for path in links}) != len(links)):
                continue
            plans.append(Product(source, target, tuple(walls), four_sides(support, source)))

    def rank(plan):
        a, b = plan.source, plan.target
        planar = sum(f in support["planes"] for f in (a, b))
        separation = np.linalg.norm(np.subtract(support["centers"][a], support["centers"][b]))
        return -planar, -bool(plan.sides), -round(separation/support["diameter"], 8), a, b

    return sorted(plans, key=rank)


def divisions(plans, lengths, caps, prescribed):
    """Minimize integer deviation from rounded metric lengths under path equalities."""
    equal = []
    for plan in plans:
        first = plan.walls[0].left
        for wall in plan.walls:
            equal.extend(((wall.bottom, wall.top), (first, wall.left), (first, wall.right)))
        if plan.sides:
            equal.extend(zip(plan.sides[:2], plan.sides[2:]))
    tags = sorted({abs(e) for pair in equal for path in pair for e in path})
    slot = {e: i for i, e in enumerate(tags)}
    n = len(tags)
    target = [max(1, round(round(lengths[e]/caps[e], 8))) for e in tags]
    # Each deviation variable bounds both signed residuals. Prefer refinement
    # over coarsening if compatible traces have different metric lengths.
    entries = []
    for i, (a, b) in enumerate(equal):
        for path, sign in ((a, 1), (b, -1)):
            entries.extend((i, slot[abs(e)], sign) for e in path)
    m = len(equal)
    for i in range(n):
        entries.extend(((m+i, i, 1), (m+i, n+i, -1), (m+n+i, i, -1), (m+n+i, n+i, -1)))
    row, col, value = zip(*entries)
    matrix = coo_matrix((value, (row, col)), shape=(m+2*n, 2*n)).tocsc()
    lower = np.r_[np.zeros(m), np.full(2*n, -np.inf)]
    upper = np.r_[np.zeros(m), target, -np.array(target)]
    bounds = Bounds([prescribed.get(e, 1) for e in tags]+[0]*n,
                    [prescribed.get(e, np.inf) for e in tags]+[np.inf]*n)
    result = milp(np.r_[np.full(n, -1+1/(n+1)), np.ones(n)], integrality=np.r_[np.ones(n), np.zeros(n)],
                  bounds=bounds, constraints=LinearConstraint(matrix, lower, upper),
                  options={"mip_rel_gap": 0.})
    if not result.success:
        raise ValueError("Incompatible prescribed divisions on paired cap or linking paths")
    return dict(zip(tags, np.rint(result.x[:n]).astype(int).tolist()))
