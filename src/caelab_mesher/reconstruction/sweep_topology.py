"""Intrinsic product decompositions of labelled CAD shells and integer trace constraints."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Wall:
    face: int
    bottom: tuple
    top: tuple
    left: tuple
    right: tuple


@dataclass(frozen=True)
class Product:
    source_faces: tuple
    target_faces: tuple
    walls: tuple
    sides: tuple
    patches: tuple = ()
    matches: tuple = ()
    score: tuple = ()

    def reversed(self):
        return Product(self.target_faces, self.source_faces,
                       tuple(Wall(w.face, w.top, w.bottom, _reverse(w.left), _reverse(w.right))
                             for w in self.walls), (), score=self.score)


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


def _caps(support, faces, rims):
    adjacent = defaultdict(set)
    smooth = set(support.get("smooth_edges", ()))
    incident = defaultdict(list)
    for face in faces:
        for edge in rims[face]:
            incident[edge].append(face)
    for edge, uses in incident.items():
        if len(uses) != 2:
            continue
        first, second = uses
        normals = support["normals"]
        if ((edge, first, second) in smooth or
                (first in normals and second in normals and
                 np.linalg.norm(np.cross(normals[first], normals[second])) <= 1e-7)):
            adjacent[first].add(second)
            adjacent[second].add(first)
    groups = [(face,) for face in faces]
    remaining = set(faces)
    while remaining:
        pending = {min(remaining)}
        cluster = set()
        while pending:
            face = pending.pop()
            cluster.add(face)
            pending.update(adjacent[face]-cluster)
        remaining -= cluster
        if len(cluster) > 1:
            groups.append(tuple(sorted(cluster)))
    for group in groups:
        uses = Counter(abs(edge) for face in group for edge in support["trims"][face])
        rim = {edge for edge, count in uses.items() if count == 1}
        degrees = Counter(vertex for edge in rim for vertex in support["edges"][edge])
        if set(degrees.values()) == {2} and max(uses.values()) <= 2:
            yield group, rim, {vertex for edge in uses for vertex in support["edges"][edge]}


def _correspondence(source, target, walls, rims, ends):
    if len(target) == 1:
        return ()
    if len(source) != len(target):
        return None
    mapping, vertices = {}, {}
    for wall in walls:
        if len(wall.bottom) != len(wall.top):
            return None
        for lower, upper in zip(wall.bottom, wall.top):
            mapping[abs(lower)] = upper if lower > 0 else -upper
            for start, finish in zip(_ends((lower,), ends), _ends((upper,), ends)):
                if vertices.setdefault(start, finish) != finish:
                    return None
    internal = set.union(*(rims[face] for face in target))-set(map(abs, mapping.values()))
    for edge in sorted(set.union(*(rims[face] for face in source))-mapping.keys()):
        pair = tuple(vertices.get(vertex) for vertex in ends[edge])
        choices = [sign*other for other in internal for sign in (1, -1)
                   if tuple(ends[other][::sign]) == pair]
        if len(choices) != 1:
            return None
        mapping[edge] = choices[0]
        internal.remove(abs(choices[0]))
    if internal or {frozenset(abs(mapping[edge]) for edge in rims[face]) for face in source} != {
            frozenset(rims[face]) for face in target}:
        return None
    return tuple(sorted(mapping.items()))


def product_candidates(support, region):
    """The wall correspondence must cover both caps and pair all linking paths."""
    faces = sorted(map(abs, support["regions"][region]))
    rims = {f: set(map(abs, support["trims"][f])) for f in faces}
    ends = support["edges"]
    if not rims or set(support["collapsed"]) & set.union(*rims.values()):
        return []
    plans = []
    for lower, upper in combinations(_caps(support, faces, rims), 2):
        if lower[2] & upper[2]:
            continue
        if len(lower[0]) < len(upper[0]):
            lower, upper = upper, lower
        source, base, _ = lower
        target, roof, _ = upper
        walls = []
        for face in faces:
            if face in source+target:
                continue
            wall = _wall(face, rims[face], base, roof, ends, support["trims"][face])
            if not wall or support["loop_counts"][face] != 1:
                break
            walls.append(wall)
        else:
            if not walls:
                continue
            caps = Counter(abs(e) for wall in walls for e in wall.bottom+wall.top)
            links = Counter(path for wall in walls for path in (wall.left, wall.right))
            if (caps != Counter(base | roof) or set(links.values()) != {2}
                    or len({_ends(path, ends)[0] for path in links}) != len(links)
                    or len({_ends(path, ends)[1] for path in links}) != len(links)):
                continue
            matches = _correspondence(source, target, walls, rims, ends)
            if matches is None:
                continue
            patches = tuple(four_sides(support, face) for face in source)
            sides = patches[0] if len(source) == 1 else ()
            planar = sum(face in support["planes"] for face in source+target)
            centers = [np.average([support["centers"][face] for face in group], axis=0,
                                  weights=[support["areas"][face] for face in group]) for group in (source, target)]
            separation = np.linalg.norm(centers[0]-centers[1])/support["diameter"]
            score = (-planar, -all(patches), -round(separation*1e8))
            plans.append(Product(source, target, tuple(walls), sides, patches, matches, score))
    return sorted(plans, key=lambda plan: (plan.score, plan.source_faces, plan.target_faces))


def joint_assignment(options, lengths, caps, prescribed, limit=256):
    """Branch on a conflicting shared face, keeping the best intrinsic rank bound."""
    tags = sorted(options)
    roles = defaultdict(dict)
    for slot, tag in enumerate(tags):
        for i, plan in enumerate(options[tag]):
            for face in plan.source_faces+plan.target_faces:
                roles[face].setdefault(slot, set()).add(i)
            for wall in plan.walls:
                roles[wall.face].setdefault(slot, set())
    shared = [uses for uses in roles.values() if len(uses) > 1]

    def bound(domains):
        indices = tuple(domain[0] for domain in domains)
        scores = [options[tag][index].score for tag, index in zip(tags, indices)]
        return tuple(map(sum, zip(*scores))), indices

    # Descend the cheapest branch first. Breadth-first enumeration can
    # exhaust the budget on independent, equally ranked layer choices
    # without ever reaching a feasible leaf. Keep the best certified leaf.
    pending = [tuple(tuple(range(len(options[tag]))) for tag in tags)]
    best = None
    reason = "Incompatible shared cap/wall roles"
    for _ in range(limit):
        if not pending:
            break
        domains = pending.pop()
        rank = bound(domains)
        if best is not None and rank >= best[0]:
            continue
        _, indices = rank
        conflict = next((uses for uses in shared
                         if len({indices[s] in choices for s, choices in uses.items()}) > 1), None)
        branches = []
        if conflict:
            for cap in (True, False):
                branch = list(domains)
                for slot, choices in conflict.items():
                    branch[slot] = tuple(i for i in domains[slot] if (i in choices) == cap)
                if all(branch):
                    branches.append(tuple(branch))
        else:
            chosen = {tag: options[tag][index] for tag, index in zip(tags, indices)}
            try:
                best = rank, chosen, divisions(chosen.values(), lengths, caps, prescribed)
                continue
            except ValueError as exc:
                reason = str(exc)
            # Roles agree but counts conflict. Partition the remaining
            # assignments by the first changed region.
            for slot, domain in enumerate(domains):
                if len(domain) > 1:
                    prefix = tuple((i,) for i in indices[:slot])
                    branches.append(prefix+(domain[1:],)+domains[slot+1:])
        pending.extend(sorted(branches, key=bound, reverse=True))
    if best is not None:
        return best[1:]
    if pending:
        reason = f"Joint sweep search budget exhausted: {reason}"
    raise ValueError(reason)


def divisions(plans, lengths, caps, prescribed):
    """Minimize integer deviation from rounded metric lengths under path equalities."""
    equal = []
    for plan in plans:
        first = plan.walls[0].left
        for wall in plan.walls:
            equal.extend(((wall.bottom, wall.top), (first, wall.left), (first, wall.right)))
        for sides in plan.patches:
            equal.extend(zip(sides[:2], sides[2:]))
        equal.extend(((lower,), (upper,)) for lower, upper in plan.matches)
    tags = sorted({abs(e) for pair in equal for path in pair for e in path})
    n = len(tags)
    target = [max(1, round(round(lengths[e]/caps[e], 8))) for e in tags]
    if all(len(a) == len(b) == 1 for a, b in equal):
        # Each equality class has a single count x. Raising x by one changes
        # its objective by k/(n+1) - 2*#(targets > x), for k <= n members.
        # Thus the unique free optimum is the largest target in the class.
        parent = {e: e for e in tags}

        def root(edge):
            while edge != parent[edge]:
                parent[edge] = parent[parent[edge]]
                edge = parent[edge]
            return edge

        for a, b in equal:
            left, right = root(abs(a[0])), root(abs(b[0]))
            parent[max(left, right)] = min(left, right)
        fixed, largest = {}, {}
        for edge, count in zip(tags, target):
            group = root(edge)
            largest[group] = max(largest.get(group, 0), count)
            if edge in prescribed and fixed.setdefault(group, prescribed[edge]) != prescribed[edge]:
                raise ValueError("Incompatible prescribed divisions on paired cap or linking paths")
        largest.update(fixed)
        return {e: largest[root(e)] for e in tags}

    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    slot = {e: i for i, e in enumerate(tags)}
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
