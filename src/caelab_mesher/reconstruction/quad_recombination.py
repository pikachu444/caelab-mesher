"""Paired triangles and projected, independent surface-star transactions."""
from collections import defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .linear_quality import element_quality


def _dual(triangles, fixed):
    uses = defaultdict(list)
    for index, tri in enumerate(triangles.tolist()):
        for i, a in enumerate(tri):
            b = tri[(i+1) % 3]
            key = min(a, b), max(a, b)
            if key not in fixed:
                uses[key].append((index, a, b, tri[i-1]))
    for key in sorted(uses):
        if len(uses[key]) == 2:
            (i, a, b, c), (j, u, v, d) = uses[key]
            if (u, v) != (b, a) or c == d:
                raise ValueError("Inconsistent oriented triangle adjacency")
            yield (i, j), (a, d, b, c)


def _matching(pairs, scores, size):
    """Binary dual-edge packing, including odd cycles. Columns follow sorted trace IDs."""
    n = len(pairs)
    incidence = csc_matrix((np.ones(2*n), (pairs.ravel(), np.repeat(np.arange(n), 2))),
                           shape=(size, n))
    # The sum of all tie terms is below one unit of quantized quality.
    weights = np.rint(scores*1e6) + (n-np.arange(n))/(n*(n+1.))
    result = milp(-weights, integrality=1, bounds=Bounds(0, 1),
                  constraints=LinearConstraint(incidence, 0, 1), options={"mip_rel_gap": 0.})
    if not result.success:
        raise ValueError("Surface dual matching failed")
    return result.x > .5


def _scores(points, cells, witness):
    patch = points[cells]
    normals, valid = witness(patch.mean(axis=1))
    family = "quad4" if cells.shape[1] == 4 else "tri3"
    q = element_quality(family, patch, normal=normals, report_singular=True)
    return np.where(valid & (q.determinant_lower > 0), np.minimum(q.sj, q.sicn), -1.)


def _smooth(points, groups, fixed, project, witness):
    neighbors, conflicts = defaultdict(set), defaultdict(set)
    for cells in groups:
        for row in cells.tolist():
            for i, v in enumerate(row):
                neighbors[v].update((row[i-1], row[(i+1) % len(row)]))
                conflicts[v].update(row)
    colors = {}
    for v in sorted(neighbors.keys()-fixed):
        busy = {colors[u] for u in conflicts[v] if u in colors}
        colors[v] = next(i for i in range(len(busy)+1) if i not in busy)
    for color in sorted(set(colors.values())):
        moving = np.array([v for v, c in colors.items() if c == color])
        current = points[moving]
        delta = np.array([(points[sorted(neighbors[v])]-p).mean(axis=0)
                          for v, p in zip(moving, current)])
        trial, valid = project(current+delta/3)
        # No two vertices of one color share a cell. Test the entire star
        # before committing a move, including cells across family boundaries.
        trial_points = points.copy()
        trial_points[moving] = trial
        lookup = np.full(len(points), -1)
        lookup[moving] = np.arange(len(moving))
        before = np.full(len(moving), np.inf)
        after = before.copy()
        for cells in groups:
            owner = lookup[cells].max(axis=1)
            touched = owner >= 0
            if not touched.any():
                continue
            old = _scores(points, cells[touched], witness)
            new = _scores(trial_points, cells[touched], witness)
            index = owner[touched]
            np.minimum.at(before, index, old)
            np.minimum.at(after, index, new)
            np.logical_and.at(valid, index, new >= (.15 if cells.shape[1] == 4 else .025))
        take = valid & (after > before+1e-8)
        points[moving[take]] = trial[take]


def recombine(points, triangles, traces, project, witness):
    """Use local dense indices. Only free face vertices may change."""
    fixed = {tuple(sorted(edge)) for edge in traces}
    candidates = list(_dual(triangles, fixed))
    if not candidates:
        return {2: triangles}
    pairs, quads = map(np.array, zip(*candidates))
    scores = _scores(points, quads, witness)
    eligible = scores >= .15
    if not eligible.any():
        return {2: triangles}
    chosen = _matching(pairs[eligible], scores[eligible], len(triangles))
    groups = {3: quads[eligible][chosen]}
    keep = np.ones(len(triangles), bool)
    keep[pairs[eligible][chosen]] = False
    if keep.any():
        groups[2] = triangles[keep]
    _smooth(points, groups.values(), {v for edge in fixed for v in edge}, project, witness)
    return groups
