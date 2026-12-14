"""Conservative final-position intersection check around a changed Tri3 skin.

This checks changed triangles against all nonadjacent surface triangles. It
does not certify the intermediate deformation path or a continuous CAD face.
Shared-node pairs are excluded and reported separately. The caller separately
checks the oriented complex and positive volume cells; this helper does not
claim a proof of global injectivity for their shared-node neighborhoods.
"""
from __future__ import annotations

import numpy as np


def triangle_separating_gap(first, second):
    """Return a separating projection gap, or <= 0 for a possible intersection.

Both plane normals, nine edge cross products, and six in-plane edge normals
are used. The latter also separate coplanar triangles. Computation in local,
dimensionless coordinates avoids unit-dependent axis rejection.
    """
    return triangle_separating_axis(first, second)[0]


def triangle_separating_axis(first, second):
    """Return the largest tested gap and its unit axis from second to first."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    origin = .5 * (first.mean(0) + second.mean(0))
    edges_a = np.roll(first, -1, axis=0) - first
    edges_b = np.roll(second, -1, axis=0) - second
    scale = max(np.linalg.norm(edges_a, axis=1).max(), np.linalg.norm(edges_b, axis=1).max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Degenerate comparison triangles')
    a, b = (first-origin) / scale, (second-origin) / scale
    ea, eb = edges_a / scale, edges_b / scale
    na, nb = np.cross(ea[0], ea[1]), np.cross(eb[0], eb[1])
    axes = np.vstack((na, nb, np.cross(ea[:, None, :], eb[None, :, :]).reshape(-1, 3),
                      np.cross(na, ea), np.cross(nb, eb)))
    lengths = np.linalg.norm(axes, axis=1)
    usable = lengths > 64 * np.finfo(float).eps
    if not np.any(usable):
        raise ValueError('Degenerate comparison triangles')
    axes = axes[usable] / lengths[usable, None]
    pa, pb = a @ axes.T, b @ axes.T
    forward = pa.min(0) - pb.max(0)
    backward = pb.min(0) - pa.max(0)
    gaps = np.maximum(forward, backward)
    i = np.argmax(gaps)
    direction = axes[i] if forward[i] > backward[i] else -axes[i]
    return float(scale * gaps[i]), direction


def changed_skin_nonadjacent_clearance(reference_points, points, triangles, *, check_budget=None,
                                       changed_nodes=None, collect_all=False):
    """Reject possible final intersections involving a changed nonadjacent pair.

The sphere tree is only a broad-phase candidate filter. Every retained pair
also passes exact AABB filtering before the full triangle separating-axis
test. Touching at or below floating-point tolerance is conservatively refused.
Set collect_all to enumerate every suspect pair for joint repair. The
default audit stops at the first such pair.
    """
    from scipy.spatial import cKDTree
    points = np.asarray(points)
    triangles = np.asarray(triangles)
    if changed_nodes is None:
        changed_nodes = np.any(points != reference_points, axis=1)
    else:
        changed_nodes = np.asarray(changed_nodes)
        if reference_points is not None or changed_nodes.shape != (len(points),) or changed_nodes.dtype != bool:
            raise ValueError("Explicit changed-node mask requires new topology and no reference points")
    changed = np.flatnonzero(changed_nodes[triangles].any(axis=1))
    report = {
        "changed_triangles": len(changed), "aabb_pairs": 0, "shared_node_pairs_excluded": 0,
        "nonadjacent_sat_pairs": 0, "possible_intersections": [], "accepted": True,
        "scope": "Final changed linear triangles versus all nonadjacent linear skin triangles",
    }
    if not len(changed):
        return report
    xyz = points[triangles]
    low, high = xyz.min(axis=1), xyz.max(axis=1)
    centers = .5 * (low+high)
    radii = np.linalg.norm(high-low, axis=1) / 2
    epsilon = 64 * np.finfo(float).eps * max(float(np.abs(xyz).max()), float(np.ptp(xyz.reshape(-1, 3), axis=0).max()), np.finfo(float).tiny)
    report['projection_tolerance'] = epsilon
    # Tighten the conservative broad phase for graded meshes. A single
    # remote large triangle should not set the search radius for every
    # pair of small triangles. Each band uses its actual maximum radius.
    bands = np.frexp(radii)[1] // 2
    trees = []
    for band in np.unique(bands):
        group = np.flatnonzero(bands == band)
        trees.append((group, cKDTree(centers[group]), radii[group].max()))
    changed_mask = np.zeros(len(triangles), bool)
    changed_mask[changed] = True
    minimum_gap = np.inf
    # Record the running AABB count with every nonadjacent pair. If the
    # audit stops mid-batch it must report only the prefix actually tested.
    def pairs():
        for i in changed:
            if check_budget is not None:
                check_budget()
            candidates = np.concatenate([
                group[tree.query_ball_point(centers[i], radii[i]+maximum+4*epsilon)]
                for group, tree, maximum in trees])
            candidates = candidates[np.all(high[candidates] >= low[i]-epsilon, axis=1)
                                    & np.all(low[candidates] <= high[i]+epsilon, axis=1)]
            for j in candidates:
                if i == j or (changed_mask[j] and j < i):
                    continue
                report['aabb_pairs'] += 1
                if np.any(triangles[i, :, None] == triangles[j, None, :]):
                    report['shared_node_pairs_excluded'] += 1
                    continue
                if check_budget is not None:
                    check_budget()
                yield i, j, report['aabb_pairs']

    from itertools import islice
    iterator = pairs()
    # Preserve callback ordering when the caller supplies a time budget.
    batch_size = 256 if check_budget is None else 1
    while batch := list(islice(iterator, batch_size)):
        left, right, _ = zip(*batch)
        gaps = _separating_gaps(xyz[list(left)], xyz[list(right)], epsilon)
        for (i, j, count), gap in zip(batch, gaps):
            report['nonadjacent_sat_pairs'] += 1
            minimum_gap = min(minimum_gap, float(gap))
            if gap <= epsilon:
                report['possible_intersections'].append([int(i), int(j)])
                report['accepted'] = False
                if not collect_all:
                    report['aabb_pairs'] = count
                    report['shared_node_pairs_excluded'] = count - report['nonadjacent_sat_pairs']
                    report['minimum_separating_gap'] = minimum_gap
                    return report
    report['minimum_separating_gap'] = minimum_gap if np.isfinite(minimum_gap) else None
    return report


def _separating_gaps(first, second, epsilon):
    """Evaluate the same 17 axes in small batches, retaining scalar borderline decisions."""
    def scalar():
        for a, b in zip(first, second):
            yield triangle_separating_gap(a, b)

    if len(first) < 8:
        return scalar()
    a, b = np.asarray(first, float), np.asarray(second, float)
    origin = .5 * (a.mean(axis=1, keepdims=True) + b.mean(axis=1, keepdims=True))
    ea, eb = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
    scale = np.maximum(np.linalg.norm(ea, axis=2).max(axis=1), np.linalg.norm(eb, axis=2).max(axis=1))
    if not np.all(np.isfinite(scale) & (scale > 0)):
        return scalar()
    size = scale[:, None, None]
    a, b, ea, eb = (a-origin)/size, (b-origin)/size, ea/size, eb/size
    na = np.cross(ea[:, 0], ea[:, 1])[:, None, :]
    nb = np.cross(eb[:, 0], eb[:, 1])[:, None, :]
    crosses = np.cross(ea[:, :, None, :], eb[:, None, :, :]).reshape(-1, 9, 3)
    axes = np.concatenate((na, nb, crosses, np.cross(na, ea), np.cross(nb, eb)), axis=1)
    lengths = np.linalg.norm(axes, axis=2)
    tiny = 64 * np.finfo(float).eps
    usable = lengths > tiny
    if not np.all(usable.any(axis=1)):
        return scalar()
    axes /= np.where(usable, lengths, 1.)[:, :, None]
    pa, pb = a @ axes.transpose(0, 2, 1), b @ axes.transpose(0, 2, 1)
    gaps = np.maximum(pa.min(1) - pb.max(1), pb.min(1) - pa.max(1))
    result = scale * np.where(usable, gaps, -np.inf).max(1)
    for row in np.flatnonzero(~np.isfinite(result) | (result <= epsilon + 8*tiny*scale)):
        result[row] = triangle_separating_gap(first[row], second[row])
    return result
