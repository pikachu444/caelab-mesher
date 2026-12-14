"""Try interior cavity subdivisions on a CAD reference and bounded trial together.

The oriented cavity and the connectivity must be identical on both meshes.
Only an improvement is returned. Full CAD audits are still required.
"""
from itertools import combinations

import numpy as np

from .tet_envelope import FLOORS, _cross, _sphere_step
from .tet_seed_smoothing import tet_quality
from .tet_star_fill import _shell
from .tet_topology_repair import _complex, _oriented_boundary, _quality_and_volume


def _centre(xyz, shell, initial):
    """Look for a point visible from the complete cavity boundary."""
    from scipy.optimize import minimize

    tri = xyz[shell]
    normals = _cross(tri)
    area = np.linalg.norm(normals, axis=1)
    if np.any(area <= 0):
        return None
    normals /= area[:, None]
    size = np.sqrt(area)
    centres = tri.mean(1)

    def objective(v):
        heights = ((v - tri[:, 0]) * normals).sum(1)
        deficit = np.maximum((heights + .18*size) / size, 0.)
        offset = v - centres
        lengths = np.linalg.norm(offset, axis=1)
        grad = 2*(deficit / size) @ normals + 2.e-4*offset.sum(0)
        return deficit @ deficit + 1.e-4*(lengths @ lengths), grad

    result = minimize(objective, initial, jac=True, method='BFGS')
    if not np.all(((result.x - tri[:, 0])*normals).sum(1) < 0):
        return None
    return result.x


def _cavities(tets, bad):
    """Propose whole edge rings and connected weak fans at a vertex."""
    choices = set()
    incident = {}
    for i in np.flatnonzero(bad):
        for vertex in tets[i]:
            incident.setdefault(vertex, []).append(i)
    stars = {i: np.flatnonzero((tets == i).any(1)) for i in incident}
    for i, rows in incident.items():
        if len(rows) > 1:
            for row in rows:
                connected = np.isin(tets[rows], tets[row]).sum(1) >= 2
                choices.add(tuple(np.asarray(rows)[connected]))
        for j in np.unique(tets[rows]):
            if i < j:
                choices.add(tuple(np.intersect1d(stars[i], stars[j], assume_unique=True)))
    eligible = [list(rows) for rows in choices if 2 <= len(rows) <= 24]
    return sorted(eligible, key=lambda rows: (-int(bad[rows].sum()), len(rows), rows))


def _replacement(ref, xyz, tets, skin, rows, moving, boundary, radius, bad):
    old = tets[rows]
    shell = _shell(old)
    ids = np.unique(shell)
    if 2*len(ids) != len(shell)+4 or not np.array_equal(ids, np.unique(old)):
        return None
    # A closed link at the added point must be one triangulated sphere.
    edges = np.sort(np.concatenate([shell[:, [i, j]] for i, j in combinations(range(3), 2)]), axis=1)
    unique, counts = np.unique(edges, return_counts=True, axis=0)
    if not np.all(counts == 2):
        return None
    seen = {ids[0]}
    while True:
        previous = len(seen)
        for a, b in unique:
            if a in seen or b in seen:
                seen.update((a, b))
        if len(seen) == previous:
            break
    if len(seen) != len(ids):
        return None
    # The reference may contain very poor cells, but it must stay positive.
    centre = _centre(ref, shell, ref[old].mean((0, 1)))
    if centre is None:
        return None
    child = np.column_stack((np.full(len(shell), len(xyz)), shell))
    if _oriented_boundary(child) != _oriented_boundary(old):
        return None
    r = np.vstack((ref, centre))
    try:
        _quality_and_volume(r, child)
    except ValueError:
        return None
    initial = _centre(xyz, shell, xyz[old].mean((0, 1)))
    trial = np.vstack((xyz, centre if initial is None else initial))
    free = ids[moving[ids]]
    adjacent = np.isin(tets, free).any(axis=1)
    adjacent[rows] = False
    affected = np.vstack((tets[adjacent], child)).astype(np.int32)
    faces = skin[np.isin(skin, free).any(axis=1)]
    _sphere_step(r, trial, affected, faces, np.r_[free, len(xyz)], np.r_[boundary[free], False], radius)
    q = tet_quality(trial[affected])
    if not np.all(np.isfinite(q) & (q > 0.)):
        return None
    if np.any(q < FLOORS, axis=1).sum() >= bad[rows].sum()+bad[adjacent].sum():
        return None
    if np.any((_cross(trial[faces])*_cross(ref[faces])).sum(axis=1) <= 0):
        return None
    return r, trial, np.vstack((np.delete(tets, rows, axis=0), child))


def refine_pair(points, candidate, tet, skin, frozen, radius, *, max_trials=160, max_added=32):
    """Work on complete local stars. Fixed exterior nodes cannot change."""
    q, _ = _quality_and_volume(candidate, tet)
    weak = (q < FLOORS).any(1)
    stats = {'before': int(weak.sum()), 'after': int(weak.sum()), 'insertions': 0, 'trials': 0}
    if not weak.any() or weak.sum() > 128:
        return points, candidate, tet, stats
    selected = np.zeros(len(points), bool)
    selected[tet[weak]] = True
    selected[tet[selected[tet].any(1)]] = True
    selected[frozen] = False
    local = selected[tet].any(1) | weak
    ids, indices = np.unique(tet[local], return_inverse=True)
    cells = indices.reshape(-1, 4)
    faces = np.searchsorted(ids, skin[selected[skin].any(1)])
    moving = selected[ids]
    boundary = np.isin(ids, skin)
    ref, xyz = points[ids], candidate[ids]
    while stats['after'] and stats['insertions'] < max_added and stats['trials'] < max_trials:
        bad = (tet_quality(xyz[cells]) < FLOORS).any(1)
        for rows in _cavities(cells, bad):
            if stats['trials'] >= max_trials:
                break
            stats['trials'] += 1
            result = _replacement(ref, xyz, cells, faces, rows, moving, boundary, radius, bad)
            if result is not None:
                ref, xyz, cells = result
                stats['insertions'] += 1
                stats['after'] = int((tet_quality(xyz[cells]) < FLOORS).any(1).sum())
                moving = np.r_[moving, True]
                boundary = np.r_[boundary, False]
                break
        else:
            break
    if not stats['insertions']:
        return points, candidate, tet, stats
    new_ids = np.r_[ids, np.arange(len(points), len(points)+stats['insertions'])]
    r = np.vstack((points, ref[len(ids):]))
    trial = np.vstack((candidate, xyz[len(ids):]))
    trial[ids] = xyz[:len(ids)]
    result = np.vstack((tet[~local], new_ids[cells]))
    _complex(result, skin)
    if not np.array_equal(trial[frozen], points[frozen]):
        raise ValueError('Paired cavity changed protected nodes')
    return r, trial, result, stats
