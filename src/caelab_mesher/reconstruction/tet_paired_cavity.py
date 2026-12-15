"""Try interior cavity subdivisions on a CAD reference and bounded trial together.

The oriented cavity and the connectivity must be identical on both meshes.
Only an improvement is returned. Full CAD audits are still required.
"""
import numpy as np

from .tet_envelope import FLOORS
from .tet_optimizer import _cross, _sphere_step
from .linear_quality import tet_trial_quality as tet_quality
from .mesh_complex import TetComplex, _complex, _shell, _quality_and_volume


def _centre(xyz, shell, initial):
    """Look for a point visible from the complete cavity boundary."""
    from scipy.optimize import minimize

    tri = xyz[shell]-initial
    h = np.linalg.norm(tri, axis=2).max()
    if h <= 0:
        return None
    tri /= h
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
        offset = (v-centres)/size[:, None]
        lengths = np.linalg.norm(offset, axis=1)
        grad = 2*(deficit / size) @ normals + 2.e-4*(offset/size[:, None]).sum(0)
        return deficit @ deficit + 1.e-4*(lengths @ lengths), grad

    result = minimize(objective, np.zeros(3), jac=True, method='BFGS')
    if not np.all(((result.x - tri[:, 0])*normals).sum(1) < 0):
        return None
    return initial+h*result.x


def _cavities(tets, bad, *, mesh=None):
    """Propose whole edge rings and connected weak fans at a vertex."""
    from .mesh_complex import _incidence
    if mesh is None:
        stars, links, _, _ = _incidence(tets, np.ones(len(tets), int), range(len(tets)))
    else:
        stars, links = mesh.vertex_stars, mesh.edge_links
    choices = set()
    for v in np.unique(tets[bad]):
        rows = np.array([i for i in stars[v] if bad[i]], dtype=int)
        if len(rows) > 1:
            for row in rows:
                connected = np.isin(tets[rows], tets[row]).sum(1) >= 2
                choices.add(tuple(rows[connected]))
        for j in np.unique(tets[rows]):
            if v < j:
                choices.add(links[v, j])
    eligible = [list(rows) for rows in choices if 2 <= len(rows) <= 24]
    return sorted(eligible, key=lambda rows: (-int(bad[rows].sum()), len(rows), rows))


def _replacement(ref, xyz, tets, skin, rows, moving, boundary, radius, bad, *, mesh=None):
    mesh = mesh if mesh is not None else TetComplex(xyz, tets, reference_points=ref)
    old = tets[rows]
    shell = _shell(old)
    ids = np.unique(shell)
    if not np.array_equal(ids, np.unique(old)):
        return None
    centre = _centre(ref, shell, ref[old].mean((0, 1)))
    if centre is None:
        return None
    initial = _centre(xyz, shell, xyz[old].mean((0, 1)))
    child = np.column_stack((np.full(len(shell), len(xyz)), shell))
    r = np.vstack((ref, centre))
    trial = np.vstack((xyz, centre if initial is None else initial))
    free = ids[moving[ids]]
    adjacent = np.setdiff1d(mesh.star_rows(free), rows)
    affected = np.vstack((tets[adjacent], child))
    faces = skin[np.isin(skin, free).any(axis=1)]
    _sphere_step(r, trial, affected, faces, np.r_[free, len(xyz)], np.r_[boundary[free], False], radius)
    q = tet_quality(trial[affected])
    if not np.all(np.isfinite(q) & (q > 0.)):
        return None
    if np.any(q < FLOORS, axis=1).sum() >= bad[rows].sum()+bad[adjacent].sum():
        return None
    if np.any((_cross(trial[faces])*_cross(ref[faces])).sum(axis=1) <= 0):
        return None
    moved = {int(n): trial[n] for n in free if not np.array_equal(xyz[n], trial[n])}
    proposal = mesh.propose_interior_vertex_insertion(rows, trial[-1], moved_nodes=moved)
    if proposal is None:
        return None
    try:
        proposal.apply(mesh, moved_nodes=moved, new_reference_points=[centre],
                       _chart_nodes=free[boundary[free]])
    except ValueError:
        return None
    return mesh.reference_points, mesh.points, mesh.tetrahedra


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
    mesh = TetComplex(xyz, cells, reference_points=ref)
    while stats['after'] and stats['insertions'] < max_added and stats['trials'] < max_trials:
        bad = (tet_quality(xyz[cells]) < FLOORS).any(1)
        for rows in _cavities(cells, bad, mesh=mesh):
            if stats['trials'] >= max_trials:
                break
            stats['trials'] += 1
            result = _replacement(ref, xyz, cells, faces, rows, moving, boundary, radius, bad, mesh=mesh)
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
