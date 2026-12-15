"""Retetrahedralize bounded edge stars by adding an optimized interior vertex.

Keep the entire oriented cavity boundary, including any exposed CAD facets.
This local construction requires a visible kernel. Every new tetrahedron
and every cell incident to a moved interior vertex must pass both floors.
"""
from itertools import combinations
from math import fsum, isclose
from time import monotonic

import numpy as np

from .tet_joint_repair import _penalty, _trial
from .mesh_complex import (
    TetComplex, _shell,
    _FACES, _complex, _connectivity, _oriented_boundary, _quality_and_volume,
)

_FLOORS = np.array([.025, .08])


def _center(xyz, shell, center, check):
    from scipy.optimize import minimize
    local = np.empty((len(shell), 4, 3))
    delta = xyz[shell]-center
    h = float(np.linalg.norm(delta, axis=-1).max())
    if h <= 0:
        raise ValueError("Degenerate insertion shell")
    local[:, 1:] = delta/h
    target = np.array([.0255] * 4 + [.082])

    def objective(x):
        check()
        local[:, 0] = x
        with np.errstate(all='ignore'):
            loss, gradient = _penalty(local, target)
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            return 1.e30, np.zeros(3)
        return loss, gradient[:, 0].sum(0)

    result = minimize(objective, np.zeros(3), jac=True, method='L-BFGS-B',
                      options={'maxiter': 40, 'ftol': 1.e-12})
    return center+h*result.x


def fill_edge_stars(points, tetrahedra, triangles, *, deadline, max_insertions=32):
    """Insert at most one point per disjoint cavity in a prevalidated mesh."""
    def check():
        if monotonic() >= deadline:
            raise TimeoutError('Edge star fill budget expired')

    original = np.asarray(points, dtype=float)
    if (original.ndim != 2 or original.shape[1] != 3 or not np.isfinite(original).all()
            or not np.isfinite(deadline) or not 0 <= max_insertions <= 256):
        raise ValueError("Expected finite 3D nodes and a bounded insertion budget")
    cells = _connectivity(tetrahedra, 4, len(original), 'tetrahedral')
    skin = _connectivity(triangles, 3, len(original), 'skin')
    mesh = TetComplex(original, cells, boundary_faces=skin)
    q, v = _quality_and_volume(original, cells)
    bad = (q < _FLOORS).any(1)
    xyz = np.empty((len(original) + max_insertions, 3))
    xyz[:len(original)] = original
    fixed = np.zeros(len(original), bool)
    fixed[skin] = True
    # Insertion grows the table. Untouched original slots never move.
    def available(rows):
        return all(i < len(cells) and not touched[i] for i in rows)

    removed = np.zeros(len(cells), bool)
    touched = removed.copy()
    added = []
    stats = dict(below_before=int(bad.sum()), trials=0, relaxed=0, expired=False)
    try:
        for seed in np.flatnonzero(bad):
            check()
            if touched[seed] or len(added) >= max_insertions:
                continue
            rings = []
            for a, b in combinations(cells[seed], 2):
                ring = np.asarray(mesh.edge_links[tuple(sorted((a, b)))])
                if 2 <= len(ring) <= 16 and available(ring):
                    rings.append(ring)
            rings.sort(key=lambda r: (-int(bad[r].sum()), len(r)))
            new = len(original) + len(added)
            for ring in rings:
                check()
                old = cells[ring]
                shell = _shell(old)
                vertices = np.unique(shell)
                child = np.column_stack((np.full(len(shell), new), shell))
                stats['trials'] += 1
                center = xyz[vertices].mean(0)
                xyz[new] = _center(xyz, shell, center, check)
                free = vertices[~fixed[vertices]]
                around = np.empty(0, dtype=int)
                relaxed = False
                try:
                    quality, volumes = _quality_and_volume(xyz, child)
                    passing = np.all(quality >= _FLOORS)
                except ValueError:
                    passing = False
                if not passing:
                    if not len(free) or len(free) > 12:
                        continue
                    around = np.setdiff1d(np.concatenate([mesh.vertex_stars[i] for i in free]), ring)
                    if len(around) > 1024 or not available(around) or bad[around].any():
                        continue
                    all_cells = np.vstack((child, cells[around]))
                    moving = np.r_[free, new]
                    xyz[new] = center
                    trials = _trial(xyz, all_cells, moving, {}, _FLOORS, check)
                    for positions, _ in trials or ():
                        xyz[moving] = positions
                        relaxed = True
                        try:
                            quality, volumes = _quality_and_volume(xyz, all_cells)
                            passing = np.all(quality >= _FLOORS)
                        except ValueError:
                            passing = False
                        if passing:
                            break
                        # The next trial starts from the same failed center.
                        xyz[free], xyz[new] = original[free], center
                if not passing or not isclose(fsum(volumes), fsum(v[np.r_[ring, around]]),
                                               rel_tol=1.e-12, abs_tol=0.):
                    if relaxed:
                        xyz[free] = original[free]
                    continue
                moved = {int(i): xyz[i] for i in free} if relaxed else {}
                proposal = mesh.propose_interior_vertex_insertion(ring, xyz[new], moved_nodes=moved)
                if proposal is None:
                    xyz[free] = original[free]
                    continue
                proposal.apply(mesh, moved_nodes=moved)
                added.append(proposal.add_cells)
                removed[ring] = True
                touched[ring] = True
                touched[around] = True
                stats['relaxed'] += int(relaxed)
                break
    except TimeoutError:
        stats['expired'] = True
    updated = mesh.points.copy()
    result = np.vstack([cells[~removed], *added])
    if added:
        _complex(result, skin)
        quality, volumes = _quality_and_volume(updated, result)
        low = (quality < _FLOORS).any(1)
        if (low.sum() != bad[~removed].sum() or not np.array_equal(low[:(~removed).sum()], bad[~removed])
                or not isclose(fsum(volumes), fsum(v), rel_tol=1.e-12, abs_tol=0.)
                or not np.array_equal(updated[:len(original)][fixed], original[fixed])):
            raise ValueError('Cavity fill changed skin, volume or introduced a defect')
    stats.update(insertions=len(added), removed=int(removed.sum()),
                 below_after=int(bad[~removed].sum()))
    return updated, result, stats
