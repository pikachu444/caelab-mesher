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
from .tet_topology_repair import (
    _FACES, _complex, _connectivity, _oriented_boundary, _quality_and_volume,
)

_FLOORS = np.array([.025, .08])


def _shell(cells):
    faces = cells[:, _FACES].reshape(-1, 3)
    _, first, counts = np.unique(np.sort(faces, axis=1), axis=0,
                                 return_index=True, return_counts=True)
    return faces[first[counts == 1]]


def _center(xyz, shell, center, check):
    from scipy.optimize import minimize
    local = np.empty((len(shell), 4, 3))
    local[:, 1:] = xyz[shell]
    target = np.array([.0255] * 4 + [.082])

    def objective(x):
        check()
        local[:, 0] = x
        with np.errstate(all='ignore'):
            loss, gradient = _penalty(local, target)
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            return 1.e30, np.zeros(3)
        return loss, gradient[:, 0].sum(0)

    return minimize(objective, center, jac=True, method='L-BFGS-B',
                    options={'maxiter': 40, 'ftol': 1.e-12}).x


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
    _complex(cells, skin)
    q, v = _quality_and_volume(original, cells)
    bad = (q < _FLOORS).any(1)
    xyz = np.empty((len(original) + max_insertions, 3))
    xyz[:len(original)] = original
    fixed = np.zeros(len(original), bool)
    fixed[skin] = True
    order = np.argsort(cells.ravel(), kind='stable') // 4
    offsets = np.r_[0, np.bincount(cells.ravel(), minlength=len(original)).cumsum()]

    def star(node):
        return order[offsets[node]:offsets[node+1]]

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
                ring = np.intersect1d(star(a), star(b), assume_unique=True)
                if 2 <= len(ring) <= 16 and not touched[ring].any():
                    rings.append(ring)
            rings.sort(key=lambda r: (-int(bad[r].sum()), len(r)))
            new = len(original) + len(added)
            for ring in rings:
                check()
                old = cells[ring]
                shell = _shell(old)
                vertices = np.unique(shell)
                # The link of a manifold edge is one path or cycle. Its
                # closed triangular cavity boundary must satisfy V-F/2=2.
                if (2 * len(vertices) != len(shell) + 4
                        or not np.array_equal(vertices, np.unique(old))):
                    continue
                child = np.column_stack((np.full(len(shell), new), shell))
                try:
                    _complex(child, shell)
                except ValueError:
                    continue
                if _oriented_boundary(child) != _oriented_boundary(old):
                    continue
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
                    around = np.setdiff1d(np.concatenate([star(i) for i in free]), ring)
                    if len(around) > 1024 or touched[around].any() or bad[around].any():
                        continue
                    all_cells = np.vstack((child, cells[around]))
                    moving = np.r_[free, new]
                    xyz[new] = center
                    trials = _trial(xyz, all_cells, moving, {}, _FLOORS, check)
                    if trials is None:
                        continue
                    positions, _ = next(trials)
                    xyz[moving] = positions
                    relaxed = True
                    try:
                        quality, volumes = _quality_and_volume(xyz, all_cells)
                        passing = np.all(quality >= _FLOORS)
                    except ValueError:
                        passing = False
                if not passing or not isclose(fsum(volumes), fsum(v[np.r_[ring, around]]),
                                               rel_tol=1.e-12, abs_tol=0.):
                    if relaxed:
                        xyz[free] = original[free]
                    continue
                added.append(child)
                removed[ring] = True
                touched[ring] = True
                touched[around] = True
                stats['relaxed'] += int(relaxed)
                break
    except TimeoutError:
        stats['expired'] = True
    updated = xyz[:len(original)+len(added)].copy()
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
