"""Local, paired remeshing. A partial repair is never a publishable mesh."""
from itertools import combinations

import numpy as np

from .tet_edge_ring_repair import _polygon_triangulations, _ring_cycle
from .tet_envelope import FLOORS, _cross, _sphere_step
from .tet_paired_cavity import _cavities, _replacement
from .tet_seed_smoothing import tet_quality
from .tet_star_fill import _shell
from .tet_topology_repair import _oriented_boundary


def bisect_rows(rows, edge, midpoint):
    """Bisect all uses of one edge without changing simplex orientation."""
    i, j = edge
    hits = (rows == i).any(1) & (rows == j).any(1)
    if not hits.any():
        return rows
    a, b = rows[hits].copy(), rows[hits].copy()
    a[a == j] = midpoint
    b[b == i] = midpoint
    return np.vstack((rows[~hits], a, b))


def _keys(rows, width):
    return {tuple(sorted(s)) for row in rows for s in combinations(row, width)}


def _contains(rows, key):
    return np.isin(rows, key).sum(axis=1) == len(key)


def _quality(xyz, cells):
    return tet_quality(xyz[cells])


class PairedPatch:
    """Keep all stars of movable nodes. Artificial patch boundaries stay fixed."""

    def __init__(self, ref, trial, cells, faces, moving, dimension, radius):
        self.ref, self.trial, self.cells, self.faces = ref, trial, cells, faces
        self.moving, self.dim, self.radius = moving, dimension, radius
        self.history = []
        self.bad = (_quality(trial, cells) < FLOORS).any(1)
        self.exterior = _shell(cells)

    def _accept(self, operation, ref, trial, cells):
        self.ref, self.trial, self.cells = ref, trial, cells
        self.bad = (_quality(trial, cells) < FLOORS).any(1)
        self.history.append({'operation': operation, 'below': int(self.bad.sum())})

    def insert(self, budget=1600):
        attempts = 0
        while self.bad.any() and attempts < budget:
            for rows in _cavities(self.cells, self.bad):
                attempts += 1
                result = _replacement(self.ref, self.trial, self.cells, self.faces, rows,
                                      self.moving, self.dim < 3, self.radius, self.bad)
                if result is not None:
                    self._accept('insert', *result)
                    self.moving = np.r_[self.moving, True]
                    self.dim = np.r_[self.dim, 3]
                    break
                if attempts >= budget:
                    return
            else:
                return

    def _improve(self, ref, trial, cells, faces, moved, dim):
        if not len(moved):
            return False
        adjacent = cells[np.isin(cells, moved).any(1)]
        active = faces[np.isin(faces, moved).any(1)]
        _sphere_step(ref, trial, np.ascontiguousarray(adjacent, np.int32), active,
                     moved, dim[moved] < 3, self.radius)
        if np.any((_cross(ref[active])*_cross(trial[active])).sum(1) <= 0):
            return False
        quality = _quality(trial, cells)
        return (np.all(np.isfinite(quality) & (quality > 0)) and
                (quality < FLOORS).any(1).sum() < self.bad.sum())

    def _flips(self):
        for width in (2, 3):
            keys = _keys(self.cells[self.bad], width)
            for key in sorted(keys, key=lambda k: -np.linalg.norm(self.trial[k[0]]-self.trial[k[-1]])):
                inside = _contains(self.cells, key)
                old = self.cells[inside]
                if width == 2 and 3 <= len(old) <= 7:
                    ring = _ring_cycle(old, *key)
                    if not ring:
                        continue
                    for triangulation in _polygon_triangulations(len(ring)):
                        base = np.array(ring)[np.array(triangulation)]
                        yield inside, np.vstack([np.c_[np.full(len(base), i), base] for i in key])
                elif width == 3 and len(old) == 2:
                    pair = np.setdiff1d(old, key)
                    if len(pair) == 2:
                        yield inside, np.array([[*pair, i, j] for i, j in combinations(key, 2)])

    def _flip(self, inside, child):
        flip = _quality(self.ref, child)[:, 0] < 0
        child[flip] = child[flip][:, [0, 1, 3, 2]]
        if not np.all(_quality(self.ref, child) > 0):
            return False
        old, rest = self.cells[inside], self.cells[~inside]
        if _oriented_boundary(child) != _oriented_boundary(old):
            return False
        if any(_contains(rest, key).any() for key in _keys(child, 2)-_keys(old, 2)):
            return False
        cells = np.vstack((rest, child))
        trial = self.trial.copy()
        free = np.unique(child)
        if (not np.all(_quality(trial, child) >= FLOORS)
                and not self._improve(self.ref, trial, cells, self.faces, free[self.moving[free]], self.dim)):
            return False
        self._accept('flip', self.ref, trial, cells)
        return True

    def flip(self, budget=384):
        count = 0
        while self.bad.any():
            for inside, child in self._flips():
                if count >= budget:
                    return
                count += 1
                if self._flip(inside, child):
                    break
            else:
                return

    def _split(self, key, fraction, project):
        i, j = key
        mid = len(self.ref)
        target = (1-fraction)*self.ref[i] + fraction*self.ref[j]
        if _contains(self.exterior, key).any():
            if not _contains(self.faces, key).any():
                return False
            result = project(key, target)
            if result is None:
                return False
            point, dimension = result
        else:
            point, dimension = target, 3
        cells = bisect_rows(self.cells, key, mid)
        faces = bisect_rows(self.faces, key, mid)
        ref, trial = np.vstack((self.ref, point)), np.vstack((self.trial, point))
        if not np.all(_quality(ref, cells) > 0):
            return False
        dim = np.r_[self.dim, dimension]
        movable = np.r_[self.moving, True]
        free = np.unique(cells[(cells == mid).any(1)])
        if not self._improve(ref, trial, cells, faces, free[movable[free]], dim):
            return False
        self.dim, self.moving, self.faces = dim, movable, faces
        self.exterior = bisect_rows(self.exterior, key, mid)
        self._accept('split', ref, trial, cells)
        return True

    def split(self, project, update, budget=256):
        attempts = 0
        while self.bad.any():
            keys = sorted(_keys(self.cells[self.bad], 2),
                          key=lambda k: -np.linalg.norm(self.trial[k[0]]-self.trial[k[1]]))
            for key, fraction in ((key, f) for f in (.5, .25, .75) for key in keys):
                if attempts >= budget:
                    return
                attempts += 1
                if self._split(key, fraction, project):
                    if self.dim[-1] < 3:
                        update(key, len(self.ref)-1)
                    break
            else:
                return

    def _slide(self, node, point):
        ref, trial = self.ref.copy(), self.trial.copy()
        ref[node] = point
        trial[node] += point-self.ref[node]
        if not np.all(_quality(ref, self.cells) > 0):
            return False
        if np.any((_cross(ref[self.faces])*_cross(self.ref[self.faces])).sum(1) <= 0):
            return False
        free = np.unique(self.cells[(self.cells == node).any(1)])
        if not self._improve(ref, trial, self.cells, self.faces, free[self.moving[free]], self.dim):
            return False
        self._accept('slide', ref, trial, self.cells)
        return True

    def slide(self, candidates):
        while self.bad.any():
            nodes = np.unique(self.cells[self.bad])
            if not any(self._slide(i, xyz) for i in nodes if self.moving[i] and self.dim[i] == 1
                       for xyz in candidates(i)):
                break
