"""Local, paired remeshing. A partial repair is never a publishable mesh."""
from itertools import combinations

import numpy as np

from .linear_quality import tet_trial_quality as tet_quality
from .mesh_complex import TetComplex, _shell, bisect_rows
from .tet_envelope import FLOORS
from .tet_optimizer import _cross, _sphere_step, ranked_defects
from .tet_paired_cavity import _cavities, _replacement


def _keys(rows, width):
    return {tuple(sorted(s)) for row in rows for s in combinations(row, width)}


def _contains(rows, key):
    return np.isin(rows, key).sum(axis=1) == len(key)


def _quality(xyz, cells):
    return tet_quality(xyz[cells])


class PairedPatch:
    """Keep all stars of movable nodes. Artificial patch boundaries stay fixed."""

    def __init__(self, ref, trial, cells, faces, moving, dimension, radius):
        self.mesh = TetComplex(trial, cells, reference_points=ref)
        self.ref, self.trial, self.cells = self.mesh.reference_points, self.mesh.points, self.mesh.tetrahedra
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        self.moving, self.dim, self.radius = np.asarray(moving, bool), np.asarray(dimension), radius
        if (not np.isfinite(radius) or radius < 0 or self.moving.shape != (len(ref),)
                or self.dim.shape != (len(ref),)):
            raise ValueError("Expected aligned paired constraints and a nonnegative radius")
        boundary = self.dim < 3
        if np.any(np.linalg.norm(self.trial[boundary]-self.ref[boundary], axis=1) > radius):
            raise ValueError("Input exceeds the paired reference radius")
        if any(tuple(sorted(face)) not in self.mesh.boundary_faces for face in self.faces):
            raise ValueError("Expected CAD triangles on the patch exterior")
        self.history = []
        self.bad = (_quality(self.trial, self.cells) < FLOORS).any(1)
        self.exterior = _shell(self.cells)

    def _accept(self, operation, ref, trial, cells):
        self.ref, self.trial, self.cells = ref, trial, cells
        self.bad = (_quality(trial, cells) < FLOORS).any(1)
        self.history.append({'operation': operation, 'below': int(self.bad.sum())})

    def insert(self, budget=1600):
        attempts = 0
        while self.bad.any() and attempts < budget:
            for rows in _cavities(self.cells, self.bad, mesh=self.mesh):
                attempts += 1
                result = _replacement(self.ref, self.trial, self.cells, self.faces, rows,
                                      self.moving, self.dim < 3, self.radius, self.bad, mesh=self.mesh)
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
        try:
            candidate = TetComplex(trial, cells, reference_points=ref, allow_tangled=True)
        except ValueError:
            return False
        adjacent = cells[candidate.star_rows(moved)]
        active = faces[np.isin(faces, moved).any(1)]
        _sphere_step(ref, trial, np.ascontiguousarray(adjacent, np.int32), active,
                     moved, dim[moved] < 3, self.radius)
        if np.any((_cross(ref[active])*_cross(trial[active])).sum(1) <= 0):
            return False
        quality = _quality(trial, cells)
        return (np.all(np.isfinite(quality) & (quality > 0)) and
                (quality < FLOORS).any(1).sum() < self.bad.sum())

    def _entities(self, width):
        seen = set()
        for row in ranked_defects(self.cells, _quality(self.trial, self.cells), FLOORS):
            for key in combinations(sorted(self.cells[row].tolist()), width):
                if key not in seen:
                    seen.add(key)
                    yield key

    def _flips(self):
        for edge in self._entities(2):
            for proposal in self.mesh.propose_edge_ring_retriangulation(edge):
                mask = np.zeros(len(self.cells), bool)
                mask[list(proposal.remove_cells)] = True
                yield mask, proposal.add_cells
        for face in self._entities(3):
            proposal = self.mesh.propose_flip_2_to_3(face)
            if proposal is not None:
                mask = np.zeros(len(self.cells), bool)
                mask[list(proposal.remove_cells)] = True
                yield mask, proposal.add_cells

    def _commit(self, operation, ref, trial, *, remove=(), child=(), staged=None, dim=None):
        mesh = self.mesh if staged is None else staged
        dim = self.dim if dim is None else dim
        moved = np.flatnonzero(np.any(mesh.points != trial, axis=1) |
                              np.any(mesh.reference_points != ref, axis=1))
        existing = moved[moved < len(self.moving)]
        if not self.moving[existing].all():
            return False
        # A chord split may need no further relocation. Include the new node
        # so the same full-star transaction checks the staged subdivision.
        if staged is not None and len(trial)-1 not in moved:
            moved = np.r_[moved, len(trial)-1]
        skin = moved[dim[moved] < 3]
        if np.any(np.linalg.norm(trial[skin]-ref[skin], axis=1) > self.radius):
            return False
        changed_ref = {n: ref[n] for n in skin if not np.array_equal(ref[n], mesh.reference_points[n])}
        try:
            mesh.apply_transaction(remove, child, moved_nodes={n: trial[n] for n in moved},
                                   moved_reference_nodes=changed_ref, _chart_nodes=skin)
        except ValueError:
            return False
        self.mesh = mesh
        self._accept(operation, mesh.reference_points, mesh.points, mesh.tetrahedra)
        return True

    def _flip(self, inside, child):
        if not np.all(_quality(self.ref, child) > 0):
            return False
        cells = np.vstack((self.cells[~inside], child))
        trial = self.trial.copy()
        free = np.unique(child)
        if (not np.all(_quality(trial, child) >= FLOORS)
                and not self._improve(self.ref, trial, cells, self.faces, free[self.moving[free]], self.dim)):
            return False
        return self._commit("flip", self.ref, trial, remove=np.flatnonzero(inside), child=child)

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
        target = self.ref[i]+fraction*(self.ref[j]-self.ref[i])
        if _contains(self.exterior, key).any():
            if not _contains(self.faces, key).any():
                return False
            result = project(key, target)
            if result is None:
                return False
            point, dimension = result
        else:
            point, dimension = target, 3
        try:
            staged = self.mesh._bisected_patch(key, point, fraction, self.faces)
        except ValueError:
            return False
        faces = bisect_rows(self.faces, key, mid)
        ref, trial, cells = staged.reference_points, staged.points.copy(), staged.tetrahedra
        trial[mid] = point
        if dimension < 3:
            chord = ref.copy()
            chord[mid] = target
            if np.any((_cross(ref[faces])*_cross(chord[faces])).sum(1) <= 0):
                return False
        dim = np.r_[self.dim, dimension]
        movable = np.r_[self.moving, True]
        free = np.unique(cells[list(staged.vertex_stars[mid])])
        if not self._improve(ref, trial, cells, faces, free[movable[free]], dim):
            return False
        if not self._commit("split", ref, trial, staged=staged, dim=dim):
            return False
        self.dim, self.moving, self.faces = dim, movable, faces
        self.exterior = _shell(cells)
        return True

    def split(self, project, update, budget=256):
        attempts = 0
        while self.bad.any():
            keys = list(self._entities(2))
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
        free = np.unique(self.cells[list(self.mesh.vertex_stars[node])])
        if not self._improve(ref, trial, self.cells, self.faces, free[self.moving[free]], self.dim):
            return False
        return self._commit("slide", ref, trial)

    def slide(self, candidates):
        while self.bad.any():
            nodes = np.unique(self.cells[self.bad])
            if not any(self._slide(i, xyz) for i in nodes if self.moving[i] and self.dim[i] == 1
                       for xyz in candidates(i)):
                break
