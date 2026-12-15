"""Transfer a paired cavity repair to a parametric Gmsh reference."""
import numpy as np

from ..reconstruction.tet_complex_repair import PairedPatch, bisect_rows
from ..reconstruction.tet_envelope import FLOORS
from ..reconstruction.tet_topology_repair import _complex, _quality_and_volume
from .pyramid_free_mesh import _indexed_mesh


def install_reference(model, points, cells, split_nodes, protected):
    """Apply complete simplex stars and verify the parametric positions by readback.

    Split node indices refer to the new, monotonically extended node array.
    Volume-only insertions have no CAD curve or surface association.
    """
    original, blocks = _indexed_mesh(model)
    if (len(points) < len(original) or not np.isfinite(points).all()
            or not np.array_equal(points[protected], original[protected])):
        raise ValueError('Invalid reference array or moving a fixed vertex')
    solid, = model.getEntities(3)
    mesh = model.mesh
    ids = np.sort(mesh.getNodes()[0])
    ids = np.r_[ids, np.arange(int(ids[-1])+1, int(ids[-1])+1+len(points)-len(ids), dtype=ids.dtype)]
    touched, owners = set(), {}
    for a, b, midpoint in split_nodes:
        if not (0 <= a < b < midpoint < len(points) and midpoint >= len(original)
                and midpoint not in owners):
            raise ValueError('Invalid split ancestry')
        entities = []
        for key, rows in blocks.items():
            if key[0] not in (1, 2):
                continue
            children = bisect_rows(rows, (a, b), midpoint)
            if children is not rows:
                touched.add(key)
                entities.append(key)
                blocks[key] = children
        curves = [key for key in entities if key[0] == 1]
        if len(curves) > 1 or (not curves and len(entities) != 1):
            raise ValueError('Missing or ambiguous boundary edge')
        owners[midpoint] = min(entities)
    blocks[solid] = cells
    skin = np.vstack([v for (d, _), v in blocks.items() if d == 2])
    _complex(cells, skin)
    relocated = []
    for i in np.flatnonzero((original != points[:len(original)]).any(1)):
        _, _, dim, tag = mesh.getNode(int(ids[i]))
        if dim not in (1, 2):
            raise ValueError('Unexpected reference relocation')
        owners[i] = (dim, tag)
    edge_scale = np.full(len(points), np.inf)
    for j in range(3):
        left, right = skin[:, j], skin[:, (j+1) % 3]
        length = np.linalg.norm(points[left]-points[right], axis=1)
        np.minimum.at(edge_scale, left, length)
        np.minimum.at(edge_scale, right, length)
    for i, (dim, tag) in owners.items():
        params = model.getParametrization(dim, tag, points[i])
        if (model.isInside(dim, tag, params, True) != 1 or
                not 0 < edge_scale[i] < np.inf or
                np.linalg.norm(model.getValue(dim, tag, params)-points[i]) > 1.e-9*edge_scale[i]):
            raise ValueError('Reference relocation lies outside CAD trim')
        if i < len(original):
            mesh.setNode(int(ids[i]), points[i], params)
        else:
            mesh.addNodes(dim, tag, [ids[i]], points[i], params)
        relocated.append(int(i))
    volume_nodes = [i for i in range(len(original), len(points)) if i not in owners]
    if volume_nodes:
        mesh.addNodes(*solid, ids[volume_nodes], points[volume_nodes].ravel())
    for key in sorted(touched | {solid}):
        mesh.removeElements(*key)
        mesh.addElementsByType(key[1], {1: 1, 2: 2, 3: 4}[key[0]], [], ids[blocks[key]].ravel())
    actual, saved = _indexed_mesh(model)
    if (not np.array_equal(actual, points) or saved.keys() != blocks.keys()
            or any(not np.array_equal(saved[k], blocks[k]) for k in saved)):
        raise ValueError('Gmsh changed the paired reference')
    return sorted(relocated)


class _TrimMap:
    """Track the CAD curves and surfaces under local bisection."""

    def __init__(self, model, ids, points, blocks, patch, protected):
        self.model, self.ids, self.patch = model, ids, patch
        self.protected = set(protected)
        self.curves, self.faces, self.splits = {}, {}, []
        region = np.zeros(len(points), bool)
        region[ids] = True
        for (dim, tag), rows in blocks.items():
            if dim in (1, 2):
                subset = np.searchsorted(ids, rows[region[rows].all(1)])
                owners = self.curves if dim == 1 else self.faces
                for row in subset:
                    key = tuple(sorted(row))
                    if key in owners:
                        raise ValueError("Ambiguous trim in the active patch")
                    owners[key] = tag
        self.tags = np.sort(model.mesh.getNodes()[0])

    def _surfaces(self, edge):
        i, j = edge
        return [tri for tri in self.faces if i in tri and j in tri]

    def project(self, edge, target):
        if any(self.ids[i] in self.protected for i in edge):
            return None
        triangles = self._surfaces(edge)
        # Do not divide an edge whose remaining volume uses lie outside the patch.
        if len(triangles) != 2 or any(not np.any(np.isin(self.patch.faces, key).sum(1) == 3)
                                      for key in triangles):
            return None
        if edge in self.curves:
            dim, tag = 1, self.curves[edge]
        else:
            tags = {self.faces[key] for key in triangles}
            if len(tags) != 1:
                return None
            dim, tag = 2, tags.pop()
        xyz, _ = self.model.getClosestPoint(dim, tag, target)
        uv = self.model.getParametrization(dim, tag, xyz)
        if self.model.isInside(dim, tag, uv, True) != 1:
            return None
        return self.model.getValue(dim, tag, uv), dim

    def update(self, edge, mid):
        self.splits.append((int(self.ids[edge[0]]), int(self.ids[edge[1]]), int(self.ids[mid])))
        if edge in self.curves:
            tag = self.curves.pop(edge)
            for i in edge:
                self.curves[i, mid] = tag
        for key in self._surfaces(edge):
            other, = set(key)-set(edge)
            tag = self.faces.pop(key)
            for i in edge:
                self.faces[tuple(sorted((i, mid, other)))] = tag

    def candidates(self, node):
        if self.ids[node] >= len(self.tags):
            return
        _, _, dim, tag = self.model.mesh.getNode(int(self.tags[self.ids[node]]))
        if dim != 1:
            return
        neighbors = [e[0] if e[1] == node else e[1] for e, t in self.curves.items()
                     if t == tag and node in e]
        if len(neighbors) != 2:
            return
        uv = self.model.getParametrization(1, tag, self.patch.ref[node])
        params = self.model.getParametrization(1, tag, self.patch.ref[neighbors].ravel())
        if not min(params) < uv[0] < max(params):
            return
        for fraction in (.3, .6, .15, .8):
            for target in sorted(params):
                u = uv+fraction*(target-uv)
                if self.model.isInside(1, tag, u, True) == 1:
                    yield self.model.getValue(1, tag, u)


def repair_complex(model, ref, trial, blocks, frozen, protected, radius):
    """Return an unapplied proposal. Its complete Gmsh and STEP audits follow."""
    solid, = model.getEntities(3)
    tet = blocks[solid]
    quality, _ = _quality_and_volume(trial, tet)
    weak = (quality < FLOORS).any(1)
    if not weak.any():
        return ref, trial, tet, [], []
    if weak.sum() > 128:
        raise ValueError('Refine the input before attempting coupled cavity repair')
    active = np.zeros(len(ref), bool)
    active[tet[weak]] = True
    active[tet[active[tet].any(1)]] = True
    active[frozen] = False
    local = active[tet].any(1) | weak
    ids, indices = np.unique(tet[local], return_inverse=True)
    dim = np.full(len(ref), 3)
    for (d, _), rows in blocks.items():
        if d != 3:
            dim[rows] = np.minimum(d, dim[rows])
    skin = np.vstack([v for (d, _), v in blocks.items() if d == 2])
    faces = np.searchsorted(ids, skin[active[skin].any(1)])
    patch = PairedPatch(ref[ids], trial[ids], indices.reshape(-1, 4),
                        faces, active[ids], dim[ids], radius)
    patch.insert()
    patch.flip()
    # Include even fixed boundary triangles in a conforming edge subdivision.
    limit = int(patch.bad.sum())
    extended = np.r_[ids, np.arange(len(ref), len(ref)+len(patch.ref)-len(ids)+limit)]
    trims = _TrimMap(model, ids, ref, blocks, patch, protected)
    trims.ids = extended
    patch.faces = np.asarray([face for face in patch.exterior if tuple(sorted(face)) in trims.faces],
                             dtype=np.int64).reshape(-1, 3)
    patch.split(trims.project, trims.update)
    patch.slide(trims.candidates)
    if patch.bad.any():
        raise ValueError(f'Coupled proposal still has {patch.bad.sum()} deficient Tet')
    new = extended[:len(patch.ref)]
    r = np.vstack((ref, patch.ref[len(ids):]))
    x = np.vstack((trial, patch.trial[len(ids):]))
    r[ids], x[ids] = patch.ref[:len(ids)], patch.trial[:len(ids)]
    cells = np.vstack((tet[~local], new[patch.cells]))
    return r, x, cells, trims.splits, patch.history
