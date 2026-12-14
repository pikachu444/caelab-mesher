"""Conforming Hex8/Wedge6/Tet4 refinement of a linear tetrahedral mesh.

In ordered simplex coordinates 0 <= x <= y <= z <= 3, intersect the simplex
with the unit Cartesian cells. Each parent contains one full cube, six half
cubes and three simplices. Shared entities inherit the same global vertex order.
All coordinates stay on the input linear FE geometry. NumPy is the only backend.
"""

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np

from .tet_hex import _indices


def _words(dimension):
    return np.array(list(combinations_with_replacement(range(dimension + 1), 3)))


def _unique_supports(tets, words):
    """Deduplicate ordered triples, preserving lexicographic node numbering.

    Up to 21 bits per tag, packing the most significant component first
    gives exactly the sorted row order in a positive signed int64. Bound
    scratch storage independently of the number of source tetrahedra.
    """
    if int(tets.max()) >= 1 << 21:
        return np.unique(tets[:, words].reshape(-1, 3), axis=0, return_inverse=True)
    codes = np.empty((len(tets), len(words)), dtype=np.int64)
    for start in range(0, len(tets), 32768):
        rows = tets[start:start+32768]
        out = codes[start:start+len(rows)]
        out[:] = rows[:, words[:, 0]]
        for column in (1, 2):
            out <<= 21
            out |= rows[:, words[:, column]].astype(np.int64, copy=False)
    values, inverse = np.unique(codes.ravel(), return_inverse=True)
    keys = np.empty((len(values), 3), dtype=np.int64)
    for column in (2, 1, 0):
        keys[:, column] = values & ((1 << 21) - 1)
        values >>= 21
    return keys, inverse


def _cell_template():
    words = _words(3).tolist()

    def node(i, j, k):
        return words.index([0] * (3 - k) + [1] * (k - j) + [2] * (j - i) + [3] * i)

    hexes, wedges, tets = [], [], []
    for i, j, k in combinations_with_replacement(range(3), 3):
        if i == k:
            cells, offsets = tets, [(0, 0, 0), (0, 0, 1), (1, 1, 1), (0, 1, 1)]
        elif i == j:
            cells, offsets = wedges, [(0, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (0, 1, 1)]
        elif j == k:
            cells, offsets = wedges, [(0, 0, 0), (0, 1, 1), (0, 0, 1), (1, 0, 0), (1, 1, 1), (1, 0, 1)]
        else:
            cells, offsets = (
                hexes,
                [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
            )
        cells.append([node(i + dx, j + dy, k + dz) for dx, dy, dz in offsets])
    return tuple(np.asarray(cells) for cells in (hexes, wedges, tets))


def _face_template():
    words = _words(2).tolist()

    def node(i, j):
        return words.index([0] * (3 - j) + [1] * (j - i) + [2] * i)

    triangles, quads = [], []
    for i, j in combinations_with_replacement(range(3), 2):
        if i == j:
            triangles.append([node(i, j), node(i, j + 1), node(i + 1, j + 1)])
        else:
            quads.append([node(i, j), node(i, j + 1), node(i + 1, j + 1), node(i + 1, j)])
    return np.array(triangles), np.array(quads)


def _orient(children, reverse, reflection):
    # Parent-major rows retain original volume, material and CAD face associations.
    children[reverse] = children[reverse][:, :, reflection]
    return children.reshape(-1, children.shape[-1])


def _connectivity(values, width, npoints):
    a = np.asarray(values)
    if a.ndim != 2 or a.shape[1] != width or a.dtype.kind not in "iu" or not len(a):
        raise ValueError(f"Expected a nonempty integer connectivity array of width {width}")
    if a.min() < 0 or a.max() >= npoints or np.any(np.diff(np.sort(a, axis=1), axis=1) == 0):
        raise ValueError("Repeated or out-of-range node in source mesh")
    return a


@dataclass(frozen=True)
class PyramidFreeSubdivision:
    """Zero-based connectivity in Gmsh order. Output rows are parent-major per family."""

    points: np.ndarray
    hex8: np.ndarray
    wedge6: np.ndarray
    tet4: np.ndarray
    node_keys: np.ndarray

    @classmethod
    def from_tetrahedra(cls, points, tetrahedra):
        raw = np.asarray(points)
        if raw.dtype.kind not in "fiu":
            raise ValueError("Expected real 3D coordinates")
        p = np.asarray(raw, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError("Expected finite 3D coordinates")
        tets = np.sort(_connectivity(tetrahedra, 4, len(p)), axis=1)
        if len(np.unique(tets, axis=0)) != len(tets):
            raise ValueError("Duplicate source tetrahedron")
        a, b, c, d = p[tets].transpose(1, 0, 2)
        # Coordinate axes in the ordered simplex map to d-c, c-b and b-a.
        det = np.einsum("ij,ij->i", d - c, np.cross(c - b, b - a))
        if not np.isfinite(det).all() or np.any(det == 0):
            raise ValueError("Degenerate source tetrahedron")
        words = _words(3)
        keys, inverse = _unique_supports(tets, words)
        local = inverse.reshape(-1, len(words))
        hexes, wedges, tets = _cell_template()
        # _indices uses contiguous int64 structured rows. Prepare its global
        # lookup once, rather than copying all keys for every CAD curve/face
        # when a compact int32 seed is supplied by the streaming adapter.
        keys = np.ascontiguousarray(keys, dtype=np.int64)
        # Differences from one support point reduce cancellation for translated CAD.
        base = p[keys[:, 0]]
        xyz = base + ((p[keys[:, 1]] - base) / 3 + (p[keys[:, 2]] - base) / 3)
        return cls(
            xyz,
            _orient(local[:, hexes], det < 0, [0, 3, 2, 1, 4, 7, 6, 5]),
            _orient(local[:, wedges], det < 0, [0, 2, 1, 3, 5, 4]),
            _orient(local[:, tets], det < 0, [0, 2, 1, 3]),
            keys,
        )

    def refine_triangles(self, triangles):
        """Refine oriented Tet4 faces; preserve their supplied winding and parent order."""
        a = _connectivity(triangles, 3, int(self.node_keys[-1, -1]) + 1)
        sorted_faces = np.sort(a, axis=1)
        words = _words(2)
        local = _indices(self.node_keys, sorted_faces[:, words].reshape(-1, 3)).reshape(-1, len(words))
        reverse = (a[:, 0] > a[:, 1]) ^ (a[:, 0] > a[:, 2]) ^ (a[:, 1] > a[:, 2])
        triangles, quads = _face_template()
        return (
            _orient(local[:, triangles], reverse, [0, 2, 1]),
            _orient(local[:, quads], reverse, [0, 3, 2, 1]),
        )

    def refine_lines(self, lines):
        a = _connectivity(lines, 2, int(self.node_keys[-1, -1]) + 1)
        words = np.sort(a[:, _words(1)], axis=2)
        chain = _indices(self.node_keys, words.reshape(-1, 3)).reshape(-1, 4)
        return np.stack((chain[:, :-1], chain[:, 1:]), axis=-1).reshape(-1, 2)

    def source_vertices(self, nodes):
        a = np.asarray(nodes)
        if a.dtype.kind not in "iu":
            raise ValueError("Expected integer node indices")
        return _indices(self.node_keys, np.repeat(a.reshape(-1, 1), 3, axis=1))
