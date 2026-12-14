"""Explicit, conforming subdivision of a whole linear Tet4 mesh into Hex8.

This is an FE mesh conversion, not a CAD mesher or a structured-hex scheme.
Every tetrahedron becomes four hexahedra. Shared original node IDs determine
shared edges/faces; coincident but independently numbered nodes are not welded.
The caller must supply the complete conforming tetrahedral domain, including
both sides of every interface that must remain connected. No quality improvement
or preservation of a curved CAD surface beyond the input linear FE skin is implied.

The construction is described in Coreform Cubit's THex documentation and in
Leland et al., "The Geode Algorithm for Converting a Hex-Dominant Mesh into a
Hexahedral Mesh" (Sandia). This implementation uses NumPy and no external mesher.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools

import numpy as np

from .meshing_process import check_cancelled


_EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
# Outward face order for a positive Tet4, det([p1-p0,p2-p0,p3-p0]) > 0.
_FACES = np.array([(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)])
_FRAMES = ((0, 1, 2, 3), (1, 0, 3, 2), (2, 0, 1, 3), (3, 0, 2, 1))
_SIGNS = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                   (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)])


def _readonly(a):
    a.flags.writeable = False
    return a


def _integer_array(value, shape, label):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iu":
        raise ValueError(f"{label} must be an integer array with shape {shape}")
    return a


def _rows(a):
    """Structured numeric rows, ordered as np.unique(axis=0), not byte strings."""
    a = np.ascontiguousarray(a, dtype=np.int64)
    return a.view(np.dtype([(f"i{i}", a.dtype) for i in range(a.shape[1])])).ravel()


def _indices(sorted_rows, requested):
    keys = _rows(sorted_rows)
    wanted = _rows(requested)
    index = np.searchsorted(keys, wanted)
    if np.any(index == len(keys)) or not np.array_equal(keys[index], wanted):
        raise ValueError("Requested boundary is not part of the tetrahedral mesh")
    return index


@dataclass(frozen=True)
class Hex8SubdivisionQuality:
    """Per-child diagnostics at all 8 corners and all 8 full-integration points."""

    corner_minimum_determinant: np.ndarray
    gauss_minimum_determinant: np.ndarray
    minimum_scaled_jacobian: np.ndarray
    volume: np.ndarray


@dataclass(frozen=True)
class TetHexSubdivision:
    points: np.ndarray
    hexahedra: np.ndarray
    parent_tetrahedra: np.ndarray
    part_ids: np.ndarray | None
    boundary_quads: np.ndarray
    boundary_parent_triangles: np.ndarray
    boundary_tags: np.ndarray | None
    source_boundary_triangles: np.ndarray
    source_edges: np.ndarray
    source_faces: np.ndarray
    source_tetrahedron_volumes: np.ndarray
    original_node_count: int
    quality: Hex8SubdivisionQuality


def _quality(points, cells, cancel):
    count = len(cells)
    corner_min = np.full(count, np.inf)
    gauss_min = np.full(count, np.inf)
    scaled_min = np.full(count, np.inf)
    volume = np.zeros(count)
    gauss = tuple(itertools.product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3))
    samples = []
    for is_gauss, locations in ((False, _SIGNS), (True, gauss)):
        for location in locations:
            s = 1 + _SIGNS * location
            gradient = np.column_stack((
                _SIGNS[:, 0] * s[:, 1] * s[:, 2],
                _SIGNS[:, 1] * s[:, 0] * s[:, 2],
                _SIGNS[:, 2] * s[:, 0] * s[:, 1],
            )) / 8
            samples.append((is_gauss, gradient))
    for start in range(0, count, 4096):
        check_cancelled(cancel)
        stop = min(start + 4096, count)
        xyz = points[cells[start:stop]]
        xyz -= xyz[:, :1, :]  # Translation must not reduce derivative accuracy.
        for is_gauss, gradient in samples:
            jac = np.einsum("eni,nj->eij", xyz, gradient)
            determinant = np.linalg.det(jac)
            norm_product = np.prod(np.linalg.norm(jac, axis=1), axis=1)
            scaled = determinant / norm_product
            invalid = ~np.isfinite(determinant) | ~np.isfinite(scaled) | (determinant <= 0)
            if np.any(invalid):
                child = start + int(np.flatnonzero(invalid)[0])
                raise ValueError(f"Subdivision has nonpositive or nonfinite Hex8 Jacobian at child {child}")
            target = gauss_min if is_gauss else corner_min
            target[start:stop] = np.minimum(target[start:stop], determinant)
            scaled_min[start:stop] = np.minimum(scaled_min[start:stop], scaled)
            if is_gauss:
                volume[start:stop] += determinant
    return Hex8SubdivisionQuality(*map(_readonly, (corner_min, gauss_min, scaled_min, volume)))


def _check_child_volumes(source_points, tets, points, children, volumes, source_volumes, cancel=None, *, fractions=None):
    """Bound the volume error caused by storing barycentres in global float64.

    Each convex barycentre uses at most seven rounded arithmetic operations.
    Eight ULPs at its parent's largest coordinate bound each component's
    construction error (including underflow). For Hex8, sum(abs(dN/dxi))=1,
    so every Jacobian-column perturbation has norm at most sqrt(3)*that bound.
    The determinant's multilinear expansion then bounds its perturbation.
    Column norms themselves are bounded by half the longest parallel child
    edge, because each derivative is a convex bilinear average of four edges.
    Integrating the bound multiplies it by eight on [-1,1]^3.

    The bound is capped separately by the existing native relative-volume
    contract of 1e-9: large coordinate ULPs cannot authorize a large geometric
    change. The independent finite/positive corner and Gauss checks still reject
    actual collapse. The original relative integration check remains as the
    baseline for determinant arithmetic on well-scaled local coordinates.
    """
    parallel_edges = (((0, 1), (3, 2), (4, 5), (7, 6)),
                      ((0, 3), (1, 2), (4, 7), (5, 6)),
                      ((0, 4), (1, 5), (2, 6), (3, 7)))
    for start in range(0, len(tets), 1024):
        check_cancelled(cancel)
        stop = min(start+1024, len(tets))
        magnitude = np.max(np.abs(source_points[tets[start:stop]]), axis=(1, 2))
        epsilon = np.repeat(8*np.spacing(magnitude)*np.sqrt(3), 4)
        xyz = points[children[4*start:4*stop]]
        norms = []
        for pairs in parallel_edges:
            pairs = np.asarray(pairs)
            norms.append(np.linalg.norm(xyz[:, pairs[:, 1]]-xyz[:, pairs[:, 0]], axis=2).max(axis=1)/2)
        a, b, c = norms
        bound = 8*(epsilon*(a*b+a*c+b*c)+epsilon**2*(a+b+c)+epsilon**3)
        expected = (np.repeat(source_volumes[start:stop]/4, 4) if fractions is None else
                    (source_volumes[start:stop, None]*fractions[start:stop]).ravel())
        difference = np.abs(volumes[4*start:4*stop]-expected)
        if np.any(difference > 1e-9*expected):
            raise ValueError('Coordinate precision changes a child FE volume by more than 1e-9; '
                             'move the source coordinate origin nearer the mesh before subdivision')
        if (not np.isfinite(bound).all() or
                np.any(difference > 2e-11*expected+bound)):
            raise ValueError('Hex8 child volumes do not preserve the source Tet4 volume within float64 construction error')


def subdivide_tet4(points, tetrahedra, *, part_ids=None, boundary_triangles=None,
                   boundary_tags=None, cancel=None):
    """Convert every positive Tet4, preserving shared topology and linear skin.

    Node order is original nodes, unique edge midpoints, unique face centroids,
    then tetrahedron centroids. Children are grouped by source tetrahedron and
    its four original vertices. Optional integer part IDs and boundary tags are
    repeated without changing values. Supplied boundary triangles must exactly
    cover the free tetrahedron faces; their input ordering is retained in the
    parent map. Returned arrays are read-only and share no memory with inputs.

    In exact arithmetic each child is an affine image of the reference child.
    On [0,1]^3 its x coordinate is s*(1/2-(t+u)/6+t*u/12), with cyclic y,z.
    Its Jacobian has positive diagonal, nonpositive off-diagonal entries and
    strictly positive row diagonal dominance (at least 1/12). Its determinant
    therefore cannot cross zero, and is positive at the origin. A positive
    source tetrahedron preserves this sign throughout the child. Floating-point
    output additionally must pass all corner/Gauss checks and per-parent volume
    conservation. This does not detect arbitrary overlap between input tets.
    """
    check_cancelled(cancel)
    raw_points = np.asarray(points)
    if (raw_points.ndim != 2 or raw_points.shape[1] != 3 or len(raw_points) < 4
            or raw_points.dtype.kind not in "fiu"):
        raise ValueError("Points must be real Nx3 coordinates")
    p = np.array(raw_points, dtype=np.float64, copy=True)
    if not np.isfinite(p).all():
        raise ValueError("Points must be finite")
    raw_tets = np.asarray(tetrahedra)
    if raw_tets.ndim != 2 or raw_tets.shape[1] != 4 or not len(raw_tets):
        raise ValueError("A nonempty Mx4 Tet4 mesh is required")
    tets = _integer_array(raw_tets, raw_tets.shape, "Tetrahedra")
    if np.any(tets >= len(p)) or np.any(tets < 0):
        raise ValueError("Tetrahedron node index is out of range")
    tets = np.array(tets, dtype=np.int64, copy=True)
    ordered_tets = np.sort(tets, axis=1)
    if np.any(np.diff(ordered_tets, axis=1) == 0):
        raise ValueError("A tetrahedron cannot repeat nodes")
    if len(np.unique(ordered_tets, axis=0)) != len(tets):
        raise ValueError("Duplicate tetrahedra are not a conforming mesh")
    del ordered_tets
    parts = None if part_ids is None else np.array(
        _integer_array(part_ids, (len(tets),), "Part IDs"), copy=True)
    source_xyz = p[tets]
    source_det = np.linalg.det(np.swapaxes(source_xyz[:, 1:] - source_xyz[:, :1], 1, 2))
    if np.any(~np.isfinite(source_det) | (source_det <= 0)):
        raise ValueError("Every source Tet4 must have a finite positive signed volume")
    source_volume = source_det / 6
    centers = source_xyz[:, 0] + np.sum(source_xyz[:, 1:] - source_xyz[:, :1], axis=1) / 4
    del source_xyz, source_det
    check_cancelled(cancel)
    edges, edge_inverse = np.unique(np.sort(tets[:, _EDGES].reshape(-1, 2), axis=1),
                                    axis=0, return_inverse=True)
    edge_inverse = edge_inverse.reshape(-1, 6)
    oriented_faces = tets[:, _FACES].reshape(-1, 3)
    faces, first, face_inverse, counts = np.unique(
        np.sort(oriented_faces, axis=1), axis=0, return_index=True,
        return_inverse=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Source tetrahedra contain a nonmanifold face")
    inversions = sum(oriented_faces[:, i] > oriented_faces[:, j]
                     for i in range(3) for j in range(i + 1, 3))
    orientation_sum = np.bincount(face_inverse, weights=1 - 2 * (inversions % 2))
    if np.any(orientation_sum[counts == 2] != 0):
        raise ValueError("Shared tetrahedron faces must have opposite orientations")
    free = np.flatnonzero(counts == 1)
    if boundary_triangles is None:
        boundary = oriented_faces[first[free]].copy()
        boundary_face_indices = free
    else:
        raw_boundary = np.asarray(boundary_triangles)
        boundary = np.array(_integer_array(raw_boundary, (len(free), 3), "Boundary triangles"),
                            dtype=np.int64, copy=True)
        boundary_face_indices = _indices(faces, np.sort(boundary, axis=1))
        if not np.array_equal(np.sort(boundary_face_indices), free):
            raise ValueError("Boundary triangles must cover every free face exactly once")
    tags = None if boundary_tags is None else np.array(
        _integer_array(boundary_tags, (len(boundary),), "Boundary tags"), copy=True)
    outward_boundary = oriented_faces[first[boundary_face_indices]]
    face_inverse = face_inverse.reshape(-1, 4)
    del oriented_faces, first, counts, inversions, orientation_sum
    check_cancelled(cancel)
    node_count = len(p)
    edge_offset = node_count
    face_offset = edge_offset + len(edges)
    cell_offset = face_offset + len(faces)
    edge_points = p[edges[:, 0]] + (p[edges[:, 1]] - p[edges[:, 0]]) / 2
    face_points = p[faces[:, 0]] + ((p[faces[:, 1]] - p[faces[:, 0]])
                                  + (p[faces[:, 2]] - p[faces[:, 0]])) / 3
    new_points = np.concatenate((p, edge_points, face_points, centers))
    del edge_points, face_points, centers
    if not np.isfinite(new_points).all():
        raise ValueError("Subdivision coordinates cannot be represented as finite float64 values")
    edge_lookup = {tuple(edge): i for i, edge in enumerate(_EDGES)}
    face_lookup = {tuple(sorted(face)): i for i, face in enumerate(_FACES)}
    children = np.empty((len(tets), 4, 8), dtype=np.int64)
    for corner, (v, a, b, c) in enumerate(_FRAMES):
        def edge(i, j):
            return edge_offset + edge_inverse[:, edge_lookup[tuple(sorted((i, j)))]]

        def face(i, j, k):
            return face_offset + face_inverse[:, face_lookup[tuple(sorted((i, j, k)))]]

        children[:, corner] = np.column_stack((
            tets[:, v], edge(v, a), face(v, a, b), edge(v, b),
            edge(v, c), face(v, a, c), cell_offset + np.arange(len(tets)), face(v, b, c),
        ))
    children = children.reshape(-1, 8)
    boundary_edges = np.stack((outward_boundary[:, (0, 1)], outward_boundary[:, (1, 2)],
                               outward_boundary[:, (2, 0)]), axis=1)
    boundary_midpoints = edge_offset + _indices(edges, np.sort(boundary_edges.reshape(-1, 2), axis=1))
    boundary_midpoints = boundary_midpoints.reshape(-1, 3)
    quads = np.empty((len(boundary), 3, 4), dtype=np.int64)
    for corner in range(3):
        quads[:, corner] = np.column_stack((
            outward_boundary[:, corner], boundary_midpoints[:, corner],
            face_offset + boundary_face_indices, boundary_midpoints[:, (corner - 1) % 3],
        ))
    quality = _quality(new_points, children, cancel)
    _check_child_volumes(p, tets, new_points, children, quality.volume, source_volume, cancel)
    check_cancelled(cancel)
    return TetHexSubdivision(
        points=_readonly(new_points), hexahedra=_readonly(children),
        parent_tetrahedra=_readonly(np.repeat(np.arange(len(tets)), 4)),
        part_ids=None if parts is None else _readonly(np.repeat(parts, 4)),
        boundary_quads=_readonly(quads.reshape(-1, 4)),
        boundary_parent_triangles=_readonly(np.repeat(np.arange(len(boundary)), 3)),
        boundary_tags=None if tags is None else _readonly(np.repeat(tags, 3)),
        source_boundary_triangles=_readonly(boundary), source_edges=_readonly(edges),
        source_faces=_readonly(faces), source_tetrahedron_volumes=_readonly(source_volume),
        original_node_count=node_count, quality=quality,
    )
