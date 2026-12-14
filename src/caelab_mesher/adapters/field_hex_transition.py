"""Conforming finite elements at the quad/two-triangle interfaces of HXTCombine."""

from collections import Counter, defaultdict

import numpy as np

from .hybrid_hex_core_geometry import CELL_FACES, opposite


def _key(face):
    return tuple(sorted(face))


def _faces(cell, family):
    return [tuple(cell[i] for i in indices) for indices in CELL_FACES[family]]


def trihedron_splits(trihedra):
    """MTrihedron joins (0,1,2,3) to (0,1,3) and (1,2,3) in Gmsh."""
    splits = {}
    for cell in trihedra:
        a, b, c, d = cell
        face = _key(cell)
        if face in splits or len(set(cell)) != 4:
            raise ValueError(f"Duplicate or collapsed Gmsh trihedron {face}")
        splits[face] = _key((b, d))
    return splits


def _split_face(face, diagonal):
    a, b, c, d = face
    if _key((b, d)) == diagonal:
        return ((a, b, d), (b, c, d))
    if _key((a, c)) == diagonal:
        return ((a, b, c), (a, c, d))
    raise ValueError(f"Trihedron diagonal {diagonal} is not across quad {face}")


def _interior_center(faces, coordinates, preferred):
    """Largest normalized clearance from the inward half-spaces of the faces."""
    planes = []
    for face in faces:
        points = np.asarray([coordinates[node] for node in face])
        normal = np.cross(points - np.roll(points, 1, axis=0), np.roll(points, -1, axis=0) - points)
        lengths = np.linalg.norm(normal, axis=1)
        if np.any(lengths == 0):
            raise ValueError("Degenerate face corner in a native HXTCombine cell")
        normal /= lengths[:, None]
        planes.extend(zip(normal, points))
    normals, corners = map(np.array, zip(*planes))
    width = np.max(np.ptp(corners, axis=0))
    offsets = np.einsum("ij,ij->i", normals, (corners - preferred) / width)
    if offsets.min() >= .08:
        return preferred
    # Only distorted cells require relocation. Four unknowns are the local
    # coordinates and the minimum signed distance to each supporting plane.
    from scipy.optimize import linprog
    result = linprog([0, 0, 0, -1], A_ub=np.column_stack((normals, np.ones(len(normals)))),
                     b_ub=offsets, bounds=[(-1., 1.)] * 3 + [(None, None)], method="highs")
    if not result.success:
        raise ValueError("Could not place a star point inside an HXTCombine transition")
    return preferred + width * result.x[:3]


def _star(out, faces, split_faces, coordinates, center):
    boundary = []
    for face in faces:
        diagonal = split_faces.get(_key(face))
        boundary.extend(_split_face(face, diagonal) if diagonal else (face,))
    apex = len(coordinates)
    coordinates.append(_interior_center(boundary, coordinates, center))
    for face in boundary:
        out[4 if len(face) == 3 else 7].append(face[::-1] + (apex,))


def _partition(points, splits, scale):
    nodes = list(points)
    host = tuple(range(8))
    faces = _faces(host, 5)
    out = defaultdict(list)
    if scale == 0:
        _star(out, faces, splits, nodes, points.mean(axis=0))
        return nodes, out
    center = _interior_center(faces, nodes, points.mean(axis=0))
    inner = tuple(range(8, 16))
    nodes.extend(center + scale * (points - center))
    out[5].append(inner)
    for face, inner_face in zip(faces, _faces(inner, 5)):
        frustum = inner_face + face
        if _key(face) not in splits:
            out[5].append(frustum)
            continue
        _star(out, _faces(frustum, 5), splits, nodes, np.mean([nodes[i] for i in frustum], axis=0))
    return nodes, out


def _meets_corner_floors(nodes, cells, minimum_sj, minimum_tet_sicn):
    from .gmsh_quality import FAMILIES, _corner_jacobians
    for family, rows in cells.items():
        points = np.asarray(nodes)[rows]
        if np.min(_corner_jacobians(points, FAMILIES[family][1])) <= max(minimum_sj, 0):
            return False
        if family == 4:
            # Signed inverse condition number of the regular-reference tet.
            # Isotropic scaling cancels; this is Gmsh's minSICN for Tet4.
            jac = (points[:, 1:] - points[:, :1]).transpose(0, 2, 1) @ _TET_REFERENCE_INVERSE
            inverse = np.cross(np.roll(jac, -1, axis=2), np.roll(jac, -2, axis=2), axis=1)
            denom = np.linalg.norm(jac, axis=(1, 2)) * np.linalg.norm(inverse, axis=(1, 2))
            sicn = 3 * np.linalg.det(jac) / np.maximum(denom, np.finfo(float).tiny)
            if np.min(sicn) < minimum_tet_sicn:
                return False
    return True


_TET_REFERENCE_INVERSE = np.linalg.inv([
    [1., .5, .5], [0., np.sqrt(3) / 2, np.sqrt(3) / 6], [0., 0., np.sqrt(2./3)]])


def conform_cells(coordinates, cells, new_node, *, minimum_sj=.025, minimum_tet_sicn=.08):
    """Preserve the native hex field and close every quad/two-triangle interface.

    An inner hex and six frusta tile a native hex with hanging faces. An unsplit
    frustum is a hex. Splitting a frustum about a star point preserves its five
    other quads and the two actual outer triangles. If this is too thin locally,
    shrink the inner hex or use a single full-thickness pyramid/tet star.
    """
    if set(cells) - {4, 5, 140}:
        raise ValueError(f"Unexpected HXTCombine volume families {sorted(cells)}")
    result = defaultdict(list)
    result[4].extend(cells.get(4, ()))
    splits = trihedron_splits(cells.get(140, ()))
    consumed = Counter()
    scales = Counter()
    for hexa in cells.get(5, ()):
        boundary = [f for f in _faces(hexa, 5) if _key(f) in splits]
        if not boundary:
            result[5].append(hexa)
            continue
        mapping = {node: i for i, node in enumerate(hexa)}
        local_splits = {_key(mapping[n] for n in f): _key(mapping[n] for n in splits[_key(f)]) for f in boundary}
        consumed.update(_key(f) for f in boundary)
        points = np.asarray([coordinates[i] for i in hexa], dtype=float)
        for scale in (.5, .27, 0.):
            nodes, out = _partition(points, local_splits, scale)
            if _meets_corner_floors(nodes, out, minimum_sj, minimum_tet_sicn):
                break
        else:
            raise ValueError(f"Standard transition cannot meet cell quality at native hex {hexa}")
        scales[scale] += 1
        tags = hexa + tuple(new_node(point) for point in nodes[8:])
        for family, rows in out.items():
            result[family].extend(tuple(tags[i] for i in row) for row in rows)
    if set(consumed) != set(splits) or any(n != 1 for n in consumed.values()):
        raise ValueError("Every Gmsh trihedron must match exactly one coarse hex face")
    return dict(result), {"native_hexes": len(cells.get(5, ())), "native_tets": len(cells.get(4, ())),
                          "trihedron_interfaces": len(splits), "native_hexes_repartitioned": sum(scales.values()),
                          "transition_scales": dict(scales)}


def audit_solid(cells, skin):
    """Check every paired face and its winding, and every original tagged CAD facet."""
    incidences = {}
    closed = set()
    counts = Counter()
    for family, rows in cells.items():
        for cell in rows:
            if len(set(cell)) != len(cell):
                raise ValueError(f"Collapsed type {family} element {cell}")
            for face in _faces(cell, family):
                k = _key(face)
                if k in closed:
                    raise ValueError(f"Nonmanifold volume face {k}")
                if k not in incidences:
                    incidences[k] = face
                else:
                    first = incidences.pop(k)
                    if not opposite(first, face):
                        raise ValueError(f"Conflicting volume face winding at {k}")
                    closed.add(k)
                    counts[len(k)] += 1
    expected = {_key(face) for face in skin}
    if len(skin) != len(expected) or incidences.keys() != expected:
        missing = expected.difference(incidences)
        extra = incidences.keys() - expected
        raise ValueError(f"CAD facets differ from free mesh faces: {len(missing)} missing, {len(extra)} extra")
    return {"exterior_faces": len(expected), "paired_triangles": counts[3], "paired_quads": counts[4]}, incidences.values()
