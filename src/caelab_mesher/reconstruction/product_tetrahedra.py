"""Conforming body-centred tetrahedral seeds on a single product region."""

import numpy as np

from .mesh_complex import _connectivity, _determinants


# Gmsh Hex8 boundary orientation. The normal of each ring points away from
# its centre, fixing the sign of both the boundary and interior tetrahedra.
_OUTWARD = np.array(((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                     (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)))


def _cycle(row):
    start = row.index(min(row))
    return row[start:] + row[:start]


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def body_centred_split(points, bricks, patches, centers, bisected):
    """Join neighbours across whole quads and cone the CAD skin in its own frame.

    Arithmetic centres and optional CAD edge midpoints are supplied as point
    indices. A midpoint splits the complete edge star, including any interior
    face crossed by that edge. No coordinate-based node identification is used.
    """
    xyz = np.asarray(points, dtype=float)
    bricks = _connectivity(bricks, 8, len(xyz), "Hex8")
    centers = np.asarray(centers)
    if centers.shape != (len(bricks),) or centers.dtype.kind not in "iu":
        raise ValueError("Expected one centre index per brick")
    added = centers.tolist() + list(bisected.values())
    if (len(set(added)) != len(added) or min(added) < 0 or max(added) >= len(xyz)
            or set(added).intersection(bricks.ravel())):
        raise ValueError("Invalid centre or midpoint inventory")

    cells = []
    uses = {}
    for center, faces in zip(centers.tolist(), bricks[:, _OUTWARD].tolist()):
        for row in faces:
            key = tuple(sorted(row))
            if key not in uses:
                uses[key] = center, _cycle(row)
                continue
            first = uses[key]
            if first is None or first[1] != _cycle(row[::-1]):
                raise ValueError("Inconsistent interior brick face cycles")
            uses[key] = None
            other, ring = first
            # In a regular lattice the four tetrahedra about the line of
            # centres are congruent disphenoids, with no face diagonal.
            for a, b in zip(ring, ring[1:]+ring[:1]):
                mid = bisected.get(_edge(a, b))
                if mid is None:
                    cells.append((other, center, a, b))
                else:
                    cells.extend(((other, center, a, mid), (other, center, mid, b)))

    split_edges = set()
    skin = {}
    for face, rows in patches.items():
        rows = _connectivity(rows, 4, len(xyz), "Quad4")
        triangles = []
        diagonal = xyz[rows[:, :2]]-xyz[rows[:, 2:]]
        squared = np.sum(diagonal**2, axis=2)
        for row, (ac, bd) in zip(rows.tolist(), squared.tolist()):
            owner = uses.pop(tuple(sorted(row)), None)
            if owner is None:
                raise ValueError("Duplicate or unowned boundary quad")
            center, outward = owner
            reverse = _cycle(row) != outward
            if reverse and _cycle(row[::-1]) != outward:
                raise ValueError("Inconsistent CAD and brick face cycles")
            a, b, c, d = row
            # Resolve numerically tied diagonals by endpoint IDs. The
            # comparison is invariant to a rotation or reversal of the ring.
            tie = abs(ac-bd) <= 1e-10*max(ac, bd)
            use_bd = _edge(b, d) < _edge(a, c) if tie else bd < ac
            if use_bd:
                a, b, c, d = b, c, d, a
            parts = [(a, b, c), (c, d, a)]
            if bisected:
                # Only directed perimeter edges may be prescribed, never a
                # newly chosen diagonal. Preserve the CAD orientation.
                for i, tri in enumerate(tuple(parts)):
                    for j in (0, 1):
                        u, v, w = tri[j:]+tri[:j]
                        edge = _edge(u, v)
                        if edge in bisected:
                            if len(parts) > 2:
                                raise ValueError("Multiple prescribed bisections on a boundary quad")
                            split_edges.add(edge)
                            mid = bisected[edge]
                            parts[i] = (u, mid, w)
                            parts.append((mid, v, w))
            triangles.extend(parts)
            cells.extend((center, *(tri[::-1] if reverse else tri)) for tri in parts)
        skin[face] = np.asarray(triangles, dtype=np.int64)
    if any(owner is not None for owner in uses.values()) or split_edges != bisected.keys():
        raise ValueError("Incomplete brick boundary or unmatched edge bisection")
    cells = np.asarray(cells, dtype=np.int64)
    det = _determinants(xyz, cells)
    if not np.all(np.isfinite(det) & (det > 0)):
        raise ValueError("Folded body-centred tetrahedral seed")
    return cells, skin
