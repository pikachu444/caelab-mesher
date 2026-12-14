"""Find candidate lattice centres within a closed, triangulated solid."""
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree


def interior_lattice_cells(skin, coordinates, origin, dimensions, pitch, clearance):
    """Screen columns by ray parity and vertex distance before exact CAD checks.

    A ray hitting a projected triangle edge or a nearly parallel triangle
    is ambiguous. Keep that entire column for the normal OCC and PLC tests.
    Coordinates here are in the lattice frame, including for rotated solids.
    """
    base = np.asarray(origin) + .5 * pitch
    triangles = (np.asarray([[coordinates[n] for n in face] for face in skin]) - base) / pitch
    ny, nz = dimensions[1:]
    hits = defaultdict(list)
    uncertain = set()
    tolerance = 1e-9
    for triangle in triangles:
        uv = triangle[:, 1:]
        low = np.maximum(0, np.ceil(uv.min(axis=0) - tolerance).astype(int))
        high = np.minimum((ny - 1, nz - 1), np.floor(uv.max(axis=0) + tolerance).astype(int))
        if np.any(low > high):
            continue
        a, b, c = uv
        first, second = b - a, c - a
        area = first[0] * second[1] - first[1] * second[0]
        parallel = abs(area) <= tolerance * max(1., abs(first).max(), abs(second).max()) ** 2
        for j in range(low[0], high[0] + 1):
            for k in range(low[1], high[1] + 1):
                if parallel:
                    uncertain.add((j, k))
                    continue
                y, z = j - a[0], k - a[1]
                v = (y * second[1] - z * second[0]) / area
                w = (first[0] * z - first[1] * y) / area
                margin = min(v, w, 1. - v - w)
                if margin > tolerance:
                    hits[j, k].append(triangle[0, 0] + v * (triangle[1, 0] - triangle[0, 0])
                                     + w * (triangle[2, 0] - triangle[0, 0]))
                elif margin >= -tolerance:
                    uncertain.add((j, k))

    axis = np.arange(dimensions[0])
    candidates = []
    for j, k in hits.keys() | uncertain:
        crossings = sorted(hits.get((j, k), ()))
        indices = axis
        if (j, k) not in uncertain and len(crossings) % 2 == 0:
            indices = axis[np.searchsorted(crossings, axis) % 2 == 1]
        candidates.extend((int(i), j, k) for i in indices)
    if not candidates:
        return []
    # Distance to any shell vertex is an upper bound on distance to the shell.
    tree = cKDTree(list(coordinates.values()))
    distance, _ = tree.query(base + pitch * np.asarray(candidates))
    return sorted(cell for cell, d in zip(candidates, distance) if d > clearance - tolerance * pitch)
