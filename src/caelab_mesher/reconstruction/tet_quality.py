"""Normalized minimum-altitude / longest-edge quality of linear tetrahedra.

For a tetrahedron with signed volume ``V``, largest face area ``A`` and
longest edge ``L`` the smallest altitude is ``h = 3|V| / A``. The measure is
``sign(V) * h / (L * sqrt(2/3))``, which is exactly one for the regular
tetrahedron (``h = L * sqrt(2/3)``), tends to zero for slivers, caps and
needles, and is negative for inverted cells.
"""
from __future__ import annotations

import numpy as np

_REGULAR = np.sqrt(2.0 / 3.0)
_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_FACES = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))
_CHUNK = 65536


def quality_values(points, cells):
    """Quality per tetrahedron; zero for cells with a zero-length edge or face."""
    points = np.asarray(points, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 3 or cells.ndim != 2 or cells.shape[1] != 4:
        raise ValueError("Expected (n, 3) points and (m, 4) tetrahedra")
    if len(cells) and (cells.min() < 0 or cells.max() >= len(points)):
        raise ValueError("A tetrahedron references a missing point")
    result = np.empty(len(cells), dtype=np.float64)
    for start in range(0, len(cells), _CHUNK):
        p = points[cells[start:start + _CHUNK]]
        det = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))
        longest = np.max([np.linalg.norm(p[:, j] - p[:, i], axis=1) for i, j in _EDGES], axis=0)
        largest = np.max([np.linalg.norm(np.cross(p[:, b] - p[:, a], p[:, c] - p[:, a]), axis=1) / 2
                          for a, b, c in _FACES], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            altitude = np.abs(det) / 2.0 / largest  # 3|V|/A with V = det/6
            value = np.sign(det) * altitude / (longest * _REGULAR)
        value[~np.isfinite(value)] = 0.0
        result[start:start + len(p)] = value
    return result


__all__ = ["quality_values"]
