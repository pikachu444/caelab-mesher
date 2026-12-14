"""Quad-dominant conversion of one CAD face triangulation by triangle pairing.

Two triangles that share an interior edge with opposite directions form the
quadrilateral ``(u, x, v, w)`` for triangles ``(u, v, w)`` and ``(v, u, x)``.
Candidate pairs are ranked by the minimum corner scaled Jacobian of the quad
(each corner's normalized edge cross product projected on the mean triangle
normal) and accepted greedily, so every triangle joins at most one quad. No
node is created or moved, therefore the boundary discretization shared with
neighbouring CAD faces stays conforming.
"""
from __future__ import annotations

import numpy as np

#: Minimum corner scaled Jacobian for an accepted quadrilateral.
QUAD_DOMINANT_FLOOR = 0.3
QUAD_ONLY_FLOOR = 0.15
#: Largest angle between the two triangle normals (cosine).
MAX_FOLD_COSINE = np.cos(np.radians(35.0))


def _unit(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return vectors / length


def quad_scaled_jacobian(points, quads, normals):
    """Minimum corner scaled Jacobian of each quad against a reference normal."""
    p = points[quads]
    worst = np.full(len(quads), np.inf)
    for i in range(4):
        e1 = _unit(p[:, (i + 1) % 4] - p[:, i])
        e2 = _unit(p[:, (i - 1) % 4] - p[:, i])
        value = np.einsum("ij,ij->i", np.cross(e1, e2), normals)
        worst = np.minimum(worst, value)
    worst[~np.isfinite(worst)] = -np.inf
    return worst


def _candidates(triangles):
    owner = {}
    for index, (a, b, c) in enumerate(triangles):
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            owner[(u, v)] = (index, w)
    pairs = []
    for (u, v), (left, w) in owner.items():
        if u < v and (v, u) in owner:
            right, x = owner[(v, u)]
            pairs.append((left, right, (u, x, v, w)))
    return pairs


def convert_face_quads(points, triangles, uv, face, boundary, *, target_size, mode, adaptive_front=False):
    """Return ``(xyz, triangles, quads, diagnostic)`` for one CAD face.

    ``points`` are the face's nodes (unchanged in the result), ``triangles``
    index them. ``uv``, ``face``, ``boundary`` and ``target_size`` are part of
    the call contract; pairing needs only the 3D geometry.
    """
    if mode not in ("quad-dom", "quad-only"):
        raise ValueError("Quad conversion requires Quad-Dom or Quad-Only mode")
    points = np.asarray(points, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    floor = QUAD_ONLY_FLOOR if mode == "quad-only" else QUAD_DOMINANT_FLOOR
    pairs = _candidates([tuple(map(int, row)) for row in triangles])
    diagnostic = {"method": "triangle_pair_merge", "mode": mode, "minimum_scaled_jacobian_floor": floor,
                  "candidate_pairs": len(pairs), "target_size": float(target_size)}
    if not pairs:
        diagnostic.update(quads=0, triangles=len(triangles), minimum_quad_scaled_jacobian=None)
        return points.copy(), triangles.copy(), np.empty((0, 4), np.int64), diagnostic
    normal = _unit(np.cross(points[triangles[:, 1]] - points[triangles[:, 0]],
                            points[triangles[:, 2]] - points[triangles[:, 0]]))
    left = np.array([p[0] for p in pairs])
    right = np.array([p[1] for p in pairs])
    quads = np.array([p[2] for p in pairs], dtype=np.int64)
    fold = np.einsum("ij,ij->i", normal[left], normal[right])
    reference = _unit(normal[left] + normal[right])
    score = quad_scaled_jacobian(points, quads, reference)
    score[~(fold >= MAX_FOLD_COSINE)] = -np.inf
    used = np.zeros(len(triangles), bool)
    accepted = []
    for k in np.argsort(-score, kind="stable"):
        if score[k] < floor:
            break
        if used[left[k]] or used[right[k]]:
            continue
        used[left[k]] = used[right[k]] = True
        accepted.append(k)
    new_quads = quads[accepted] if accepted else np.empty((0, 4), np.int64)
    remaining = triangles[~used]
    diagnostic.update(quads=len(new_quads), triangles=len(remaining),
                      minimum_quad_scaled_jacobian=float(score[accepted].min()) if accepted else None)
    return points.copy(), remaining, new_quads, diagnostic


__all__ = ["convert_face_quads", "quad_scaled_jacobian"]
