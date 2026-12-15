"""Identify acute convex dihedrals on the audited, oriented CAD skin."""
import math

import numpy as np


def planar_wedges(model, *, length=None):
    """Bound corner SJ at straight edges between two planar faces.

    For a positive tetrahedron touching the edge, the SJ at its endpoint
    is sin(alpha) * sin(beta) * sin(theta). The first two angles are
    against the edge, theta is the interior dihedral. Inside a convex
    wedge narrower than pi/2, a conforming fan cannot improve this bound.

    Use face normals and the actual oriented triangle edges. A signed
    curve tag in an OCC wire need not follow the outward skin direction.
    Require all segments to agree. Curved surfaces, seams, unverified
    orientations and inconsistent CAD are outside the certificate.
    """
    planes = {}
    for _, tag in model.getEntities(2):
        if model.getType(2, tag) != 'Plane':
            continue
        for _, edge in model.getBoundary([(2, tag)], combined=False, oriented=False):
            planes.setdefault(edge, []).append(tag)

    result = []
    for edge, faces in planes.items():
        if len(faces) != 2 or faces[0] == faces[1] or model.getType(1, edge) != 'Line':
            continue
        lo, hi = model.getParametrizationBounds(1, edge)
        mid = (lo + hi) / 2
        point = model.getValue(1, edge, mid)
        normal = [model.getNormal(t, model.getParametrization(2, t, point)) for t in faces]
        dot = np.dot(*normal)
        if dot >= 0:
            continue
        cross = np.cross(*normal)
        angle = math.atan2(np.linalg.norm(cross), -dot)
        if not 0 < angle < math.asin(.025):
            continue
        tangent = model.getDerivative(1, edge, mid)
        tangent /= np.linalg.norm(tangent)
        if any(abs(tangent @ n) > 1.e-10 for n in normal):
            continue
        segments = model.mesh.getElementsByType(1, edge)[1].reshape(-1, 2)
        if not len(segments):
            continue
        ids, coords, _ = model.mesh.getNodes(1, edge, includeBoundary=True)
        order = np.argsort(ids)
        ordered = ids[order]
        indices = np.searchsorted(ordered, segments)
        if np.any(indices == len(ids)) or not np.array_equal(ordered[indices], segments):
            continue
        points = coords.reshape(-1, 3)[order][indices]
        directions = points[:, 1] - points[:, 0]
        # Ensure a numerically displaced CAD endpoint did not open the wedge.
        reference = model.occ.getMass(1, edge) if length is None else length
        if np.max(np.linalg.norm(np.cross(points - point, tangent), axis=2)) > 1.e-9 * reference:
            continue
        signs = np.sign(directions @ cross)
        if not np.all(signs):
            continue
        pairs = np.where(signs[:, None] > 0, segments, segments[:, ::-1])
        for face in faces:
            rows = model.mesh.getElementsByType(2, face)[1].reshape(-1, 3)
            directed = {(a, b) for row in rows for a, b in
                        ((row[0], row[1]), (row[1], row[2]), (row[2], row[0]))}
            if any((a, b) not in directed or (b, a) in directed for a, b in pairs):
                break
            pairs = pairs[:, ::-1]
        else:
            result.append(dict(edge=int(edge), faces=list(map(int, faces)), segments=len(segments),
                               degrees=math.degrees(angle), sj_upper_bound=math.sin(angle)))
    return result
