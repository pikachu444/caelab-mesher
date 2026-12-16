"""Elevate an oriented, restored OCC cell complex by shared edge ID."""
from collections import defaultdict

import numpy as np

from ..reconstruction.high_order_quality import EDGES, element_quality, surface_gauss_geometry
from ..reconstruction.tet_optimizer import curved_midside_trial
from .occ_carriers import _project

# Linear type -> (quadratic type, family, number of corner nodes).
ELEVATION = {1: (8, "line3", 2), 2: (9, "tri6", 3), 3: (16, "quad8", 4),
             4: (11, "tet10", 4), 5: (17, "hex20", 8), 6: (18, "wedge15", 6)}


def _face_targets(model, tag, chords, *, incident=None):
    xyz, uv = _project(model, tag, chords)
    if not np.isfinite(xyz).all() or not np.isfinite(uv).all():
        raise ValueError(f"Nonfinite quadratic projection on face {tag}")
    if model.isInside(2, tag, uv, True) == len(chords):
        return xyz
    if incident is None:
        raise ValueError(f"Quadratic projection outside trimmed CAD face {tag}")
    # A closest point on the supporting surface need not lie in the
    # trim. Backtrack towards the incident cells' certified interior
    # samples. Never attach a face node to a neighbouring edge or patch.
    for i, pair in enumerate(uv.reshape(-1, 2)):
        if model.isInside(2, tag, pair, True):
            continue
        centers, radius = incident(i)
        for step in range(10, 0, -1):
            proposals = chords[i]+(centers-chords[i])*2.**-step
            projected, params = _project(model, tag, proposals)
            distance = np.linalg.norm(projected-chords[i], axis=1)
            valid = [j for j, point in enumerate(params.reshape(-1, 2))
                     if distance[j] <= radius and model.isInside(2, tag, point, True)]
            if valid:
                xyz[i] = projected[min(valid, key=distance.__getitem__)]
                break
        else:
            raise ValueError(f"Quadratic projection outside trimmed CAD face {tag}")
    return xyz


def _backtrack(xyz, first, straight, target, groups, h, changed=None):
    """Damp shared unknowns, retesting the complete union of changed stars."""
    alpha = np.ones(len(straight))
    rejected = []
    for step in range(14):
        xyz[first:] = np.where(alpha[:, None] == 1, target, straight + alpha[:, None]*(target-straight))
        failed = []
        for family, rows, normal in groups:
            count = rows.shape[1]-len(EDGES[family])
            if changed is not None:
                affected = changed[rows[:, count:]-first].any(axis=1)
                rows = rows[affected]
                if not len(rows):
                    continue
                if normal is not None:
                    normal = normal[affected]
            q = element_quality(family, xyz[rows], normal=normal, h=h)
            bad = ~q.certified_positive | (q.distortion < .1)
            if step == 0:
                bad |= (q.sicn < .025) | (q.sj < .025)
            if bad.any():
                failed.append(rows[bad, count:].ravel()-first)
                if step == 0 and family == "tet10":
                    rejected.append(rows[bad])
        if not failed:
            return alpha, step, rejected
        if step == 12:
            # A last local step can invalidate a neighbouring star. Test
            # the common affine limit on the *entire* mesh before refusal.
            alpha.fill(0.)
            changed = None
            continue
        changed = np.zeros(len(alpha), bool)
        changed[np.concatenate(failed)] = True
        alpha[changed] /= 2
    raise ValueError("Unable to certify quadratic cells at straight midpoints")


def _redistribute(model, xyz, first, target, groups, rejected, owners, lengths):
    """Lift a damped star back onto the original trimmed surface charts."""
    moving = np.array([i for i in np.unique(np.vstack(rejected)[:, 4:]) if owners[i][0] == 2], int)
    if not len(moving):
        return moving
    faces = np.array([owners[i][1] for i in moving])
    charts = []
    for tag in np.unique(faces):
        at = np.flatnonzero(faces == tag)
        ids = moving[at]
        uv = model.getParametrization(2, tag, target[ids-first].ravel()).reshape(-1, 2)
        tangent = model.getDerivative(2, tag, uv.ravel()).reshape(-1, 2, 3)
        speed = np.linalg.norm(tangent, axis=2)
        if not np.all(speed > 0):
            raise ValueError("Singular CAD chart at movable midside")
        charts.append((tag, at, uv, lengths[ids-first, None]/speed))

    def chart(step):
        positions = np.empty((len(moving), 3))
        tangent = np.empty((len(moving), 2, 3))
        for tag, at, base, scale in charts:
            uv = (base+step[at]*scale).ravel()
            positions[at] = model.getValue(2, tag, uv).reshape(-1, 3)
            tangent[at] = model.getDerivative(2, tag, uv).reshape(-1, 2, 3)*scale[..., None]
        return positions, tangent

    stars = np.vstack([rows[np.isin(rows[:, 4:], moving).any(axis=1)]
                       for family, rows, _ in groups if family == "tet10"])
    xyz[first:] = target
    trial = curved_midside_trial(xyz, stars, moving, chart)
    for tag, at, _, _ in charts:
        target[moving[at]-first] = _face_targets(model, tag, trial[at])
    return moving


def elevate(model, nodes, owners, support, witnesses, dimension, h):
    """Classify edges on the lowest-dimensional carrier before any SDK mutation."""
    sdk = model.mesh
    first = max(nodes)+1
    mid, by_owner, blocks = {}, defaultdict(list), []
    for dim in range(1, dimension+1):
        for _, tag in model.getEntities(dim):
            for kind, ids, conn in zip(*sdk.getElements(dim, tag)):
                _, family, count = ELEVATION[kind]
                rows = []
                for corners in conn.reshape(-1, count).tolist():
                    row = corners.copy()
                    for i, j in EDGES[family]:
                        edge = tuple(sorted((corners[i], corners[j])))
                        if edge not in mid:
                            identifier = mid[edge] = first+len(mid)
                            by_owner[dim, tag].append(identifier)
                            owners[identifier] = [dim, tag]
                        elif owners[mid[edge]][0] == dim and owners[mid[edge]][1] != tag:
                            raise ValueError("Ambiguous shared edge carrier")
                        row.append(mid[edge])
                    rows.append(row)
                blocks.append((dim, tag, kind, ids, np.array(rows)))

    xyz = np.empty((first+len(mid), 3))
    xyz[list(nodes)] = list(nodes.values())
    a, b = np.array(list(mid)).T
    straight = xyz[a] + .5*(xyz[b]-xyz[a])
    target = straight.copy()
    groups = []
    projected_faces = set()
    for dim, tag, kind, _, rows in blocks:
        indices = np.asarray(by_owner[dim, tag], int)-first
        if dim == 1 and witnesses:
            target[rows[:, 2]-first] = witnesses["edges"][tag]["midpoints"]
        if dim == 2 and len(indices) and tag not in projected_faces:
            def incident(i):
                index = indices[i]
                centers = []
                for d, face, k, _, cells in blocks:
                    if (d, face) == (2, tag):
                        count = ELEVATION[k][2]
                        uses = np.any(cells[:, count:] == first+index, axis=1)
                        centers.extend(xyz[cells[uses, :count]].mean(axis=1))
                return np.asarray(centers), .25*np.linalg.norm(xyz[a[index]]-xyz[b[index]])

            target[indices] = _face_targets(model, tag, straight[indices], incident=incident)
            projected_faces.add(tag)
        if dim >= 2:
            normal = None
            if dim == 2:
                normal = (witnesses["faces"][f"{tag}:{kind}"]["normals"] if witnesses else support["normals"][tag])
                normal = np.broadcast_to(np.asarray(normal), (len(rows), 3))
            groups.append((ELEVATION[kind][1], rows, normal))

    alpha, steps, rejected = _backtrack(xyz, first, straight, target, groups, h)
    redistributed = 0
    if rejected:
        moved = _redistribute(model, xyz, first, target, groups, rejected, owners,
                              np.linalg.norm(xyz[a]-xyz[b], axis=1))
        if len(moved):
            changed = alpha < 1
            changed[moved-first] = True
            alpha, retries, _ = _backtrack(xyz, first, straight, target, groups, h, changed)
            steps += retries
            redistributed = len(moved)
    # Record the actual carrier residual independently of the distance
    # moved along the projection segment. A tangential move can stay on CAD.
    damped = (alpha < 1) & np.any(target != straight, axis=1)
    projected = {}
    for (dim, tag), ids in by_owner.items():
        if ids:
            moved = np.asarray(ids)[damped[np.asarray(ids)-first]]
            if len(moved):
                if dim == 1:
                    actual = model.getClosestPoint(1, tag, xyz[moved].ravel())[0].reshape(-1, 3)
                else:
                    actual = _face_targets(model, tag, xyz[moved])
                projected.update(zip(moved.tolist(), actual.tolist()))
            sdk.addNodes(dim, tag, ids, xyz[ids].ravel())
            nodes.update(zip(ids, xyz[ids].tolist()))
    if witnesses:
        for dim, tag, kind, _, rows in blocks:
            if dim != 2:
                continue
            # Never ask OCC for a UV derivative at a collapsed endpoint.
            # All Gauss points are strictly inside their reference patch.
            samples, _ = surface_gauss_geometry(ELEVATION[kind][1], xyz[rows])
            points, uv = _project(model, tag, samples.reshape(-1, 3))
            if model.isInside(2, tag, uv, True) != len(points):
                raise ValueError(f"Projected quadratic sample outside CAD trim on face {tag}")
            face = witnesses["faces"][f"{tag}:{kind}"]
            face["gauss_points"] = points.reshape(samples.shape).tolist()
            face["gauss_normals"] = model.getNormal(tag, uv).reshape(samples.shape).tolist()
    for dim, tag in sorted(by_owner, reverse=True):
        sdk.removeElements(dim, tag)
    for dim, tag, kind, ids, rows in blocks:
        sdk.addElementsByType(tag, ELEVATION[kind][0], ids, rows.ravel())
    return {"steps": steps, "edges": len(mid), "redistributed": redistributed,
            "factors": {int(i+first): float(alpha[i]) for i in np.flatnonzero(damped)},
            "damped_projections": projected,
            "targets": {int(i+first): target[i].tolist() for i in range(len(mid)) if owners[first+i][0] < 3}}
