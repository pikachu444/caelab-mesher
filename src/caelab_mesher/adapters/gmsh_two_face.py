"""Recover a two-face solid from its existing CAD curves and trimmed surface.

A transverse triangular section has a node on each shared curve and one
inside the nonplanar face. The two endpoints collapse to the CAD vertices.
No CAD entities or boundary coordinates are edited.
"""
from itertools import permutations

import numpy as np

from ..reconstruction.tet_topology_repair import _complex, _FACES, _quality_and_volume
from .pyramid_free_mesh import MIN_TET_SICN, _vertex_order, _child_corner_scores


def eligible(model):
    """One planar base and one curved cap, bounded by the same two open curves."""
    if [len(model.getEntities(d)) for d in range(4)] != [2, 2, 2, 1]:
        return False
    if sum(model.getType(*face) == "Plane" for face in model.getEntities(2)) != 1:
        return False
    for dim in (1, 2, 3):
        expected = sorted(model.getEntities(dim - 1))
        for entity in model.getEntities(dim):
            if sorted(model.getBoundary([entity], combined=False, oriented=False)) != expected:
                return False
    return True


def _rails(model, vertices, cap, t):
    xyz, uv, reversed_edges = [], [], []
    for _, tag in model.getEntities(1):
        lo, hi = model.getParametrizationBounds(1, tag)
        tips = model.getValue(1, tag, [*lo, *hi]).reshape(-1, 3)
        reverse = np.linalg.norm(tips[0] - vertices[1]) < np.linalg.norm(tips[0] - vertices[0])
        if not np.allclose(tips[::-1] if reverse else tips, vertices, rtol=1e-12, atol=1e-9):
            raise ValueError("Curve endpoints differ from the original CAD vertices")
        p = lo + (hi-lo) * (1-t if reverse else t)
        xyz.append(model.getValue(1, tag, p).reshape(-1, 3))
        uv.append(model.reparametrizeOnSurface(1, tag, p, cap).reshape(-1, 2))
        reversed_edges.append(bool(reverse))
    return np.array(xyz), np.array(uv), reversed_edges


def _partition(xyz, sections):
    """Try the six prism diagonals independently across triangular interfaces."""
    # A section at either CAD vertex consists of that vertex alone.
    blocks = [[sections[0, 0], *sections[1]]]
    templates = []
    for a, b, c in permutations(range(3)):
        templates.append([[a, b, c, c+3], [a, b, c+3, b+3], [a, a+3, b+3, c+3]])
    adjacent = np.column_stack((sections[1:-2], sections[2:-1]))
    choices = adjacent[:, np.asarray(templates)]
    p = xyz[choices]
    det = np.linalg.det(p[..., 1:, :] - p[..., :1, :])
    valid = (det > 0).all(axis=2) | (det < 0).all(axis=2)
    if not valid.any(axis=1).all():
        return None
    tets = choices[valid].reshape(-1, 4).copy()
    neg = det[valid].ravel() < 0
    tets[neg] = tets[neg][:, [0, 2, 1, 3]]
    quality, _ = _quality_and_volume(xyz, tets)
    scores = np.zeros(valid.shape)
    scores[valid] = (quality / [.025, MIN_TET_SICN]).reshape(-1, 6).min(axis=1)
    if scores.max(axis=1).min() < 1.:
        return None
    blocks.extend(choices[np.arange(len(scores)), scores.argmax(axis=1)].reshape(-1, 4))
    blocks.append([*sections[-2], sections[-1, 0]])
    tets = np.asarray(blocks)
    p = xyz[tets]
    det = np.linalg.det(p[:, 1:] - p[:, :1])
    if not np.all(det):
        return None
    neg = det < 0
    tets[neg] = tets[neg][:, [0, 2, 1, 3]]
    return tets


def _skin(xyz, tets, ridge):
    """Verify the entire outer shell before assigning either CAD face."""
    from .surface_tet import _check_topology, _check_intersections, _fraction_point

    facets = tets[:, _FACES].reshape(-1, 3)
    _, idx, counts = np.unique(np.sort(facets, axis=1), axis=0, return_index=True, return_counts=True)
    skin = facets[idx[counts == 1]]
    _complex(tets, skin, require_connected=True)
    rows = skin.tolist()
    _check_topology(rows)
    coords = dict(enumerate(xyz.tolist()))
    exact = {i: _fraction_point(p) for i, p in coords.items()}
    _check_intersections(rows, coords, exact, range(len(skin)))
    curved = np.isin(skin, ridge).any(axis=1)
    return skin[~curved], skin[curved]


def _attach(model, xyz, sections, reverse, base, cap, tets, planar, curved):
    mesh = model.mesh
    mesh.clear()
    mesh.addNodes(3, model.getEntities(3)[0][1], np.arange(1, len(xyz)+1), xyz.ravel())
    for (_, tag), i in zip(model.getEntities(0), (0, len(xyz)-1), strict=True):
        mesh.addElementsByType(tag, 15, [], [i+1])
    for i, (_, tag) in enumerate(model.getEntities(1)):
        chain = sections[:, i]
        if reverse[i]:
            chain = chain[::-1]
        mesh.addElementsByType(tag, 1, [], (np.column_stack((chain[:-1], chain[1:]))+1).ravel())
    mesh.addElementsByType(base, 2, [], (planar+1).ravel())
    mesh.addElementsByType(cap, 2, [], (curved+1).ravel())
    mesh.addElementsByType(model.getEntities(3)[0][1], 4, [], (tets+1).ravel())
    mesh.reclassifyNodes()
    tags, coords, _ = mesh.getNodes()
    if (not np.array_equal(np.sort(tags), np.arange(1, len(xyz)+1))
            or not np.array_equal(coords.reshape(-1, 3)[np.argsort(tags)], xyz)):
        raise ValueError("Native classification changed original boundary samples")


def recover(model, maximum, state):
    """Search a bounded family of exact CAD samples. Leave all final audits enabled."""
    base, cap = sorted((tag for _, tag in model.getEntities(2)), key=lambda t: model.getType(2, t) != "Plane")
    volume = model.occ.getMass(*model.getEntities(3)[0])
    vertices = np.array([model.getValue(0, tag, []) for _, tag in model.getEntities(0)])
    normal = model.getNormal(base, [0., 0.])
    origin = model.getValue(2, base, [0., 0.])
    # In an imprecise trim a 3D edge can be far from its surface pcurve.
    # Keep both original 3D curves. Sample the curved face just INSIDE
    # the larger discrepancy, as well as along the middle of the patch.
    rail, uv, _ = _rails(model, vertices, cap, np.linspace(0., 1., 33))
    mismatch = np.linalg.norm(model.getValue(2, cap, uv.ravel()).reshape(rail.shape)-rail, axis=2).max(axis=1)
    if not (np.isfinite(mismatch).all() and np.isfinite(volume) and volume > 0.):
        raise ValueError("Invalid two-face CAD coordinates or volume")
    state.update(sampled_edge_pcurve_gap_mm=mismatch.tolist(), original_cad_volume=volume,
                 planar_face=base, curved_face=cap, tested=0)
    near = 1./1024.
    weights = (near, 1.-near) if mismatch[0] >= mismatch[1] else (1.-near, near)
    trials = []
    for count in range(4, 17):
        s = np.linspace(0., 1., count+1)
        for t in (s, (2*s + .5*(1.-np.cos(np.pi*s)))/3):
            rail, uv, reverse = _rails(model, vertices, cap, t[1:-1])
            if np.max(np.abs((rail-origin) @ normal)) > 1e-8:
                raise ValueError("Shared curves depart from the original plane")
            for weight in (*weights, .5):
                state["tested"] += 1
                params = (1-weight)*uv[0]+weight*uv[1]
                ridge = model.getValue(2, cap, params.ravel()).reshape(-1, 3)
                if not np.isfinite(ridge).all() or np.any((ridge-origin) @ normal >= 0.):
                    continue
                columns = np.stack((*rail, ridge), axis=1)
                xyz = np.vstack([vertices[0], columns.reshape(-1, 3), vertices[1]])
                sections = np.vstack([[0]*3, np.arange(1, len(xyz)-1).reshape(-1, 3), [len(xyz)-1]*3])
                tets = _partition(xyz, sections)
                if tets is None:
                    continue
                p = xyz[tets]
                if np.linalg.norm(p[:, :, None]-p[:, None], axis=-1).max() > maximum:
                    continue
                q, v = _quality_and_volume(xyz, tets)
                error = abs(float(v.sum())/volume-1.)
                if error > .03 or (q < [.025, MIN_TET_SICN]).any():
                    continue
                if model.isInside(2, cap, params.ravel(), True) != len(params):
                    continue
                trials.append((error, xyz, tets, sections, reverse, weight))
    for error, xyz, tets, sections, reverse, weight in sorted(trials, key=lambda trial: trial[0]):
        _, order = _vertex_order(xyz, tets, .025, repair_seconds=None)
        if _child_corner_scores(xyz, tets, np.argsort(order)).min() < .025:
            continue
        planar, curved = _skin(xyz, tets, sections[1:-1, 2])
        if len(planar) != 2*(len(sections)-2) or len(curved) != 2*len(planar):
            raise ValueError("Two-face sweep did not retain both complete skins")
        centers = xyz[planar].mean(axis=1)
        if model.isInside(2, base, centers.ravel()) != len(centers):
            continue
        _attach(model, xyz, sections, reverse, base, cap, tets, planar, curved)
        state.update(intervals=len(sections)-1, interior_uv_weight=weight, relative_volume_error=error,
                     original_cad_vertices_unchanged=True, boundary_displacement_mm=0.)
        return volume
    raise ValueError("No two-face section sweep met size, volume and quality requirements")
