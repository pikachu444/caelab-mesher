"""Local, face-interior CAD sampling for a fresh Tet4 mesh missing CAD volume."""
from __future__ import annotations

import numpy as np

from ..reconstruction.linear_skin_guard import changed_skin_nonadjacent_clearance
from ..reconstruction.tet_topology_repair import _complex, _FACES, _quality_and_volume
from .pyramid_free_mesh import _indexed_mesh, MIN_TET_SICN


def _parents(tets, skin, size):
    """Match outward triangles to their unique material parent and apex."""
    def key(triangles):
        return np.sort(triangles, axis=1) @ np.array([size*size, size, 1], dtype=np.int64)

    if int(size)**3 > np.iinfo(np.int64).max:
        raise ValueError("Node span too large for local face matching")
    keys = key(tets[:, _FACES].reshape(-1, 3))
    order = keys.argsort()
    sorted_keys = keys[order]
    wanted = key(skin)
    first = np.searchsorted(sorted_keys, wanted)
    if np.any(np.searchsorted(sorted_keys, wanted, "right") != first+1):
        raise ValueError("Missing or non-unique parent for a CAD triangle")
    row = order[first]
    parents = row//4
    return parents, tets[parents, row%4]


def _split(triangles, apex, added):
    """A face star subdivides a Tet into three. Its other faces are unchanged."""
    facets = np.stack([np.column_stack([triangles[:, i], triangles[:, (i+1)%3], added])
                       for i in range(3)], axis=1)
    return facets, np.concatenate([np.broadcast_to(apex[:, None, None], facets.shape[:2]+(1,)), facets], axis=2)


def _trial(model, tag, uv, xyz, tri, apex, old_volume, maximum):
    # Use the actual parameter domain on this face; projection onto an
    # untrimmed or nearby parallel sheet is never used.
    points = model.getValue(2, tag, uv.ravel()).reshape(-1, 3)
    nodes, local = np.unique(np.column_stack([tri, apex]), return_inverse=True)
    local = local.reshape(-1, 4)
    extended = np.vstack([xyz[nodes], points])
    added = len(nodes)+np.arange(len(points))
    skin, tets = _split(local[:, :3], local[:, 3], added)
    p = extended[tets]
    det = np.linalg.det(p[:, :, 1:]-p[:, :, :1])
    keep = (det > 0.).all(axis=1)
    keep &= (np.linalg.norm(p[:, :, :-1]-p[:, :, -1:], axis=3) <= maximum).all(axis=(1, 2))
    if not keep.any():
        return None
    q, v = _quality_and_volume(extended, tets[keep].reshape(-1, 4))
    indices = np.flatnonzero(keep)
    good = (q >= [.025, MIN_TET_SICN]).reshape(-1, 3, 2).all(axis=(1, 2))
    delta = v.reshape(-1, 3).sum(axis=1) - old_volume[keep]
    normals = model.getNormal(tag, uv[indices].ravel()).reshape(-1, 3)
    faces = extended[skin[indices]]
    cross = np.cross(faces[:, :, 1]-faces[:, :, 0], faces[:, :, 2]-faces[:, :, 0])
    good &= ((cross*normals[:, None]).sum(axis=2) > 0.).all(axis=1)
    return indices[good], points[indices[good]], delta[good]


def _proposal(model, exact, maximum, state):
    solid, = model.getEntities(3)
    points, blocks = _indexed_mesh(model)
    ids = np.sort(model.mesh.getNodes()[0])
    tets = blocks[solid]
    quality, volume = _quality_and_volume(points, tets)
    surfaces = [key for key in blocks if key[0] == 2]
    skin = np.vstack([blocks[key] for key in surfaces])
    _complex(tets, skin, require_connected=True)
    parents, apex = _parents(tets, skin, len(points))
    single = np.bincount(parents, minlength=len(tets))[parents] == 1
    # Leave the deficient boundary stars intact for the regularizer. Its
    # displacement must be compared against this complete refined reference.
    deficient = np.unique(tets[(quality < [.025, MIN_TET_SICN]).any(axis=1)])
    if len(deficient):
        single &= ~np.isin(tets[parents], deficient).any(axis=1)
    deficit = float(exact - volume.sum())
    state.update(initial_volume=float(volume.sum()), cad_volume=float(exact))
    offset, offsets, options = 0, {}, []
    uv = np.full((len(points), 2), np.nan)
    for key in surfaces:
        tag = key[1]
        offsets[key] = offset
        rows = np.arange(offset, offset+len(blocks[key]))
        offset += len(rows)
        if model.getType(*key) == "Plane":
            continue
        node_tags, _, params = model.mesh.getNodes(*key)
        if not len(node_tags) or len(params) != 2*len(node_tags):
            continue
        indices = np.searchsorted(ids, node_tags)
        uv[indices] = params.reshape(-1, 2)
        rows = rows[single[rows] & np.isfinite(uv[skin[rows]]).all(axis=(1, 2))]
        for start in range(0, len(rows), 8192):
            chunk = rows[start:start+8192]
            center = uv[skin[chunk]].mean(axis=1)
            trial = _trial(model, tag, center, points, skin[chunk], apex[chunk], volume[parents[chunk]], maximum)
            if trial is None:
                continue
            valid, new, delta = trial
            take = delta*deficit > 0.
            if take.any():
                options.append((chunk[valid[take]], new[take], center[valid[take]], delta[take],
                                np.full(int(take.sum()), tag)))
        uv[indices] = np.nan
    if not options:
        state.update(reason="No eligible interior CAD triangles")
        return None
    rows, new, params, delta, owners = (np.concatenate(group) for group in zip(*options, strict=True))
    order = np.argsort(-np.abs(delta), kind="stable")
    gain = np.cumsum(delta[order])
    # Aim to recover a quarter of the missing volume first. When larger
    # errors would still fail, use the closest prefix attainable on this skin.
    stop = min(len(order), np.searchsorted(np.abs(gain), abs(deficit)*.25)+1)
    if abs(deficit-gain[stop-1]) > .03*exact:
        stop = np.argmin(np.abs(deficit-gain))+1
    selected = order[:stop]
    after = volume.sum()+gain[len(selected)-1]
    state.update(candidates=len(rows), projected_volume=float(after))
    if abs(after/exact-1) > .03:
        state.update(reason="Projected volume still outside the CAD limit")
        return None
    rows, new, params, owners = (group[selected] for group in (rows, new, params, owners))
    added = len(points)+np.arange(len(new))
    final = np.vstack([points, new])
    faces, cells = _split(skin[rows], apex[rows], added)
    keep = np.ones(len(tets), bool)
    keep[parents[rows]] = False
    blocks[solid] = np.vstack([tets[keep], cells.reshape(-1, 4)])
    changes = {solid}
    for key in surfaces:
        mask = owners == key[1]
        if not mask.any():
            continue
        if model.isInside(*key, params[mask].ravel(), True) != mask.sum():
            state.update(reason="Proposed point outside original CAD trim")
            return None
        # Surface blocks appear in the same order as the original skin.
        local = rows[mask]-offsets[key]
        keep = np.ones(len(blocks[key]), bool)
        keep[local] = False
        blocks[key] = np.vstack([blocks[key][keep], faces[mask].reshape(-1, 3)])
        changes.add(key)
    outer = np.vstack([blocks[key] for key in surfaces])
    _complex(blocks[solid], outer, require_connected=True)
    clearance = changed_skin_nonadjacent_clearance(None, final, outer, changed_nodes=np.arange(len(final)) >= len(points))
    state["skin"] = clearance
    if not clearance["accepted"]:
        state.update(reason="Possible intersection of refined exterior faces")
        return None
    return ids, final, blocks, changes, params, owners


def refine_volume(model, exact, maximum, state):
    """Preserve original nodes and edge blocks. Publish only a complete checked seed."""
    proposal = _proposal(model, exact, maximum, state)
    if proposal is None:
        return False
    ids, points, blocks, changes, params, owners = proposal
    added = np.arange(1, len(params)+1, dtype=ids.dtype)+ids[-1]
    ids = np.concatenate([ids, added])
    mesh = model.mesh
    for key in sorted(changes, reverse=True):
        mesh.removeElements(*key)
    for tag in np.unique(owners):
        selected = owners == tag
        mesh.addNodes(2, int(tag), added[selected], points[-len(params):][selected].ravel(), params[selected].ravel())
    for d, tag in sorted(changes):
        mesh.addElementsByType(tag, 2 if d == 2 else 4, [], ids[blocks[d, tag]].ravel())
    readback, actual = _indexed_mesh(model)
    if (not np.array_equal(readback, points) or actual.keys() != blocks.keys()
            or any(not np.array_equal(actual[key], block) for key, block in blocks.items())):
        raise ValueError("Native mesh changed the proposed volume refinement")
    state.update(added_face_nodes=len(params), additional_tets=2*len(params),
                 original_nodes_unchanged=True, applied=True)
    return True
