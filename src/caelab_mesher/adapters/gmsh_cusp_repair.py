"""CAD ownership and transaction checks for graded Tet4 cusp proposals."""

from collections import Counter, defaultdict
from time import monotonic

import numpy as np

from .pyramid_free_mesh import _indexed_mesh
from ..reconstruction.linear_skin_guard import changed_skin_nonadjacent_clearance
from ..reconstruction.tet_cusp import fit_front, graded_front
from ..reconstruction.tet_topology_repair import _complex, _FACES, _quality_and_volume


class _UnsupportedLink(ValueError):
    """Changing front parameters cannot repair an incompatible link."""


def _path(rows, a, b, start, end):
    # Cutting the endpoint stars out of each surface must leave a single chain.
    links = [set(row) - {a, b} for row in rows if len(set(row) & {a, b}) == 1]
    path = [start]
    while links:
        (link,) = [e for e in links if path[-1] in e]
        links.remove(link)
        link.remove(path[-1])
        (nxt,) = link
        if nxt in path:
            raise ValueError("Closed surface link")
        path.append(nxt)
    if path[-1] != end:
        raise ValueError("Broken surface link")
    return path


def _wire(triangles):
    oriented = Counter(
        (i, j) for a, b, c in triangles for i, j in ((a, b), (b, c), (c, a))
    )
    return oriented - Counter({(j, i): n for (i, j), n in oriented.items()})


def _verify_chain(old, new, path):
    """The only permitted patch perimeter change is the outgoing split."""
    expected = _wire(old)
    if (path[0], path[-1]) not in expected:
        path = path[::-1]
    edge = path[0], path[-1]
    if expected.pop(edge, None) != 1:
        raise ValueError("Outgoing edge missing from patch wire")
    expected.update(zip(path, path[1:]))
    if expected != _wire(new):
        raise ValueError("Graded patch changed another directed boundary")


def _patch(model, points, blocks, solid, edge, check, **settings):
    ends = blocks[edge][0]
    lines = {
        i: [
            (key, j)
            for key, rs in blocks.items()
            if key[0] == 1 and key != edge
            for row in rs
            if i in row
            for j in row
            if j != i
        ]
        for i in ends
    }
    a, b = sorted(ends, key=lambda n: -len(lines[n]))
    if len(lines[a]) != 2 or len(lines[b]) != 1:
        raise _UnsupportedLink("The short CAD edge has no isolated two-curve tip")
    ((line, c),) = lines[b]
    if model.mesh.getNodes(*line)[0].size == 0:
        raise _UnsupportedLink("Expected two cusp curves and a sampled outgoing curve")

    def has(key, i, j):
        rows = blocks[key]
        return np.any((rows == i).any(1) & (rows == j).any(1))

    sides = [key for key in blocks if key[0] == 2 and has(key, a, b)]
    (left,) = [key for key in sides if has(key, a, c)]
    (right,) = [key for key in sides if key != left]
    u, v = sorted((j for _, j in lines[a]), key=lambda j: not has(left, a, j))
    if not has(left, a, u) or not has(right, a, v):
        raise _UnsupportedLink("Cusp curves do not bound the selected patches")
    tip_faces = [
        key
        for key in blocks
        if key[0] == 2
        and key not in sides
        and any(set(tri) == {a, u, v} for tri in blocks[key])
    ]
    if len(tip_faces) != 1:
        raise _UnsupportedLink("Missing protected cusp triangle")
    paths = [_path(blocks[key], a, b, j, c) for key, j in [(left, u), (right, v)]]
    mask = np.isin(blocks[solid], ends).any(1)
    removed = blocks[solid][mask]
    # Work in compact local indices. No full-size temporary optimizer arrays.
    vertices = np.unique(removed)

    def local(nodes):
        return np.searchsorted(vertices, nodes)

    original = len(vertices)
    xyz = list(points[vertices])
    owners = defaultdict(list)
    tags = {"left": left, "right": right, "curve": line, None: solid}

    def place(pos, owner):
        i = len(xyz)
        key = tags[owner]
        owners[key].append(i)
        if key[0] < 3:
            param = model.getParametrization(*key, pos)
            pos = model.getValue(*key, param)
        xyz.append(pos)
        return i

    cells, levels = graded_front(
        xyz,
        local(removed),
        local([a, b, c, u, v]),
        [local(p) for p in paths],
        place,
        **settings,
    )
    xyz = np.asarray(xyz)
    params = {}

    def project(trial):
        tangent = np.tile(np.eye(3), (len(trial) - original, 1, 1))
        for key in (line, left, right):
            nodes = np.array(owners[key])
            values = model.getParametrization(*key, trial[nodes].ravel())
            trial[nodes] = model.getValue(*key, values).reshape(-1, 3)
            params[key] = values
            if key == line:
                t = model.getDerivative(*key, values).reshape(-1, 3)
                t /= np.linalg.norm(t, axis=1)[:, None]
                tangent[nodes - original] = t[:, :, None] * t[:, None, :]
            else:
                n = model.getNormal(key[1], values).reshape(-1, 3)
                tangent[nodes - original] -= n[:, :, None] * n[:, None, :]
        return tangent

    new_ids = np.r_[vertices, np.arange(len(points), len(points) + len(xyz) - original)]
    mapping = {key: new_ids[ns] for key, ns in owners.items()}
    added = new_ids[cells]
    # Recover outward new skin directly from the volume. Old link facets and
    # the protected tip have no inserted vertices and stay in place.
    faces = added[:, _FACES].reshape(-1, 3)
    count = Counter(tuple(sorted(tri)) for tri in faces)
    patches = defaultdict(list)
    valid = {
        key: set(blocks[key].ravel()) | set(mapping[key]) | set(mapping[line])
        for key in sides
    }
    for tri in faces:
        if tri.max() >= len(points) and count[tuple(sorted(tri))] == 1:
            choices = [key for key in sides if set(tri) <= valid[key]]
            if len(choices) == 2:
                choices = [left if a in tri else right]
            (owner,) = choices
            patches[owner].append(tri)

    def normals(centers):
        out = []
        pos = 0
        for key in sides:
            n = len(patches[key])
            uv = model.getParametrization(*key, centers[pos : pos + n].ravel())
            out.append(model.getNormal(key[1], uv).reshape(-1, 3))
            pos += n
        return np.vstack(out)

    skin = np.vstack([patches[key] for key in sides])
    order = np.argsort(new_ids)
    local_skin = order[np.searchsorted(new_ids[order], skin)]
    iterations = fit_front(
        xyz, cells, local(a), original, project, check, local_skin, normals
    )
    for key, values in params.items():
        if model.isInside(*key, values, True) != len(owners[key]):
            raise ValueError("New node off original trim")

    result = np.vstack((points, xyz[original:]))
    mapping = {key: (new_ids[ns], params.get(key, [])) for key, ns in owners.items()}
    updated = blocks.copy()
    updated[solid] = np.vstack([blocks[solid][~mask], added])
    # Preserve the directed chain even when the intrinsic curve is reversed.
    on_line = np.isin(blocks[line], b).any(1)
    (segment,) = blocks[line][on_line]
    path = np.r_[b, mapping[line][0], c]
    dist = np.linalg.norm(result[path] - points[b], axis=1)
    if not np.all(np.diff(dist) > 0):
        raise ValueError("Reversed or repeated outgoing nodes")
    u = model.getParametrization(*line, result[path].ravel())
    if not (np.all(np.diff(u) > 0) or np.all(np.diff(u) < 0)):
        raise ValueError("Nonmonotone intrinsic curve parameters")
    if segment[0] != b:
        path = path[::-1]
    updated[line] = np.vstack(
        [blocks[line][~on_line], np.column_stack((path[:-1], path[1:]))]
    )
    from .gmsh_joint_repair import _normals_match

    if not _normals_match(
        model, result, {key[1]: np.asarray(patches[key]) for key in sides}
    ):
        raise ValueError("Reversed patch normal")
    for key in sides:
        keep = ~np.isin(blocks[key], ends).any(1)
        _verify_chain(blocks[key][~keep], patches[key], path)
        updated[key] = np.vstack([blocks[key][keep], patches[key]])
    return (
        result,
        updated,
        mapping,
        dict(
            levels=levels, iterations=iterations, removed=len(removed), added=len(added)
        ),
    )


def grade_cusps(model, *, deadline, current):
    """Propose only isolated failing CAD segments joining a tip and a seam."""

    def check():
        if monotonic() >= deadline:
            raise TimeoutError("Front optimization budget expired")

    points, blocks = _indexed_mesh(model)
    initial = len(points)
    (solid,) = model.getEntities(3)
    quality, _ = _quality_and_volume(points, blocks[solid])
    bad = blocks[solid][np.any(quality < [0.025, 0.08], axis=1)]
    vertices = set(
        int(i) for key, rs in blocks.items() if key[0] == 0 for i in rs.ravel()
    )
    lengths = {
        key: np.linalg.norm(points[rs[0, 0]] - points[rs[0, 1]])
        for key, rs in blocks.items()
        if key[0] == 1 and len(rs) == 1 and set(rs[0]) <= vertices
    }
    candidates = []
    # Index only deficient tetrahedra touching two CAD vertices.
    incident = defaultdict(list)
    for row in bad:
        ends = vertices.intersection(row)
        if len(ends) >= 2:
            for i in ends:
                incident[i].append(row)
    for key, length in lengths.items():
        check()
        a, b = blocks[key][0]
        rows = [row for row in incident.get(a, ()) if b in row]
        if (
            rows
            and 0
            < length
            < np.max(np.linalg.norm(points[rows] - points[a], axis=2)) / 64
        ):
            candidates.append(key)
    stats = dict(
        below_before=current["below"],
        below_after=current["below"],
        patches=[],
        candidates=len(candidates),
    )
    additions = []
    touched = set()
    for edge in sorted(candidates, key=lengths.get)[:12]:
        check()
        if touched.intersection(blocks[edge][0]):
            continue
        for settings in [
            {},
            dict(scale=0.65, growth=1.85),
            dict(angle=1.06, scale=0.87),
        ]:
            try:
                new, updated, mapping, patch = _patch(
                    model, points, blocks, solid, edge, check, **settings
                )
            except (ValueError, FloatingPointError) as exc:
                stats["last_rejection"] = str(exc)
                if isinstance(exc, _UnsupportedLink):
                    break
                continue
            touched.update(blocks[edge][0])
            stats["patches"].append(patch)
            additions.append(mapping)
            blocks, points = updated, new
            break
    if not additions:
        return stats
    skin = np.vstack([rs for key, rs in blocks.items() if key[0] == 2])
    _complex(blocks[solid], skin)
    q, volumes = _quality_and_volume(points, blocks[solid])
    stats["volume_error"] = float(abs(volumes.sum() / model.occ.getMass(*solid) - 1))
    if stats["volume_error"] > current["volume_error"]:
        stats["last_rejection"] = "Increased CAD volume error"
        return stats
    # Every new boundary triangle has at least one inserted vertex.
    clearance = changed_skin_nonadjacent_clearance(
        None,
        points,
        skin,
        check_budget=check,
        changed_nodes=np.arange(len(points)) >= initial,
    )
    stats["skin"] = clearance
    if not clearance["accepted"]:
        return stats
    below = int(np.sum(np.any(q < [0.025, 0.08], axis=1)))
    if below >= current["below"]:
        return stats
    mesh = model.mesh
    ids = np.sort(mesh.getNodes()[0])
    ids = np.concatenate(
        (ids, np.arange(1, len(points) - initial + 1, dtype=ids.dtype) + ids[-1])
    )
    changed = set().union(*additions)
    for key in sorted(changed, reverse=True):
        mesh.removeElements(*key)
    for mapping in additions:
        for key, (nodes, params) in mapping.items():
            mesh.addNodes(*key, ids[nodes], points[nodes].ravel(), params)
    for d, tag in sorted(changed):
        mesh.addElementsByType(
            tag, {1: 1, 2: 2, 3: 4}[d], [], ids[blocks[d, tag]].ravel()
        )
    stats["below_after"] = below
    return stats
