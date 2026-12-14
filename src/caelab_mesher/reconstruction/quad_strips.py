"""Complete residual planar Tri3s by splitting disjoint strips of Quad4s.

An inserted point on an interior triangle edge can move outward into its
neighbor. Carry the split to an unseeded, unshared straight trim. A fixed
wire or any unsuccessful quality/geometry check keeps the old face.
"""
from collections import Counter

import numpy as np


def _key(a, b):
    return (a, b) if a < b else (b, a)


def _strips(triangles, quads, eligible):
    """Trace opposite edges. Never split through a hole, seam or junction."""
    owners = {}
    for row in (*triangles, *quads):
        for a, b in zip(row, np.roll(row, -1)):
            if (a, b) in owners:
                return None
            owners[a, b] = row
    proposals = []
    for tri in triangles:
        routes = []
        for a, b in zip(tri, np.roll(tri, -1)):
            path, visited = [_key(a, b)], set()
            while (b, a) in owners:
                row = owners[b, a]
                if len(row) != 4 or id(row) in visited:
                    break
                visited.add(id(row))
                i = list(row).index(b)
                a, b = row[(i+2) % 4], row[(i+3) % 4]
                path.append(_key(a, b))
            else:
                if len(path) >= 2 and path[-1] in eligible:
                    routes.append((path, visited))
        if not routes:
            return None
        proposals.append(routes)
    selected, occupied = [], set()
    for options in sorted(proposals, key=len):
        for path, visited in sorted(options, key=lambda r: len(r[0])):
            if not occupied.intersection(visited):
                selected.append(path)
                occupied.update(visited)
                break
        else:
            return None
    return selected


def _score(xy, quads):
    xyz = xy[quads]
    u = np.roll(xyz, -1, axis=1)-xyz
    v = np.roll(xyz, 1, axis=1)-xyz
    a = np.linalg.norm(u, axis=2)
    b = np.linalg.norm(v, axis=2)
    if np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("Degenerate strip")
    jac = (u[:, :, 0]*v[:, :, 1] - u[:, :, 1]*v[:, :, 0])/(a*b)
    return jac, np.log(a/b), u, v, a, b


def _smooth(xy, cells, movable, size):
    from scipy.optimize import minimize
    x = xy.copy()
    indices = np.flatnonzero(movable)
    active = cells[movable[cells].any(axis=1)]

    def objective(z):
        x[indices] = xy[indices] + size*z.reshape(-1, 2)
        try:
            jac, ratio, u, v, a, b = _score(x, active)
        except ValueError:
            return np.inf, np.zeros_like(z)
        # Target high scaled Jacobians while discouraging narrow daughters.
        deficit = np.minimum(jac-.83, 0.)
        excess = ratio-np.clip(ratio, -.58, .58)
        du = np.stack((v[:, :, 1], -v[:, :, 0]), axis=2)
        dv = np.stack((-u[:, :, 1], u[:, :, 0]), axis=2)
        du = du*(deficit/(a*b))[:, :, None] + u*((excess-deficit*jac)/a**2)[:, :, None]
        dv = dv*(deficit/(a*b))[:, :, None] - v*((excess+deficit*jac)/b**2)[:, :, None]
        grad = np.zeros_like(x)
        np.add.at(grad, active, np.roll(du, 1, axis=1)+np.roll(dv, -1, axis=1)-du-dv)
        loss = .5*((deficit**2+excess**2).sum()+.0005*(z@z))
        return loss, size*grad[indices].ravel()+.0005*z

    z = np.zeros(2*len(indices))
    opt = minimize(objective, z, jac=True, bounds=[(-.36, .36)]*len(z), method='L-BFGS-B',
                   options={'maxiter': 80})
    objective(opt.x)
    return x


def _split(points, tri, quad, fixed, eligible, size):
    paths = _strips(tri, quad, eligible)
    if not paths:
        return None
    mids, ends, extra = {}, {}, []
    locked = set(fixed)
    for path in paths:
        for a, b in path:
            mids[a, b] = len(points)+len(extra)
            extra.append((points[a]+points[b])*.5)
        ends[path[-1]] = mids[path[-1]]
        locked.add(mids[path[-1]])
    cells = []
    for row in (*tri, *quad):
        cuts = [i for i, (a, b) in enumerate(zip(row, np.roll(row, -1))) if _key(a, b) in mids]
        if len(row) == 4 and not cuts:
            cells.append(row)
        elif len(row) == 3 and len(cuts) == 1:
            a, b, c = np.roll(row, -cuts[0])
            cells.append([a, mids[_key(a, b)], b, c])
        elif len(row) == 4 and len(cuts) == 2 and cuts[1] == cuts[0]+2:
            a, b, c, d = np.roll(row, -cuts[0])
            i, j = mids[_key(a, b)], mids[_key(c, d)]
            cells.extend(([a, i, j, d], [i, b, c, j]))
        else:
            return None
    cells = np.asarray(cells, np.int64)
    xy = np.vstack((points, extra))
    movable = np.arange(len(xy)) >= len(points)
    for _ in range(3):
        movable[cells[movable[cells].any(axis=1)]] = True
    movable[list(locked)] = False
    result = _smooth(xy, cells, movable, size)
    old = _score(points, quad)[0].min()
    jac, ratio, *_ = _score(result, cells)
    if (not np.isfinite(result).all() or jac.min() < max(.1, old)
            or np.max(np.abs(ratio)) > np.log(2.25)):
        return None
    return result, cells, ends


def _on_segment(edge, a, b, tolerance):
    start, end = np.asarray(tuple(edge.start)), np.asarray(tuple(edge.end))
    length = np.linalg.norm(end-start)
    if length <= tolerance or abs(float(edge.mass)-length) > tolerance:
        return False
    lo, hi = edge.parameter_interval
    for target in (a, b, (a+b)/2):
        t = (target-start) @ (end-start)/length**2
        if t < -1.e-10 or t > 1+1.e-10:
            return False
        actual = tuple(edge.Value(float(lo + (hi-lo)*np.clip(t, 0., 1.))))
        if np.linalg.norm(np.asarray(actual)-target) > tolerance:
            return False
    return True


def _lift(surface, initial, desired, normal, tolerance):
    """Restrict the planar construction to an affine CAD parameterization."""
    from .edge_partition import vector as _vector
    base, du, dv = map(_vector, surface.D1(*map(float, initial)))
    matrix = np.stack([du, dv], axis=1)
    if np.linalg.matrix_rank(matrix) != 2:
        return None
    parameters = initial + (desired-base) @ np.linalg.pinv(matrix).T
    for point, (u, v) in zip(desired, parameters):
        if np.linalg.norm(_vector(surface.Value(float(u), float(v)))-point) > tolerance:
            return None
        if abs(normal @ np.asarray(tuple(surface.Normal(float(u), float(v))))) < 1-1.e-10:
            return None
    return desired


def complete_planar_strips(arrays, topology, plan, anchors, diagnostics):
    """Keep all original boundary nodes, adding only unconstrained line midpoints."""
    if not len(arrays['triangles']) or len(arrays['tetrahedra']):
        return arrays
    complete = topology.complete
    incidence = Counter(topology.original_edges[e] for face in complete.faces for e in face.edges)
    protected = set(map(int, plan.effective_seeds))
    for face in np.unique(arrays['face_ids']):
        tri_mask = arrays['face_ids'] == face
        quad_mask = arrays['quad_face_ids'] == face
        if not quad_mask.any():
            continue
        used = np.unique(np.r_[arrays['triangles'][tri_mask].ravel(), arrays['quads'][quad_mask].ravel()])
        lookup = {n: i for i, n in enumerate(used)}
        points = arrays['points'][used]
        triangles = np.searchsorted(used, arrays['triangles'][tri_mask])
        quads = np.searchsorted(used, arrays['quads'][quad_mask])
        origin, b, c = points[triangles[0]]
        u = b-origin
        normal = np.cross(u, c-origin)
        if not np.linalg.norm(normal) > 0:
            continue
        normal /= np.linalg.norm(normal)
        size = plan.request['face_sizes'].get(str(face), plan.request['size'])
        tolerance = max(size * 1.e-10, np.max(np.abs(points))*1.e-13)
        if np.max(abs((points-origin) @ normal)) > tolerance:
            continue
        u /= np.linalg.norm(u)
        basis = np.stack((u, np.cross(normal, u)))
        flat = (points-origin) @ basis.T
        fixed, eligible = set(), {}
        edges, groups = arrays['boundary_edges'], arrays['boundary_edge_ids']
        for i, ((a, b), edge) in enumerate(zip(edges, groups)):
            if a in lookup:
                fixed.add(lookup[a])
            if b in lookup:
                fixed.add(lookup[b])
            if a not in lookup or b not in lookup or incidence[edge] != 1 or edge in protected:
                continue
            a, b = lookup[a], lookup[b]
            if _on_segment(complete.edges[int(edge)], points[a], points[b], tolerance):
                eligible[_key(a, b)] = i
        if not eligible:
            continue
        try:
            result = _split(flat, triangles, quads, fixed, eligible, size)
        except ValueError:
            continue
        if result is None:
            continue
        xy, cells, ends = result
        desired = origin + xy @ basis
        unchanged = np.flatnonzero(np.all(xy[:len(flat)] == flat, axis=1))
        desired[unchanged] = points[unchanged]
        if _lift(complete.faces[int(face)].surf, anchors[face], desired, normal, tolerance) is None:
            continue
        count = len(arrays['points'])
        mapped = np.r_[used, np.arange(count, count+len(xy)-len(used))]
        xyz = np.vstack((arrays['points'], desired[len(used):]))
        xyz[used] = desired[:len(used)]
        new_edges, new_groups = edges.tolist(), groups.tolist()
        for key, midpoint in ends.items():
            i = eligible[key]
            a, b = edges[i]
            new_edges[i] = [a, mapped[midpoint]]
            new_edges.append([mapped[midpoint], b])
            new_groups.append(groups[i])
        arrays = dict(arrays, points=xyz, triangles=arrays['triangles'][~tri_mask],
                      face_ids=arrays['face_ids'][~tri_mask],
                      quads=np.vstack((arrays['quads'][~quad_mask], mapped[cells])),
                      quad_face_ids=np.r_[arrays['quad_face_ids'][~quad_mask], np.full(len(cells), face)],
                      boundary_edges=np.asarray(new_edges, np.int64),
                      boundary_edge_ids=np.asarray(new_groups, np.int64))
        diagnostics[str(face)].update(triangles=0, quads=len(cells), strip_splits=len(ends))
    return arrays
