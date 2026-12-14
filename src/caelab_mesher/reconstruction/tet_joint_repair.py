"""Coupled, CAD-constrained Tet4 improvement on a single oriented material.

Parameter maps are supplied by the CAD adapter. Without a map a skin node
is fixed. Each trial includes the complete stars of all variables. Partial
improvement is a restart point, never permission to publish a mesh.
"""
from dataclasses import dataclass
from math import fsum
from time import monotonic
from typing import Callable

import numpy as np

from .linear_skin_guard import changed_skin_nonadjacent_clearance
from .meshing_process import check_cancelled
from .tet_seed_smoothing import _REFERENCE_INVERSE, tet_corner_quality, tet_quality
from .tet_topology_repair import _complex, _connectivity, _quality_and_volume


@dataclass(frozen=True)
class CadChart:
    """Original parameters, permitted intervals and (XYZ, dXYZ/dparameter rows)."""
    parameters: np.ndarray
    bounds: np.ndarray
    evaluate: Callable
    inside: Callable


def deficient_components(cells, quality, floors):
    """Return deficient row groups, largest then worst first, with linear storage."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    severity = np.min(quality / floors, axis=1)
    bad = np.flatnonzero(severity < 1.)
    if not len(bad):
        return []
    # Connect each incidence to just the first owner, even at high valence.
    _, first, inverse = np.unique(cells[bad].ravel(), return_index=True, return_inverse=True)
    graph = coo_matrix((np.ones(4 * len(bad), bool),
                        (np.repeat(np.arange(len(bad)), 4), first[inverse] // 4)),
                       shape=(len(bad), len(bad)))
    _, labels = connected_components(graph, directed=False)
    order = np.lexsort((severity[bad], labels))
    groups = np.split(bad[order], np.flatnonzero(np.diff(labels[order])) + 1)
    return sorted(groups, key=lambda group: (-len(group), severity[group[0]]))


def _penalty(p, target):
    """Squared deficits and analytic derivative with respect to each Tet's XYZ."""
    q = tet_corner_quality(p)
    deficit = np.minimum(q / target - 1., 0.)
    loss = .5 * np.sum(deficit ** 2)
    active = np.any(deficit < 0., axis=1)
    gradient = np.zeros_like(p)
    if not active.any():
        return loss, gradient
    a = p[active]
    w = (deficit / target)[active]
    edges = a[:, 1:] - a[:, :1]
    cof = np.cross(np.roll(edges, -1, axis=1), np.roll(edges, -2, axis=1))
    # Each corner denominator contains exactly the three incident edge lengths.
    delta = a[:, :, None] - a[:, None, :]
    length2 = np.sum(delta ** 2, axis=3)
    length2[:, np.arange(4), np.arange(4)] = 1.
    denom = np.sqrt(length2.prod(axis=2))
    partial = cof * np.sum(w[:, :4] / denom, axis=1)[:, None, None]
    weights = w[:, :4] * q[active, :4]
    g = -np.einsum('nij,nijk->nik', (weights[:, :, None] + weights[:, None, :]) / length2, delta)

    # ||cof(J)||² = (tr(G)² - tr(G²))/2 for G = JᵀJ. Evaluate the
    # norm itself from cross products to avoid cancellation near rank loss.
    jac = edges.transpose(0, 2, 1) @ _REFERENCE_INVERSE
    adj = np.cross(np.roll(jac, -1, axis=2), np.roll(jac, -2, axis=2), axis=1)
    f2 = np.sum(jac ** 2, axis=(1, 2), keepdims=True)
    c2 = np.sum(adj ** 2, axis=(1, 2), keepdims=True)
    dlog = jac / f2 + (f2 * jac - jac @ (jac.transpose(0, 2, 1) @ jac)) / c2
    ds = 3. * adj / np.sqrt(f2 * c2) - q[active, 4, None, None] * dlog
    partial += w[:, 4, None, None] * (_REFERENCE_INVERSE @ ds.transpose(0, 2, 1))
    g[:, 1:] += partial
    g[:, 0] -= partial.sum(axis=1)
    gradient[active] = g
    return loss, gradient


def _volume_gradient(tetrahedra):
    """Signed volume and Cartesian derivatives of every tetrahedron."""
    edges = tetrahedra[:, 1:] - tetrahedra[:, :1]
    dual = np.cross(np.roll(edges, -1, axis=1), np.roll(edges, -2, axis=1)) / 6
    gradient = np.concatenate((-dual.sum(1, keepdims=True), dual), axis=1)
    volume = np.sum(edges[:, 0] * dual[:, 0], axis=1)
    return volume, gradient


def _trial(points, cells, nodes, charts, floors, check, volume_residual=None):
    from scipy.optimize import minimize

    local = points[cells].copy()
    rows, corners = np.nonzero(np.isin(cells, nodes))
    owners = np.searchsorted(nodes, cells[rows, corners])
    distances = np.linalg.norm(local[rows] - points[nodes[owners], None], axis=2)
    distances[np.arange(len(rows)), corners] = np.inf
    radii = np.full(len(nodes), np.inf)
    np.minimum.at(radii, owners, distances.min(axis=1))
    bounds, specs = [], []
    for node, radius in zip(nodes, radii):
        chart = charts.get(node)
        start = len(bounds)
        if chart is None:
            scale = np.full(3, radius)
            bounds.extend([(-.8, .8)] * 3)
        else:
            _, derivative = chart.evaluate(chart.parameters)
            speed = np.linalg.norm(derivative, axis=1)
            if not np.isfinite(speed).all() or np.any(speed <= 0):
                return None
            scale = radius / speed
            box = (chart.bounds - chart.parameters[:, None]) / scale[:, None]
            if not np.isfinite(box).all() or np.any(box[:, 0] > 0) or np.any(box[:, 1] < 0):
                return None
            bounds.extend(np.clip(box, -.8, .8))
        specs.append((node, chart, slice(start, len(bounds)), scale))

    def unpack(x):
        params, derivatives, positions = {}, [], []
        for node, chart, where, scale in specs:
            step = x[where] * scale
            if chart is None:
                position, derivative = points[node] + step, np.eye(3)
            else:
                params[node] = chart.parameters + step
                position, derivative = chart.evaluate(params[node])
                if not step.any():
                    position = points[node]
            positions.append(position)
            derivatives.append(derivative * scale[:, None])
        return np.asarray(positions), params, derivatives

    target = floors[[0, 0, 0, 0, 1]] * 1.08
    initial = tet_corner_quality(local)
    weakest = (initial / target).min(axis=1, keepdims=True)
    # Keep the full objective. In addition, a relative barrier prevents
    # nearly singular members from being sacrificed to improve their neighbors.
    weak = weakest[:, 0] < .1
    barrier = target * (1.1 * weakest[weak])

    def objective(x):
        check()
        positions, _, derivatives = unpack(x)
        local[rows, corners] = positions[owners]
        with np.errstate(all='ignore'):
            loss, gradient = _penalty(local, target)
            if weak.any():
                extra, derivative = _penalty(local[weak], barrier)
                loss += extra
                gradient[weak] += derivative
        total = np.zeros_like(positions)
        np.add.at(total, owners, gradient[rows, corners])
        grad = np.concatenate([d @ v for d, v in zip(derivatives, total)])
        if not np.isfinite(loss) or not np.isfinite(grad).all():
            return 1e30, np.zeros_like(x)
        return loss + 1e-6 * (x @ x), grad + 2e-6 * x

    result = minimize(objective, np.zeros(len(bounds)), jac=True, method='L-BFGS-B',
                      bounds=bounds, options={'maxiter': 100, 'ftol': 1e-13})
    def candidates():
        for fraction in (1., .75, .5, .25, .125):
            yield unpack(result.x * fraction)[:2]
        # When all ordinary line-search steps fail, project the best
        # unconstrained step toward the previous signed volume. The full
        # CAD audit and the original error limit still decide acceptance.
        if not volume_residual or not any(n in charts for n in nodes):
            return
        x = result.x.copy()
        box = np.asarray(bounds)
        initial, _ = _volume_gradient(points[cells])
        for _ in range(5):
            check()
            positions, params, derivatives = unpack(x)
            local[rows, corners] = positions[owners]
            volume, gradient = _volume_gradient(local)
            delta = fsum(volume - initial)
            if abs(volume_residual - delta) <= abs(volume_residual):
                return
            total = np.zeros_like(positions)
            np.add.at(total, owners, gradient[rows, corners])
            grad = np.concatenate([d @ v for d, v in zip(derivatives, total)])
            norm2 = grad @ grad
            if not np.isfinite(norm2) or norm2 <= 0 or not np.isfinite(delta):
                return
            # Aim just inside the admissible interval, without crossing
            # the CAD target even for small nonzero residuals.
            target = np.copysign(min(abs(delta) / 8, abs(volume_residual)), volume_residual)
            x = np.clip(x + (target - delta) / norm2 * grad, box[:, 0], box[:, 1])
            yield unpack(x)[:2]

    return candidates()


class _Expired(Exception):
    pass


def repair_joint_stars(points, tetrahedra, triangles, *, charts=None, validate_skin=None,
                       cad_volume=None, minimum_sj=.025, minimum_sicn=.08,
                       max_seconds=45., cancel=None):
    """Return copied points, changed CAD parameters and a diagnostic report.

    Only adapter-approved charts may move on the boundary. The caller checks
    CAD normals, trim and curve order through validate_skin(points, parameters).
    Input must be an intersection-free positive complex. Coordinates and
    connectivity of the input are never modified.
    """
    if not np.isfinite(max_seconds) or not 0 < max_seconds <= 180:
        raise ValueError('Expected a finite time budget in (0,180]')
    deadline = monotonic() + max_seconds

    def check():
        check_cancelled(cancel)
        if monotonic() >= deadline:
            raise _Expired()

    check_cancelled(cancel)
    floors = np.array([minimum_sj, minimum_sicn], float)
    if not np.all((floors >= [.025, .08]) & (floors <= 1.)):
        raise ValueError('Invalid or relaxed Tet quality floors')
    original = np.asarray(points, float)
    if original.ndim != 2 or original.shape[1] != 3 or not np.isfinite(original).all():
        raise ValueError('Expected finite Nx3 coordinates')
    xyz = original.copy()
    tets = _connectivity(tetrahedra, 4, len(xyz), 'tetrahedral')
    skin = _connectivity(triangles, 3, len(xyz), 'triangular skin')
    _complex(tets, skin)
    quality, volume = _quality_and_volume(xyz, tets)
    before = fsum(volume)
    current_volume = before
    charts = {} if charts is None else charts
    fixed = np.zeros(len(xyz), bool)
    fixed[skin] = True
    if charts:
        if validate_skin is None or cad_volume is None or not np.isfinite(cad_volume) or cad_volume <= 0:
            raise ValueError('Boundary motion requires a CAD validator and positive CAD volume')
        for node, chart in charts.items():
            if not 0 <= node < len(xyz) or not fixed[node] or not isinstance(chart, CadChart):
                raise ValueError('A CAD chart must belong to a unique skin node')
            fixed[node] = False
    groups = deficient_components(tets, quality, floors)
    stats = dict(components_before=list(map(len, groups)), below_before=sum(map(len, groups)),
                 minimum_before=quality.min(axis=0).tolist(), trials=0, updates=0, expired=False)
    order = np.argsort(tets.ravel(), kind='stable') // 4
    offsets = np.r_[0, np.cumsum(np.bincount(tets.ravel(), minlength=len(xyz)))]
    params = {}
    # Overlapping stars may affect the same cell, but variables are only
    # consumed once. A subsequent round builds fresh charts at the new nodes.
    try:
        for group in groups:
            check()
            for start in range(0, len(group), 12):
                check()
                seeds = group[start:start+12]
                nodes = np.unique(tets[seeds])
                nodes = nodes[~fixed[nodes]]
                if not len(nodes):
                    continue
                incident = np.unique(np.concatenate([order[offsets[n]:offsets[n+1]] for n in nodes]))
                if len(incident) > 2048:
                    continue
                cells = tets[incident]
                old = quality[incident]
                bad = np.any(old < floors, axis=1)
                if not bad.any():
                    continue
                stats['trials'] += 1
                trials = _trial(xyz, cells, nodes, charts, floors, check,
                                cad_volume - current_volume if charts else None)
                if trials is None:
                    continue
                for positions, uv in trials:
                    check()
                    if not np.isfinite(positions).all():
                        continue
                    proposal = xyz.copy()
                    proposal[nodes] = positions
                    q = tet_quality(proposal[cells])
                    low = np.any(q < floors, axis=1)
                    if (np.any(q <= 0) or np.any(low & ~bad) or low.sum() >= bad.sum()
                            or np.min(q / floors) < np.min(old / floors)):
                        continue
                    measured, volumes = _quality_and_volume(proposal, cells)
                    if np.any((measured < floors) & (q >= floors)):
                        continue
                    if uv:
                        if any(not charts[n].inside(value) for n, value in uv.items()):
                            continue
                        trial_volumes = volume.copy()
                        trial_volumes[incident] = volumes
                        new_volume = fsum(trial_volumes)
                        if abs(new_volume - cad_volume) > abs(before - cad_volume):
                            continue
                        if not validate_skin(proposal, {**params, **uv}):
                            continue
                        guard = changed_skin_nonadjacent_clearance(xyz, proposal, skin, check_budget=check)
                        if not guard['accepted']:
                            continue
                    if uv:
                        current_volume = new_volume
                    xyz = proposal
                    params.update(uv)
                    fixed[nodes] = True
                    quality[incident], volume[incident] = measured, volumes
                    stats['updates'] += 1
                    break
    except _Expired:
        stats['expired'] = True
    check_cancelled(cancel)
    final, volumes = _quality_and_volume(xyz, tets)
    after = fsum(volumes)
    if not charts and not np.isclose(after, before, rtol=1e-12, atol=0.):
        raise ValueError('Interior motion changed domain volume')
    if charts and abs(after - cad_volume) > abs(before - cad_volume):
        raise ValueError('CAD volume error increased')
    stats.update(below_after=int(np.any(final < floors, axis=1).sum()),
                 minimum_after=final.min(axis=0).tolist(), moved_nodes=int(np.any(xyz != original, axis=1).sum()),
                 moved_boundary_nodes=len(params), volume_before=before, volume_after=after)
    return xyz, params, stats
