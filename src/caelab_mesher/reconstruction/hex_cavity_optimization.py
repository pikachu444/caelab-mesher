"""Optimize a complete Hex8 cavity while retaining its exact oriented outer skin.

This kernel targets a caller-supplied Hex corner/Gauss SJ floor. It does not
change the separate 0.1 whole-Tet-to-Hex adoption policy. Failed candidates are
never adopted: callers receive the original coordinates unless every child
passes the requested floor, a whole-cell Bernstein determinant certificate,
and the fixed-boundary volume check.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from .meshing_process import check_cancelled
from .tet_hex import _quality
from .tet_hex_optimization import jacobian_lower_bounds
from .tet_hex_relaxation import _cofactors, _samples, relax_shared_nodes

_FACES = np.array(((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                   (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)))


@dataclass(frozen=True)
class HexCavityRepair:
    points: np.ndarray
    moved_nodes: np.ndarray
    accepted: bool
    stats: dict


def _outer_nodes(cells):
    faces = cells[:, _FACES].reshape(-1, 4)
    rotated = np.take_along_axis(faces, (faces.argmin(1)[:, None] + np.arange(4)) % 4, axis=1)
    forward = rotated[:, 1] < rotated[:, -1]
    rotated[~forward, 1:] = rotated[~forward, :0:-1]
    _, first, inverse, counts = np.unique(rotated, axis=0, return_index=True,
                                         return_inverse=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError('Nonmanifold Hex cavity facet')
    winding = np.bincount(inverse, weights=np.where(forward, 1, -1))
    if np.any(winding[counts == 2] != 0):
        raise ValueError('Hex cavity internal facets must have opposite winding')
    exterior = faces[first[counts == 1]]
    if not len(exterior):
        raise ValueError('Expected an outer Hex cavity boundary')
    return np.unique(exterior), len(exterior)


def _sample_values_and_derivatives(xyz):
    """Per-cell, per-sample SJ and its derivatives with respect to all 8 nodes."""
    sample = _samples()
    jac = np.einsum('cni,knj->ckji', xyz - xyz[:, :1], sample)
    norm2 = np.einsum('...i,...i->...', jac, jac)
    safe = np.maximum(norm2, 1e-30)
    denominator = np.sqrt(safe.prod(axis=2))
    cofactors = _cofactors(jac)
    determinant = np.einsum('cki,cki->ck', jac[:, :, 0], cofactors[:, :, 0])
    values = determinant / denominator
    derivative = (cofactors / denominator[:, :, None, None]
                  - values[:, :, None, None] * jac / safe[:, :, :, None])
    nodal = np.einsum('ckji,knj->ckni', derivative, sample)
    return values, nodal


class _TimeLimit(Exception):
    pass


def optimize_hex_cavity(points, hexahedra, *, minimum_sj=.025,
                        additional_locked_nodes=(), max_iterations=100,
                        max_seconds=30., method='auto', cancel=None, progress=None):
    """Repair interior nodes of at most 8192 Hex8 cells, keeping every skin node.

    ``additional_locked_nodes`` can retain internal CAD interfaces or other
    constraints. All topological exterior nodes are always locked. Connectivity
    is not modified. The optional progress callback receives small JSON-safe
    dictionaries. Runtime cancellation is checked during objective evaluations;
    an outer worker should still enforce its native-process wall/memory limit.
    """
    from scipy.optimize import minimize

    started = time.monotonic()
    if not math.isfinite(minimum_sj) or not 0 < minimum_sj <= 1:
        raise ValueError('Expected a finite SJ floor in (0, 1]')
    if (type(max_iterations) is not int or not 1 <= max_iterations <= 1000
            or not math.isfinite(max_seconds) or not 0 < max_seconds <= 240):
        raise ValueError('Expected bounded iteration and wall-time limits')
    if method not in ('auto', 'sqp', 'lbfgs'):
        raise ValueError('Unknown Hex cavity optimizer')
    original = np.array(points, dtype=float, copy=True)
    raw = np.asarray(hexahedra)
    if (original.ndim != 2 or original.shape[1] != 3 or not np.isfinite(original).all()
            or raw.ndim != 2 or raw.shape[1] != 8 or raw.dtype.kind not in 'iu'
            or not 1 <= len(raw) <= 8192):
        raise ValueError('Expected finite points and a bounded linear Hex8 cavity')
    if raw.min() < 0 or raw.max() >= len(original):
        raise ValueError('Hex cavity references a missing point')
    cells = np.asarray(raw, dtype=np.int64)
    ordered = np.sort(cells, axis=1)
    if np.any(np.diff(ordered, axis=1) == 0) or len(np.unique(ordered, axis=0)) != len(cells):
        raise ValueError('Repeated node or duplicate Hex cavity cell')
    skin_nodes, exterior_faces = _outer_nodes(cells)
    locked = np.ones(len(original), bool)
    locked[np.unique(cells)] = False
    locked[skin_nodes] = True
    extra = np.asarray(additional_locked_nodes)
    if extra.size:
        if extra.ndim != 1 or extra.dtype.kind not in 'iu' or extra.min() < 0 or extra.max() >= len(original):
            raise ValueError('Invalid additional locked node IDs')
        locked[extra] = True
    eligible = ~locked
    initial = _quality(original, cells, cancel)
    stats = {'floor': float(minimum_sj), 'cells': len(cells), 'exterior_faces': exterior_faces,
             'locked_nodes': int(locked.sum()), 'interior_nodes': int(eligible.sum()),
             'initial_minimum_sj': float(initial.minimum_scaled_jacobian.min()),
             'initial_below_floor': int(np.count_nonzero(initial.minimum_scaled_jacobian < minimum_sj))}
    working, quality = original.copy(), initial

    def publish(stage, **values):
        stats.update(stage=stage, seconds=time.monotonic() - started, **values)
        if progress is not None:
            progress(dict(stats))

    publish('gradient')
    if stats['initial_below_floor'] and np.any(eligible):
        working, quality, moved = relax_shared_nodes(working, cells, quality, eligible,
                                                     minimum_sj * 1.04, cancel)
        working = working.copy()
        stats['gradient_moved_nodes'] = len(moved)
    best_minimum = float(quality.minimum_scaled_jacobian.min())
    best_points = working.copy()
    if best_minimum < minimum_sj and np.any(eligible):
        origin = working.mean(axis=0)
        scale = float(np.max(np.abs(working - origin)))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Degenerate Hex cavity coordinate scale')
        local = (working - origin) / scale
        variable = np.flatnonzero(eligible)
        slots = np.full(len(local), -1, dtype=np.int64)
        slots[variable] = np.arange(len(variable))
        x0 = local[variable].ravel().copy()
        dense_bytes = len(cells) * 16 * (len(x0) + 1) * 8
        algorithm = ('sqp' if len(variable) <= 96 and dense_bytes <= 128 * 1024**2 else 'lbfgs') if method == 'auto' else method
        if algorithm == 'sqp' and dense_bytes > 128 * 1024**2:
            raise ValueError('SQP cavity exceeds the bounded Jacobian budget; use lbfgs')
        cache = {}
        iteration = [0]

        def evaluate(x):
            nonlocal best_minimum, best_points
            check_cancelled(cancel)
            if time.monotonic() - started >= max_seconds:
                raise _TimeLimit
            if 'x' not in cache or not np.array_equal(x, cache['x']):
                local[variable] = x.reshape(-1, 3)
                values, nodal = _sample_values_and_derivatives(local[cells])
                cache.update(x=x.copy(), values=values / minimum_sj, nodal=nodal / minimum_sj)
                minimum = float(values.min())
                if minimum > best_minimum:
                    best_minimum = minimum
                    best_points = local * scale + origin
                    best_points[locked] = original[locked]
            return cache['values'], cache['nodal']

        def dense_jacobian(x):
            _, nodal = evaluate(x)
            count = len(nodal[0])
            jacobian = np.zeros((len(cells) * count, len(x0) + 1))
            jacobian[:, -1] = -1
            for corner in range(8):
                selected = np.flatnonzero(slots[cells[:, corner]] >= 0)
                rows = (selected[:, None] * count + np.arange(count))[..., None]
                columns = (3 * slots[cells[selected, corner], None] + np.arange(3))[:, None, :]
                jacobian[rows, columns] = nodal[selected, :, corner]
            return jacobian

        def deficit(x):
            values, nodal = evaluate(x)
            low = np.maximum(1.04 - values, 0)
            contribution = np.einsum('ck,ckni->cni', -2 * low, nodal)
            gradient = np.zeros_like(local)
            np.add.at(gradient, cells.ravel(), contribution.reshape(-1, 3))
            return float(np.sum(low * low)), gradient[variable].ravel()

        def callback(x):
            iteration[0] += 1
            if iteration[0] % 10 == 0:
                publish(algorithm, iteration=iteration[0], best_sampled_minimum_sj=best_minimum)

        publish(algorithm)
        try:
            bounds = list(zip(x0 - .3, x0 + .3))
            if algorithm == 'lbfgs':
                result = minimize(deficit, x0, jac=True, method='L-BFGS-B', bounds=bounds,
                                  callback=callback, options={'maxiter': max_iterations,
                                  'ftol': 1e-15, 'gtol': 1e-10, 'maxls': 40, 'maxcor': 20})
                evaluate(result.x)
            else:
                q0, _ = evaluate(x0)
                objective_gradient = np.zeros(len(x0) + 1)
                objective_gradient[-1] = -1
                result = minimize(lambda z: -z[-1], np.r_[x0, min(float(q0.min()), 1)],
                                  jac=lambda z: objective_gradient, method='SLSQP',
                                  bounds=bounds + [(None, 1.04)], constraints={'type': 'ineq',
                                  'fun': lambda z: evaluate(z[:-1])[0].ravel() - z[-1],
                                  'jac': lambda z: dense_jacobian(z[:-1])},
                                  callback=lambda z: callback(z[:-1]),
                                  options={'maxiter': max_iterations, 'ftol': 1e-10})
                evaluate(result.x[:-1])
            stats.update(optimizer_converged=bool(result.success), optimizer_message=str(result.message),
                         iterations=int(result.nit))
        except _TimeLimit:
            stats.update(optimizer_converged=False, optimizer_message='cavity wall-time budget reached')
    best_points[locked] = original[locked]
    lower = jacobian_lower_bounds(best_points[cells])
    accepted = bool(np.all(lower > 0))
    candidate_quality = None
    if accepted:
        candidate_quality = _quality(best_points, cells, cancel)
        accepted = bool(np.all(candidate_quality.minimum_scaled_jacobian >= minimum_sj))
    relative_volume_error = None
    if candidate_quality is not None:
        relative_volume_error = abs(float(candidate_quality.volume.sum() / initial.volume.sum()) - 1)
        accepted = accepted and relative_volume_error <= 1e-10
    stats.update(candidate_minimum_sj=(float(candidate_quality.minimum_scaled_jacobian.min())
                 if candidate_quality is not None else best_minimum),
                 candidate_below_floor=(int(np.count_nonzero(candidate_quality.minimum_scaled_jacobian < minimum_sj))
                 if candidate_quality is not None else None),
                 bernstein_lower_min=float(lower.min()), relative_volume_error=relative_volume_error,
                 boundary_coordinates_unchanged=bool(np.array_equal(best_points[locked], original[locked])))
    accepted = accepted and stats['boundary_coordinates_unchanged']
    output = best_points if accepted else original
    moved = np.flatnonzero(np.any(output != original, axis=1))
    output.flags.writeable = False
    moved.flags.writeable = False
    publish('accepted' if accepted else 'not_repaired', accepted=accepted, moved_nodes=len(moved))
    return HexCavityRepair(output, moved, accepted, stats)


def fixed_corner_sj_bounds(points, cells, fixed):
    """Upper bound on minimum corner SJ for the specified immovable nodes.

    Two fixed unit edges constrain the scalar triple product by the norm
    of their cross product. Three give its exact magnitude. This does not
    bound a remesh that changes connectivity or moves the locked nodes.
    """
    from .tet_hex import _SIGNS

    bounds = np.ones(len(cells))
    for i, sign in enumerate(_SIGNS):
        adjacent = np.flatnonzero(np.count_nonzero(_SIGNS != sign, axis=1) == 1)
        edges = cells[:, adjacent]
        locked = fixed[edges]
        use = fixed[cells[:, i]] & (locked.sum(axis=1) >= 2)
        if not np.any(use):
            continue
        vectors = points[edges[use]] - points[cells[use, i], None]
        vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
        normal = np.cross(vectors, np.roll(vectors, -1, axis=1))
        pairs = locked[use] & np.roll(locked[use], -1, axis=1)
        pair_bound = np.where(pairs, np.linalg.norm(normal, axis=2), 1.).min(axis=1)
        triple = np.abs(np.einsum('ij,ij->i', normal[:, 0], vectors[:, 2]))
        bound = np.where(locked[use].all(axis=1), triple, pair_bound)
        bounds[use] = np.minimum(bounds[use], bound)
    return bounds


def _weighted_star(points, patch, slots, center, parent, weights, nominal, scores,
                   floor, deadline, cancel):
    """Move all eligible shared nodes and one split center inside its control Tet.

    Work in dimensionless displacements and three log weight ratios. This keeps
    every split weight positive without clipping a center to a face. The patch
    includes every incident Hex and all four siblings, even if a neighbour has
    a fixed corner that cannot reach the requested floor.
    """
    from scipy.optimize import minimize
    from .tet_hex_optimization import weighted_centers

    scale = np.linalg.norm(np.ptp(parent, axis=0))
    trial = points.copy()
    variables = np.append(slots, center)
    start = np.zeros((len(variables), 3))
    start[-1] = np.log(weights[1:] / weights[0])
    target = floor * np.where(scores < floor, 1.10, 1.03)
    rows, corners = np.nonzero(np.isin(patch, variables))
    indices = np.searchsorted(variables, patch[rows, corners])

    def update(x):
        check_cancelled(cancel)
        if time.monotonic() >= deadline:
            raise _TimeLimit
        step = x.reshape(-1, 3)
        trial[slots] = points[slots] + scale * step[:-1]
        ratios = np.exp(np.r_[0., step[-1]])
        split = ratios / ratios.sum()
        trial[center] = weighted_centers(parent[None], split[None])[0]
        return split

    def objective(x):
        split = update(x)
        values, derivatives = _sample_values_and_derivatives(trial[patch])
        low = np.maximum(target[:, None] - values, 0.)
        gradient = np.zeros_like(start)
        local = np.einsum('ij,ijk->ik', -2 * low[rows], derivatives[rows, :, corners])
        np.add.at(gradient, indices, local)
        gradient[:-1] *= scale
        gradient[-1] = split[1:] * ((parent[1:] - trial[center]) @ gradient[-1])
        return float(np.sum(low * low)), gradient.ravel()

    bounds = [(-.15, .15)] * (3 * len(slots)) + [(-3., 3.)] * 3
    result = minimize(objective, start.ravel(), method='L-BFGS-B', jac=True, bounds=bounds,
                      options={'maxiter': 60, 'ftol': 1e-12})
    poor = scores < floor
    before = np.linalg.norm(np.maximum(floor - scores, 0.))
    volume = _quality(points, patch, cancel).volume.sum()
    for fraction in (1., .8, .5, .25, .125, .0625):
        split = update(fraction * result.x + (1 - fraction) * start.ravel())
        # The archive also reconstructs the precursor before shared-node motion.
        nominal[:, 6] = trial[center]
        if not (np.all(jacobian_lower_bounds(nominal) > 0)
                and np.all(jacobian_lower_bounds(trial[patch]) > 0)):
            continue
        measured = _quality(trial, patch, cancel)
        after = measured.minimum_scaled_jacobian
        if (np.count_nonzero(after < floor) < np.count_nonzero(poor)
                and not np.any(after[~poor] < floor)
                and after.min() >= scores.min()
                and np.linalg.norm(np.maximum(floor - after, 0.)) <= before
                and math.isclose(measured.volume.sum(), volume, rel_tol=1e-10)):
            return trial, measured, split
    return None


def polish_thex_cavities(points, cells, quality, eligible, floor, cancel=None, *,
                         center_weights=None, nominal=None):
    """Jointly repair sibling Hex8 cells and every incident neighbour.

    THex stores the four children of each Tet consecutively. The caller
    authorizes only interior edge and face nodes, excluding tagged interfaces.
    If the caller also supplies the nominal points and writable split weights,
    a second pass may change a center and updates its weights in place. No
    control point, CAD node or connectivity is changed.
    """
    from .tet_hex import Hex8SubdivisionQuality, _readonly

    check_cancelled(cancel)
    worst = quality.minimum_scaled_jacobian.reshape(-1, 4).min(axis=1)
    parents = np.flatnonzero(worst < floor)
    if not len(parents):
        return points, quality

    from importlib.util import find_spec
    if find_spec('scipy') is None:
        return points, quality  # Keep the NumPy-only conversion available.

    deadline = time.monotonic() + 10.
    ordered = parents[np.argsort(worst[parents], kind='stable')]
    fixed = ~eligible
    selected = []
    weighted = []
    if center_weights is not None:
        if nominal is None or center_weights.shape != (len(worst), 4):
            raise ValueError('Weighted THex repair needs nominal coordinates and one split per Tet')
        free_center = fixed.copy()
        free_center[-len(worst):] = False
    for start in range(0, len(ordered), 256):
        check_cancelled(cancel)
        batch = ordered[start:start+256]
        group = cells.reshape(-1, 4, 8)[batch].reshape(-1, 8)
        bound = fixed_corner_sj_bounds(points, group, fixed).reshape(-1, 4).min(axis=1)
        selected.extend(batch[bound >= floor - 1e-13])
        if center_weights is not None and len(weighted) < 64:
            possible = fixed_corner_sj_bounds(points, group, free_center).reshape(-1, 4)
            poor = quality.minimum_scaled_jacobian.reshape(-1, 4)[batch] < floor
            weighted.extend(batch[np.any(poor & (possible >= floor - 1e-13), axis=1)])
        if len(selected) >= 64 or time.monotonic() >= deadline:
            break
    selected = selected[:64]
    remaining = 64 - len(selected)
    weighted = sorted(weighted[:remaining])
    if not selected and not weighted:
        return points, quality
    parents = np.array(selected + weighted)
    siblings = cells.reshape(-1, 32)[parents]
    requested = np.unique(siblings[eligible[siblings]])
    if not len(requested) and not weighted:
        return points, quality

    # Store only incidences of requested nodes. Never truncate a star to
    # meet the cavity budget, even for very high valence interior edges.
    rings = {node: [] for node in requested}
    mask = np.zeros(len(points), bool)
    mask[requested] = True
    for start in range(0, len(cells), 8192):
        check_cancelled(cancel)
        if time.monotonic() >= deadline:
            return points, quality
        block = cells[start:start+8192]
        rows, slots = np.nonzero(mask[block])
        for node, row in zip(block[rows, slots], rows):
            if len(rings[node]) <= 512:
                rings[node].append(start + row)

    working, values = points, None
    for index, (parent, family) in enumerate(zip(parents, siblings)):
        check_cancelled(cancel)
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            break
        scores = values['minimum_scaled_jacobian'] if values else quality.minimum_scaled_jacobian
        if scores[4*parent:4*parent+4].min() >= floor:
            continue
        variables = np.unique(family[eligible[family]])
        joint = index >= len(selected)
        if not len(variables) and not joint:
            continue
        incident = [rings[v] for v in variables]
        if joint:
            incident.append(4*parent + np.arange(4))
        rows = np.unique(np.concatenate(incident))
        if len(rows) > 512:
            continue
        nodes, local = np.unique(cells[rows].ravel(), return_inverse=True)
        patch = local.reshape(-1, 8)
        try:
            if joint:
                children = family.reshape(4, 8)
                proposal = _weighted_star(
                    working[nodes], patch, np.searchsorted(nodes, variables),
                    np.searchsorted(nodes, children[0, 6]), working[children[:, 0]],
                    center_weights[parent], nominal[children], scores[rows],
                    floor, deadline, cancel)
                if proposal is None:
                    continue
                candidate, checked, center_weights[parent] = proposal
            else:
                locked = np.flatnonzero(~np.isin(nodes, variables))
                result = optimize_hex_cavity(working[nodes], patch, minimum_sj=floor,
                                             additional_locked_nodes=locked, method='lbfgs',
                                             max_seconds=seconds, cancel=cancel)
                if not result.accepted:
                    continue
                candidate = result.points
                checked = _quality(candidate, patch, cancel)
        except _TimeLimit:
            break
        except (ValueError, FloatingPointError):
            # An unusable local proposal must not discard the global first pass.
            continue
        if values is None:
            working = points.copy()
            values = {k: getattr(quality, k).copy() for k in Hex8SubdivisionQuality.__dataclass_fields__}
        working[nodes] = candidate
        for key, data in values.items():
            data[rows] = getattr(checked, key)
    if values is None:
        return points, quality
    return _readonly(working), Hex8SubdivisionQuality(**{k: _readonly(v) for k, v in values.items()})
