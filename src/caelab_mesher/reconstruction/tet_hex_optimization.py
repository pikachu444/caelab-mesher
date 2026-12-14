"""Optimize interior Tet stars and nonuniform THex subdivision centers.

The first pass changes interior Tet controls while retaining the canonical
edge/face construction. The second pass moves an independent interior splitting
point only when its four children have positive Bernstein determinant bounds.
"""
from __future__ import annotations

from functools import lru_cache
import itertools

import numpy as np

from .meshing_process import check_cancelled
from .tet_hex import Hex8SubdivisionQuality, _FRAMES, _SIGNS, _quality, _readonly


_CENTROID = (.25, .25, .25, .25)


def _gradients(locations):
    gradients = []
    a, b, c = _SIGNS.T
    for r, s, t in locations:
        gradients.append(np.stack((a*(1+b*s)*(1+c*t), b*(1+a*r)*(1+c*t),
                                   c*(1+a*r)*(1+b*s)), axis=1) / 8)
    return np.asarray(gradients)


def _reference_nodes(weights):
    p = np.vstack((np.zeros(3), np.eye(3)))
    center = np.asarray(weights) @ p
    children = []
    for v, a, b, c in _FRAMES:
        children.append((p[v], (p[v]+p[a])/2, (p[v]+p[a]+p[b])/3, (p[v]+p[b])/2,
                         (p[v]+p[c])/2, (p[v]+p[a]+p[c])/3, center, (p[v]+p[b]+p[c])/3))
    return np.asarray(children)


@lru_cache(maxsize=64)
def _reference_derivatives(weights):
    # Under any affine Tet map F each child derivative is F times the
    # reference derivative. Normalize once for all the elements using this split.
    gauss = itertools.product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3)
    gradients = _gradients(itertools.chain(_SIGNS, gauss)).transpose(0, 2, 1)
    reference = gradients[None] @ _reference_nodes(weights)[:, None]
    rows = np.asarray(reference)
    directions = rows / np.linalg.norm(rows, axis=-1, keepdims=True)
    coefficients = np.linalg.det(directions)
    directions = directions.reshape(-1, 3)
    # Opposite directions have exactly the same transported norm. Coalesce
    # algebraically identical reference vectors despite roundoff in their construction.
    signs = np.sign(directions[np.arange(len(directions)), np.argmax(abs(directions), axis=1)])
    directions = directions * signs[:, None]
    _, unique, indices = np.unique(directions.round(14), axis=0, return_index=True, return_inverse=True)
    return directions[unique], indices.reshape(4, 16, 3), coefficients


def child_scores(tetrahedron_points, weights=_CENTROID):
    """Minimum scaled Jacobian per THex child over its eight corners and eight Gauss points."""
    xyz = np.asarray(tetrahedron_points)
    directions, indices, coefficients = _reference_derivatives(weights)
    frame = xyz[:, 1:] - xyz[:, :1]
    # Extreme physical units can overflow the product of squared edge lengths.
    # Uniformly scaling the affine map leaves every normalized score invariant.
    size = np.max(np.abs(frame), axis=(1, 2))
    extreme = (size > 1e45) | ((size > 0) & (size < 1e-45))
    frame[extreme] /= size[extreme, None, None]
    derivative = directions @ frame
    length2 = np.einsum('nki,nki->nk', derivative, derivative)
    a, b, c = indices.transpose(2, 0, 1)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        denominator = np.sqrt(length2[:, a]*length2[:, b]*length2[:, c])
        scores = np.linalg.det(frame)[:, None, None] * coefficients / denominator
    scores[~np.isfinite(scores)] = -np.inf
    return scores.min(axis=2)


def baseline_scores(points, tets, cancel=None):
    result = np.empty((len(tets), 4))
    for start in range(0, len(tets), 512):
        check_cancelled(cancel)
        end = min(start+512, len(tets))
        result[start:end] = child_scores(points[tets[start:end]])
    return result


def _trial_scores(star, slots, positions):
    coordinates = np.broadcast_to(star, (len(positions), *star.shape)).copy()
    coordinates[:, np.arange(len(star)), slots] = positions[:, None]
    return child_scores(coordinates.reshape(-1, 4, 3)).reshape(len(positions), len(star), 4)


def _move_vertex(points, tets, scores, vertex, incident, floor):
    elements = tets[incident]
    slots = (elements == vertex).argmax(axis=1)
    star = points[elements]
    origin = points[vertex]
    neighbours = np.unique(elements)
    edges = points[neighbours[neighbours != vertex]] - origin
    radius = float(np.median(np.linalg.norm(edges, axis=1))) * .35
    base = scores[incident]
    worst = float(base.min())
    if worst >= floor or radius <= 0:
        return False
    # Scale finite differences and line-search distances to the actual star.
    # Use both a worst-child direction and the aggregate deficit direction:
    # coincident worst values can make a single minimax derivative uninformative.
    h = radius * 1e-5
    probe = _trial_scores(star, slots, origin+np.vstack((np.eye(3), -np.eye(3))) * h)
    differences = probe[:3]-probe[3:]
    lowest = np.unravel_index(base.argmin(), base.shape)
    deficit = np.maximum(floor-base, 0)
    directions = np.stack((differences[:, lowest[0], lowest[1]],
                           np.einsum('dij,ij->d', differences, deficit), edges.mean(axis=0)))
    norms = np.linalg.norm(directions, axis=1)
    directions = directions[norms > 0] / norms[norms > 0, None]
    if not len(directions):
        return False
    factors = np.array([1., .5, .25, .125, .0625, .015625])
    trial = origin + (radius*factors[:, None, None]*directions[None]).reshape(-1, 3)
    values = _trial_scores(star, slots, trial)
    minimum = values.min(axis=(1, 2))
    below = (values < floor).sum(axis=(1, 2))
    losses = np.maximum(floor-values, 0)
    loss = np.einsum('nij,nij->n', losses, losses)
    first_loss = np.sum(deficit**2)
    # A move must preserve signed admissibility and all three local statistics.
    # Only count/deficit gains larger than roundoff justify replacing coordinates.
    eligible = ((minimum >= worst) & (below <= np.count_nonzero(deficit)) &
                (loss <= first_loss) & ((minimum > worst+1e-12) |
                (below < np.count_nonzero(deficit)) | (loss < first_loss-1e-14)))
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return False
    best = ids[np.lexsort((-minimum[ids], loss[ids], below[ids]))[0]]
    points[vertex] = trial[best]
    scores[incident] = values[best]
    return True


def improve_control_points(points, tets, tagged_triangles, floor, cancel=None):
    """Return optimized control coordinates and the original sampled child scores.

    Callers supply all exterior and tagged internal triangles, including every
    interface between different parts. Unused nodes also stay fixed. Stars are
    evaluated serially with their latest neighbours, keeping accepted moves
    deterministic and preventing conflicting simultaneous edits.
    """
    working = np.array(points, dtype=float, copy=True)
    before = baseline_scores(working, tets, cancel)
    if np.any(~np.isfinite(before)) or np.any(before <= 0):
        raise ValueError('Every source Tet4 must give positive finite THex children.')
    scores = before.copy()
    fixed = np.zeros(len(working), bool)
    fixed[np.asarray(tagged_triangles).ravel()] = True
    node_ids = tets.ravel()
    order = np.argsort(node_ids, kind='stable') // 4
    offsets = np.r_[0, np.cumsum(np.bincount(node_ids, minlength=len(working)))]
    for _ in range(4):
        check_cancelled(cancel)
        minima = scores.min(axis=1)
        bad = np.flatnonzero(minima < floor)
        if not len(bad):
            break
        incident_minimum = np.full(len(working), np.inf)
        np.minimum.at(incident_minimum, tets[bad].ravel(), np.repeat(minima[bad], 4))
        vertices = np.flatnonzero((incident_minimum < floor) & ~fixed)
        vertices = vertices[np.argsort(incident_minimum[vertices], kind='stable')]
        moved = False
        for vertex in vertices:
            check_cancelled(cancel)
            incident = order[offsets[vertex]:offsets[vertex+1]]
            moved |= _move_vertex(working, tets, scores, vertex, incident, floor)
        if not moved:
            break
    return working, before.ravel()


@lru_cache(maxsize=1)
def _bernstein_transform():
    # A trilinear Hex has a triquadratic determinant. Convert its samples
    # at the 3x3x3 tensor interpolation nodes into Bernstein coefficients.
    one_dim = np.array([[1., 0., 0.], [-.5, 2., -.5], [0., 0., 1.]])
    return np.kron(np.kron(one_dim, one_dim), one_dim), _gradients(itertools.product((-1, 0, 1), repeat=3))


def jacobian_lower_bounds(hexahedron_points):
    """Conservative whole-Hex lower bound on det(J) from its 27 Bernstein coefficients."""
    transform, gradients = _bernstein_transform()
    local = hexahedron_points-hexahedron_points[:, :1]
    jac = np.einsum('hni,knj->hkij', local, gradients)
    values = np.linalg.det(jac)
    # Margin proportional to both the interpolation transform and the physical
    # Jacobian column products, including roundoff in thin physical cells.
    norms = np.linalg.norm(jac, axis=2).prod(axis=2).max(axis=1)
    return (values @ transform.T).min(axis=1) - 256*np.finfo(float).eps*norms


@lru_cache(maxsize=1)
def _split_candidates():
    choices = []
    for count in (1, 2, 3):
        for indices in itertools.combinations(range(4), count):
            target = np.zeros(4)
            target[list(indices)] = 1/count
            for step in (.25, .5, .8):
                weights = tuple(np.asarray(_CENTROID) + step*(target-_CENTROID))
                if np.all(jacobian_lower_bounds(_reference_nodes(weights)) > 0):
                    choices.append(weights)
    return choices


def weighted_centers(parent, weights):
    return parent[:, 0]+np.einsum('nki,nk->ni', parent[:, 1:]-parent[:, :1], weights[:, 1:])


def child_volume_fractions(weights):
    # Only local node 6 moves. det(J) is affine in its displacement by the
    # matrix determinant lemma. Integrating on the reference child gives
    # d(V_child/V_Tet)/dw_own = -2/9 with barycentric weights summing to one.
    return .25 + (2/9)*(.25-weights)


def _statistics(scores, floor):
    deficit = np.maximum(floor-scores, 0)
    return scores.min(axis=1), (scores < floor).sum(axis=1), np.sum(deficit*deficit, axis=1)


def improve_cell_centers(controls, tets, result, floor, cancel=None):
    """Try positive nonuniform splits on weak Tet groups, even with four fixed corners.

    Each center occurs only in its parent's four children. Every outer and
    interface face therefore retains its coordinates and connectivity. Accept
    individual groups only after checking the actual stored Hex coordinates.
    """
    initial = result.quality.minimum_scaled_jacobian.reshape(-1, 4)
    parents = np.flatnonzero(initial.min(axis=1) < floor)
    weights = np.full((len(tets), 4), .25)
    if not len(parents):
        return result.points, result.quality, weights
    centers_start = len(result.points)-len(tets)
    points = result.points.copy()
    quality = {name: getattr(result.quality, name).copy() for name in Hex8SubdivisionQuality.__dataclass_fields__}
    for start in range(0, len(parents), 256):
        check_cancelled(cancel)
        ids = parents[start:start+256]
        xyz = controls[tets[ids]]
        base = child_scores(xyz)
        best_min, best_count, best_loss = _statistics(base, floor)
        for choice in _split_candidates():
            sampled = child_scores(xyz, choice)
            minimum, count, loss = _statistics(sampled, floor)
            # Permit only roundoff-level ties in the affine predictor. The
            # independent physical check below uses the exact stored values.
            keep = ((minimum >= best_min-2e-14) & (count <= best_count) & (loss <= best_loss) &
                    ((count < best_count) | (loss < best_loss-1e-15)))
            best_min[keep], best_count[keep], best_loss[keep] = minimum[keep], count[keep], loss[keep]
            weights[ids[keep]] = choice
        selected = ids[np.any(weights[ids] != .25, axis=1)]
        if not len(selected):
            continue
        cells = (4*selected[:, None]+np.arange(4)).ravel()
        points[centers_start+selected] = weighted_centers(controls[tets[selected]], weights[selected])
        nodes = points[result.hexahedra[cells]]
        certified = jacobian_lower_bounds(nodes).reshape(-1, 4).min(axis=1) > 0
        # Restore an uncertified center before the ordinary positive-Jacobian
        # evaluation so a single collapsed trial cannot discard another star.
        rejected = selected[~certified]
        points[centers_start+rejected] = result.points[centers_start+rejected]
        actual = _quality(points, result.hexahedra[cells], cancel)
        before = _statistics(initial[selected], floor)
        after = _statistics(actual.minimum_scaled_jacobian.reshape(-1, 4), floor)
        good = (certified & (after[0] >= before[0]) & (after[1] <= before[1]) &
                (after[2] <= before[2]) & ((after[1] < before[1]) | (after[2] < before[2]-1e-15)))
        rejected = selected[~good]
        weights[rejected] = .25
        points[centers_start+rejected] = result.points[centers_start+rejected]
        children = np.repeat(good, 4)
        for key, array in quality.items():
            array[cells[children]] = getattr(actual, key)[children]
    return _readonly(points), Hex8SubdivisionQuality(**{k: _readonly(v) for k, v in quality.items()}), weights
