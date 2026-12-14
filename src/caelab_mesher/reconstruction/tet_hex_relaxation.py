"""Optimize shared interior THex edge/face nodes while keeping every CAD node fixed."""
from __future__ import annotations

from functools import lru_cache
import itertools

import numpy as np

from .meshing_process import check_cancelled
from .tet_hex import Hex8SubdivisionQuality, _SIGNS, _quality, _readonly
from .tet_hex_optimization import _gradients, jacobian_lower_bounds


@lru_cache(maxsize=1)
def _samples():
    return _gradients(itertools.chain(_SIGNS, itertools.product((-1/np.sqrt(3), 1/np.sqrt(3)), repeat=3)))


def _jacobians(xyz):
    return np.einsum('cni,knj->ckji', xyz-xyz[:, :1], _samples())


def _cofactors(jac):
    return np.cross(jac[:, :, [1, 2, 0]], jac[:, :, [2, 0, 1]])


def _directions(points, cells, poor, floor):
    gradient = np.zeros_like(points)
    priority = np.full(len(points), np.inf)
    scale = np.full(len(points), np.inf)
    for start in range(0, len(poor), 256):
        group = cells[poor[start:start+256]]
        xyz = points[group]
        jac = _jacobians(xyz)
        lengths = np.einsum('...i,...i->...', jac, jac)
        denominator = np.sqrt(lengths.prod(axis=2))
        cof = _cofactors(jac)
        determinant = np.einsum('ckd,ckd->ck', jac[:, :, 0], cof[:, :, 0])
        score = determinant/denominator
        low = np.maximum(floor-score, 0)
        # Differentiate every deficient corner/Gauss sample, assigning larger
        # weight to the worst samples. Includes all three edge directions at
        # the original vertex even when this vertex is on a fixed CAD patch.
        derivative = cof/denominator[:, :, None, None] - score[:, :, None, None]*jac/lengths[:, :, :, None]
        contribution = np.einsum('ck,ckji,knj->cni', low**2, derivative, _samples())
        np.add.at(gradient, group.ravel(), contribution.reshape(-1, 3))
        np.minimum.at(priority, group.ravel(), np.repeat(score.min(axis=1), 8))
        radius = np.max(np.linalg.norm(xyz-xyz.mean(axis=1)[:, None], axis=2), axis=1)
        np.minimum.at(scale, group.ravel(), np.repeat(radius, 8))
    return gradient, priority, scale


def _star_batch(points, cells, quality, selected, rings, displacement, floor, cancel):
    """Evaluate disjoint stars; the Jacobian updates have rank one per cell."""
    sizes = np.array([len(r) for r in rings])
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    ids = np.concatenate(rings)
    group = cells[ids]
    slots = (group == np.repeat(selected, sizes)[:, None]).argmax(axis=1)
    jac = _jacobians(points[group])
    g = _samples()[:, slots].transpose(1, 0, 2)
    delta = np.repeat(displacement, sizes, axis=0)
    cof = _cofactors(jac)
    determinant = np.einsum('ckd,ckd->ck', jac[:, :, 0], cof[:, :, 0])
    slope = np.einsum('ckj,ckjd,cd->ck', g, cof, delta)
    norm2 = np.einsum('...d,...d->...', jac, jac)
    dot = 2*g*np.einsum('ckjd,cd->ckj', jac, delta)
    second = g**2*np.einsum('cd,cd->c', delta, delta)[:, None, None]
    def stats(score):
        return (np.minimum.reduceat(score, offsets), np.add.reduceat((score < floor).astype(int), offsets),
                np.add.reduceat(np.maximum(floor-score, 0)**2, offsets))

    original = quality['minimum_scaled_jacobian'][ids]
    best_min, best_count, best_loss = stats(original)
    chosen = np.zeros(len(selected))
    for factor in (1., .5, .25, .125, .0625, .03125):
        with np.errstate(divide='ignore', invalid='ignore'):
            denom = np.sqrt((norm2+factor*(dot+factor*second)).prod(axis=2))
            scores = ((determinant+factor*slope)/denom).min(axis=1)
        minimum, count, loss = stats(scores)
        good = ((minimum >= best_min-1e-13) & (minimum > 0) & (count <= best_count) & (loss <= best_loss) &
                ((count < best_count) | (loss < best_loss-1e-15)))
        best_min[good], best_count[good], best_loss[good] = minimum[good], count[good], loss[good]
        chosen[good] = factor
    proposed = chosen > 0
    if not np.any(proposed):
        return
    # An endpoint can select different factors in different stars. Confirm
    # every incident Hex in the physical, rounded coordinates before commit.
    old = points[selected].copy()
    points[selected] += chosen[:, None]*displacement
    check = np.repeat(proposed, sizes)
    lower = np.full(len(ids), np.inf)
    for start in range(0, len(ids), 256):
        rows = np.flatnonzero(check[start:start+256])+start
        if len(rows):
            lower[rows] = jacobian_lower_bounds(points[cells[ids[rows]]])
    certified = proposed & (np.minimum.reduceat(lower, offsets) > 0)
    points[selected[~certified]] = old[~certified]
    if not np.any(certified):
        return
    check = np.repeat(certified, sizes)
    actual = _quality(points, cells[ids[check]], cancel)
    scores = original.copy()
    scores[check] = actual.minimum_scaled_jacobian
    before = stats(original)
    after = stats(scores)
    accepted = (certified & (after[0] >= before[0]) & (after[1] <= before[1]) & (after[2] <= before[2])
                & ((after[1] < before[1]) | (after[2] < before[2]-1e-15)))
    points[selected[~accepted]] = old[~accepted]
    keep = np.repeat(accepted, sizes)[check]
    for name, values in quality.items():
        values[ids[check][keep]] = getattr(actual, name)[keep]


def relax_shared_nodes(points, cells, quality, eligible, floor, cancel=None):
    """Seek a lower weak-child count using only eligible non-CAD interior nodes."""
    poor = np.flatnonzero(quality.minimum_scaled_jacobian < floor)
    if not len(poor) or not np.any(eligible[cells[poor]]):
        return points, quality, np.array([], dtype=np.int64)
    working = points.copy()
    values = {name: getattr(quality, name).copy() for name in Hex8SubdivisionQuality.__dataclass_fields__}
    # Only originally deficient stars remain eligible. A later attempt within
    # that set always uses current quality and coordinates from every neighbour.
    possible = np.zeros(len(points), bool)
    possible[np.unique(cells[poor])] = True
    possible &= eligible
    incidence = np.flatnonzero(possible[cells.ravel()])
    keys = cells.ravel()[incidence]
    incident = incidence[np.argsort(keys, kind='stable')]//8
    offsets = np.r_[0, np.cumsum(np.bincount(keys, minlength=len(points)))]
    for _ in range(8):
        check_cancelled(cancel)
        poor = np.flatnonzero(values['minimum_scaled_jacobian'] < floor)
        if not len(poor):
            break
        gradient, priority, radius = _directions(working, cells, poor, floor)
        magnitude = np.linalg.norm(gradient, axis=1)
        active = np.flatnonzero(possible & (magnitude > 0) & (priority < floor))
        if not len(active):
            break
        # Disjoint stars may move in the same transaction. Prioritize poorly
        # conditioned cells, then the strongest local descent direction.
        ordered = active[np.lexsort((-magnitude[active]*radius[active], priority[active]))]
        taken = np.zeros(len(cells), bool)
        selected, rings = [], []
        for node in ordered:
            ring = incident[offsets[node]:offsets[node+1]]
            if not np.any(taken[ring]):
                selected.append(node)
                rings.append(ring)
                taken[ring] = True
        selected = np.array(selected)
        before = working[selected].copy()
        direction = (.22*radius[selected]/magnitude[selected])[:, None]*gradient[selected]
        for start in range(0, len(selected), 64):
            check_cancelled(cancel)
            block = slice(start, start+64)
            _star_batch(working, cells, values, selected[block], rings[block], direction[block], floor, cancel)
        stayed = np.all(working[selected] == before, axis=1)
        # Give another direction/node on a stubborn star its turn next sweep.
        possible[selected[stayed]] = False
        if not np.any(~stayed) and not np.any(possible[cells[poor]]):
            break
    changed = np.flatnonzero(np.any(working != points, axis=1))
    return _readonly(working), Hex8SubdivisionQuality(**{k: _readonly(v) for k,v in values.items()}), changed
