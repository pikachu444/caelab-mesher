"""Simultaneous smoothing of disjoint Tet4 stars with fixed topology."""

import math
from time import monotonic

import numpy as np

from .linear_skin_guard import changed_skin_nonadjacent_clearance
from .tet_joint_repair import _penalty
from .tet_seed_smoothing import tet_quality
from .tet_topology_repair import _quality_and_volume

_FLOORS = np.array([0.025, 0.08])
_TARGET = _FLOORS[[0, 0, 0, 0, 1]] * 1.04


def _independent_sets(tets, nodes, size, check):
    """Color just the active vertices. One Tet can contain at most one per batch."""
    active = np.zeros(size, bool)
    active[nodes] = True
    relevant = tets[active[tets].any(axis=1)]
    by_node = np.argsort(relevant.ravel(), kind="stable")
    counts = np.bincount(relevant.ravel(), minlength=size)
    offsets = np.r_[0, counts.cumsum()]
    chosen = np.zeros(size, bool)
    while len(nodes):
        check()
        blocked = np.zeros(size, bool)
        for i in nodes:
            if not blocked[i]:
                chosen[i] = True
                blocked[relevant[by_node[offsets[i] : offsets[i + 1]] // 4]] = True
        yield nodes[chosen[nodes]]
        nodes = nodes[~chosen[nodes]]


def _trial_gradient(local):
    """Use one independent four-node block per trial when the native kernel exists."""
    if len(local) >= 512:
        from .native.tet_penalty import assembled_penalty
        try:
            ids = np.arange(local.size // 3, dtype=np.int32).reshape(-1, 4)
            loss, grad = assembled_penalty(local.reshape(-1, 3), ids, _TARGET[0], _TARGET[-1])
            if np.isfinite(loss):
                return grad.reshape(local.shape)
        except (OSError, AttributeError, RuntimeError):
            # Older installations can have only the original native kernels.
            pass
    return _penalty(local, _TARGET)[1]


def _star_trials(local, slots, owner, origin, before, tangent, check):
    """Nominate positions in the tangent plane using per-star RMS gradients."""
    rows = np.arange(len(local))
    radius = np.linalg.norm(local - origin[owner, None, :], axis=2)
    radius[rows, slots] = np.inf
    scale = np.full(len(origin), np.inf)
    np.minimum.at(scale, owner, radius.min(1))
    weak = (before < _FLOORS).any(1)
    minimum = np.full((len(origin), 2), np.inf)
    np.minimum.at(minimum, owner, before)
    limit = np.minimum(minimum[owner], _FLOORS)
    best = origin.copy()
    losses = np.bincount(owner, weights=weak, minlength=len(origin))
    position = origin.copy()
    momentum = np.zeros_like(position)
    rms = np.zeros((len(position), 1))
    invalid = np.zeros(len(owner), bool)
    for j in range(18):
        check()
        with np.errstate(all="ignore"):
            g = _trial_gradient(local)
        weight = np.where(weak, 1.0, 8.0)
        weight[invalid] *= 10
        direction = g[rows, slots] * weight[:, None]
        grad = np.array(
            [np.bincount(owner, weights=c, minlength=len(origin)) for c in direction.T]
        ).T
        grad = np.einsum("ijk,ik->ij", tangent, grad)
        grad[~np.isfinite(grad).all(1)] = 0.0
        momentum = 0.55 * momentum + 0.45 * grad
        rms = 0.65 * rms + 0.35 * np.sum(grad**2, 1)[:, None]
        position -= (
            momentum
            / (np.sqrt(rms) + 1e-24)
            * scale[:, None]
            * (0.15 * (1 - j / 18) + 0.002)
        )
        local[rows, slots] = position[owner]
        new = tet_quality(local)
        low = (new < _FLOORS).any(1)
        invalid = (low & ~weak) | np.any(new < limit, 1)
        score = np.bincount(owner, weights=low, minlength=len(origin))
        score[owner[invalid]] = np.inf
        wins = score < losses
        best[wins] = position[wins]
        losses[wins] = score[wins]
        if j in (5, 11):
            position = best.copy()
            local[rows, slots] = position[owner]
            momentum.fill(0)
    return best


def _project(nodes, origin, proposed, charts, inverses):
    """Linearized steps only nominate parameters. Use actual CAD positions."""
    updates = {}
    for j, inverse in inverses.items():
        if np.array_equal(origin[j], proposed[j]):
            continue
        node = nodes[j]
        chart = charts[node]
        param = chart.parameters + (proposed[j] - origin[j]) @ inverse
        if (
            np.all(param >= chart.bounds[:, 0])
            and np.all(param <= chart.bounds[:, 1])
            and chart.inside(param)
        ):
            proposed[j] = chart.evaluate(param)[0]
            updates[node] = param
        else:
            proposed[j] = origin[j]
    return updates


def _choose_volume_subset(gain, delta, remaining):
    """Keep the sum of signed volume changes inside the previous CAD error."""
    keep = gain > 0
    # Only boundary changes can alter volume. Drop costly moves on the
    # offending side first. Both signs can be retained if they compensate.
    lo, hi = sorted((0.0, 2 * remaining))
    total = math.fsum(delta[keep])
    for sign in (1.0, -1.0):
        excess = total - hi if sign > 0 else lo - total
        if excess <= 0:
            continue
        ids = np.flatnonzero(keep & (delta * sign > 0))
        ids = ids[np.argsort(-sign * delta[ids] / gain[ids])]
        for j in ids:
            keep[j] = False
            total -= delta[j]
            if lo <= total <= hi:
                return keep
    if not lo <= total <= hi:
        keep[delta != 0] = False
    return keep


def batch_proposal(points, tets, skin, charts, cad_volume, *, deadline, validate_skin):
    """For a prevalidated seed. Recheck every affected cell after CAD projection."""

    def check():
        if monotonic() >= deadline:
            raise TimeoutError("Batch repair budget expired")

    q, volumes = _quality_and_volume(points, tets)
    initial = math.fsum(volumes)
    residual = cad_volume - initial
    accepted_sweeps = []
    bad = np.any(q < _FLOORS, axis=1)
    stats = dict(below_before=int(bad.sum()), batches=0, trials=0)
    fixed = np.zeros(len(points), bool)
    fixed[skin] = True
    allowed = ~fixed
    allowed[list(charts)] = True
    params = {}
    xyz = points.copy()
    interior = points.copy()
    eligible = np.unique(tets[bad])
    # Fit interior stars first. They also provide a safe independent fallback
    # if a final CAD or intersection test rejects the joint boundary changes.
    for boundary in (False, True):
        if boundary and not charts:
            continue
        candidates = eligible[allowed[eligible] & (fixed[eligible] == boundary)]
        for nodes in _independent_sets(tets, candidates, len(points), check):
            nodes = nodes[np.isin(nodes, tets[bad])]
            if not len(nodes):
                continue
            stats["batches"] += 1
            stats["trials"] += len(nodes)
            address = np.full(len(points), -1)
            address[nodes] = np.arange(len(nodes))
            rows, slots = np.where(address[tets] >= 0)
            owner = address[tets[rows, slots]]
            tangent = np.tile(np.eye(3), (len(nodes), 1, 1))
            inverses = {}
            if boundary:
                for j, i in enumerate(nodes):
                    chart = charts[i]
                    deriv = chart.evaluate(chart.parameters)[1]
                    inverse = np.linalg.pinv(deriv)
                    tangent[j] = inverse @ deriv
                    inverses[j] = inverse
            local = xyz[tets[rows]]
            origin = xyz[nodes]
            before = q[rows]
            proposed = _star_trials(local, slots, owner, origin, before, tangent, check)
            updates = _project(nodes, origin, proposed, charts, inverses)
            local[np.arange(len(rows)), slots] = proposed[owner]
            trial = tet_quality(local)
            low = np.any(trial < _FLOORS, axis=1)
            gain = np.bincount(
                owner, weights=bad[rows].astype(float) - low, minlength=len(nodes)
            )
            minimum = np.full((len(nodes), 2), np.inf)
            np.minimum.at(minimum, owner, before)
            invalid = (low & ~bad[rows]) | np.any(
                trial < np.minimum(minimum[owner], _FLOORS), 1
            )
            gain[owner[invalid]] = 0
            if boundary:
                changed = address[skin]
                active, corner = np.where(changed >= 0)
                which = changed[active, corner]
                surface = xyz[skin[active]]
                old_normal = np.cross(
                    surface[:, 1] - surface[:, 0], surface[:, 2] - surface[:, 0]
                )
                surface[np.arange(len(active)), corner] = proposed[which]
                normal = np.cross(
                    surface[:, 1] - surface[:, 0], surface[:, 2] - surface[:, 0]
                )
                gain[which[np.sum(old_normal * normal, axis=1) <= 0]] = 0
                # Each boundary triangle has one moving vertex at most.
                # Its swept signed volume is exactly a tetrahedron. This
                # avoids cancellation between nearly equal star volumes.
                swept = np.sum(old_normal * (proposed - origin)[which], axis=1) / 6
                delta = np.bincount(which, weights=swept, minlength=len(nodes))
                keep = _choose_volume_subset(
                    gain, delta, math.fsum([residual, *accepted_sweeps])
                )
            else:
                keep = gain > 0
            if not keep.any():
                continue
            accepted = nodes[keep]
            xyz[accepted] = proposed[keep]
            if boundary:
                # Update the residual using the same signed surface integral
                # as the selection step. Internal faces cancel exactly. In
                # particular, a planar tangential move sweeps zero volume.
                accepted_sweeps.extend(-swept[keep[which]])
                params.update({i: updates[i] for i in accepted})
            changed = rows[keep[owner]]
            q[changed], volumes[changed] = _quality_and_volume(xyz, tets[changed])
            bad[changed] = np.any(q[changed] < _FLOORS, axis=1)
        if not boundary:
            interior = xyz.copy()
    if params:
        check()
        error = math.fsum([residual, *accepted_sweeps])
        ok = abs(error) <= abs(residual) and validate_skin(xyz, params)
        if ok:
            stats["skin"] = changed_skin_nonadjacent_clearance(
                points, xyz, skin, check_budget=check
            )
            ok = stats["skin"]["accepted"]
        if not ok:
            xyz, params = interior, {}
            stats["boundary_rejected"] = True
    final, volumes = _quality_and_volume(xyz, tets)
    stats.update(
        below_after=int(np.any(final < _FLOORS, axis=1).sum()),
        moved_nodes=int(np.any(points != xyz, axis=1).sum()),
        moved_boundary_nodes=len(params),
        volume_before=initial,
        volume_after=math.fsum(volumes),
    )
    return xyz, params, stats
