"""Simultaneous smoothing of disjoint Tet4 stars with fixed topology."""

import math
from time import monotonic

import numpy as np

from .linear_skin_guard import changed_skin_nonadjacent_clearance
from .linear_quality import tet_trial_quality
from .mesh_complex import TetComplex, _quality_and_volume
from .tet_joint_repair import CadChart, _trial
from .tet_optimizer import star_batches, star_improvement

_FLOORS = np.array([.025, .08])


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
        ids = ids[np.argsort(-sign * delta[ids] / gain[ids], kind="stable")]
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

    check()
    mesh = TetComplex(points, tets, boundary_faces=skin)
    tets, skin = mesh.tetrahedra, np.asarray(skin)
    if charts and (not callable(validate_skin) or not np.isfinite(cad_volume) or cad_volume <= 0
                   or any(n not in mesh.locked_vertices or not isinstance(c, CadChart)
                          for n, c in charts.items())):
        raise ValueError("Boundary motion requires skin charts, validation and positive CAD volume")
    q, volumes = _quality_and_volume(mesh.points, tets)
    initial = math.fsum(volumes)
    residual = cad_volume - initial
    accepted_sweeps = []
    stats = dict(below_before=int(np.any(q < _FLOORS, axis=1).sum()), batches=0, trials=0)
    params = {}
    # First retain a fixed-skin fallback. Each color then commits simultaneously.
    for boundary in (False, True):
        eligible = charts.keys() if boundary else mesh.vertex_stars.keys()-mesh.locked_vertices
        for batch in star_batches(mesh, q, _FLOORS, eligible):
            check()
            moves, updates, gains = {}, {}, []
            tried = False
            for cavity in batch:
                rows = list(cavity.cells)
                if not np.any(q[rows] < _FLOORS):
                    continue
                node, = cavity.stable_key
                cells = tets[rows]
                stats["trials"] += 1
                tried = True
                trials = _trial(mesh.points, cells, [node], charts, _FLOORS, check)
                if trials is None:
                    continue
                for positions, uv in trials:
                    local = mesh.points[cells]
                    local[cells == node] = positions[0]
                    gain = star_improvement(q[rows], tet_trial_quality(local), _FLOORS, independent=True)
                    if gain:
                        moves[node] = positions[0]
                        gains.append(gain)
                        updates.update(uv)
                        break
            stats["batches"] += int(tried)
            if not moves:
                continue
            if boundary:
                # At most one moving vertex per triangle. Its signed swept
                # volume is exactly the scalar triple product divided by six.
                nodes = np.asarray(list(moves))
                proposed = np.array(list(moves.values()))
                address = np.full(len(points), -1)
                address[nodes] = np.arange(len(nodes))
                active, corner = np.where(address[skin] >= 0)
                which = address[skin[active, corner]]
                surface = mesh.points[skin[active]]
                old = np.cross(surface[:, 1]-surface[:, 0], surface[:, 2]-surface[:, 0])
                surface[np.arange(len(active)), corner] = proposed[which]
                new = np.cross(surface[:, 1]-surface[:, 0], surface[:, 2]-surface[:, 0])
                gain = np.asarray(gains)
                gain[which[(old*new).sum(1) <= 0]] = 0
                swept = (old*(proposed-mesh.points[nodes])[which]).sum(1)/6
                delta = np.bincount(which, weights=swept, minlength=len(nodes))
                keep = _choose_volume_subset(gain, delta, math.fsum([residual, *accepted_sweeps]))
                if not keep.any():
                    continue
                accepted_sweeps.extend(-swept[keep[which]])
                moves = {n: moves[n] for n in nodes[keep]}
                params.update({n: updates[n] for n in moves})
            check()
            mesh.apply_transaction(moved_nodes=moves, _chart_nodes=updates)
            changed = mesh.star_rows(moves)
            q[changed], volumes[changed] = _quality_and_volume(mesh.points, tets[changed])
        if not boundary:
            interior = mesh.points
    xyz = mesh.points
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
    return xyz.copy(), params, stats
