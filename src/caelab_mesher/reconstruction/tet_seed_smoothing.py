"""Bounded single and coupled interior-vertex smoothing of a fixed Tet skin.

This is constrained numerical smoothing, not a topology-changing SPR method.
Every Tet incident to a movable vertex enters the constraints. CAD boundary
vertices remain fixed, connectivity is unchanged, and failure returns the best
accepted partial progress with its remaining defects explicitly counted.
"""
from itertools import combinations
import math
from time import monotonic

import numpy as np

from .tet_topology_repair import _complex, _connectivity, _quality_and_volume


_EDGES = tuple(combinations(range(4), 2))
_CORNER_EDGES = [[i for i, edge in enumerate(_EDGES) if corner in edge] for corner in range(4)]
_REFERENCE_INVERSE = np.linalg.inv([
    [1., .5, .5], [0., np.sqrt(3)/2, np.sqrt(3)/6], [0., 0., np.sqrt(2./3)]])


def tet_quality(points):
    """Signed corner SJ and regular-reference SICN, including invalid trials."""
    edges = points[:, 1:]-points[:, :1]
    jac = edges.transpose(0, 2, 1) @ _REFERENCE_INVERSE
    cof = np.cross(np.roll(jac, -1, axis=2), np.roll(jac, -2, axis=2), axis=1)
    lengths = np.stack([np.linalg.norm(points[:, i]-points[:, j], axis=1) for i, j in _EDGES], axis=1)
    products = lengths[:, _CORNER_EDGES].prod(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        sj = (np.linalg.det(edges)[:, None]/products).min(axis=1)
        sicn = 3*np.linalg.det(jac)/(np.linalg.norm(jac, axis=(1, 2))*np.linalg.norm(cof, axis=(1, 2)))
    return np.nan_to_num(np.column_stack((sj, sicn)), nan=-1., posinf=-1., neginf=-1.)


def tet_corner_quality(points):
    """Four signed corner SJ values followed by regular-reference SICN.

    Constrain each column independently during optimization. Taking the minimum
    of the four corner values inside one constraint creates a derivative jump
    when its active corner changes. The five inequalities have exactly the same
    feasible set on valid Tets; final acceptance still uses ``tet_quality`` and
    the unchanged whole-mesh geometry/quality gates. Invalid trial values remain
    infeasible at positive floors, including singular or nonfinite Tets.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 3 or points.shape[1:] != (4, 3):
        raise ValueError("Expected Nx4x3 tetrahedral coordinates")
    edges = points[:, 1:] - points[:, :1]
    jac = edges.transpose(0, 2, 1) @ _REFERENCE_INVERSE
    cof = np.cross(np.roll(jac, -1, axis=2), np.roll(jac, -2, axis=2), axis=1)
    lengths = np.stack([np.linalg.norm(points[:, i] - points[:, j], axis=1) for i, j in _EDGES], axis=1)
    products = lengths[:, _CORNER_EDGES].prod(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        corners = np.linalg.det(edges)[:, None] / products
        sicn = 3 * np.linalg.det(jac) / (np.linalg.norm(jac, axis=(1, 2)) * np.linalg.norm(cof, axis=(1, 2)))
    return np.nan_to_num(np.column_stack((corners, sicn)), nan=-1., posinf=-1., neginf=-1.)


def _star_position(points, movable, floors):
    """Original single-star optimizer, retained for existing adapter callers."""
    from scipy.optimize import minimize

    origin = points[movable][0]
    delta = points-origin
    radius = np.max(np.abs(delta))
    if not np.isfinite(radius) or radius == 0:
        return None
    local = delta/radius
    constraint_floors = np.asarray(floors)[..., [0, 0, 0, 0, 1]]
    weights = np.where(constraint_floors > 0, constraint_floors, 1.)

    def margins(position):
        local[movable] = position
        return ((tet_corner_quality(local)-constraint_floors)/weights).ravel()

    start = np.zeros(3)
    initial = margins(start).min()
    optimum = minimize(lambda z: -z[3], np.r_[start, initial], method="SLSQP",
                       bounds=[(-1., 1.)]*3+[(None, .05)],
                       constraints={"type": "ineq", "fun": lambda z: margins(z[:3])-z[3]},
                       options={"maxiter": 30, "ftol": 1e-8})
    position = origin+radius*optimum.x[:3]
    proposal = points.copy()
    proposal[movable] = position
    if np.isfinite(position).all() and np.all(tet_quality(proposal) > floors):
        return position
    return None


class _BudgetExpired(Exception):
    pass


def repair_seed_interior(points, tetrahedra, triangles, *, minimum_sj=.025, minimum_sicn=.08,
                         max_coupled_nodes=4, max_affected_tets=512, max_deficient_seeds=8,
                         time_budget_seconds=45.):
    """Return copied coordinates and JSON-safe observations; never change skin.

    At most 32 free nodes are tried per single-star pass (three passes). The
    default coupled seed count is eight; an explicit budget permits at most
    32. Each selected seed can grow to at most four movable vertices, chosen
    from active low-quality constraints. All their incident cells are included,
    including cells outside the original bad star. A candidate is accepted only
    when every affected cell exceeds both floors. Budgets bound the search;
    they are not a guarantee that a feasible placement will be found.
    """
    from scipy.optimize import minimize

    if any(not math.isfinite(v) or not 0 < v <= 1 for v in (minimum_sj, minimum_sicn)):
        raise ValueError("Quality floors must be finite and in (0,1]")
    for value, maximum in ((max_coupled_nodes, 4), (max_affected_tets, 512), (max_deficient_seeds, 32)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 1 <= value <= maximum:
            raise ValueError("Smoothing budgets must be positive integers within their bounded limits")
    if not math.isfinite(time_budget_seconds) or time_budget_seconds <= 0:
        raise ValueError("The smoothing time budget must be finite and positive")
    raw = np.asarray(points)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Expected finite real 3D coordinates")
    xyz = np.array(raw, dtype=float, copy=True)
    tets = _connectivity(tetrahedra, 4, len(xyz), "tetrahedral")
    skin = _connectivity(triangles, 3, len(xyz), "triangular skin")
    initial, before_volume = _quality_and_volume(xyz, tets)
    _complex(tets, skin)
    floors = np.array((minimum_sj, minimum_sicn))
    constraint_floors = floors[[0, 0, 0, 0, 1]]
    fixed = np.unique(skin)
    fixed_set = set(map(int, fixed))
    fixed_mask = np.zeros(len(xyz), dtype=bool)
    fixed_mask[fixed] = True
    started = monotonic()
    deadline = started+time_budget_seconds
    report = dict(method="bounded constrained single and coupled interior-star smoothing",
                  below_before=int(np.count_nonzero(np.any(initial < floors, axis=1))),
                  single_trials=0, coupled_trials=[], changes=[], time_budget_seconds=float(time_budget_seconds),
                  max_coupled_nodes=int(max_coupled_nodes), max_affected_tets=int(max_affected_tets),
                  max_deficient_seeds=int(max_deficient_seeds), budget_exhausted=False)

    def accept(nodes, positions, method):
        for node, position in zip(nodes, positions):
            report["changes"].append(dict(node=int(node), before=xyz[node].tolist(), after=position.tolist(), method=method))
        xyz[nodes] = positions

    for _ in range(3):
        quality, _ = _quality_and_volume(xyz, tets)
        bad = np.flatnonzero(np.any(quality < floors, axis=1))
        if not len(bad) or monotonic() >= deadline:
            break
        free = np.setdiff1d(np.unique(tets[bad]), fixed)
        severity = (quality[bad]/floors).min(1)
        ranking = {int(n): float(severity[np.any(tets[bad] == n, axis=1)].min()) for n in free}
        free = sorted(map(int, free), key=lambda n: (ranking[n], *xyz[n]))[:32]
        progress = False
        for node in free:
            if monotonic() >= deadline:
                break
            cells = tets[np.any(tets == node, axis=1)]
            if len(cells) > max_affected_tets or np.all(tet_quality(xyz[cells]) > floors):
                continue
            report["single_trials"] += 1
            proposed = _star_position(xyz[cells], cells == node, floors)
            if proposed is not None:
                accept([node], proposed.reshape(1, 3), "single")
                progress = True
        if not progress:
            break

    quality, _ = _quality_and_volume(xyz, tets)
    bad = np.flatnonzero(np.any(quality < floors, axis=1))
    # An immutable boundary-only cell cannot seed an interior optimization.
    # Exclude it before spending the bounded candidate count, so harder fixed
    # cells do not hide a repairable interior neighborhood farther in the list.
    bad = bad[np.any(~fixed_mask[tets[bad]], axis=1)]
    report['coupled_eligible_seed_count'] = len(bad)
    bad = bad[np.argsort((quality[bad]/floors).min(1), kind="stable")][:max_deficient_seeds]
    for bad_row in bad:
        if monotonic() >= deadline:
            break
        if np.all(tet_quality(xyz[tets[[bad_row]]]) > floors):
            continue
        initial_free = [int(n) for n in tets[bad_row] if int(n) not in fixed_set]
        if not initial_free:
            continue
        selected = initial_free[:max_coupled_nodes]
        previous = {}
        while len(selected) <= max_coupled_nodes and monotonic() < deadline:
            rows = np.flatnonzero(np.isin(tets, selected).any(axis=1))
            cells = tets[rows]
            if len(cells) > max_affected_tets:
                break
            origin = xyz[selected].mean(0)
            scale = float(np.max(np.abs(xyz[cells]-origin)))
            local = (xyz[cells]-origin)/scale
            masks = [cells == node for node in selected]
            positions = (xyz[selected]-origin)/scale

            def values(flat):
                if monotonic() >= deadline:
                    raise _BudgetExpired
                for mask, position in zip(masks, flat.reshape(-1, 3)):
                    local[mask] = position
                return tet_corner_quality(local)/constraint_floors

            starts = [positions.ravel()]
            if previous:
                starts.append(np.array([(previous.get(n, xyz[n])-origin)/scale for n in selected]).ravel())
            if len(initial_free) == 1:
                node = initial_free[0]
                tri = xyz[tets[bad_row][tets[bad_row] != node]]
                mapping = (tri[1:]-tri[:1]).T @ np.array(((1., -1/np.sqrt(3)), (0., 2/np.sqrt(3))))
                u, singular, _ = np.linalg.svd(mapping)
                normal = u[:, 2]
                if (xyz[node]-tri.mean(0))@normal < 0:
                    normal = -normal
                ideal = tri.mean(0)+normal*np.sqrt(2/3)*np.sqrt(singular.prod())
                alternate = positions.copy()
                alternate[selected.index(node)] = (ideal-origin)/scale
                starts.append(alternate.ravel())
            best = None
            for seed in starts:
                try:
                    score = float(values(seed).min())
                    optimum = minimize(lambda z: -z[-1], np.r_[seed, score], method="SLSQP",
                                       bounds=[(-1., 1.)]*len(seed)+[(None, 1.025)],
                                       constraints={"type": "ineq", "fun": lambda z: (values(z[:-1])-z[-1]).ravel()},
                                       options={"maxiter": 120, "ftol": 1e-10})
                    normalized = values(optimum.x[:-1]).copy()
                except _BudgetExpired:
                    report["budget_exhausted"] = True
                    break
                score = float(normalized.min())
                proposed = origin+scale*optimum.x[:-1].reshape(-1, 3)
                report["coupled_trials"].append(dict(nodes=list(selected), affected_tetrahedra=len(rows),
                                                      minimum_normalized_quality=score, iterations=int(optimum.nit),
                                                      solver_success=bool(optimum.success)))
                if np.isfinite(proposed).all() and (best is None or score > best[0]):
                    best = score, proposed, normalized
                if score > 1.:
                    break
            if best is None:
                break
            previous = dict(zip(selected, best[1]))
            if best[0] > 1.:
                # Verify the accepted physical coordinates independently of
                # the optimizer's normalized work array and success flag.
                candidate = xyz[cells].copy()
                for node, position in zip(selected, best[1]):
                    candidate[cells == node] = position
                if np.all(tet_quality(candidate) > floors):
                    accept(selected, best[1], "coupled")
                break
            active = best[2].min(1) <= best[0]+.025
            free = sorted({int(n) for n in cells[active].ravel() if int(n) not in fixed_set and int(n) not in selected},
                          key=lambda n: (np.linalg.norm(xyz[n]-xyz[initial_free[0]]), *xyz[n]))
            if not free or len(selected) == max_coupled_nodes:
                break
            selected.append(free[0])

    final, after_volume = _quality_and_volume(xyz, tets)
    if not np.array_equal(xyz[fixed], raw[fixed]):
        raise ValueError("Interior smoothing changed a fixed boundary node")
    if not np.isclose(before_volume.sum(), after_volume.sum(), rtol=1e-10, atol=0):
        raise ValueError("Interior smoothing changed the fixed-boundary volume")
    report.update(below_after=int(np.count_nonzero(np.any(final < floors, axis=1))),
                  minimum_sj_before=float(initial[:, 0].min()), minimum_sicn_before=float(initial[:, 1].min()),
                  minimum_sj_after=float(final[:, 0].min()), minimum_sicn_after=float(final[:, 1].min()),
                  changed_interior_nodes=len({c["node"] for c in report["changes"]}),
                  boundary_coordinates_unchanged=True, connectivity_unchanged=True,
                  positive_determinants=True, volume_before=float(before_volume.sum()), volume_after=float(after_volume.sum()),
                  seconds=monotonic()-started)
    report["budget_exhausted"] |= bool(monotonic() >= deadline and report["below_after"])
    return xyz, report
