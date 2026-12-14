"""Explicit, bounded boundary-node regularization for a positive Tet4 seed.

This changes the linear mesh boundary within a caller-selected distance. It is
not exact-original-geometry meshing. Original CAD vertices, all other boundary
nodes, connectivity, and CAD ownership are fixed. A supplied CAD query verifies
changed curve points and their adjacent trimmed faces before acceptance.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from time import monotonic
import numpy as np
from .meshing_process import check_cancelled
from .tet_seed_smoothing import tet_corner_quality, tet_quality
from .tet_topology_repair import _complex, _connectivity, _quality_and_volume


@dataclass(frozen=True)
class TetToleranceRepair:
    points: np.ndarray
    moved_nodes: np.ndarray
    moved_boundary_nodes: np.ndarray
    accepted: bool
    stats: dict


class _BudgetExpired(Exception):
    pass


def _indices(values, count, name):
    raw = np.asarray(values)
    if raw.size == 0:
        return np.empty(0, np.int64)
    if raw.ndim != 1 or raw.dtype.kind not in 'iu' or raw.min() < 0 or raw.max() >= count:
        raise ValueError(f'Invalid {name} node IDs')
    return np.unique(raw).astype(np.int64)


def _inside_reference_ball(positions, reference, radius):
    """Round an excess inward using the actual stored physical coordinates."""
    result = np.array(positions, dtype=float, copy=True)
    delta = result - reference
    length = np.linalg.norm(delta, axis=1)
    outside = length > radius
    if np.any(outside):
        # Adding a tiny displacement to a large coordinate can undo a one-ULP
        # shrink of the displacement itself. Leave a coordinate-scale margin
        # only for points that actually exceed the requested ball.
        magnitude = np.maximum(np.max(np.abs(reference[outside]), axis=1),
                               np.max(np.abs(result[outside]), axis=1))
        margin = 16 * np.finfo(float).eps * np.maximum(magnitude, radius)
        target = np.maximum(0., radius - margin)
        result[outside] = reference[outside] + delta[outside] * (target / length[outside])[:, None]
    return result


def repair_tet_boundary_tolerance(points, tetrahedra, triangles, *,
        protected_cad_vertices, allowed_boundary_nodes, reference_points,
        maximum_displacement=0., cad_distances=None, minimum_sj=.025,
        minimum_sicn=.08, max_interior_nodes=4, max_affected_tets=512,
        max_deficient_seeds=16, max_rounds=4, max_seconds=180., cancel=None, progress=None):
    """Return a fully passing proposal, or the unchanged input on failure.

    ``reference_points`` is the unregularized seed, so repeated calls cannot
    accumulate an unreported extra displacement. The optional CAD callback is
    mandatory for a positive tolerance: ``cad_distances(nodes, positions)``
    returns an (N,2) array containing distance to each original trimmed curve
    and the maximum distance to its adjacent original trimmed faces. The caller
    supplies verified CAD membership; indices are never inferred by proximity.
    Up to four rounds inspect at most sixteen eligible deficient seeds each.
    Every round uses one immutable reference and one shared deadline; a round
    with no decrease in the global deficient count ends the search. Partial
    proposals remain private until the complete final geometry passes.
    """
    started = monotonic()
    check_cancelled(cancel)
    if (not math.isfinite(maximum_displacement) or maximum_displacement < 0
            or not math.isfinite(max_seconds) or not 0 < max_seconds <= 230):
        raise ValueError('Expected finite nonnegative tolerance and bounded runtime')
    for value, limit in ((max_interior_nodes, 4), (max_affected_tets, 512),
                         (max_deficient_seeds, 16), (max_rounds, 4)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 1 <= value <= limit:
            raise ValueError('Expected positive bounded integer search limits')
    if any(not math.isfinite(v) or not 0 < v <= 1 for v in (minimum_sj, minimum_sicn)):
        raise ValueError('Expected quality floors in (0,1]')
    original = np.asarray(points, dtype=float).copy()
    reference = np.asarray(reference_points, dtype=float)
    if (original.ndim != 2 or original.shape[1] != 3 or reference.shape != original.shape
            or not np.isfinite(original).all() or not np.isfinite(reference).all()):
        raise ValueError('Expected finite points and matching original-reference points')
    tets = _connectivity(tetrahedra, 4, len(original), 'tetrahedral')
    skin = _connectivity(triangles, 3, len(original), 'triangular skin')
    protected = _indices(protected_cad_vertices, len(original), 'protected CAD vertex')
    permitted = _indices(allowed_boundary_nodes, len(original), 'permitted boundary')
    fixed = np.zeros(len(original), bool)
    fixed[skin.ravel()] = True
    if np.any(~fixed[protected]) or np.any(~fixed[permitted]) or np.intersect1d(protected, permitted).size:
        raise ValueError('CAD vertices and permitted movable boundary nodes must be disjoint skin nodes')
    unchanged = fixed.copy()
    unchanged[permitted] = False
    if not np.array_equal(original[unchanged], reference[unchanged]):
        raise ValueError('A protected CAD or other fixed boundary point already moved')
    initial_shift = np.linalg.norm(original[fixed] - reference[fixed], axis=1)
    if np.any(initial_shift > maximum_displacement):
        raise ValueError('Input boundary already exceeds the requested original-reference tolerance')
    if maximum_displacement > 0 and not callable(cad_distances):
        raise ValueError('Positive tolerance requires exact trimmed CAD distance queries')
    initial, before_volume = _quality_and_volume(original, tets)
    reference_volume = (before_volume if np.array_equal(original, reference)
                        else _quality_and_volume(reference, tets)[1])
    _complex(tets, skin)
    floors = np.array((minimum_sj, minimum_sicn))
    constraint_floors = floors[[0, 0, 0, 0, 1]]
    bad = np.flatnonzero(np.any(initial < floors, axis=1))
    bad = bad[np.argsort((initial[bad] / floors).min(axis=1))]
    xyz = original.copy()
    permitted_mask = np.zeros(len(xyz), bool)
    permitted_mask[permitted] = True
    stats = dict(method='bounded joint curve-node and interior-star regularization',
                 requested_tolerance=float(maximum_displacement), original_cad_vertices=len(protected),
                 below_before=len(bad), trials=[], changes=[], rounds=[],
                 maximum_rounds=int(max_rounds), seeds_per_round=int(max_deficient_seeds),
                 budget_exhausted=False,
                 cad_distance_verified=False)
    deadline = started + max_seconds

    def publish(stage):
        stats.update(stage=stage, seconds=monotonic() - started)
        if progress is not None:
            progress(dict(stats))

    def check_budget():
        check_cancelled(cancel)
        if monotonic() >= deadline:
            raise _BudgetExpired

    if maximum_displacement > 0 and len(bad):
        from scipy.optimize import minimize

        def repair_row(badrow):
            check_budget()
            if np.all(tet_quality(xyz[tets[[badrow]]]) >= floors):
                return
            boundary = [int(n) for n in tets[badrow] if permitted_mask[n]]
            interior = [int(n) for n in tets[badrow] if not fixed[n]]
            if not interior or not boundary:
                return
            initial_interior = interior.copy()
            previous = {}
            for _ in range(max_interior_nodes):
                check_budget()
                selected = interior + boundary
                rows = np.flatnonzero(np.isin(tets, selected).any(axis=1))
                if len(rows) > max_affected_tets:
                    break
                cells = tets[rows]
                origin = xyz[interior].mean(axis=0)
                scale = float(np.max(np.abs(xyz[cells] - origin)))
                local = (xyz[cells] - origin) / scale
                masks = [cells == n for n in selected]

                def unpack(flat):
                    z = flat.reshape(-1, 3)
                    positions = xyz[selected].copy()
                    positions[:len(interior)] = origin + scale * z[:len(interior)]
                    positions[len(interior):] = reference[boundary] + maximum_displacement * z[len(interior):]
                    return positions

                def values(flat):
                    check_budget()
                    for mask, point in zip(masks, unpack(flat)):
                        local[mask] = (point - origin) / scale
                    return tet_corner_quality(local) / constraint_floors

                x0 = np.vstack(((xyz[interior] - origin) / scale,
                                (xyz[boundary] - reference[boundary]) / maximum_displacement)).ravel()
                starts = [x0]
                if previous:
                    guess = x0.reshape(-1, 3).copy()
                    for i, node in enumerate(interior):
                        if node in previous:
                            guess[i] = (previous[node] - origin) / scale
                    starts.append(guess.ravel())
                tri = xyz[tets[badrow][fixed[tets[badrow]]]]
                if len(tri) == 3:
                    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                    normal /= np.linalg.norm(normal)
                    if normal @ (xyz[initial_interior[0]] - tri.mean(axis=0)) < 0:
                        normal = -normal
                    extent = np.max(np.linalg.norm(tri - tri.mean(axis=0), axis=1))
                    guess = x0.reshape(-1, 3).copy()
                    guess[interior.index(initial_interior[0])] = (tri.mean(axis=0) + .4 * extent * normal - origin) / scale
                    starts.append(guess.ravel())

                def displacement_margin(z):
                    return 1 - np.sum(z[:-1].reshape(-1, 3)[len(interior):]**2, axis=1)

                best = None
                for guess in starts:
                    score0 = float(values(guess).min())
                    result = minimize(lambda z: -z[-1], np.r_[guess, score0], method='SLSQP',
                        bounds=[(-1.5, 1.5)] * (3 * len(interior)) + [(-1, 1)] * (3 * len(boundary)) + [(None, 1.03)],
                        constraints=[{'type': 'ineq', 'fun': lambda z: (values(z[:-1]) - z[-1]).ravel()},
                                     {'type': 'ineq', 'fun': displacement_margin}],
                        options={'maxiter': 120, 'ftol': 1e-10})
                    positions = unpack(result.x[:-1])
                    positions[len(interior):] = _inside_reference_ball(
                        positions[len(interior):], reference[boundary], maximum_displacement)
                    trial = xyz[cells].copy()
                    for mask, point in zip(masks, positions):
                        trial[mask] = point
                    quality = tet_quality(trial) / floors
                    score = float(quality.min())
                    shift = float(np.linalg.norm(positions[len(interior):] - reference[boundary], axis=1).max())
                    stats['trials'].append(dict(round=round_index, seed=int(badrow), interior_nodes=interior.copy(),
                        boundary_nodes=boundary.copy(), affected_tets=len(rows), minimum_ratio=score,
                        boundary_shift=shift, iterations=int(result.nit), converged=bool(result.success)))
                    publish('optimizing')
                    if shift <= maximum_displacement and (best is None or score > best[0]):
                        best = score, positions, quality
                    if best is not None and best[0] >= 1:
                        break
                if best is None:
                    break
                previous = dict(zip(selected, best[1]))
                if best[0] >= 1:
                    xyz[selected] = best[1]
                    stats['changes'].append(dict(round=round_index, nodes=selected.copy(), positions=best[1].tolist()))
                    break
                active = best[2].min(axis=1) < best[0] + .04
                available = {int(n) for n in cells[active].ravel() if not fixed[n] and int(n) not in interior}
                if not available or len(interior) >= max_interior_nodes:
                    break
                interior.append(min(available, key=lambda n: np.linalg.norm(xyz[n] - xyz[initial_interior[0]])))

        try:
            current_bad = bad
            for round_index in range(max_rounds):
                check_budget()
                before_count = len(current_bad)
                eligible = (np.any(~fixed[tets[current_bad]], axis=1)
                            & np.any(permitted_mask[tets[current_bad]], axis=1))
                selected = current_bad[eligible][:max_deficient_seeds]
                changes_before = len(stats['changes'])
                for badrow in selected:
                    repair_row(int(badrow))
                round_quality, _ = _quality_and_volume(xyz, tets)
                current_bad = np.flatnonzero(np.any(round_quality < floors, axis=1))
                current_bad = current_bad[np.argsort((round_quality[current_bad] / floors).min(axis=1))]
                stats['rounds'].append(dict(round=round_index, below_before=before_count,
                    below_after=len(current_bad), eligible_seeds=int(np.count_nonzero(eligible)),
                    inspected_seeds=len(selected), accepted_local_changes=len(stats['changes'])-changes_before))
                publish('round_completed')
                if not len(current_bad) or len(current_bad) >= before_count:
                    break
        except _BudgetExpired:
            stats['budget_exhausted'] = True
    quality, after_volume = _quality_and_volume(xyz, tets)
    try:
        check_budget()
    except _BudgetExpired:
        stats['budget_exhausted'] = True
    boundary_shift = np.linalg.norm(xyz - reference, axis=1)
    boundary_shift[~fixed] = 0
    changed_boundary = np.flatnonzero(boundary_shift > 0)
    accepted = bool(not stats['budget_exhausted'] and np.all(quality >= floors)
                    and np.all(boundary_shift <= maximum_displacement)
                    and np.array_equal(xyz[unchanged], reference[unchanged]))
    if accepted and len(changed_boundary):
        from .linear_skin_guard import changed_skin_nonadjacent_clearance
        try:
            check_budget()
            distances = np.asarray(cad_distances(changed_boundary, xyz[changed_boundary]), float)
            if distances.shape != (len(changed_boundary), 2) or not np.isfinite(distances).all() or np.any(distances < 0):
                raise ValueError('CAD distance query returned invalid curve/face distances')
            check_budget()
            stats.update(changed_curve_node_distance_max=float(distances[:, 0].max()),
                         adjacent_trimmed_face_distance_max=float(distances[:, 1].max()),
                         cad_distance_verified=True)
            accepted = bool(np.all(distances <= maximum_displacement))
            if accepted:
                stats['changed_skin_clearance'] = changed_skin_nonadjacent_clearance(
                    reference, xyz, skin, check_budget=check_budget)
                accepted = bool(stats['changed_skin_clearance']['accepted'])
        except _BudgetExpired:
            stats['budget_exhausted'] = True
            accepted = False
    stats.update(candidate_below_after=int(np.count_nonzero(np.any(quality < floors, axis=1))),
                 candidate_minimum_sj=float(quality[:, 0].min()), candidate_minimum_sicn=float(quality[:, 1].min()),
                 maximum_boundary_displacement=float(boundary_shift.max()),
                 linear_skin_additional_hausdorff_bound=float(boundary_shift.max()),
                 reference_volume=float(reference_volume.sum()), input_volume=float(before_volume.sum()),
                 output_volume=float(after_volume.sum()),
                 relative_volume_change=float(abs(after_volume.sum() / reference_volume.sum() - 1)),
                 original_cad_vertices_unchanged=bool(np.array_equal(xyz[protected], reference[protected])),
                 exact_original_geometry=not len(changed_boundary), accepted=accepted)
    output = xyz if accepted else original
    if not accepted:
        # Candidate diagnostics remain explicit; ordinary geometry fields always
        # describe the coordinates actually returned to the caller.
        for field in ('maximum_boundary_displacement', 'linear_skin_additional_hausdorff_bound',
                      'relative_volume_change', 'output_volume', 'original_cad_vertices_unchanged',
                      'exact_original_geometry', 'cad_distance_verified',
                      'changed_curve_node_distance_max', 'adjacent_trimmed_face_distance_max'):
            if field in stats:
                stats['candidate_' + field] = stats[field]
        original_shift = np.linalg.norm(original - reference, axis=1)
        original_shift[~fixed] = 0
        original_changed = np.flatnonzero(original_shift > 0)
        stats.update(maximum_boundary_displacement=float(original_shift.max()),
                     linear_skin_additional_hausdorff_bound=float(original_shift.max()),
                     output_volume=float(before_volume.sum()),
                     relative_volume_change=float(abs(before_volume.sum() / reference_volume.sum() - 1)),
                     original_cad_vertices_unchanged=True,
                     exact_original_geometry=not len(original_changed),
                     cad_distance_verified=False, changed_curve_node_distance_max=0.,
                     adjacent_trimmed_face_distance_max=0.)
        if len(original_changed):
            distances = np.asarray(cad_distances(original_changed, original[original_changed]), float)
            if distances.shape != (len(original_changed), 2) or not np.isfinite(distances).all() or np.any(distances < 0):
                raise ValueError('CAD distance query returned invalid original curve/face distances')
            stats.update(changed_curve_node_distance_max=float(distances[:, 0].max()),
                         adjacent_trimmed_face_distance_max=float(distances[:, 1].max()),
                         cad_distance_verified=True)
    moved = np.flatnonzero(np.any(output != original, axis=1))
    moved_boundary = moved[fixed[moved]]
    for array in (output, moved, moved_boundary):
        array.flags.writeable = False
    publish('accepted' if accepted else 'not_repaired')
    return TetToleranceRepair(output, moved, moved_boundary, accepted, stats)
