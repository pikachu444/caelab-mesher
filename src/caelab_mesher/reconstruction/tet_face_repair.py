"""Bounded 2-to-3 flips of interior Tet faces with an unchanged linear skin."""
import math
from time import monotonic

import numpy as np

from .meshing_process import check_cancelled, current_cancellation
from .mesh_complex import (
    TetComplex,
    _FACES, _complex, _connectivity, _oriented_boundary, _quality_and_volume,
)


def repair_two_to_three(points, tetrahedra, triangles, *, minimum_sj=.025,
                        minimum_sicn=.08, max_flips=32,
                        time_budget_seconds=45., cancel=None):
    """Replace disjoint two-Tet cavities only when every new cell passes.

    Coordinates and the complete outward Tri3 skin remain unchanged. The
    input must be one positive, non-overlapping material domain without
    protected internal interfaces; this routine checks
    oriented incidence, not global non-adjacent intersections. Each accepted
    cavity has the same oriented exterior and volume, has no pre-existing
    replacement edge, and replaces at least one deficient cell with three
    cells above both quality floors. The minimum normalized quality improves;
    an individual metric already above its floor need not strictly increase.

    The search considers at most four deficient seeds per requested flip and
    has one shared time budget. The caller also bounds the full process and
    independently audits the saved final mesh. No partial mutation is exposed.
    """
    if any(not math.isfinite(v) or not 0 < v <= 1 for v in (minimum_sj, minimum_sicn)):
        raise ValueError('Quality floors must be finite and in (0,1]')
    if (isinstance(max_flips, (bool, np.bool_))
            or not isinstance(max_flips, (int, np.integer)) or not 0 <= max_flips <= 64):
        raise ValueError('The face-flip budget must be an integer in [0,64]')
    if not math.isfinite(time_budget_seconds) or not 0 < time_budget_seconds <= 180:
        raise ValueError('The face-flip time budget must be finite and in (0,180]')
    raw = np.asarray(points)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in 'fiu' or not np.isfinite(raw).all():
        raise ValueError('Expected finite real 3D coordinates')
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    started = monotonic()
    xyz = np.asarray(raw, dtype=float)
    tets = _connectivity(tetrahedra, 4, len(xyz), 'tetrahedral')
    skin = _connectivity(triangles, 3, len(xyz), 'triangular skin')
    quality, volume = _quality_and_volume(xyz, tets)
    mesh = TetComplex(xyz, tets, boundary_faces=skin)
    check_cancelled(cancel)
    floors = np.array((minimum_sj, minimum_sicn))
    bad = np.flatnonzero(np.any(quality < floors, axis=1))
    bad = bad[np.argsort((quality[bad]/floors).min(axis=1), kind='stable')]
    selected_seeds = bad[:4*max_flips]
    deadline = started+time_budget_seconds
    report = dict(method='interior face flip (2-to-3)', below_before=len(bad),
                  maximum_flips=int(max_flips), faces_checked=0,
                  minimum_quality_before=quality.min(axis=0).tolist(),
                  tetrahedra_before=len(tets), rejected={})
    def reject(reason):
        report['rejected'][reason] = report['rejected'].get(reason, 0)+1

    visited, proposals = set(), []
    timed_out = False
    for row in selected_seeds:
        check_cancelled(cancel)
        if monotonic() >= deadline:
            timed_out = True
            break
        for face in tets[row, _FACES]:
            key = tuple(sorted(map(int, face)))
            if key in visited:
                continue
            visited.add(key)
            proposal = mesh.propose_flip_2_to_3(key)
            if proposal is None:
                reject('not_two_owners' if len(mesh.face_incidence[key]) != 2 else 'invalid_replacement')
                continue
            adjacent, proposed = list(proposal.remove_cells), proposal.add_cells
            try:
                new_quality, new_volume = _quality_and_volume(xyz, proposed)
            except ValueError:
                # A near-flat replacement can lose its positive orientation
                # during normalized quality evaluation. Reject that proposed
                # cavity, not the valid input or the remaining search.
                reject('invalid_candidate_quality')
                continue
            if not np.isclose(volume[adjacent].sum(), new_volume.sum(), rtol=1e-10, atol=0):
                reject('changed_cavity_volume')
                continue
            if np.any(new_quality < floors):
                reject('replacement_below_quality_floor')
                continue
            proposals.append((float((new_quality/floors).min()), key, adjacent, new_quality, new_volume))
    used, accepted = set(), []
    for _, key, adjacent, new_quality, new_volume in sorted(proposals, key=lambda p: (-p[0], p[1])):
        check_cancelled(cancel)
        if set(map(int, adjacent)) & used:
            continue
        proposal = mesh.propose_flip_2_to_3(key)
        if proposal is None:
            reject('replacement_edge_already_exists')
            continue
        proposal.apply(mesh, cancel=cancel)
        proposed = proposal.add_cells
        accepted.append((adjacent, proposed, dict(
            old_tetrahedra=tets[adjacent].tolist(), new_tetrahedra=proposed.tolist(),
            minimum_quality_before=quality[adjacent].min(axis=0).tolist(),
            minimum_quality_after=new_quality.min(axis=0).tolist(),
            old_volume=float(volume[adjacent].sum()), new_volume=float(new_volume.sum()))))
        used.update(map(int, adjacent))
        if len(accepted) == max_flips:
            break
    keep = np.ones(len(tets), dtype=bool)
    for adjacent, _, _ in accepted:
        keep[adjacent] = False
    result = np.concatenate([tets[keep]]+[proposal for _, proposal, _ in accepted])
    check_cancelled(cancel)
    _complex(result, skin)
    final_quality, final_volume = _quality_and_volume(xyz, result)
    if not np.isclose(final_volume.sum(), volume.sum(), rtol=1e-10, atol=0):
        raise ValueError('The repaired complex changed the domain volume')
    below = int(np.count_nonzero(np.any(final_quality < floors, axis=1)))
    if below != len(bad)-int(np.count_nonzero(~keep[bad])):
        raise ValueError('The face flip introduced an unaccounted deficient cell')
    check_cancelled(cancel)
    report.update(flips_applied=len(accepted), changes=[entry for _, _, entry in accepted],
                  faces_checked=len(visited), below_after=below,
                  tetrahedra_after=len(result), minimum_quality_after=final_quality.min(axis=0).tolist(),
                  volume_before=float(volume.sum()), volume_after=float(final_volume.sum()),
                  coordinates_unchanged=True, oriented_skin_unchanged=True,
                  global_positive_oriented_complex_valid=True,
                  budget_exhausted=bool(below and (timed_out or len(bad)>len(selected_seeds)
                                                  or len(accepted)==max_flips)),
                  seconds=monotonic()-started)
    return result, report
