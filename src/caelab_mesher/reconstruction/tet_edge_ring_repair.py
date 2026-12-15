"""Bounded fixed-skin closed edge-ring retriangulation.

Enumerates degree 4--7 ring polygon triangulations (Marot/Remacle 2020,
section 2.2, https://arxiv.org/abs/2008.08508). This is edge removal, not SPR.
"""
from copy import deepcopy
import math
import time

import numpy as np

from .meshing_process import check_cancelled, current_cancellation
from .mesh_complex import (
    TetComplex, _FACES, _EDGES, _complex, _connectivity, _keys, _lookup, _oriented_boundary,
    _polygon_triangulations, _quality_and_volume, _ring_cycle,
)


def repair_edge_rings(points, tetrahedra, triangles, *, minimum_sj=.025, minimum_sicn=.08,
                      max_flips=32, maximum_ring_degree=7, time_budget_seconds=45., progress=None, cancel=None):
    """Return copied Tet connectivity and observations without moving any node.

    Each eligible degree 4--7 interior edge has a single closed polygon link.
    Its alternative polygon triangulations replace N cells with 2(N-2) cells.
    A replacement must put every cell strictly above both requested floors,
    preserve the oriented cavity boundary and volume, and introduce no edge,
    internal face or tetrahedron already owned outside the cavity. This raises
    the cavity's worst normalized quality from below one to above one; a
    previously passing metric may decrease while remaining above its floor.

    The input must be one nonintersecting, positive linear Tet material domain
    without protected internal material interfaces, with its complete outward
    triangular skin. Its oriented incidence is checked at
    entry and exit. This is not a general mesh-intersection detector. No CAD
    ownership changes because coordinates and the complete skin stay fixed.

    The operation considers at most 4*max_flips initially deficient cells and
    48*max_flips edges. The wall budget also bounds candidate enumeration.
    Progress receives a JSON-safe observation after each accepted cavity; an
    interrupted call never mutates the input. A completed partial result may
    retain failures, which are reported explicitly.
    """
    if any(not math.isfinite(v) or not 0 < v <= 1 for v in (minimum_sj, minimum_sicn)):
        raise ValueError('Quality floors must be finite and in (0,1]')
    if (isinstance(max_flips, (bool, np.bool_)) or not isinstance(max_flips, (int, np.integer))
            or not 0 <= max_flips <= 128):
        raise ValueError('The edge-ring flip budget must be an integer in [0,128]')
    if (isinstance(maximum_ring_degree, (bool, np.bool_))
            or not isinstance(maximum_ring_degree, (int, np.integer)) or not 4 <= maximum_ring_degree <= 7):
        raise ValueError('The maximum ring degree must be an integer in [4,7]')
    if not math.isfinite(time_budget_seconds) or not 0 < time_budget_seconds <= 180:
        raise ValueError('The edge-ring time budget must be finite and in (0,180]')
    raw = np.asarray(points)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in 'fiu' or not np.isfinite(raw).all():
        raise ValueError('Expected finite real 3D coordinates')
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    xyz = np.asarray(raw, dtype=float)
    initial = _connectivity(tetrahedra, 4, len(xyz), 'tetrahedral')
    skin = _connectivity(triangles, 3, len(xyz), 'triangular skin')
    started = time.monotonic()
    deadline = started+time_budget_seconds
    floors = np.array((minimum_sj, minimum_sicn))
    quality0, volume0 = _quality_and_volume(xyz, initial)
    mesh = TetComplex(xyz, initial, boundary_faces=skin)
    check_cancelled(cancel)
    bad = np.flatnonzero(np.any(quality0 < floors, axis=1))
    bad = bad[np.argsort((quality0[bad]/floors).min(1), kind='stable')]
    budget = 48*max_flips
    stats = dict(method='closed degree 4-7 edge-ring retriangulation', below_before=len(bad),
                 edges_checked=0, candidate_cavities=0, triangulations_checked=0,
                 accepted=0, rejected={}, changes=[], time_budget_seconds=float(time_budget_seconds),
                 max_flips=int(max_flips), maximum_ring_degree=int(maximum_ring_degree),
                 edge_check_budget=int(budget), tetrahedra_before=len(initial),
                 minimum_sj_before=float(quality0[:,0].min()), minimum_sicn_before=float(quality0[:,1].min()))
    keys = [tuple(sorted(t)) for t in initial.tolist()]
    seen = set()

    def reject(reason):
        stats['rejected'][reason] = stats['rejected'].get(reason, 0)+1

    for bad_row in bad[:4*max_flips]:
        check_cancelled(cancel)
        if stats['accepted'] >= max_flips or stats['edges_checked'] >= budget or time.monotonic() >= deadline:
            break
        if keys[bad_row] not in mesh.cell_index:
            continue
        best = None
        for a, b in _EDGES:
            check_cancelled(cancel)
            if stats['edges_checked'] >= budget or time.monotonic() >= deadline:
                break
            edge = tuple(sorted(map(int, initial[bad_row, (a, b)])))
            if edge in seen:
                continue
            seen.add(edge)
            stats['edges_checked'] += 1
            if edge in mesh.locked_edges:
                reject('boundary_edge')
                continue
            old_rows = list(mesh.edge_links[edge])
            if not 4 <= len(old_rows) <= maximum_ring_degree:
                reject('degree_outside_budget')
                continue
            old = mesh.tetrahedra[old_rows]
            old_quality, old_volumes = _quality_and_volume(xyz, old)
            stats['candidate_cavities'] += 1
            candidates = mesh.propose_edge_ring_retriangulation(edge, maximum_ring_degree)
            stats['triangulations_checked'] += len(_polygon_triangulations(len(old_rows)))
            if not candidates:
                reject('invalid_replacement')
            for proposal in candidates:
                check_cancelled(cancel)
                if time.monotonic() >= deadline:
                    break
                new = proposal.add_cells
                try:
                    new_quality, new_volume = _quality_and_volume(xyz, new)
                except ValueError:
                    # A positive direct determinant can still collapse or
                    # change sign after normalization near machine precision.
                    # Such a new cavity is ineligible; the validated input and
                    # later candidates remain available. Entry/exit failures
                    # deliberately remain fatal.
                    reject('invalid_candidate_quality'); continue
                if not np.all(new_quality > floors):
                    reject('new_cell_below_a_floor'); continue
                if not np.isclose(new_volume.sum(), old_volumes.sum(), rtol=1e-10, atol=0):
                    reject('different_cavity_volume')
                    continue
                score = float((new_quality/floors).min())
                if best is None or score > best[0]:
                    best = score, edge, old_rows, old, proposal, new_quality, new_volume
        if best is None:
            continue
        check_cancelled(cancel)
        score, edge, old_rows, old, proposal, new_quality, new_volume = best
        new = proposal.add_cells
        old_quality, old_volumes = _quality_and_volume(xyz, old)
        change = dict(edge=list(edge), old_rows=old_rows, old_tetrahedra=old.tolist(),
                      new_tetrahedra=new.tolist(), before_quality_min=old_quality.min(0).tolist(),
                      after_quality_min=new_quality.min(0).tolist(),
                      volume_before=float(old_volumes.sum()), volume_after=float(new_volume.sum()),
                      oriented_cavity_boundary_unchanged=True, minimum_normalized_quality=score)
        proposal.apply(mesh, cancel=cancel)
        stats['changes'].append(change)
        stats['accepted'] += 1
        stats['elapsed_seconds'] = time.monotonic()-started
        if progress is not None:
            progress(deepcopy(stats))
    check_cancelled(cancel)
    result = mesh.tetrahedra.copy()
    final_quality, final_volume = _quality_and_volume(xyz, result)
    _complex(result, skin)
    if not np.isclose(final_volume.sum(), volume0.sum(), rtol=1e-10, atol=0):
        raise ValueError('The complete fixed-skin volume changed')
    stats.update(below_after=int(np.count_nonzero(np.any(final_quality < floors, axis=1))),
                 tetrahedra_after=len(result),
                 minimum_sj_after=float(final_quality[:,0].min()), minimum_sicn_after=float(final_quality[:,1].min()),
                 volume_before=float(volume0.sum()), volume_after=float(final_volume.sum()),
                 coordinates_unchanged=True, oriented_skin_unchanged=True, global_oriented_incidence_valid=True,
                 seconds=time.monotonic()-started,
                 budget_exhausted=bool(np.any(final_quality < floors) and (
                     time.monotonic() >= deadline or stats['accepted'] >= max_flips
                     or stats['edges_checked'] >= budget or len(bad) > 4*max_flips)))
    check_cancelled(cancel)
    return result, stats
