"""Bounded 3-to-2 removal of degree-three interior Tet edges.

This is the degree-three edge-removal operation discussed in Marot and
Remacle, Quality tetrahedral mesh generation with HXT (2020), section 2.2,
https://arxiv.org/abs/2008.08508. It is not Growing SPR or general remeshing.
Coordinates and the supplied oriented triangular skin are read-only. The
caller retains CAD ownership and applies its complete saved-mesh audit.
"""
import math

import numpy as np

# Re-export the original array helpers for saved-mesh audits and older adapters.
from .mesh_complex import (
    TetComplex, _CORNERS, _EDGES, _FACES, _REFERENCE_INVERSE, _cell_order, _complex, _connectivity,
    _face_order, _keys, _lookup, _oriented_boundary, _parity, _quality_and_volume,
    _require_single_component, _skin_incidence,
)


def repair_three_to_two(points, tetrahedra, triangles, *, minimum_sicn=.08, minimum_sj=.025, max_flips=32):
    """Return new Tet connectivity and JSON-safe observations, with no mutation.

    Input is a valid linear Tet domain with positive cell ordering and its
    complete outward Tri3 skin. Disconnected domains are allowed; components
    cannot be joined by a local operation. Absence of global non-adjacent
    intersections is an input precondition, not something this routine certifies.

    Only degree-three interior edges are eligible. Both new cavity minima
    must strictly improve their old values and exceed the two requested
    floors. Every replacement keeps the oriented cavity boundary and volume,
    and its new internal face cannot already have an outside owner. No points
    are inserted; each accepted operation replaces three cells with two.
    Edge checks are capped at 48*max_flips and each pass considers at most
    4*max_flips deficient cells. Remaining failures are reported, not hidden.
    """
    if any(not math.isfinite(x) or not 0 < x <= 1 for x in (minimum_sj, minimum_sicn)):
        raise ValueError("Quality floors must be finite and in (0,1]")
    if isinstance(max_flips, (bool, np.bool_)) or not isinstance(max_flips, (int, np.integer)) or max_flips < 0:
        raise ValueError("The flip budget must be a nonnegative integer")
    raw_points = np.asarray(points)
    if raw_points.ndim != 2 or raw_points.shape[1] != 3 or raw_points.dtype.kind not in "fiu":
        raise ValueError("Expected real 3D coordinates")
    xyz = np.asarray(raw_points, dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError("Expected finite 3D coordinates")
    initial = _connectivity(tetrahedra, 4, len(xyz), "tetrahedral")
    skin = _connectivity(triangles, 3, len(xyz), "triangular skin")
    initial_quality, initial_volume = _quality_and_volume(xyz, initial)
    mesh = TetComplex(xyz, initial, boundary_faces=skin)
    floors = np.array((minimum_sj, minimum_sicn), dtype=float)
    bad = np.flatnonzero(np.any(initial_quality < floors, axis=1))
    bad = bad[np.argsort((initial_quality[bad]/floors).min(axis=1), kind="stable")]
    limit = min(int(max_flips), len(initial))
    check_budget = 48*limit
    stats = {"method": "degree-three interior edge removal (3-to-2)", "below_before": len(bad),
             "flips_applied": 0, "edges_checked": 0, "candidate_cavities": 0, "max_flips": int(max_flips),
             "edge_check_budget": check_budget, "tetrahedra_before": len(initial),
             "minimum_sj_before": float(initial_quality[:, 0].min()),
             "minimum_sicn_before": float(initial_quality[:, 1].min()), "changes": [], "rejected": {}}
    keys = [tuple(sorted(t)) for t in initial.tolist()]

    def reject(reason):
        stats["rejected"][reason] = stats["rejected"].get(reason, 0)+1

    while stats["flips_applied"] < limit and stats["edges_checked"] < check_budget:
        remaining = [i for i in bad if keys[i] in mesh.cell_index][:4*limit]
        if not len(remaining):
            break
        progress = False
        seen = set()
        for index in remaining:
            if keys[index] not in mesh.cell_index:
                continue
            best = None
            for i, j in _EDGES:
                if stats["edges_checked"] >= check_budget:
                    break
                edge = tuple(sorted(map(int, initial[index, (i, j)])))
                if edge in seen:
                    continue
                seen.add(edge)
                stats["edges_checked"] += 1
                if edge in mesh.locked_edges:
                    reject("boundary_edge")
                    continue
                if len(mesh.edge_links[edge]) != 3:
                    reject("degree_not_three")
                    continue
                stats["candidate_cavities"] += 1
                proposal = mesh.propose_flip_3_to_2(edge)
                if proposal is None:
                    reject("invalid_replacement")
                    continue
                old_rows = list(proposal.remove_cells)
                old_quality, old_volumes = _quality_and_volume(xyz, mesh.tetrahedra[old_rows])
                proposed = proposal.add_cells
                new_quality, new_volumes = _quality_and_volume(xyz, proposed)
                if not np.isclose(old_volumes.sum(), new_volumes.sum(), rtol=1e-10, atol=0):
                    reject("changed_cavity_volume")
                    continue
                old_min = old_quality.min(axis=0)
                if not np.all(new_quality.min(axis=0) > np.maximum(floors, old_min)):
                    reject("no_strict_two_metric_improvement")
                    continue
                score = float((new_quality/floors).min())
                if best is None or score > best[0]:
                    best = score, proposal, new_quality, new_volumes
            if best is None:
                continue
            _, proposal, new_quality, new_volumes = best
            old_rows = list(proposal.remove_cells)
            old, proposed = mesh.tetrahedra[old_rows], proposal.add_cells
            old_quality, old_volumes = _quality_and_volume(xyz, old)
            change = {"edge": [int(n) for n in sorted(set(map(int, old[0])).intersection(*map(set, old[1:])))],
                      "old_tetrahedra": old.tolist(), "new_tetrahedra": proposed.tolist(),
                      "minimum_sj_before": float(old_quality[:, 0].min()),
                      "minimum_sicn_before": float(old_quality[:, 1].min()),
                      "minimum_sj_after": float(new_quality[:, 0].min()),
                      "minimum_sicn_after": float(new_quality[:, 1].min()),
                      "old_volume": float(old_volumes.sum()), "new_volume": float(new_volumes.sum()),
                      "oriented_cavity_boundary_preserved": True}
            proposal.apply(mesh)
            stats["flips_applied"] += 1
            stats["changes"].append(change)
            progress = True
            if stats["flips_applied"] == limit or stats["edges_checked"] >= check_budget:
                break
        if not progress:
            break
    result = mesh.tetrahedra.copy()
    final_quality, final_volume = _quality_and_volume(xyz, result)
    _complex(result, skin)
    if not np.isclose(initial_volume.sum(), final_volume.sum(), rtol=1e-10, atol=0):
        raise ValueError("The repaired complex changed the domain volume")
    below_after = int(np.count_nonzero(np.any(final_quality < floors, axis=1)))
    stats.update(below_after=below_after, tetrahedra_after=len(result),
                 minimum_sj_after=float(final_quality[:, 0].min()), minimum_sicn_after=float(final_quality[:, 1].min()),
                 volume_before=float(initial_volume.sum()), volume_after=float(final_volume.sum()),
                 coordinates_unchanged=True, oriented_skin_unchanged=True, positive_determinants=True,
                 unique_tetrahedra=True, global_oriented_incidence_valid=True,
                 budget_exhausted=bool(below_after and (stats["flips_applied"] == limit or stats["edges_checked"] >= check_budget)))
    return result, stats
