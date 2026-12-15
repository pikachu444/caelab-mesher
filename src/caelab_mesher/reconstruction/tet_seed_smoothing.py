"""Bounded single and coupled interior-vertex smoothing of a fixed Tet skin.

This is constrained numerical smoothing, not a topology-changing SPR method.
Every Tet incident to a movable vertex enters the constraints. CAD boundary
vertices remain fixed, connectivity is unchanged, and failure returns the best
accepted partial progress with its remaining defects explicitly counted.
"""
import math
from time import monotonic

import numpy as np

from .linear_quality import tet_trial_quality
from .mesh_complex import TetComplex, _EDGES, _CORNERS as _CORNER_EDGES, _REFERENCE_INVERSE, _quality_and_volume
from .tet_optimizer import interior_trial, repair_interior_stars


def tet_quality(points):
    """Signed minimum SJ and SICN, with negative sentinels for undefined trials."""
    return tet_trial_quality(points)


def tet_corner_quality(points):
    """Four signed corner SJ values in connectivity order, then Tet4 SICN."""
    return tet_trial_quality(points, corners=True)


def _star_position(points, movable, floors):
    """Compatibility for a detached star with one shared variable and fixed corners."""
    p = np.asarray(points, float)
    mask = np.asarray(movable, bool)
    if not len(p) or mask.shape != p.shape[:2] or not np.all(mask.sum(1) == 1):
        return None
    xyz = np.vstack((p[mask][0], p[~mask]))
    cells = np.zeros_like(mask, dtype=np.int64)
    cells[~mask] = np.arange(1, len(xyz))
    if not np.isfinite(xyz).all() or not np.any(xyz[1:] != xyz[0]):
        return None
    result = interior_trial(xyz, cells, [0], np.asarray(floors), lambda: None)
    return None if result is None else result[0]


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
    if any(not math.isfinite(v) or not 0 < v <= 1 for v in (minimum_sj, minimum_sicn)):
        raise ValueError("Quality floors must be finite and in (0,1]")
    for value, maximum in ((max_coupled_nodes, 4), (max_affected_tets, 512), (max_deficient_seeds, 32)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 1 <= value <= maximum:
            raise ValueError("Smoothing budgets must be positive integers within their bounded limits")
    if not math.isfinite(time_budget_seconds) or time_budget_seconds <= 0:
        raise ValueError("The smoothing time budget must be finite and positive")
    mesh = TetComplex(points, tetrahedra, boundary_faces=triangles)
    raw, tets = mesh.points, mesh.tetrahedra
    initial, before_volume = _quality_and_volume(raw, tets)
    floors = np.array((minimum_sj, minimum_sicn))
    fixed = sorted(mesh.locked_vertices)
    started = monotonic()
    deadline = started+time_budget_seconds
    report = dict(method="bounded constrained single and coupled interior-star smoothing",
                  below_before=int(np.count_nonzero(np.any(initial < floors, axis=1))),
                  single_trials=0, coupled_trials=[], changes=[], time_budget_seconds=float(time_budget_seconds),
                  max_coupled_nodes=int(max_coupled_nodes), max_affected_tets=int(max_affected_tets),
                  max_deficient_seeds=int(max_deficient_seeds), budget_exhausted=False)

    def check():
        if monotonic() >= deadline:
            raise _BudgetExpired

    try:
        repair_interior_stars(mesh, floors, passes=3, max_cells=max_affected_tets,
                              max_seeds=max_deficient_seeds, max_nodes=max_coupled_nodes,
                              check=check, report=report)
    except _BudgetExpired:
        report["budget_exhausted"] = True
    xyz = mesh.points.copy()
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
