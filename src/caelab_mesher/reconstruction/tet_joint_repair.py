"""Coupled, CAD-constrained Tet4 improvement on a single oriented material.

Parameter maps are supplied by the CAD adapter. Without a map a skin node
is fixed. Each trial includes the complete stars of all variables. Partial
improvement is a restart point, never permission to publish a mesh.
"""
from dataclasses import dataclass
from math import fsum
from time import monotonic
from typing import Callable

import numpy as np

from .linear_skin_guard import changed_skin_nonadjacent_clearance
from .meshing_process import check_cancelled
from .linear_quality import tet_trial_quality
from .mesh_complex import TetComplex, _quality_and_volume
from .tet_optimizer import (
    ChartConstraint, _penalty, _volume_gradient, coupled_trials, deficient_components, star_improvement,
)


@dataclass(frozen=True)
class CadChart:
    """Original parameters, permitted intervals and (XYZ, dXYZ/dparameter rows)."""
    parameters: np.ndarray
    bounds: np.ndarray
    evaluate: Callable
    inside: Callable

    def constraint(self) -> ChartConstraint:
        return _Carrier(self)


@dataclass(frozen=True)
class _Carrier:
    """A bound legacy chart supplies the known initial parameter and row derivatives."""
    chart: CadChart

    @property
    def bounds(self):
        return self.chart.bounds

    def project(self, xyz):
        return self.chart.parameters.copy()

    def evaluate(self, u):
        return np.asarray(self.chart.evaluate(u)[0], float)

    def jacobian(self, u):
        return np.asarray(self.chart.evaluate(u)[1], float).T

    def in_trim(self, u):
        return (np.all(u >= self.bounds[:, 0]) and np.all(u <= self.bounds[:, 1])
                and self.chart.inside(u))


def _trial(points, cells, nodes, charts, floors, check, volume_residual=None):
    constraints = {n: charts[n].constraint() for n in nodes if n in charts}
    return coupled_trials(points, cells, nodes, constraints, floors, check, volume_residual)


class _Expired(Exception):
    pass


def repair_joint_stars(points, tetrahedra, triangles, *, charts=None, validate_skin=None,
                       cad_volume=None, minimum_sj=.025, minimum_sicn=.08,
                       max_seconds=45., cancel=None):
    """Return copied points, changed CAD parameters and a diagnostic report.

    Only adapter-approved charts may move on the boundary. The caller checks
    CAD normals, trim and curve order through validate_skin(points, parameters).
    Input must be an intersection-free positive complex. Coordinates and
    connectivity of the input are never modified.
    """
    if not np.isfinite(max_seconds) or not 0 < max_seconds <= 180:
        raise ValueError('Expected a finite time budget in (0,180]')
    deadline = monotonic() + max_seconds

    def check():
        check_cancelled(cancel)
        if monotonic() >= deadline:
            raise _Expired()

    check_cancelled(cancel)
    floors = np.array([minimum_sj, minimum_sicn], float)
    if not np.all((floors >= [.025, .08]) & (floors <= 1.)):
        raise ValueError('Invalid or relaxed Tet quality floors')
    original = np.asarray(points, float)
    if original.ndim != 2 or original.shape[1] != 3 or not np.isfinite(original).all():
        raise ValueError('Expected finite Nx3 coordinates')
    mesh = TetComplex(original, tetrahedra, boundary_faces=triangles)
    xyz, tets = mesh.points, mesh.tetrahedra
    skin = np.asarray(triangles)
    quality, volume = _quality_and_volume(xyz, tets)
    before = fsum(volume)
    current_volume = before
    charts = {} if charts is None else charts
    fixed = np.zeros(len(xyz), bool)
    fixed[skin] = True
    if charts:
        if validate_skin is None or cad_volume is None or not np.isfinite(cad_volume) or cad_volume <= 0:
            raise ValueError('Boundary motion requires a CAD validator and positive CAD volume')
        for node, chart in charts.items():
            if not 0 <= node < len(xyz) or not fixed[node] or not isinstance(chart, CadChart):
                raise ValueError('A CAD chart must belong to a unique skin node')
            fixed[node] = False
    groups = deficient_components(tets, quality, floors)
    stats = dict(components_before=list(map(len, groups)), below_before=sum(map(len, groups)),
                 minimum_before=quality.min(axis=0).tolist(), trials=0, updates=0, expired=False)
    params = {}
    # Overlapping stars may affect the same cell, but variables are only
    # consumed once. A subsequent round builds fresh charts at the new nodes.
    try:
        for group in groups:
            check()
            for start in range(0, len(group), 12):
                check()
                seeds = group[start:start+12]
                nodes = np.unique(tets[seeds])
                nodes = nodes[~fixed[nodes]]
                if not len(nodes):
                    continue
                incident = mesh.star_rows(nodes)
                if len(incident) > 2048:
                    continue
                cells = tets[incident]
                old = quality[incident]
                bad = np.any(old < floors, axis=1)
                if not bad.any():
                    continue
                stats['trials'] += 1
                trials = _trial(xyz, cells, nodes, charts, floors, check,
                                cad_volume - current_volume if charts else None)
                if trials is None:
                    continue
                for positions, uv in trials:
                    check()
                    if not np.isfinite(positions).all():
                        continue
                    proposal = xyz.copy()
                    proposal[nodes] = positions
                    q = tet_trial_quality(proposal[cells])
                    if not star_improvement(old, q, floors):
                        continue
                    measured, volumes = _quality_and_volume(proposal, cells)
                    if np.any((measured < floors) & (q >= floors)):
                        continue
                    if uv:
                        if any(not charts[n].inside(value) for n, value in uv.items()):
                            continue
                        trial_volumes = volume.copy()
                        trial_volumes[incident] = volumes
                        new_volume = fsum(trial_volumes)
                        if abs(new_volume - cad_volume) > abs(before - cad_volume):
                            continue
                        if not validate_skin(proposal, {**params, **uv}):
                            continue
                        guard = changed_skin_nonadjacent_clearance(xyz, proposal, skin, check_budget=check)
                        if not guard['accepted']:
                            continue
                    check()
                    mesh.apply_transaction(moved_nodes=dict(zip(nodes, positions)), _chart_nodes=uv)
                    if uv:
                        current_volume = new_volume
                    xyz = mesh.points
                    params.update(uv)
                    fixed[nodes] = True
                    quality[incident], volume[incident] = measured, volumes
                    stats['updates'] += 1
                    break
    except _Expired:
        stats['expired'] = True
    check_cancelled(cancel)
    final, volumes = _quality_and_volume(xyz, tets)
    after = fsum(volumes)
    if not charts and not np.isclose(after, before, rtol=1e-12, atol=0.):
        raise ValueError('Interior motion changed domain volume')
    if charts and abs(after - cad_volume) > abs(before - cad_volume):
        raise ValueError('CAD volume error increased')
    stats.update(below_after=int(np.any(final < floors, axis=1).sum()),
                 minimum_after=final.min(axis=0).tolist(), moved_nodes=int(np.any(xyz != original, axis=1).sum()),
                 moved_boundary_nodes=len(params), volume_before=before, volume_after=after)
    return xyz.copy(), params, stats
