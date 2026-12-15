"""Dimensionless Stage 4 optimization of labelled, affine tetrahedra.

Jacobians have edge *rows*, matching linear_quality. A local solve freezes
its target metric. Coordinates are only published via TetComplex transactions.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, fields
from itertools import combinations
from math import fsum
from typing import Protocol

import numpy as np
from scipy.special import expit

from .linear_quality import _IDEAL, element_quality, tet_trial_quality
from .mesh_complex import (
    Cavity, TetComplex, _EDGES, _FACES, _REFERENCE_INVERSE, _determinants, _indices, _oriented_boundary, _poll,
    color_disjoint_cavities,
)
from .quality_criteria import QualityCriteria, criteria_preset, metrics_from_quality, summarize_criteria


_W_INV = np.linalg.inv(np.asarray(_IDEAL["tet4"])[1:])
_I, _J = np.array(_EDGES).T
_SQRT2 = np.sqrt(2.)


class ChartConstraint(Protocol):
    """One fixed carrier. Parameters are 1- or 2-vectors, DX has shape (3,k).

    project returns initial parameters on this carrier. An optional
    hessian(u) returns D²X with shape (3,k,k) for closest-point Newton.
    """
    def project(self, xyz: np.ndarray) -> np.ndarray: ...
    def evaluate(self, u: np.ndarray) -> np.ndarray: ...
    def jacobian(self, u: np.ndarray) -> np.ndarray: ...
    def in_trim(self, u: np.ndarray) -> bool: ...


def curved_midside_trial(points, cells, moving, chart):
    """Return a chart-constrained Tet10 trial on the union of the moving stars.

    The callback maps two dimensionless steps per surface node to positions
    and tangent rows. Freeze the parent determinant and target a fraction
    of it, with extra margin above the SJ floor. Only the caller's complete
    Bernstein, trim and incidence checks can accept a trial.
    """
    from scipy.optimize import minimize
    from .high_order_quality import tet10_sample_gradients

    gradients = tet10_sample_gradients()
    nodes, inverse = np.unique(cells, return_inverse=True)
    local = inverse.reshape(cells.shape)
    variables = np.searchsorted(nodes, moving)
    xyz = points[nodes].copy()
    parent = xyz[local[:, 1:4]]-xyz[local[:, :1]]
    h = np.linalg.norm(parent, axis=2).mean(axis=1)
    reference = np.linalg.det(parent/h[:, None, None])[:, None]
    if not np.all(reference > 0):
        raise ValueError("Nonpositive affine parent in quadratic star")

    def objective(x):
        xyz[variables], tangent = chart(x.reshape(-1, 2))
        p = (xyz[local]-xyz[local[:, :1]])/h[:, None, None]
        j = gradients @ p[:, None]
        cof = np.cross(np.roll(j, -1, axis=2), np.roll(j, -2, axis=2))
        det = (cof[:, :, 0]*j[:, :, 0]).sum(axis=-1)
        lengths = np.linalg.norm(j, axis=-1)
        scale = lengths.prod(axis=-1)
        deficit = np.minimum(det/reference-.30, 0.)
        shape = np.minimum((det-.045*scale)/reference, 0.)
        unit_gradient = np.divide(j, lengths[..., None]**2, out=np.zeros_like(j),
                                  where=lengths[..., None] > 0)
        derivative = (deficit/reference)[..., None, None]*cof
        derivative += (shape/reference)[..., None, None]*(cof-.045*scale[..., None, None]*unit_gradient)
        force = np.einsum("qjn,bqjk->bnk", gradients, derivative)/h[:, None, None]
        total = np.zeros_like(xyz)
        np.add.at(total, local, force)
        grad = np.einsum("ijk,ik->ij", tangent, total[variables]).ravel()
        return .5*((deficit**2).sum()+(shape**2).sum()+1e-3*(x @ x)), grad+1e-3*x

    initial = np.zeros(2*len(moving))
    trial = minimize(objective, initial, method="L-BFGS-B", jac=True, bounds=[(-.18, .18)]*len(initial),
                     options={"maxiter": 64, "ftol": 1e-13})
    return chart(trial.x.reshape(-1, 2))[0]


def _softplus(z, beta):
    return np.maximum(z, 0.)+np.log1p(np.exp(-np.abs(beta*z)))/beta


def _cell_energy(q, d, mu, beta, q_star, lam, rho, gamma):
    return ((1-q.sicn)**2 + lam*(_softplus(q_star-q.corner_sj, beta)**2).sum(1)
            + rho*(d-1-np.log(d))-gamma*np.log(d-mu))


def _energy(points, cells, h_ref, reference_points, h_v, mu, beta, sigma, barrier,
            q_star=0., lam=0., rho=0., gamma=0.):
    x = np.asarray(points, float)
    if cells is None:
        if x.shape[-2:] != (4, 3) or x.ndim not in (2, 3):
            raise ValueError("Supply tetrahedral connectivity or coordinates of complete cells")
        cells = np.arange(x.size//3).reshape(-1, 4)
    t = np.asarray(cells)
    if (t.ndim != 2 or t.shape[1] != 4 or not len(t) or t.dtype.kind not in "iu"
            or t.min() < 0 or t.max() >= x.size//3 or x.shape[-1] != 3
            or not np.isfinite(x).all()):
        raise ValueError("Invalid Tet4 coordinates or connectivity")
    h = np.broadcast_to(np.asarray(h_ref, float), (len(t),))
    if (not np.isfinite(h).all() or np.any(h <= 0)
            or not np.isfinite([mu, beta, sigma, q_star, lam, rho, gamma]).all()
            or min(mu, beta) <= 0 or min(sigma, lam, rho, gamma) < 0):
        raise ValueError("Invalid scale, barrier or penalty parameters")
    p = x.reshape(-1, 3)[t]
    p = (p-p[:, :1])/h[:, None, None]
    a = _W_INV @ p[:, 1:]
    cof = np.cross(a[:, [1, 2, 0]], a[:, [2, 0, 1]])
    d = np.sum(a[:, 0]*cof[:, 0], axis=1)
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite normalized determinant")
    grad = np.zeros_like(p)
    if not barrier:
        phi = _softplus(mu-d, beta)
        terms = phi**2
        da = (-2*phi*expit(beta*(mu-d)))[:, None, None]*cof
    else:
        if np.any(d <= mu):
            raise ValueError("Trial outside the open determinant barrier")
        q = element_quality("tet4", p)
        terms = _cell_energy(q, d, mu, beta, q_star, lam, rho, gamma)
        # B = ||cof A||² = (tr(G)² - tr(G²))/2, G=AᵀA.
        # Half its gradient is ||A||²A - AAᵀA. No inverse of a trial map.
        norm2 = (a*a).sum((1, 2), keepdims=True)
        b = (cof*cof).sum((1, 2), keepdims=True)
        log_shape = a/norm2 + (norm2*a-a @ (a.transpose(0, 2, 1) @ a))/b
        shape = -2*(1-q.sicn)*q.sicn
        z = q_star-q.corner_sj
        corner = -2*lam*_softplus(z, beta)*expit(beta*z)*q.corner_sj
        # All four raw corner numerators have the same log derivative.
        dd = (shape+corner.sum(1))/d + rho*(1-1/d)-gamma/(d-mu)
        da = dd[:, None, None]*cof-shape[:, None, None]*log_shape
        # Each edge contributes to the two incident corner denominators.
        edges = p[:, _J]-p[:, _I]
        weight = (corner[:, _I]+corner[:, _J])/(edges*edges).sum(2)
        for k, (i, j) in enumerate(_EDGES):
            delta = weight[:, k, None]*edges[:, k]
            grad[:, i] += delta
            grad[:, j] -= delta
    dj = _W_INV.T @ da
    grad[:, 1:] += dj
    grad[:, 0] -= dj.sum(1)
    result = np.zeros((x.size//3, 3))
    np.add.at(result, t, grad/(len(t)*h[:, None, None]))
    value = float(terms.mean())
    if reference_points is not None:
        ref = np.asarray(reference_points, float)
        if ref.shape != x.shape or not np.isfinite(ref).all():
            raise ValueError("Expected aligned finite reference points")
        hv = np.broadcast_to(np.median(h) if h_v is None else h_v, (len(result),))
        if np.any(hv <= 0) or not np.isfinite(hv).all():
            raise ValueError("Invalid nodal scale")
        dx = (x-ref).reshape(-1, 3)/hv[:, None]
        value += float(sigma*(dx*dx).sum())
        result += 2*sigma*dx/hv[:, None]
    return value, result.reshape(x.shape)


def untangle_energy_and_grad(points, tetrahedra=None, h_ref=1., *, reference_points=None,
                             h_v=None, mu=.05, beta=32., sigma=1e-5):
    """Softplus energy and physical gradient, including at singular maps."""
    return _energy(points, tetrahedra, h_ref, reference_points, h_v, mu, beta, sigma, False)


def variational_energy_and_grad(points, tetrahedra=None, h_ref=1., *, reference_points=None,
                                h_v=None, mu=1e-6, beta=24., sigma=1e-4, q_star=.45,
                                lam=1., rho=.01, gamma=.001):
    """Barrier energy and physical gradient. Raise before any invalid logarithm."""
    return _energy(points, tetrahedra, h_ref, reference_points, h_v, mu, beta, sigma,
                   True, q_star, lam, rho, gamma)


def _scale(p):
    h = float(np.median(np.linalg.norm(p[:, _I]-p[:, _J], axis=2)))
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Undefined local length scale")
    return h


def _frame(chart, u):
    if not np.isfinite(u).all() or not chart.in_trim(u):
        raise ValueError("Outside carrier trim")
    x = np.asarray(chart.evaluate(u), float)
    j = np.asarray(chart.jacobian(u), float).reshape(3, len(u))
    if x.shape != (3,) or not np.isfinite(x).all() or not np.isfinite(j).all():
        raise ValueError("Nonfinite chart")
    singular = np.linalg.svd(j, compute_uv=False)
    if singular[-1] <= 1e-7*singular[0]:
        raise ValueError("Rank loss on carrier")
    return x, j


def _chart_step(chart, u, target, *, h=0.):
    """Pull a tangent target back locally. Never switch charts or clamp a trim."""
    for _ in range(8):
        x, j = _frame(chart, u)
        residual = x-target
        g, hess = j.T @ residual, j.T @ j
        if hasattr(chart, "hessian"):
            hess += np.tensordot(residual, chart.hessian(u), axes=1)
        eigen = np.linalg.eigvalsh(hess)
        if not np.isfinite(eigen).all() or eigen[0] <= 1e-12*eigen[-1]:
            raise ValueError("Singular or indefinite chart Hessian")
        step = np.linalg.solve(hess, g)
        # On a tangent step the exact residual may be zero. Use the
        # frozen local length for the Newton stopping test in that case.
        # The returned point is always evaluated on the original carrier.
        if np.linalg.norm(j @ step) <= 1e-10*max(h, np.linalg.norm(residual)):
            return x, u
        for k in range(10):
            trial = u-step*2.**-k
            y, _ = _frame(chart, trial)
            if np.linalg.norm(y-target) <= np.linalg.norm(residual):
                u = trial
                break
        else:
            break
    raise ValueError("Unresolved carrier projection")


def _solve(mesh, rows, free, charts, h_ref, tangled, iterations, cancel):
    return _solve_patch(mesh.points, mesh.tetrahedra[rows], free, charts, h_ref,
                        tangled, iterations, cancel)


def _solve_patch(points, tets, free, charts, h_ref, tangled, iterations, cancel, *, uv_out=None):
    """Coupled descent in a translated local frame with metric-scaled steps."""
    vertices, inverse = np.unique(tets, return_inverse=True)
    cells = inverse.reshape(-1, 4)
    h = h_ref if h_ref is not None else _scale(points[vertices[cells]])
    origin = points[vertices[0]]
    start = (points[vertices]-origin)/h
    x = start.copy()
    active, params = [], {}
    for v in free:
        i = int(np.searchsorted(vertices, v))
        if v in charts:
            chart = charts[v]
            try:
                u = np.atleast_1d(np.asarray(chart.project(points[v].copy()), float))
                if u.shape not in ((1,), (2,)):
                    continue
                y, _ = _frame(chart, u)
                if np.linalg.norm(y-points[v])/h > 1e-7:
                    continue
                params[i] = (chart, u)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                continue
        active.append(i)
    if not active:
        return {}
    d0 = _SQRT2*_determinants(start, cells).min()
    if not tangled and d0 <= 0:
        return {}
    mu = .05 if tangled else min(.01, .2*d0)
    fun = untangle_energy_and_grad if tangled else variational_energy_and_grad
    for it in range(iterations):
        _poll(cancel)
        if tangled and _determinants(x, cells).min() > 0:
            break
        if tangled and it and it % 8 == 0:
            mu *= .5
        options = {} if tangled else {"gamma": .002*.25**(it//3)}
        value, grad = fun(x, cells, reference_points=start, mu=mu, **options)
        direction = np.zeros_like(x)
        direction[active] = -grad[active]
        for i, (chart, u) in params.items():
            _, j = _frame(chart, u)
            j = j/h
            direction[i] = -j @ np.linalg.solve(j.T @ j, j.T @ grad[i])
        maximum = np.linalg.norm(direction, axis=1).max()
        if maximum <= 1e-10:
            break
        alpha = min(.2/maximum, 1. if not tangled else .1/maximum)
        for _ in range(18):
            _poll(cancel)
            trial = x+alpha*direction
            updated = params.copy()
            for i, (chart, u) in params.items():
                try:
                    y, uv = _chart_step(chart, u, origin+h*trial[i], h=h)
                    trial[i] = (y-origin)/h
                    updated[i] = chart, uv
                except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                    trial[i] = x[i]
            slope = float((grad*(trial-x)).sum())
            if slope < 0 and (tangled or _SQRT2*_determinants(trial, cells).min() > mu):
                try:
                    test, _ = fun(trial, cells, reference_points=start, mu=mu, **options)
                except ValueError:
                    test = np.inf
                if test <= value + 1e-4*slope:
                    x, params = trial, updated
                    break
            alpha *= .5
        else:
            if tangled:
                mu *= .5
                continue
            break
    if _determinants(x, cells).min() <= 0:
        return {}
    if uv_out is not None:
        uv_out.update({int(vertices[i]): u for i, (_, u) in params.items()})
    return {int(vertices[i]): (params[i][0].evaluate(params[i][1]) if i in params else origin+h*x[i])
            for i in active if np.linalg.norm(x[i]-start[i]) > 1e-10}


def _local_move(mesh, rows, free_nodes, charts, h_ref, tangled, iterations, cancel):
    nodes = set(np.unique(mesh.tetrahedra[rows]).tolist())
    if free_nodes is not None:
        nodes.intersection_update(free_nodes)
    free = sorted(nodes-(mesh.locked_vertices-charts.keys()))
    if not free:
        return {}, []
    affected = mesh.star_rows(free).tolist()
    return _solve(mesh, affected, free, charts, h_ref, tangled, iterations, cancel), affected


def _relocate(mesh, cavity_cells, free_nodes, chart_constraints, h_ref, tangled, max_iterations, cancel):
    _poll(cancel)
    rows = (list(range(len(mesh.tetrahedra))) if cavity_cells is None
            else _indices(cavity_cells, len(mesh.tetrahedra)))
    charts = chart_constraints or {}
    if h_ref is not None and (not np.isfinite(h_ref) or h_ref <= 0):
        raise ValueError("Expected positive h_ref")
    move, _ = _local_move(mesh, rows, free_nodes, charts, h_ref, tangled, max_iterations, cancel)
    if move:
        mesh.apply_transaction(moved_nodes=move, cancel=cancel, _chart_nodes=charts)
    return bool(move)


def untangle_cavity(mesh, cavity_cells=None, *, free_nodes=None, chart_constraints=None,
                    h_ref=None, max_iterations=48, cancel=None):
    """Commit only after the entire affected star has positive determinants."""
    return _relocate(mesh, cavity_cells, free_nodes, chart_constraints, h_ref, True, max_iterations, cancel)


def smooth_cavity(mesh, cavity_cells=None, *, free_nodes=None, chart_constraints=None,
                  h_ref=None, max_iterations=16, cancel=None):
    return _relocate(mesh, cavity_cells, free_nodes, chart_constraints, h_ref, False, max_iterations, cancel)


@dataclass(frozen=True)
class OptimizationResult:
    complex: TetComplex
    before_evaluation: dict
    after_evaluation: dict
    flips_2_3: int = 0
    flips_3_2: int = 0
    flips_4_4: int = 0
    ring_flips: int = 0
    insertions: int = 0
    smoothed_nodes: int = 0
    untangled_cells: int = 0
    rollbacks: int = 0
    work_units: int = 0

    def to_dict(self):
        """JSON-safe diagnostics. The updated complex stays in memory."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "complex"}


def _mesh(value):
    if isinstance(value, TetComplex):
        return value
    if isinstance(value, Mapping):
        return TetComplex(**value)
    if isinstance(value, tuple):
        return TetComplex(*value)
    return TetComplex(value.points, value.tetrahedra, getattr(value, "region_ids", None))


def _evaluation(mesh, h, criteria):
    p = mesh.points[mesh.tetrahedra]
    p = (p-p[:, :1])/h
    q = element_quality("tet4", p, report_singular=True)
    metrics = metrics_from_quality("tet4", p, q, h)
    summary = summarize_criteria(metrics, None, criteria)
    # Public mesh reports use the lower nearest rank, including for even n.
    for name in ("sj", "sicn"):
        values = metrics[name]
        k = (len(values)-1)//2
        summary["metrics"][name]["nearest_rank_median"] = float(np.partition(values, k)[k])
    return summary


@dataclass(frozen=True)
class _Policy:
    criteria: QualityCriteria
    h: float
    targets: tuple[float, float] | None
    sicn_floor: float = 0.
    sj_median: float = 0.
    local_h: float | None = None

    def measure(self, p):
        scaled = (p-p[:, :1])/self.h
        q = element_quality("tet4", scaled, report_singular=True)
        if self.targets:
            deficit = 1-np.minimum(q.sj/self.targets[0], q.sicn/self.targets[1])
            bad = deficit > 0
        else:
            metrics = metrics_from_quality("tet4", scaled, q, self.h)
            deficit = np.maximum.reduce([
                (1 if c.direction == "max" else -1)*(metrics[c.metric]-c.fail)/abs(c.fail-c.warn)
                for c in self.criteria.thresholds])
            bad = deficit >= 0
        invalid = q.determinant_lower <= 0
        return q, bad | invalid, np.maximum(deficit, 0.)

    def scores(self, p, groups, h):
        """One score per alternative with a common frozen scale for old and new."""
        q, bad, deficit = self.measure(p)
        d = q.determinant_lower*(_SQRT2*(self.h/h)**3)
        valid = d > 0
        energy = _cell_energy(q, np.where(valid, d, 1.), 0., 24., .45, 1., .01, 0.)
        def split(a):
            return a.reshape(groups, -1)
        return list(zip(split(valid).all(1).tolist(), (-split(bad).sum(1)).tolist(),
                        (-split(deficit).max(1)).round(10).tolist(),
                        (-split(energy).mean(1)).round(10).tolist())), split(q.sj), split(q.sicn).min(1)

    def improvements(self, old, trials, guard=None):
        """Hard domain checks precede strict lexicographic comparison."""
        h = self.local_h if self.local_h is not None else _scale(old)
        before, sj, sicn = self.scores(old, 1, h)
        after, new_sj, new_sicn = self.scores(trials.reshape(-1, 4, 3), len(trials), h)
        for i, score in enumerate(after):
            if not score[0] or score <= before[0]:
                continue
            # Preserve the original nearest-rank median even across a change
            # in cell count. The signed excess above the cut is additive.
            if self.targets and (new_sj[i].min() < sj.min()-1e-11 or new_sicn[i] < self.sicn_floor-1e-11
                                 or np.sign(new_sj[i]-self.sj_median+1e-11).sum()
                                 < np.sign(sj-self.sj_median+1e-11).sum()):
                continue
            if guard is not None and not guard.accepts(old, trials[i]):
                continue
            yield i, tuple(a-b for a, b in zip(score, before[0]))


def _staged(mesh, locks):
    """Immutable arrays and incidence values are shared until a transaction replaces them."""
    work = copy(mesh)
    for name in ("vertex_stars", "edge_links", "face_incidence", "cell_index"):
        setattr(work, name, getattr(mesh, name).copy())
    vertices, edges, faces = set(), set(), set()
    for item in locks:
        key = (int(item),) if isinstance(item, (int, np.integer)) else tuple(sorted(item))
        if len(key) == 3 and key in mesh.face_incidence:
            faces.add(key)
            edges.update(combinations(key, 2))
        elif len(key) == 2 and key in mesh.edge_links:
            edges.add(key)
        elif len(key) != 1 or key[0] not in mesh.vertex_stars:
            raise ValueError("Expected an existing node, edge or face lock")
        vertices.update(key)
    work.locked_vertices |= vertices
    work.locked_edges |= edges
    work.locked_faces |= faces
    return work, vertices


def _keys_of(mesh, rows):
    return {tuple(sorted(t)) for t in mesh.tetrahedra[list(rows)].tolist()}


def _moved(points, cells, move):
    p = points[cells]
    for v, position in move.items():
        p[cells == v] = position
    return p


def _star_steps(mesh, rows, v, h_ref):
    """Feasible descent near the worst corner for a single interior vertex.

    The sum of unit descent directions is descent for both objectives unless
    they are antiparallel. Test short steps together against the open barrier
    and Armijo condition. Compare with the unconstrained multi-step solve.
    """
    cells = mesh.tetrahedra[rows]
    old = mesh.points[cells]
    h = h_ref if h_ref is not None else _scale(old)
    p = (old-mesh.points[v])/h
    mask = cells == v
    q = element_quality("tet4", p)
    mu = min(.01, .2*_SQRT2*q.determinant_lower.min())
    if mu <= 0:
        return []
    value, grad = variational_energy_and_grad(p, mu=mu, gamma=.002)
    g = grad[mask].sum(0)
    # ∇log SJ = ∇log det - sum of incident ∇log edge lengths.
    row, corner = np.unravel_index(np.argmin(q.corner_sj.round(9)), q.corner_sj.shape)
    moving = int(np.flatnonzero(mask[row])[0])
    edges = p[row, 1:]-p[row, :1]
    cof = np.cross(edges[[1, 2, 0]], edges[[2, 0, 1]])
    ascent = (cof[moving-1] if moving else -cof.sum(0))/q.determinant_lower[row]
    for j in range(4):
        if j != moving and corner in (j, moving):
            ray = p[row, moving]-p[row, j]
            ascent -= ray/(ray @ ray)
    ng, na = np.linalg.norm(g), np.linalg.norm(ascent)
    if min(ng, na) < 1e-10:
        return []
    bisector = ascent/na-g/ng
    directions = np.array([-g/ng, bisector])
    steps = (directions[:, None, :]*np.exp2(-np.arange(3, 11))[None, :, None]).reshape(-1, 3)
    trials = p[None]+mask[None, :, :, None]*steps[:, None, None, :]
    det = np.linalg.det(trials[:, :, 1:]-trials[:, :, :1])
    valid = (_SQRT2*det.min(1) > mu) & (steps @ g < 0)
    if not valid.any():
        return []
    q = element_quality("tet4", trials[valid].reshape(-1, 4, 3))
    energies = _cell_energy(q, q.determinant_lower*_SQRT2, mu, 24., .45, 1., .01, .002)
    energies = energies.reshape(-1, len(rows)).mean(1)+1e-4*(steps[valid]**2).sum(1)
    return [{v: mesh.points[v]+h*step} for step, e in zip(steps[valid], energies)
            if e <= value+1e-4*(g @ step)]


class _VolumeRanks:
    """Protect the seed size distribution of one material in the CAD profile.

    For each target rank k, a lower bound L and upper bound H hold exactly
    when count(d < L) < k <= count(d <= H). Maintain those integer counts
    with local deltas, including the change in k after a flip.
    """
    ranks = np.array([.01, .05, .50])

    def __init__(self, p, tolerance):
        self.n = len(p)
        self.h = _scale(p)
        det = np.sort(self._det(p))
        baseline = det[np.ceil(self.ranks*self.n).astype(int)-1]
        self.bounds = np.stack((baseline*(1-tolerance), baseline*(1+tolerance)))
        self.counts = self._counts(p)

    def _det(self, p):
        return np.linalg.det((p[:, 1:]-p[:, :1])/self.h)

    def _counts(self, p):
        d = self._det(p)[:, None]
        return np.stack(((d < self.bounds[0]).sum(0), (d <= self.bounds[1]).sum(0)))

    def accepts(self, old, new, *, commit=False):
        n = self.n+len(new)-len(old)
        counts = self.counts+self._counts(new)-self._counts(old)
        k = np.ceil(self.ranks*n)
        if np.any(counts[0] >= k) or np.any(counts[1] < k):
            return False
        if commit:
            self.n, self.counts = n, counts
        return True


class _Search:
    """A work unit tests one bounded link, face, insertion, or star solve."""

    def __init__(self, mesh, policy, max_work, charts, scope, targets, cancel):
        self.mesh, self.policy, self.charts = mesh, policy, charts
        self.scope, self.targets, self.cancel = scope, targets, cancel
        self.limit = max_work
        self.counts = dict.fromkeys(("work_units", "rollbacks", "flips_2_3", "flips_3_2",
                                     "flips_4_4", "ring_flips", "insertions", "untangled_cells"), 0)
        self.smoothed = set()
        self.volume_ranks = {}

    def spend(self, stop):
        _poll(self.cancel)
        if self.counts["work_units"] >= stop:
            return False
        self.counts["work_units"] += 1
        return True

    def inside(self, rows):
        return self.scope is None or _keys_of(self.mesh, rows) <= self.scope

    def seeds(self, *, reconstruct=False):
        m = self.mesh
        ids = (np.arange(len(m.tetrahedra)) if self.scope is None
               else np.array(sorted(m.cell_index[k] for k in self.scope)))
        q, bad, deficit = self.policy.measure(m.points[m.tetrahedra[ids]])
        candidates = np.flatnonzero(bad) if not reconstruct else np.arange(len(ids))
        if self.targets is not None:
            candidates = [i for i in candidates if tuple(sorted(m.tetrahedra[ids[i]])) in self.targets]
        # A stable canonical key resolves tied deficits before the budget cut.
        ranked = sorted((q.determinant_lower[i] > 0, -round(float(deficit[i]), 9),
                         int(m.region_ids[ids[i]]), tuple(sorted(m.tetrahedra[ids[i]].tolist())))
                        for i in candidates)
        return ranked[:self.limit]

    def batches(self, ranked, *, stars=False):
        m = self.mesh
        cavities, visited = [], set()
        for valid, deficit, region, key in ranked:
            if key not in m.cell_index:
                continue
            if stars:
                for v in key:
                    if v in visited or (v in m.locked_vertices and v not in self.charts):
                        continue
                    visited.add(v)
                    if self.inside(m.vertex_stars[v]):
                        cavities.append(m.cavity(m.vertex_stars[v], (valid, deficit, region), (v,)))
            else:
                cavities.append(m.cavity([m.cell_index[key]], (valid, deficit, region), key))
        return color_disjoint_cavities(cavities)

    def relocate(self, rows, free, tangled, stop):
        if not self.spend(stop):
            return
        m = self.mesh
        move, affected = _local_move(m, rows, free, self.charts, self.policy.local_h, tangled,
                                     48 if tangled else 6, self.cancel)
        moves = [move] if move else []
        if move and not tangled and self.policy.targets and free[0] not in self.charts:
            moves.extend(_star_steps(m, affected, free[0], self.policy.local_h))
        if moves and self.inside(affected):
            cells = m.tetrahedra[affected]
            old = m.points[cells]
            trials = np.stack([_moved(m.points, cells, move) for move in moves])
            guard = self.volume_ranks.get(m.region_ids[affected[0]])
            best = max(self.policy.improvements(old, trials, guard), key=lambda item: item[1], default=None)
            if best is not None:
                move = moves[best[0]]
                m.apply_transaction(moved_nodes=move, _chart_nodes=self.charts, cancel=self.cancel)
                if guard:
                    guard.accepts(old, trials[best[0]], commit=True)
                if tangled:
                    self.counts["untangled_cells"] += int(np.count_nonzero(
                        np.linalg.det(old[:, 1:]-old[:, :1]) <= 0))
                self.smoothed.update(move)
                return
        self.counts["rollbacks"] += 1

    def topology(self, key, seen, stop, flips, insert):
        m = self.mesh
        if key not in m.cell_index:
            return
        best = None
        for entity in (*combinations(key, 2), *combinations(key, 3)):
            if entity in seen:
                continue
            seen.add(entity)
            edge = len(entity) == 2
            if entity in (m.locked_edges if edge else m.locked_faces):
                continue
            rows = (m.edge_links[entity] if edge else tuple(u.cell for u in m.face_incidence[entity]))
            if not self.inside(rows) or len(rows) > 7:
                continue
            if not self.spend(stop):
                break
            old = m.points[m.tetrahedra[list(rows)]]
            guard = self.volume_ranks.get(m.region_ids[rows[0]])
            candidates = ()
            if flips:
                if edge:
                    candidates = m.propose_edge_ring_retriangulation(entity)
                else:
                    proposal = m.propose_flip_2_to_3(entity)
                    candidates = (proposal,) if proposal else ()
            if candidates:
                trials = m.points[np.stack([p.add_cells for p in candidates])]
                for i, gain in self.policy.improvements(old, trials, guard):
                    op = {2: "flips_2_3", 3: "flips_3_2", 4: "flips_4_4"}.get(len(rows), "ring_flips")
                    if best is None or gain > best[0]:
                        best = gain, candidates[i], op
            if best is None and insert and self.counts["insertions"] < 4 and self.spend(stop):
                vertices = np.unique(m.tetrahedra[list(rows)])
                origin = m.points[vertices[0]]
                center = origin+(m.points[vertices]-origin).mean(0)
                proposal = m.propose_interior_vertex_insertion(rows, center)
                if proposal:
                    trial = np.vstack((m.points, center))[proposal.add_cells]
                    for _, gain in self.policy.improvements(old, trial[None], guard):
                        best = gain, proposal, "insertions"
        if best is not None:
            _, proposal, op = best
            old_keys = _keys_of(m, proposal.remove_cells)
            old = m.points[m.tetrahedra[list(proposal.remove_cells)]]
            guard = self.volume_ranks.get(m.region_ids[proposal.remove_cells[0]])
            try:
                proposal.apply(m, cancel=self.cancel)
            except ValueError:
                self.counts["rollbacks"] += 1
                return
            if guard:
                guard.accepts(old, m.points[proposal.add_cells], commit=True)
            for selection in (self.scope, self.targets):
                if selection is not None:
                    selection.difference_update(old_keys)
                    selection.update(tuple(sorted(t)) for t in proposal.add_cells.tolist())
            self.counts[op] += 1
        else:
            self.counts["rollbacks"] += 1

    def run(self, flips, smoothing, insertion):
        m = self.mesh
        ranked = self.seeds(reconstruct=self.scope is not None)
        if smoothing and ranked and not ranked[0][0]:
            invalid = [m.cell_index[k] for valid, _, _, k in ranked if not valid]
            self.relocate(invalid, None, True, self.limit)
            ranked = self.seeds(reconstruct=self.scope is not None)
        for iteration in range(3):
            start, revision = self.counts["work_units"], m.revision
            if start >= self.limit:
                break
            if iteration:
                ranked = self.seeds(reconstruct=self.scope is not None)
            if not ranked:
                break
            # Reserve work for the coupled star pass, even in dense edge links.
            free_count = len(m.vertex_stars.keys()-(m.locked_vertices-self.charts.keys()))
            reserve = min((self.limit-start+2)//3, (3-iteration)*free_count)
            stop = max(start+1, self.limit-reserve) if smoothing else self.limit
            if flips or insertion:
                seen = set()
                for batch in self.batches(ranked):
                    if self.counts["work_units"] >= stop:
                        break
                    for c in batch:
                        self.topology(c.stable_key, seen, stop, flips, insertion)
            if smoothing:
                if m.revision != revision:
                    ranked = self.seeds(reconstruct=self.scope is not None)
                for batch in self.batches(ranked, stars=True):
                    if self.counts["work_units"] >= self.limit:
                        break
                    for c in batch:
                        v, = c.stable_key
                        self.relocate(list(m.vertex_stars[v]), [v], False, self.limit)
            if m.revision == revision:
                break


def optimize_complex(complex_or_mesh, *, criteria="general_linear", target_elements=None,
                     locked_entities=(), h_ref=None, chart_constraints=None, max_work=256,
                     allow_flips=True, allow_smoothing=True, allow_insertion=False, cancel=None,
                     targets=(.45, .65), preserve_volume_ranks=False, _scope=None):
    """Optimize a Tet4 mesh in place with cancellation-safe staged publication.

    Indices in selections are zero-based rows at entry. Lock a node by index,
    or a simplex by a tuple of its vertex indices. Set targets=None to rank
    only failures of the given criteria. QI summaries retain one-based IDs.
    """
    _poll(cancel)
    mesh = _mesh(complex_or_mesh)
    if type(max_work) is not int or max_work < 0:
        raise ValueError("Expected nonnegative work budget")
    if targets is not None and (len(targets) != 2 or not all(0 < t <= 1 for t in targets)):
        raise ValueError("Expected positive SJ and SICN targets")
    if not isinstance(criteria, QualityCriteria):
        criteria = criteria_preset(criteria)
    local_h = h_ref
    if h_ref is None:
        h_ref = _scale(mesh.points[mesh.tetrahedra])
    if not np.isfinite(h_ref) or h_ref <= 0:
        raise ValueError("Expected positive h_ref")
    before = _evaluation(mesh, h_ref, criteria)
    work, pinned = _staged(mesh, locked_entities)
    charts = {v: c for v, c in (chart_constraints or {}).items() if v not in pinned}
    selection = (None if target_elements is None else
                 _keys_of(mesh, _indices(target_elements, len(mesh.tetrahedra))))
    scope = None if _scope is None else _keys_of(mesh, _scope)
    policy = _Policy(criteria, h_ref, targets, before["metrics"]["sicn"]["min"],
                     before["metrics"]["sj"]["nearest_rank_median"], local_h)
    search = _Search(work, policy, max_work, charts, scope, selection, cancel)
    if preserve_volume_ranks:
        if charts or work.allow_tangled:
            raise ValueError("Volume ranks require a positive fixed skin")
        for label in np.unique(work.region_ids):
            rows = work.tetrahedra[work.region_ids == label]
            search.volume_ranks[label] = _VolumeRanks(work.points[rows], tolerance=.005)
    if max_work:
        search.run(allow_flips, allow_smoothing, allow_insertion)
    _poll(cancel)
    counts = search.counts
    changed = work.revision != mesh.revision
    if changed and scope is not None:
        old = mesh.tetrahedra[_scope]
        new = work.tetrahedra[sorted(work.cell_index[k] for k in scope)]
        if (_oriented_boundary(old) != _oriented_boundary(new)
                or next(policy.improvements(mesh.points[old], work.points[new][None]), None) is None):
            changed = False
            counts = {"work_units": counts["work_units"], "rollbacks": counts["rollbacks"]+1}
    after = before
    if changed:
        work.verify_skins()
        after = _evaluation(work, h_ref, criteria)
        counts["smoothed_nodes"] = len(search.smoothed)
        _poll(cancel)
        # User selection locks are scoped to this operation.
        work.locked_vertices, work.locked_edges, work.locked_faces = (
            mesh.locked_vertices, mesh.locked_edges, mesh.locked_faces)
        mesh.__dict__.update(vars(work))
    return OptimizationResult(mesh, before, after, **counts)


def fix_quality(complex_or_mesh, *, criteria="general_linear", target_elements=None,
                locked_entities=(), h_ref=None, chart_constraints=None, max_work=256,
                allow_flips=True, allow_smoothing=True, allow_insertion=False, cancel=None):
    """Use failing elements as seeds. Every trial includes the full affected neighborhood."""
    return optimize_complex(complex_or_mesh, criteria=criteria, target_elements=target_elements,
                            locked_entities=locked_entities, h_ref=h_ref, chart_constraints=chart_constraints,
                            max_work=max_work, allow_flips=allow_flips, allow_smoothing=allow_smoothing,
                            allow_insertion=allow_insertion, cancel=cancel, targets=None)


def reconstruct_cavity(complex_or_mesh, seed_elements, *, rings=1, criteria="general_linear",
                       locked_entities=(), h_ref=None, chart_constraints=None, max_work=128,
                       allow_insertion=True, cancel=None):
    """Reconstruct a face-connected material patch as one all-or-nothing operation."""
    _poll(cancel)
    mesh = _mesh(complex_or_mesh)
    seeds = _indices(seed_elements, len(mesh.tetrahedra))
    if type(rings) is not int or rings < 0 or not seeds or len(np.unique(mesh.region_ids[seeds])) != 1:
        raise ValueError("Expected seeds in one region and nonnegative integer rings")

    def neighbors(i):
        for face in mesh.tetrahedra[i, _FACES]:
            key = tuple(sorted(face))
            if key not in mesh.locked_faces:
                yield from (u.cell for u in mesh.face_incidence[key])

    patch = set(seeds)
    front = set(seeds)
    for _ in range(rings):
        _poll(cancel)
        front = {j for i in sorted(front) for j in neighbors(i)}-patch
        if not front:
            break
        patch.update(front)
    connected, stack = {seeds[0]}, [seeds[0]]
    while stack:
        for j in neighbors(stack.pop()):
            if j in patch and j not in connected:
                stack.append(j)
                connected.add(j)
    if patch != connected:
        raise ValueError("Expected a face-connected cavity")
    rows = sorted(patch)
    shell = _oriented_boundary(mesh.tetrahedra[rows])
    return optimize_complex(mesh, criteria=criteria, locked_entities=(*locked_entities, *shell),
                            h_ref=h_ref, chart_constraints=chart_constraints, max_work=max_work,
                            allow_insertion=allow_insertion, cancel=cancel, targets=None, _scope=rows)


def repair_schedule(*, topology, below, infeasible_fixed_facets, pending_topology=False):
    """Order compatibility operations without importing the SDK implementations."""
    if not topology:
        return ("joint",)
    moves = ("grade",) if infeasible_fixed_facets else ()
    if below >= 64:
        moves += ("batch",)
    moves += ("joint",)
    edits = ("three_to_two", "fill", "ring", "two_to_three")
    return edits+moves if pending_topology and below >= 64 else moves+edits


def _priority_groups(items):
    """Group normalized near-ties against a fixed anchor, never across a rounding cut.

    Use 1e-7 of a floor only for ordering. Admission always uses raw values.
    A fixed anchor prevents chains of near-ties from swallowing larger gaps.
    """
    anchor = None
    for score, key in sorted(items):
        if anchor is None or score-anchor > 1e-7:
            anchor = score
        yield anchor, key


def ranked_defects(cells, quality, floors):
    bad = np.flatnonzero(np.any((quality < floors) | (quality <= 0), axis=1))
    severity = (quality/np.where(floors > 0, floors, 1.)).min(1)
    ranked = _priority_groups((severity[i], (tuple(sorted(cells[i])), i)) for i in bad)
    return np.asarray([i for _, (_, i) in sorted(ranked)], dtype=np.int64)


def deficient_components(cells, quality, floors):
    """Largest deficient component first, then the worst normalized cell."""
    floors = np.asarray(floors)
    bad = ranked_defects(cells, quality, floors)
    groups = TetComplex.vertex_components(cells, bad)
    # Group order already breaks equal sizes by the first (worst) seed.
    return sorted(groups, key=lambda group: -len(group))


def star_batches(mesh, quality, floors, eligible, *, limit=None):
    """Color before solving. A coordinate edit writes one node and its incident cells."""
    severity = (quality/np.where(floors > 0, floors, 1.)).min(1)
    bad = np.flatnonzero(np.any((quality < floors) | (quality <= 0), axis=1))
    candidates = set(np.unique(mesh.tetrahedra[bad]).tolist()).intersection(eligible)
    ranked = sorted(_priority_groups((float(severity[list(mesh.vertex_stars[n])].min()), n)
                                     for n in candidates))
    return mesh.color_disjoint_cavities(
        Cavity(mesh.vertex_stars[n], (n,), (score,), (n,)) for score, n in ranked[:limit])


def inside_reference_ball(positions, reference, radius):
    """Enforce the *stored* displacement cap, even after rounding on translation."""
    result = np.array(positions, dtype=float, copy=True)
    delta = result-reference
    # A one-ULP change to an offset can disappear on addition. Shrink only
    # offending offsets, then freeze if no representable inward point was found.
    for margin in (1e-12, 1e-9, 1e-6):
        length = np.linalg.norm(result-reference, axis=1)
        outside = length > radius
        if not outside.any():
            return result
        directions = delta[outside]/np.linalg.norm(delta[outside], axis=1)[:, None]
        result[outside] = reference[outside]+directions*(radius*(1-margin))
    outside = np.linalg.norm(result-reference, axis=1) > radius
    result[outside] = reference[outside]
    return result


def maximin_trial(points, cells, nodes, floors, check, *, reference=None, boundary=(), radius=0.):
    """Try all five signed constraints per cell, with optional original-reference balls.

    A single frozen edge scale maps the complete patch to local coordinates.
    Variables are measured in h for interior nodes and radius/h for skin
    offsets. The Euclidean trust region rotates with the input.
    """
    from scipy.optimize import minimize

    h = _scale(points[cells])
    nodes = np.asarray(nodes)
    origin = points[nodes[0]]
    local = (points[cells]-origin)/h
    start = (points[nodes]-origin)/h
    base = start.copy()
    count = len(nodes)-len(boundary)
    scale = np.ones((len(nodes), 1))
    if len(boundary):
        base[count:] = (reference[boundary]-origin)/h
        scale[count:] = radius/h
    masks = [cells == v for v in nodes]
    target = np.asarray(floors)[[0, 0, 0, 0, 1]]
    weights = np.where(target > 0, target, 1.)

    def margins(flat):
        check()
        positions = base+scale*flat.reshape(-1, 3)
        for mask, position in zip(masks, positions):
            local[mask] = position
        q = tet_trial_quality(local, corners=True)
        return ((q-target)/weights).ravel()

    def constraints(z):
        d = z[:-1].reshape(-1, 3)
        limits = np.r_[np.full(count, 1.5**2), np.ones(len(boundary))]
        return np.r_[margins(z[:-1])-z[-1], limits-(d*d).sum(1)]

    x0 = ((start-base)/scale).ravel()
    result = minimize(lambda z: -z[-1], np.r_[x0, margins(x0).min()], method="SLSQP",
                      bounds=[(None, None)]*len(x0)+[(None, .03)],
                      constraints={"type": "ineq", "fun": constraints},
                      options={"maxiter": 120, "ftol": 1e-10})
    positions = origin+h*(base+scale*result.x[:-1].reshape(-1, 3))
    if len(boundary):
        positions[count:] = inside_reference_ball(positions[count:], reference[boundary], radius)
    return positions, int(result.nit), bool(result.success)


def interior_trial(points, cells, nodes, floors, check):
    """Untangle before a positive-domain solve. Recheck physical coordinates."""
    trial = points
    if _determinants(points, cells).min() <= 0:
        move = _solve_patch(points, cells, nodes, {}, None, True, 48, check)
        if move:
            trial = points.copy()
            trial[list(move)] = list(move.values())
    if _determinants(trial, cells).min() > 0:
        move = _solve_patch(trial, cells, nodes, {}, None, False, 12, check)
        positions = np.asarray([move.get(v, trial[v]) for v in nodes])
        if np.all(tet_trial_quality(_moved(points, cells, dict(zip(nodes, positions)))) > floors):
            return positions
    positions, _, _ = maximin_trial(points, cells, nodes, floors, check)
    if np.all(tet_trial_quality(_moved(points, cells, dict(zip(nodes, positions)))) > floors):
        return positions
    return None


def repair_interior_stars(mesh, floors, *, passes=1, max_cells=None, max_seeds=0,
                          max_nodes=1, check=lambda: None, report):
    """Compatibility schedule for fixed-skin seeds and volume-classified SDK stars."""
    tets = mesh.tetrahedra
    free = mesh.vertex_stars.keys()-mesh.locked_vertices
    quality = np.empty((len(tets), 2))
    for start in range(0, len(tets), 16384):
        rows = slice(start, start+16384)
        quality[rows] = tet_trial_quality(mesh.points[tets[rows]])
    report.update(single_trials=0, changes=[], coupled_trials=[], coupled_eligible_seed_count=0,
                  below_before=int(np.any((quality < floors) | (quality <= 0), axis=1).sum()))

    def commit(nodes, positions, method):
        check()
        old = mesh.points
        mesh.apply_transaction(moved_nodes=dict(zip(nodes, positions)))
        for n in nodes:
            report["changes"].append(dict(node=int(n), before=old[n].tolist(),
                                          after=mesh.points[n].tolist(), method=method))
        rows = mesh.star_rows(nodes)
        quality[rows] = tet_trial_quality(mesh.points[tets[rows]])

    for _ in range(passes):
        check()
        revision = mesh.revision
        for batch in star_batches(mesh, quality, floors, free, limit=32):
            for cavity in batch:
                check()
                rows = list(cavity.cells)
                if (max_cells is not None and len(rows) > max_cells) or np.all(quality[rows] > floors):
                    continue
                nodes = list(cavity.stable_key)
                report["single_trials"] += 1
                positions = interior_trial(mesh.points, tets[rows], nodes, floors, check)
                if positions is not None:
                    commit(nodes, positions, "single")
        if revision == mesh.revision:
            break
    if not max_seeds:
        return
    seeds = [i for i in ranked_defects(tets, quality, floors) if free.intersection(tets[i])]
    report["coupled_eligible_seed_count"] = len(seeds)
    for i in seeds[:max_seeds]:
        if np.all(quality[i] > floors):
            continue
        nodes = sorted(free.intersection(tets[i]))[:max_nodes]
        while len(nodes) <= max_nodes:
            check()
            rows = mesh.star_rows(nodes)
            if len(rows) > max_cells:
                break
            cells = tets[rows]
            positions, iterations, success = maximin_trial(mesh.points, cells, nodes, floors, check)
            q = tet_trial_quality(_moved(mesh.points, cells, dict(zip(nodes, positions))))/floors
            score = float(q.min())
            report["coupled_trials"].append(dict(nodes=list(map(int, nodes)), affected_tetrahedra=len(rows),
                                                  minimum_normalized_quality=score, iterations=iterations,
                                                  solver_success=success))
            if score > 1.:
                commit(nodes, positions, "coupled")
                break
            active = cells[q.min(1) <= score+.025]
            extra = free.intersection(active.ravel())-set(nodes)
            if not extra:
                break
            nodes.append(min(extra))


def _penalty(p, target):
    """Squared deficits and analytic derivative with respect to each Tet's XYZ."""
    q = tet_trial_quality(p, corners=True)
    deficit = np.minimum(q / target - 1., 0.)
    loss = .5 * np.sum(deficit ** 2)
    active = np.any(deficit < 0., axis=1)
    gradient = np.zeros_like(p)
    if not active.any():
        return loss, gradient
    a = p[active]
    w = (deficit / target)[active]
    edges = a[:, 1:] - a[:, :1]
    cof = np.cross(np.roll(edges, -1, axis=1), np.roll(edges, -2, axis=1))
    # Each corner denominator contains exactly the three incident edge lengths.
    delta = a[:, :, None] - a[:, None, :]
    length2 = np.sum(delta ** 2, axis=3)
    length2[:, np.arange(4), np.arange(4)] = 1.
    denom = np.sqrt(length2.prod(axis=2))
    partial = cof * np.sum(w[:, :4] / denom, axis=1)[:, None, None]
    weights = w[:, :4] * q[active, :4]
    g = -np.einsum('nij,nijk->nik', (weights[:, :, None] + weights[:, None, :]) / length2, delta)

    # ||cof(J)||² = (tr(G)² - tr(G²))/2 for G = JᵀJ. Evaluate the
    # norm itself from cross products to avoid cancellation near rank loss.
    jac = edges.transpose(0, 2, 1) @ _REFERENCE_INVERSE
    adj = np.cross(np.roll(jac, -1, axis=2), np.roll(jac, -2, axis=2), axis=1)
    f2 = np.sum(jac ** 2, axis=(1, 2), keepdims=True)
    c2 = np.sum(adj ** 2, axis=(1, 2), keepdims=True)
    dlog = jac / f2 + (f2 * jac - jac @ (jac.transpose(0, 2, 1) @ jac)) / c2
    ds = 3. * adj / np.sqrt(f2 * c2) - q[active, 4, None, None] * dlog
    partial += w[:, 4, None, None] * (_REFERENCE_INVERSE @ ds.transpose(0, 2, 1))
    g[:, 1:] += partial
    g[:, 0] -= partial.sum(axis=1)
    gradient[active] = g
    return loss, gradient


def _volume_gradient(tetrahedra):
    """Signed volume and Cartesian derivatives of every tetrahedron."""
    edges = tetrahedra[:, 1:] - tetrahedra[:, :1]
    dual = np.cross(np.roll(edges, -1, axis=1), np.roll(edges, -2, axis=1)) / 6
    gradient = np.concatenate((-dual.sum(1, keepdims=True), dual), axis=1)
    volume = np.sum(edges[:, 0] * dual[:, 0], axis=1)
    return volume, gradient


def coupled_trials(points, cells, nodes, charts, floors, check, volume_residual=None):
    from scipy.optimize import minimize

    # Detached trials may include an inverted insertion or unused storage.
    # Evaluate only the supplied cells and leave publication to their owner.
    nodes = np.asarray(nodes, dtype=np.int64)
    floors = np.asarray(floors)
    origin = points[nodes[0]]
    h = _scale(points[cells])
    local = (points[cells]-origin)/h
    baseline = local.copy()
    rows, corners = np.nonzero(np.isin(cells, nodes))
    indices = {n: i for i, n in enumerate(nodes)}
    owners = np.asarray([indices[n] for n in cells[rows, corners]])
    distances = np.linalg.norm(local[rows] - local[rows, corners, None], axis=2)
    distances[np.arange(len(rows)), corners] = np.inf
    radii = np.full(len(nodes), np.inf)
    np.minimum.at(radii, owners, distances.min(axis=1))
    bounds, specs = [], []
    for node, radius in zip(nodes, radii):
        chart = charts.get(node)
        start = len(bounds)
        if chart is None:
            scale = np.full(3, radius)
            bounds.extend([(None, None)] * 3)
        else:
            u = chart.project(points[node])
            try:
                y, jac = _frame(chart, u)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                return None
            if np.linalg.norm(y-points[node])/h > 1e-7:
                return None
            speed = np.linalg.norm(jac, axis=0)/h
            if not np.isfinite(speed).all() or np.any(speed <= 0):
                return None
            scale = radius / speed
            box = (chart.bounds - u[:, None]) / scale[:, None]
            if not np.isfinite(box).all() or np.any(box[:, 0] > 0) or np.any(box[:, 1] < 0):
                return None
            bounds.extend(np.clip(box, -.8, .8))
        specs.append((node, chart, slice(start, len(bounds)), scale))

    def unpack(x):
        params, derivatives, positions = {}, [], []
        for node, chart, where, scale in specs:
            step = x[where] * scale
            if chart is None:
                position, derivative = (points[node]-origin)/h + step, np.eye(3)
            else:
                params[node] = chart.project(points[node])+step
                position, jac = _frame(chart, params[node])
                position = ((position if step.any() else points[node])-origin)/h
                derivative = jac.T/h
            positions.append(position)
            derivatives.append(derivative * scale[:, None])
        return np.asarray(positions), params, derivatives

    target = floors[[0, 0, 0, 0, 1]] * 1.08
    initial = tet_trial_quality(local, corners=True)
    weakest = (initial / target).min(axis=1, keepdims=True)
    # Keep the full objective. In addition, a relative barrier prevents
    # nearly singular members from being sacrificed to improve their neighbors.
    weak = (weakest[:, 0] > 0) & (weakest[:, 0] < .1)
    barrier = target * (1.1 * weakest[weak])

    def objective(x):
        check()
        try:
            positions, _, derivatives = unpack(x)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return 1e30, np.zeros_like(x)
        local[rows, corners] = positions[owners]
        with np.errstate(all='ignore'):
            loss, gradient = _penalty(local, target)
            if weak.any():
                extra, derivative = _penalty(local[weak], barrier)
                loss += extra
                gradient[weak] += derivative
        total = np.zeros_like(positions)
        np.add.at(total, owners, gradient[rows, corners])
        grad = np.concatenate([d @ v for d, v in zip(derivatives, total)])
        if not np.isfinite(loss) or not np.isfinite(grad).all():
            return 1e30, np.zeros_like(x)
        return loss + 1e-6 * (x @ x), grad + 2e-6 * x

    def physical(positions, params):
        xyz = origin+h*positions
        for node, u in params.items():
            xyz[indices[node]] = charts[node].evaluate(u)
        return xyz, params

    def candidates():
        # Start with the shared open-barrier descent. Keep the analytic
        # threshold solve for narrow feasible sectors and volume correction.
        check()
        params = {}
        tangled = _determinants(points, cells).min() <= 0
        move = _solve_patch(points, cells, nodes, charts, h, tangled, 48 if tangled else 12,
                            check, uv_out=params)
        if move and params.keys() == charts.keys():
            positions = np.array([move.get(n, points[n]) for n in nodes])
            for n, u in params.items():
                positions[indices[n]] = charts[n].evaluate(u)
            yield positions, params
        result = minimize(objective, np.zeros(len(bounds)), jac=True, method='L-BFGS-B',
                          bounds=bounds, options={'maxiter': 100, 'ftol': 1e-13})
        for fraction in (1., .75, .5, .25, .125):
            try:
                positions, params, _ = unpack(result.x*fraction)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                continue
            yield physical(positions, params)
        # When all ordinary line-search steps fail, project the best
        # unconstrained step toward the previous signed volume. The full
        # CAD audit and the original error limit still decide acceptance.
        if not volume_residual or not any(n in charts for n in nodes):
            return
        x = result.x.copy()
        box = np.array([(-np.inf, np.inf) if lo is None else (lo, hi) for lo, hi in bounds])
        initial, _ = _volume_gradient(baseline)
        residual = volume_residual/h**3
        for _ in range(5):
            check()
            try:
                positions, params, derivatives = unpack(x)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                return
            local[rows, corners] = positions[owners]
            volume, gradient = _volume_gradient(local)
            delta = fsum(volume - initial)
            if abs(residual - delta) <= abs(residual):
                return
            total = np.zeros_like(positions)
            np.add.at(total, owners, gradient[rows, corners])
            grad = np.concatenate([d @ v for d, v in zip(derivatives, total)])
            norm2 = grad @ grad
            if not np.isfinite(norm2) or norm2 <= 0 or not np.isfinite(delta):
                return
            # Aim just inside the admissible interval, without crossing
            # the CAD target even for small nonzero residuals.
            target = np.copysign(min(abs(delta) / 8, abs(residual)), residual)
            x = np.clip(x + (target - delta) / norm2 * grad, box[:, 0], box[:, 1])
            try:
                positions, params, _ = unpack(x)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                return
            yield physical(positions, params)

    return candidates()


def star_improvement(old, trial, floors, *, independent=False):
    """Count reduction without new failures, retaining the caller's worst-score guard."""
    bad = np.any(old < floors, axis=1)
    low = np.any(trial < floors, axis=1)
    if not np.isfinite(trial).all() or np.any(trial <= 0) or np.any(low & ~bad):
        return 0
    if independent:
        if np.any(trial < np.minimum(old.min(0), floors)):
            return 0
    elif np.min(trial/floors) < np.min(old/floors):
        return 0
    return max(0, int(bad.sum()-low.sum()))


def _cross(t):
    return np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])


def _area_gradient(points, faces, normals, target):
    """Penalty for approaching a fold relative to an original oriented skin."""
    tri = points[faces]
    deficit = np.minimum((_cross(tri)*normals).sum(axis=1)/target - 1., 0.)
    active = deficit < 0
    grad = np.zeros_like(points)
    for i in range(3):
        side = tri[active, (i+1) % 3] - tri[active, (i+2) % 3]
        local = np.cross(side, normals[active]) * (deficit[active]/target[active])[:, None]
        np.add.at(grad, faces[active, i], local)
    return .5 * (deficit @ deficit), grad


def _contact_penalty(points, gradient, a, b, axes, targets, weight):
    """Separate all nine vertex projections per pair, accumulating shared nodes."""
    delta = points[a][:, :, None] - points[b][:, None, :]
    distances = np.einsum("nijk,nk->nij", delta, axes)
    deficit = np.minimum(distances - targets[:, None, None], 0.)
    np.add.at(gradient, a, deficit.sum(2)[:, :, None] * axes[:, None, :] * weight)
    np.add.at(gradient, b, -deficit.sum(1)[:, :, None] * axes[:, None, :] * weight)
    return .5 * (deficit * deficit).sum() * weight


def _sphere_step(origin, local, cells, faces, variables, boundary, radius, *, contacts=None):
    """Use the full ball on difficult stars and constrain projected areas."""
    from scipy.optimize import minimize
    variables = np.asarray(variables)
    if variables.dtype == bool:
        variables = np.flatnonzero(variables)
    physical, original = local, origin
    h = _scale(origin[cells])
    anchor = origin[cells[0, 0]]
    origin, local = (origin-anchor)/h, (local-anchor)/h
    if contacts is not None:
        a, b, axes, targets, weight = contacts
        contacts = a, b, axes, targets/h, weight*h**2
    radius_h = radius/h
    normals = _cross(origin[faces])
    area = np.linalg.norm(normals, axis=1)
    if np.any(area <= 0):
        raise ValueError("Cannot preserve a degenerate reference triangle")
    normals /= area[:, None]
    if contacts is None:
        limits = (.0258, .082)
        area_target = .14 * area
        margin = .99999
        options = {"maxiter": 350, "ftol": 1.e-14}
    else:
        limits = (.0256, .081)
        area_target = .06 * area
        margin = .999988
        options = {"maxiter": 1400, "ftol": 1.e-16, "gtol": 1.e-9}

    def objective(z):
        delta = z.reshape(-1, 3)
        length = np.linalg.norm(delta, axis=1)
        scale = np.ones(len(delta))
        if radius_h > 0:
            scale[boundary] = np.clip(length[boundary]/(radius_h*margin), 1., None)
        else:
            scale[boundary] = np.inf
        local[variables] = origin[variables] + delta/scale[:, None]
        loss, derivative = _penalty(local[cells], np.array([limits[0]]*4+[limits[1]]))
        grad = np.zeros_like(local)
        np.add.at(grad, cells, derivative)
        extra, derivative = _area_gradient(local, faces, normals, area_target)
        loss += extra
        grad += derivative
        if contacts is not None:
            loss += _contact_penalty(local, grad, *contacts)
        g = grad[variables]
        projected = (scale > 1.) & (length > 0)
        direction = delta[projected]/length[projected, None]
        g[projected] -= direction * (g[projected]*direction).sum(axis=1)[:, None]
        return loss, (g/scale[:, None]).ravel()

    initial = (local[variables]-origin[variables]).ravel()
    result = minimize(objective, initial, jac=True, method='L-BFGS-B', options=options)
    objective(result.x)
    physical[variables] = anchor+h*local[variables]
    constrained = variables[boundary]
    physical[constrained] = inside_reference_ball(physical[constrained], original[constrained], radius)
