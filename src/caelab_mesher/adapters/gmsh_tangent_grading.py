"""Discretize touching circular trims on a failing planar face before bounded repair."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import math
import numpy as np


def tangent_groups(model, tolerance):
    """Find same-ray pairs at shared CAD vertices and their quadratic separation."""
    groups = {}
    for _, surface in model.getEntities(2):
        if model.getType(2, surface) != 'Plane':
            continue
        incident = defaultdict(dict)
        for _, tag in model.getBoundary([(2, surface)], combined=False, oriented=False):
            if model.getType(1, tag) not in ('Circle', 'Line'):
                continue
            ends = model.getBoundary([(1, tag)], combined=False, oriented=False)
            if len(ends) != 2 or ends[0] == ends[1]:
                continue
            bounds = model.getParametrizationBounds(1, tag)
            for u, sign in zip(bounds, (1, -1)):
                point = model.getValue(1, tag, u)
                dist, vertex = min((np.linalg.norm(point - model.getValue(*key, [])), key[1]) for key in ends)
                # STEP trims can stop short of the common topological vertex.
                # Only use this sizing hint inside the caller's movement budget.
                if dist > tolerance:
                    continue
                velocity = model.getDerivative(1, tag, u)
                speed = np.linalg.norm(velocity)
                if not np.isfinite(speed) or speed <= 0:
                    continue
                ray = sign * velocity / speed
                accel = model.getSecondDerivative(1, tag, u)
                curvature = (accel - (ray @ accel) * ray) / speed**2
                norm = np.linalg.norm(curvature)
                if norm:
                    curvature *= model.getCurvature(1, tag, u)[0] / norm
                incident[vertex][tag] = ray, curvature
        for vertex, arcs in incident.items():
            for a, b in combinations(sorted(arcs), 2):
                u, first = arcs[a]
                v, second = arcs[b]
                # Taylor expansion in arc length: gap(s) ~ |k1-k2| s² / 2.
                coefficient = float(np.linalg.norm(first-second) / 2)
                if (np.linalg.norm(u-v) < 1e-6 and math.isfinite(coefficient) and coefficient > 0):
                    group = groups.setdefault(vertex, dict(curves=set(), coefficient=coefficient))
                    group['curves'].update((a, b))
                    group['coefficient'] = min(coefficient, group['coefficient'])
    return [dict(vertex=v, curves=sorted(g['curves']), coefficient=g['coefficient'])
            for v, g in sorted(groups.items())]


def install_field(model, groups, maximum, tolerance):
    """The diameter of two displacement balls supplies the near-tip width scale."""
    if not groups or not 0 < tolerance < maximum or not math.isfinite(maximum):
        raise ValueError("Expected a tangent junction and a positive tolerance smaller than the target")
    field = model.mesh.field
    fields = []
    for group in groups:
        x, y, z = model.getValue(0, group['vertex'], [])
        distance = field.add('Distance')
        field.setNumbers(distance, 'CurvesList', group['curves'])
        sampling = max(model.occ.getMass(1, curve) for curve in group['curves'])
        base = max(12 * tolerance, maximum / 128)
        field.setNumber(distance, 'Sampling', min(4096, max(32, math.ceil(4*sampling/base))))
        expr = field.add('MathEval')
        squared = f'((x-({x}))^2+(y-({y}))^2+(z-({z}))^2)'
        field.setString(expr, 'F', f'{base}+{6*group["coefficient"]}*{squared}+0.35*F{distance}')
        fields.append(expr)
    if len(fields) == 1:
        background = fields[0]
    else:
        background = field.add('Min')
        field.setNumbers(background, 'FieldsList', fields)
    field.setAsBackgroundMesh(background)


def retry(gmsh, source, directory, maximum, tolerance, groups):
    """Create an independently audited parametric seed and a separately bound proposal."""
    from .gmsh_joint_repair import _load, _measure, _save
    from .gmsh_envelope import publish
    from .pyramid_free_mesh import _indexed_mesh
    from .pyramid_free_provenance import digest
    from .pyramid_free_stream import atomic_json
    from ..reconstruction.tet_envelope import propose

    fingerprint = digest(source)
    model = _load(gmsh, source)
    if tangent_groups(model, tolerance) != groups:
        raise ValueError('Inconsistent tangent geometry after CAD reload')
    # Leave additional resolution for transitions between narrow bands and bulk.
    settings = dict(MeshSizeMax=.75*maximum, MeshSizeMin=0., MeshSizeExtendFromBoundary=1,
                    MeshSizeFromCurvature=12, Algorithm=6, Algorithm3D=1, Optimize=1,
                    OptimizeNetgen=0, MaxRetries=4, SaveAll=1, SaveParametric=1, Binary=1,
                    MshFileVersion=4.1)
    for name, value in settings.items():
        gmsh.option.setNumber("Mesh." + name, value)
    install_field(model, groups, maximum, tolerance)
    model.mesh.generate(3)
    reference = _save(gmsh, source, directory/'reference.msh', _measure(model), {})
    points, blocks = _indexed_mesh(model)
    solid, = model.getEntities(3)
    skin = np.vstack([rows for (d, _), rows in blocks.items() if d == 2])
    fixed = np.unique(np.concatenate([rows.ravel() for (d, _), rows in blocks.items() if d == 0]))
    candidate, history = propose(points, blocks[solid], skin, fixed, tolerance)
    proposal = directory/'proposal.npy'
    np.save(proposal, candidate, allow_pickle=False)
    record = dict(binding=dict(source=fingerprint, seed=reference['sha256'], tolerance_mm=tolerance),
                  reference=reference, proposal=digest(proposal), relocated=0, relocated_rows=[],
                  groups=groups, settings=settings, history=history)
    atomic_json(directory/'reference.json', record)
    return publish(gmsh, source, directory, record)
