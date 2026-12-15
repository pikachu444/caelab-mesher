"""Propose bounded Tet4 smoothing. Unverified coordinates must stay private."""

import numpy as np

from .linear_skin_guard import (
    changed_skin_nonadjacent_clearance,
    triangle_separating_axis,
)
from .tet_optimizer import _area_gradient, _contact_penalty, _cross, _sphere_step
from .tet_seed_smoothing import tet_quality
from .tet_tolerance_repair import _inside_reference_ball
from .tet_topology_repair import _connectivity, _quality_and_volume

FLOORS = np.array([.025, .08])


def propose(points, tet, skin, frozen, radius):
    """Optimize complete stars, then revisit residuals and their one-ring.

    Keep CAD vertices fixed. The caller must also check the original trims,
    CAD distances, normals, oriented topology, intersections and output bytes.
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('An explicit positive displacement limit is required')
    q, _ = _quality_and_volume(points, tet)
    x = points.copy()
    boundary = np.zeros(len(points), bool)
    boundary[skin] = True
    normals = _cross(points[skin])
    history = []
    for step in range(8):
        weak = (q < FLOORS).any(axis=1)
        flipped = (normals*_cross(x[skin])).sum(axis=1) <= 0
        status = {"deficient": int(weak.sum()), "reversed": int(flipped.sum())}
        if not weak.any() and not flipped.any():
            history.append(status)
            break
        active = np.zeros(len(points), bool)
        active[tet[weak]] = True
        active[skin[flipped]] = True
        if step:
            active[tet[active[tet].any(axis=1)]] = True
        active[frozen] = False
        if not active.any() or (len(history) >= 2 and history[-2:] == [status, status]):
            history.append(status)
            break
        history.append(status)
        rows = active[tet].any(axis=1)
        ids, local = np.unique(tet[rows], return_inverse=True)
        cells = np.ascontiguousarray(local.reshape(-1, 4), dtype=np.int32)
        variables = np.flatnonzero(active[ids])
        moving = ids[variables]
        xyz = x[ids]
        faces = np.searchsorted(ids, skin[active[skin].any(axis=1)])
        _sphere_step(points[ids], xyz, cells, faces, variables, boundary[moving], radius)
        x[moving] = xyz[variables]
        q[rows] = tet_quality(xyz[cells])
    changed = boundary & np.any(x != points, axis=1)
    x[changed] = _inside_reference_ball(x[changed], points[changed], radius)
    if not np.array_equal(x[frozen], points[frozen]):
        raise ValueError('A protected CAD vertex moved')
    return x, history


def _contact_step(reference, xyz, tet, skin, frozen, boundary, radius, pairs, first):
    """Optimize the full stars of the contact vertices and their neighbors."""
    triangles = skin[np.array(sorted(pairs))]
    active = np.zeros(len(xyz), bool)
    active[triangles] = True
    active[tet[active[tet].any(axis=1)]] = True
    active[frozen] = False
    rows = active[tet].any(axis=1)
    if not rows.any():
        raise ValueError("No movable stars at nonadjacent skin contact")
    patches = skin[active[skin].any(axis=1)]
    # One side of the pair can be entirely frozen, with no active stars.
    ids = np.unique(np.concatenate((tet[rows].ravel(), triangles.ravel(), patches.ravel())))
    cells = np.searchsorted(ids, tet[rows]).astype(np.int32)
    faces = np.searchsorted(ids, patches)
    free = active[ids]
    on_skin = boundary[ids][free]
    origin, local = reference[ids], xyz[ids]
    a, b = np.searchsorted(ids, triangles).transpose(1, 0, 2)
    # Start with the original separation direction. Subsequent linearizations
    # use the latest geometry, retaining constraints for previously found pairs.
    base = origin if first else local
    gaps, axes = zip(*(triangle_separating_axis(base[i], base[j]) for i, j in zip(a, b)))
    # Both the requested gap and the loss normalization scale with the
    # displacement budget. Acceptance still uses the original SAT epsilon.
    targets = np.clip(np.asarray(gaps) * .15, radius * .0004, radius * .016)
    contacts = a, b, np.asarray(axes), targets, (2.5 / radius)**2
    _sphere_step(origin, local, cells, faces, free, on_skin, radius, contacts=contacts)
    xyz[ids[free]] = local[free]
    moved = ids[free][on_skin]
    xyz[moved] = _inside_reference_ball(xyz[moved], reference[moved], radius)
    return rows


def separate_skin(reference, trial, tet, skin, frozen, radius, *, changed_nodes=None):
    """Jointly separate changed Tri3s and preserve every Tet4 quality floor.

    The inputs have the same topology. Additional changed_nodes mark triangles
    affected by earlier CAD relocation or remeshing even at zero displacement.
    Only final positions of nonadjacent linear triangles are checked here.
    The caller still owns CAD distance, trim, normal and saved-mesh validation.
    """
    reference = np.asarray(reference, dtype=float)
    xyz = np.array(trial, dtype=float, copy=True)
    if (reference.ndim != 2 or reference.shape[1] != 3 or xyz.shape != reference.shape
            or not np.isfinite(reference).all() or not np.isfinite(xyz).all()
            or not np.isfinite(radius) or radius <= 0.):
        raise ValueError("Expected finite, paired 3D points and a positive displacement limit")
    tet = _connectivity(tet, 4, len(xyz), "Tet4")
    skin = _connectivity(skin, 3, len(xyz), "Tri3")
    frozen = np.asarray(frozen)
    if frozen.ndim != 1 or (frozen.size and frozen.dtype.kind not in "iu"):
        raise ValueError("Invalid protected node indices")
    if frozen.size and (frozen.min() < 0 or frozen.max() >= len(xyz)):
        raise ValueError("Invalid protected node indices")
    frozen = frozen.astype(np.intp)
    changed = np.any(reference != xyz, axis=1)
    if changed_nodes is not None:
        extra = np.asarray(changed_nodes)
        if extra.shape != changed.shape or extra.dtype != bool:
            raise ValueError("Expected a boolean changed-node mask")
        changed |= extra
    boundary = np.zeros(len(xyz), bool)
    boundary[skin] = True
    normals = _cross(reference[skin])
    q, _ = _quality_and_volume(xyz, tet)
    pairs, history = set(), []
    for step in range(16):
        if not np.array_equal(reference[frozen], xyz[frozen]):
            raise ValueError("Protected node moved during skin repair")
        if np.any(np.linalg.norm(xyz[boundary] - reference[boundary], axis=1) > radius):
            raise ValueError("Skin displacement exceeds the requested tolerance")
        changed |= np.any(xyz != reference, axis=1)
        report = changed_skin_nonadjacent_clearance(
            None, xyz, skin, changed_nodes=changed, collect_all=True)
        contacts = report["possible_intersections"]
        pairs.update(map(tuple, contacts))
        deficient = int(np.count_nonzero((q < FLOORS).any(axis=1)))
        aligned = (normals * _cross(xyz[skin])).sum(axis=1)
        reversed_faces = int(np.count_nonzero(~(aligned > 0.)))
        history.append({"contacts": len(contacts), "deficient": deficient, "reversed": reversed_faces,
                        "minimum_separating_gap": report.get("minimum_separating_gap")})
        if not contacts and not deficient and not reversed_faces:
            return xyz, history
        if not pairs or step == 15:
            break
        rows = _contact_step(reference, xyz, tet, skin, frozen, boundary, radius, pairs, step == 0)
        q[rows], _ = _quality_and_volume(xyz, tet[rows])
    raise ValueError("Cannot separate skin within the area and Tet quality limits", history)
