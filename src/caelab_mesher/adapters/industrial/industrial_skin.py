"""Local linearization and constrained surface recovery on the loaded OCC model.

All decisions use the input CAD or its current discretization. These are
proposals only. The driver checks every wire, the oriented Tet complex, CAD
normals, classification, UV and volume independently after generation.
"""
from __future__ import annotations

import math

import numpy as np


def _edges(model, face):
    return [e for _, e in model.getBoundary([(2, face)], combined=False)]


def steer_curves(model, size):
    """Use chordal resolution on thin bends and pinched B-spline trims."""
    counts = {}
    for _, face in model.getEntities(2):
        kind = model.getType(2, face)
        if kind == "BSpline surface":
            edges = _edges(model, face)
            if len(edges) == 4 and len(set(edges)) == 4:
                lengths = [model.occ.getMass(1, e) for e in edges]
                area = model.occ.getMass(2, face)
                if 0 < area < .025 * max(lengths)**2:
                    for e, length in zip(edges, lengths):
                        if model.getType(1, e) == "BSpline" and length >= .5 * max(lengths):
                            intervals = math.ceil(length / min(size, 1.25 * math.sqrt(area)))
                            counts[e] = max(counts.get(e, 0), intervals + 1)
            if len(edges) != 3 or len(set(edges)) != 3:
                continue
            if any(model.getType(1, e) != "BSpline" for e in edges):
                continue
            longest = max(model.occ.getMass(1, e) for e in edges)
            if longest <= size and model.occ.getMass(2, face) < .05 * longest**2:
                # Try one triangle before refining an acute trim whose spline
                # endpoints may differ from the sewn OCC vertices.
                for edge in edges:
                    counts[edge] = max(counts.get(edge, 0), 2)
        if kind != "Torus":
            continue
        lo, hi = model.getParametrizationBounds(2, face)
        curvature = abs(model.getCurvature(2, face, (lo + hi) / 2)[0])
        if not curvature:
            continue
        for edge in _edges(model, face):
            if model.getType(1, edge) != "Circle":
                continue
            a, b = model.getParametrizationBounds(1, edge)
            radius = 1 / model.getCurvature(1, edge, (a + b) / 2)[0]
            if radius * curvature < 5:
                continue
            # Limit circular sagitta relative to the transverse curvature radius.
            length = min(size, 2 * math.sqrt(.16 * radius / curvature))
            points = math.ceil(model.occ.getMass(1, edge) / length) + 1
            counts[edge] = max(counts.get(edge, 0), points)
    for edge, count in counts.items():
        model.mesh.setTransfiniteCurve(edge, count)
    return len(counts)


def grade_strips(model, size, aspect):
    """Limit the pitch of long analytic edges after native 1D sampling.

    Only straight lines and circles have constant parameter speed and
    curvature here. Keep the existing sampling on splines and ellipses,
    where uniform intervals can lose native refinement near a tight bend.
    """
    from types import SimpleNamespace

    from .graded_industrial_tet import _plan

    lengths, counts, proposals = _plan(model, SimpleNamespace(
        size=size, aspect=aspect, fraction=.05))
    refined = {}
    for edge, pitch in proposals.items():
        if model.getType(1, edge) in ("Line", "Circle"):
            segments = math.ceil(lengths[edge] / pitch)
            if segments > counts[edge]:
                model.mesh.setTransfiniteCurve(edge, segments + 1)
                refined[edge] = segments
    return refined


def _loop(model, face):
    links = {}
    for _, edge in model.getBoundary([(2, face)], combined=False, oriented=True):
        segments = model.mesh.getElementsByType(1, abs(edge))[1].reshape(-1, 2)
        for first, last in segments if edge > 0 else segments[:, ::-1]:
            if first in links or first == last:
                raise ValueError("Branching or degenerate CAD boundary")
            links[first] = last
    if not 3 <= len(links) <= 64:
        raise ValueError("Recovery requires a small, closed CAD wire")
    ids = [min(links)]
    while links:
        if ids[-1] not in links:
            raise ValueError("Expected a single simple CAD wire")
        ids.append(links.pop(ids[-1]))
    if ids.pop() != ids[0]:
        raise ValueError("CAD boundary is open")
    return np.array(ids)


def _triangulate(xyz, uv, normal):
    """Maximize the weakest projected area / squared-perimeter scale.

    A subproblem spans one contiguous wire interval. Its root triangle
    decomposes the interval into two smaller intervals without new vertices.
    """
    uv = uv - uv.mean(axis=0)
    winding = np.sign(np.sum(uv[:, 0] * np.roll(uv[:, 1], -1)
                             - uv[:, 1] * np.roll(uv[:, 0], -1)))
    n = len(xyz)
    best = {(i, i + 1): (1., []) for i in range(n - 1)}
    for span in range(2, n):
        for i in range(n - span):
            j = i + span
            for k in range(i + 1, j):
                if (i, k) not in best or (k, j) not in best:
                    continue
                if np.linalg.det(uv[[k, j]] - uv[i]) * winding <= 0:
                    continue
                t = xyz[[i, k, j]]
                area = np.dot(np.cross(t[1] - t[0], t[2] - t[0]), normal(t.mean(axis=0)))
                if not np.isfinite(area) or area <= 0:
                    continue
                left, right = best[i, k], best[k, j]
                score = min(area / np.sum((t - np.roll(t, 1, axis=0))**2), left[0], right[0])
                if score > best.get((i, j), (0.,))[0]:
                    best[i, j] = score, left[1] + right[1] + [(i, k, j)]
    if (0, n - 1) not in best:
        raise ValueError("No outward triangulation of the original wire")
    return np.array(best[0, n - 1][1])


def fill_missing(model):
    recovered = []
    for _, face in model.getEntities(2):
        if len(model.mesh.getElementsByType(2, face)[0]):
            continue
        ids = _loop(model, face)
        xyz = np.array([model.mesh.getNode(int(i))[0] for i in ids])
        uv = model.getParametrization(2, face, xyz.ravel()).reshape(-1, 2)

        def normal(point):
            return model.getNormal(face, model.getParametrization(2, face, point))

        triangles = _triangulate(xyz, uv, normal)
        model.mesh.addElementsByType(face, 2, [], ids[triangles].ravel())
        recovered.append(face)
    return recovered


class _NoSupport(ValueError):
    """The current planar triangle admits no sampled corner support."""


def _support_point(model, face, vertices):
    """Resolve a corner piercing the adjacent planar chord.

    Search a graded grid near the displaced endpoint. Every child must
    present its outward side to the opposite corner, and the new UV must
    lie on the original trimmed plane. No original node is moved.
    """
    a, t, b, opposite = vertices
    center = model.getParametrization(2, face, (a + t + b) / 3)
    normal = model.getNormal(face, center)
    uv = model.getParametrization(2, face, vertices.ravel())
    projected = model.getValue(2, face, uv).reshape(-1, 3)
    offsets = (vertices - projected) @ normal
    if (offsets[3] <= 0 or max(offsets[:3]) <= offsets[3]
            or np.cross(t - a, b - a) @ (opposite - a) >= 0):
        return None
    x = a if offsets[0] > offsets[2] else b
    u, v = np.meshgrid(2.**np.linspace(-11, -2, 48), 2.**np.linspace(-11, -2, 180))
    samples = x + (a + b - 2 * x) * u.ravel()[:, None] + (t - x) * v.ravel()[:, None]
    uv = model.getParametrization(2, face, samples.ravel()).reshape(-1, 2)
    q = model.getValue(2, face, uv.ravel()).reshape(-1, 3)
    scores = np.minimum.reduce([np.cross(q - a, b - a) @ (opposite - a),
                                np.cross(t - a, q - a) @ (opposite - a),
                                np.cross(b - t, q - t) @ (opposite - t)])
    for i in np.argsort(-scores):
        if scores[i] <= 0:
            break
        if model.isInside(2, face, uv[i], True):
            return q[i], uv[i]
    raise _NoSupport("No admissible supporting point inside planar trim")


def _flip_support(model, face, cells, row, a, t, b, opposite):
    """Try the other diagonal in either strictly convex adjacent quadrilateral."""
    xyz = {i: model.mesh.getNode(int(i))[0] for i in (a, t, b)}
    uv = model.getParametrization(2, face, xyz[t])
    normal = model.getNormal(face, uv)
    for u, v, end in ((a, t, b), (t, b, a)):
        rows = np.flatnonzero((cells == u).any(axis=1) & (cells == v).any(axis=1))
        if len(rows) != 2 or row not in rows:
            continue
        other, = rows[rows != row]
        ring = np.roll(cells[other], -np.flatnonzero(cells[other] == v)[0])
        if ring[1] != u:
            continue
        r = ring[2]
        if np.any((cells == r).any(axis=1) & (cells == end).any(axis=1)):
            continue
        xyz[r] = model.mesh.getNode(int(r))[0]
        outer = (r, t, b) if u == a else (a, t, r)
        tris = np.array([[xyz[i] for i in tri] for tri in
                         ((a, t, b), ring, (a, r, b), outer)])
        if not np.all(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]) @ normal > 0):
            continue
        try:
            point = _support_point(model, face, np.vstack((tris[2], opposite)))
        except _NoSupport:
            continue
        if point is not None:
            return r, point, other, list(outer)
    raise _NoSupport("No admissible supporting point after adjacent planar flips")


def resolve_corners(model):
    inserted = []
    mesh = model.mesh
    for _, face in model.getEntities(2):
        triangle = mesh.getElementsByType(2, face)[1]
        if len(triangle) != 3:
            continue
        for edge in _edges(model, face):
            adjacent = [int(f) for f in model.getAdjacencies(1, edge)[0] if f != face]
            if len(adjacent) != 1 or model.getType(2, adjacent[0]) != "Plane":
                continue
            plane = adjacent[0]
            segment = mesh.getElementsByType(1, edge)[1]
            if len(segment) != 2:
                continue
            tags, flat = mesh.getElementsByType(2, plane)
            cells = flat.reshape(-1, 3)
            common = np.isin(cells, segment)
            rows = np.flatnonzero(common.sum(axis=1) == 2)
            if len(rows) != 1:
                continue
            row = rows[0]
            a, t, b = np.roll(cells[row], 1 - np.flatnonzero(~common[row])[0])
            c, = set(triangle) - set(segment)
            xyz = np.array([mesh.getNode(int(i))[0] for i in (a, t, b, c)])
            removed = [tags[row]]
            outer = []
            try:
                point = _support_point(model, plane, xyz)
            except _NoSupport:
                t, point, other, outer = _flip_support(model, plane, cells, row, a, t, b, xyz[3])
                removed.append(tags[other])
            if point is None:
                continue
            new = mesh.getMaxNodeTag() + 1
            mesh.addNodes(2, plane, [new], *point)
            mesh.removeElements(2, plane, removed)
            mesh.addElementsByType(plane, 2, [], [a, t, new, t, b, new, b, a, new, *outer])
            inserted.append(plane)
    return inserted


def _boundary_signs(sides, skin, *, connected_size=None):
    """Match the singleton Tet faces to skin rows, in skin order."""
    from caelab_mesher.reconstruction.tet_topology_repair import _skin_incidence

    return _skin_incidence(sides, skin, connected_size)[2]


def orient_and_diagnose(model):
    """Adopt whole-face orientation from verified Tet incidence. Never flip a cell."""
    from caelab_mesher.adapters.pyramid_free_mesh import _indexed_mesh
    from caelab_mesher.reconstruction.tet_topology_repair import (
        _FACES, _cell_order, _parity, _quality_and_volume,
    )

    solid, = model.getEntities(3)
    points, blocks = _indexed_mesh(model)
    tets = blocks[solid]
    _cell_order(tets)
    quality, volume = _quality_and_volume(points, tets)
    faces = model.getEntities(2)
    skin = np.vstack([blocks[key] for key in faces])
    signs = _boundary_signs(tets[:, _FACES].reshape(-1, 3), skin, connected_size=len(tets))
    wrong = signs != _parity(skin)
    reverse = []
    start = 0
    for _, face in faces:
        end = start + len(blocks[2, face])
        if wrong[start:end].any():
            if not wrong[start:end].all():
                raise ValueError("Mixed orientation on a CAD face")
            reverse.append(face)
        start = end
    skin[wrong] = skin[wrong, ::-1]
    # Only whole faces were reversed. All vertex sets and their incidence
    # are unchanged, so compare against the verified singleton orientation.
    if not np.array_equal(signs, _parity(skin)):
        raise ValueError("Supplied triangular skin is not outward")
    for face in reverse:
        model.mesh.reverseElements(model.mesh.getElementsByType(2, face)[0])
    return dict(reversed_faces=reverse, tets=len(tets), triangles=len(skin),
                volume_error=float(abs(volume.sum() / model.occ.getMass(*solid) - 1.)),
                min_sj=float(quality[:, 0].min()), min_sicn=float(quality[:, 1].min()),
                below=int(np.any(quality < [.025, .08], axis=1).sum()))


def candidate_geometry(model, record, original):
    """Measure actual nonvertex nodes on candidate patches against original CAD."""
    from .industrial_ruled import node_distances

    if len(model.getEntities(2)) != record["faces"]:
        raise ValueError("Candidate face inventory changed")
    limit = record.get("requested_tolerance_mm", .025)
    if not 0 < limit <= .025:
        raise ValueError("Invalid ruling limit")
    sampled = 0.
    for patch in record["patches"]:
        for direction in ("source_to_candidate", "candidate_to_source"):
            distance = patch[direction]["max_mm"]
            sampled = max(sampled, distance)
            if not math.isfinite(distance) or not 0 <= distance <= limit:
                raise ValueError(f"Candidate exceeds the {limit} mm sampled deviation limit")
    count, chord, face = node_distances(model, original, record)
    return dict(exact_original_geometry=False, original_cad_vertices_unchanged=True,
                requested_tolerance_mm=limit, changed_boundary_nodes_count=count,
                maximum_boundary_displacement_mm=max(chord, face, sampled),
                maximum_sampled_trim_distance_mm=sampled,
                maximum_changed_node_curve_distance_mm=chord,
                maximum_changed_node_face_distance_mm=face,
                distance_basis="max_of_bidirectional_trim_samples_and_changed_node_distances",
                original_sha256=record["original_sha256"],
                candidate_sha256=record["candidate_sha256"])


def save_candidate(gmsh, source, path, expected, provenance):
    """Like _save, but the exact-CAD loader must reject the resulting seed."""
    import os
    from caelab_mesher.adapters.gmsh_joint_repair import _load, _measure, _snapshot
    from caelab_mesher.adapters.pyramid_free_provenance import (
        bind_gmsh_seed, digest, read_seed_geometry_provenance, validate_seed_source,
    )

    pending = path.with_suffix(".pending.msh")
    before = _snapshot(gmsh.model)
    gmsh.write(str(pending))
    bind_gmsh_seed(pending, source, geometry_provenance=provenance)
    validate_seed_source(pending, source)
    if read_seed_geometry_provenance(pending) != provenance:
        raise ValueError("Lost candidate geometry provenance")
    model = _load(gmsh, source)
    gmsh.merge(str(pending))
    after = _snapshot(model)
    if before.keys() != after.keys() or any(not np.array_equal(before[k], after[k]) for k in before):
        raise ValueError("Candidate mesh changed on readback")
    if _measure(model) != expected:
        raise ValueError("Candidate audit changed on readback")
    with pending.open("rb") as stream:
        os.fsync(stream.fileno())
    pending.replace(path)
    return dict(path=path.name, sha256=digest(path), audit=expected, geometry=provenance)


def smooth_interior(model, before, *, seconds=45.):
    """Move volume nodes only. Keep the original or corrected boundary immutable."""
    from time import monotonic
    from caelab_mesher.adapters.gmsh_joint_repair import _measure
    from caelab_mesher.adapters.pyramid_free_mesh import _indexed_mesh
    from caelab_mesher.reconstruction.tet_batch_repair import batch_proposal

    start = monotonic()
    solid, = model.getEntities(3)
    points, blocks = _indexed_mesh(model)
    surface = np.vstack([rows for key, rows in blocks.items() if key[0] == 2])
    ids = np.sort(model.mesh.getNodes()[0])
    volume = model.occ.getMass(*solid)
    current = before
    steps = []
    bad = set()
    _measure(model, bad_keys=bad)
    for _ in range(3):
        try:
            new, _, stats = batch_proposal(points, blocks[solid], surface, {}, volume,
                                           deadline=start+seconds, validate_skin=None)
        except TimeoutError:
            break
        moved = np.flatnonzero(np.any(new != points, axis=1))
        if not len(moved):
            break
        if not np.isin(ids[moved], model.mesh.getNodes(*solid)[0]).all():
            raise ValueError("Interior smoother changed boundary coordinates")
        for i in moved:
            model.mesh.setNode(int(ids[i]), new[i], [])
        proposed = set()
        measured = _measure(model, bad_keys=proposed)
        if (not proposed < bad or measured["min_sj"] < min(.025, current["min_sj"])
                or measured["min_sicn"] < min(.08, current["min_sicn"])
                or measured["min_native_sicn"] < min(.08, current["min_native_sicn"])
                or not math.isclose(stats["volume_before"], stats["volume_after"],
                                    rel_tol=1.e-12, abs_tol=0.)):
            for i in moved:
                model.mesh.setNode(int(ids[i]), points[i], [])
            break
        steps.append(stats)
        points, current, bad = new, measured, proposed
    return current, dict(before=before["below"], after=current["below"], steps=steps,
                         seconds=monotonic()-start, boundary_moved=False)
