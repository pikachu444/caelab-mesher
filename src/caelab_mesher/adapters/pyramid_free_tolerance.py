"""Opt-in curve-node regularization against a separately loaded original CAD.

CAD tags in a Netgen checkpoint need not equal Gmsh OCC tags. The adapter
matches complete curve endpoint geometry and interior mesh-node samples before
querying trimmed curve/face distances. Ambiguous or unmatched mappings refuse
repair. The source model is never remeshed or geometrically edited.
"""
from __future__ import annotations
from pathlib import Path
from time import monotonic
from uuid import uuid4
import math
import numpy as np
from scipy.spatial import cKDTree
from .pyramid_free_mesh import _indexed_mesh
from .pyramid_free_provenance import validate_seed_source, read_seed_geometry_provenance
from ..reconstruction.meshing_process import check_cancelled
from ..reconstruction.tet_optimizer import ranked_defects
from ..reconstruction.tet_tolerance_repair import repair_tet_boundary_tolerance
from ..reconstruction.tet_topology_repair import _quality_and_volume


# Bound CAD matching separately from the four rounds of sixteen local seeds.
# A catalog contains all initially deficient candidates, so later rounds do
# not inherit an artificial restriction to the first sixteen curve nodes.
_MAX_DEFICIENT_TETS = 256
_MAX_MOVABLE_BOUNDARY_NODES = 1024
_MAX_MAPPED_CURVES = 64


def _curve_endpoints(cells):
    """Require one connected, nonbranching chain or loop before CAD mapping."""
    if not len(cells) or len(np.unique(np.sort(cells, axis=1), axis=0)) != len(cells):
        raise ValueError('Original curve mesh contains empty or duplicated chain segments')
    nodes, degree = np.unique(cells, return_counts=True)
    endpoints = nodes[degree == 1]
    if np.any(cells[:, 0] == cells[:, 1]) or np.any(degree > 2) or len(endpoints) not in (0, 2):
        raise ValueError('Original curve mesh is not a single chain or closed loop')
    graph = {int(node): [] for node in nodes}
    for first, second in cells:
        graph[int(first)].append(int(second))
        graph[int(second)].append(int(first))
    seen, pending = set(), [int(nodes[0])]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(graph[node])
    if len(seen) != len(nodes):
        raise ValueError('Original curve mesh contains disconnected chains or loops')
    return nodes, endpoints


def _apply_accepted_coordinates(model, ids, points, moved_nodes, check_time):
    """Apply the final proposal transactionally, including a failing native call."""
    import gmsh
    saved = {}
    for n in moved_nodes:
        old = model.mesh.getNode(int(ids[n]))
        saved[int(n)] = (np.asarray(old[0]).copy(), np.asarray(old[1]).copy())
    saved_parametric = gmsh.option.getNumber('Mesh.SaveParametric')
    try:
        for n in moved_nodes:
            check_time()
            model.mesh.setNode(int(ids[n]), points[n], [])
        readback = np.array([model.mesh.getNode(int(ids[n]))[0] for n in moved_nodes])
        if not np.array_equal(readback, points[moved_nodes]):
            raise ValueError('Native seed coordinate update did not preserve the accepted proposal')
        check_time()
        # An off-CAD regularized point has no exact original parameter.
        gmsh.option.setNumber('Mesh.SaveParametric', 0)
    except BaseException as error:
        restoration_errors = []
        for n, old in saved.items():
            try:
                model.mesh.setNode(int(ids[n]), old[0], old[1])
            except Exception as restore_error:
                restoration_errors.append(restore_error)
        try:
            gmsh.option.setNumber('Mesh.SaveParametric', saved_parametric)
        except Exception as restore_error:
            restoration_errors.append(restore_error)
        if restoration_errors:
            raise RuntimeError('Native mesh refused complete coordinate rollback') from error
        raise


def repair_boundary_tolerance(model, source_cad, tolerance_mm=0., *, source_seed=None,
                              source_record=None, reference_points=None, max_seconds=180.,
                              cancel=None, progress=None):
    """Repair an active seed model only after a complete bounded proposal passes.

    A positive tolerance requires a source-bound NPZ/MSH path; source_record
    carries a verified legacy direct-generation record when needed. The optional
    reference_points follows sorted native node tags and must be the original
    unregularized seed, preventing repeated calls from accumulating tolerance.
    The returned JSON-safe record must remain with the newly saved bound seed.
    """
    import gmsh
    started = monotonic()
    if not math.isfinite(tolerance_mm) or tolerance_mm < 0:
        raise ValueError('Boundary tolerance must be finite and nonnegative')
    inherited = read_seed_geometry_provenance(source_seed) if source_seed is not None else None
    if tolerance_mm == 0:
        if inherited is not None:
            validate_seed_source(source_seed, source_cad, record=source_record)
            return dict(inherited, enabled=False, applied=False, inherited_geometry_provenance=True)
        return dict(enabled=False, applied=False, requested_tolerance_mm=0., exact_original_geometry=True)
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= 230:
        raise ValueError('Expected a bounded positive repair runtime')
    if source_seed is None:
        raise ValueError('Boundary regularization requires a saved source-bound original Tet seed')
    binding = validate_seed_source(source_seed, source_cad, record=source_record)
    if inherited is not None and max(inherited['maximum_boundary_displacement_mm'],
                                    inherited['maximum_changed_node_curve_distance_mm'],
                                    inherited['maximum_changed_node_face_distance_mm']) > tolerance_mm:
        raise ValueError('The saved regularization exceeds this tolerance; resume its unregularized reference seed')
    seed_name = model.getCurrent()
    ids = np.sort(model.mesh.getNodes()[0])
    points, entities = _indexed_mesh(model)
    solids = model.getEntities(3)
    if len(solids) != 1:
        raise ValueError('Select one source-bound Tet4 solid')
    tets = entities[solids[0]].copy()
    p = points[tets]
    reversed_rows = np.linalg.det(p[:, 1:]-p[:, :1]) < 0
    tets[reversed_rows] = tets[reversed_rows][:, [1, 0, 2, 3]]
    skin = np.vstack([cells for (dim, _), cells in entities.items() if dim == 2])
    reference = points.copy() if reference_points is None else np.asarray(reference_points, float)
    if reference.shape != points.shape or not np.isfinite(reference).all():
        raise ValueError('Invalid unregularized reference point array')
    quality, _ = _quality_and_volume(points, tets)
    floors = np.array((.025, .08))
    bad = ranked_defects(tets, quality, floors)
    skin_nodes = np.unique(skin)
    if not len(bad):
        if inherited is not None:
            return dict(inherited, enabled=True, applied=False, accepted=True,
                        inherited_geometry_provenance=True, source_binding=binding,
                        reason='Previously regularized seed already satisfies both quality floors')
        if np.array_equal(points[skin_nodes], reference[skin_nodes]):
            return dict(enabled=True, applied=False, accepted=True, requested_tolerance_mm=float(tolerance_mm),
                        exact_original_geometry=True, reason='Seed already satisfies both quality floors',
                        source_binding=binding)
    if inherited is not None and reference_points is None:
        raise ValueError('Further regularization requires the preserved unregularized reference coordinates')
    if len(bad) > _MAX_DEFICIENT_TETS:
        raise ValueError('The deficient Tet catalog exceeds the bounded tolerance-repair limit')
    curves = {tag: cells for (dim, tag), cells in entities.items() if dim == 1}
    if not curves:
        raise ValueError('No original CAD curve mesh groups are available for bounded regularization')
    memberships = {}
    for tag, cells in curves.items():
        for node in np.unique(cells):
            memberships.setdefault(int(node), set()).add(tag)
    reference_name = 'caelab-mesher-tolerance-reference-' + uuid4().hex
    mapping, adjacent = {}, {}
    created = False
    result = None
    mapping_report = []
    try:
        model.add(reference_name)
        created = True
        gmsh.option.setString('Geometry.OCCTargetUnit', 'MM')
        model.occ.importShapes(str(Path(source_cad)))
        model.occ.synchronize()
        if len(model.getEntities(3)) != 1:
            raise ValueError('Expected one original reference CAD solid')
        # Match on the preserved skin in a translation- and rotation-independent frame.
        offsets = reference[skin_nodes]-reference[skin_nodes[0]]
        geometric_epsilon = np.linalg.norm(offsets, axis=1).max()*1e-9
        vertex_tags = [tag for _, tag in model.getEntities(0)]
        vertices = {tag: np.asarray(model.getValue(0, tag, []), float) for tag in vertex_tags}
        tree = cKDTree(reference[skin_nodes])
        matches = tree.query_ball_point(np.asarray(list(vertices.values())), geometric_epsilon)
        if any(not len(row) for row in matches):
            raise ValueError('An original CAD vertex is absent from the preserved seed boundary')
        protected = np.unique(np.concatenate([skin_nodes[row] for row in matches]))
        protected_mask = np.zeros(len(points), bool)
        protected_mask[protected] = True
        candidates = np.union1d(np.unique(tets[bad]), skin_nodes[np.any(points[skin_nodes] != reference[skin_nodes], axis=1)])
        allowed = sorted(int(n) for n in candidates if int(n) in memberships and not protected_mask[n])
        if not allowed:
            raise ValueError('Deficient Tet boundaries contain no eligible nonvertex CAD curve nodes')
        if any(len(memberships[n]) != 1 for n in allowed):
            raise ValueError('A movable nonvertex node has ambiguous CAD curve membership')
        selected_curves = sorted({next(iter(memberships[n])) for n in allowed})
        if len(allowed) > _MAX_MOVABLE_BOUNDARY_NODES or len(selected_curves) > _MAX_MAPPED_CURVES:
            raise ValueError('The curve-node catalog exceeds the bounded tolerance-repair limit')
        original_endpoints = {}
        for _, tag in model.getEntities(1):
            endpoint_tags = [abs(int(t)) for _, t in model.getBoundary([(1, tag)], combined=False, oriented=True)]
            original_endpoints[tag] = np.asarray([vertices[t] for t in endpoint_tags]).reshape(-1, 3)

        def check_time():
            check_cancelled(cancel)
            if monotonic() - started >= max_seconds:
                raise TimeoutError('CAD mapping and tolerance repair exceeded the shared runtime budget')

        def distances_to(candidates, coordinates):
            check_time()
            temporary = []
            try:
                for point in coordinates:
                    temporary.append(model.occ.addPoint(*map(float, point)))
                model.occ.synchronize()
                values = np.array([[model.occ.getDistance(0, node, dim, tag)[0]
                                    for dim, tag in candidates] for node in temporary])
                if not np.isfinite(values).all() or np.any(values < 0):
                    raise ValueError('Original CAD distance query failed')
                return values
            finally:
                if temporary:
                    model.occ.remove([(0, tag) for tag in temporary])
                    model.occ.synchronize()

        def same_endpoints(first, second):
            if not len(first) or not len(second):
                return len(first) == len(second)
            difference = np.linalg.norm(first[:, None] - second[None], axis=2)
            return bool(np.all(difference.min(axis=0) <= geometric_epsilon)
                        and np.all(difference.min(axis=1) <= geometric_epsilon))

        for seed_curve in selected_curves:
            check_time()
            nodes, endpoints = _curve_endpoints(curves[seed_curve])
            if len(endpoints) == 0:
                endpoints = nodes[protected_mask[nodes]]
            samples = nodes[~protected_mask[nodes]]
            if not len(samples):
                raise ValueError('A selected original curve has no verifiable interior node')
            candidates = [tag for tag, ends in original_endpoints.items()
                          if same_endpoints(reference[endpoints], ends)]
            if not candidates:
                raise ValueError(f'No original CAD curve matches seed curve {seed_curve} endpoints')
            deviations = np.zeros(len(candidates))
            for offset in range(0, len(samples), 128):
                deviations = np.maximum(deviations, distances_to(
                    [(1, tag) for tag in candidates], reference[samples[offset:offset+128]]).max(axis=0))
            matches = [tag for tag, distance in zip(candidates, deviations) if distance <= geometric_epsilon]
            if len(matches) != 1:
                raise ValueError(f'Seed curve {seed_curve} has ambiguous or incorrect original CAD geometry')
            original_curve = matches[0]
            if original_curve in mapping.values():
                raise ValueError('Different seed curves map to the same original CAD curve')
            faces = list(map(int, model.getAdjacencies(1, original_curve)[0]))
            if not faces:
                raise ValueError('The matched original curve has no adjacent trimmed CAD face')
            mapping[seed_curve] = original_curve
            adjacent[seed_curve] = faces
            mapping_report.append(dict(seed_curve=int(seed_curve), original_curve=int(original_curve),
                original_adjacent_faces=faces, verified_interior_curve_nodes=len(samples),
                sample_nodes=ids[samples[:5]].tolist(),
                maximum_sample_distance=float(deviations[candidates.index(original_curve)])))

        def cad_distances(nodes, positions):
            values = []
            for node, position in zip(nodes, positions):
                seed_curve = next(iter(memberships[int(node)]))
                if seed_curve not in mapping:
                    raise ValueError('A proposal moved a node without a verified original CAD mapping')
                distances = distances_to([(1, mapping[seed_curve])] + [(2, f) for f in adjacent[seed_curve]], [position])[0]
                values.append((distances[0], float(distances[1:].max())))
            return np.asarray(values)

        remaining = max_seconds - (monotonic()-started)
        if remaining <= 0:
            raise TimeoutError('No runtime budget remains after original CAD mapping')
        result = repair_tet_boundary_tolerance(points, tets, skin,
            protected_cad_vertices=protected, allowed_boundary_nodes=allowed, reference_points=reference,
            maximum_displacement=tolerance_mm, cad_distances=cad_distances, max_rounds=4,
            max_deficient_seeds=16, max_seconds=remaining,
            cancel=cancel, progress=progress)
    finally:
        if created:
            model.setCurrent(reference_name)
            model.remove()
        model.setCurrent(seed_name)
    stats = dict(result.stats)
    stats.update(enabled=True, applied=False, requested_tolerance_mm=float(tolerance_mm),
                 source_binding=binding, reference_model_removed=True, curve_mapping=mapping_report,
                 quality_view_reoriented_tets=int(np.count_nonzero(reversed_rows)),
                 maximum_boundary_displacement_mm=float(result.stats['maximum_boundary_displacement']),
                 changed_boundary_nodes_count=int(np.count_nonzero(np.any(result.points[skin_nodes] != reference[skin_nodes], axis=1))),
                 maximum_changed_node_curve_distance_mm=float(result.stats.get('changed_curve_node_distance_max', 0.)),
                 maximum_changed_node_face_distance_mm=float(result.stats.get('adjacent_trimmed_face_distance_max', 0.)))
    if result.accepted and len(result.moved_nodes):
        _apply_accepted_coordinates(model, ids, result.points, result.moved_nodes, check_time)
        stats.update(applied=True, moved_node_tags=ids[result.moved_nodes].tolist(),
                     moved_boundary_node_tags=ids[result.moved_boundary_nodes].tolist(),
                     positions=result.points[result.moved_nodes].tolist(), save_parametric=False)
    stats['seconds_total'] = monotonic()-started
    return stats
