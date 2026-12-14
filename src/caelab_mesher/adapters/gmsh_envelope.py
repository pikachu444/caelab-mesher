"""Audit a bounded, explicitly non-exact candidate against its parametric reference."""
import os

import numpy as np

from ..reconstruction.linear_skin_guard import changed_skin_nonadjacent_clearance
from ..reconstruction.tet_envelope import FLOORS
from ..reconstruction.tet_topology_repair import _quality_and_volume
from .gmsh_joint_repair import _load, _measure, _normals_match
from .pyramid_free_mesh import _indexed_mesh
from .pyramid_free_provenance import (
    bind_gmsh_seed,
    digest,
    read_seed_geometry_provenance,
    validate_seed_source,
)
from .pyramid_free_tolerance import _apply_accepted_coordinates


def _distances(model, ids, candidate, original, blocks, limit):
    changed = np.any(candidate != original, axis=1)
    boundary = np.zeros(len(original), bool)
    owners = {}
    for d, tag in model.getEntities():
        if d == 3:
            continue
        rows = np.searchsorted(ids, model.mesh.getNodes(d, tag)[0])
        boundary[rows] = True
        touched = rows[changed[rows]]
        if not len(touched):
            continue
        if d == 0:
            raise ValueError('Original CAD vertex moved')
        adjacent = []
        if d == 1:
            adjacent = [(2, int(f)) for f in model.getAdjacencies(1, tag)[0]]
            if not adjacent:
                raise ValueError('Curve without adjacent CAD faces')
        for i in touched:
            owners[i] = [(d, tag), *adjacent]
    skin = np.vstack([v for (d, _), v in blocks.items() if d == 2])
    if not np.array_equal(np.flatnonzero(boundary), np.unique(skin)):
        raise ValueError('CAD ownership and linear skin disagree')
    distance = np.linalg.norm(candidate[boundary]-original[boundary], axis=1).max()
    if distance > limit:
        raise ValueError('Boundary displacement exceeds the requested tolerance')
    worst = {1: 0., 2: 0.}
    counts = {1: 0, 2: 0}
    for i, entities in owners.items():
        # OCC queries the current shape directly. Never synchronize new
        # point entities into the attached Gmsh model or alter its mesh.
        tag = model.occ.addPoint(*candidate[i])
        try:
            for d, entity in entities:
                value = model.occ.getDistance(0, tag, d, entity)[0]
                if not (0. <= value <= limit):
                    raise ValueError('Original curve or trimmed face distance exceeds the tolerance')
                counts[d] += 1
                worst[d] = max(worst[d], value)
        finally:
            model.occ.remove([(0, tag)])
    return {'exact_original_geometry': False, 'requested_tolerance_mm': limit,
                'maximum_boundary_displacement_mm': float(distance),
                'maximum_changed_node_curve_distance_mm': worst[1],
                'maximum_changed_node_face_distance_mm': worst[2],
                'changed_boundary_nodes_count': len(owners), 'original_cad_vertices_unchanged': True,
                'curve_queries': counts[1], 'trimmed_face_queries': counts[2]}


def _audit_quality(model, candidate, tet):
    quality, volume = _quality_and_volume(candidate, tet)
    solid, = model.getEntities(3)
    tags = model.mesh.getElementsByType(4, solid[1])[0]
    native = model.mesh.getElementQualities(tags, 'minSICN')
    error = abs(volume.sum()/model.occ.getMass(*solid) - 1.)
    if (not error <= .03 or not np.all(quality >= FLOORS)
            or len(native) != len(tet) or not np.all(np.isfinite(native) & (native >= FLOORS[1]))):
        raise ValueError('Candidate fails full Tet quality or CAD volume audit')
    return {'tets': len(tet), 'volume_error': float(error), 'min_sj': float(quality[:, 0].min()),
                'min_sicn': float(quality[:, 1].min()), 'min_native_sicn': float(native.min()),
                'quality_deficits': 0}


def _verify_reference(model, work, record, *, resume):
    """Retain a successful independent CAD re-import across publication timeouts."""
    from hashlib import sha256
    from .industrial.surface import atomic_json, encoded, load_json

    # publish() has already validated the reference, CAD and proposal bytes
    # and reloaded the reference with the correct geometry policy. Bind even
    # the relocation list and kernel settings to that fresh check.
    receipt = work / 'reference-audit.json'
    fingerprint = sha256(encoded(record)).hexdigest()
    expected = record["reference"]["audit"]
    if resume and receipt.is_file() and load_json(receipt) == dict(record=fingerprint, audit=expected):
        print("reused independent CAD reference audit", flush=True)
        return
    measured = _measure(model)
    if measured != expected:
        raise ValueError('Reference failed its fresh CAD audit')
    atomic_json(receipt, dict(record=fingerprint, audit=measured))


def publish(gmsh, source, work, record, *, original_audit=None, resume=False):
    """Verify the original reference and re-open the candidate before publication."""
    binding = record["binding"]
    reference, proposal = work / "reference.msh", work / "proposal.npy"
    if (digest(reference) != record["reference"]["sha256"] or digest(proposal) != record["proposal"]
            or digest(source) != binding["source"]):
        raise ValueError('Tolerance checkpoint changed')
    if 'recovery' in binding:
        if original_audit is None or read_seed_geometry_provenance(reference) != binding['recovered_geometry']:
            raise ValueError('Missing original STEP audit or inconsistent patch provenance')
        validate_seed_source(reference, source)
        model = _load(gmsh, source)
        gmsh.merge(str(reference))
    else:
        model = _load(gmsh, source, reference)
    _verify_reference(model, work, record, resume=resume)
    original, blocks = _indexed_mesh(model)
    ids = np.sort(model.mesh.getNodes()[0])
    candidate = np.load(proposal, allow_pickle=False)
    if candidate.shape != original.shape or candidate.dtype != original.dtype or not np.isfinite(candidate).all():
        raise ValueError('Invalid proposal array')
    geometry = _distances(model, ids, candidate, original, blocks, binding["tolerance_mm"])
    if 'recovery' in binding:
        rows = record['relocated_rows']
        if len(rows) != record['relocated'] or len(set(rows)) != len(rows):
            raise ValueError('Inconsistent CAD relocations')
        geometry = original_audit(model, ids=ids, reference=original, candidate=candidate,
                                  geometry=geometry, relocated=rows)
    geometry["parametric_reference_sha256"] = record["reference"]["sha256"]
    geometry["initial_seed_sha256"] = binding["seed"]
    geometry["parametric_relocations"] = record["relocated"]
    print('verified CAD distances', geometry, flush=True)
    changed = np.any(candidate != original, axis=1)
    if binding.get('refinement') == 'paired-complex-v1':
        changed[record['relocated_rows']] = True
    surfaces = {tag: cells for (d, tag), cells in blocks.items() if d == 2}
    patches = {tag: rows[changed[rows].any(axis=1)] for tag, rows in surfaces.items()}
    if not _normals_match(model, candidate, {k: v for k, v in patches.items() if len(v)}):
        raise ValueError('Candidate contains reversed CAD triangles')
    guard = changed_skin_nonadjacent_clearance(
        None, candidate, np.vstack(list(surfaces.values())), changed_nodes=changed)
    if not guard["accepted"]:
        raise ValueError('Potential non-adjacent boundary intersection')
    print('verified changed skin', guard, flush=True)
    if changed.any():
        _apply_accepted_coordinates(model, ids, candidate, np.flatnonzero(changed), lambda: None)
    solid, = model.getEntities(3)
    before = _audit_quality(model, candidate, blocks[solid])
    if 'recovery' in binding:
        _, volume = _quality_and_volume(candidate, blocks[solid])
        error = abs(volume.sum()/geometry['original_volume_mm3'] - 1.)
        if not error <= .03:
            raise ValueError('Original STEP volume error exceeds 3%')
        geometry['original_relative_volume_error'] = float(error)
    pending = work / 'bounded.pending.msh'
    for name, value in [('Mesh.SaveAll', 1), ('Mesh.SaveParametric', 0), ('Mesh.Binary', 1), ('Mesh.MshFileVersion', 4.1)]:
        gmsh.option.setNumber(name, value)
    gmsh.write(str(pending))
    bind_gmsh_seed(pending, source, geometry_provenance=geometry)
    validate_seed_source(pending, source)
    if read_seed_geometry_provenance(pending) != geometry:
        raise ValueError('Candidate lost tolerance metadata')
    model = _load(gmsh, source)
    gmsh.merge(str(pending))
    actual, reopened = _indexed_mesh(model)
    # Exact directed connectivity is also the original reference's audited complex.
    if (not np.array_equal(np.sort(model.mesh.getNodes()[0]), ids)
            or not np.array_equal(actual, candidate) or reopened.keys() != blocks.keys()
            or any(not np.array_equal(reopened[k], v) for k, v in blocks.items())
            or _audit_quality(model, actual, reopened[solid]) != before
            or digest(source) != binding["source"]):
        raise ValueError('Candidate changed after reload')
    with pending.open('rb+') as stream:
        os.fsync(stream.fileno())
    final = work / 'bounded.msh'
    pending.replace(final)
    return dict(before, geometry_provenance=geometry, intersection_audit=guard,
                source_sha256=binding["source"], seed_sha256=digest(final), production_approved=False)
