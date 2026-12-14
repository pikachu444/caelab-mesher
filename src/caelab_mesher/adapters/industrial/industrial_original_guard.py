"""Keep a bounded proposal tied to both the recovered BREP and the STEP."""
from collections import defaultdict

import numpy as np
from .surface import digest


def patch_indices(model, ids, step, report):
    from .industrial_ruled import changed_faces

    nodes = [model.mesh.getNodes(2, tag, includeBoundary=True)[0]
             for tag, *_ in changed_faces(model, step, report)]
    if not nodes or not all(len(row) for row in nodes):
        raise ValueError("Missing corrected skin")
    return np.searchsorted(ids, np.unique(np.concatenate(nodes)))


def _inventory(model):
    """Map local tags to physical trim signatures, ignoring collapsed pole edges."""
    xyz = {i: tuple(np.round(model.getValue(0, i, []), 6)) for _, i in model.getEntities(0)}

    def boundary(d, i):
        return [t for _, t in model.getBoundary([(d, i)], combined=False, oriented=False)]

    ends = {i: tuple(sorted(xyz[t] for t in boundary(1, i))) for _, i in model.getEntities(1)}
    loops = {i: tuple(sorted(ends[t] for t in boundary(2, i) if len(set(ends[t])) > 1))
             for _, i in model.getEntities(2)}
    return {(d, i): (d, key, tuple(np.round(model.occ.getCenterOfMass(d, i), 5)))
            for d, rows in ((1, ends), (2, loops)) for i, key in rows.items()}


def _step_distances(model, source, queries, limit):
    """Check each point on its own original entity. Never use the nearest unrelated wall."""
    current = model.getCurrent()
    if 'original-trim-check' in model.list():
        raise ValueError('Unexpected model already loaded')
    model.add('original-trim-check')
    try:
        model.occ.importShapes(str(source))
        model.occ.synchronize()
        by_key = defaultdict(list)
        for entity, key in _inventory(model).items():
            by_key[key].append(entity)
        worst = {1: 0., 2: 0.}
        total = {1: 0, 2: 0}
        for point, keys in queries:
            vertex = model.occ.addPoint(*point)
            try:
                for key in keys:
                    if len(by_key[key]) != 1:
                        raise ValueError('Missing or ambiguous original trim correspondence')
                    (d, tag), = by_key[key]
                    value = model.occ.getDistance(0, vertex, d, tag)[0]
                    if not 0 <= value <= limit:
                        raise ValueError('Original STEP trim distance exceeds tolerance')
                    worst[d] = max(worst[d], value)
                    total[d] += 1
            finally:
                model.occ.remove([(0, vertex)])
        (solid,) = model.getEntities(3)
        return worst, total, model.occ.getMass(*solid)
    finally:
        model.remove()
        model.setCurrent(current)


def verify_original(model, step, binding, ids, reference, candidate, geometry, relocated):
    from .industrial_skin import candidate_geometry

    report = binding['recovery']
    base = candidate_geometry(model, report, step)
    if base != binding['recovered_geometry']:
        raise ValueError('Recovered patch provenance changed')
    frozen = patch_indices(model, ids, step, report)
    changed = np.any(reference != candidate, axis=1)
    changed[relocated] = True
    if np.any(changed[frozen]):
        raise ValueError('Relocated a protected patch node')
    inventory = _inventory(model)
    queries = []
    for d, tag in inventory:
        rows = np.searchsorted(ids, model.mesh.getNodes(d, tag)[0])
        touched = rows[changed[rows]]
        if not len(touched):
            continue
        keys = [inventory[d, tag]]
        if d == 1:
            keys.extend(inventory[2, f] for f in model.getAdjacencies(1, tag)[0])
        queries.extend((candidate[i], keys) for i in touched)
    limit = binding['tolerance_mm']
    worst, total, volume = _step_distances(model, step, queries, limit)
    if digest(step) != report['original_sha256'] or not np.isfinite(volume) or volume <= 0:
        raise ValueError('Original STEP changed or invalid')
    merged = dict(geometry)
    for field in ('maximum_boundary_displacement_mm', 'maximum_changed_node_curve_distance_mm',
                  'maximum_changed_node_face_distance_mm'):
        merged[field] = max(merged[field], base[field])
    for dim, kind in ((1, 'curve'), (2, 'face')):
        key = f'maximum_changed_node_{kind}_distance_mm'
        merged[key] = max(merged[key], worst[dim])
        merged[f'original_{kind}_queries'] = total[dim]
    merged.update(changed_boundary_nodes_count=base['changed_boundary_nodes_count'] + len(queries),
                  original_sha256=report['original_sha256'], candidate_sha256=report['candidate_sha256'],
                  maximum_sampled_trim_distance_mm=base['maximum_sampled_trim_distance_mm'],
                  recovered_patch_geometry=base, original_volume_mm3=volume,
                  distance_basis='fixed_recovered_trims_and_direct_step_queries')
    return merged
