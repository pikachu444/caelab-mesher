"""Native single-solid, parametric Gmsh adapter for coupled Tet4 repair."""
from hashlib import sha256
from time import monotonic

import numpy as np

from .pyramid_free_mesh import _check_connected_seed, _indexed_mesh
from ..reconstruction.tet_joint_repair import CadChart, repair_joint_stars
from ..reconstruction.tet_topology_repair import _quality_and_volume


def _chart(model, dim, tag, parameters):
    def evaluate(u):
        return model.getValue(dim, tag, u), model.getDerivative(dim, tag, u).reshape(dim, 3)

    def inside(u):
        return model.isInside(dim, tag, u, True) == 1

    return CadChart(parameters.copy(), np.asarray(model.getParametrizationBounds(dim, tag)).T,
                    evaluate, inside)


def _normals_match(model, points, surfaces, cache=None):
    for tag, triangles in surfaces.items():
        tri = points[triangles]
        if cache is not None:
            fingerprint = sha256(np.ascontiguousarray(tri)).digest()
            if cache.get(('normal', tag)) == fingerprint:
                continue
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        uv = model.getParametrization(2, tag, tri.mean(axis=1).ravel())
        normals = model.getNormal(tag, uv).reshape(-1, 3)
        if not np.all(np.sum(normals * cross, axis=1) > 0.):
            return False
        if cache is not None:
            cache['normal', tag] = fingerprint
    return True


def _native_charts(model, ids, requested, cache=None, *, points=None):
    charts, orders = {}, []
    if points is None:
        node_tags, raw, _ = model.mesh.getNodes()
        points = np.asarray(raw).reshape(-1, 3)[np.argsort(node_tags)]
    h = np.linalg.norm(points - points[0], axis=1).max()
    for dim, tag in model.getEntities():
        if dim == 3:
            continue
        tags, coordinates, parameters = model.mesh.getNodes(dim, tag)
        if dim == 0 and len(tags) != 1:
            raise ValueError('Every original CAD vertex must have its own mesh node')
        if not len(tags):
            continue
        if len(parameters) != dim * len(tags):
            raise ValueError('Expected original CAD parameters for each boundary node')
        residual = (model.getValue(dim, tag, parameters)-coordinates).reshape(-1, 3)
        if not np.all(np.linalg.norm(residual, axis=1) <= 1e-9*h):
            raise ValueError('Stored node does not match its original CAD entity')
        if dim == 0:
            continue
        key = ('trim', dim, tag)
        fingerprint = sha256(parameters).digest() if cache is not None else None
        if cache is None or cache.get(key) != fingerprint:
            if model.isInside(dim, tag, parameters, True) != len(tags):
                raise ValueError('Boundary node lies outside the original CAD trim')
            if cache is not None:
                cache[key] = fingerprint
        nodes = np.searchsorted(ids, tags)
        if dim == 1:
            sort = np.argsort(parameters)
            orders.append((nodes[sort], parameters[sort]))
        for i in np.flatnonzero(np.isin(nodes, requested)):
            charts[nodes[i]] = _chart(model, dim, tag, parameters.reshape(-1, dim)[i])
    return charts, orders


def independent_stars(model, *, max_seconds, _cache):
    return joint_proposal(model, max_seconds=max_seconds, _cache=_cache, _batch=True)


def joint_proposal(model, *, max_seconds=45., cancel=None, _cache=None, _batch=False):
    """Read an attached OCC mesh, returning a proposal without native mutation."""
    start = monotonic()
    solid, = model.getEntities(3)
    volume = model.occ.getMass(*solid)
    points, blocks = _indexed_mesh(model)
    ids = np.sort(model.mesh.getNodes()[0])
    tets = blocks[solid]
    _check_connected_seed(tets)
    surfaces = {tag: c for (d, tag), c in blocks.items() if d == 2}
    skin = np.vstack(list(surfaces.values()))
    quality, _ = _quality_and_volume(points, tets)
    requested = np.unique(tets[np.any(quality < [.025, .08], axis=1)])
    charts, orders = _native_charts(model, ids, requested, _cache, points=points)

    def validate_skin(proposal, params):
        for chain, values in orders:
            current = [params[n][0] if n in params else u for n, u in zip(chain, values)]
            if np.any(np.diff(current) <= 0.):
                return False
        changed = np.any(proposal != points, axis=1)
        patches = {}
        for tag, faces in surfaces.items():
            mask = changed[faces].any(axis=1)
            if mask.any():
                patches[tag] = faces[mask]
        return _normals_match(model, proposal, patches)

    remaining = max_seconds - (monotonic() - start)
    if remaining <= 0:
        raise TimeoutError('No budget remaining for joint repair')
    if _batch:
        from ..reconstruction.tet_batch_repair import batch_proposal
        updated, params, stats = batch_proposal(points, tets, skin, charts, volume,
            deadline=start + max_seconds, validate_skin=validate_skin)
    else:
        updated, params, stats = repair_joint_stars(points, tets, skin, charts=charts,
            validate_skin=validate_skin, cad_volume=volume, max_seconds=remaining, cancel=cancel)
    stats['relative_volume_error'] = abs(stats['volume_after'] - volume) / volume
    stats['seconds'] = monotonic() - start
    return updated, params, stats


def _snapshot(model):
    """Capture exact coordinates, directed entity connectivity and parameters."""
    points, blocks = _indexed_mesh(model)
    ids = np.sort(model.mesh.getNodes()[0])
    state = {'ids': ids, 'xyz': points}
    for key, cells in blocks.items():
        state['cells', key] = cells
        tags, _, params = model.mesh.getNodes(*key)
        state['nodes', key] = np.sort(tags)
        if key[0] in (1, 2) and len(tags):
            state['uv', key] = params.reshape(len(tags), key[0])[np.argsort(tags)]
    return state


def _measure(model, *, bad_keys=None, cache=None):
    from ..reconstruction.tet_joint_repair import deficient_components
    from ..reconstruction.tet_seed_repair import fixed_facet_sicn_bounds
    from ..reconstruction.tet_topology_repair import _complex

    solid, = model.getEntities(3)
    p, blocks = _indexed_mesh(model)
    tets = blocks[solid]
    surfaces = {tag: c for (d, tag), c in blocks.items() if d == 2}
    skin = np.vstack(list(surfaces.values()))
    _complex(tets, skin, require_connected=True)
    q, v = _quality_and_volume(p, tets)
    cad = model.occ.getMass(*solid)
    if not np.isfinite(cad) or cad <= 0 or abs(v.sum() / cad - 1.) > .03:
        raise ValueError('Invalid CAD volume or seed volume error above 3%')
    if not _normals_match(model, p, surfaces, cache):
        raise ValueError('Seed contains a reversed CAD surface triangle')
    tags, connectivity = model.mesh.getElementsByType(4, solid[1])
    ids = np.sort(model.mesh.getNodes()[0])
    _native_charts(model, ids, np.empty(0, dtype=int), cache, points=p)
    boundary_ids = np.concatenate([model.mesh.getNodes(d, tag)[0]
                                   for d, tag in model.getEntities() if d < 3])
    if not np.array_equal(np.sort(boundary_ids), ids[np.unique(skin)]):
        raise ValueError('CAD node classification does not match the Tet skin')
    if not np.array_equal(ids[tets].ravel(), connectivity):
        raise ValueError('Inconsistent Tet ordering in native quality audit')
    native = model.mesh.getElementQualities(tags, 'minSICN')
    if not np.isfinite(native).all() or np.any(native <= 0):
        raise ValueError('Invalid native Tet quality')
    q[:, 1] = np.minimum(q[:, 1], native)
    components = deficient_components(tets, q, [.025, .08])
    if bad_keys is not None and components:
        bad_keys.update(map(tuple, np.sort(ids[tets[np.concatenate(components)]], axis=1)))
    return dict(tets=len(tets), below=sum(map(len, components)), components=list(map(len, components)),
                below_sj=int((q[:, 0] < .025).sum()), below_sicn=int((q[:, 1] < .08).sum()),
                min_sj=float(q[:, 0].min()), min_sicn=float(q[:, 1].min()),
                min_native_sicn=float(native.min()), volume_error=float(abs(v.sum() / cad - 1.)),
                infeasible_fixed_facets=int((fixed_facet_sicn_bounds(p, skin) < .08).sum()))


def _load(gmsh, source, seed=None):
    from .pyramid_free_provenance import read_seed_geometry_provenance, validate_seed_source

    gmsh.clear()
    model = gmsh.model
    gmsh.option.setString('Geometry.OCCTargetUnit', 'MM')
    model.occ.importShapes(str(source))
    model.occ.synchronize()
    if len(model.getEntities(3)) != 1:
        raise ValueError('Expected one solid with no internal interfaces')
    if seed is not None:
        if seed.suffix.lower() != '.msh':
            raise ValueError('Expected a parametric MSH checkpoint')
        validate_seed_source(seed, source)
        if read_seed_geometry_provenance(seed) is not None:
            raise ValueError('Cannot reclassify a tolerance-adjusted seed as exact CAD')
        gmsh.merge(str(seed))
    return model


def _generate(gmsh, local_size, size):
    import math
    model = gmsh.model
    box = model.getBoundingBox(-1, -1)
    h = math.dist(box[:3], box[3:]) / 20 if size is None else size
    if not np.isfinite(h) or h <= 0 or not np.isfinite(local_size) or not 0 < local_size <= h:
        raise ValueError('Expected finite sizes with 0 < local size <= maximum size')
    options = dict(MeshSizeMax=h, MeshSizeMin=0., MeshSizeExtendFromBoundary=0,
                   MeshSizeFromCurvature=32, Algorithm=6, Algorithm3D=1, Optimize=1,
                   OptimizeNetgen=0, MaxRetries=1)
    for key, value in options.items():
        gmsh.option.setNumber('Mesh.' + key, value)
    fields = []
    for edge in model.getEntities(1):
        length = model.occ.getMass(*edge)
        if 0 < length < h/4:
            for _, tag in model.getBoundary([edge]):
                if len(fields) >= 128:
                    raise ValueError('Point-field budget exhausted')
                x, y, z = model.getValue(0, abs(tag), [])
                field = model.mesh.field.add('MathEval')
                fields.append(field)
                expression = (f'{max(2*length, local_size):.16f}+0.37*'
                              f'Sqrt((x-({x}))^2+(y-({y}))^2+(z-({z}))^2)')
                model.mesh.field.setString(field, 'F', expression)
    if fields:
        minimum = model.mesh.field.add('Min')
        model.mesh.field.setNumbers(minimum, 'FieldsList', fields)
        model.mesh.field.setAsBackgroundMesh(minimum)
    model.mesh.generate(3)
    return dict(options, point_fields=len(fields), local_size_mm=local_size, growth=.37)


def _save(gmsh, source, destination, expected, cache):
    """Publish only after an independent CAD import and exact array readback."""
    from .pyramid_free_provenance import bind_gmsh_seed, digest
    pending = destination.with_suffix('.pending.msh')
    snapshot = _snapshot(gmsh.model)
    gmsh.write(str(pending))
    bind_gmsh_seed(pending, source)
    # No trim or normal result survives a CAD reload. The reopened file
    # always receives the full independent audit, even for identical nodes.
    cache.clear()
    actual = _snapshot(_load(gmsh, source, pending))
    if snapshot.keys() != actual.keys() or any(not np.array_equal(snapshot[k], actual[k]) for k in snapshot):
        raise ValueError('Saved mesh changed coordinates, labels, parameters or directed connectivity')
    if _measure(gmsh.model, cache=cache) != expected:
        raise ValueError('Reopened Tet diagnostics differ from the proposed mesh')
    import os
    with pending.open('rb+') as saved:
        os.fsync(saved.fileno())
    pending.replace(destination)
    return dict(path=destination.name, sha256=digest(destination), audit=expected)


def repair_attached(gmsh, source, output, report, *, deadline, topology, publish, fresh_default=False, restored=None):
    """Repair the current disposable OCC model, checkpointing every retained state."""
    from .pyramid_free_provenance import digest
    from ..reconstruction.tet_edge_ring_repair import repair_edge_rings
    from ..reconstruction.tet_face_repair import repair_two_to_three
    from ..reconstruction.tet_star_fill import fill_edge_stars
    from ..reconstruction.tet_topology_repair import repair_three_to_two

    model = gmsh.model
    gmsh.option.setNumber('Mesh.SaveParametric', 1)
    bad = set()
    try:
        before = _measure(model, bad_keys=bad)
    except ValueError as original:
        if not fresh_default or not topology:
            raise
        from .gmsh_chord import retry_chord_seed
        report.update(stage="retry_chord_seed", original_rejection=str(original))
        publish()
        report["chord_retry"] = retry_chord_seed(gmsh, source, deadline)
        bad.clear()
        before = _measure(model, bad_keys=bad)
    cache = {}
    if restored is None:
        first = _save(gmsh, source, output / 'initial.msh', before, cache)
    else:
        # Already read the exact published bytes into a fresh CAD import.
        # Require the full independent audit before publishing the local copy.
        if before != restored['audit'] or digest(output / 'input.msh') != restored['sha256']:
            raise ValueError('Restored checkpoint failed independent comparison')
        first = dict(path='input.msh', sha256=restored['sha256'], audit=before)
    report.update(stage='initial', initial=first, checkpoint=first)
    publish()
    current = before
    from .gmsh_cusp_repair import grade_cusps
    from ..reconstruction.tet_optimizer import repair_schedule
    operations = dict(grade=grade_cusps, batch=independent_stars, joint=joint_proposal,
                      three_to_two=repair_three_to_two, fill=fill_edge_stars,
                      ring=repair_edge_rings, two_to_three=repair_two_to_three)
    schedule = repair_schedule(topology=topology, below=before["below"],
                               infeasible_fixed_facets=before["infeasible_fixed_facets"],
                               pending_topology=bool(restored and restored.get("pending_topology")))
    if schedule[0] == "three_to_two":
        report["resumed_topology_first"] = True
    for name in schedule:
        method = operations[name]
        remaining = deadline - monotonic()
        if not current['below'] or remaining <= 0:
            break
        solid, = model.getEntities(3)
        if method is grade_cusps:
            try:
                stats = method(model, deadline=deadline, current=current)
            except (ValueError, TimeoutError) as error:
                cache.clear()
                _load(gmsh, source, output / report['checkpoint']['path'])
                stats = dict(below_before=current['below'], below_after=current['below'],
                             last_rejection=str(error))
        elif method in (joint_proposal, independent_stars):
            try:
                new, params, stats = method(model, max_seconds=remaining, _cache=cache)
            except TimeoutError as error:
                stats = dict(below_before=current['below'], below_after=current['below'],
                             last_rejection=str(error))
            else:
                p, blocks = _indexed_mesh(model)
                ids = np.sort(model.mesh.getNodes()[0])
                for node in np.flatnonzero(np.any(p != new, axis=1)):
                    model.mesh.setNode(int(ids[node]), new[node], params.get(node, []))
        else:
            p, blocks = _indexed_mesh(model)
            skin = np.vstack([c for (d, _), c in blocks.items() if d == 2])
            if method is fill_edge_stars:
                updated, cells, stats = method(p, blocks[solid], skin, deadline=deadline)
            else:
                kwargs = {} if method is repair_three_to_two else dict(time_budget_seconds=remaining)
                cells, stats = method(p, blocks[solid], skin, **kwargs)
            if stats['below_after'] < stats['below_before']:
                ids = np.sort(model.mesh.getNodes()[0])
                if method is fill_edge_stars:
                    for i in np.flatnonzero(np.any(p != updated[:len(p)], axis=1)):
                        model.mesh.setNode(int(ids[i]), updated[i], [])
                    added = np.arange(int(ids[-1])+1, int(ids[-1])+1+stats['insertions'], dtype=ids.dtype)
                    model.mesh.addNodes(*solid, added, updated[len(p):].ravel())
                    ids = np.concatenate((ids, added))
                model.mesh.removeElements(*solid)
                model.mesh.addElementsByType(solid[1], 4, [], ids[cells].ravel())
        modified = stats['below_after'] < stats['below_before']
        proposed_bad = set()
        try:
            measured = _measure(model, bad_keys=proposed_bad, cache=cache) if modified else current
        except ValueError as error:
            if method not in (grade_cusps, independent_stars, fill_edge_stars):
                raise
            stats['last_rejection'] = str(error)
            measured = current
        # Independently reject even a single newly failing native cell.
        improved = measured['below'] < current['below'] and proposed_bad.issubset(bad)
        if method is independent_stars and improved:
            improved = (measured['volume_error'] <= current['volume_error'] and
                        all(measured[k] >= min(floor, current[k]) for k, floor in (
                            ('min_sj', .025), ('min_sicn', .08), ('min_native_sicn', .08))))
        report['attempts'].append(dict(method=method.__name__, stats=stats, measured=measured,
                                       retained=improved))
        if improved:
            dest = output / (method.__name__ + '.msh')
            report['checkpoint'] = _save(gmsh, source, dest, measured, cache)
            current, bad = measured, proposed_bad
        elif modified:
            cache.clear()
            _load(gmsh, source, output / report['checkpoint']['path'])
        report['stage'] = method.__name__
        publish()
    if digest(source) != report['source_sha256']:
        raise ValueError('Source CAD changed during repair')
    report.update(stage='partial' if current['below'] else 'seed_quality_passed')


def _previous_seed(directory, source_hash):
    """Use a published record, never a pending mesh or a corrected CAD candidate."""
    import json
    from pathlib import Path

    reports = [directory / name for name in ('report.json', 'result.json')
               if (directory / name).is_file()]
    if len(reports) != 1:
        raise ValueError('Expected one previous Tet report')
    record = json.loads(reports[0].read_text(encoding='utf8'))
    if record.get('source_sha256') != source_hash:
        raise ValueError('Previous report refers to a different original CAD')
    if reports[0].name == 'result.json':
        if record.get('source_policy') != 'original_geometry':
            raise ValueError('Expected an original geometry checkpoint')
        saved = record.get('seed')
    else:
        saved = record.get('checkpoint')
    if not isinstance(saved, dict) or not isinstance(saved.get('audit'), dict):
        raise ValueError('No published Tet checkpoint in previous report')
    name = saved.get('path')
    if (not isinstance(name, str) or Path(name).name != name or not name.endswith('.msh')
            or name.endswith('.pending.msh') or (directory / name).is_symlink()
            or not (directory / name).is_file()):
        raise ValueError('Invalid previous Tet checkpoint path')
    attempts = record.get('attempts') or []
    pending = (isinstance(attempts, list) and len(attempts) > 0
               and isinstance(attempts[-1], dict) and attempts[-1].get('method') == 'joint_proposal')
    return directory / name, dict(saved, pending_topology=pending)


def run(source, output, *, seed=None, size=None, local_size=None, seconds=120., topology=True,
        resume_from=None):
    """Own one disposable Gmsh session. A checkpoint is never a mixed-mesh pass."""
    import shutil
    import gmsh
    from .pyramid_free_provenance import digest
    from .pyramid_free_worker import cad_seed, save_report

    if resume_from is not None and any(x is not None for x in (seed, size, local_size)):
        raise ValueError('Resume cannot be combined with a seed or new sizes')
    if seed is not None and (local_size is not None or size is not None):
        raise ValueError('Choose a bound MSH or a fresh local size')
    if gmsh.isInitialized() or not np.isfinite(seconds) or not 0 < seconds <= 180.:
        raise ValueError('Use a fresh Gmsh process and a time budget in (0,180]')
    if source.suffix.lower() not in {'.step', '.stp', '.brep'}:
        raise ValueError('Expected CAD input')
    output.mkdir(parents=True, exist_ok=False)
    source = shutil.copyfile(source, output / ('source' + source.suffix.lower()))
    start = monotonic()
    report = dict(source=source.name, source_sha256=digest(source), gmsh=gmsh.__version__,
                  stage='loading', attempts=[], accepted=False)
    save_report(output, report)
    gmsh.initialize(['', '-nt', '1'], readConfigFiles=False, interruptible=False)
    try:
        for name, value in {'General.Terminal': 0, 'Mesh.SaveAll': 1, 'Mesh.SaveParametric': 1,
                            'Mesh.Binary': 1, 'Mesh.MshFileVersion': 4.1}.items():
            gmsh.option.setNumber(name, value)
        restored = None
        if resume_from is not None:
            seed, restored = _previous_seed(resume_from, report['source_sha256'])
        if seed is not None:
            seed = shutil.copyfile(seed, output / ('input' + seed.suffix.lower()))
            if restored is not None and digest(seed) != restored.get('sha256'):
                raise ValueError('Changed previous Tet checkpoint bytes')
        if seed is None and local_size is None:
            if size is not None:
                raise ValueError('A custom maximum size requires a local size')
            cad_seed(source)
            report['generation'] = dict(policy='cad_seed', MeshSizeMax=gmsh.option.getNumber('Mesh.MeshSizeMax'))
        else:
            _load(gmsh, source, seed)
        if local_size is not None:
            report['generation'] = _generate(gmsh, local_size, size)
        elif seed is not None:
            report['input_seed_sha256'] = digest(seed)
        repair_attached(gmsh, source, output, report, deadline=start + seconds,
                        topology=topology, restored=restored, fresh_default=seed is None and local_size is None,
                        publish=lambda: save_report(output, report))
    except Exception as exc:
        report.update(stage='failed', error=str(exc))
        raise
    finally:
        gmsh.finalize()
        report['seconds'] = monotonic() - start
        save_report(output, report)
    return report
