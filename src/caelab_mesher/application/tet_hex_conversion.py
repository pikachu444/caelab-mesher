"""Portable, array-backed candidates for an explicit whole-Tet4 FE subdivision.

Preview and recovery need NumPy only. Native objects are materialized only on
explicit adoption; the existing generated-solid admission and SDK validation of
the coordinates actually written to RAD remain the final publication boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from uuid import UUID, uuid4, uuid5

import numpy as np

from ..errors import PrepError
from ..reconstruction.cad_mesh_archive import CadMeshArchive, _digest
from ..reconstruction.meshing_process import (OwnedMeshingProcess, check_cancelled, current_cancellation,
                                              meshing_cancellation_scope as cancellation_scope)
from ..reconstruction import tet_hex as kernel
from .mesh_candidates import AssetDigest, CellInventory, MeshCell, MeshNode, MeshPart, NativeMesh
from .storage import preflight_archive, require_disk, require_memory


SOURCE_KIND = 'tet4_to_hex8'
MINIMUM_SCALED_JACOBIAN = .1
_FORMAT = 'caelab-tet4-to-hex8'
_ADAPTIVE = 'interior-star-scaled-jacobian-thex-v1'
_BASELINE = 'baseline_minimum_scaled_jacobian'
_WEIGHTS = 'tet_split_center_weights'
_RELAXED = 'relaxed_shared_node_ids'
_ARRAYS = ('points', 'hexahedra', 'parent_tetrahedra', 'part_ids', 'boundary_quads',
           'boundary_parent_triangles', 'boundary_tags', 'source_boundary_triangles',
           'source_edges', 'source_faces', 'source_tetrahedron_volumes')
_QUALITY = ('corner_minimum_determinant', 'gauss_minimum_determinant', 'minimum_scaled_jacobian', 'volume')
_CAD_ARRAYS = ('cad_quads', 'cad_quad_face_ids', 'cad_quad_parent_triangles')


def _json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf8')


def _settings(floor=MINIMUM_SCALED_JACOBIAN, adaptive_quality=False):
    if type(floor) not in (int, float) or not math.isfinite(floor) or not .1 <= floor <= 1:
        raise PrepError('invalid_quality_limit', 'Tet-to-Hex adoption requires a scaled Jacobian limit of at least 0.1.')
    if type(adaptive_quality) is not bool:
        raise TypeError('adaptive_quality must be a boolean.')
    return {'algorithm': _ADAPTIVE if adaptive_quality else 'global-barycentric-tet4-to-four-hex8-v1',
            'scope': 'complete-linear-fe-domain', 'cad_projection': False,
            'minimum_scaled_jacobian': float(floor)}


def _load_npz(path):
    import zipfile
    with zipfile.ZipFile(path) as archive:
        preflight_archive(archive, label='Tet-to-Hex arrays')
    with np.load(path, allow_pickle=False) as archive:
        expected = set(_ARRAYS) | {'quality_' + name for name in _QUALITY}
        if set(archive.files) not in (expected, expected | set(_CAD_ARRAYS), expected | set(_CAD_ARRAYS) | {_BASELINE, _WEIGHTS, _RELAXED}):
            raise ValueError('The complete Tet-to-Hex physical arrays and provenance are required.')
        arrays = {name: archive[name] for name in archive.files}
    for value in arrays.values():
        value.flags.writeable = False
    return arrays


def _streaming(request, adaptive):
    selected = request.get('stream_canonical', False)
    if type(selected) is not bool or (selected and adaptive):
        raise ValueError('Blockwise conversion supports canonical THex only.')
    return selected


def _verified_blocks(source, path, cancel=None):
    from . import tet_hex_stream
    index = tet_hex_stream.build_index(source, cancel)
    arrays = _load_npz(path)
    tet_hex_stream.verify(source, index, arrays, cancel)
    return arrays


def _equal(actual, expected, label):
    if not np.array_equal(actual, expected):
        raise ValueError(f'Tet-to-Hex source correspondence changed: {label}.')


def _source_face_roles(source, faces=None):
    """Distinguish the exterior from CAD-tagged interfaces, retaining both."""
    oriented = source.tetrahedra[:, kernel._FACES].reshape(-1, 3)
    if faces is None:
        faces = np.unique(np.sort(oriented, axis=1), axis=0)
    face_index = kernel._indices(faces, np.sort(oriented, axis=1))
    counts = np.bincount(face_index, minlength=len(faces))
    if np.any((counts < 1) | (counts > 2)):
        raise ValueError('Invalid or nonmanifold Tet face inventory.')
    cad_index = kernel._indices(faces, np.sort(source.triangles, axis=1))
    if len(np.unique(cad_index)) != len(cad_index):
        raise ValueError('A source CAD facet has duplicate or ambiguous ownership.')
    external = np.flatnonzero(counts[cad_index] == 1)
    _equal(np.sort(cad_index[external]), np.flatnonzero(counts == 1), 'complete external CAD skin')
    owner = np.repeat(source.body_ids, 4)
    lower = np.full(len(faces), np.iinfo(np.int64).max, np.int64)
    upper = np.full(len(faces), -1, np.int64)
    np.minimum.at(lower, face_index, owner)
    np.maximum.at(upper, face_index, owner)
    for tag in np.unique(source.face_ids):
        expected = source.report['cad_face_bodies'][int(tag)]
        if any(not name.startswith('solid:') or not name[6:].isdigit() for name in expected):
            raise ValueError('A converted solid CAD face needs explicit solid ownership.')
        parts = sorted(int(name[6:]) for name in expected)
        selected = cad_index[source.face_ids == tag]
        if (len(parts) not in (1, 2) or np.any(lower[selected] != parts[0])
                or np.any(upper[selected] != parts[-1])
                or (len(parts) == 2 and np.any(counts[selected] != 2))):
            raise ValueError(f'CAD face {int(tag)} ownership differs from its adjacent source tetrahedra.')
    # Every interface between different source parts must retain a CAD face tag.
    interfaces = np.flatnonzero(lower != upper)
    if not np.all(np.isin(interfaces, cad_index)):
        raise ValueError('A shared Tet body interface is missing its original CAD face identity.')
    return external


def _tagged_cad_arrays(source, arrays):
    tri = source.triangles
    edges = np.stack((tri[:, (0, 1)], tri[:, (1, 2)], tri[:, (2, 0)]), axis=1)
    mid = len(source.points)+kernel._indices(arrays['source_edges'], np.sort(edges.reshape(-1, 2), axis=1)).reshape(-1, 3)
    centers = len(source.points)+len(arrays['source_edges'])+kernel._indices(arrays['source_faces'], np.sort(tri, axis=1))
    quads = np.empty((len(tri), 3, 4), np.int64)
    for corner in range(3):
        quads[:, corner] = np.column_stack((tri[:, corner], mid[:, corner], centers, mid[:, (corner-1) % 3]))
    return {'cad_quads': quads.reshape(-1, 4), 'cad_quad_face_ids': np.repeat(source.face_ids, 3),
            'cad_quad_parent_triangles': np.repeat(np.arange(len(tri)), 3)}


def _verify_arrays(source, arrays, cancel=None, *, adaptive_floor=None):
    """Verify saved construction in bounded pieces, without regenerating a mesh."""
    p, t = source.points, source.tetrahedra
    n, m = len(p), len(t)
    if source.dimension != 3 or not m:
        raise ValueError('Choose a complete saved linear Tet4 CAD mesh.')
    if len(np.unique(np.sort(t, axis=1), axis=0)) != m:
        raise ValueError('Duplicate source tetrahedra are not a conforming domain.')
    edges, faces = arrays['source_edges'], arrays['source_faces']
    for rows, width in ((edges, 2), (faces, 3)):
        if rows.ndim != 2 or rows.shape[1] != width or rows.dtype.kind not in 'iu' or not len(rows):
            raise ValueError('Invalid source edge/face inventory.')
        if rows.min() < 0 or rows.max() >= n or np.any(np.diff(rows, axis=1) <= 0):
            raise ValueError('Invalid source edge/face connectivity.')
        _equal(rows, np.unique(rows, axis=0), 'unique source edge/face ordering')
    e, f = len(edges), len(faces)
    exterior = _source_face_roles(source, faces)
    skin = source.triangles[exterior]
    integer_shapes = {'hexahedra': (4*m, 8), 'parent_tetrahedra': (4*m,), 'part_ids': (4*m,),
                      'boundary_quads': (3*len(skin), 4),
                      'boundary_parent_triangles': (3*len(skin),),
                      'boundary_tags': (3*len(skin),),
                      'source_boundary_triangles': skin.shape}
    for name, shape in integer_shapes.items():
        if arrays[name].shape != shape or arrays[name].dtype.kind not in 'iu':
            raise ValueError(f'Invalid saved Tet-to-Hex {name}.')
    xyz, cells = arrays['points'], arrays['hexahedra']
    if xyz.shape != (n+e+f+m, 3) or xyz.dtype != np.float64 or not np.isfinite(xyz).all():
        raise ValueError('Invalid saved Tet-to-Hex coordinates.')
    if adaptive_floor is None:
        _equal(xyz[:n], p, 'all original FE nodes')
    else:
        fixed = np.ones(n, bool)
        fixed[t.ravel()] = False
        fixed[source.triangles.ravel()] = True
        _equal(xyz[:n][fixed], p[fixed], 'exterior, CAD interface and unused source nodes')
    controls = xyz[:n]
    nominal = xyz
    relaxed = arrays.get(_RELAXED)
    if adaptive_floor is not None:
        if (relaxed is None or relaxed.ndim != 1 or relaxed.dtype.kind not in 'iu' or np.any(relaxed[1:] <= relaxed[:-1])
                or np.any(relaxed < n) or np.any(relaxed >= n+e+f) or np.isin(relaxed, arrays['cad_quads']).any()):
            raise ValueError('Only shared interior edge/face nodes can be relaxed.')
        if len(relaxed):
            nominal = xyz.copy()
            edge_nodes, face_nodes = np.split(relaxed, [np.searchsorted(relaxed, n+e)])
            a, b = edges[edge_nodes-n].T
            nominal[edge_nodes] = controls[a]+(controls[b]-controls[a])/2
            a, b, c = faces[face_nodes-n-e].T
            nominal[face_nodes] = controls[a]+((controls[b]-controls[a])+(controls[c]-controls[a]))/3
            if np.any(np.all(nominal[relaxed] == xyz[relaxed], axis=1)):
                raise ValueError('Saved shared-node relaxation includes unchanged coordinates.')
    split_weights = arrays.get(_WEIGHTS)
    if adaptive_floor is not None:
        if (split_weights is None or split_weights.shape != (m, 4) or split_weights.dtype != np.float64
                or not np.isfinite(split_weights).all() or np.any(split_weights <= 0)
                or not np.allclose(split_weights.sum(axis=1), 1, rtol=0, atol=4*np.finfo(float).eps)):
            raise ValueError('Invalid interior Tet split center weights.')
    _equal(arrays['parent_tetrahedra'], np.repeat(np.arange(m), 4), 'parent tetrahedra')
    _equal(arrays['part_ids'], np.repeat(source.body_ids, 4), 'body owners')
    _equal(arrays['source_boundary_triangles'], skin, 'original exterior FE skin')
    _equal(arrays['boundary_tags'], np.repeat(source.face_ids[exterior], 3), 'exterior CAD face tags')
    _equal(arrays['boundary_parent_triangles'], np.repeat(exterior, 3), 'exterior skin parents')
    if set(_CAD_ARRAYS) <= arrays.keys():
        for name, expected in _tagged_cad_arrays(source, arrays).items():
            if arrays[name].dtype.kind not in 'iu':
                raise ValueError('CAD-tagged Quad4 arrays must use integer identities.')
            _equal(arrays[name], expected, 'complete CAD-tagged faces: '+name)
    elif len(exterior) != len(source.triangles):
        raise ValueError('A saved conversion must preserve every internal CAD interface Quad4 and owner.')
    edge_index = kernel._indices(edges, np.sort(t[:, kernel._EDGES].reshape(-1, 2), axis=1)).reshape(m, 6)
    oriented = t[:, kernel._FACES].reshape(-1, 3)
    face_index = kernel._indices(faces, np.sort(oriented, axis=1))
    counts = np.bincount(face_index, minlength=f)
    if not np.all(np.bincount(edge_index.ravel(), minlength=e) > 0) or not np.all((counts >= 1) & (counts <= 2)):
        raise ValueError('Unused or nonmanifold source edges/faces.')
    inversions = sum(oriented[:, i] > oriented[:, j] for i in range(3) for j in range(i+1, 3))
    signed = np.bincount(face_index, weights=1-2*(inversions % 2), minlength=f)
    if np.any(signed[counts == 2] != 0):
        raise ValueError('Source interfaces do not have opposite face orientations.')
    skin_face_index = kernel._indices(faces, np.sort(skin, axis=1))
    _equal(np.sort(skin_face_index), np.flatnonzero(counts == 1), 'complete free-face inventory')
    first = np.empty(f, np.int64)
    first[face_index] = np.arange(len(face_index))
    outward = oriented[first[skin_face_index]]
    face_index = face_index.reshape(m, 4)
    edge_lookup = {tuple(row): i for i, row in enumerate(kernel._EDGES)}
    face_lookup = {tuple(sorted(row)): i for i, row in enumerate(kernel._FACES)}
    for start in range(0, max(e, f, m), 4096):
        check_cancelled(cancel)
        stop = start + 4096
        row = edges[start:stop]
        _equal(nominal[n+start:n+min(stop, e)], controls[row[:, 0]]+(controls[row[:, 1]]-controls[row[:, 0]])/2, 'edge midpoints')
        row = faces[start:stop]
        _equal(nominal[n+e+start:n+e+min(stop, f)], controls[row[:, 0]]+((controls[row[:, 1]]-controls[row[:, 0]])+(controls[row[:, 2]]-controls[row[:, 0]]))/3,
               'face centroids')
        if start >= m:
            continue
        parent = controls[t[start:stop]]
        centers = parent[:, 0]+np.sum(parent[:, 1:]-parent[:, :1], axis=1)/4
        if split_weights is not None:
            from ..reconstruction.tet_hex_optimization import jacobian_lower_bounds, weighted_centers
            weights = split_weights[start:stop]
            changed = np.any(weights != .25, axis=1)
            centers[changed] = weighted_centers(parent[changed], weights[changed])
            modified = np.flatnonzero(changed)+start
            for pos in range(0, len(modified), 128):
                children = (4*modified[pos:pos+128, None]+np.arange(4)).ravel()
                if not np.all(jacobian_lower_bounds(xyz[cells[children]]) > 0):
                    raise ValueError('Modified Hex8 has no positive full-cell Bernstein certificate.')
        _equal(xyz[n+e+f+start:n+e+f+min(stop, m)], centers, 'cell split centers')
        expected = np.empty((len(parent), 4, 8), np.int64)
        for i, (v, a, b, c) in enumerate(kernel._FRAMES):
            def edge(j, k):
                return n + edge_index[start:stop, edge_lookup[tuple(sorted((j, k)))]]
            def face(j, k, l):
                return n + e + face_index[start:stop, face_lookup[tuple(sorted((j, k, l)))]]
            expected[:, i] = np.column_stack((t[start:stop, v], edge(v, a), face(v, a, b), edge(v, b),
                edge(v, c), face(v, a, c), n+e+f+np.arange(start, min(stop, m)), face(v, b, c)))
        _equal(cells[4*start:4*stop], expected.reshape(-1, 8), 'every physical child Hex8')
    boundary_edges = np.stack((outward[:, (0, 1)], outward[:, (1, 2)], outward[:, (2, 0)]), axis=1)
    mid = n + kernel._indices(edges, np.sort(boundary_edges.reshape(-1, 2), axis=1)).reshape(-1, 3)
    for corner in range(3):
        expected = np.column_stack((outward[:, corner], mid[:, corner], n+e+skin_face_index, mid[:, (corner-1) % 3]))
        _equal(arrays['boundary_quads'][corner::3], expected, 'every oriented boundary Quad4')
    parent = p[t]
    volumes = np.linalg.det(np.swapaxes(parent[:, 1:]-parent[:, :1], 1, 2)) / 6
    if not np.isfinite(volumes).all() or np.any(volumes <= 0):
        raise ValueError('Source Tet4 volume must be finite and positive.')
    _equal(arrays['source_tetrahedron_volumes'], volumes, 'source volume')
    quality = kernel._quality(xyz, cells, cancel)
    for name in _QUALITY:
        _equal(arrays['quality_'+name], getattr(quality, name), 'full quality: '+name)
    if adaptive_floor is not None:
        parent = controls[t]
        volumes = np.linalg.det(np.swapaxes(parent[:, 1:]-parent[:, :1], 1, 2)) / 6
        if not np.isfinite(volumes).all() or np.any(volumes <= 0):
            raise ValueError('Every optimized control tetrahedron must retain positive volume.')
        original = _physical_baseline(source, arrays, cancel)
        _equal(arrays[_BASELINE], original, 'original corner/Gauss quality')
        if not _nonregressing(original, quality.minimum_scaled_jacobian, adaptive_floor):
            raise ValueError('Interior THex optimization worsened child quality.')
        for part in np.unique(source.body_ids):
            selected = source.body_ids == part
            if not math.isclose(volumes[selected].sum(), arrays['source_tetrahedron_volumes'][selected].sum(), rel_tol=1e-9):
                raise ValueError('Interior THex optimization changed source part volume.')
    fractions = None
    if split_weights is not None:
        from ..reconstruction.tet_hex_optimization import child_volume_fractions
        fractions = child_volume_fractions(split_weights)
    precursor_volume = quality.volume
    if relaxed is not None and len(relaxed):
        from ..reconstruction.tet_hex_optimization import jacobian_lower_bounds
        moved = np.zeros(len(xyz), bool)
        moved[relaxed] = True
        affected = np.flatnonzero(np.any(moved[cells], axis=1))
        precursor_volume = quality.volume.copy()
        for start in range(0, len(affected), 256):
            group = affected[start:start+256]
            if not np.all(jacobian_lower_bounds(xyz[cells[group]]) > 0):
                raise ValueError('Relaxed Hex8 has no positive full-cell Bernstein certificate.')
            precursor_volume[group] = kernel._quality(nominal, cells[group], cancel).volume
        for part in np.unique(source.body_ids):
            selected = source.body_ids == part
            if not math.isclose(quality.volume[arrays['part_ids'] == part].sum(), arrays['source_tetrahedron_volumes'][selected].sum(), rel_tol=1e-9):
                raise ValueError('Relaxed Hex8 change the enclosed source part volume.')
    kernel._check_child_volumes(controls, t, nominal, cells, precursor_volume, volumes, cancel, fractions=fractions)
    return quality


def _physical_baseline(source, arrays, cancel=None):
    """Evaluate initial Hex coordinates for changed stars, reuse untouched children exactly."""
    p, t = source.points, source.tetrahedra
    edges, faces = arrays['source_edges'], arrays['source_faces']
    n, e, f = len(p), len(edges), len(faces)
    result = arrays['quality_minimum_scaled_jacobian'].copy()
    moved = np.any(arrays['points'][:n] != p, axis=1)
    changed = moved[t].any(axis=1) | np.any(arrays[_WEIGHTS] != .25, axis=1)
    if len(arrays[_RELAXED]):
        relaxed = np.zeros(len(arrays['points']), bool)
        relaxed[arrays[_RELAXED]] = True
        changed |= relaxed[arrays['hexahedra']].reshape(len(t), 32).any(axis=1)
    changed = np.flatnonzero(changed)
    for start in range(0, len(changed), 512):
        check_cancelled(cancel)
        parents = changed[start:start+512]
        ids = (4*parents[:, None]+np.arange(4)).ravel()
        nodes, local = np.unique(arrays['hexahedra'][ids], return_inverse=True)
        original = np.empty((len(nodes), 3))
        splits = np.searchsorted(nodes, [n, n+e, n+e+f])
        vertices, midpoints, face_points, centers = np.split(nodes, splits)
        original[:splits[0]] = p[vertices]
        a, b = edges[midpoints-n].T
        original[splits[0]:splits[1]] = p[a]+(p[b]-p[a])/2
        a, b, c = faces[face_points-n-e].T
        original[splits[1]:splits[2]] = p[a]+((p[b]-p[a])+(p[c]-p[a]))/3
        coords = p[t[centers-n-e-f]]
        original[splits[2]:] = coords[:, 0]+np.sum(coords[:, 1:]-coords[:, :1], axis=1)/4
        result[ids] = kernel._quality(original, local.reshape(-1, 8), cancel).minimum_scaled_jacobian
    return result


def _nonregressing(before, after, floor):
    # The physical coordinates and summed deficits are evaluated after rounding
    # the affine construction at the input origin. Keep the exact published count.
    return (after.min() >= before.min() and np.count_nonzero(after < floor) <= np.count_nonzero(before < floor)
            and np.linalg.norm(np.maximum(floor-after, 0)) <= np.linalg.norm(np.maximum(floor-before, 0)))


def _convert_arrays(source, exterior, floor, adaptive):
    from ..reconstruction.tet_hex_optimization import child_volume_fractions, improve_cell_centers, improve_control_points
    from ..reconstruction.tet_hex_relaxation import relax_shared_nodes
    from ..reconstruction.hex_cavity_optimization import polish_thex_cavities

    def subdivide(controls, adjust_centers=False):
        result = kernel.subdivide_tet4(controls, source.tetrahedra, part_ids=source.body_ids,
                                      boundary_triangles=source.triangles[exterior], boundary_tags=source.face_ids[exterior])
        arrays = {name: getattr(result, name) for name in _ARRAYS}
        quality = result.quality
        if adjust_centers:
            arrays['points'], quality, weights = improve_cell_centers(controls, source.tetrahedra, result, floor)
            arrays[_WEIGHTS] = weights
            kernel._check_child_volumes(controls, source.tetrahedra, arrays['points'], result.hexahedra,
                                        quality.volume, result.source_tetrahedron_volumes, fractions=child_volume_fractions(weights))
            eligible = np.zeros(len(arrays['points']), bool)
            eligible[len(controls):len(arrays['points'])-len(source.tetrahedra)] = True
            eligible[_tagged_cad_arrays(source, arrays)['cad_quads'].ravel()] = False
            nominal = arrays['points']
            relaxed, quality, moved = relax_shared_nodes(nominal, result.hexahedra, quality, eligible, floor, current_cancellation())
            arrays['points'], quality = polish_thex_cavities(
                relaxed, result.hexahedra, quality, eligible, floor, current_cancellation(),
                center_weights=weights, nominal=nominal)
            if arrays['points'] is not relaxed:
                moved = np.flatnonzero(eligible & np.any(arrays['points'] != nominal, axis=1))
            arrays[_RELAXED] = moved
        arrays['boundary_parent_triangles'] = exterior[arrays['boundary_parent_triangles']]
        arrays.update({'quality_'+name: getattr(quality, name) for name in _QUALITY})
        return arrays

    if not adaptive:
        return subdivide(source.points)
    try:
        controls, _ = improve_control_points(source.points, source.tetrahedra, source.triangles, floor)
        arrays = subdivide(controls, adjust_centers=True)
        baseline = _physical_baseline(source, arrays)
        after = arrays['quality_minimum_scaled_jacobian']
        moved = (len(arrays[_RELAXED]) or np.any(arrays[_WEIGHTS] != .25) or not np.array_equal(controls, source.points))
        gain = (after.min() > baseline.min() or np.count_nonzero(after < floor) < np.count_nonzero(baseline < floor)
                or np.linalg.norm(np.maximum(floor-after, 0)) < np.linalg.norm(np.maximum(floor-baseline, 0)))
        if _nonregressing(baseline, after, floor) and (not moved or gain):
            original = source.points[source.tetrahedra]
            volumes = np.linalg.det(np.swapaxes(original[:, 1:]-original[:, :1], 1, 2))/6
            conserved = all(math.isclose(arrays['quality_volume'][arrays['part_ids'] == part].sum(),
                                         volumes[source.body_ids == part].sum(), rel_tol=1e-9)
                            for part in np.unique(source.body_ids))
            if conserved:
                arrays['source_tetrahedron_volumes'] = volumes
                arrays[_BASELINE] = baseline
                return arrays
    except (ValueError, FloatingPointError):
        # The float64 physical construction can fail at extreme origins even
        # when the normalized trial succeeded. Retry the canonical construction.
        pass
    arrays = subdivide(source.points)
    arrays[_WEIGHTS] = np.full((len(source.tetrahedra), 4), .25)
    arrays[_RELAXED] = np.array([], dtype=np.int64)
    arrays[_BASELINE] = arrays['quality_minimum_scaled_jacobian'].copy()
    return arrays


def _metrics(source, arrays, floor):
    q = arrays['quality_minimum_scaled_jacobian']
    result = {'source_tetrahedra': len(source.tetrahedra), 'hex8': len(arrays['hexahedra']),
            'source_nodes': len(source.points), 'nodes': len(arrays['points']),
            'boundary_quads': len(arrays['boundary_quads']), 'element_factor': 4,
            'minimum_scaled_jacobian': float(q.min()), 'below_limit': int(np.count_nonzero(q < floor)),
            'minimum_corner_determinant': float(arrays['quality_corner_minimum_determinant'].min()),
            'minimum_gauss_determinant': float(arrays['quality_gauss_minimum_determinant'].min()),
            'source_volume': float(arrays['source_tetrahedron_volumes'].sum()),
            'converted_volume': float(arrays['quality_volume'].sum()),
            'array_bytes': sum(a.nbytes for a in arrays.values()),
            'source_part_volumes': {str(int(part)): float(arrays['source_tetrahedron_volumes'][source.body_ids == part].sum())
                                    for part in np.unique(source.body_ids)},
            'part_volumes': {str(int(part)): float(arrays['quality_volume'][arrays['part_ids'] == part].sum())
                             for part in np.unique(source.body_ids)}}
    if 'cad_quads' in arrays:
        result.update(cad_quads=len(arrays['cad_quads']), cad_faces=len(np.unique(arrays['cad_quad_face_ids'])),
                      internal_cad_quads=len(arrays['cad_quads'])-len(arrays['boundary_quads']))
    if _BASELINE in arrays:
        baseline = arrays[_BASELINE]
        result.update(original_minimum_scaled_jacobian=float(baseline.min()),
                      original_below_limit=int(np.count_nonzero(baseline < floor)),
                      moved_split_centers=int(np.any(arrays[_WEIGHTS] != .25, axis=1).sum()),
                      relaxed_shared_nodes=len(arrays[_RELAXED]),
                      moved_interior_nodes=int(np.any(arrays['points'][:len(source.points)] != source.points, axis=1).sum()))
    return result


def _folder(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        return path
    if path.name not in ('archive.json', 'report.json'):
        raise ValueError('Choose a Tet-to-Hex archive.json or report.json.')
    return path.parent


def _assets(folder, cancel=None):
    manifest = json.loads((folder/'archive.json').read_text(encoding='utf8'))
    if manifest.get('format') != _FORMAT or manifest.get('version') not in (1, 2, 3):
        raise ValueError('Unsupported Tet-to-Hex package.')
    cad_manifest = json.loads((folder/'source-tet/archive.json').read_text(encoding='utf8'))
    cad_name = cad_manifest.get('source')
    if not isinstance(cad_name, str) or Path(cad_name).name != cad_name:
        raise ValueError('Invalid packaged CAD asset name.')
    roles = {'source': 'source-tet/'+cad_name, 'source_tet': 'source-tet/mesh.npz',
             'source_report': 'source-tet/report.json', 'source_archive': 'source-tet/archive.json',
             'converted': 'hex.npz', 'request': 'request.json', 'report': 'report.json'}
    if set(manifest.get('sha256', {})) != set(roles.values()):
        raise ValueError('The complete source Tet, CAD and converted output package is required.')
    result = []
    for role, name in roles.items():
        digest = _digest(folder/name, cancel)
        if manifest['sha256'][name] != digest:
            raise PrepError('candidate_changed', f'Saved Tet-to-Hex asset changed: {name}.')
        result.append(AssetDigest(role, str(folder/name), digest))
    result.append(AssetDigest('conversion_manifest', str(folder/'archive.json'), _digest(folder/'archive.json', cancel)))
    return tuple(result)


def _read(folder, *, verify, cancel=None):
    before = _assets(folder, cancel)
    source = CadMeshArchive.load(folder/'source-tet', cancel)
    request = json.loads((folder/'request.json').read_text(encoding='utf8'))
    report = json.loads((folder/'report.json').read_text(encoding='utf8'))
    settings = request.get('settings', {})
    adaptive = settings.get('algorithm') == _ADAPTIVE
    if settings != _settings(settings.get('minimum_scaled_jacobian'), adaptive):
        raise ValueError('Unsupported or incomplete Tet-to-Hex conversion settings.')
    UUID(request['mesh_uuid'])
    original_paths = request.get('original_input_paths')
    if not isinstance(original_paths, list) or not original_paths or any(not isinstance(p, str) or not p.strip() for p in original_paths):
        raise ValueError('Original input paths must be retained for source protection.')
    originals = {source.mesh.report.get('source_original_path'), report.get('source_original_path')}
    if None in originals or len(originals) != 1 or not originals <= set(original_paths):
        raise ValueError('The original CAD source path is missing or inconsistent.')
    streamed = _streaming(request, adaptive)
    arrays = (_verified_blocks(source.mesh, folder/'hex.npz', cancel)
              if verify and streamed else _load_npz(folder/'hex.npz'))
    version = json.loads((folder/'archive.json').read_text(encoding='utf8'))['version']
    if version >= 2 and not set(_CAD_ARRAYS) <= arrays.keys():
        raise ValueError('A conversion must preserve all tagged CAD faces, including internal interfaces.')
    if (version == 3) != adaptive or adaptive != (_BASELINE in arrays):
        raise ValueError('The conversion algorithm and stored physical baseline disagree.')
    if verify and not streamed:
        _verify_arrays(source.mesh, arrays, cancel, adaptive_floor=settings['minimum_scaled_jacobian'] if adaptive else None)
    metrics = _metrics(source.mesh, arrays, request['settings']['minimum_scaled_jacobian'])
    if report.get('source_kind') != SOURCE_KIND or report.get('metrics') != metrics:
        raise ValueError('Saved Tet-to-Hex report differs from its physical arrays.')
    if before != _assets(folder, cancel):
        raise PrepError('candidate_changed', 'Saved Tet-to-Hex files changed while being inspected.')
    return TetHexCandidate(folder, source, arrays, request, report, before)


def _run(operation, folder, *, cancel=None, coordinates=None, expected_assets=None):
    cancel = current_cancellation(cancel)
    with tempfile.TemporaryDirectory(prefix='caelab-tet-hex-worker-') as temporary:
        result = Path(temporary)/'result.json'
        command = [sys.executable, '-m', __name__, operation, str(folder), str(result)]
        if coordinates is not None:
            np.save(Path(temporary)/'coordinates.npy', coordinates, allow_pickle=False)
            _json(Path(temporary)/'assets.json', [a.__dict__ for a in expected_assets])
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[2]), env.get('PYTHONPATH'))))
        process = OwnedMeshingProcess(command, env=env, cancel=cancel, timeout=180).run()
        if not result.exists():
            raise PrepError('tet_hex_worker', 'The isolated Tet-to-Hex operation did not complete.', {'reason': process.stdout[-2000:]})
        value = json.loads(result.read_text(encoding='utf8'))
        if process.returncode or not value.get('ok'):
            raise PrepError('tet_hex_worker', value.get('error', 'Tet-to-Hex worker rejected the candidate.'))
        return value


@dataclass(frozen=True)
class TetHexCandidate:
    folder: Path
    source: CadMeshArchive
    arrays: dict
    request: dict
    report: dict
    assets: tuple

    @property
    def admissible(self):
        floor = _settings(self.request['settings']['minimum_scaled_jacobian'])['minimum_scaled_jacobian']
        a = self.arrays
        return bool(np.all(a['quality_minimum_scaled_jacobian'] >= floor)) and all(math.isclose(
            float(a['quality_volume'][a['part_ids'] == part].sum()),
            float(a['source_tetrahedron_volumes'][self.source.mesh.body_ids == part].sum()), rel_tol=1e-9)
            for part in np.unique(self.source.mesh.body_ids))

    @property
    def native(self):
        return self.to_native_mesh()

    def to_native_mesh(self, *, length_unit=None):
        if length_unit is not None and length_unit != self.source.mesh.report['coordinate_unit']:
            raise PrepError('unit_mismatch', 'Tet-to-Hex coordinate units cannot be changed by relabeling.')
        if _assets(self.folder) != self.assets:
            raise PrepError('candidate_changed', 'Tet-to-Hex source assets changed.')
        floor = _settings(self.request['settings']['minimum_scaled_jacobian'])['minimum_scaled_jacobian']
        below = int(np.count_nonzero(self.arrays['quality_minimum_scaled_jacobian'] < floor))
        if below:
            raise PrepError('mesh_quality',
                f"{below:,} Hex8 elements are below the scaled Jacobian limit "
                f"{self.request['settings']['minimum_scaled_jacobian']:g}; preview is available, adoption is blocked.")
        if not self.admissible:
            raise PrepError('native_precision', 'Float64 subdivision does not preserve the original Tet part volumes within the native 1e-9 relative volume contract.')
        # Native tuples are intentionally absent from conversion, saving and preview.
        require_memory(len(self.arrays['points'])*256 + len(self.arrays['hexahedra'])*640,
                       label='Native Tet-to-Hex candidate')
        return _native(self)

    def save(self, parent, cancel=None):
        if _assets(self.folder, cancel) != self.assets:
            raise PrepError('candidate_changed', 'Tet-to-Hex source assets changed.')
        parent = Path(parent).expanduser().resolve()
        if not parent.is_dir():
            raise ValueError('Choose an existing destination folder.')
        with tempfile.TemporaryDirectory(prefix='.tet-hex-', dir=parent) as temporary:
            staged = Path(temporary)/'package'
            staged.mkdir()
            for asset in self.assets:
                check_cancelled(cancel)
                relative = Path(asset.path).relative_to(self.folder)
                (staged/relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(asset.path, staged/relative)
                if _digest(staged/relative, cancel) != asset.sha256:
                    raise PrepError('candidate_changed', 'A Tet-to-Hex package changed while saving.')
            return _publish(staged, parent, cancel)


def _native(candidate):
    a = candidate.arrays
    identifier = UUID(candidate.request['mesh_uuid'])
    part_ids = sorted(map(int, np.unique(a['part_ids'])))
    uuids = {part: str(uuid5(identifier, f'original Tet body {part}')) for part in part_ids}
    parts = tuple(MeshPart(uuids[part], 3, part, f'Converted Tet body {part}',
                           tuple(map(int, np.flatnonzero(a['part_ids'] == part)+1))) for part in part_ids)
    def nodes_iter():
        for i, xyz in enumerate(a['points']):
            if i % 4096 == 0:
                check_cancelled(current_cancellation())
            yield MeshNode(i+1, tuple(map(float, xyz)))
    def cells_iter():
        for i, (cell, part) in enumerate(zip(a['hexahedra'], a['part_ids'])):
            if i % 4096 == 0:
                check_cancelled(current_cancellation())
            yield MeshCell(i+1, 3, 5, 'Hexahedron 8', 1, tuple(map(int, cell+1)), uuids[int(part)])
    nodes, cells = tuple(nodes_iter()), tuple(cells_iter())
    omitted = len(a.get('cad_quads', a['boundary_quads']))
    inventory = (CellInventory(2, 3, 'Quadrilateral 4', 1, omitted, 'boundary', True),
                 CellInventory(3, 5, 'Hexahedron 8', 1, len(cells), 'physical', True))
    unused = tuple(map(int, np.setdiff1d(np.arange(len(nodes)), np.unique(a['hexahedra']))+1))
    return NativeMesh(nodes, cells, parts, candidate.source.mesh.report['coordinate_unit'], None,
                      str(identifier), 3, inventory, omitted, unused, candidate.assets, SOURCE_KIND)


def load_tet_hex_candidate(path, *, cancel=None):
    folder = _folder(path)
    checked = _run('inspect', folder, cancel=cancel)
    candidate = _read(folder, verify=False, cancel=cancel)
    if [a.__dict__ for a in candidate.assets] != checked['assets']:
        raise PrepError('candidate_changed', 'Tet-to-Hex package changed after isolated inspection.')
    return candidate


def _publish(staged, parent, cancel):
    destination = parent/('tet-hex-'+uuid4().hex)
    reservation = parent/('.'+destination.name+'.lock')
    published = reserved = False
    try:
        with reservation.open('x'):
            pass
        reserved = True
        check_cancelled(cancel)
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(staged, destination)  # Destination absent: compatible with Windows.
        published = True
        check_cancelled(cancel)
        return destination
    except BaseException:
        if published:
            shutil.rmtree(destination)
        raise
    finally:
        if reserved:
            reservation.unlink(missing_ok=True)


def convert_tet4_archive(archive, parent, *, minimum_scaled_jacobian=.1, cancel=None,
                         existing_subdivision=None, adaptive_quality=False, stream_canonical=False):
    """Create a new complete neutral package; the original candidate stays intact.

    ``existing_subdivision`` imports and fully verifies a previously computed
    subdivision, so recovered evidence does not require another conversion.
    With adaptive_quality, interior controls and split nodes of deficient Hex8
    patches may move. Every original CAD facet and the complete original Tet package remain available.
    With stream_canonical, a compact global index and bounded blocks avoid
    holding temporary child arrays for the whole subdivision at once. The
    complete final candidate must still fit in memory.
    """
    settings = _settings(minimum_scaled_jacobian, adaptive_quality)
    _streaming({'stream_canonical': stream_canonical}, adaptive_quality)
    parent = Path(parent).expanduser().resolve()
    if not parent.is_dir() or archive.mesh.dimension != 3 or not len(archive.mesh.tetrahedra):
        raise ValueError('Choose an existing output folder and a complete Tet4 candidate.')
    with tempfile.TemporaryDirectory(prefix='.tet-hex-', dir=parent) as temporary:
        staged = Path(temporary)/'package'
        staged.mkdir()
        source = archive.save(staged, cancel)
        source.rename(staged/'source-tet')
        original = archive.mesh.report.get('source_original_path', archive.mesh.report['source_path'])
        inputs = list(dict.fromkeys([original, archive.mesh.report['source_path']]))
        source_folder = Path(archive.mesh.report['source_path']).parent
        if Path(archive.mesh.report['source_path']).name.startswith('source.'):
            inputs.extend(str(source_folder/name) for name in ('archive.json', 'report.json', 'mesh.npz') if (source_folder/name).is_file())
        if existing_subdivision is not None:
            inputs.append(str(Path(existing_subdivision).expanduser().resolve()))
        request = {'mesh_uuid': str(uuid4()), 'settings': settings, 'original_input_paths': inputs}
        if stream_canonical:
            from . import tet_hex_stream
            tet_hex_stream.preflight(archive.mesh)
            request['stream_canonical'] = True
        else:
            require_memory(len(archive.mesh.points)*24+len(archive.mesh.tetrahedra)*4096,
                           label='Tet-to-Hex working arrays')
        _json(staged/'request.json', request)
        if existing_subdivision is not None:
            shutil.copyfile(existing_subdivision, staged/'hex.npz')
        checked = _run('recover' if existing_subdivision is not None else 'convert', staged, cancel=cancel)
        destination = _publish(staged, parent, cancel)
    try:
        candidate = _read(destination, verify=False, cancel=cancel)
        # Relocation changes asset paths but not content or roles.
        if [(a.kind, a.sha256) for a in candidate.assets] != [(a['kind'], a['sha256']) for a in checked['assets']]:
            raise PrepError('candidate_changed', 'Published Tet-to-Hex package differs from its checked output.')
        return candidate
    except BaseException:
        shutil.rmtree(destination)
        raise


def _worker_build(folder, recover):
    archive = CadMeshArchive.load(folder/'source-tet')
    request = json.loads((folder/'request.json').read_text(encoding='utf8'))
    adaptive = request['settings']['algorithm'] == _ADAPTIVE
    floor = request['settings']['minimum_scaled_jacobian']
    settings = _settings(floor, adaptive)
    if request['settings'] != settings:
        raise ValueError('Unsupported conversion settings.')
    source = archive.mesh
    streamed = _streaming(request, adaptive)
    if not streamed:
        exterior = _source_face_roles(source)
    if streamed and recover:
        arrays = _verified_blocks(source, folder/'hex.npz')
    elif streamed:
        from . import tet_hex_stream
        arrays = tet_hex_stream.construct(source)
    elif recover:
        arrays = _load_npz(folder/'hex.npz')
        if (_BASELINE in arrays) != adaptive:
            raise ValueError('Recovered arrays must match the requested conversion algorithm.')
        _verify_arrays(source, arrays, adaptive_floor=floor if adaptive else None)
    else:
        arrays = _convert_arrays(source, exterior, floor, adaptive)
    if streamed:
        require_disk(folder, sum(a.nbytes for a in arrays.values()) + (1 << 20),
                     label='Canonical THex archive')
        np.savez(folder/'hex.npz', **arrays)
    else:
        arrays.update(_tagged_cad_arrays(source, arrays))
        np.savez_compressed(folder/'hex.npz', **arrays)
    original = source.report.get('source_original_path', source.report['source_path'])
    _json(folder/'report.json', {'source_kind': SOURCE_KIND, 'source_original_path': original,
          'metrics': _metrics(source, arrays, settings['minimum_scaled_jacobian']),
          'scope': ('Interior controls, cell centers and shared edge/face nodes optimized against 8 corner and 8 Gauss-point scaled Jacobians. '
                    'Original CAD-tagged linear FE faces are fixed.' if adaptive else
                    'Linear FE subdivision only; original FE skin preserved, no CAD projection or quality improvement.')})
    cad_manifest = json.loads((folder/'source-tet/archive.json').read_text(encoding='utf8'))
    files = ['request.json', 'report.json', 'hex.npz', 'source-tet/archive.json',
             'source-tet/report.json', 'source-tet/mesh.npz', 'source-tet/'+cad_manifest['source']]
    _json(folder/'archive.json', {'format': _FORMAT, 'version': 3 if adaptive else 2,
                                'sha256': {name: _digest(folder/name) for name in files}})
    return _assets(folder)


def read_native_admission(native, *, solver_gate=None):
    """Re-admit arrays and compare every caller-supplied native field in place."""
    from .generated_admission import GeneratedSolidAdmission
    if solver_gate is not None:
        solver_gate(native)
    manifest = [a for a in native.assets if isinstance(a, AssetDigest) and a.kind == 'conversion_manifest']
    if len(manifest) != 1:
        raise PrepError('invalid_native_mesh', 'A complete Tet-to-Hex conversion package is required.')
    candidate = load_tet_hex_candidate(manifest[0].path)
    a = candidate.arrays
    if solver_gate is not None and not candidate.admissible:
        # Same explicit quality/precision error, before allocating native tuples.
        candidate.to_native_mesh()
    if (native.assets != candidate.assets or native.groups or native.source_kind != SOURCE_KIND
            or native.dimension != 3 or native.geometry_resource_uuid is not None
            or native.mesh_uuid != candidate.request['mesh_uuid']
            or native.length_unit != candidate.source.mesh.report['coordinate_unit']
            or len(native.nodes) != len(a['points']) or len(native.elements) != len(a['hexahedra'])):
        raise PrepError('invalid_native_mesh', 'Native candidate differs from its complete Tet-to-Hex source assets.')
    identifier = UUID(native.mesh_uuid)
    part_ids = sorted(map(int, np.unique(a['part_ids'])))
    uuids = {part: str(uuid5(identifier, f'original Tet body {part}')) for part in part_ids}
    expected_parts = tuple(MeshPart(uuids[part], 3, part, f'Converted Tet body {part}',
        tuple(map(int, np.flatnonzero(a['part_ids'] == part)+1))) for part in part_ids)
    omitted = len(a.get('cad_quads', a['boundary_quads']))
    expected_inventory = (CellInventory(2, 3, 'Quadrilateral 4', 1, omitted, 'boundary', True),
                          CellInventory(3, 5, 'Hexahedron 8', 1, len(a['hexahedra']), 'physical', True))
    expected_unused = tuple(map(int, np.setdiff1d(np.arange(len(a['points'])), np.unique(a['hexahedra']))+1))
    if (native.parts != expected_parts or native.inventory != expected_inventory
            or native.omitted_boundary_cells != omitted or native.unused_node_ids != expected_unused):
        raise PrepError('invalid_native_mesh', 'Native Tet-to-Hex part ownership or inventory changed.')
    for i, (node, xyz) in enumerate(zip(native.nodes, a['points'])):
        if node != MeshNode(i+1, tuple(map(float, xyz))):
            raise PrepError('invalid_native_mesh', 'Native Tet-to-Hex coordinates changed.')
    for i, (cell, conn, part) in enumerate(zip(native.elements, a['hexahedra'], a['part_ids'])):
        if cell != MeshCell(i+1, 3, 5, 'Hexahedron 8', 1, tuple(map(int, conn+1)), uuids[int(part)]):
            raise PrepError('invalid_native_mesh', 'Native Tet-to-Hex physical connectivity changed.')
    # Original linear Tet volume is the contract, not a possibly altered child sum.
    volumes = {int(k): v for k, v in candidate.report['metrics']['source_part_volumes'].items()}
    return GeneratedSolidAdmission(native, candidate.request['settings']['minimum_scaled_jacobian'],
                                    0., volumes, candidate.report['source_original_path'])


def validate_native_coordinates(admission, coordinates):
    native = admission.mesh
    if (len(coordinates) != len(native.nodes) or set(coordinates) != set(range(1, len(native.nodes)+1))
            or any(len(row) != 3 or not all(map(math.isfinite, row)) for row in coordinates.values())):
        raise PrepError('native_precision', 'Native Tet-to-Hex coordinates are incomplete or nonfinite.')
    values = np.array([coordinates[i] for i in range(1, len(native.nodes)+1)])
    manifest = next(a.path for a in native.assets if a.kind == 'conversion_manifest')
    try:
        report = _run('round', Path(manifest).parent, coordinates=values, expected_assets=native.assets)['quality']
    except PrepError as error:
        raise PrepError('native_precision', 'Native Tet-to-Hex SDK geometry validation failed.',
                        {'reason': str(error)}) from error
    row = report['by_type'].get('hex8', {})
    if (set(report['by_type']) != {'hex8'} or row.get('count') != len(native.elements)
            or row.get('invalid_element_ids') or any(not math.isfinite(row.get(key, float('nan')))
            or row[key] <= 0 or row[key] < floor for key, floor in {
                'min_scaled_jacobian': admission.minimum_scaled_jacobian,
                'min_sdk_scaled_jacobian': 0., 'min_sicn': 0., 'min_det_jacobian': 0.}.items())):
        raise PrepError('native_precision', 'Native field rounding violates the complete Hex8 SDK quality checks.')
    for tag, expected in admission.volumes.items():
        actual = report['by_volume'][str(tag+1)]['mesh_volume']
        if not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=1e-9):
            raise PrepError('native_precision', 'Native coordinates changed the original Tet part volume.')


def _worker_round(folder, temporary):
    import gmsh
    from ..adapters.gmsh_quality import inspect_mesh_quality
    expected = tuple(AssetDigest(**value) for value in json.loads((temporary/'assets.json').read_text(encoding='utf8')))
    if _assets(folder) != expected:
        raise ValueError('Tet-to-Hex source assets changed before native precision validation.')
    arrays = _load_npz(folder/'hex.npz')
    report = json.loads((folder/'report.json').read_text(encoding='utf8'))
    points = np.load(temporary/'coordinates.npy', allow_pickle=False)
    if points.shape != arrays['points'].shape or not np.isfinite(points).all():
        raise ValueError('Invalid native coordinate array.')
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.option.setNumber('General.NumThreads', 1)
        parts = sorted(map(int, np.unique(arrays['part_ids'])))
        for part in parts:
            gmsh.model.addDiscreteEntity(3, part+1)
        gmsh.model.mesh.addNodes(3, parts[0]+1, np.arange(1, len(points)+1), points.ravel())
        for part in parts:
            selected = np.flatnonzero(arrays['part_ids'] == part)
            gmsh.model.mesh.addElementsByType(part+1, 5, selected+1, (arrays['hexahedra'][selected]+1).ravel())
        quality = inspect_mesh_quality(gmsh, cad_volumes={int(k)+1: v for k, v in report['metrics']['source_part_volumes'].items()})
    finally:
        gmsh.finalize()
    if _assets(folder) != expected:
        raise ValueError('Tet-to-Hex source assets changed during native precision validation.')
    return quality


if __name__ == '__main__':
    operation, path, result_path = sys.argv[1:]
    try:
        if operation in ('convert', 'recover'):
            assets = _worker_build(Path(path), operation == 'recover')
        elif operation == 'inspect':
            assets = _read(Path(path), verify=True).assets
        elif operation == 'round':
            quality = _worker_round(Path(path), Path(result_path).parent)
            assets = _assets(Path(path))
        else:
            raise ValueError('Unknown Tet-to-Hex worker operation.')
        result = {'ok': True, 'assets': [asset.__dict__ for asset in assets]}
        if operation == 'round':
            result['quality'] = quality
    except Exception as error:
        result = {'ok': False, 'error': f'{type(error).__name__}: {error}'}
    _json(result_path, result)
    raise SystemExit(0 if result['ok'] else 1)
