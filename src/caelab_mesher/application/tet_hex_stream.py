"""Canonical THex in bounded parent blocks with a single global node numbering.

Input is a complete, validated linear CadMesh. The compact index is built from
all Tet4 cells at once, including ownership and orientation across block cuts.
Quality arrays and Hex connectivity can then be produced one block at a time.
"""
from __future__ import annotations

import numpy as np

from ..reconstruction import tet_hex as kernel
from ..reconstruction.meshing_process import check_cancelled
from .storage import require_memory


def _pack(rows, base):
    # The public entry point bounds base**3 to 2**63. Lexicographic order
    # therefore matches the original np.unique(axis=0), without hash collisions.
    keys = rows[:, 0].astype(np.int64)
    for j in range(1, rows.shape[1]):
        keys *= base
        keys += rows[:, j].astype(np.int64, copy=False)
    return keys


def _lookup(sorted_keys, rows, base):
    keys = _pack(np.sort(rows, axis=1), base)
    ids = np.searchsorted(sorted_keys, keys)
    if np.any(ids == len(sorted_keys)) or not np.array_equal(sorted_keys[ids], keys):
        raise ValueError('CAD boundary is missing from the source tetrahedra')
    return ids


def _rank(tets, pattern, base, cancel):
    """Return packed sorted entities and their compact IDs at each Tet corner."""
    keys = np.empty((len(tets), len(pattern)), np.int64)
    parity = np.empty(keys.shape, bool) if pattern.shape[1] == 3 else None
    for i in range(0, len(tets), 32768):
        check_cancelled(cancel)
        rows = tets[i:i+32768, pattern].reshape(-1, pattern.shape[1])
        if parity is not None:
            a, b, c = rows.T
            parity[i:i+32768] = ((a > b) ^ (b > c) ^ (a > c)).reshape(-1, len(pattern))
        rows.sort(axis=1)
        keys[i:i+32768] = _pack(rows, base).reshape(-1, len(pattern))
    order = np.argsort(keys.ravel())
    sorted_keys = keys.ravel()[order]
    del keys
    check_cancelled(cancel)
    starts = np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]
    entities = sorted_keys[starts]
    del sorted_keys
    ids = np.empty(len(order), dtype=np.int32)
    ids[order] = np.cumsum(starts, dtype=np.int32)-1
    ids = ids.reshape(-1, len(pattern))
    if parity is None:
        return entities, ids
    first = np.flatnonzero(starts)
    counts = np.diff(np.r_[first, len(order)])
    if counts.max() > 2:
        raise ValueError('Source tetrahedra contain a nonmanifold face')
    head, tail = order[first], order[first+counts-1]
    # The orientation check also rejects duplicate positive tetrahedra.
    if np.any((head != tail) & (parity.ravel()[head] == parity.ravel()[tail])):
        raise ValueError('Shared tetrahedron faces must have opposite orientations')
    return entities, ids, head, tail


def _cad(source, faces, first, last):
    """Match all exterior CAD triangles and every interface across materials."""
    tets, tri = source.tetrahedra, source.triangles
    index = _lookup(faces, tri, len(source.points))
    if len(np.unique(index)) != len(index):
        raise ValueError('Duplicate CAD triangle')
    free = first == last
    exterior = np.flatnonzero(free[index])
    if len(exterior) != np.count_nonzero(free):
        raise ValueError('Missing exterior CAD triangle')
    a, b = source.body_ids[first//4], source.body_ids[last//4]
    for tag in np.unique(source.face_ids):
        owners = source.report['cad_face_bodies'][int(tag)]
        if any(not s.startswith('solid:') or not s[6:].isdigit() for s in owners):
            raise ValueError('A CAD face must carry solid ownership')
        parts = sorted(int(s[6:]) for s in owners)
        ids = index[source.face_ids == tag]
        if (len(parts) not in (1, 2) or np.any(np.minimum(a[ids], b[ids]) != parts[0])
                or np.any(np.maximum(a[ids], b[ids]) != parts[-1])
                or (len(parts) == 2 and np.any(free[ids]))):
            raise ValueError('CAD face ownership differs from its adjacent tetrahedra')
    shared = a != b
    shared[index] = False
    if np.any(shared):
        raise ValueError('Missing internal CAD interface')
    face = first[index[exterior]]
    outward = tets[face[:, None]//4, kernel._FACES[face % 4]]
    return index, exterior, outward


def _unpack(keys, base, width):
    out = np.empty((len(keys), width), np.int64)
    for i in range(width-1, 0, -1):
        keys, out[:, i] = np.divmod(keys, base)
    out[:, 0] = keys
    return out


def _quads(tri, face_ids, edges, base):
    ring = tri[:, ((0, 1), (1, 2), (2, 0))]
    mid = base + _lookup(edges, ring.reshape(-1, 2), base).reshape(-1, 3)
    result = np.empty((len(tri), 3, 4), np.int64)
    result[:, :, 0] = tri
    result[:, :, 1] = mid
    result[:, :, 2] = base + len(edges) + face_ids[:, None]
    result[:, :, 3] = np.roll(mid, 1, axis=1)
    return result.reshape(-1, 4)


def preflight(source):
    # Covers the two sorts, ownership arrays, coordinates, boundary arrays
    # and scratch. Output allocation is checked separately once sizes are known.
    required = (1024*len(source.tetrahedra) + 640*len(source.triangles)
                + 24*len(source.points))
    require_memory(required, label='Canonical THex global index')


def build_index(source, cancel=None):
    """Build global edge and face IDs and retain the complete tagged CAD skin."""
    check_cancelled(cancel)
    p = np.asarray(source.points, dtype=np.float64)
    tets, tri = source.tetrahedra, source.triangles
    n, m = len(p), len(tets)
    if (source.dimension != 3 or not m or n > 2**21 or m > np.iinfo(np.int32).max//6
            or not np.isfinite(p).all() or tets.min() < 0 or tets.max() >= n
            or not len(tri) or tri.min() < 0 or tri.max() >= n):
        raise ValueError('Expected a complete linear Tet4 source within the packed index domain')
    preflight(source)
    volumes = np.empty(m)
    centers = np.empty((m, 3))
    for i in range(0, m, 32768):
        check_cancelled(cancel)
        parent = p[tets[i:i+32768]]
        delta = parent[:, 1:]-parent[:, :1]
        volumes[i:i+32768] = np.linalg.det(delta.swapaxes(1, 2))/6
        centers[i:i+32768] = parent[:, 0]+np.sum(delta, axis=1)/4
    if not np.isfinite(volumes).all() or volumes.min() <= 0:
        raise ValueError('Expected positive finite Tet4 volumes')
    faces, face_ids, first, last = _rank(tets, kernel._FACES, n, cancel)
    cad, exterior, outward = _cad(source, faces, first, last)
    del first, last
    edges, edge_ids = _rank(tets, kernel._EDGES, n, cancel)
    nface = n + len(edges)
    offset = nface + len(faces)
    points = np.empty((offset+m, 3))
    points[:n] = p
    points[offset:] = centers
    del centers
    for start in range(0, len(edges), 65536):
        check_cancelled(cancel)
        a, b = np.divmod(edges[start:start+65536], n)
        points[n+start:n+start+len(a)] = p[a]+(p[b]-p[a])/2
    for start in range(0, len(faces), 65536):
        check_cancelled(cancel)
        a, b, c = _unpack(faces[start:start+65536], n, 3).T
        points[nface+start:nface+start+len(a)] = p[a]+((p[b]-p[a])+(p[c]-p[a]))/3
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite THex points')
    return dict(points=points, source_tetrahedron_volumes=volumes,
                edge_ids=edge_ids, face_ids=face_ids, edges=edges, faces=faces,
                source_boundary_triangles=tri[exterior].astype(np.int64, copy=False),
                boundary_quads=_quads(outward, cad[exterior], edges, n),
                boundary_tags=np.repeat(source.face_ids[exterior], 3),
                boundary_parent_triangles=np.repeat(exterior, 3),
                cad_quads=_quads(tri, cad, edges, n),
                cad_quad_face_ids=np.repeat(source.face_ids, 3),
                cad_quad_parent_triangles=np.repeat(np.arange(len(tri)), 3))


def canonical_block(source, index, start, stop, cancel=None):
    """Construct a complete group of parents using the production quality checks."""
    tets = source.tetrahedra
    if not 0 <= start < stop <= len(tets) or stop-start > 65536:
        raise ValueError('Expected 1 to 65536 contiguous parents')
    check_cancelled(cancel)
    n = len(source.points)
    e, f = len(index['edges']), len(index['faces'])
    points = index['points']
    if len(points) != n+e+f+len(tets):
        raise ValueError('THex index and parent count differ')
    edge = {tuple(row): n+index['edge_ids'][start:stop, i].astype(np.int64)
            for i, row in enumerate(kernel._EDGES)}
    face = {tuple(sorted(row)): n+e+index['face_ids'][start:stop, i].astype(np.int64)
            for i, row in enumerate(kernel._FACES)}
    ids = np.arange(start, stop)
    children = np.empty((len(ids), 4, 8), np.int64)
    for j, (v, a, b, c) in enumerate(kernel._FRAMES):
        children[:, j] = np.column_stack((
            tets[start:stop, v], edge[tuple(sorted((v, a)))], face[tuple(sorted((v, a, b)))],
            edge[tuple(sorted((v, b)))], edge[tuple(sorted((v, c)))], face[tuple(sorted((v, a, c)))],
            n+e+f+ids, face[tuple(sorted((v, b, c)))]))
    children = children.reshape(-1, 8)
    quality = kernel._quality(points, children, cancel)
    kernel._check_child_volumes(points[:n], tets[start:stop], points, children, quality.volume,
                                index['source_tetrahedron_volumes'][start:stop], cancel)
    arrays = {'quality_'+name: getattr(quality, name) for name in quality.__dataclass_fields__}
    return dict(hexahedra=children, parent_tetrahedra=np.repeat(ids, 4),
                part_ids=np.repeat(source.body_ids[start:stop], 4), **arrays)


def _shared_arrays(index):
    return {k: v for k, v in index.items() if k not in ('edge_ids', 'face_ids', 'edges', 'faces')}


def _blocks(source, index, cancel):
    m = len(source.tetrahedra)
    for start in range(0, m, 8192):
        stop = min(m, start+8192)
        yield start, stop, canonical_block(source, index, start, stop, cancel)


def construct(source, cancel=None):
    """Retain final arrays, but never allocate a complete second set of children."""
    index = build_index(source, cancel)
    arrays = _shared_arrays(index)
    m = len(source.tetrahedra)
    # Use actual topology sizes. A child stores eight node IDs, a parent ID,
    # one original body ID and four float64 diagnostics.
    required = (16*len(index['edges']) + 24*len(index['faces'])
                + 4*m*(104+source.body_ids.dtype.itemsize))
    require_memory(required + (64 << 20), label='Canonical THex output and block scratch')
    for name, width in (('edges', 2), ('faces', 3)):
        keys = index[name]
        rows = np.empty((len(keys), width), np.int64)
        for pos in range(0, len(keys), 65536):
            check_cancelled(cancel)
            rows[pos:pos+65536] = _unpack(keys[pos:pos+65536], len(source.points), width)
        arrays['source_'+name] = rows
    for start, stop, block in _blocks(source, index, cancel):
        for name, data in block.items():
            if not start:
                arrays[name] = np.empty((4*m, *data.shape[1:]), data.dtype)
            arrays[name][4*start:4*stop] = data
    return arrays


def verify(source, index, arrays, cancel=None):
    """Reconstruct and compare every saved entry in exact physical precision."""
    require_memory(64 << 20, label='Canonical THex verification scratch')
    shared = _shared_arrays(index)
    checked = set()

    def compare(name, expected, start, total):
        actual = arrays.get(name)
        if (actual is None or actual.shape != (total, *expected.shape[1:])
                or actual.dtype != expected.dtype
                or not np.array_equal(actual[start:start+len(expected)], expected)):
            raise ValueError('Changed canonical THex array: '+name)
        checked.add(name)

    for name, data in shared.items():
        if not len(data):
            compare(name, data, 0, 0)
        for start in range(0, len(data), 65536):
            check_cancelled(cancel)
            compare(name, data[start:start+65536], start, len(data))
    for name, width in (('edges', 2), ('faces', 3)):
        keys = index[name]
        for pos in range(0, len(keys), 65536):
            check_cancelled(cancel)
            rows = _unpack(keys[pos:pos+65536], len(source.points), width)
            compare('source_'+name, rows, pos, len(keys))
    for start, _, block in _blocks(source, index, cancel):
        for name, data in block.items():
            compare(name, data, 4*start, 4*len(source.tetrahedra))
    if checked != set(arrays):
        raise ValueError('Incomplete canonical THex archive')
