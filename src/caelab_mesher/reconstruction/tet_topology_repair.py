"""Bounded 3-to-2 removal of degree-three interior Tet edges.

This is the degree-three edge-removal operation discussed in Marot and
Remacle, Quality tetrahedral mesh generation with HXT (2020), section 2.2,
https://arxiv.org/abs/2008.08508. It is not Growing SPR or general remeshing.
Coordinates and the supplied oriented triangular skin are read-only. The
caller retains CAD ownership and applies its complete saved-mesh audit.
"""
from collections import Counter, defaultdict
from itertools import combinations
import math

import numpy as np


_FACES = np.array(((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)))
_EDGES = tuple(combinations(range(4), 2))
_CORNERS = [[i for i, edge in enumerate(_EDGES) if corner in edge] for corner in range(4)]
_REFERENCE_INVERSE = np.linalg.inv(np.array(((1., .5, .5), (0., math.sqrt(3)/2, math.sqrt(3)/6),
                                           (0., 0., math.sqrt(2/3)))))


def _connectivity(values, width, point_count, name):
    raw = np.asarray(values)
    if raw.ndim != 2 or raw.shape[1] != width or raw.dtype.kind not in "iu" or not len(raw):
        raise ValueError(f"Expected nonempty integer {name} connectivity of width {width}")
    if raw.min() < 0 or raw.max() >= point_count or np.any(np.diff(np.sort(raw, axis=1), axis=1) == 0):
        raise ValueError(f"Repeated or out-of-range node in {name}")
    return np.ascontiguousarray(raw, dtype=np.int64)


def _keys(rows):
    data = np.ascontiguousarray(rows, dtype=np.int64)
    dtype = np.dtype([(f"n{i}", np.int64) for i in range(data.shape[1])])
    return data.view(dtype).ravel()


def _lookup(keys, row):
    key = _keys(np.asarray(row, dtype=np.int64).reshape(1, -1))[0]
    index = int(np.searchsorted(keys, key))
    return index if index < len(keys) and keys[index] == key else None


def _parity(triangles):
    a, b, c = triangles.T
    return 1-2*(((a > b).astype(np.int8)+(a > c)+(b > c)) % 2)


def _face_order(faces):
    """Lexicographic ordering, with a lossless uint64 key for compact node numbers."""
    if (len(faces) >= 1024 and faces.dtype.kind in "iu"
            and int(faces.min()) >= 0 and int(faces.max()) < 1 << 21):
        key = faces[:, 0].astype(np.uint64)
        for column in (1, 2):
            key <<= 21
            key |= faces[:, column].astype(np.uint64, copy=False)
        return np.argsort(key)
    return np.lexsort(faces.T[::-1])


def _require_single_component(size, left, right):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix((np.ones(len(left), dtype=bool), (left, right)), shape=(size, size))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Expected a single face-connected tetrahedral domain")


def _complex(tetrahedra, triangles, *, require_connected=False):
    """Validate the oriented complex; not a global geometric intersection test."""
    cells, order = _cell_order(tetrahedra)
    keys, counts, signs = _skin_incidence(tetrahedra[:, _FACES].reshape(-1, 3), triangles,
                                          len(tetrahedra) if require_connected else None)
    if not np.array_equal(signs, _parity(triangles)):
        raise ValueError("Supplied triangular skin is not outward")
    return keys, counts, cells, order


def _cell_order(tetrahedra):
    if not len(tetrahedra):
        raise ValueError("Expected nonempty tetrahedral complex")
    # Sort integer columns directly. Avoid the generic structured-record
    # comparator and a full inverse map for four faces per tetrahedron.
    rows = np.sort(tetrahedra, axis=1)
    order = np.lexsort(rows.T[::-1])
    cells = _keys(rows[order])
    if np.any(cells[1:] == cells[:-1]):
        raise ValueError("Duplicate input tetrahedron")
    return cells, order


def _skin_incidence(faces, triangles, connected_size=None):
    """Return the verified outward sign in the original skin row order."""
    if not len(faces) or (connected_size is not None and len(faces) != 4 * connected_size):
        raise ValueError("Expected four faces per tetrahedron")
    canonical = np.sort(faces, axis=1)
    permutation = _face_order(canonical)
    sorted_faces = _keys(canonical[permutation])
    del canonical
    starts = np.flatnonzero(np.r_[True, sorted_faces[1:] != sorted_faces[:-1]])
    keys = sorted_faces[starts]
    del sorted_faces
    counts = np.diff(np.r_[starts, len(faces)])
    sums = np.add.reduceat(_parity(faces)[permutation], starts)
    if np.any(counts > 2) or np.any(sums[counts == 2] != 0):
        raise ValueError("Non-manifold or inconsistently oriented tetrahedral face")
    del faces
    if connected_size is not None:
        # After manifold validation every interior face contributes exactly
        # one dual edge. Reuse its two owners from the oriented face check.
        shared = starts[counts == 2]
        _require_single_component(connected_size, permutation[shared] // 4, permutation[shared + 1] // 4)
    boundary = np.sort(triangles, axis=1)
    skin = _keys(boundary)
    skin_order = _face_order(boundary)
    if not np.array_equal(keys[counts == 1], skin[skin_order]):
        raise ValueError("Supplied surface is not the complete Tet skin")
    signs = np.empty(len(triangles), dtype=np.int8)
    signs[skin_order] = sums[counts == 1]
    return keys, counts, signs


def _quality_and_volume(points, tetrahedra):
    quality = np.empty((len(tetrahedra), 2), dtype=float)
    volume = np.empty(len(tetrahedra), dtype=float)
    for start in range(0, len(tetrahedra), 16384):
        p = points[tetrahedra[start:start+16384]]
        delta = p[:, 1:]-p[:, :1]
        det = np.linalg.det(delta)
        if not np.isfinite(det).all() or np.any(det <= 0):
            raise ValueError("Expected finite positive tetrahedron determinants")
        scale = np.max(np.abs(delta), axis=(1, 2))
        local = (p-p[:, :1])/scale[:, None, None]
        lengths = np.stack([np.linalg.norm(local[:, a]-local[:, b], axis=1) for a, b in _EDGES], axis=1)
        jac = (local[:, 1:]-local[:, :1]).transpose(0, 2, 1) @ _REFERENCE_INVERSE
        cofactors = np.cross(np.roll(jac, -1, axis=2), np.roll(jac, -2, axis=2), axis=1)
        normalized_det = np.linalg.det(local[:, 1:]-local[:, :1])
        sj = normalized_det/lengths[:, _CORNERS].prod(axis=2).max(axis=1)
        sicn = 3*np.linalg.det(jac)/(np.linalg.norm(jac, axis=(1, 2))*np.linalg.norm(cofactors, axis=(1, 2)))
        q = np.column_stack((sj, sicn))
        if not np.isfinite(q).all() or np.any(q <= 0):
            raise ValueError("Non-finite or non-positive tetrahedral quality")
        quality[start:start+len(p)] = q
        volume[start:start+len(p)] = det/6
    return quality, volume


def _oriented_boundary(tetrahedra):
    sides = tetrahedra[:, _FACES].reshape(-1, 3)
    counter = Counter()
    for row, sign in zip(np.sort(sides, axis=1).tolist(), _parity(sides).tolist()):
        counter[tuple(row)] += sign
    return {key: value for key, value in counter.items() if value}


def repair_three_to_two(points, tetrahedra, triangles, *, minimum_sicn=.08, minimum_sj=.025, max_flips=32):
    """Return new Tet connectivity and JSON-safe observations, with no mutation.

    Input is a valid linear Tet domain with positive cell ordering and its
    complete outward Tri3 skin. Disconnected domains are allowed; components
    cannot be joined by a local operation. Absence of global non-adjacent
    intersections is an input precondition, not something this routine certifies.

    Only degree-three interior edges are eligible. Both new cavity minima
    must strictly improve their old values and exceed the two requested
    floors. Every replacement keeps the oriented cavity boundary and volume,
    and its new internal face cannot already have an outside owner. No points
    are inserted; each accepted operation replaces three cells with two.
    Edge checks are capped at 48*max_flips and each pass considers at most
    4*max_flips deficient cells. Remaining failures are reported, not hidden.
    """
    if any(not math.isfinite(x) or not 0 < x <= 1 for x in (minimum_sj, minimum_sicn)):
        raise ValueError("Quality floors must be finite and in (0,1]")
    if isinstance(max_flips, (bool, np.bool_)) or not isinstance(max_flips, (int, np.integer)) or max_flips < 0:
        raise ValueError("The flip budget must be a nonnegative integer")
    raw_points = np.asarray(points)
    if raw_points.ndim != 2 or raw_points.shape[1] != 3 or raw_points.dtype.kind not in "fiu":
        raise ValueError("Expected real 3D coordinates")
    xyz = np.asarray(raw_points, dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError("Expected finite 3D coordinates")
    initial = _connectivity(tetrahedra, 4, len(xyz), "tetrahedral")
    skin = _connectivity(triangles, 3, len(xyz), "triangular skin")
    initial_quality, initial_volume = _quality_and_volume(xyz, initial)
    face_keys, face_counts, cell_keys, cell_order = _complex(initial, skin)
    floors = np.array((minimum_sj, minimum_sicn), dtype=float)
    bad = np.flatnonzero(np.any(initial_quality < floors, axis=1))
    bad = bad[np.argsort((initial_quality[bad]/floors).min(axis=1), kind="stable")]
    limit = min(int(max_flips), len(initial))
    check_budget = 48*limit
    stats = {"method": "degree-three interior edge removal (3-to-2)", "below_before": len(bad),
             "flips_applied": 0, "edges_checked": 0, "candidate_cavities": 0, "max_flips": int(max_flips),
             "edge_check_budget": check_budget, "tetrahedra_before": len(initial),
             "minimum_sj_before": float(initial_quality[:, 0].min()),
             "minimum_sicn_before": float(initial_quality[:, 1].min()), "changes": [], "rejected": {}}
    work = np.empty((len(initial)+2*limit, 4), dtype=np.int64)
    work[:len(initial)] = initial
    quality = np.empty((len(work), 2), dtype=float)
    quality[:len(initial)] = initial_quality
    volumes = np.empty(len(work), dtype=float)
    volumes[:len(initial)] = initial_volume
    active = np.zeros(len(work), dtype=bool)
    active[:len(initial)] = True
    next_row = len(initial)
    # Original node incidence is a compact immutable CSR. A small append-only
    # overlay lets overlapping candidate cavities see the latest active mesh.
    node_order = np.argsort(initial.ravel(), kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(initial.ravel(), minlength=len(xyz)))]
    node_cells = node_order//4
    added_incidence = defaultdict(list)
    added_cells, face_delta = {}, Counter()
    skin_edges = np.unique(_keys(np.sort(skin[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2), axis=1)))

    def reject(reason):
        stats["rejected"][reason] = stats["rejected"].get(reason, 0)+1

    def incident(node):
        rows = np.r_[node_cells[offsets[node]:offsets[node+1]], np.asarray(added_incidence[node], dtype=np.int64)]
        return rows[active[rows]]

    def existing_face(row):
        key = tuple(sorted(map(int, row)))
        index = _lookup(face_keys, key)
        return (int(face_counts[index]) if index is not None else 0)+face_delta[key]

    def duplicate_cell(row):
        key = tuple(sorted(map(int, row)))
        index = _lookup(cell_keys, key)
        original = index is not None and active[cell_order[index]]
        added = key in added_cells and active[added_cells[key]]
        return original or added

    while stats["flips_applied"] < limit and stats["edges_checked"] < check_budget:
        remaining = bad[active[bad]][:4*limit]
        if not len(remaining):
            break
        progress = False
        seen = set()
        for index in remaining:
            if not active[index]:
                continue
            best = None
            for i, j in _EDGES:
                if stats["edges_checked"] >= check_budget:
                    break
                edge = tuple(sorted(map(int, work[index, (i, j)])))
                if edge in seen:
                    continue
                seen.add(edge)
                stats["edges_checked"] += 1
                if _lookup(skin_edges, edge) is not None:
                    reject("boundary_edge")
                    continue
                old_rows = np.intersect1d(incident(edge[0]), incident(edge[1]), assume_unique=True)
                if len(old_rows) != 3:
                    reject("degree_not_three")
                    continue
                ring = np.setdiff1d(np.unique(work[old_rows]), edge)
                if len(ring) != 3:
                    reject("non_triangular_link")
                    continue
                stats["candidate_cavities"] += 1
                if existing_face(ring):
                    reject("new_internal_face_has_outside_owner")
                    continue
                a, b = edge
                u, v, w = map(int, ring)
                proposed = np.array(((a, u, v, w), (b, u, w, v)), dtype=np.int64)
                det = np.linalg.det(xyz[proposed[:, 1:]]-xyz[proposed[:, :1]])
                if not np.isfinite(det).all() or np.any(det == 0):
                    reject("degenerate_replacement")
                    continue
                proposed[det < 0, :2] = proposed[det < 0, 1::-1]
                old = work[old_rows]
                if _oriented_boundary(old) != _oriented_boundary(proposed):
                    reject("changed_oriented_cavity_boundary")
                    continue
                old_volume, new_volume = float(volumes[old_rows].sum()), float(np.abs(det).sum()/6)
                if not np.isclose(old_volume, new_volume, rtol=1e-10, atol=0):
                    reject("changed_cavity_volume")
                    continue
                if any(duplicate_cell(row) for row in proposed):
                    reject("duplicate_replacement")
                    continue
                new_quality, new_volumes = _quality_and_volume(xyz, proposed)
                old_min = quality[old_rows].min(axis=0)
                if not np.all(new_quality.min(axis=0) > np.maximum(floors, old_min)):
                    reject("no_strict_two_metric_improvement")
                    continue
                score = float((new_quality/floors).min())
                if best is None or score > best[0]:
                    best = score, old_rows, proposed, new_quality, new_volumes
            if best is None:
                continue
            _, old_rows, proposed, new_quality, new_volumes = best
            old = work[old_rows].copy()
            change = {"edge": [int(n) for n in sorted(set(map(int, old[0])).intersection(*map(set, old[1:])))],
                      "old_tetrahedra": old.tolist(), "new_tetrahedra": proposed.tolist(),
                      "minimum_sj_before": float(quality[old_rows, 0].min()),
                      "minimum_sicn_before": float(quality[old_rows, 1].min()),
                      "minimum_sj_after": float(new_quality[:, 0].min()),
                      "minimum_sicn_after": float(new_quality[:, 1].min()),
                      "old_volume": float(volumes[old_rows].sum()), "new_volume": float(new_volumes.sum()),
                      "oriented_cavity_boundary_preserved": True}
            face_delta.subtract(map(tuple, np.sort(old[:, _FACES].reshape(-1, 3), axis=1).tolist()))
            face_delta.update(map(tuple, np.sort(proposed[:, _FACES].reshape(-1, 3), axis=1).tolist()))
            active[old_rows] = False
            work[next_row:next_row+2] = proposed
            quality[next_row:next_row+2] = new_quality
            volumes[next_row:next_row+2] = new_volumes
            active[next_row:next_row+2] = True
            for row_id, row in enumerate(proposed, start=next_row):
                for node in row:
                    added_incidence[int(node)].append(row_id)
                added_cells[tuple(sorted(map(int, row)))] = row_id
            next_row += 2
            stats["flips_applied"] += 1
            stats["changes"].append(change)
            progress = True
            if stats["flips_applied"] == limit or stats["edges_checked"] >= check_budget:
                break
        if not progress:
            break
    result = work[:next_row][active[:next_row]].copy()
    final_quality, final_volume = _quality_and_volume(xyz, result)
    _complex(result, skin)
    if not np.isclose(initial_volume.sum(), final_volume.sum(), rtol=1e-10, atol=0):
        raise ValueError("The repaired complex changed the domain volume")
    below_after = int(np.count_nonzero(np.any(final_quality < floors, axis=1)))
    stats.update(below_after=below_after, tetrahedra_after=len(result),
                 minimum_sj_after=float(final_quality[:, 0].min()), minimum_sicn_after=float(final_quality[:, 1].min()),
                 volume_before=float(initial_volume.sum()), volume_after=float(final_volume.sum()),
                 coordinates_unchanged=True, oriented_skin_unchanged=True, positive_determinants=True,
                 unique_tetrahedra=True, global_oriented_incidence_valid=True,
                 budget_exhausted=bool(below_after and (stats["flips_applied"] == limit or stats["edges_checked"] >= check_budget)))
    return result, stats
