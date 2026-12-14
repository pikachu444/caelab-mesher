"""Bounded fixed-skin closed edge-ring retriangulation.

Enumerates degree 4--7 ring polygon triangulations (Marot/Remacle 2020,
section 2.2, https://arxiv.org/abs/2008.08508). This is edge removal, not SPR.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
from itertools import combinations
import math
import time

import numpy as np

from .meshing_process import check_cancelled, current_cancellation
from .tet_topology_repair import (
    _FACES, _EDGES, _complex, _connectivity, _keys, _lookup, _oriented_boundary, _quality_and_volume,
)


@lru_cache(maxsize=16)
def _polygon_triangulations(count):
    """Return Catalan triangulations of a polygon's local indices, not node IDs."""
    def enumerate_polygon(ring):
        if len(ring) < 3:
            return ((),)
        if len(ring) == 3:
            return ((ring,),)
        return tuple(left+right+((ring[0], ring[k], ring[-1]),)
                     for k in range(1, len(ring)-1)
                     for left in enumerate_polygon(ring[:k+1])
                     for right in enumerate_polygon(ring[k:]))
    return enumerate_polygon(tuple(range(count)))


def _ring_cycle(cells, a, b):
    graph = defaultdict(set)
    for tet in cells:
        other = [int(v) for v in tet if v != a and v != b]
        if len(other) != 2:
            return None
        graph[other[0]].add(other[1])
        graph[other[1]].add(other[0])
    if len(graph) != len(cells) or any(len(neighbors) != 2 for neighbors in graph.values()):
        return None
    start = min(graph)
    path, previous, current = [start], None, start
    while True:
        following = min(graph[current]-({previous} if previous is not None else set()))
        if following == start:
            break
        if following in path:
            return None
        path.append(following)
        previous, current = current, following
    return tuple(path) if len(path) == len(graph) else None


def repair_edge_rings(points, tetrahedra, triangles, *, minimum_sj=.025, minimum_sicn=.08,
                      max_flips=32, maximum_ring_degree=7, time_budget_seconds=45., progress=None, cancel=None):
    """Return copied Tet connectivity and observations without moving any node.

    Each eligible degree 4--7 interior edge has a single closed polygon link.
    Its alternative polygon triangulations replace N cells with 2(N-2) cells.
    A replacement must put every cell strictly above both requested floors,
    preserve the oriented cavity boundary and volume, and introduce no edge,
    internal face or tetrahedron already owned outside the cavity. This raises
    the cavity's worst normalized quality from below one to above one; a
    previously passing metric may decrease while remaining above its floor.

    The input must be one nonintersecting, positive linear Tet material domain
    without protected internal material interfaces, with its complete outward
    triangular skin. Its oriented incidence is checked at
    entry and exit. This is not a general mesh-intersection detector. No CAD
    ownership changes because coordinates and the complete skin stay fixed.

    The operation considers at most 4*max_flips initially deficient cells and
    48*max_flips edges. The wall budget also bounds candidate enumeration.
    Progress receives a JSON-safe observation after each accepted cavity; an
    interrupted call never mutates the input. A completed partial result may
    retain failures, which are reported explicitly.
    """
    if any(not math.isfinite(v) or not 0 < v <= 1 for v in (minimum_sj, minimum_sicn)):
        raise ValueError('Quality floors must be finite and in (0,1]')
    if (isinstance(max_flips, (bool, np.bool_)) or not isinstance(max_flips, (int, np.integer))
            or not 0 <= max_flips <= 128):
        raise ValueError('The edge-ring flip budget must be an integer in [0,128]')
    if (isinstance(maximum_ring_degree, (bool, np.bool_))
            or not isinstance(maximum_ring_degree, (int, np.integer)) or not 4 <= maximum_ring_degree <= 7):
        raise ValueError('The maximum ring degree must be an integer in [4,7]')
    if not math.isfinite(time_budget_seconds) or not 0 < time_budget_seconds <= 180:
        raise ValueError('The edge-ring time budget must be finite and in (0,180]')
    raw = np.asarray(points)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in 'fiu' or not np.isfinite(raw).all():
        raise ValueError('Expected finite real 3D coordinates')
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    xyz = np.asarray(raw, dtype=float)
    initial = _connectivity(tetrahedra, 4, len(xyz), 'tetrahedral')
    skin = _connectivity(triangles, 3, len(xyz), 'triangular skin')
    started = time.monotonic()
    deadline = started+time_budget_seconds
    floors = np.array((minimum_sj, minimum_sicn))
    quality0, volume0 = _quality_and_volume(xyz, initial)
    face_keys, face_counts, cell_keys, cell_order = _complex(initial, skin)
    check_cancelled(cancel)
    bad = np.flatnonzero(np.any(quality0 < floors, axis=1))
    bad = bad[np.argsort((quality0[bad]/floors).min(1), kind='stable')]
    budget = 48*max_flips
    stats = dict(method='closed degree 4-7 edge-ring retriangulation', below_before=len(bad),
                 edges_checked=0, candidate_cavities=0, triangulations_checked=0,
                 accepted=0, rejected={}, changes=[], time_budget_seconds=float(time_budget_seconds),
                 max_flips=int(max_flips), maximum_ring_degree=int(maximum_ring_degree),
                 edge_check_budget=int(budget), tetrahedra_before=len(initial),
                 minimum_sj_before=float(quality0[:,0].min()), minimum_sicn_before=float(quality0[:,1].min()))
    capacity = len(initial)+10*max_flips
    work = np.empty((capacity, 4), dtype=np.int64)
    work[:len(initial)] = initial
    quality = np.empty((capacity, 2), dtype=float)
    quality[:len(initial)] = quality0
    volumes = np.empty(capacity, dtype=float)
    volumes[:len(initial)] = volume0
    active = np.zeros(capacity, dtype=bool)
    active[:len(initial)] = True
    end = len(initial)
    node_order = np.argsort(initial.ravel(), kind='stable')
    offsets = np.r_[0, np.cumsum(np.bincount(initial.ravel(), minlength=len(xyz)))]
    node_rows = node_order//4
    overlay = defaultdict(list)
    skin_edges = np.unique(_keys(np.sort(skin[:, ((0,1),(1,2),(2,0))].reshape(-1,2), axis=1)))
    face_delta = Counter()
    added_cells = {}
    seen = set()

    def reject(reason):
        stats['rejected'][reason] = stats['rejected'].get(reason, 0)+1

    def incident(node):
        rows = np.r_[node_rows[offsets[node]:offsets[node+1]], np.asarray(overlay[node], dtype=np.int64)]
        return rows[active[rows]]

    def edge_owners(edge):
        return np.intersect1d(incident(edge[0]), incident(edge[1]), assume_unique=True)

    def face_owners(key):
        index = _lookup(face_keys, key)
        return (int(face_counts[index]) if index is not None else 0)+face_delta[key]

    def duplicate(row):
        key = tuple(sorted(map(int, row)))
        index = _lookup(cell_keys, key)
        return ((index is not None and active[cell_order[index]]) or
                (key in added_cells and active[added_cells[key]]))

    for bad_row in bad[:4*max_flips]:
        check_cancelled(cancel)
        if stats['accepted'] >= max_flips or stats['edges_checked'] >= budget or time.monotonic() >= deadline:
            break
        if not active[bad_row]:
            continue
        best = None
        for a, b in _EDGES:
            check_cancelled(cancel)
            if stats['edges_checked'] >= budget or time.monotonic() >= deadline:
                break
            edge = tuple(sorted(map(int, work[bad_row, (a, b)])))
            if edge in seen:
                continue
            seen.add(edge)
            stats['edges_checked'] += 1
            if _lookup(skin_edges, edge) is not None:
                reject('boundary_edge'); continue
            old_rows = edge_owners(edge)
            if not 4 <= len(old_rows) <= maximum_ring_degree:
                reject('degree_outside_budget'); continue
            old = work[old_rows].copy()
            ring = _ring_cycle(old, *edge)
            if ring is None:
                reject('not_one_closed_ring'); continue
            stats['candidate_cavities'] += 1
            exterior = _oriented_boundary(old)
            old_face_counts = Counter(tuple(sorted(map(int, face))) for face in old[:, _FACES].reshape(-1,3))
            old_edges = {tuple(sorted(map(int, e))) for tet in old for e in combinations(tet,2)}
            old_volume = float(volumes[old_rows].sum())
            for local_polygon in _polygon_triangulations(len(ring)):
                check_cancelled(cancel)
                if time.monotonic() >= deadline:
                    break
                stats['triangulations_checked'] += 1
                polygon = tuple(tuple(ring[i] for i in tri) for tri in local_polygon)
                new = np.array([(tip, *tri) for tri in polygon for tip in edge], dtype=np.int64)
                det = np.linalg.det(xyz[new[:,1:]]-xyz[new[:,:1]])
                if not np.isfinite(det).all() or np.any(det == 0):
                    reject('nonfinite_or_degenerate'); continue
                new[det < 0, :2] = new[det < 0, 1::-1]
                if _oriented_boundary(new) != exterior:
                    reject('different_oriented_cavity_boundary'); continue
                if not np.isclose(np.abs(det).sum()/6, old_volume, rtol=1e-10, atol=0):
                    reject('different_cavity_volume'); continue
                try:
                    new_quality, new_volume = _quality_and_volume(xyz, new)
                except ValueError:
                    # A positive direct determinant can still collapse or
                    # change sign after normalization near machine precision.
                    # Such a new cavity is ineligible; the validated input and
                    # later candidates remain available. Entry/exit failures
                    # deliberately remain fatal.
                    reject('invalid_candidate_quality'); continue
                if not np.all(new_quality > floors):
                    reject('new_cell_below_a_floor'); continue
                new_faces = Counter(tuple(sorted(map(int, face))) for face in new[:, _FACES].reshape(-1,3))
                if (any(count > 2 for count in new_faces.values()) or
                    any(face_owners(face)-old_face_counts[face] for face, count in new_faces.items() if count == 2)):
                    reject('new_face_has_outside_owner'); continue
                new_edges = {tuple(sorted(map(int, e))) for tet in new for e in combinations(tet,2)}
                if any(np.setdiff1d(edge_owners(e), old_rows).size for e in new_edges-old_edges):
                    reject('new_edge_has_outside_owner'); continue
                if any(duplicate(row) for row in new):
                    reject('duplicate_tet'); continue
                score = float((new_quality/floors).min())
                if best is None or score > best[0]:
                    best = score, edge, old_rows, old, new, new_quality, new_volume
        if best is None:
            continue
        check_cancelled(cancel)
        score, edge, old_rows, old, new, new_quality, new_volume = best
        change = dict(edge=list(edge), old_rows=old_rows.tolist(), old_tetrahedra=old.tolist(),
                      new_tetrahedra=new.tolist(), before_quality_min=quality[old_rows].min(0).tolist(),
                      after_quality_min=new_quality.min(0).tolist(),
                      volume_before=float(volumes[old_rows].sum()), volume_after=float(new_volume.sum()),
                      oriented_cavity_boundary_unchanged=True, minimum_normalized_quality=score)
        active[old_rows] = False
        rows = np.arange(end, end+len(new))
        work[rows], quality[rows], volumes[rows], active[rows] = new, new_quality, new_volume, True
        for row, tet in zip(rows, new):
            for node in tet:
                overlay[int(node)].append(int(row))
            added_cells[tuple(sorted(map(int, tet)))] = int(row)
        for sign, group in ((-1, old), (1, new)):
            for face in group[:, _FACES].reshape(-1,3):
                face_delta[tuple(sorted(map(int, face)))] += sign
        end += len(new)
        stats['changes'].append(change)
        stats['accepted'] += 1
        stats['elapsed_seconds'] = time.monotonic()-started
        if progress is not None:
            progress(deepcopy(stats))
    check_cancelled(cancel)
    result = work[:end][active[:end]]
    final_quality, final_volume = _quality_and_volume(xyz, result)
    _complex(result, skin)
    if not np.isclose(final_volume.sum(), volume0.sum(), rtol=1e-10, atol=0):
        raise ValueError('The complete fixed-skin volume changed')
    stats.update(below_after=int(np.count_nonzero(np.any(final_quality < floors, axis=1))),
                 tetrahedra_after=len(result),
                 minimum_sj_after=float(final_quality[:,0].min()), minimum_sicn_after=float(final_quality[:,1].min()),
                 volume_before=float(volume0.sum()), volume_after=float(final_volume.sum()),
                 coordinates_unchanged=True, oriented_skin_unchanged=True, global_oriented_incidence_valid=True,
                 seconds=time.monotonic()-started,
                 budget_exhausted=bool(np.any(final_quality < floors) and (
                     time.monotonic() >= deadline or stats['accepted'] >= max_flips
                     or stats['edges_checked'] >= budget or len(bad) > 4*max_flips)))
    check_cancelled(cancel)
    return result, stats
