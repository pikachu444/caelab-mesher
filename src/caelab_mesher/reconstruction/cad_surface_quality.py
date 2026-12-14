"""Bounded diagonal exchanges within one original CAD face's triangular skin.

Coordinates, CAD curve segments and CAD face ownership are fixed. UV data is
required: both the CAD parameter quad and its best-fit physical projection
must be strictly convex. A curved linear skin patch can change its physical
approximation even though these constraints preserve its CAD provenance.
"""
from collections import Counter
from itertools import combinations
import math

import numpy as np

from .tet_seed_repair import fixed_facet_sicn_bounds
from .tet_topology_repair import _connectivity


def canonical_oriented_triangles(triangles, face_ids):
    """Compare owned Tri3 sets allowing cyclic starts, never reversed winding."""
    rows = np.asarray(triangles)
    canonical = np.take_along_axis(rows, (np.argmin(rows, axis=1)[:, None]+np.arange(3)) % 3, axis=1)
    keys = np.column_stack((face_ids, canonical))
    return keys[np.lexsort(keys[:, ::-1].T)]


def _uv_cross(triangle):
    a, b = triangle[1:]-triangle[:1]
    return float(a[0]*b[1]-a[1]*b[0])


def _oriented_perimeter(rows):
    count = Counter()
    for row in rows:
        for a, b in zip(row, np.roll(row, -1)):
            count[min(a, b), max(a, b)] += 1 if a < b else -1
    return {key: value for key, value in count.items() if value}


def _crossing(points):
    try:
        ratio = np.linalg.solve(np.column_stack((points[1]-points[0], points[2]-points[3])), points[2]-points[0])
    except np.linalg.LinAlgError:
        return None
    return ratio if np.all((ratio > 1e-10) & (ratio < 1-1e-10)) else None


def repair_surface_diagonals(points, triangles, face_ids, boundary_edges, uv, *, minimum_sicn=.08, max_flips=32):
    """Return copied Tri3/UV arrays and JSON-safe observations of accepted flips.

    Only a diagnosed deficient facet and a same-face neighbor are considered.
    A CAD curve edge, existing replacement diagonal, ambiguous periodic UV or
    nonconvex quad cannot be exchanged. Both new facet bounds must exceed the
    requested floor and their old minimum. This is a necessary surface-quality
    condition, not proof that a later Tet fill can attain both quality floors.
    """
    if not math.isfinite(minimum_sicn) or not 0 < minimum_sicn <= 1:
        raise ValueError("The SICN floor must be finite and in (0,1]")
    if isinstance(max_flips, (bool, np.bool_)) or not isinstance(max_flips, (int, np.integer)) or not 0 <= max_flips <= 32:
        raise ValueError("The surface flip budget must be an integer in [0,32]")
    raw = np.asarray(points)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Expected finite real 3D coordinates")
    xyz = np.asarray(raw, dtype=float)
    original = _connectivity(triangles, 3, len(xyz), "triangular")
    rows = original.copy()
    owners = np.asarray(face_ids)
    if owners.shape != (len(rows),) or owners.dtype.kind not in "iu" or np.any(owners < 0):
        raise ValueError("Expected a nonnegative CAD face owner for every triangle")
    edges = np.asarray(boundary_edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("Expected integer CAD curve segments")
    if len(edges):
        edges = _connectivity(edges, 2, len(xyz), "CAD curve")
    curve_edges = {tuple(sorted(map(int, row))) for row in edges}
    parameters = np.asarray(uv)
    if parameters.shape != (len(rows), 3, 2) or parameters.dtype.kind not in "fiu" or not np.isfinite(parameters).all():
        raise ValueError("Expected finite per-corner CAD UV coordinates")
    parameters = np.array(parameters, dtype=float, copy=True)
    if len(np.unique(np.sort(rows, axis=1), axis=0)) != len(rows):
        raise ValueError("Duplicate surface triangle")
    bounds = fixed_facet_sicn_bounds(xyz, rows)
    report = dict(method="UV-convex same-CAD-face diagonal exchange", changes=[],
                  deficient_facets_before=int(np.count_nonzero(bounds < minimum_sicn)),
                  coordinates_unchanged=True, cad_curve_segments_unchanged=True,
                  cad_face_ownership_unchanged=True, maximum_flips=int(max_flips))
    for _ in range(max_flips):
        bad = np.flatnonzero(bounds < minimum_sicn)
        if not len(bad) or len(bad) > 64:
            break
        candidates = []
        considered = set()
        for i in bad:
            for edge in combinations(rows[i], 2):
                edge = tuple(sorted(map(int, edge)))
                if edge in curve_edges or edge in considered:
                    continue
                considered.add(edge)
                adjacent = np.flatnonzero(np.isin(rows, edge).sum(1) == 2)
                if len(adjacent) != 2 or len(np.unique(owners[adjacent])) != 1:
                    continue
                a, b = edge
                c, d = [int(next(n for n in rows[j] if n not in edge)) for j in adjacent]
                if np.any(np.isin(rows, (c, d)).sum(1) == 2):
                    continue
                old = rows[adjacent]
                old_xyz = xyz[old]
                old_normals = np.cross(old_xyz[:, 1]-old_xyz[:, 0], old_xyz[:, 2]-old_xyz[:, 0])
                normal = old_normals.sum(0)
                if not np.isfinite(normal).all() or np.any(old_normals@normal <= 0):
                    continue
                four = xyz[[a, b, c, d]]
                _, _, basis = np.linalg.svd(four-four.mean(0))
                projected = (four-four.mean(0)) @ basis[:2].T
                physical_crossing = _crossing(projected)
                if physical_crossing is None:
                    continue
                mapping, ambiguous = {}, False
                for row_id in adjacent:
                    for node, value in zip(rows[row_id], parameters[row_id]):
                        if int(node) in mapping and not np.allclose(mapping[int(node)], value, rtol=0, atol=1e-9):
                            ambiguous = True
                        mapping[int(node)] = value
                if ambiguous or _crossing(np.asarray([mapping[n] for n in (a, b, c, d)])) is None:
                    continue
                proposed = np.array(((a, c, d), (b, d, c)), dtype=np.int64)
                for row in proposed:
                    p = xyz[row]
                    if np.cross(p[1]-p[0], p[2]-p[0])@normal < 0:
                        row[[1, 2]] = row[[2, 1]]
                old_perimeter = _oriented_perimeter(old)
                if len(old_perimeter) != 4 or any(abs(v) != 1 for v in old_perimeter.values()):
                    continue
                if old_perimeter != _oriented_perimeter(proposed):
                    continue
                normals = np.cross(xyz[proposed[:, 1]]-xyz[proposed[:, 0]], xyz[proposed[:, 2]]-xyz[proposed[:, 0]])
                if np.any(normals@normal <= 0):
                    continue
                new_uv = np.asarray([[mapping[int(n)] for n in row] for row in proposed])
                old_sign = np.sign(_uv_cross(parameters[adjacent[0]]))
                if old_sign == 0 or any(_uv_cross(row)*old_sign <= 0 for row in parameters[adjacent]):
                    continue
                if any(_uv_cross(row)*old_sign <= 0 for row in new_uv):
                    continue
                scores = fixed_facet_sicn_bounds(xyz, proposed)
                if scores.min() <= max(minimum_sicn, float(bounds[adjacent].min())):
                    continue
                candidates.append((float(scores.min()), adjacent, proposed, new_uv,
                                   dict(face_id=int(owners[i]), triangle_indices=adjacent.tolist(),
                                        old_triangles=old.tolist(), new_triangles=proposed.tolist(),
                                        old_uv=parameters[adjacent].tolist(), new_uv=new_uv.tolist(),
                                        old_bounds=bounds[adjacent].tolist(), new_bounds=scores.tolist(),
                                        oriented_patch_perimeter_preserved=True, convex_in_cad_uv=True,
                                        projection_crossing_fractions=physical_crossing.tolist())))
        if not candidates:
            break
        _, indices, proposed, new_uv, change = max(candidates, key=lambda item: item[0])
        rows[indices], parameters[indices] = proposed, new_uv
        bounds[indices] = change["new_bounds"]
        report["changes"].append(change)
    report.update(applied_flips=len(report["changes"]),
                  affected_cad_faces=sorted({c["face_id"] for c in report["changes"]}),
                  deficient_facets_after=int(np.count_nonzero(bounds < minimum_sicn)),
                  minimum_fixed_facet_bound=float(bounds.min()),
                  changed_triangle_rows=int(np.count_nonzero(np.any(rows != original, axis=1))))
    report["budget_exhausted"] = bool(report["deficient_facets_after"] and len(report["changes"]) == max_flips)
    return rows, parameters, report
