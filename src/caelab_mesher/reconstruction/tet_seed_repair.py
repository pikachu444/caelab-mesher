"""Diagnose fixed Tet facets and propose CAD seeds at original curve junctions.

This changes the *discretization* of selected original CAD curves, not the CAD.
It is deliberately separate from fixed-boundary interior Tet optimization.
The upper bound is necessary, not sufficient: the new complete mesh still has
to pass the unchanged Tet and mixed-element quality and topology checks.
"""

from collections import defaultdict
from itertools import combinations
import math
import sys

import numpy as np


_TRIANGLE_REFERENCE_INVERSE = np.array(((1., -1. / math.sqrt(3)), (0., 2. / math.sqrt(3))))


def fixed_facet_sicn_bounds(points, triangles):
    """Maximum regular-reference Tet SICN over every possible fourth vertex.

    If a,b are the singular values of the equilateral-reference triangle map,
    the optimal fourth column is normal to the facet with height sqrt(a*b).
    The sharp upper bound is 3*a*b/(a*a+b*b+a*b). Tangential shear can only
    increase both Frobenius factors of the SICN denominator. This concerns
    these particular flat facets, not the underlying CAD or another mesh.

    SICN definition: Marot and Remacle (2020), Appendix A.4,
    https://arxiv.org/abs/2008.08508. The fixed-facet maximization above is
    derived here; it is not presented as an algorithm from that paper.
    """
    xyz = np.asarray(points, dtype=float)
    tri = np.asarray(triangles)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite 3D coordinates")
    if tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in "iu":
        raise ValueError("Expected integer triangular connectivity")
    if len(tri) and (tri.min() < 0 or tri.max() >= len(xyz)):
        raise ValueError("Boundary triangle references missing nodes")
    output = np.empty(len(tri), dtype=float)
    for first in range(0, len(tri), 16384):
        p = xyz[tri[first:first + 16384]]
        delta = p[:, 1:] - p[:, :1]
        scale = np.max(np.abs(delta), axis=(1, 2))
        local = delta / np.where(scale > 0, scale, 1.)[:, None, None]
        singular = np.linalg.svd(local.transpose(0, 2, 1) @ _TRIANGLE_REFERENCE_INVERSE,
                                 compute_uv=False)
        a, b = singular.T
        denominator = a*a + b*b + a*b
        output[first:first + len(p)] = np.divide(3*a*b, denominator,
                                               out=np.zeros(len(p)), where=denominator > 0)
    return output


def diagnose_seed_boundary(arrays, minimum_sicn=.08):
    """Find limiting facets and the CAD curves that actually form their sides."""
    if not math.isfinite(minimum_sicn) or not 0 < minimum_sicn <= 1:
        raise ValueError("Expected a Tet SICN floor in (0, 1]")
    points = np.asarray(arrays["points"], dtype=float)
    triangles = np.asarray(arrays["triangles"])
    faces = np.asarray(arrays["face_ids"])
    edges = np.asarray(arrays["boundary_edges"])
    owners = np.asarray(arrays["boundary_edge_ids"])
    if faces.shape != (len(triangles),) or faces.dtype.kind not in "iu" or np.any(faces < 0):
        raise ValueError("Expected a CAD face owner for every boundary triangle")
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("Expected integer CAD boundary edges")
    if len(edges) and (edges.min() < 0 or edges.max() >= len(points)):
        raise ValueError("CAD boundary edge references missing nodes")
    if owners.shape != (len(edges),) or owners.dtype.kind not in "iu" or np.any(owners < 0):
        raise ValueError("Expected a CAD curve owner for every boundary edge")
    bounds = fixed_facet_sicn_bounds(points, triangles)
    deficient = np.flatnonzero(bounds < minimum_sicn)
    result = dict(minimum_sicn=float(minimum_sicn), deficient_facets=int(len(deficient)),
                  minimum_fixed_facet_bound=float(bounds.min()) if len(bounds) else None,
                  face_ids=np.unique(faces[deficient]).tolist(), edge_ids=[], facets=[])
    # A bounded local retry cannot silently turn a broadly inadequate surface
    # mesh into a global repartitioning policy.
    if len(deficient) > 64:
        result["reason"] = "More than 64 fixed facets require a different surface-meshing strategy"
        return result
    bad_sides = {tuple(sorted((int(row[i]), int(row[j]))))
                 for row in triangles[deficient] for i, j in combinations(range(3), 2)}
    selected = sorted({int(owner) for row, owner in zip(edges, owners)
                       if tuple(sorted(map(int, row))) in bad_sides})
    result["edge_ids"] = selected
    result["facets"] = [dict(index=int(i), face_id=int(faces[i]), nodes=triangles[i].tolist(),
                              sicn_upper_bound=float(bounds[i])) for i in deficient]
    result["reason"] = "Fixed boundary facets preclude the Tet SICN floor" if len(deficient) else "No fixed boundary obstruction"
    return result


def _endpoint(edge, vertex):
    first, last = map(float, edge.parameter_interval)
    # Some OCC trims have no finite 3D curve and expose DBL_MAX sentinels.
    # Value/Tangent can enter native code before Python can raise an error.
    if not (-sys.float_info.max < first < last < sys.float_info.max
            and math.isfinite(last-first)):
        return None
    point = np.asarray(tuple(vertex.p), dtype=float)
    start = np.asarray(tuple(edge.Value(first)), dtype=float)
    end = np.asarray(tuple(edge.Value(last)), dtype=float)
    tolerance = max(1., float(edge.mass)) * 1e-10
    at_start = np.linalg.norm(start - point) <= tolerance
    at_end = np.linalg.norm(end - point) <= tolerance
    if at_start == at_end:  # A periodic seam has two directions; do not guess.
        return None
    parameter = first if at_start else last
    derivative = edge.Tangent(parameter)
    tangent = np.array((derivative.x, derivative.y, derivative.z)) * (1 if at_start else -1)
    length = np.linalg.norm(tangent)
    if not np.isfinite(tangent).all() or length <= 0:
        return None
    return point, at_start, tangent / length


def _tangent_junctions(topology, selected, face_ids):
    shapes = topology.complete.edges
    allowed = set()
    for face_id in face_ids:
        on_face = {topology.original_edges[e] for e in topology.complete.faces[face_id].edges}
        allowed.update(combinations(sorted(on_face.intersection(selected)), 2))
    junctions = []
    for first, second in sorted(allowed):
        a, b = shapes[first], shapes[second]
        shared = set(a.vertices).intersection(b.vertices)
        for vertex in sorted(shared, key=lambda v: tuple(v.p)):
            left, right = _endpoint(a, vertex), _endpoint(b, vertex)
            if left is None or right is None:
                continue
            cosine = float(left[2] @ right[2])
            # Same outward tangent gives a zero-angle trim cusp. A smooth
            # end-to-end connection has opposite outward tangents and is not one.
            if cosine >= 1. - 1e-6:
                junctions.append(dict(edge_ids=[first, second], point=left[0].tolist(),
                                      from_start=[bool(left[1]), bool(right[1])], cosine=cosine))
    return junctions


def _curve_sample_error(edge, partitions):
    """Sampled exact-curve to linear-chord deviation; not a certified maximum."""
    first, last = map(float, edge.parameter_interval)
    cuts = np.r_[0., partitions, 1.]
    worst = 0.
    maximum_chord = 0.
    for a, b in zip(cuts[:-1], cuts[1:]):
        p = np.asarray(tuple(edge.Value(first + a*(last-first))))
        q = np.asarray(tuple(edge.Value(first + b*(last-first))))
        vector = q - p
        squared = float(vector @ vector)
        maximum_chord = max(maximum_chord, math.sqrt(squared))
        for fraction in (.25, .5, .75):
            x = np.asarray(tuple(edge.Value(first + (a + fraction*(b-a))*(last-first))))
            projection = p + (np.clip(float((x-p) @ vector) / squared, 0., 1.)*vector if squared else 0.)
            worst = max(worst, float(np.linalg.norm(x-projection)))
    return worst, maximum_chord


def plan_tangent_edge_retry(topology, arrays, size, *, minimum_sicn=.08, locked_edge_ids=()):
    """Propose bounded arc-length seeds on original tangent trim curves.

    Fine isotropic sampling at a zero-angle CAD trim can lower the attainable
    Tet quality. Search a coarser first interval within the user's maximum
    size, using the fixed-facet bound to choose the smallest tested spacing
    with a factor-two margin. This deliberately replaces the native curvature
    partition on the nominated curves and reports its sampled deviation.
    Locked user/interface curves are never changed. Callers must prove that
    arrays and topology came from the exact same CAD bytes before calling.
    """
    from .edge_partition import seed_parameters

    if not math.isfinite(size) or size <= 0:
        raise ValueError("Expected a finite positive CAD seed size")
    diagnosis = diagnose_seed_boundary(arrays, minimum_sicn)
    plan = dict(diagnosis, eligible=False, partitions={}, junctions=[],
                source_boundary_changed=False, cad_geometry_modified=False,
                parameter_backend="arc_length_quadrature", user_maximum_size=float(size),
                native_curvature_partition_preserved=True)
    if not diagnosis["deficient_facets"] or diagnosis["deficient_facets"] > 64:
        return plan
    selected = diagnosis["edge_ids"]
    if any(i >= len(topology.complete.edges) for i in selected) or any(
        i >= len(topology.complete.faces) for i in diagnosis["face_ids"]
    ):
        raise ValueError("Seed ownership is outside the source CAD")
    if not selected or len(selected) > 16:
        plan["reason"] = "The limiting facets do not identify a bounded CAD-curve retry"
        return plan
    junctions = _tangent_junctions(topology, set(selected), diagnosis["face_ids"])
    affected = sorted({i for junction in junctions for i in junction["edge_ids"]})
    if not affected:
        plan["reason"] = "No same-direction tangent CAD trim junction was identified"
        return plan
    if set(affected).intersection(map(int, locked_edge_ids)):
        plan["reason"] = "A required CAD curve has a locked user or interface partition"
        return plan
    shapes = topology.complete.edges
    lengths = {i: float(shapes[i].mass) for i in affected}
    owners = np.asarray(arrays["boundary_edge_ids"])
    counts = {i: int(np.count_nonzero(owners == i)) for i in affected}
    if any(not math.isfinite(lengths[i]) or lengths[i] <= 0 or counts[i] == 0 for i in affected):
        raise ValueError("A nominated CAD curve has no positive complete seed interval")
    lower = min(size, max(size/16, min(lengths[i]/counts[i] for i in affected)))
    best = None
    attempts = []
    for spacing in np.unique(np.minimum(size, np.geomspace(lower, size, 13))):
        intervals = {i: max(1, math.ceil(lengths[i]/spacing)) for i in affected}
        if sum(intervals.values()) > 4096:
            attempts.append(dict(spacing=float(spacing), skipped="Local curve interval budget"))
            continue
        partitions = {i: seed_parameters(shapes[i], intervals[i] + 1, backend="quadrature")
                      for i in affected}
        facets = []
        for junction in junctions:
            row = [junction["point"]]
            for edge_id, at_start in zip(junction["edge_ids"], junction["from_start"]):
                cuts = np.r_[0., partitions[edge_id], 1.]
                fraction = cuts[1] if at_start else cuts[-2]
                first, last = map(float, shapes[edge_id].parameter_interval)
                row.append(tuple(shapes[edge_id].Value(first + fraction*(last-first))))
            facets.append(row)
        bounds = fixed_facet_sicn_bounds(np.asarray(facets).reshape(-1, 3),
                                          np.arange(3*len(facets)).reshape(-1, 3))
        minimum = float(bounds.min())
        attempts.append(dict(spacing=float(spacing), predicted_min_facet_sicn=minimum))
        if best is None or minimum > best[0]:
            best = minimum, float(spacing), partitions
        if minimum >= 2*minimum_sicn:
            break
    if best is None:
        plan.update(reason="The requested local curve retry exceeds 4096 intervals", spacing_search=attempts)
        return plan
    minimum, spacing, partitions = best
    plan.update(junctions=junctions, edge_ids=affected, spacing_search=attempts,
                predicted_min_facet_sicn=minimum, requested_spacing=spacing)
    if minimum <= minimum_sicn:
        plan["reason"] = "No tested CAD interval within the requested size clears the necessary quality bound"
        return plan
    samples = {i: _curve_sample_error(shapes[i], partitions[i]) for i in affected}
    if any(chord > size*(1+1e-10) for _, chord in samples.values()):
        raise ValueError("A proposed CAD interval exceeds the user's maximum size")
    plan.update(eligible=True, reason="A tangent trim retry is available; complete mesh audit is required",
                source_boundary_changed=True, native_curvature_partition_preserved=False,
                partitions={str(i): partitions[i].tolist() for i in affected},
                original_edge_lengths={str(i): lengths[i] for i in affected},
                predicted_margin_met=minimum >= 2*minimum_sicn,
                sampled_curve_chord_error={str(i): samples[i][0] for i in affected},
                maximum_chord={str(i): samples[i][1] for i in affected})
    return plan


def apply_edge_retry_plan(topology, plan):
    """Apply a previously inspected eligible plan to the same original CAD."""
    if not plan.get("eligible"):
        raise ValueError("No eligible CAD boundary seed retry")
    updates = []
    for key, raw in plan["partitions"].items():
        edge_id = int(key)
        if edge_id < 0 or edge_id >= len(topology.complete.edges):
            raise ValueError("A retry curve is outside the source CAD")
        edge = topology.complete.edges[edge_id]
        length = plan["original_edge_lengths"][key]
        if not math.isclose(float(edge.mass), length, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("The retry plan does not match the source CAD curve")
        values = np.asarray(raw, dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all() or np.any(np.diff(np.r_[0., values, 1.]) <= 0):
            raise ValueError("Invalid retry curve partition")
        old = edge.partition
        updates.append((edge, values, [] if old is None else list(old)))
    try:
        for edge, values, _ in updates:
            edge.partition = values
        topology.rebuild()
    except Exception:
        for edge, _, old in updates:
            edge.partition = old
        topology.rebuild()
        raise


def _curve_parameter_table(edge, from_start):
    """Dense chord-length table; evaluations themselves remain on exact CAD."""
    first, last = map(float, edge.parameter_interval)
    if not (-sys.float_info.max < first < last < sys.float_info.max and math.isfinite(last-first)):
        raise ValueError("A selected curve needs a finite parameter interval")
    fractions = np.unique(np.r_[np.linspace(0., 1., 4097), np.geomspace(1e-9, .1, 128),
                                1-np.geomspace(1e-9, .1, 128)])
    parameters = first+fractions*(last-first)
    points = np.array([tuple(edge.Value(float(t))) for t in parameters])
    if not np.isfinite(points).all():
        raise ValueError("Non-finite source CAD curve sample")
    if not from_start:
        points, parameters = points[::-1], parameters[::-1]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if not arc[-1] > 0 or np.any(np.diff(arc) <= 0):
        raise ValueError("A selected curve cannot be ordered by sampled arc length")
    return arc, parameters, points


def _native_curve_chain(edge, curve_id, junction, from_start, arrays):
    """Recover a complete original curve chain and its exact CAD parameters."""
    graph = defaultdict(list)
    lines = arrays["boundary_edges"][arrays["boundary_edge_ids"] == curve_id]
    for a, b in lines:
        graph[int(a)].append(int(b))
        graph[int(b)].append(int(a))
    endpoints = [n for n, adjacent in graph.items() if len(adjacent) == 1]
    if len(endpoints) != 2 or any(len(adjacent) not in (1, 2) for adjacent in graph.values()):
        raise ValueError("Expected one complete open CAD curve chain")
    xyz = np.asarray(arrays["points"])
    start = min(endpoints, key=lambda n: np.linalg.norm(xyz[n]-junction))
    tolerance = max(1., float(edge.mass))*1e-9
    if np.linalg.norm(xyz[start]-junction) > tolerance:
        raise ValueError("The source CAD junction vertex is absent from the seed")
    chain, visited, previous, current = [start], {start}, None, start
    while True:
        following = [n for n in graph[current] if n != previous]
        if not following:
            break
        previous, current = current, following[0]
        if current in visited:
            raise ValueError("Repeated or closed source curve chain")
        chain.append(current)
        visited.add(current)
    if len(chain) != len(graph) or len(chain) > 4096:
        raise ValueError("Disconnected curve chain or local curve-node budget exceeded")
    arc, parameters, samples = _curve_parameter_table(edge, from_start)
    lo, hi = map(float, edge.parameter_interval)
    other_endpoint = np.asarray(tuple(edge.Value(hi if from_start else lo)))
    if np.linalg.norm(xyz[chain[-1]]-other_endpoint) > tolerance:
        raise ValueError("The source CAD curve endpoint is absent from the seed chain")
    recovered, residuals = [], []
    for node in chain:
        point = xyz[node]
        t = float(parameters[np.argmin(np.linalg.norm(samples-point, axis=1))])
        for _ in range(12):
            delta = np.asarray(tuple(edge.Value(t)))-point
            derivative = edge.Tangent(t)
            tangent = np.array((derivative.x, derivative.y, derivative.z))
            norm2 = float(tangent@tangent)
            if not math.isfinite(norm2) or norm2 <= 0:
                raise ValueError("A selected curve has no finite positive tangent")
            step = float(delta@tangent)/norm2
            t = float(np.clip(t-step, lo, hi))
            if abs(step) <= max(1., abs(t))*1e-15:
                break
        residual = float(np.linalg.norm(np.asarray(tuple(edge.Value(t)))-point))
        if residual > tolerance:
            raise ValueError("A seed node cannot be recovered on its original CAD curve")
        recovered.append(t)
        residuals.append(residual)
    recovered = np.asarray(recovered)
    distance = (np.interp(recovered, parameters, arc) if from_start
                else np.interp(recovered, parameters[::-1], arc[::-1]))
    if np.any(np.diff(distance) <= 0):
        raise ValueError("Seed nodes are not ordered along their original CAD curve")
    return np.array(chain), recovered, distance, max(residuals)


def measure_curve_discretization(topology, arrays, edge_ids):
    """Measure actual saved curve chords with quarter/midpoint CAD samples.

    These samples and parameter-recovery residuals are observations, not a
    continuous Hausdorff-error certificate. The caller records this scope.
    """
    result = {}
    for edge_id in sorted(set(map(int, edge_ids))):
        edge = topology.complete.edges[edge_id]
        lo, hi = map(float, edge.parameter_interval)
        if not (-sys.float_info.max < lo < hi < sys.float_info.max and math.isfinite(hi-lo)):
            raise ValueError("A measured curve needs a finite parameter interval")
        nodes, parameters, _, residual = _native_curve_chain(
            edge, edge_id, np.asarray(tuple(edge.Value(lo))), True, arrays)
        error, chord = _curve_sample_error(edge, (parameters[1:-1]-lo)/(hi-lo))
        result[str(edge_id)] = dict(intervals=len(nodes)-1, sampled_maximum_deviation_mm=error,
                                   maximum_chord_mm=chord, parameter_recovery_error_mm=residual)
    return result


def plan_boundary_edge_retry(topology, arrays, size, *, minimum_sicn=.08, locked_edge_ids=()):
    """Keep the existing tangent policy, then try one general curve junction.

    The fallback selects unequal first intervals from the existing exact-CAD
    seed nodes. It coarsens only the two prefixes and their transition, keeping
    all later partition points. Its corner prediction is only a necessary
    quality condition: the complete surface, volume and saved mixed mesh must
    still pass their checks. One junction, at most 16 nominated curves and
    4096 first-interval pairs bound this retry; no model IDs are selection rules.
    """
    tangent = plan_tangent_edge_retry(topology, arrays, size, minimum_sicn=minimum_sicn,
                                      locked_edge_ids=locked_edge_ids)
    if tangent["eligible"]:
        return dict(tangent, kind="tangent")
    diagnosis = diagnose_seed_boundary(arrays, minimum_sicn)
    rejected = dict(tangent, kind="junction", reason="No improving bounded CAD curve-junction retry")
    if not 0 < diagnosis["deficient_facets"] <= 64 or not 1 < len(diagnosis["edge_ids"]) <= 16:
        return rejected
    locked = set(map(int, locked_edge_ids))
    proposals, errors, tested_total = [], [], 0
    for first, second in combinations(diagnosis["edge_ids"], 2):
        if {first, second}.intersection(locked):
            errors.append("A nominated curve has a locked user or interface partition")
            continue
        a, b = topology.complete.edges[first], topology.complete.edges[second]
        if not any(a in face.edges and b in face.edges for face in
                   (topology.complete.faces[i] for i in diagnosis["face_ids"])):
            continue
        for vertex in sorted(set(a.vertices).intersection(b.vertices), key=lambda v: tuple(v.p)):
            ends = [_endpoint(a, vertex), _endpoint(b, vertex)]
            if any(end is None for end in ends):
                continue
            try:
                curves = [_native_curve_chain(edge, edge_id, ends[0][0], end[1], arrays)
                          for edge, edge_id, end in zip((a, b), (first, second), ends)]
                corner = {int(curves[0][0][0]), int(curves[0][0][1]), int(curves[1][0][1])}
                if not any(set(facet["nodes"]) == corner for facet in diagnosis["facets"]):
                    continue
                available = [np.flatnonzero((curve[2] > 0) & (curve[2] <= size*(1+1e-10))) for curve in curves]
                if any(not len(values) for values in available):
                    continue
                candidate_count = len(available[0])*len(available[1])
                if tested_total+candidate_count > 4096:
                    errors.append("The first-interval candidate budget exceeds 4096")
                    continue
                tested_total += candidate_count
                left, right = np.meshgrid(available[0], available[1], indexing="ij")
                pairs = np.column_stack((left.ravel(), right.ravel()))
                triangles = np.column_stack((np.full(candidate_count, curves[0][0][0]),
                                             curves[0][0][pairs[:, 0]], curves[1][0][pairs[:, 1]]))
                bounds = fixed_facet_sicn_bounds(arrays["points"], triangles)
                best, i, j = max((float(bound), int(i), int(j)) for bound, (i, j) in zip(bounds, pairs))
                if best <= max(minimum_sicn, diagnosis["minimum_fixed_facet_bound"]):
                    continue
                partitions, samples, lengths, selection = {}, {}, {}, []
                transition = max(curves[0][2][i], curves[1][2][j])
                for edge, edge_id, data, chosen in zip((a, b), (first, second), curves, (i, j)):
                    nodes, parameters, arc, residual = data
                    lo, hi = map(float, edge.parameter_interval)
                    old = np.sort((parameters[1:-1]-lo)/(hi-lo))
                    transition_index = max(chosen, int(np.argmin(np.abs(arc-transition))))
                    retained = np.unique(np.r_[0, chosen, np.arange(transition_index, len(nodes))])
                    interior = np.sort((parameters[retained[1:-1]]-lo)/(hi-lo))
                    before, after = _curve_sample_error(edge, old), _curve_sample_error(edge, interior)
                    if after[1] > size*(1+1e-10):
                        raise ValueError("A retained interval exceeds the user's maximum chord size")
                    key = str(edge_id)
                    partitions[key], lengths[key] = interior.tolist(), float(edge.mass)
                    samples[key] = dict(before_sampled_maximum_deviation_mm=before[0],
                                        planned_sampled_maximum_deviation_mm=after[0],
                                        before_maximum_chord_mm=before[1], planned_maximum_chord_mm=after[1])
                    selection.append(dict(edge_id=edge_id, first_original_node=int(nodes[chosen]),
                                          estimated_first_arc_interval=float(arc[chosen]),
                                          removed_prefix_nodes=chosen-1,
                                          removed_transition_nodes=max(0, transition_index-chosen-1),
                                          estimated_transition_arc=float(arc[transition_index]),
                                          coordinate_recovery_error_mm=residual))
                if not any(s["removed_prefix_nodes"]+s["removed_transition_nodes"] for s in selection):
                    continue
                proposals.append(dict(diagnosis, eligible=True, kind="junction", partitions=partitions,
                                      original_edge_lengths=lengths, affected_edge_ids=[first, second],
                                      method="unequal first-interval CAD curve retry with coordinated transition",
                                      reason="A general CAD curve junction admits an improved boundary discretization",
                                      predicted_min_facet_sicn=best, tested_candidates=candidate_count,
                                      junction_tangent_angle_degrees=float(np.degrees(np.arccos(np.clip(ends[0][2]@ends[1][2], -1, 1)))),
                                      selection=selection, curve_chord_samples=samples,
                                      approximation_scope="Quarter/midpoint samples on curve chords; not a certified maximum",
                                      parameter_backend="native seed coordinate projection and dense chord arc table",
                                      source_boundary_changed=True, cad_geometry_modified=False,
                                      native_curvature_partition_preserved=False, user_maximum_size=float(size),
                                      requires_surface_repair=True))
            except ValueError as error:
                errors.append(str(error))
    if not proposals:
        if errors:
            rejected["reason"] = "; ".join(sorted(set(errors)))
        return rejected
    result = max(proposals, key=lambda proposal: proposal["predicted_min_facet_sicn"])
    result["total_first_interval_pairs_evaluated"] = tested_total
    return result
