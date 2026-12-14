"""Retain narrow CAD trims when the native curvature size is too coarse.

These are additional edge size bounds, not CAD repair or prescribed partitions.
The native curvature restriction and the user's exact edge partitions still apply.
"""
from __future__ import annotations

import math
import sys
import numpy as np


def _chord_size(edge, tolerance, first, last):
    def point(value):
        result = np.asarray(tuple(edge.Value(value)), dtype=float)
        if result.shape != (3,) or not np.isfinite(result).all():
            raise ValueError("A CAD trimming curve returned a non-finite point.")
        return result

    pending = [(first, last, point(first), point(last), 0)]
    lengths = []
    while pending:
        a, b, p, q, depth = pending.pop()
        vector = q - p
        squared = float(vector @ vector)
        samples = [point(a + (b - a) * fraction) for fraction in (.25, .5, .75)]
        errors = [float(np.linalg.norm(value - (p + np.clip(float((value - p) @ vector) / squared, 0., 1.) * vector)))
                  if squared else float(np.linalg.norm(value - p)) for value in samples]
        if max(errors) > tolerance:
            if depth >= 20:
                raise ValueError("A narrow CAD trimming curve exceeds the bounded sizing subdivision.")
            middle = a + (b - a) / 2
            pending.extend(((middle, b, samples[1], q, depth + 1),
                            (a, middle, p, samples[1], depth + 1)))
        else:
            lengths.append(math.sqrt(squared))
    if len(lengths) == 1:
        return None
    positive = [value for value in lengths if value > 0]
    return min(positive) if positive else None


def preserve_trimmed_features(topology, size):
    """Guide sizes by sampled chord error, face width and exact edge clearance.

    Only curves belonging to the selected original faces participate. Distances
    are evaluated by their original OCC shapes; neither proximity matching nor
    a different kernel is used to assign CAD ownership. Finite curve samples
    are sizing hints, not an all-points error proof; final mesh checks still apply.
    """
    edges = list(topology.complete.edges)
    ids = topology.original_edges
    faces = [topology.complete.faces[index] for index in topology.chosen]
    selected = sorted({ids[edge] for face in faces for edge in face.edges})
    vertices = {index: set(edges[index].vertices) for index in selected}
    boxes = {index: np.asarray([tuple(p) for p in edges[index].bounding_box], dtype=float)
             for index in selected}
    positive = {index for index in selected if float(edges[index].mass) > 0}
    tolerances, checked = {}, set()
    narrow_faces, close_pairs = 0, 0
    threshold = float(size) / 8

    def restrict(index, distance):
        if index in positive and distance > 0:
            tolerances[index] = min(tolerances.get(index, math.inf), distance / 8)

    for face in faces:
        boundary = list(dict.fromkeys(ids[edge] for edge in face.edges))
        perimeter = sum(float(edges[index].mass) for index in boundary)
        width = 2 * float(face.mass) / perimeter if perimeter else 0.
        if 0 < width < threshold:
            narrow_faces += 1
            for index in boundary:
                restrict(index, width)
        for position, first in enumerate(boundary):
            for second in boundary[position + 1:]:
                pair = tuple(sorted((first, second)))
                if pair in checked or vertices[first] & vertices[second]:
                    continue
                checked.add(pair)
                lower = np.maximum(0., np.maximum(boxes[first][0] - boxes[second][1],
                                                  boxes[second][0] - boxes[first][1]))
                if float(np.linalg.norm(lower)) >= threshold:
                    continue
                distance = float(edges[first].Distance(edges[second]))
                if not math.isfinite(distance) or distance < 0:
                    raise ValueError("An original CAD edge distance is invalid.")
                if 0 < distance < threshold:
                    close_pairs += 1
                    restrict(first, distance)
                    restrict(second, distance)
    bounds = []
    unsampled_edges = []
    for index, tolerance in sorted(tolerances.items()):
        first, last = map(float, edges[index].parameter_interval)
        # OCC can return zero or sentinel bounds on a degenerate CAD edge.
        # Netgen's Edge.Value accesses its 3D curve directly. Keep this edge
        # in the native sizing/mesh and omit only the optional chord samples.
        if not (-sys.float_info.max < first < last < sys.float_info.max and math.isfinite(last - first)):
            unsampled_edges.append(index)
            continue
        maximum = _chord_size(edges[index], tolerance, first, last)
        if maximum is None or maximum >= size:
            continue
        previous = float(edges[index].maxh)
        if maximum < previous:
            edges[index].maxh = maximum
            bounds.append({"edge_id": index, "maxh": maximum, "sampled_chord_tolerance": tolerance})
    if bounds:
        # OCCGeometry captures these properties when it builds its edge table.
        # Rebuild that table from the same shapes, just as explicit partitions do.
        topology.rebuild()
    return {"policy": "exact_trim_feature_chords_v1", "proximity_threshold": threshold,
            "distance_fraction": .125, "narrow_faces": narrow_faces, "close_edge_pairs": close_pairs,
            "edge_size_bounds": bounds, "unsampled_curve_edge_ids": unsampled_edges, "cad_modified": False}
