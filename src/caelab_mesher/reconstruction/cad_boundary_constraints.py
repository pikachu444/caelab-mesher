"""Recover locked CAD edge partitions from exact native face ancestry.

The native interface is identified by shared node IDs and recorded face IDs.
Only the common topological edges of those faces are considered. Public OCCT
point projection then recovers parameters and certifies each original segment.

The caller supplies the locked boundary record (``length_unit``, ``nodes`` and
face-paired ``segments``); collecting it from an editable document belongs to
the application that owns that document.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np


def recover_partitions(geometry, boundary, *, source_unit):
    """Return exact normalized edge parameters for verified native interfaces."""
    from netgen.occ import Pnt

    factors = {'m': 1., 'mm': .001, 'cm': .01, 'um': 1e-6, 'in': .0254}
    if boundary.get('length_unit') not in factors or source_unit not in factors:
        raise ValueError('Locked interface coordinates need supported source and model units.')
    factor = factors[boundary['length_unit']] / factors[source_unit]
    points = {int(node): np.asarray(value, float) * factor for node, value in boundary['nodes'].items()}
    if any(point.shape != (3,) or not np.isfinite(point).all() for point in points.values()):
        raise ValueError('Locked interface coordinates must be finite three-dimensional points.')
    edge_ids = {edge: index for index, edge in enumerate(geometry.edges)}
    face_edges = [{edge_ids[edge] for edge in face.edges} for face in geometry.faces]
    parameters, edge_nodes, edge_segments = {}, defaultdict(dict), defaultdict(set)

    def parameter(edge_id, node):
        key = (edge_id, node)
        if key in parameters:
            return parameters[key]
        edge = geometry.edges[edge_id]
        first, last = map(float, edge.parameter_interval)
        if not last > first:
            return None
        target = points[node]
        scale = max(float(edge.mass), 1.)
        tolerance = scale * 1e-10
        start, end = np.asarray(tuple(edge.start)), np.asarray(tuple(edge.end))
        if np.linalg.norm(target - start) <= tolerance:
            value = 0.
        elif np.linalg.norm(target - end) <= tolerance:
            value = 1.
        else:
            try:
                # Public Netgen Split delegates to OCCT IntTools_Context;
                # its result exposes the exact projected curve parameter.
                pieces = edge.Split(Pnt(*map(float, target)))
                projected = float(pieces[0].parameter_interval[1])
                value = (projected - first) / (last - first)
                actual = np.asarray(tuple(edge.Value(projected)))
                if not 0. < value < 1. or np.linalg.norm(actual - target) > tolerance:
                    value = None
            except Exception:
                value = None
        parameters[key] = value
        return value

    for segment in boundary['segments']:
        a, b = segment['nodes']; left, right = segment['faces']
        if a == b or a not in points or b not in points or not (0 <= left < len(face_edges) and 0 <= right < len(face_edges)):
            raise ValueError('Locked interface contains invalid native nodes or CAD faces.')
        matches = []
        for edge_id in face_edges[left] & face_edges[right]:
            values = [parameter(edge_id, node) for node in (a, b)]
            if all(value is not None for value in values):
                matches.append((edge_id, values))
        if len(matches) != 1:
            raise ValueError('A native interface segment does not belong to exactly one common CAD edge; its old partition cannot be proved.')
        edge_id, values = matches[0]
        edge_nodes[edge_id].update(zip((a, b), values))
        native_edge = tuple(sorted((a, b)))
        if native_edge in edge_segments[edge_id]:
            raise ValueError('A locked CAD interface contains a repeated native segment.')
        edge_segments[edge_id].add(native_edge)
    result = {}
    for edge_id, nodes in edge_nodes.items():
        edge = geometry.edges[edge_id]
        ordered = sorted(nodes, key=nodes.get)
        values = np.asarray([nodes[node] for node in ordered])
        closed = np.linalg.norm(np.asarray(tuple(edge.start)) - np.asarray(tuple(edge.end))) <= max(float(edge.mass), 1.) * 1e-10
        if closed and len(ordered) < 3:
            raise ValueError('A closed CAD edge needs at least three distinct native boundary nodes.')
        if not len(values) or values[0] != 0. or (not closed and values[-1] != 1.):
            raise ValueError('A locked native interface does not cover the complete exact CAD edge.')
        if np.any(np.diff(values) <= 1e-14):
            raise ValueError('A locked CAD edge has repeated native nodes at one curve parameter.')
        expected = {tuple(sorted(pair)) for pair in zip(ordered, ordered[1:])}
        if closed:
            expected.add(tuple(sorted((ordered[-1], ordered[0]))))
        if expected != edge_segments[edge_id]:
            raise ValueError('The native interface connectivity is not the ordered exact CAD edge partition.')
        result[edge_id] = values[1:] if closed else values[1:-1]
    return result
