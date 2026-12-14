"""Bounded native Tet improvement with unchanged CAD surface discretization.

Netgen's ``m`` moves interior nodes and ``s`` exchanges interior faces. Neither
operation repairs a poor fixed CAD boundary facet. The normalized
minimum-altitude / longest-edge measure (``tet_quality``) remains an
inspection metric, not a solver admission rule.
"""
from __future__ import annotations

import hashlib
import os
import time
import numpy as np

from .tet_quality import quality_values

_THRESHOLD = .2
_FACES = np.array(((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)))


def _rows(values):
    values = np.ascontiguousarray(values, dtype=np.int64)
    return values.view(np.dtype([(str(i), np.int64) for i in range(values.shape[1])])).ravel()


def _metrics(arrays):
    points, cells, bodies = (arrays[key] for key in ('points', 'tetrahedra', 'body_ids'))
    quality = quality_values(points, cells)
    volumes = np.empty(len(cells), float)
    for offset in range(0, len(cells), 65536):
        p = points[cells[offset:offset + 65536]]
        volumes[offset:offset + len(p)] = np.einsum(
            'ij,ij->i', p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6
    if not len(cells) or np.any(~np.isfinite(volumes) | (volumes <= 0)):
        raise ValueError('Every tetrahedron must retain a finite positive signed volume.')
    result = {}
    for body in np.unique(bodies):
        selected = bodies == body
        q = quality[selected]
        result[str(int(body))] = dict(
            tetrahedra=len(q), below_threshold=int(np.count_nonzero(q < _THRESHOLD)),
            minimum_quality=float(q.min()), deficit=float(np.maximum(0., _THRESHOLD - q).sum()),
            volume=float(volumes[selected].sum()))
    return result


def _body_boundary(cells):
    """Canonical oriented skin; also reject holes caused by duplicated cells."""
    faces = cells[:, _FACES].reshape(-1, 3)
    inversions = sum((faces[:, i] > faces[:, j]).astype(np.int8)
                     for i in range(3) for j in range(i + 1, 3))
    sign = 1 - 2 * (inversions % 2)
    keys = _rows(np.sort(faces, axis=1))
    order = np.argsort(keys, kind='stable')
    keys = keys[order]
    unique, first, counts = np.unique(keys, return_index=True, return_counts=True)
    orientation = np.add.reduceat(sign[order], first)
    if np.any(counts > 2) or np.any(orientation[counts == 2] != 0):
        raise ValueError('Tetrahedra contain nonmanifold or equally oriented shared faces.')
    return unique[counts == 1], orientation[counts == 1]


def _surface_signature(cells, owners):
    return np.sort(_rows(np.column_stack((np.sort(cells, axis=1), owners))))


def _assess_candidate(before, candidate, before_metrics, candidate_metrics=None):
    """Return measured candidate metrics or reject without altering the input."""
    if candidate['points'].shape != before['points'].shape:
        raise ValueError('Native optimization changed the source node inventory.')
    for cells, owners in (('triangles', 'face_ids'), ('quads', 'quad_face_ids'),
                          ('boundary_edges', 'boundary_edge_ids')):
        if not np.array_equal(_surface_signature(before[cells], before[owners]),
                              _surface_signature(candidate[cells], candidate[owners])):
            raise ValueError('Native optimization changed a fixed CAD facet, edge or owner.')
    fixed = np.unique(np.concatenate([before[key].ravel()
                                     for key in ('triangles', 'quads', 'boundary_edges')]))
    if not np.array_equal(before['points'][fixed], candidate['points'][fixed]):
        raise ValueError('Native optimization moved a fixed CAD boundary node.')
    measured = _metrics(candidate) if candidate_metrics is None else candidate_metrics
    if measured.keys() != before_metrics.keys():
        raise ValueError('Native optimization changed the CAD body inventory.')
    improved = False
    for body, previous in before_metrics.items():
        current = measured[body]
        if not np.isclose(current['volume'], previous['volume'], rtol=1e-10, atol=0.):
            raise ValueError('Native optimization changed a CAD body volume.')
        if (current['minimum_quality'] < previous['minimum_quality']
                or current['below_threshold'] > previous['below_threshold']
                or current['deficit'] > previous['deficit']):
            raise ValueError('Native optimization worsened a body quality measure.')
        improved |= (current['below_threshold'] < previous['below_threshold']
                     or current['deficit'] < previous['deficit'])
        old_skin = _body_boundary(before['tetrahedra'][before['body_ids'] == int(body)])
        new_skin = _body_boundary(candidate['tetrahedra'][candidate['body_ids'] == int(body)])
        if not all(np.array_equal(a, b) for a, b in zip(old_skin, new_skin)):
            raise ValueError('Native optimization changed the oriented boundary of a CAD body.')
    if not improved:
        raise ValueError('Native optimization did not improve the measured quality.')
    return measured


def improve_volume_mesh(mesh, topology, reference, uv_rows, parameters, *, pending=None):
    """Try one native ``ms``/3 pass, publishing only a preserved, improved mesh.

    Mutate the original generated native mesh to retain its original local size
    field (Netgen Mesh.Copy does not copy that field). Original NumPy arrays and
    UV data remain available for rollback. The caller must not reuse the mutated
    native object after this function. Worker cancellation/time/RSS limits still
    enclose the whole operation; no secondary worker or larger budget is used.
    """
    from netgen.meshing import MeshingParameters
    from .cad_mesh_pipeline import read_netgen_mesh

    started = time.monotonic()
    previous = _metrics(reference)
    report = dict(policy='native_interior_ms3_v1', threshold=_THRESHOLD, strategy='ms',
                  steps=3, original_local_size_field=True, before=previous, accepted=False,
                  native_call_completed=False)
    if not any(body['below_threshold'] for body in previous.values()):
        if pending is not None:
            raise ValueError('The restored Tet mesh has no pending quality improvement.')
        report.update(status='not_needed', seconds=time.monotonic() - started)
        return reference, uv_rows, report
    if pending is not None:
        # An unsupported, interrupted or corrupt restore must reach the GUI as
        # a failed job. A successfully optimized candidate still uses the
        # regular per-body quality, boundary and volume assessment below.
        pending.run_pending()
    candidate = None
    try:
        if pending is None:
            mesh.OptimizeVolumeMesh(MeshingParameters(**parameters, optimize3d='ms', optsteps3d=3))
        report['native_call_completed'] = True
        candidate, _ = read_netgen_mesh(mesh, topology)
        report['candidate'] = _metrics(candidate)
        # Retain a compact record of what the native call actually returned,
        # including when the quality decision selects the original arrays.
        if os.environ.get('CAELAB_MESHER_TET_OPTIMIZER_AUDIT') == '1':
            report['candidate_array_sha256'] = {
                name: hashlib.sha256(np.ascontiguousarray(values).ravel()).hexdigest()
                for name, values in candidate.items()
            }
        _assess_candidate(reference, candidate, previous, report['candidate'])
    except Exception as exc:
        if pending is not None and (candidate is None or not isinstance(exc, ValueError)):
            # A failed native result read or unexpected worker error cannot be
            # presented as a successful recovery of the original candidate.
            raise
        report.update(status='retained_original', reason=str(exc), seconds=time.monotonic() - started)
        return reference, uv_rows, report
    # Retain original surface ordering, winding, UVs, edge seeds and CAD owners.
    # Only validated interior node coordinates and Tet connectivity can change.
    result = dict(reference, points=candidate['points'], tetrahedra=candidate['tetrahedra'],
                  body_ids=candidate['body_ids'])
    report.update(status='improved', accepted=True, seconds=time.monotonic() - started)
    return result, uv_rows, report
