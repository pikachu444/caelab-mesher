"""CAD edge seeding helpers on the public Netgen OCC Python API.

* ``native_edge_index`` maps a Netgen ``Element1D`` to the zero-based index of
  its geometric edge (``Element1D.edgenr`` is one-based).
* ``seed_parameters`` places ``n_nodes`` nodes along an edge with a geometric
  size ratio ``bias`` between the last and the first interval, measured in arc
  length, and returns the interior normalized curve parameters accepted by
  ``netgen.occ.Edge.partition``. Arc length is integrated from
  ``Edge.Value`` samples (chord sums with Richardson extrapolation), so the
  result does not depend on the edge's parameterization.
"""
from __future__ import annotations

import math

import numpy as np

_SAMPLES = 2048


def vector(value):
    """Three float components of a Netgen/OCCT point or vector."""
    array = np.asarray(tuple(value), dtype=float)
    if array.shape != (3,):
        raise ValueError("Expected a three-component point or vector")
    return array


_vector = vector


def native_edge_index(mesh, element):
    """Zero-based geometric edge of a Netgen 1D segment."""
    number = getattr(element, "edgenr", None)
    if number is None:
        number = element.index
    number = int(number)
    if number < 1:
        raise ValueError("A Netgen segment is not classified on a CAD edge")
    return number - 1


def _cumulative_arc(edge, first, last, samples):
    t = np.linspace(first, last, samples + 1)
    points = np.array([vector(edge.Value(float(v))) for v in t])
    chords = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return t, np.concatenate(([0.0], np.cumsum(chords)))


def arc_length_table(edge, samples=_SAMPLES):
    """Parameters and arc lengths on a uniform parameter grid (Richardson O(h^4))."""
    first, last = map(float, edge.parameter_interval)
    if not (math.isfinite(first) and math.isfinite(last) and last > first):
        raise ValueError("The CAD edge has no finite increasing parameter interval")
    coarse_t, coarse = _cumulative_arc(edge, first, last, samples)
    _, fine = _cumulative_arc(edge, first, last, 2 * samples)
    arc = fine[::2] + (fine[::2] - coarse) / 3.0
    if not np.isfinite(arc).all() or arc[-1] <= 0 or np.any(np.diff(arc) < 0):
        raise ValueError("Cannot measure the CAD edge arc length")
    return coarse_t, arc


def interval_fractions(n_nodes, bias=1.0):
    """Normalized cumulative positions of ``n_nodes`` nodes with geometric bias."""
    if type(n_nodes) is not int or n_nodes < 2:
        raise ValueError("An edge seed needs at least two nodes")
    bias = float(bias)
    if not math.isfinite(bias) or bias <= 0:
        raise ValueError("An edge seed bias must be positive and finite")
    intervals = n_nodes - 1
    if intervals == 1 or abs(bias - 1.0) < 1e-12:
        sizes = np.ones(intervals)
    else:
        sizes = bias ** (np.arange(intervals) / (intervals - 1))
    positions = np.concatenate(([0.0], np.cumsum(sizes)))
    return positions / positions[-1]


def seed_parameters(edge, n_nodes, bias=1.0, backend=None):
    """Interior normalized parameters for ``n_nodes`` arc-length seeded nodes.

    ``backend`` is accepted for call-site compatibility; the arc-length
    quadrature is always used.
    """
    fractions = interval_fractions(n_nodes, bias)[1:-1]
    if not len(fractions):
        return np.empty(0)
    t, arc = arc_length_table(edge)
    first, last = t[0], t[-1]
    targets = fractions * arc[-1]
    parameters = np.interp(targets, arc, t)
    values = (parameters - first) / (last - first)
    if np.any(np.diff(values) <= 0) or values[0] <= 0 or values[-1] >= 1:
        raise ValueError("Edge seeds are not strictly increasing inside the curve")
    return values


__all__ = ["arc_length_table", "interval_fractions", "native_edge_index", "seed_parameters", "vector"]
