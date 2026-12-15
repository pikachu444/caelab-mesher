"""Intrinsic support geometry and isotropic sizing. All field inputs are normalized."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.distance import cdist


def _points(values):
    points = np.asarray(values, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected nonempty finite 3D points")
    return points


def _positive(x):
    if isinstance(x, bool) or not math.isfinite(x) or x <= 0:
        raise ValueError("Expected a finite positive ratio")
    return x


@dataclass(frozen=True)
class Normalization:
    centroid: tuple[float, float, float]
    diameter: float

    def normalize(self, points):
        return (np.asarray(points) - self.centroid) / self.diameter

    def restore(self, points):
        return np.asarray(points) * self.diameter + self.centroid


def normalization(points, triangles=None, *, areas=None, centers=None):
    """Exact vertex diameter for a finite set or piecewise planar support.

    Supply unique triangles, or the areas and first-moment centers of unique
    planar patches. A cloud alone uses equal point masses (no implied surface).
    """
    p = _points(points)
    # The norm of an affine difference is convex in each argument. Each
    # maximum on a pair of planar triangles is attained at a vertex pair.
    if triangles is not None:
        faces = np.asarray(triangles)
        if (areas is not None or centers is not None or faces.ndim != 2 or faces.shape[1] != 3
                or not faces.size or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(p)):
            raise ValueError("Expected indexed triangles without additional weights")
        faces = np.unique(np.sort(faces, axis=1), axis=0)
        a, b, c = p[faces].transpose(1, 0, 2)
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        centers = a + ((b - a) + (c - a)) / 3
        p = p[np.unique(faces)]
    if centers is None and areas is None:
        centers, areas = p, np.ones(len(p))
    centers, areas = _points(centers), np.asarray(areas, dtype=float)
    if areas.shape != (len(centers),) or not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError("Expected one positive finite area per patch")
    center = p[0] + np.average(centers - p[0], axis=0, weights=areas)
    # Tile both indices to bound working storage even for large point clouds.
    length = max(cdist(p[i:i+512], p[j:j+512]).max()
                 for i in range(0, len(p), 512) for j in range(0, i+1, 512))
    if not np.isfinite(center).all() or not math.isfinite(length) or length <= 0:
        raise ValueError("Invalid centroid or zero/nonfinite support diameter")
    return Normalization(tuple(map(float, center)), float(length))


def transport(points, rotation, scale=1., translation=(0., 0., 0.)):
    """Apply a proper similarity to row vectors, rejecting reflections and shear."""
    r, t = np.asarray(rotation, float), np.asarray(translation, float)
    if (r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(t).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-12, rtol=0)
            or np.linalg.det(r) <= 0):
        raise ValueError("Expected a proper rotation and finite translation")
    return _positive(scale) * (np.asarray(points) @ r.T) + t


def sizing_envelope(h_max, *, curvature=0., epsilon=None, theta_max=None,
                    lfs=None, alpha=1., clearance=None, intervals=1, feature=None, h_min=None):
    """Pointwise upper bound u. Missing caps are inactive, never clipped up."""
    caps = [_positive(h_max)]
    if not math.isfinite(curvature) or curvature < 0:
        raise ValueError("Expected a nonnegative curvature magnitude")
    if curvature:
        if epsilon is not None:
            caps.append(math.sqrt(8 * _positive(epsilon) / curvature))
        if theta_max is not None:
            caps.append(_positive(theta_max) / curvature)
    if lfs is not None:
        caps.append(_positive(alpha) * _positive(lfs))
    if clearance is not None:
        if type(intervals) is not int or intervals < 1:
            raise ValueError("Expected a positive number of intervals")
        caps.append(_positive(clearance) / intervals)
    if feature is not None:
        caps.append(_positive(feature))
    bound = _positive(min(caps))
    if h_min is not None and bound < _positive(h_min):
        raise ValueError(f"Infeasible lower limit {h_min} above cap {bound}")
    return bound


def graded_sizes(sites, caps, gradation, *, probes=None, h_min=None, distance=cdist):
    """Exact finite cone envelope at sites or arbitrary probes.

    The default metric is Euclidean. A supplied pairwise path metric must
    satisfy the triangle inequality. No nodal interpolation is assumed.
    """
    sites, caps = _points(sites), np.asarray(caps, dtype=float)
    if caps.shape != (len(sites),) or not np.isfinite(caps).all() or np.any(caps <= 0):
        raise ValueError("Expected one positive finite cap per site")
    if h_min is not None and caps.min() < _positive(h_min):
        raise ValueError(f"Infeasible cap at site {caps.argmin()}")
    queries = sites if probes is None else _points(probes)
    g = _positive(gradation)
    result = np.empty(len(queries))
    for i in range(0, len(queries), 256):
        batch = queries[i:i+256]
        d = np.asarray(distance(batch, sites))
        if d.shape != (len(batch), len(sites)) or np.any(d < 0) or not np.isfinite(d).all():
            raise ValueError("Invalid distance matrix")
        result[i:i+256] = (caps + g * d).min(axis=1)
    return result
