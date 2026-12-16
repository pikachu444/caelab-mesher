"""Signed first-order element metrics in Gmsh node order.

Jacobians are stored transposed (one edge per row). The reference maps
have equilateral simplex factors, unit tensor intervals and a square
pyramid with unit lateral edges. Raw SJ never uses the ideal correction.
"""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np


TET_CORNERS = ((0, 1, 2, 3), (1, 0, 3, 2), (2, 0, 1, 3), (3, 0, 2, 1))
HEX_CORNERS = ((0, 1, 3, 4), (1, 2, 0, 5), (2, 3, 1, 6), (3, 0, 2, 7),
               (4, 7, 5, 0), (5, 4, 6, 1), (6, 5, 7, 2), (7, 6, 4, 3))
WEDGE_CORNERS = ((0, 1, 2, 3), (1, 2, 0, 4), (2, 0, 1, 5),
                 (3, 5, 4, 0), (4, 3, 5, 1), (5, 4, 3, 2))
PYRAMID_BASE = ((0, 1, 3, 4), (1, 2, 0, 4), (2, 3, 1, 4), (3, 0, 2, 4))
# The apex is not trivalent. Keep all four oriented one-sided frames.
_APEX = tuple((4, i, (i-1) % 4, (i-2) % 4) for i in range(4))
_TRI = [(0, 0), (1, 0), (.5, math.sqrt(3)/2)]
_SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]


def _layer(base, z):
    return [(x, y, z) for x, y in base]


_IDEAL = {
    "tri3": _TRI, "quad4": _SQUARE,
    "tet4": _layer(_TRI, 0) + [(.5, math.sqrt(3)/6, math.sqrt(2/3))],
    "hex8": _layer(_SQUARE, 0) + _layer(_SQUARE, 1),
    "wedge6": _layer(_TRI, 0) + _layer(_TRI, 1),
    "pyramid5": _layer(_SQUARE, 0) + [(.5, .5, math.sqrt(.5))],
}
_FRAMES = {"tet4": TET_CORNERS, "hex8": HEX_CORNERS, "wedge6": WEDGE_CORNERS,
           "pyramid5": PYRAMID_BASE + _APEX}
for _name, _n in (("tri3", 3), ("quad4", 4)):
    _FRAMES[_name] = tuple((i, (i+1) % _n, (i-1) % _n) for i in range(_n))


@dataclass(frozen=True)
class Quality:
    corner_sj: np.ndarray
    sicn_samples: np.ndarray
    sj: np.ndarray
    sicn: np.ndarray
    determinant_lower: np.ndarray


def _unit(v):
    lengths = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(lengths <= 0) or not np.isfinite(lengths).all():
        raise ValueError("Singular edge or normal")
    return v / lengths


def _derivatives(family, u, v, w):
    """Non-corner reference derivatives on unit intervals."""
    if family == "wedge6":
        base = np.array([[-1, 1, 0], [-1, 0, 1]])
        bary = np.array([1-u-v, u, v])
        return np.vstack((np.hstack(((1-w)*base, w*base)), np.r_[-bary, bary]))
    du = np.array([v-1, 1-v, v, -v])
    dv = np.array([u-1, -u, u, 1-u])
    basis = np.array([(1-u)*(1-v), u*(1-v), u*v, (1-u)*v])
    if family == "quad4":
        return np.array([du, dv])
    if family == "pyramid5":
        # Remove the two vanishing (1-w) factors of the collapsed chart.
        return np.array([np.r_[du, 0], np.r_[dv, 0], np.r_[-basis, 1]])
    return np.array([np.r_[(1-w)*a, w*a] for a in (du, dv)] + [np.r_[-basis, basis]])


def _det(j):
    return np.sum(np.cross(j[..., 0, :], j[..., 1, :]) * j[..., 2, :], axis=-1)


def cell_measures(family, points):
    """Integrate the actual map. A determinant lower bound is not a volume."""
    p = points-points[:, :1]
    if family == "tet4":
        return _det(p[:, 1:])/6
    if family == "tri3":
        return np.linalg.norm(np.cross(p[:, 1], p[:, 2]), axis=1)/2
    grid = (.5-.5/math.sqrt(3), .5+.5/math.sqrt(3))
    if family == "wedge6":
        samples = [(1/3, 1/3, w) for w in grid]
        weight = .5
    elif family == "hex8":
        samples = list(product(grid, repeat=3))
        weight = 1.
    elif family in ("pyramid5", "quad4"):
        samples = [(u, v, 0.) for u, v in product(grid, repeat=2)]
        weight = 1/3 if family == "pyramid5" else 1.
    else:
        raise ValueError("Unsupported linear family")
    j = np.array([_derivatives(family, *sample) for sample in samples]) @ p[:, None]
    if family == "quad4":
        return np.linalg.norm(np.cross(j[:, :, 0], j[:, :, 1]), axis=2).mean(axis=1)
    return weight*_det(j).mean(axis=1)


def pyramid_distortion(points, quality):
    """The desingularized bilinear determinant attains its extrema at base corners."""
    corners = points[:, PYRAMID_BASE]
    det = _det(corners[:, :, 1:] - corners[:, :, :1])
    ratio = det.min(axis=1) / det.max(axis=1)
    if not np.isfinite(ratio).all() or np.any(ratio < .10) or np.any(quality.sj < .025):
        raise ValueError("Failed pyramid5 signed quality or determinant distortion")
    return ratio


def sweep_distortion(family, points, quality):
    """Bound the minimum determinant relative to its mean on the unit reference prism."""
    if family not in ("hex8", "wedge6"):
        raise ValueError("Expected swept columns")
    mean = cell_measures(family, points)*(2 if family == "wedge6" else 1)
    ratio = np.divide(quality.determinant_lower, mean, out=np.zeros_like(mean), where=mean > 0)
    corners = points.shape[1]//2
    layers = points.reshape(len(points), 2, corners, 3)
    sides = np.linalg.norm(np.roll(layers, -1, axis=2)-layers, axis=3)
    links = np.linalg.norm(layers[:, 1]-layers[:, 0], axis=2)
    lengths = np.column_stack((sides.reshape(len(points), -1), links))
    if (np.any(lengths.max(axis=1) > 100*lengths.min(axis=1))
            or np.any(quality.sj < .025) or np.any(quality.sicn < .025)
            or not np.isfinite(ratio).all() or np.any(ratio < .10)):
        raise ValueError(f"Failed {family} signed quality or determinant distortion")
    return ratio


def _whole_lower(family, p, corner_det):
    """Floating Bernstein lower bound. Nonpositive means invalid or unresolved.

    The oriented bilinear surface area is affine, and the desingularized
    pyramid determinant is bilinear. Wedge determinants are affine over
    each triangle and quadratic axially. Brick degrees are at most (2,2,2).
    """
    if family not in ("hex8", "wedge6"):
        return corner_det.min(axis=1)
    grid = (0., .5, 1.)
    if family == "hex8":
        probes, shape, axes = product(grid, repeat=3), (-1, 3, 3, 3), (1, 2, 3)
    else:
        probes = ((u, v, w) for u, v in ((0, 0), (1, 0), (0, 1)) for w in grid)
        shape, axes = (-1, 3, 3), (2,)
    deriv = np.array([_derivatives(family, *q) for q in probes])
    coeff = _det(deriv @ p[:, None]).reshape(shape)
    for axis in axes:
        a, b, c = np.moveaxis(coeff, axis, 0)
        b[:] = 2*b - (a+c)/2
    return coeff.reshape(len(p), -1).min(axis=1)


def element_quality(family, points, *, normal=None, report_singular=False, singular_value=0.):
    """Evaluate one cell or a batch (n, vertices, 3). Surfaces need an oriented normal.

    Return per-cell minima, individual samples and a whole-cell determinant
    bound in the supplied coordinates. Negative scores retain their sign.
    For diagnostics only, report_singular maps undefined ratios to zero
    so a collapsed cell can be reported alongside its valid neighbours.
    Legacy trial constraints can request a negative singular_value instead.
    """
    family = family.lower()
    if family not in _IDEAL:
        raise ValueError("Unsupported linear family")
    ideal = np.asarray(_IDEAL[family])
    p = np.asarray(points, dtype=float)
    if p.ndim == 2:
        p = p[None]
    if p.ndim != 3 or p.shape[1:] != (len(ideal), 3) or not len(p) or not np.isfinite(p).all():
        raise ValueError("Expected finite 3D element coordinates")
    p = p - p[:, :1]
    corners = np.asarray(_FRAMES[family])
    d = np.eye(len(ideal))[corners[:, 1:]] - np.eye(len(ideal))[corners[:, :1]]
    count = len(d)
    if family not in ("tri3", "tet4"):
        probes = [(1/3, 1/3, .5)] if family == "wedge6" else [(.5, .5, .5)]
        if family == "hex8":
            probes += list(product((.5-.5/math.sqrt(3), .5+.5/math.sqrt(3)), repeat=3))
        d = np.concatenate((d, [_derivatives(family, *q) for q in probes]))
    j = d @ p[:, None]
    a = np.linalg.inv(d @ ideal) @ j
    if report_singular:
        lengths = np.linalg.norm(j, axis=-1, keepdims=True)
        unit = np.divide(j, lengths, out=np.zeros_like(j), where=lengths > 0)
    else:
        unit = _unit(j)
    if ideal.shape[1] == 2:
        if normal is None:
            raise ValueError("Signed surface scores require a reference normal")
        n = _unit(np.broadcast_to(np.asarray(normal, float), (len(p), 3)))[:, None]
        def oriented(m):
            return np.sum(np.cross(m[:, :, 0], m[:, :, 1]) * n, axis=-1)
        sj, det = oriented(unit), oriented(j)
        tangent = a - np.sum(a*n[:, :, None], axis=-1, keepdims=True)*n[:, :, None]
        numerator, denominator = 2*oriented(a), np.sum(tangent**2, axis=(-2, -1))
    else:
        sj, det = _det(unit), _det(j)
        cof = np.cross(np.roll(a, -1, axis=2), np.roll(a, -2, axis=2))
        numerator = 3*_det(a)
        denominator = np.linalg.norm(a, axis=(-2, -1))*np.linalg.norm(cof, axis=(-2, -1))
    if ((not report_singular and np.any(denominator <= 0))
            or not all(np.isfinite(x).all() for x in (denominator, numerator, sj, det))):
        raise ValueError("Singular or nonfinite quality denominator")
    sicn = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    if report_singular and singular_value != 0.:
        sj[np.any(lengths[..., 0] == 0, axis=-1)] = singular_value
        sicn[denominator == 0] = singular_value
    lower = _whole_lower(family, p, det[:, :count])
    return Quality(sj[:, :count], sicn, sj.min(axis=1), sicn.min(axis=1), lower)


@dataclass(frozen=True)
class CornerLimit:
    """Independent CAD proof for two forced chord directions at one SJ sample."""
    carrier: str
    sector: str
    angle: float

    @property
    def ceiling(self):
        if not self.carrier or not self.sector or not 0 < self.angle < math.pi:
            raise ValueError("Expected a carrier, sector and nondegenerate forced angle")
        return math.sin(self.angle)


def corner_attainment(score, limit: CornerLimit | None = None, *, target=.025):
    """Evaluate only this SJ sample. No transfer to other corners or SICN."""
    if not math.isfinite(score) or not 0 < target <= 1:
        raise ValueError("Invalid score or target")
    ceiling = 1. if limit is None else limit.ceiling
    if limit is not None and score > ceiling:
        raise ValueError("Measured SJ contradicts the CAD certificate")
    limited = ceiling < target
    return {"passed": score >= (.8*ceiling if limited else target), "limited": limited,
            "raw": score, "ceiling": ceiling, "attainment": score/ceiling}


def tet_trial_quality(points, *, corners=False):
    """Legacy signed trial arrays. Undefined ratios fail even a zero floor."""
    p = np.asarray(points, float)
    if p.ndim != 3 or p.shape[1:] != (4, 3):
        raise ValueError("Expected Nx4x3 tetrahedral coordinates")
    result = np.full((len(p), 5 if corners else 2), -1.)
    valid = np.isfinite(p).all(axis=(1, 2))
    if valid.any():
        q = element_quality("tet4", p[valid], report_singular=True, singular_value=-1.)
        result[valid] = np.column_stack((q.corner_sj if corners else q.sj, q.sicn))
    return result


def fixed_facet_sicn_bounds(points, triangles):
    """Sharp Tet4 SICN ceiling over all possible opposite vertices.

    For singular values a,b of the equilateral facet map, the best column
    is normal with length sqrt(a*b). With q = 2ab/(a²+b²) from the common
    triangle evaluator, the ceiling 3ab/(a²+b²+ab) equals 3q/(2+q).
    Collapsed facets have ceiling zero. This is only a necessary condition.
    """
    xyz = np.asarray(points, float)
    tri = np.asarray(triangles)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite 3D coordinates")
    if tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in "iu":
        raise ValueError("Expected integer triangular connectivity")
    if len(tri) and (tri.min() < 0 or tri.max() >= len(xyz)):
        raise ValueError("Boundary triangle references missing nodes")
    result = np.zeros(len(tri))
    for first in range(0, len(tri), 16384):
        rows = slice(first, first+16384)
        p = xyz[tri[rows]]
        p -= p[:, :1]
        h = np.linalg.norm(p, axis=2).max(1)
        np.divide(p, h[:, None, None], out=p, where=h[:, None, None] > 0)
        normal = np.cross(p[:, 1], p[:, 2])
        valid = np.linalg.norm(normal, axis=1) > 0
        if valid.any():
            q = element_quality("tri3", p[valid], normal=normal[valid]).sicn
            result[rows][valid] = 3*q/(2+q)
    return result
