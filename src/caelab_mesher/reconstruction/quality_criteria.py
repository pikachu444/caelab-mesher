"""Linear-cell screening on ordered connectivity, independent of CAD and solver SDKs."""
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

from ._schema import Record, finite
from .linear_quality import element_quality


_FACES = {
    "tri3": ((0, 1, 2),),
    "quad4": ((0, 1, 2, 3),),
    "tet4": ((0, 1, 2), (0, 1, 3), (1, 2, 3), (2, 0, 3)),
    "hex8": ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
             (2, 3, 7, 6), (3, 0, 4, 7)),
    "wedge6": ((0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),
    "pyramid5": ((0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),
}
_IDEAL_HEIGHT = {"tri3": math.sqrt(.75), "quad4": 1., "tet4": math.sqrt(2/3),
                 "hex8": 1., "wedge6": math.sqrt(.75), "pyramid5": math.sqrt(.5)}
_METRICS = frozenset(("sj", "sicn", "det_over_h_dim", "aspect_ratio", "skew_deg", "warpage_deg",
                      "min_angle_deg", "max_angle_deg", "min_length_over_h", "max_length_over_h",
                      "min_altitude_over_h"))
_STATUS = ("ideal", "good", "warn", "fail")


@dataclass(frozen=True, slots=True)
class CriterionThreshold(Record):
    """A minimum is a lower limit. A maximum is an upper limit."""
    metric: str
    direction: str
    ideal: float
    good: float
    warn: float
    fail: float
    weight: float = 1.

    def __post_init__(self):
        if type(self.metric) is not str or self.metric not in _METRICS:
            raise ValueError("Expected a known dimensionless quality metric")
        if type(self.direction) is not str or self.direction not in ("min", "max"):
            raise ValueError("Expected min or max direction")
        levels = (self.ideal, self.good, self.warn, self.fail)
        if not all(map(finite, levels)) or not finite(self.weight) or self.weight <= 0:
            raise ValueError("Expected finite levels and positive finite weight")
        if self.direction == "min":
            levels = levels[::-1]
        if not all(0 < float(b)-float(a) < math.inf for a, b in zip(levels, levels[1:])):
            raise ValueError("Levels must progress strictly from ideal through good and warn to fail")


@dataclass(frozen=True, slots=True)
class QualityCriteria(Record):
    name: str
    thresholds: tuple[CriterionThreshold, ...]
    strict: bool = False
    _arrays = {"thresholds": CriterionThreshold.from_dict}

    def __post_init__(self):
        if type(self.name) is not str or not self.name.strip() or type(self.strict) is not bool:
            raise ValueError("Expected a nonempty profile name and boolean strict flag")
        if (type(self.thresholds) is not tuple or not self.thresholds
                or any(type(c) is not CriterionThreshold for c in self.thresholds)
                or len({c.metric for c in self.thresholds}) != len(self.thresholds)):
            raise ValueError("Expected a nonempty tuple with one threshold per active metric")


def criteria_preset(name: str) -> QualityCriteria:
    """Project screening policies. Solver stability and accuracy require a model."""
    if type(name) is not str or name not in ("general_linear", "radioss_explicit", "calculix_structural"):
        raise ValueError("Unknown criteria profile")
    structural = name == "calculix_structural"
    rules = [
        CriterionThreshold("sj", "min", .7, .45, .2, .1, 2.),
        CriterionThreshold("sicn", "min", 1., .8, .5 if structural else .35, .2 if structural else .1, 2.),
        CriterionThreshold("aspect_ratio", "max", 1., 2., 3., 5. if structural else 8.),
        CriterionThreshold("skew_deg", "max", 0., 15., 35., 60.),
        CriterionThreshold("warpage_deg", "max", 0., 5., 10., 20.),
        CriterionThreshold("min_angle_deg", "min", 60., 40., 25., 10.),
        CriterionThreshold("max_angle_deg", "max", 90., 110., 135., 160.),
    ]
    if name == "radioss_explicit":
        rules.extend((CriterionThreshold("min_length_over_h", "min", 1., .6, .3, .15, 2.),
                      CriterionThreshold("min_altitude_over_h", "min", .7, .4, .2, .1, 3.)))
    return QualityCriteria(name, tuple(rules))


def _norm(a):
    return np.linalg.norm(a, axis=-1)


def _dot(a, b):
    return np.sum(a*b, axis=-1)


def _angle(a, b, *, skew=False):
    dot, area = _dot(a, b), _norm(np.cross(a, b))
    # Complement of the acute angle between unoriented lines for skew.
    radians = np.arctan2(abs(dot), area) if skew else np.arctan2(area, dot)
    angle = np.degrees(radians)
    # Canonicalize only rounding noise near exact reference angles.
    nearest = 30*np.rint(angle/30)
    return np.where(abs(angle-nearest) <= 32*np.spacing(180.), nearest, angle)


def _face_extrema(points, faces):
    """Vectorize over all cells and all faces of each arity."""
    low = np.full(len(points), 180.)
    high, skew, warp = np.zeros((3, len(points)))
    for size in (3, 4):
        group = [f for f in faces if len(f) == size]
        if not group:
            continue
        p = points[:, group]
        forward = np.roll(p, -1, axis=2)-p
        back = np.roll(p, 1, axis=2)-p
        theta = _angle(forward, back)
        low = np.minimum(low, theta.min(axis=(1, 2)))
        high = np.maximum(high, theta.max(axis=(1, 2)))
        if size == 3:
            deviation = _angle(forward+back, forward-back, skew=True).max(axis=2)
        else:
            a, b, c, d = np.moveaxis(p, 2, 0)
            deviation = _angle((a-d)+(b-c), (a-b)+(d-c), skew=True)
            # Opposite corners span the two triangles of a diagonal split.
            normals = np.cross(forward, back)
            split = _angle(normals[:, :, :2], normals[:, :, 2:])
            warp = np.maximum(warp, split.max(axis=(1, 2)))
        skew = np.maximum(skew, deviation.max(axis=1))
    return low, high, skew, warp


def _altitude(p, faces, dim):
    """Distance to nonincident supporting lines or planes of both diagonal splits."""
    indices = range(p.shape[1])
    minimum = np.full(len(p), np.inf)
    for face in faces:
        if dim == 2:
            sides = [(i, j) for i, j in zip(face, face[1:]+face[:1])]
        else:
            sides = list(combinations(face, 3))
        for side in sides:
            a, b = side[:2]
            v = p[:, b]-p[:, a]
            other = [i for i in indices if i not in (face if dim == 3 else side)]
            delta = p[:, other]-p[:, a, None]
            if dim == 2:
                numer = _norm(np.cross(v[:, None], delta))
            else:
                v = np.cross(v, p[:, side[2]]-p[:, a])
                numer = abs(_dot(v[:, None], delta))
            denom = _norm(v)
            dist = np.divide(numer.min(axis=1), denom, out=np.zeros(len(p)), where=denom > 0)
            minimum = np.minimum(minimum, dist)
    return minimum


def quality_metrics(family, points, *, normal=None, h_ref=1.):
    """One array per metric. Supply oriented CAD normals for surface cells."""
    if not finite(h_ref) or h_ref <= 0:
        raise ValueError("Expected a positive finite reference length")
    if not isinstance(family, str) or family.lower() not in _FACES:
        raise ValueError("Unsupported linear family")
    family = family.lower()
    p = np.asarray(points, dtype=float)
    if p.ndim == 2:
        p = p[None]
    if p.ndim != 3:
        raise ValueError("Expected one element or a batch")
    p = (p-p[:, :1])/h_ref
    q = element_quality(family, p, normal=normal, report_singular=True)
    return metrics_from_quality(family, p, q, h_ref)


def metrics_from_quality(family, p, q, h_ref):
    """Complete an existing signed evaluation on a batch already scaled by h_ref."""
    faces = _FACES[family]
    dim = 2 if len(faces) == 1 else 3
    low, high, skew, warp = _face_extrema(p, faces)
    edge = sorted({tuple(sorted((i, j))) for f in faces for i, j in zip(f, f[1:]+f[:1])})
    i, j = np.asarray(edge).T
    lengths = _norm(p[:, i]-p[:, j])
    shortest, longest = lengths.min(axis=1), lengths.max(axis=1)
    height = _altitude(p, faces, dim)
    # Combine edge stretch with reference-corrected flattening, including slivers.
    denominator = np.minimum(shortest, height/_IDEAL_HEIGHT[family])
    ratio = np.divide(longest, denominator, out=np.full(len(p), 1/np.finfo(float).eps),
                      where=denominator > 0)
    aspect = np.where(ratio <= 1+16*np.finfo(float).eps, 1., ratio)
    result = {"sj": q.corner_sj.min(axis=1), "sicn": q.sicn,
              "determinant_lower": q.determinant_lower*float(h_ref)**dim,
              "det_over_h_dim": q.determinant_lower, "aspect_ratio": aspect,
              "skew_deg": skew, "warpage_deg": warp, "min_angle_deg": low, "max_angle_deg": high,
              "min_length_over_h": shortest, "max_length_over_h": longest,
              "min_altitude_over_h": height, "min_edge_length": shortest*h_ref}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite quality metric")
    return result


def summarize_criteria(metrics, element_ids, criteria, top_k=10):
    """Reduce aligned arrays, retaining global medians and deterministic worst IDs."""
    if type(top_k) is not int or top_k < 0:
        raise ValueError("Expected nonnegative integer top_k")
    if not isinstance(criteria, QualityCriteria):
        criteria = criteria_preset(criteria)
    n = len(metrics["sj"])
    if isinstance(element_ids, (tuple, list)) and any(isinstance(i, bool) for i in element_ids):
        raise ValueError("Boolean element ID")
    ids = np.arange(1, n+1) if element_ids is None else np.asarray(element_ids)
    if (ids.shape != (n,) or ids.dtype.kind not in "iu" or np.any(ids <= 0)
            or len(np.unique(ids)) != n):
        raise ValueError("Expected a unique positive integer ID per element")
    levels = np.zeros(n, dtype=int)
    score = np.zeros(n)
    failed = {key: np.zeros(n, dtype=bool) for key in metrics}
    weights = np.array([c.weight for c in criteria.thresholds], float)
    weights /= weights.max()
    for c, weight in zip(criteria.thresholds, weights/weights.sum()):
        sign = 1. if c.direction == "max" else -1.
        limits = sign*np.array([c.ideal, c.good, c.warn, c.fail], float)
        x = sign*metrics[c.metric]
        penalty = np.interp(x, limits, [0., .25, .75, 1.])
        beyond = x > limits[-1]
        with np.errstate(over="ignore"):
            penalty[beyond] += np.minimum(9., .25*(x[beyond]-limits[-1])/(limits[-1]-limits[-2]))
        score += weight*penalty
        severity = np.searchsorted(limits[1:], x, side="right")
        levels = np.maximum(levels, severity)
        failed[c.metric] = severity == 3
    invalid = metrics["det_over_h_dim"] <= 0
    failed["determinant_lower"] |= invalid
    failed["det_over_h_dim"] |= invalid
    levels[invalid] = 3
    score[invalid] = 10.
    worst = np.lexsort((ids, -score))[:top_k]
    counts = {name: int(np.count_nonzero(levels == i)) for i, name in enumerate(_STATUS)}
    return {"criteria_name": criteria.name, "element_count": n, "quality_index": float(score.mean()),
            "status_counts": counts, "off_count": counts["fail"],
            "failing_element_ids": np.sort(ids[levels == 3]).tolist(),
            "worst_elements": [{"element_id": int(ids[i]), "penalty": float(score[i]),
                                "status": _STATUS[levels[i]],
                                "failed_metrics": [key for key in metrics if failed[key][i]]}
                               for i in worst],
            "metrics": {key: {"min": float(v.min()), "median": float(np.median(v)),
                              "max": float(v.max()), "fail_count": int(failed[key].sum())}
                        for key, v in metrics.items()}}


def evaluate_quality_criteria(family, points, *, element_ids=None, normal=None, h_ref=1.,
                              criteria="general_linear", top_k=10):
    metrics = quality_metrics(family, points, normal=normal, h_ref=h_ref)
    return summarize_criteria(metrics, element_ids, criteria, top_k)
