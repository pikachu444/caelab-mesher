"""Exact quadratic Jacobian certificates on products of simplices.

Reference numbering is zero based, in Gmsh order. The triangle is O,X,Y
and the tetrahedron O,X,Y,Z (unit coordinate vectors). The square starts
at (-1,-1), then (1,-1),(1,1),(-1,1). Bricks and prisms repeat the square
and triangle respectively at z=-1 then +1. Midsides follow EDGES in order.
Quad9 ends at the origin. Hex27 ends with the six face centres (-z,-y,-x,
+x,+y,+z) and the origin. Surface signs use a fixed oriented normal per
cell. This proves rank and orientation in that frame, not CAD injectivity.

A Bernstein net uses one barycentric multi-index per factor, concatenated.
The quadratic map has degree two in each factor. Differentiation lowers
one degree. The determinant thus has degree 2/3 on triangles/tetrahedra,
(3,3)/(5,5,5) on squares/bricks and (4,5) on prisms. All decisions on the
net use integers with common denominators, including after subdivision.
"""
from dataclasses import dataclass, fields
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import comb, factorial, lcm, prod, sqrt

import numpy as np

from .linear_quality import _FRAMES, _IDEAL

_TRI = ((0, 1), (1, 2), (2, 0))
_QUAD = ((0, 1), (1, 2), (2, 3), (3, 0))
_HEX = ((0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7))
EDGES = {"line3": ((0, 1),), "tri6": _TRI, "tet10": _TRI + ((0, 3), (2, 3), (1, 3)),
         "quad8": _QUAD, "quad9": _QUAD, "hex20": _HEX, "hex27": _HEX,
         "wedge15": ((0, 1), (0, 2), (0, 3), (1, 2), (1, 4), (2, 5),
                     (3, 4), (3, 5), (4, 5))}
_FACTORS = {"tri6": (2,), "tet10": (3,), "quad8": (1, 1), "quad9": (1, 1),
            "hex20": (1, 1, 1), "hex27": (1, 1, 1), "wedge15": (2, 1)}
_LINEAR = {"tri6": "tri3", "tet10": "tet4", "quad8": "quad4", "quad9": "quad4",
           "hex20": "hex8", "hex27": "hex8", "wedge15": "wedge6"}
RULE = "p2-bernstein-gl3-v1"


def reference_nodes(family):
    """Return all interpolation nodes in the reference coordinates above."""
    family = family.lower()
    if family not in _FACTORS:
        raise ValueError("Unsupported quadratic family")
    n = len(_FRAMES[_LINEAR[family]])
    if family.startswith(("tri", "tet")):
        vertices = np.vstack([np.zeros(n-1), np.eye(n-1)])
    else:
        base = [(0, 0), (1, 0), (0, 1)] if n == 6 else [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        vertices = np.array(base if n == 4 else [(*p, z) for z in (-1, 1) for p in base])
    mid = vertices[np.array(EDGES[family])].mean(axis=1)
    nodes = np.vstack((vertices, mid))
    if family == "hex27":
        nodes = np.vstack((nodes, -np.eye(3)[::-1], np.eye(3), np.zeros(3)))
    if family == "quad9":
        nodes = np.vstack((nodes, np.zeros(2)))
    return nodes


def _indices(factors, degrees):
    def simplex(d, n):
        if d == 0:
            yield (n,)
        else:
            for i in range(n+1):
                for tail in simplex(d-1, n-i):
                    yield (i, *tail)
    return [sum(parts, ()) for parts in product(*(simplex(d, n) for d, n in zip(factors, degrees)))]


def _weight(index, degrees):
    return prod(map(factorial, degrees)) // prod(map(factorial, index))


def _lift(index, i):
    return index[:i] + (index[i]+1,) + index[i+1:]


def _map_net(family, factors):
    """Lagrange to Bernstein, first completing the missing serendipity nodes."""
    nodes = reference_nodes(family)
    grid = _indices(factors, (2,)*len(factors))
    net = {}
    for a in grid:
        point, start = [], 0
        for d in factors:
            point.extend([a[start+1]-1] if d == 1 else [v/2 for v in a[start+1:start+1+d]])
            start += d+1
        row = (nodes == point).all(axis=1).astype(object)
        if not any(row):
            # At a missing square centre: half the four edge values minus
            # a quarter of the corners. At a brick centre: (edges-corners)/4.
            corners = len(_FRAMES[_LINEAR[family]])
            selected = ((np.array(point) == 0) | (nodes == point)).all(axis=1)
            if family == "wedge15":
                selected = (nodes[:, :2] @ np.array([1, 1]) == 1 if min(point[:2]) > 0
                            else nodes[:, point[:2].index(0)] == 0)
            edge_weight = 1 if corners == 8 and selected.all() else 2
            for i in np.flatnonzero(selected):
                row[i] = Fraction(-1 if i < corners else edge_weight, 4)
        net[a] = row
    start = 0
    for d in factors:
        for a in grid:
            pair = [i for i in range(start, start+d+1) if a[i] == 1]
            if pair:
                i, j = pair
                b = tuple(0 if k in pair else v for k, v in enumerate(a))
                ends = net[_lift(_lift(b, i), i)] + net[_lift(_lift(b, j), j)]
                net[a] = 2*net[a] - Fraction(1, 2)*ends
        start += d+1
    return net


@lru_cache(None)
def _basis(family):
    factors = _FACTORS[family]
    net = _map_net(family, factors)
    derivatives = []
    start = 0
    for k, d in enumerate(factors):
        degrees = tuple(1 if i == k else 2 for i in range(len(factors)))
        for axis in range(start+1, start+d+1):
            # The interval [-1,1] has length two, the simplex axes length one.
            rows = {a: (1 if d == 1 else 2)*(net[_lift(a, axis)]-net[_lift(a, start)])
                    for a in _indices(factors, degrees)}
            derivatives.append((degrees, rows))
        start += d+1
    return derivatives


@lru_cache(None)
def _product_table(family):
    """B_a B_b = multinomial(a) multinomial(b) B_(a+b) / multinomial(a+b)."""
    basis = _basis(family)
    degrees = tuple(map(sum, zip(*(g for g, _ in basis))))
    grid = _indices(_FACTORS[family], degrees)
    lookup = {a: i for i, a in enumerate(grid)}
    weights = [_weight(a, degrees) for a in grid]
    common = lcm(*weights)
    terms = []
    for indices in product(*(rows for _, rows in basis)):
        slot = lookup[tuple(map(sum, zip(*indices)))]
        scale = prod(_weight(a, g) for a, (g, _) in zip(indices, basis))
        terms.append((slot, scale*(common//weights[slot]), *indices))
    terms.sort()
    offsets = np.cumsum([0] + np.bincount([t[0] for t in terms]).tolist())[:-1]
    matrices, slots = [], []
    for j, (_, rows) in enumerate(basis):
        index = {a: i for i, a in enumerate(rows)}
        slots.append(np.array([index[t[j+2]] for t in terms]))
        denominator = lcm(*(Fraction(v).denominator for row in rows.values() for v in row))
        matrices.append(np.array([[int(v*denominator) for v in row] for row in rows.values()], object))
        common *= denominator
    return grid, degrees, matrices, slots, np.array([t[1] for t in terms], object), offsets, common


def _integers(values):
    # Every binary64 denominator is a power of two.
    ratios = [float(v).as_integer_ratio() for v in values.flat]
    denominator = max(d for _, d in ratios)
    return np.array([v*(denominator//d) for v, d in ratios], object).reshape(values.shape), denominator


@lru_cache(None)
def _brick_layout(family):
    """Kronecker substitution for the three Bernstein polynomial products."""
    runs = []
    for degrees, rows in _basis(family):
        # _indices enumerates the first barycentric exponent of each interval
        # in increasing order. A product exponent is at most five per factor.
        runs.append([(36*a[0]+6*a[2]+a[4], _weight(a, degrees)) for a in rows])
    grid, degrees, *_ = _product_table(family)
    factors = [_weight(a, degrees) for a in grid]
    common = lcm(*factors)
    return runs, np.array([common//v for v in factors], object)


def _brick_coefficients(family, derivatives):
    """Convolve integer nets without materializing 5,832 triples per cell.

    Each determinant coefficient is a signed sum of at most 6*18**3
    products. Reserve 17 bits above three weighted entry widths, including
    a sign bit. Adding a half-radix bias to every slot then gives unsigned
    digits with no carry, even for inverted or singular elements.
    """
    layout, factors = _brick_layout(family)
    result = []
    for cell in zip(*derivatives):
        bound = max(abs(v) for row in cell for v in row.flat)*4  # degree (1,2,2) or a permutation
        width = (3*bound.bit_length()+17+7)//8
        shift = 8*width
        vectors = []
        for matrix, terms in zip(cell, layout):
            vectors.append([sum((v*w) << (s*shift) for v, (s, w) in zip(column, terms))
                            for column in matrix.T])
        (a, b, c), (d, e, f), (g, h, i) = vectors
        det = a*(e*i-f*h) + b*(f*g-d*i) + c*(d*h-e*g)
        bias = 1 << (shift-1)
        packed = det+int.from_bytes((b"\0"*(width-1)+b"\x80")*216, "little")
        raw = packed.to_bytes(216*width, "little")
        result.append([int.from_bytes(raw[j:j+width], "little")-bias for j in range(0, len(raw), width)])
    return np.array(result, object)*factors


def _coefficients(family, points, normal):
    _, _, matrices, slots, weights, offsets, common = _product_table(family)
    p, scale = _integers(points)
    common *= scale**len(matrices)
    if family in ("hex20", "hex27"):
        return _brick_coefficients(family, [m @ p for m in matrices]), common
    derivatives = [(m @ p)[:, ids] for m, ids in zip(matrices, slots)]
    if normal is not None:
        n, scale = _integers(normal)
        common *= scale
        derivatives.append(n[:, None])
    (a, b, c), (d, e, f), (g, h, i) = [x.transpose(2, 0, 1) for x in derivatives]
    det = a*(e*i-f*h) + b*(f*g-d*i) + c*(d*h-e*g)
    return np.add.reduceat(det*weights, offsets, axis=1), common


@lru_cache(None)
def _extrema_table(family):
    _, _, matrices, slots, weights, offsets, _ = _product_table(family)
    flat = np.ravel_multi_index(slots, tuple(map(len, matrices)))
    counts = np.diff(np.r_[offsets, len(weights)])
    row_sum = max(abs(m).sum(axis=1).max() for m in matrices)
    bits = 62 - (row_sum-1).bit_length()
    # The multinomial product weights in each slot sum to the same integer.
    sums = np.add.reduceat(weights, offsets)
    if not np.all(sums == sums[0]) or sums[0] >= 2**53:
        raise ValueError("Invalid Bernstein product weights")
    guard = 64*np.finfo(float).eps*(counts.max()+32)*sums[0]
    return [m.astype(np.int64) for m in matrices], bits, flat, counts, weights.astype(float), guard


def _integer_derivatives(points, matrices, fixed, bits, common):
    """Use an exact power-of-two grid per Cartesian component when it fits.

    Each coordinate is below 2**bits on its grid. The matrix row 1-norm
    bounds every integer partial sum by 2**62. Check representability
    before using these products, retaining arbitrary precision otherwise.
    """
    shifts = bits-np.frexp(abs(points).max(axis=1))[1]
    if (shifts < 0).any():
        return None
    scaled = np.ldexp(points, shifts[:, None])
    p = scaled.astype(np.int64)
    fits = (scaled == p).all(axis=(1, 2))
    deriv = [(m @ p).astype(object) for m in fixed]
    denominator = [common << int(total) for total in shifts.sum(axis=1)]
    if not fits.all():
        other, scale = _integers(points[~fits])
        for i in np.flatnonzero(~fits):
            denominator[i] = common*scale**3
        for dst, m in zip(deriv, matrices):
            values = m @ other
            # Leave ample binary64 exponent range for the filter below.
            if abs(values).max() > 2**300:
                return None
            dst[~fits] = values
    return deriv, denominator


def _positive_hull(family, points):
    """Filter candidate extrema, then evaluate them with exact integers.

    Subtract the same determinant from every coefficient. For control
    vectors a,b,c and reference vectors A,B,C the difference is the sum
    of det(a-A,b,c), det(A,b-B,c) and det(A,B,c-C). Form differences
    *before* conversion, so the filter also separates almost affine nets.

    Each expanded difference has 18 terms bounded by M**2 D, with M the
    maximum entry and D the maximum difference. Each term sees at most
    32 + slot size roundings including input conversion and reduction.
    All nonzero intermediates have magnitude >= 1 (integer data). The
    guard uses 64 eps per rounding times the sum of positive weights,
    covering both extrema comparisons, including rounding of M, D and
    the threshold. Floats never establish coefficient signs or bounds.
    """
    _, _, matrices, slots, weights, offsets, common = _product_table(family)
    fixed, bits, flat, counts, wf, guard = _extrema_table(family)
    data = _integer_derivatives(points, matrices, fixed, bits, common)
    if data is None:
        return None
    deriv, denominator = data
    a, b, c = [d.astype(float) for d in deriv]
    da, db, dc = [(d-d[:, :1]).astype(float) for d in deriv]
    magnitude = np.maximum.reduce([abs(x).max(axis=(1, 2)) for x in (a, b, c)])
    delta = np.maximum.reduce([abs(x).max(axis=(1, 2)) for x in (da, db, dc)])
    radius = guard*magnitude**2*delta
    cross = np.cross(da[:, :, None], b[:, None]) + np.cross(a[:, :1], db)[:, None]
    det = cross.reshape(len(points), -1, 3) @ c.transpose(0, 2, 1)
    det += (np.cross(a[:, :1], b[:, :1])*dc).sum(axis=2)[:, None]
    terms = np.take(det.reshape(len(points), -1), flat, axis=1)
    estimate = np.add.reduceat(terms*wf, offsets, axis=1)
    candidate = ((estimate <= (estimate.min(axis=1)+radius)[:, None]) |
                 (estimate >= (estimate.max(axis=1)-radius)[:, None]))
    # Constant integer derivative nets have identical coefficients.
    candidate[delta == 0, 1:] = False
    row, index = np.nonzero(candidate)
    size = counts[index]
    end = size.cumsum()
    if end[-1] > 2048*len(points):
        return None  # Many ties. Use the packed full convolution.
    start = end-size
    term = np.repeat(offsets[index]-start, size) + np.arange(end[-1])
    cell = np.repeat(row, size)
    (a, b, c), (d, e, f), (g, h, i) = [v[cell, j[term]].T for v, j in zip(deriv, slots)]
    det = a*(e*i-f*h) + b*(f*g-d*i) + c*(d*h-e*g)
    values = np.add.reduceat(det*weights[term], start)
    if values.min() <= 0:
        return None
    first = np.r_[0, np.flatnonzero(np.diff(row))+1]
    return tuple(np.array([v/q for v, q in zip(op.reduceat(values, first), denominator)])
                 for op in (np.minimum, np.maximum))


@lru_cache(None)
def _split_table(grid, i, j):
    # Replace vertex i by (i+j)/2. Each occurrence in the blossom
    # contributes one independent binary choice (edge de Casteljau).
    lookup = {a: k for k, a in enumerate(grid)}
    m = max(a[i] for a in grid)
    rows = []
    for a in grid:
        terms = []
        for r in range(a[i]+1):
            b = list(a)
            b[i] -= r
            b[j] += r
            terms.append((lookup[tuple(b)], comb(a[i], r) << (m-a[i])))
        rows.append(terms)
    return rows, 1 << m


def _bound(family, coeff, max_depth):
    grid = tuple(_product_table(family)[0])
    corners = [i for i, a in enumerate(grid) if sum(v > 0 for v in a) == len(_FACTORS[family])]
    pairs, start = [], 0
    for d in _FACTORS[family]:
        pairs.extend(combinations(range(start, start+d+1), 2))
        start += d+1
    work = 0

    def visit(values, vertices, depth):
        nonlocal work
        low, high = min(values), max(values)
        if low > 0:
            return "positive", low, high
        if any(values[i] <= 0 for i in corners):
            return "invalid", low, high
        if depth == max_depth or work >= 2048:
            return "unresolved", low, high
        work += 1
        i, j = max(pairs, key=lambda pair: np.sum((vertices[pair[0]]-vertices[pair[1]])**2))
        results = []
        for a, b in ((i, j), (j, i)):
            table, scale = _split_table(grid, a, b)
            sub = [sum(values[k]*w for k, w in row) for row in table]
            child = vertices.copy()
            child[a] = (vertices[i]+vertices[j])/2
            status, lower, upper = visit(sub, child, depth+1)
            if status == "invalid":
                return status, low, high
            results.append((status, Fraction(lower, scale), Fraction(upper, scale)))
        status = "unresolved" if any(r[0] == "unresolved" for r in results) else "positive"
        return status, min(r[1] for r in results), max(r[2] for r in results)

    status, low, high = visit(coeff, np.eye(start), 0)
    return status, low, high, work


def _mul(x, y, k):
    a, b = x
    c, d = y
    return a*c + k*b*d, a*d + b*c


def _surd_sign(a, b, k):
    if not b or (a and (a > 0) == (b > 0)):
        return (a > 0) - (a < 0)
    if not a:
        return (b > 0) - (b < 0)
    diff = a*a-k*b*b
    return ((diff > 0) - (diff < 0)) * (1 if a > 0 else -1)


def _rule(family):
    """Yield k, integer barycentric pairs (a,b), denominator and integration weight."""
    if family == "tet10":
        for i in range(4):
            yield 5, [(5, 3 if i == j else -1) for j in range(4)], 20, 0.
    factors = _FACTORS[family]
    for choice in product((-1, 0, 1), repeat=sum(factors)):
        # u = (5 + choice*sqrt(15))/10. Collapse d intervals to a
        # simplex by successively allocating fractions of the remainder.
        bary, at, weight = [], 0, 1.
        denominator = 10**max(factors)
        for d in factors:
            remaining = (1, 0)
            values = []
            for i in range(d):
                t = choice[at]
                at += 1
                weight *= (5 if t else 8)/18 * (2 if d == 1 else 1)
                weight *= ((5-t*sqrt(15))/10)**(d-i-1)
                a, b = _mul(remaining, (5, t), 15)
                scale = denominator//10**(i+1)
                values.append((a*scale, b*scale))
                remaining = _mul(remaining, (5, -t), 15)
            bary.append(tuple(v*(denominator//10**d) for v in remaining))
            bary.extend(values)
        yield 15, bary, denominator, weight


@lru_cache(None)
def _exact_weights(family):
    grid, degrees = _product_table(family)[:2]
    for_point = []
    for k, bary, denominator, _ in _rule(family):
        weights = []
        for index in grid:
            value = (_weight(index, degrees), 0)
            for power, pair in zip(index, bary):
                for _ in range(power):
                    value = _mul(value, pair, k)
            weights.append(value)
        for_point.append((k, np.array(weights, object), denominator**sum(degrees)))
    return for_point


def _exact_gauss(family, coefficients, denominator):
    for k, weights, scale in _exact_weights(family):
        a, b = coefficients @ weights
        sign = _surd_sign(a, b, k)
        divisor = denominator*scale
        # Rationalize cancellation before rounding the value for diagnostics.
        if a*b < 0:
            size = max(abs(a), abs(b))
            value = ((a*a-k*b*b)/(divisor*size)) / (a/size - sqrt(k)*(b/size))
        else:
            value = a/divisor + sqrt(k)*(b/divisor)
        yield sign, value


@lru_cache(None)
def _samples(family):
    basis = _basis(family)
    ref = reference_nodes(family)
    frames = np.array(_FRAMES[_LINEAR[family]])
    corners = ref[:len(frames)]
    coords = []
    for p in corners:
        values, start = [], 0
        for d in _FACTORS[family]:
            part = p[start:start+d]
            if d == 1:
                part = (part+1)/2
            values.extend((1-sum(part), *part))
            start += d
        coords.append(values)
    weights = []
    for k, bary, den, w in _rule(family):
        coords.append([(a+b*sqrt(k))/den for a, b in bary])
        weights.append(w)
    deriv = []
    for degree, rows in basis:
        shape = np.prod(np.array(coords)[:, None] ** np.array(list(rows)), axis=-1)
        shape *= [_weight(index, degree) for index in rows]
        deriv.append(shape @ np.array(list(rows.values()), float))
    rays = corners[frames[:, 1:]]-corners[:, None]
    ideal = np.asarray(_IDEAL[_LINEAR[family]])
    correction = np.linalg.solve(ideal[frames[0, 1:]]-ideal[0], rays[0])
    return np.stack(deriv, axis=1), rays, correction, weights


def tet10_sample_gradients():
    """Derivative rows for the optimizer, using incident rays at each corner."""
    deriv, rays, _, _ = _samples("tet10")
    result = deriv.copy()
    result[:4] = rays @ deriv[:4]
    return result


def surface_gauss_geometry(family, points):
    """Evaluate the same interior rule used by the determinant certificate."""
    if family == "tri6":
        return tri6_gauss_geometry(points)
    if family != "quad8":
        raise ValueError("Expected Tri6 or Quad8")
    # On [-1,1]^2 each corner contributes (1+a*u)(1+b*v)(a*u+b*v-1)/4.
    uv = np.array([[(a+b*sqrt(k))/den for a, b in coordinates]
                   for k, coordinates, den, _ in _rule(family)])[:, 1::2]*2-1
    u, v = uv.T
    a, b = reference_nodes(family)[:4].T
    au, bv = np.outer(u, a), np.outer(v, b)
    corner = (1+au)*(1+bv)*(au+bv-1)/4
    edge = np.column_stack(((1-u*u)*(1-v), (1+u)*(1-v*v),
                            (1-u*u)*(1+v), (1-u)*(1-v*v)))/2
    local = points-points[:, :1]
    grad = _samples(family)[0][4:] @ local[:, None]
    return points[:, :1] + np.hstack((corner, edge)) @ local, np.cross(grad[:, :, 0], grad[:, :, 1])


def tri6_gauss_geometry(points):
    """Physical points and FE area vectors at the nine interior chart samples."""
    bary = np.array([[(a+b*sqrt(k))/den for a, b in coordinates]
                     for k, coordinates, den, _ in _rule("tri6")])
    i, j = np.array(_TRI).T
    shape = np.column_stack((bary*(2*bary-1), 4*bary[:, i]*bary[:, j]))
    local = points-points[:, :1]
    grad = _samples("tri6")[0][3:] @ local[:, None]
    return points[:, :1] + shape @ local, np.cross(grad[:, :, 0], grad[:, :, 1])


@dataclass(frozen=True)
class CurvedQuality:
    """One entry per cell. Determinants and measures are divided by h**dimension."""
    status: np.ndarray
    determinant_lower: np.ndarray
    determinant_upper: np.ndarray
    gauss: np.ndarray
    gauss_signs: np.ndarray
    exact_gauss: np.ndarray
    subdivisions: np.ndarray
    corner_sj: np.ndarray
    gauss_sj: np.ndarray
    sicn_samples: np.ndarray
    sj: np.ndarray
    sicn: np.ndarray
    distortion: np.ndarray
    edge_distortion: np.ndarray
    measure: np.ndarray

    @property
    def certified_positive(self):
        return self.status == "positive"


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def _evaluate(family, points, normal, h, exact, max_depth):
    deriv, rays, correction, weights = _samples(family)
    dim, corners = deriv.shape[1], len(rays)
    p = (points-points[:, :1])/h[:, None, None]
    j = deriv @ p[:, None]
    area = np.cross(j[:, :, 0], j[:, :, 1])
    if dim == 2:
        norm = np.linalg.norm(normal, axis=1)
        n = (normal/norm[:, None])[:, None]
        det = (area*n).sum(axis=2)
        measure = np.linalg.norm(area[:, corners:], axis=2) @ weights
    else:
        norm = np.ones(len(p))
        det = (area*j[:, :, 2]).sum(axis=2)
    status = np.full(len(p), "positive", dtype="U10")
    subdivisions = np.zeros(len(p), int)
    gauss = det[:, corners:]
    signs = np.ones(gauss.shape, dtype=int)
    # A strictly positive exact hull proves all point signs at once.
    # Otherwise evaluate the full algebraic rule, also on explicit request
    # or when floating evaluation is close to cancellation.
    borderline = np.min(gauss, axis=1) <= 1e-10*np.max(abs(p), axis=(1, 2))**dim
    scale = h**dim*norm
    hull = _positive_hull(family, points) if dim == 3 and not exact and not borderline.any() else None
    if hull is None:
        coeff, denominator = _coefficients(family, points, normal)
        low, high = coeff.min(axis=1), coeff.max(axis=1)
        escalate = (low <= 0) | borderline | exact
        for i in np.flatnonzero(escalate):
            if low[i] <= 0:
                status[i], low[i], high[i], subdivisions[i] = _bound(family, coeff[i], max_depth)
            for k, (sign, value) in enumerate(_exact_gauss(family, coeff[i], denominator)):
                signs[i, k] = sign
                gauss[i, k] = value/scale[i]
                if sign <= 0:
                    status[i] = "invalid"
        lower = np.array([v/denominator for v in low], float)/scale
        upper = np.array([v/denominator for v in high], float)/scale
    else:
        escalate = np.zeros(len(p), bool)
        lower, upper = (v/scale for v in hull)
    if dim == 3:
        measure = gauss @ weights
    a = correction @ j
    if dim == 2:
        a -= (a*n[:, :, None]).sum(axis=-1, keepdims=True)*n[:, :, None]
        divisor = (a*a).sum(axis=(-1,-2))
    else:
        # The corner and quadrature batches are large. Write each
        # cofactor directly without two rolled copies of all Jacobians.
        cof = np.empty_like(a)
        for i in range(3):
            x, y = a[:, :, (i+1) % 3], a[:, :, (i+2) % 3]
            for col in range(3):
                k, l = (col+1) % 3, (col+2) % 3
                cof[:, :, i, col] = x[:, :, k]*y[:, :, l]-x[:, :, l]*y[:, :, k]
        divisor = np.linalg.norm(a, axis=(-1,-2))*np.linalg.norm(cof, axis=(-1,-2))
    sicn = _ratio(dim*np.linalg.det(correction)*det, divisor)
    j[:, :corners] = rays @ j[:, :corners]
    lengths = np.linalg.norm(j, axis=-1).prod(axis=-1)
    numerator = det.copy()
    numerator[:, :corners] *= np.linalg.det(rays)
    sj = _ratio(numerator, lengths)
    edges = np.array(EDGES[family])
    endpoints = p[:, edges]
    mids = p[:, corners:corners+len(edges)]
    offset = np.linalg.norm(mids-endpoints.mean(axis=2), axis=-1)
    chord = np.linalg.norm(endpoints[:, :, 0]-endpoints[:, :, 1], axis=-1)
    distortion = _ratio(gauss.min(axis=1), gauss.max(axis=1))
    result = CurvedQuality(status, lower, upper, gauss, signs, escalate, subdivisions,
                           sj[:, :corners], sj[:, corners:], sicn, sj.min(axis=1), sicn.min(axis=1),
                           distortion, _ratio(offset, chord).max(axis=1), measure)
    if any(not np.isfinite(x).all() for x in vars(result).values() if x.dtype.kind == "f"):
        raise ValueError("Nonfinite quadratic metrics")
    return result


def element_quality(family, points, *, normal=None, h=None, exact=False, max_depth=16):
    """Certify one or many cells from their actual binary64 coordinates.

    h defaults to the RMS corner-edge length. For embedded surfaces supply
    an oriented 3-vector per element. For xy coordinates the positive
    orientation is counterclockwise. exact=True forces field evaluation
    even when the entire Bernstein hull is already strictly positive.
    """
    family = family.lower()
    ref = reference_nodes(family)
    p = np.asarray(points, float)
    if p.ndim == 2:
        p = p[None]
    if ref.shape[1] == 2 and p.ndim == 3 and p.shape[2] == 2:
        p = np.pad(p, ((0, 0), (0, 0), (0, 1)))
        if normal is None:
            normal = [0., 0., 1.]
    if p.ndim != 3 or p.shape[1:] != (len(ref), 3) or not len(p) or not np.isfinite(p).all():
        raise ValueError("Expected finite quadratic coordinates in Gmsh order")
    if type(max_depth) is not int or not 0 <= max_depth <= 64 or type(exact) is not bool:
        raise ValueError("Invalid quadratic certification options")
    if ref.shape[1] == 2:
        normal = np.broadcast_to(np.asarray(normal, float), (len(p), 3))
        if not np.isfinite(normal).all() or np.any(np.linalg.norm(normal, axis=1) == 0):
            raise ValueError("Expected a finite nonzero oriented surface normal")
    else:
        normal = None
    if h is None:
        i, j = np.array(EDGES[family]).T
        h = np.sqrt(((p[:, i]-p[:, j])**2).sum(axis=2).mean(axis=1))
    h = np.broadcast_to(np.asarray(h, float), (len(p),))
    if not np.isfinite(h).all() or np.any(h <= 0):
        raise ValueError("Invalid local scale")
    # Bound product-table temporaries for tensor nets and the 31-point
    # derivative/quality arrays for tetrahedra.
    batch = 1024 if family == "tri6" else 256 if family == "tet10" else 64
    chunks = []
    for start in range(0, len(p), batch):
        s = slice(start, start+batch)
        chunks.append(_evaluate(family, p[s], None if normal is None else normal[s], h[s], exact, max_depth))
    if len(chunks) == 1:
        return chunks[0]
    return CurvedQuality(*(np.concatenate([getattr(q, f.name) for q in chunks]) for f in fields(CurvedQuality)))
