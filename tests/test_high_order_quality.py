"""Independent maps, solver coordinates and algebraic controls for Stage 5."""
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher.adapters import calculix_blocks as ccx
from caelab_mesher.adapters.tet10_geometry import native_tet10_nodes
from caelab_mesher.reconstruction.high_order_quality import element_quality, reference_nodes

TYPES = {"tri6": 9, "tet10": 11, "quad8": 16, "quad9": 10, "hex20": 17, "hex27": 12, "wedge15": 18}


@pytest.mark.parametrize("family", TYPES)
def test_positive_gauss_points_do_not_exclude_a_fold(family):
    p = reference_nodes(family)
    # On [0,1] use a fold near the right endpoint instead of -1.
    tensor = family.startswith(("hex", "quad"))
    p[:, 0] += (.6 if tensor else -.52)*p[:, 0]**2
    q = element_quality(family, p, h=1.)
    assert (q.gauss > 0).all() and (q.gauss_signs == 1).all()
    assert q.status[0] == "invalid" and not q.certified_positive[0]
    assert q.determinant_lower[0] == pytest.approx(-.2 if tensor else -.04)


@pytest.mark.parametrize("family", TYPES)
def test_adaptive_certificate_and_unresolved_budget(family):
    p = reference_nodes(family)
    tensor = family.startswith(("hex", "quad"))
    # Complex squaring shifted just outside the cell. det = x^2 + y^2.
    x = p[:, 0] - (0 if tensor else .5)
    y = p[:, 1] + (1.125 if tensor else .125)
    p[:, 0], p[:, 1] = (x*x-y*y)/2, x*y
    limited = element_quality(family, p, max_depth=0)
    assert limited.status[0] == "unresolved" and not limited.certified_positive[0]
    q = element_quality(family, p, h=1.)
    assert q.certified_positive[0] and q.subdivisions[0] > 0
    assert q.determinant_lower[0] == pytest.approx(1/64)
    # Put the critical point on the interior of an edge.
    p[:, 0], p[:, 1] = (x*x-(y-.125)**2)/2, x*(y-.125)
    assert element_quality(family, p).status[0] == "invalid"


@pytest.mark.parametrize("direction", [-1, 1])
def test_quadratic_field_cancellation(direction):
    p = reference_nodes("quad9")
    c = np.sqrt(.6)
    if direction < 0:
        c = np.nextafter(c, 0.)
    p[:, 0] = .5*p[:, 0]**2 + c*p[:, 0]
    left, right = p[:2, 0]
    assert (right-left)/2-np.sqrt(.6)*(right+left) == 0.
    with localcontext() as context:
        context.prec = 70
        a, b = map(Decimal.from_float, (float(left), float(right)))
        expected = (b-a)/2 - (Decimal(3)/5).sqrt()*(a+b)
    q = element_quality("quad9", p, h=1.)
    assert q.exact_gauss[0] and q.gauss_signs[0, 0] == direction
    assert q.gauss[0, 0] == pytest.approx(float(expected), abs=1e-31)
    p = reference_nodes("quad8")
    p[:, 0] **= 2
    q = element_quality("quad8", p)
    assert (q.gauss_signs[0, 3:6] == 0).all() and q.status[0] == "invalid"


def test_tet_rule_includes_both_fields():
    p = reference_nodes("tet10")
    p[:, 0] += .25*p[:, 0]**2
    q = element_quality("tet10", p, h=1., exact=True)
    assert q.gauss.shape == (1, 31)
    b = (5-np.sqrt(5))/20
    np.testing.assert_allclose(q.gauss[0, :4], 1+.5*np.array([b, 1-3*b, b, b]), rtol=1e-15)
    assert q.measure[0] == pytest.approx(1.125/6)
    assert q.distortion[0] == pytest.approx(q.gauss.min()/q.gauss.max())


@pytest.mark.parametrize("family", TYPES)
def test_curved_frame_and_scale(family):
    p = reference_nodes(family)
    surface = p.shape[1] == 2
    if surface:
        p = np.column_stack((p, np.zeros(len(p))))
    p += np.random.default_rng(103).normal(size=p.shape)*.01
    n = np.array([0., 0., 1.])
    q = element_quality(family, p, normal=n, exact=True)
    assert q.certified_positive[0] and q.edge_distortion[0] > 0
    r = Rotation.from_rotvec([.32, -.79, 1.21]).as_matrix()
    for scale in (.001, .01, 1., 100., 1000.):
        other = element_quality(family, scale*(p @ r.T + [14, -33, 5]), normal=r@n)
        assert other.certified_positive[0]
        for key in ("sj", "sicn", "gauss", "distortion", "edge_distortion", "determinant_lower",
                    "determinant_upper", "measure"):
            np.testing.assert_allclose(getattr(q, key), getattr(other, key), atol=1e-12, rtol=1e-12)


@pytest.mark.gmsh
def test_reference_nodes_and_gradients_against_sdk():
    from caelab_mesher.reconstruction.high_order_quality import _samples, _rule, _FACTORS

    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(readConfigFiles=False)
    try:
        for family, kind in TYPES.items():
            _, dim, _, count, ref, corners = gmsh.model.mesh.getElementProperties(kind)
            np.testing.assert_array_equal(reference_nodes(family), ref.reshape(count, dim))
            xyz = []
            for k, bary, den, _ in _rule(family):
                values = [(a+b*np.sqrt(k))/den for a, b in bary]
                point = []
                for d in _FACTORS[family]:
                    point.extend([2*values[1]-1] if d == 1 else values[1:d+1])
                    values = values[d+1:]
                xyz.extend(point+[0.]*(3-dim))
            _, grad, _ = gmsh.model.mesh.getBasisFunctions(kind, xyz, "GradLagrange")
            expected = grad.reshape(-1, count, 3)[:, :, :dim]
            np.testing.assert_allclose(_samples(family)[0][corners:].transpose(0, 2, 1), expected, atol=2e-15)
    finally:
        gmsh.finalize()


@pytest.mark.parametrize("family, corners, pairs", [
    ("tet10", 4, "12 23 31 14 24 34"),
    ("hex20", 8, "12 23 34 41 56 67 78 85 15 26 37 48"),
    ("wedge15", 6, "12 23 31 45 56 64 14 25 36"),
])
def test_solver_order_and_continuations(family, corners, pairs, monkeypatch):
    nodes = reference_nodes(family)
    expected = np.array([(nodes[int(i)-1]+nodes[int(j)-1])/2 for i, j in pairs.split()])
    order = ccx.CCX_ORDER[TYPES[family]]
    assert sorted(order) == list(range(len(nodes)))
    np.testing.assert_array_equal(nodes[list(order)][corners:], expected)
    if family == "tet10":
        assert order == native_tet10_nodes(list(range(10)))
    ids = [15, 2000000001]
    rows = np.array([np.arange(len(nodes))+23, np.arange(len(nodes))+2000000000])
    for fallback in (False, True):
        if fallback:
            monkeypatch.setattr(ccx, "_native_rows", lambda *args: None)
        lines = ccx.ccx_element_block(ids, rows, gmsh_type=TYPES[family]).splitlines()
        assert all(len(line) <= 132 and len(line.rstrip(",").split(",")) <= 16 for line in lines)
        assert lines[0].endswith(",") == (family == "hex20")
        output = "\n".join(lines).replace(",\n", ",").splitlines()
        assert [list(map(int, line.split(","))) for line in output] == [
            [tag, *row[list(order)]] for tag, row in zip(ids, rows)]


@pytest.mark.parametrize("family", ["hex20", "hex27"])
def test_packed_bernstein_products_equal_explicit_convolution(family):
    from caelab_mesher.reconstruction.high_order_quality import _coefficients, _integers, _product_table

    rng = np.random.default_rng(412)
    points = rng.normal(size=(6, len(reference_nodes(family)), 3))
    points[1] = 0.
    points[2] *= 2.**-50
    points[3] *= 2.**50
    actual, denominator = _coefficients(family, points, None)
    _, _, matrices, indices, factors, offsets, common = _product_table(family)
    p, unit = _integers(points)
    jac = [(matrix @ p)[:, ids].transpose(2, 0, 1) for matrix, ids in zip(matrices, indices)]
    (a, b, c), (d, e, f), (g, h, i) = jac
    det = a*(e*i-f*h) + b*(f*g-d*i) + c*(d*h-e*g)
    assert denominator == common*unit**3
    np.testing.assert_array_equal(actual, np.add.reduceat(det*factors, offsets, axis=1))
