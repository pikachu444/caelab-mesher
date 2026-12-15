"""Independent derivatives, admissibility, chart constraints and local operations."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher.reconstruction.linear_quality import element_quality
from caelab_mesher.reconstruction.mesh_complex import TetComplex, _FACES, _oriented_boundary
from caelab_mesher.reconstruction.quality_criteria import CriterionThreshold, QualityCriteria
from caelab_mesher.reconstruction.tet_optimizer import (
    fix_quality, optimize_complex, reconstruct_cavity, smooth_cavity, untangle_cavity,
    untangle_energy_and_grad, variational_energy_and_grad,
)
from test_mesh_complex import ring, state


def star(center):
    return np.vstack((np.zeros(3), np.eye(3), center)), np.c_[np.full(4, 4), _FACES]


@pytest.mark.parametrize("shear", [-.37, .18, .89])
@pytest.mark.parametrize("energy", [untangle_energy_and_grad, variational_energy_and_grad])
def test_exact_gradient_shared_vertices_and_nonuniform_metric(energy, shear):
    p, cells = star([.16, .29, .21])
    p = p @ [[1., shear, -.2], [0., 1.35, .41], [.13, -.05, .96]]
    if energy is untangle_energy_and_grad:
        p[-1] += [.53, .28, .25]
    options = dict(h_ref=np.array([.91, 1.14, 1.35, .84]), mu=.035, beta=13.,
                   sigma=.03, h_v=np.linspace(.72, 1.3, len(p)), reference_points=.91*p+.025)
    value, grad = energy(p, cells, **options)
    numerical = np.empty_like(p)
    for ij in np.ndindex(p.shape):
        step = np.zeros_like(p)
        step[ij] = 1e-6
        numerical[ij] = (energy(p+step, cells, **options)[0]-energy(p-step, cells, **options)[0])/2e-6
    assert np.linalg.norm(grad) > .01 and np.isfinite(value)
    np.testing.assert_allclose(grad, numerical, rtol=1e-5, atol=1e-6)


def test_equilateral_reference_barrier_and_stable_softplus():
    p = np.array([[0., 0., 0.], [1., 0., 0.], [.5, np.sqrt(.75), 0.],
                  [.5, np.sqrt(3)/6, np.sqrt(2/3)]])
    value, grad = variational_energy_and_grad(p, mu=.5, lam=0., gamma=.1)
    assert value == pytest.approx(-.1*np.log(.5))
    np.testing.assert_allclose(grad.sum(0), 0, atol=1e-14)
    with np.errstate(all="raise", under="ignore"):
        for height in (.1, 0., -20.):
            p[-1, -1] = height
            with pytest.raises(ValueError, match="barrier"):
                variational_energy_and_grad(p, mu=.2)
            loss, grad = untangle_energy_and_grad(p, beta=1e4)
            assert np.isfinite(loss) and np.isfinite(grad).all()


def test_untangle_then_smooth_positive_complete_star():
    p, t = star([.58, .57, .51])
    with pytest.raises(ValueError):
        TetComplex(p, t)
    mesh = TetComplex(p, t, allow_tangled=True)
    assert not smooth_cavity(mesh)
    assert untangle_cavity(mesh)
    q0 = element_quality("tet4", mesh.points[t])
    assert q0.determinant_lower.min() > 0
    assert smooth_cavity(mesh)
    q1 = element_quality("tet4", mesh.points[t])
    assert q1.sj.min() > q0.sj.min()+.1
    assert q1.sicn.min() > q0.sicn.min()+.2
    np.testing.assert_array_equal(mesh.points[:4], p[:4])
    assert mesh.revision == 2
    fixed = TetComplex(p, t, locked_vertices=[4], allow_tangled=True)
    assert not untangle_cavity(fixed) and fixed.revision == 0
    result = fix_quality(TetComplex(p, t, allow_tangled=True))
    assert result.untangled_cells == 1
    assert result.after_evaluation["metrics"]["determinant_lower"]["min"] > 0


class Patch:
    def project(self, xyz):
        return xyz[:2]

    def evaluate(self, u):
        return np.r_[u, .75+.3*(u @ u)]

    def jacobian(self, u):
        return np.vstack((np.eye(2), .6*u))

    def hessian(self, u):
        return np.stack((np.zeros((2, 2)), np.zeros((2, 2)), .6*np.eye(2)))

    def in_trim(self, u):
        return np.linalg.norm(u) < 2


class Curve:
    def project(self, xyz):
        return xyz[:1]

    def evaluate(self, u):
        return np.array([u[0], .36, .75+.2*u[0]**2])

    def jacobian(self, u):
        return np.array([[1.], [0.], [.4*u[0]]])

    def in_trim(self, u):
        return .05 < u[0] < 1.5


@pytest.mark.parametrize("chart,u", [(Patch(), [1.25, .81]), (Curve(), [1.25])])
def test_chart_pullback_and_fixed_identity(chart, u):
    p = np.vstack((np.zeros(3), np.eye(3)[:2], chart.evaluate(np.array(u))))
    mesh = TetComplex(p, [[0, 1, 2, 3]])
    assert not smooth_cavity(mesh)
    assert smooth_cavity(mesh, chart_constraints={3: chart})
    np.testing.assert_array_equal(mesh.points[:3], p[:3])
    y = mesh.points[3]
    np.testing.assert_allclose(y, chart.evaluate(chart.project(y)), atol=1e-12)
    assert element_quality("tet4", mesh.points).sj[0] > element_quality("tet4", p).sj[0]+.1


@pytest.mark.parametrize("failure", ["rank", "trim", "hessian"])
def test_ambiguous_chart_freezes(failure):
    chart = Patch()
    u = np.array([1.25, .81])
    p = np.vstack((np.zeros(3), np.eye(3)[:2], chart.evaluate(u)))
    mesh = TetComplex(p, [[0, 1, 2, 3]])
    if failure == "rank":
        chart.jacobian = lambda u: np.ones((3, 2))
    elif failure == "trim":
        chart.in_trim = lambda v: np.array_equal(v, u)
    else:
        chart.hessian = lambda v: np.tile(np.diag([1e30, -1e30]), (3, 1, 1))
    before = state(mesh)
    assert not smooth_cavity(mesh, chart_constraints={3: chart})
    assert state(mesh) == before


@pytest.mark.parametrize("operation", [fix_quality, reconstruct_cavity])
def test_local_engine_similarity_lock_and_exterior(operation):
    p, cells = star([.001, .3, .2])
    p, cells = np.vstack((p, p+3)), np.vstack((cells, cells+5))
    rotation = Rotation.from_rotvec([-.7, .31, .94]).as_matrix()
    shift = np.array([1300., -2700., 4100.])
    args = {"seed_elements": [0]} if operation is reconstruct_cavity else {"target_elements": [1, 2, 3]}
    for scale in (None, .01, 1., 100.):
        xyz = p if scale is None else scale*(p @ rotation+shift)
        mesh = TetComplex(xyz, cells)
        result = operation(mesh, **args, max_work=80, locked_entities=[(0, 1), 9])
        assert result.complex is mesh and result.smoothed_nodes == 1
        assert result.before_evaluation["off_count"] > result.after_evaluation["off_count"]
        assert 0 < result.work_units <= 80
        json.dumps(result.to_dict(), allow_nan=False)
        assert _oriented_boundary(mesh.tetrahedra) == _oriented_boundary(cells)
        np.testing.assert_array_equal(np.delete(mesh.points, 4, 0), np.delete(xyz, 4, 0))
        if scale is None:
            first = mesh
            counts = (mesh.revision, result.work_units, result.rollbacks)
        else:
            np.testing.assert_allclose((mesh.points/scale-shift) @ rotation.T, first.points,
                                       atol=1e-10, rtol=0)
            np.testing.assert_array_equal(mesh.tetrahedra, first.tetrahedra)
            assert (mesh.revision, result.work_units, result.rollbacks) == counts


def test_reconstruct_protected_shell_no_op_and_budget():
    mesh = TetComplex(*star([.001, .3, .2]))
    snapshot = state(mesh)
    for options in ({"rings": 0}, {"locked_entities": [4]}, {"max_work": 0}):
        result = reconstruct_cavity(mesh, [0], allow_insertion=False, **options)
        assert result.before_evaluation == result.after_evaluation
        assert state(mesh) == snapshot
    with pytest.raises(ValueError):
        reconstruct_cavity(mesh, [0], rings=-1)
    assert fix_quality(mesh, target_elements=[]).work_units == 0
    assert state(mesh) == snapshot


def test_cancel_after_work_is_atomic_and_exterior_material_is_untouched():
    p, t = ring(3, 4.)
    mesh = TetComplex(np.vstack((p, p+10)), np.vstack((t, t+5)), [7]*3+[8]*3)
    snapshot = state(mesh)
    polls = 0

    def cancel():
        nonlocal polls
        polls += 1
        return polls == 8

    with pytest.raises(InterruptedError):
        fix_quality(mesh, cancel=cancel)
    assert state(mesh) == snapshot
    result = reconstruct_cavity(mesh, [0], allow_insertion=False)
    assert result.flips_3_2 == 1
    assert result.after_evaluation["off_count"] < result.before_evaluation["off_count"]
    np.testing.assert_array_equal(np.sort(mesh.tetrahedra[mesh.region_ids == 8], axis=0), np.sort(t+5, axis=0))


def test_profile_controls_targets_and_bounded_insertion():
    p, t = ring(4, 2.)
    criteria = QualityCriteria("raised", (CriterionThreshold("sj", "min", .7, .6, .4, .3),))
    mesh = TetComplex(p, t)
    assert fix_quality(mesh, criteria=criteria, locked_entities=[(0, 1)]).flips_4_4 == 0
    result = fix_quality(mesh, criteria=criteria)
    assert result.flips_4_4 == 1
    assert result.after_evaluation["off_count"] == 0
    p, t = ring(4, 1.1)
    p[:2, :2] = p[2, :2]*.999
    mesh = TetComplex(p, t)
    result = fix_quality(mesh, allow_flips=False, allow_insertion=True, max_work=32)
    assert result.insertions == 1 and result.work_units <= 32
    assert _oriented_boundary(t) == _oriented_boundary(mesh.tetrahedra)
    assert optimize_complex(mesh, max_work=1).work_units <= 1


@pytest.mark.parametrize("degree", [3, 4, 5, 6, 7])
def test_symmetric_link_ties_keep_connectivity_across_similarities(degree):
    p, cells = ring(degree, 2.)
    criteria = QualityCriteria("shape", (CriterionThreshold("sj", "min", .7, .5, .4, .21),))
    rot = Rotation.from_rotvec([1.3, -.78, .43]).as_matrix()
    baseline = fix_quality((p, cells), criteria=criteria)
    assert baseline.flips_3_2+baseline.flips_4_4+baseline.ring_flips > 0
    for s in (.01, 1., 100.):
        xyz = s*(p @ rot+[3000., -5000., 7000.])
        current = fix_quality((xyz, cells), criteria=criteria)
        np.testing.assert_array_equal(current.complex.tetrahedra, baseline.complex.tetrahedra)
        assert current.work_units == baseline.work_units
        assert current.after_evaluation["off_count"] == baseline.after_evaluation["off_count"]


@pytest.mark.parametrize("energy", [untangle_energy_and_grad, variational_energy_and_grad])
def test_energy_and_pulled_gradient_transport(energy):
    p, cells = star([.22, .09, .31])
    if energy is untangle_energy_and_grad:
        p[-1, 0] = -.13
    ref = .95*p
    rotation = Rotation.from_rotvec([.41, -.32, 1.15]).as_matrix()
    value, gradient = energy(p, cells, h_ref=.91, reference_points=ref)
    for scale in (.01, 1., 100.):
        def transport(x):
            return scale*(x @ rotation+[3000., -5000., 7000.])
        moved, derivative = energy(transport(p), cells, h_ref=.91*scale, reference_points=transport(ref))
        assert moved == pytest.approx(value, abs=1e-10)
        np.testing.assert_allclose(scale*derivative @ rotation.T, gradient, rtol=1e-9, atol=1e-10)
