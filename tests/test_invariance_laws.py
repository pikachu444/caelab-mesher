"""Transport and fresh CAD regeneration are distinct tests with fixed baselines."""
from itertools import product
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher.pipeline import MeshRequest, Sizing, mesh
from caelab_mesher.reconstruction.dimensionless_core import (
    graded_sizes, normalization, sizing_envelope, transport,
)
from caelab_mesher.reconstruction.linear_quality import CornerLimit, corner_attainment, element_quality, pyramid_distortion

SCALES = (.01, 1., 100.)
ROTATIONS = [np.eye(3), Rotation.from_rotvec([0, 0, np.pi/2]).as_matrix(),
             Rotation.from_rotvec(.713*np.array([1, 2, 3])/np.sqrt(14)).as_matrix(),
             *Rotation.random(3, random_state=1847).as_matrix()]
SHIFTS = [(0., 0., 0.), (3., -5., 7.), (3000., -5000., 7000.)]
TRI = [(0, 0, 0), (1, 0, 0), (.5, np.sqrt(.75), 0)]
SQUARE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
IDEAL = {
    "Tri3": TRI, "Quad4": SQUARE, "Tet4": TRI + [(.5, np.sqrt(3)/6, np.sqrt(2/3))],
    "Wedge6": TRI + [(x, y, 1) for x, y, _ in TRI],
    "Hex8": SQUARE + [(x, y, 1) for x, y, _ in SQUARE],
    "Pyramid5": SQUARE + [(.5, .5, np.sqrt(.5))],
}


@pytest.mark.parametrize("family", IDEAL)
def test_linear_families(family):
    p = np.array(IDEAL[family], float)
    normal = [0, 0, 1]
    q = element_quality(family, p, normal=normal)
    np.testing.assert_allclose(q.sicn_samples, 1., atol=1e-14, rtol=0)
    assert q.determinant_lower[0] > 0 and q.sj[0] > 0
    reversed_q = element_quality(family, p * [-1, 1, 1], normal=normal)
    assert reversed_q.sicn[0] < 0 and reversed_q.sj[0] < 0 and reversed_q.determinant_lower[0] < 0
    for bad in (np.nan, np.inf, 0.):
        p[1] = [bad, 0., 0.]
        with pytest.raises(ValueError):
            element_quality(family, p, normal=normal)


@pytest.mark.parametrize("scale,rotation,shift", list(product(SCALES, range(len(ROTATIONS)), SHIFTS)))
def test_transport(scale, rotation, shift):
    r, t = ROTATIONS[rotation], scale*np.array(shift)
    deformation = np.array([[11., 1., 2.], [2., 8., .5], [.75, 1., 9.]])
    for family, shape in IDEAL.items():
        p = np.array(shape) @ deformation
        moved = transport(p, r, scale, t)
        n = np.cross(*deformation[:2])
        q = element_quality(family, p, normal=n)
        other = element_quality(family, moved, normal=r @ n)
        for key in ("sicn_samples", "corner_sj", "sicn", "sj"):
            np.testing.assert_allclose(getattr(other, key), getattr(q, key), atol=1e-12, rtol=0)
        dim = 2 if family in ("Tri3", "Quad4") else 3
        np.testing.assert_allclose(other.determinant_lower/scale**dim, q.determinant_lower, rtol=1e-12)
        if family == "Pyramid5":
            np.testing.assert_allclose(pyramid_distortion(moved[None], other), pyramid_distortion(p[None], q),
                                       atol=1e-12, rtol=0)
    faces = [[0, 1, 2], [0, 2, 3], [1, 2, 4]]
    a, b = normalization(p, faces), normalization(moved, faces)
    assert b.diameter == pytest.approx(scale*a.diameter, rel=1e-12, abs=0)
    np.testing.assert_allclose((b.centroid-transport(a.centroid, r, scale, t))/b.diameter,
                               0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(b.normalize(moved) @ r, a.normalize(p), atol=1e-12, rtol=0)
    caps = [.12, .07, .1, .02, .08]
    h = a.diameter*graded_sizes(a.normalize(p), caps, .08, probes=a.normalize(p/2))
    other_h = b.diameter*graded_sizes(b.normalize(moved), caps, .08,
                                     probes=b.normalize(transport(p/2, r, scale, t)))
    np.testing.assert_allclose(other_h, scale*h, rtol=1e-12, atol=0)


def test_intrinsic_scale_and_area_centroid():
    p = np.array([(0, 0, 0), (6, 0, 0), (6, 2, 0), (0, 4, 0)])
    faces = [[0, 1, 2], [0, 2, 3]]
    rotated = transport(p, Rotation.from_rotvec([0, 0, np.pi/4]).as_matrix())
    assert not np.isclose(np.linalg.norm(np.ptp(p, axis=0)), np.linalg.norm(np.ptp(rotated, axis=0)))
    a = normalization(p, faces + [[3, 2, 0]])
    np.testing.assert_allclose(a.centroid, [8/3, 14/9, 0])
    assert normalization(rotated, faces).diameter == pytest.approx(a.diameter)
    assert normalization(p).diameter == pytest.approx(np.sqrt(52))
    with pytest.raises(ValueError):
        normalization(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        transport(p, np.diag([1, -1, 1]))


def test_corner_raw_scale_and_shared_tet_kernel():
    from caelab_mesher.reconstruction.tet_topology_repair import _quality_and_volume

    ideal = np.array(IDEAL["Tet4"])
    q = element_quality("Tet4", ideal)
    np.testing.assert_allclose(q.corner_sj, 1/np.sqrt(2), rtol=1e-14)
    points = ideal + np.random.default_rng(42).normal(scale=.05, size=(40, 4, 3))
    values = element_quality("Tet4", points)
    reference, volume = _quality_and_volume(points.reshape(-1, 3), np.arange(points.size//3).reshape(-1, 4))
    np.testing.assert_allclose(np.stack([values.sj, values.sicn], axis=1), reference, atol=1e-14, rtol=0)
    np.testing.assert_allclose(values.determinant_lower, 6*volume, atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="denominator"):
        element_quality("Tet4", np.outer(np.arange(4), [1., 0., 0.]))
    with pytest.raises(ValueError, match="normal"):
        element_quality("Tri3", TRI)


def test_sizing_and_cad_proof_scope():
    assert sizing_envelope(.4, curvature=2, epsilon=.01, theta_max=.3,
                           lfs=.2, clearance=.4, intervals=4, feature=.2) == pytest.approx(.1)
    assert sizing_envelope(.4, curvature=0, epsilon=.001) == .4
    with pytest.raises(ValueError):
        sizing_envelope(.5, feature=.05, h_min=.1)
    sites = np.random.default_rng(128).normal(size=(21, 3))
    caps = np.linspace(.015, .4, len(sites))
    values = graded_sizes(sites, caps, .06)
    distances = np.linalg.norm(sites[:, None]-sites, axis=-1)
    assert np.all(values <= caps)
    assert np.all(np.abs(values[:, None]-values) <= .06*distances + 1e-15)
    np.testing.assert_allclose(values, np.min(caps+.06*distances, axis=1))
    with pytest.raises(ValueError):
        graded_sizes(sites, caps, .06, h_min=.02)
    proof = CornerLimit("edge pair", "incident sector", np.arcsin(.01))
    assert not corner_attainment(.009)["passed"]
    assert corner_attainment(.009, proof)["passed"]
    assert not corner_attainment(.007, proof)["passed"]
    with pytest.raises(ValueError):
        corner_attainment(.011, proof)


def _cad(path, coordinates):
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("domain")
        occ = gmsh.model.occ
        nodes = [occ.addPoint(*p) for p in coordinates]
        edges, faces = {}, []
        for loop in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                     (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            wire = []
            for a, b in zip(loop, loop[1:]+loop[:1]):
                if (b, a) in edges:
                    wire.append(-edges[b, a])
                else:
                    edges[a, b] = occ.addLine(nodes[a], nodes[b])
                    wire.append(edges[a, b])
            faces.append(occ.addPlaneSurface([occ.addCurveLoop(wire)]))
        occ.addVolume([occ.addSurfaceLoop(faces)])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def _regenerate(folder, name, extension, points):
    path = folder / (name + extension)
    _cad(path, points)
    return mesh(MeshRequest(path, folder/name, declared_unit="mm", sizing=Sizing(.17), seed=17)).summary


@pytest.mark.gmsh
@pytest.mark.parametrize("extension,shear", [(".brep", .19), (".step", .63)])
def test_regeneration(tmp_path, extension, shear):
    pytest.importorskip("gmsh")
    points = np.array(IDEAL["Hex8"]) @ [[13., 0., 0.], [0., 8., 0.], [shear*7, 1.3, 7.]]
    base = _regenerate(tmp_path, "original", extension, points)
    report = json.loads((tmp_path/"original"/"report.json").read_text())
    stage = report["certification"]["optimization"]["stage4"]
    assert 0 < stage["work_units"] <= 192
    assert sum(stage[k] for k in ("flips_2_3", "flips_3_2", "flips_4_4", "ring_flips")) > 0
    assert stage["smoothed_nodes"] > 0
    for stat in ("min", "median"):
        assert stage[f"raw_sj_{stat}_after"] > stage[f"raw_sj_{stat}_before"]
    assert (base["topology"]["regions"], base["topology"]["surfaces"]) == (1, 6)
    assert tuple(base["topology"]["euler"]["regions"].values()) == (1,)
    for i, (s, r) in enumerate(product(SCALES, ROTATIONS[1:])):
        moved = transport(points, r, s, s*np.array(SHIFTS[-1]))
        current = _regenerate(tmp_path, f"variant{i}", extension, moved)
        _compare_regeneration(current, base, i)


def _compare_regeneration(current, base, i):
    assert abs(current["max_sampled_deviation_over_h"]-base["max_sampled_deviation_over_h"]) <= .002
    assert current["topology"] == base["topology"]
    assert abs(current["max_carrier_residual_over_h"]-base["max_carrier_residual_over_h"]) <= .002
    for family, regions in base["quality"].items():
        for tag, reference in regions.items():
            actual = current["quality"][family][tag]
            n = reference["count"]
            assert abs(actual["count"]-n) <= max(1, n//50)
            for metric in ("sj", "sicn", "distortion", "det_over_h_dim"):
                det = metric == "det_over_h_dim"
                np.testing.assert_allclose(actual[metric]["quantiles"], reference[metric]["quantiles"],
                                           rtol=.02 if det else 0, atol=0 if det else .01,
                                           err_msg=f"{i} {family} {tag} {metric}")


def _curved_profile(folder, name, dimension, scale, rotation, *, collapsed=False, controls=None, order=1):
    gmsh = pytest.importorskip("gmsh")
    source = folder / f"{name}.brep"
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("curved")
        occ = gmsh.model.occ
        if dimension == 2:
            sheet = occ.addRectangle(0, 0, 0, 8*scale, 6*scale)
            disk = occ.addDisk(4*scale, 3*scale, 0, scale, scale)
            occ.cut([(2, sheet)], [(2, disk)])
        elif collapsed:
            occ.addCone(0, 0, 0, 0, 0, 4*scale, 2*scale, 0)
        else:
            occ.addCylinder(0, 0, 0, 0, 0, 4*scale, 2*scale)
        occ.synchronize()
        if rotation is not None:
            entities = gmsh.model.getEntities(dimension)
            axis = Rotation.from_matrix(rotation).as_rotvec()
            occ.rotate(entities, 0, 0, 0, *axis, np.linalg.norm(axis))
            occ.translate(entities, *(scale*np.asarray(SHIFTS[-1])))
            occ.synchronize()
        gmsh.write(str(source))
    finally:
        gmsh.finalize()
    result = mesh(MeshRequest(source, folder/name, dimension=dimension, declared_unit="mm",
                              strategy="tet" if dimension == 3 else "tri", sizing=Sizing(.12), seed=17,
                              controls=controls, order=order))
    return result.summary


@pytest.mark.gmsh
@pytest.mark.parametrize("collapsed", [False, True])
def test_quadratic_periodic_regeneration(tmp_path, collapsed):
    base = _curved_profile(tmp_path, "baseline", 3, 1., None, order=2, collapsed=collapsed)
    for i, scale in enumerate(SCALES):
        current = _curved_profile(tmp_path, f"moved{i}", 3, scale, ROTATIONS[2], order=2, collapsed=collapsed)
        assert current["high_order"]["max_target_gap_over_h"] < 1e-7
        assert current["counts"]["tet10"] > 0
        _compare_regeneration(current, base, i)


@pytest.mark.gmsh
@pytest.mark.parametrize("dimension", [2, 3])
def test_curved_regeneration(tmp_path, dimension):
    base = _curved_profile(tmp_path, "baseline", dimension, 1., None)
    assert base["max_sampled_deviation_over_h"] > 0
    if dimension == 3:
        # Full periodic lateral surface, two caps and one connected solid.
        assert sorted(base["topology"]["euler"]["surfaces"].values()) == [0, 1, 1]
        assert tuple(base["topology"]["euler"]["regions"].values()) == (1,)
        assert base["h"] == pytest.approx(.12*np.sqrt(32))
    for i, (scale, rotation) in enumerate(product(SCALES, ROTATIONS[1:])):
        current = _curved_profile(tmp_path, f"moved{i}", dimension, scale, rotation)
        assert current["h"] == pytest.approx(scale*base["h"], rel=1e-10)
        _compare_regeneration(current, base, i)


@pytest.mark.gmsh
def test_collapsed_periodic_regeneration(tmp_path):
    base = _curved_profile(tmp_path, "baseline", 3, 1., None, collapsed=True)
    assert sorted(base["topology"]["euler"]["surfaces"].values()) == [1, 1]
    assert tuple(base["topology"]["euler"]["regions"].values()) == (1,)
    assert 0 < base["max_sampled_deviation_over_h"] <= Sizing(.12).deviation_over_h
    for i, scale in enumerate((.01, 100.)):
        current = _curved_profile(tmp_path, f"moved{i}", 3, scale, ROTATIONS[2], collapsed=True)
        assert current["h"] == pytest.approx(scale*base["h"], rel=1e-10)
        assert current["max_sampled_deviation_over_h"] <= Sizing(.12).deviation_over_h
        _compare_regeneration(current, base, i)


@pytest.mark.gmsh
@pytest.mark.parametrize("dimension", [2, 3])
def test_controlled_planar_regeneration(tmp_path, dimension):
    import json

    from caelab_mesher.adapters.msh_worker import read_msh
    from caelab_mesher.reconstruction.mesh_controls import EdgeDivisionControl, EntitySizingControl, MeshControls

    constraints = MeshControls(
        edge_divisions=(EdgeDivisionControl((1,), 7, distribution="progression", bias=1.05),
                        EdgeDivisionControl((2,), h_rel=.105, distribution="bump", bias=.8)),
        entity_sizing=(EntitySizingControl(3, (1,), .12, .04, .3),
                       EntitySizingControl(2, (1,), .09, .05, .2)))
    points = np.array(IDEAL["Hex8"]) @ [[13., 0., 0.], [0., 8., 0.], [2., 1.3, 7.]]
    for i, s in enumerate((1., *SCALES)):
        p = transport(points, ROTATIONS[2], s, s*np.array(SHIFTS[-1])) if i else points
        path = tmp_path/f"solid{i}.brep"
        _cad(path, p)
        result = mesh(MeshRequest(path, tmp_path/f"mesh{i}", declared_unit="mm", sizing=Sizing(.15),
                                  dimension=dimension, strategy="tet" if dimension == 3 else "tri",
                                  controls=constraints, criteria="radioss_explicit", seed=17))
        data = read_msh(result.mesh_path)
        lines = {b["entity_tag"]: b["connectivity"] for b in data["blocks"] if b["dimension"] == 1}
        support = json.loads(result.report_path.read_text())["support"]
        caps = support["entity_caps_rel"]
        assert caps["3:1"] == .12 and caps["2:1"] == .09
        for edge in map(abs, support["trims"]["1"]):
            assert caps[f"1:{edge}"] == .09
            assert support["applied_controls"]["entity_min_rel"][f"1:{edge}"] == .05
            assert support["applied_controls"]["entity_gradation"][f"1:{edge}"] == .2
        xyz = dict(zip(data["nodes"]["ids"], data["nodes"]["coordinates"]))
        assert len(lines[1]) == 7
        lengths = [np.linalg.norm(np.subtract(xyz[b], xyz[a])) for a, b in lines[1]]
        np.testing.assert_allclose(np.array(lengths[1:])/lengths[:-1], 1.05, rtol=1e-6)
        length = np.linalg.norm(np.subtract(xyz[lines[2][0][0]], xyz[lines[2][-1][1]]))
        assert len(lines[2]) == round(length/(.105*support["diameter"]))
        bump = [np.linalg.norm(np.subtract(xyz[b], xyz[a])) for a, b in lines[2]]
        assert bump[0] < bump[len(bump)//2]
        current = result.summary
        evaluation = current["criteria_evaluation"]
        assert len(evaluation["per_entity"]) == (6 if dimension == 2 else 1)
        assert evaluation["element_count"] == current["counts"]["tri3" if dimension == 2 else "tet4"]
        if i == 0:
            base = current
        else:
            _compare_regeneration(current, base, i)
            original = base["criteria_evaluation"]
            assert evaluation["status_counts"] == original["status_counts"]
            assert evaluation["quality_index"] == pytest.approx(original["quality_index"], abs=1e-9)


@pytest.mark.gmsh
def test_controlled_periodic_generator(tmp_path):
    from caelab_mesher.adapters.msh_worker import read_msh

    controls = {"edge_divisions": [{"edge_tags": [2], "divisions": 48, "distribution": "progression",
                                    "bias": .975}]}
    for i, s in enumerate((1., *SCALES)):
        name = f"fan{i}"
        current = _curved_profile(tmp_path, name, 3, s, ROTATIONS[2] if i else None,
                                   collapsed=True, controls=controls)
        data = read_msh(tmp_path/name/"mesh.msh")
        line, = [b for b in data["blocks"] if b["dimension"] == 1 and b["entity_tag"] == 2]
        assert len(line["ids"]) == 48
        if i == 0:
            base = current
        else:
            _compare_regeneration(current, base, i)
