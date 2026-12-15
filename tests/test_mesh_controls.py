"""Control schemas and evidence from the actual isolated SDK worker and saved MSH."""
from dataclasses import FrozenInstanceError, replace
import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher.adapters.msh_worker import read_msh
from caelab_mesher.application.linear_verification import _verify_controls
from caelab_mesher.errors import MesherError
from caelab_mesher.pipeline import MeshRequest, Sizing, mesh
from caelab_mesher.reconstruction.mesh_controls import (
    CurvatureControl, EdgeDivisionControl, EntitySizingControl, FeatureProtectionControl,
    MeshControls, WasherControl,
)
from caelab_mesher.reports import reopen_report
from conftest import write_box_step
from test_invariance_laws import ROTATIONS, SCALES, SHIFTS, _compare_regeneration


def test_schema_round_trip():
    spec = MeshControls(
        (EdgeDivisionControl((1, 3), divisions=5), EdgeDivisionControl((2,), h_rel=.03, distribution="bump")),
        (EntitySizingControl(3, (1,), .1, .01, .3), EntitySizingControl(2, (1,), .05)),
        (CurvatureControl((1,), 2, 15., 25, .01), CurvatureControl(min_elements_per_circle=50)),
        (WasherControl((4,), .05, .12), WasherControl(max_radius_rel=.02)),
        FeatureProtectionControl(25., ((0, 1), (2, 3))))
    for record in (spec, *spec.edge_divisions, *spec.entity_sizing, *spec.curvature, *spec.washers, spec.protection):
        data = record.to_dict()
        assert json.loads(json.dumps(data, allow_nan=False)) == data
        assert type(record).from_dict(data) == record
    source = spec.to_dict()
    restored = MeshControls.from_dict(source)
    source["edge_divisions"][0]["edge_tags"].clear()
    assert restored == spec
    with pytest.raises(FrozenInstanceError):
        restored.curvature = ()


@pytest.mark.parametrize("make", [
    lambda: EdgeDivisionControl((1,)), lambda: EdgeDivisionControl((1,), 2, .1),
    lambda: EdgeDivisionControl((1,), True), lambda: EdgeDivisionControl((1,), 1.),
    lambda: EdgeDivisionControl((1,), 0), lambda: EdgeDivisionControl((), 3),
    lambda: EdgeDivisionControl((2, 2), 3), lambda: EdgeDivisionControl([1], 3),
    lambda: EdgeDivisionControl((True,), 3), lambda: EdgeDivisionControl((-1,), 3),
    lambda: EdgeDivisionControl((1,), 3, distribution="unknown"),
    lambda: EdgeDivisionControl((1,), 3, bias=.9),
    lambda: EdgeDivisionControl((1,), 3, distribution="progression", bias=0),
    lambda: EntitySizingControl(1, (1,), .1), lambda: EntitySizingControl(2., (1,), .1),
    lambda: EntitySizingControl(2, (1,), .1, .11), lambda: EntitySizingControl(3, (1,), .2, gradation=False),
    lambda: CurvatureControl(), lambda: CurvatureControl(dimension=1, max_angle_deg=5),
    lambda: CurvatureControl((1,), max_angle_deg=5), lambda: CurvatureControl((1,), True, max_angle_deg=5),
    lambda: CurvatureControl(min_elements_per_circle=2), lambda: CurvatureControl(max_angle_deg=91),
    lambda: WasherControl(), lambda: WasherControl((), .1), lambda: WasherControl((1,), .2, .1),
    lambda: WasherControl((1,), layers=True), lambda: WasherControl((1,), circumferential_divisions=5),
    lambda: FeatureProtectionControl(180), lambda: FeatureProtectionControl(20, ((3, 2),)),
    lambda: FeatureProtectionControl(20, ((1, 2), (1, 2))),
    lambda: FeatureProtectionControl(20, ((0, False),)), lambda: MeshControls(protection={}),
    lambda: MeshControls(edge_divisions=(EdgeDivisionControl((1,), 3), EdgeDivisionControl((1,), 4))),
    lambda: MeshControls((EdgeDivisionControl((1,), 3),), washers=(WasherControl((1,)),)),
    lambda: MeshControls(entity_sizing=(EntitySizingControl(2, (1,), .2), EntitySizingControl(2, (1, 2), .1))),
    lambda: MeshControls(curvature=(CurvatureControl(max_angle_deg=2),)*2),
    lambda: MeshControls.from_dict({"protection": {"locked_entities": [[0, 1, 2]]}}),
    lambda: MeshControls.from_dict({"edge_divisions": "x"}), lambda: MeshControls.from_dict({"washers": [None]}),
    lambda: MeshControls.from_dict({"protection": []}), lambda: MeshControls.from_dict({"extra": 1}),
])
def test_reject_invalid_schema(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize("value", [0., -1., False, "1", math.nan, math.inf, -math.inf])
def test_numeric_constraints(value):
    for make in (lambda: EdgeDivisionControl((1,), h_rel=value),
                 lambda: EntitySizingControl(2, (1,), value),
                 lambda: EntitySizingControl(2, (1,), .1, value),
                 lambda: CurvatureControl(chord_over_h=value),
                 lambda: WasherControl((1,), width_over_radius=value),
                 lambda: WasherControl(min_radius_rel=value),
                 lambda: FeatureProtectionControl(value)):
        with pytest.raises(ValueError):
            make()


@pytest.mark.gmsh
@pytest.mark.parametrize("controls", [
    MeshControls((EdgeDivisionControl((999,), 5),)),
    MeshControls(entity_sizing=(EntitySizingControl(2, (999,), .1),)),
    MeshControls(curvature=(CurvatureControl((999,), 1, 10.),)),
    MeshControls(washers=(WasherControl((1,)),)),
    MeshControls(protection=FeatureProtectionControl(45., ((0, 999),))),
    MeshControls(entity_sizing=(EntitySizingControl(3, (1,), .3, .25),)),
])
def test_missing_tags_noncircles_and_infeasible_floor(gmsh_sdk, tmp_path, controls):
    source = write_box_step(gmsh_sdk, tmp_path/"source.step")
    request = MeshRequest(source, tmp_path/"out", sizing=Sizing(.15), controls=controls)
    with pytest.raises(MesherError) as exc:
        mesh(request)
    assert exc.value.code == "invalid_request"
    assert not request.output.exists()


def test_serialized_count_check():
    support = {"applied_controls": {"edge_divisions": {"7": {"divisions": 4, "distribution": "uniform",
                                                             "bias": 1., "arc_length_rel": .45}},
                                    "washers": []}}
    for divisions in (EdgeDivisionControl((7,), 4), EdgeDivisionControl((7,), h_rel=.1)):
        options = {"controls": MeshControls((divisions,)).to_dict()}
        _verify_controls(support, {7: range(4)}, options)
        with pytest.raises(ValueError, match="segments"):
            _verify_controls(support, {7: range(3)}, options)


def _through_hole(gmsh, path, s, rotation):
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("solid")
        occ = gmsh.model.occ
        stock = occ.addBox(0, 0, 0, 8*s, 6*s, 1.5*s)
        bore = occ.addCylinder(4*s, 3*s, -s, 0, 0, 3*s, s)
        solids, _ = occ.cut([(3, stock)], [(3, bore)])
        if rotation is not None:
            axis = Rotation.from_matrix(rotation).as_rotvec()
            occ.rotate(solids, 0, 0, 0, *axis, np.linalg.norm(axis))
            occ.translate(solids, *(s*np.array(SHIFTS[-1])))
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def _annulus(mesh_path, support, loop):
    data = read_msh(mesh_path)
    xyz = dict(zip(data["nodes"]["ids"], data["nodes"]["coordinates"]))
    blocks = {(b["dimension"], b["entity_tag"]): b["connectivity"] for b in data["blocks"]}
    ring = blocks[1, loop["edge_tag"]]
    assert len(ring) == 72 and ring[0][0] == ring[-1][1]
    center = np.mean([xyz[a] for a, _ in ring], axis=0)
    radius = loop["radius_rel"]*support["diameter"]
    face, = set(loop["incident_faces"]).intersection(support["planes"])
    triangles = np.array([[xyz[i] for i in row] for row in blocks[2, face]])
    rho = np.linalg.norm(triangles.mean(axis=1)-center, axis=1)/radius
    lengths = np.linalg.norm(np.roll(triangles, 1, axis=1)-triangles, axis=2)/radius
    near = lengths[(rho > 1.2) & (rho < 1.34)]
    far = lengths[(rho > 2.) & (rho < 3.)]
    assert np.median(near) < .5*np.median(far)
    return np.median(near)


@pytest.mark.gmsh
def test_intrinsic_washer_and_crease_regeneration(gmsh_sdk, tmp_path):
    controls = MeshControls(
        curvature=(CurvatureControl(max_angle_deg=6., min_elements_per_circle=72, chord_over_h=.019),),
        washers=(WasherControl(min_radius_rel=.09, max_radius_rel=.11, circumferential_divisions=72,
                               layers=5, width_over_radius=.35),),
        protection=FeatureProtectionControl(40., ((0, 1), (1, 1), (2, 1))))
    for i, (s, r) in enumerate([(1., None), *((s, ROTATIONS[2]) for s in SCALES)]):
        path = tmp_path/f"solid{i}.brep"
        _through_hole(gmsh_sdk, path, s, r)
        request = MeshRequest(path, tmp_path/f"out{i}", declared_unit="mm", sizing=Sizing(.15),
                              controls=controls, criteria="general_linear", seed=17)
        result = mesh(request)
        assert reopen_report(result.report_path, verify_assets=True).accepted
        report = json.loads(result.report_path.read_text())
        support = report["support"]
        applied = support["applied_controls"]
        assert len(applied["washers"]) == 2
        assert applied["protection"]["locked_entities"] == controls.protection.to_dict()["locked_entities"]
        assert len(applied["protection"]["crease_edges"]) == 14
        for loop in applied["washers"]:
            tag = loop["edge_tag"]
            assert tag in applied["protection"]["crease_edges"]
            assert loop["radius_rel"] == pytest.approx(1/math.sqrt(102.25))
            assert loop["target_rel"] == pytest.approx(.07*loop["radius_rel"])
            assert applied["curvature"][f"1:{tag}"]["turn_rad"] == pytest.approx(2*math.pi/72)
            assert support["entity_caps_rel"][f"1:{tag}"] == pytest.approx(loop["radius_rel"]*2*math.pi/72)
            assert _annulus(result.mesh_path, support, loop) == pytest.approx(.07, rel=.15)
        current = result.summary
        if i == 0:
            base = current
            initial = request
            rims = tuple(loop["edge_tag"] for loop in applied["washers"])
            reference = support
        else:
            _compare_regeneration(current, base, i)
            assert current["criteria_evaluation"]["quality_index"] == pytest.approx(
                base["criteria_evaluation"]["quality_index"], abs=1e-8)
    # Hold both boundary counts and curvature fixed. Measure away from the rim,
    # where a distance cone without the washer plateau has already grown.
    plain = replace(controls, washers=(), edge_divisions=(EdgeDivisionControl(rims, 72),))
    other = mesh(replace(initial, output=tmp_path/"no-washer", dimension=2, strategy="tri", controls=plain))
    for loop in reference["applied_controls"]["washers"]:
        assert _annulus(other.mesh_path, reference, loop) > .10
    # Tag and radius filters intersect. A second assignment of either rim is ambiguous.
    overlap = replace(controls, edge_divisions=(EdgeDivisionControl(rims, 72),))
    with pytest.raises(MesherError) as exc:
        mesh(replace(initial, output=tmp_path/"conflict", controls=overlap))
    assert exc.value.code == "invalid_request"


@pytest.mark.gmsh
def test_local_curvature_and_explicit_washer_selection(gmsh_sdk, tmp_path):
    path = tmp_path/"solid.brep"
    _through_hole(gmsh_sdk, path, 1., ROTATIONS[2])
    request = MeshRequest(path, tmp_path/"base", dimension=2, strategy="tri", declared_unit="mm",
                          sizing=Sizing(.15), seed=17)
    base = json.loads(mesh(request).report_path.read_text())["support"]
    a, b = sorted(int(t) for t, ends in base["edges"].items() if ends[0] == ends[1])
    spec = WasherControl((a,), .09, .11, circumferential_divisions=80, layers=4, width_over_radius=.2)
    controls = MeshControls(curvature=(CurvatureControl((a,), 1, max_angle_deg=4.5),), washers=(spec,))
    result = mesh(replace(request, controls=controls, sizing=Sizing(.15, h_min_rel=.006),
                          output=tmp_path/"local"))
    support = json.loads(result.report_path.read_text())["support"]
    loop, = support["applied_controls"]["washers"]
    assert loop["edge_tag"] == a and loop["target_rel"] == .006
    assert support["entity_caps_rel"][f"1:{a}"] < base["entity_caps_rel"][f"1:{a}"]
    assert support["entity_caps_rel"][f"1:{b}"] == base["entity_caps_rel"][f"1:{b}"]
    conflict = replace(controls, washers=(replace(spec, circumferential_divisions=72),))
    with pytest.raises(MesherError, match="turning angle") as exc:
        mesh(replace(request, controls=conflict, output=tmp_path/"conflict"))
    assert exc.value.code == "invalid_request"


def test_circle_fit_rejects_ellipse_and_open_arc():
    from caelab_mesher.adapters.linear_controls import _circle
    from caelab_mesher.reconstruction.dimensionless_core import normalization

    class Curve:
        def __init__(self, ratio, end):
            self.ratio = ratio
            self.end = end
            self.occ = self

        def getParametrizationBounds(self, dim, tag):
            return [0.], [self.end]

        def getValue(self, dim, tag, params):
            p = np.column_stack((np.cos(params), self.ratio*np.sin(params), np.zeros_like(params)))
            return (p @ ROTATIONS[2].T).ravel()

        def getMass(self, dim, tag):
            return self.end

    norm = normalization([[0., 0., 0.], [0., 2., 0.]])
    assert _circle(Curve(1., math.tau), 1, norm) == pytest.approx(.5)
    assert _circle(Curve(1.001, math.tau), 1, norm) is None
    assert _circle(Curve(1., math.pi), 1, norm) is None
