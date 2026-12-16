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
from caelab_mesher.reconstruction.quality_criteria import criteria_preset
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
    lambda: WasherControl((1,), circumferential_divisions=True),
    lambda: WasherControl((1,), circumferential_divisions=16.),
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


@pytest.mark.gmsh
def test_planar_edge_divisions_with_strict_structural_criteria(gmsh_sdk, tmp_path):
    source = write_box_step(gmsh_sdk, tmp_path/"box.step", size=(10., 10., 10.))
    request = MeshRequest(source, tmp_path/"mesh", dimension=3, strategy="tet", order=1,
                          sizing=Sizing(.25), seed=42, controls=MeshControls((EdgeDivisionControl((1,), 4),)),
                          criteria=replace(criteria_preset("calculix_structural"), strict=True))
    result = mesh(request)
    assert reopen_report(result.report_path, verify_assets=True).accepted
    evaluation = result.summary["criteria_evaluation"]
    assert evaluation["criteria_name"] == "calculix_structural"
    assert evaluation["off_count"] == 0
    assert evaluation["metrics"]["aspect_ratio"]["max"] < 5.
    assert evaluation["metrics"]["skew_deg"]["max"] < 60.
    blocks = read_msh(result.mesh_path)["blocks"]
    edge, = [b for b in blocks if b["dimension"] == 1 and b["entity_tag"] == 1]
    assert len(edge["connectivity"]) == 4


@pytest.mark.gmsh
def test_planar_transverse_divisions_refine_free_edges(gmsh_sdk, tmp_path):
    span, thickness, divisions = 10., 4., 4
    source = write_box_step(gmsh_sdk, tmp_path/"plate.step", size=(span, span, thickness))
    links = (1, 3, 5, 7)
    controls = MeshControls((EdgeDivisionControl(links, divisions),))
    result = mesh(MeshRequest(source, tmp_path/"mesh", strategy="tet", sizing=Sizing(.25), controls=controls))
    counts = {b["entity_tag"]: len(b["connectivity"]) for b in read_msh(result.mesh_path)["blocks"]
              if b["dimension"] == 1}
    assert all(counts[tag] == divisions for tag in links)
    # A complete cover limits the free edge pitch to twice the cross-wall interval.
    pitch = 2 * thickness / divisions
    assert min(n for tag, n in counts.items() if tag not in links) >= math.ceil(span / pitch)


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


@pytest.mark.parametrize("rule,expected", [
    (CurvatureControl(max_angle_deg=3.), math.radians(3.)),
    (CurvatureControl(min_elements_per_circle=90), math.tau/90),
    (CurvatureControl(chord_over_h=.009), .045),
])
def test_global_and_local_turn_limits(rule, expected):
    local = CurvatureControl((7,), 1, max_angle_deg=1.)
    controls = MeshControls(curvature=(local, rule))
    assert controls.curvature_limits(.02)[0] == pytest.approx(expected)
    assert controls.curvature_limits(.02, (2, 7))[0] == pytest.approx(expected)
    assert controls.curvature_limits(.02, (1, 7))[0] == pytest.approx(math.radians(1.))
    assert controls.curvature_limits(.004)[0] == pytest.approx(.02)


@pytest.mark.gmsh
def test_global_curvature_refines_variable_curvature_trace(gmsh_sdk, tmp_path):
    path = tmp_path/"ellipse.brep"
    gmsh_sdk.initialize(readConfigFiles=False)
    try:
        gmsh_sdk.option.setNumber("General.Terminal", 0)
        gmsh_sdk.model.add("chart")
        gmsh_sdk.model.occ.addDisk(0, 0, 0, 2, 1)
        gmsh_sdk.model.occ.synchronize()
        gmsh_sdk.write(str(path))
    finally:
        gmsh_sdk.finalize()

    def trace(name, controls):
        request = MeshRequest(path, tmp_path/name, dimension=2, strategy="tri", declared_unit="mm",
                              sizing=Sizing(.02), controls=controls)
        result = mesh(request)
        support = json.loads(result.report_path.read_text())["support"]
        data = read_msh(result.mesh_path)
        xyz = dict(zip(data["nodes"]["ids"], data["nodes"]["coordinates"]))
        block, = [b for b in data["blocks"] if b["dimension"] == 1]
        edge = block["entity_tag"]
        # Hold the median-based cap constant to isolate local SDK sizing at the tips.
        assert support["entity_caps_rel"][f"1:{edge}"] == request.sizing.h_max_rel
        points = np.array([xyz[a] for a, _ in block["connectivity"]])
        return np.linalg.norm(np.roll(points, -1, axis=0)-points, axis=1)/support["diameter"]

    baseline = trace("baseline", None)
    rule = CurvatureControl(min_elements_per_circle=100)
    refined = trace("refined", MeshControls(curvature=(rule,)))
    assert len(refined) > len(baseline)
    assert np.percentile(refined, 10) < .8*np.percentile(baseline, 10)
    assert refined.max() == pytest.approx(baseline.max(), rel=.02)


def test_washer_auto_count_uses_final_cap_and_rechecks_evidence():
    from dataclasses import asdict
    from caelab_mesher.adapters.occ_carriers import _size_constraints

    spec = WasherControl((7,))
    assert spec.circumferential_divisions is None
    # A tight incident face cap makes chord error the active constraint.
    radius, cap = .1, .001
    controls = MeshControls(entity_sizing=(EntitySizingControl(2, (1,), cap),), washers=(spec,))
    loop = {"control_index": 0, "edge_tag": 7, "radius_rel": radius, "incident_faces": [1],
            "circumferential_divisions": None, "width_rel": .05, "layers": 1}
    support = {"diameter": 1., "trims": {1: [7]}, "edges": {7: [1, 1]},
               "applied_controls": {"washers": [loop], "edge_divisions": {7: {"divisions": None}}}}
    sizing = asdict(Sizing())
    caps, *_ = _size_constraints(support, sizing, {(1, 7): 1/radius}, controls)
    assert caps[1, 7] == cap
    count = loop["circumferential_divisions"]
    assert count > 64 and count % 2 == 0
    assert radius*(1-math.cos(math.pi/count)) <= .02*cap < radius*(1-math.cos(math.pi/(count-2)))
    options = {"controls": controls.to_dict(), "sizing": sizing}
    support["entity_caps_rel"] = {f"{d}:{t}": value for (d, t), value in caps.items()}
    support = json.loads(json.dumps(support))
    _verify_controls(support, {7: range(count)}, options)
    applied = support["applied_controls"]
    applied["washers"][0]["circumferential_divisions"] = count-2
    applied["edge_divisions"]["7"]["divisions"] = count-2
    with pytest.raises(ValueError, match="washer division count"):
        _verify_controls(support, {7: range(count-2)}, options)


@pytest.mark.gmsh
def test_default_washer_regeneration_and_fixed_coarse_rejection(gmsh_sdk, tmp_path):
    spec = WasherControl(min_radius_rel=.09, max_radius_rel=.11, layers=4, width_over_radius=.35)
    for i, (s, rotation) in enumerate([(1., None), *((s, ROTATIONS[2]) for s in SCALES)]):
        path = tmp_path/f"hole{i}.brep"
        _through_hole(gmsh_sdk, path, s, rotation)
        request = MeshRequest(path, tmp_path/f"auto{i}", declared_unit="mm", controls=MeshControls(washers=(spec,)))
        result = mesh(request)
        report = json.loads(result.report_path.read_text())
        assert report["options"]["controls"]["washers"][0]["circumferential_divisions"] is None
        support = report["support"]
        applied = support["applied_controls"]
        lines = {b["entity_tag"]: b["connectivity"] for b in read_msh(result.mesh_path)["blocks"]
                 if b["dimension"] == 1}
        assert len(applied["washers"]) == 2
        for loop in applied["washers"]:
            edge = loop["edge_tag"]
            n = loop["circumferential_divisions"]
            assert n == 64 and len(lines[edge]) == applied["edge_divisions"][str(edge)]["divisions"] == n
            assert lines[edge][0][0] == lines[edge][-1][1]
            cap = support["entity_caps_rel"][f"1:{edge}"]
            assert math.tau/n <= .1
            assert loop["radius_rel"]*(1-math.cos(math.pi/n)) <= request.sizing.deviation_over_h*cap
        assert result.summary["max_sampled_deviation_over_h"] <= request.sizing.deviation_over_h
        if i == 0:
            baseline = result.summary
        else:
            _compare_regeneration(result.summary, baseline, i)
    coarse = replace(spec, circumferential_divisions=16)
    output = tmp_path/"coarse"
    with pytest.raises(MesherError) as exc:
        mesh(replace(request, output=output, controls=MeshControls(washers=(coarse,))))
    assert exc.value.code == "verification_failed"
    assert not output.exists()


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
