"""Analytic reference cells and transported batches use the public evaluator."""
from dataclasses import FrozenInstanceError, replace
import json
import math

import numpy as np
import pytest

from caelab_mesher.reconstruction.linear_quality import element_quality
from caelab_mesher.reconstruction.quality_criteria import (
    CriterionThreshold, QualityCriteria, criteria_preset, evaluate_quality_criteria, quality_metrics,
)
from test_invariance_laws import IDEAL, ROTATIONS, SCALES, SHIFTS, transport

NORMAL = np.array([0., 0., 1.])
PROFILES = ("general_linear", "radioss_explicit", "calculix_structural")


@pytest.mark.parametrize("family", IDEAL)
def test_ideal_baselines(family):
    result = evaluate_quality_criteria(family, IDEAL[family], normal=NORMAL)
    metrics = {k: s["median"] for k, s in result["metrics"].items()}
    assert metrics["aspect_ratio"] == 1.
    assert metrics["skew_deg"] == metrics["warpage_deg"] == 0.
    assert metrics["min_angle_deg"] == (90. if family in ("Quad4", "Hex8") else 60.)
    assert metrics["max_angle_deg"] == (60. if family in ("Tri3", "Tet4") else 90.)
    height = {"Tri3": math.sqrt(.75), "Quad4": 1., "Tet4": math.sqrt(2/3), "Hex8": 1.,
              "Wedge6": math.sqrt(.75), "Pyramid5": math.sqrt(.5)}[family]
    assert metrics["min_altitude_over_h"] == pytest.approx(height)
    assert metrics["min_length_over_h"] == pytest.approx(1.)
    assert metrics["max_length_over_h"] == pytest.approx(1.)
    assert metrics["sicn"] == pytest.approx(1.)
    assert result["off_count"] == 0 and result["quality_index"] == pytest.approx(0., abs=1e-14)


@pytest.mark.parametrize("family", IDEAL)
def test_invalid_mixed_with_valid_and_sheared(family):
    p = np.array(IDEAL[family], float)
    collapsed = p.copy()
    collapsed[1] = p[0]
    stretched = p @ [[1., 0., 0.], [1., .25, 0.], [.4, .1, .6]]
    reversed_cell = p*[-1., 1., 1.]
    points = np.array([p, stretched, collapsed, reversed_cell])
    values = quality_metrics(family, points, normal=NORMAL)
    q = element_quality(family, points[:2], normal=NORMAL)
    np.testing.assert_allclose(values["sj"][:2], q.corner_sj.min(axis=1))
    assert values["aspect_ratio"][1] > 2. and values["skew_deg"][1] > 20.
    assert values["min_altitude_over_h"][1] < values["min_altitude_over_h"][0]
    assert values["determinant_lower"][2] <= 0 and values["determinant_lower"][3] < 0
    profile = QualityCriteria("shape", (CriterionThreshold("skew_deg", "max", 0, 10, 70, 89),))
    result = evaluate_quality_criteria(family, points, normal=NORMAL, criteria=profile,
                                       element_ids=[20, 9, 11, 7], top_k=2)
    json.dumps(result, allow_nan=False)
    assert result["failing_element_ids"] == [7, 11]
    assert [e["element_id"] for e in result["worst_elements"]] == [7, 11]
    assert result["metrics"]["determinant_lower"]["fail_count"] == 2


@pytest.mark.parametrize("family", ["Quad4", "Hex8", "Pyramid5", "Wedge6"])
def test_warped_quadrilateral_faces(family):
    p = np.array(IDEAL[family], float)
    p[1] += [.08, .15, .21]
    values = quality_metrics(family, p, normal=NORMAL)
    assert 5 < values["warpage_deg"][0] < 180
    assert values["skew_deg"][0] > 0


def test_median_skew_and_both_diagonals():
    tri = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    values = quality_metrics("tri3", tri, normal=NORMAL)
    assert values["skew_deg"][0] == pytest.approx(math.degrees(math.atan(.5)))
    for shift in range(4):
        p = np.roll([[0, 0, 0], [1, 0, 0], [1, 1, 1], [0, 1, 0]], shift, axis=0)
        values = quality_metrics("quad4", p, normal=NORMAL)
        assert values["warpage_deg"][0] == pytest.approx(60.)


@pytest.mark.parametrize("family", IDEAL)
@pytest.mark.parametrize("profile", PROFILES)
def test_criteria_similarity(family, profile):
    p = np.array(IDEAL[family]) @ [[11., 1., 2.], [2., 8., .5], [.75, 1., 9.]]
    batch = np.stack((p, p*.14, p*1.5, p*[-1, 1, 1]))
    normal = np.cross(p[1]-p[0], p[2]-p[0])
    original = evaluate_quality_criteria(family, batch, h_ref=10., normal=normal, criteria=profile)
    for s in SCALES:
        for r in ROTATIONS[2:]:
            moved = transport(batch, r, s, s*np.array(SHIFTS[-1]))
            current = evaluate_quality_criteria(family, moved, normal=r @ normal, h_ref=10.*s, criteria=profile)
            for key in ("off_count", "status_counts", "failing_element_ids"):
                assert current[key] == original[key]
            assert current["quality_index"] == pytest.approx(original["quality_index"], abs=1e-9)
            for name, summary in original["metrics"].items():
                dim = 2 if family in ("Tri3", "Quad4") else 3
                scale = {"determinant_lower": s**dim, "min_edge_length": s}.get(name, 1.)
                actual = current["metrics"][name]
                assert actual["fail_count"] == summary["fail_count"]
                for stat in ("min", "median", "max"):
                    assert actual[stat]/scale == pytest.approx(summary[stat], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("name", PROFILES)
def test_profiles_and_immutability(name):
    profile = criteria_preset(name)
    assert QualityCriteria.from_dict(json.loads(json.dumps(profile.to_dict()))) == profile
    with pytest.raises(FrozenInstanceError):
        profile.strict = True
    with pytest.raises(ValueError):
        replace(profile, thresholds=profile.thresholds*2)


@pytest.mark.parametrize("patch", [
    {"metric": "unknown"}, {"metric": "min_edge_length"}, {"direction": "higher"}, {"weight": 0},
    {"weight": True}, {"good": True}, {"warn": math.nan}, {"ideal": math.inf}, {"fail": .35},
    {"good": .2}, {"direction": "max"}, {"weight": -1}, {"unexpected": "x"},
])
def test_bad_levels(patch):
    with pytest.raises(ValueError):
        CriterionThreshold.from_dict({**CriterionThreshold("sicn", "min", 1., .7, .35, .1).to_dict(), **patch})


@pytest.mark.parametrize("options", [
    {"criteria": "unknown"}, {"h_ref": False}, {"h_ref": 0}, {"h_ref": math.inf},
    {"element_ids": [1, 1]}, {"element_ids": [1]}, {"element_ids": [1., 2.]}, {"top_k": -1},
])
def test_bad_evaluation_inputs(options):
    with pytest.raises(ValueError):
        evaluate_quality_criteria("tet4", [IDEAL["Tet4"]]*2, **options)


def test_continuous_penalty_levels_weights_and_ranking():
    p = np.asarray(IDEAL["Quad4"])
    lengths = [1., 1.5, 2., 3., 4., 5., 100.]
    rules = (CriterionThreshold("max_length_over_h", "max", 1., 2., 3., 4.),)
    result = evaluate_quality_criteria("quad4", np.array(lengths)[:, None, None]*p, normal=NORMAL,
                                       criteria=QualityCriteria("length", rules))
    assert result["status_counts"] == {"ideal": 2, "good": 1, "warn": 1, "fail": 3}
    penalties = [0., .125, .25, .75, 1., 1.25, 10.]
    assert [e["penalty"] for e in result["worst_elements"]] == penalties[::-1]
    assert result["quality_index"] == pytest.approx(np.mean(penalties))
    weighted = QualityCriteria("weighted", rules+(CriterionThreshold("sj", "min", 1., .7, .4, .1, 3.),))
    result = evaluate_quality_criteria("quad4", 4*p, normal=NORMAL, criteria=weighted, top_k=0)
    assert result["worst_elements"] == [] and result["off_count"] == 1
    assert result["quality_index"] == pytest.approx(.25)
