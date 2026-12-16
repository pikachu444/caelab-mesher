"""GEN-06: product ownership, assignment conflicts and independent CAD witnesses."""
import json
import math

import numpy as np
import pytest

from caelab_mesher.adapters.msh_writer import read_msh_package
from caelab_mesher.pipeline import MeshRequest, Sizing, mesh
from caelab_mesher.reports import reopen_report
from tools import benchmark_matrix as matrix


def _fixture(gmsh, path, name, scale, moved):
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        model = gmsh.model
        model.add("product")
        occ = model.occ
        if name == "pair":
            occ.addBox(0, 0, 0, 2, 4, 5)
            occ.addBox(2, 0, 0, 6, 4, 5)
        else:
            if name == "ring":
                outer = occ.addCylinder(0, 0, 0, 0, 0, .4*scale, 3*scale)
                inner = occ.addCylinder(0, 0, -scale, 0, 0, 3*scale, 2*scale)
                solids, _ = occ.cut([(3, outer)], [(3, inner)])
                segments = [((2*sign, 0, .4), (3*sign, 0, .4)) for sign in (-1, 1)]
            else:
                solids = [(3, occ.addBox(0, 0, 0, 8*scale, 6*scale, 3*scale))]
                segments = [((3, 0, height), (3, 6, height)) for height in ([0, 3] if name == "both" else [3])]
            edges = [(1, occ.addLine(occ.addPoint(*(scale*np.array(start))),
                                     occ.addPoint(*(scale*np.array(end))))) for start, end in segments]
            occ.fragment(solids, edges)
        occ.synchronize()
        if moved:
            entities = model.getEntities(3)
            occ.rotate(entities, 0, 0, 0, 1, 2, 3, .713)
            occ.translate(entities, *(scale*np.array([3000., -5000., 7000.])))
            occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def _run(gmsh, folder, name, order, scale=1., moved=False):
    path = folder.with_suffix(".brep")
    _fixture(gmsh, path, name, scale, moved)
    result = mesh(MeshRequest(path, folder, declared_unit="mm", strategy="hex-dominant",
                              sizing=Sizing(.15), order=order, seed=17))
    assert reopen_report(folder, verify_assets=True).accepted
    summary = json.loads(result.report_path.read_text())["summary"]
    hybrid = summary["hybrid"]
    assert not hybrid["fallback_reasons"], hybrid
    assert hybrid["hex_volume_fraction"] >= .90
    data = read_msh_package(result.mesh_path)
    faces = {block["entity_tag"] for block in data["blocks"] if block["dimension"] == 2}
    assert faces == {int(tag) for tag in summary["topology"]["euler"]["surfaces"]}
    return summary


@pytest.mark.gmsh
@pytest.mark.parametrize("name", ["plate", "ring", "both"])
@pytest.mark.parametrize("order", [1, 2])
def test_split_cap_regeneration(gmsh_sdk, tmp_path, name, order):
    base = _run(gmsh_sdk, tmp_path/"base", name, order)
    plan = base["hybrid"]["products"]["1"]
    assert len(plan["source"]) == 2 and len(plan["target"]) == (2 if name == "both" else 1)
    assert base["topology"]["euler"]["regions"] == {"1": int(name != "ring")}
    for index, scale in enumerate((.01, 1., 100.)):
        other = _run(gmsh_sdk, tmp_path/f"orbit{index}", name, order, scale, True)
        assert base["topology"] == other["topology"]
        assert base["counts"] == other["counts"]
        assert abs(base["max_sampled_deviation_over_h"]-other["max_sampled_deviation_over_h"]) <= .002
        for family, tags in base["quality"].items():
            for tag, record in tags.items():
                for metric in ("sj", "sicn", "distortion", "det_over_h_dim"):
                    actual = other["quality"][family][tag][metric]["quantiles"]
                    relative = metric == "det_over_h_dim"
                    np.testing.assert_allclose(actual, record[metric]["quantiles"],
                                               atol=0 if relative else .01, rtol=.02 if relative else 0)


@pytest.mark.gmsh
@pytest.mark.parametrize("order", [1, 2])
def test_joint_assignment(gmsh_sdk, tmp_path, order):
    result = _run(gmsh_sdk, tmp_path/"pair", "pair", order)
    first, second = (result["hybrid"]["products"][tag] for tag in ("1", "2"))
    shared, = set.intersection(*(set(faces) for faces in result["topology"]["region_faces"].values()))
    assert shared not in first["first_caps"] and shared in second["first_caps"]
    assert (first["rank"], second["rank"]) == (0, 1)
    assert shared not in second["source"]+second["target"]
    assert result["hybrid"]["hex_volume_fraction"] == 1
    assert list(result["hybrid"]["region_strategies"].values()) == ["swept_hex"]*2


@pytest.mark.gmsh
@pytest.mark.parametrize("name", matrix.FAMILIES)
def test_fixtures(gmsh_sdk, tmp_path, name):
    samples = list(matrix.vectors())
    assert len(samples) == 11 and samples == list(matrix.vectors())
    for key, vector in samples:
        spec = matrix.parameters(name, vector)
        witness = matrix.generate(tmp_path/f"{key}.brep", name, spec)
        assert len(witness["incidence"]) == spec.get("regions", spec.get("panels", 1))
        assert witness["dimension"] == (2 if name in {"sheet", "tjunction"} else 3)


def test_scaling_bounds():
    first = dict(cells=10, peak=40, median=2.)
    second = dict(cells=20, peak=100, median=6.)
    pair = matrix.ratios(first, second)
    assert pair["passed"] and pair["memory"] == pair["memory_bound"] == 2.5
    assert pair["time_bound"] == pytest.approx(3*math.log(22)/math.log(12))
    for change in (dict(peak=101), dict(median=8.), dict(cells=19)):
        assert not matrix.ratios(first, {**second, **change})["passed"]


@pytest.mark.gmsh
def test_scaling_smoke(gmsh_sdk, tmp_path):
    result = matrix.scaling(tmp_path, repeats=1)
    assert not result["qualified"] and not result["envelope"]
    assert all(pair.get("growth", 0) >= 2 for pair in result["pairs"]), result
    for level in result["levels"]:
        assert level["peak"] > 0 and level["median"] > 0 and len(level["runs"]) == 1


def test_orbit_and_quantile_drift():
    frames = list(matrix.frames())
    assert len(frames) == 54 and {frame[0] for frame in frames} == {.01, 1., 100.}
    assert frames == list(matrix.frames())
    record = {metric: {"quantiles": [.5]*3} for metric in ("sj", "sicn", "distortion", "det_over_h_dim")}
    record["count"] = 125
    base = dict(quality={"hex8": {"1": record}}, topology={}, fallback={}, deviation=.003)
    assert not matrix.drift(base, base)
    moved = json.loads(json.dumps(base))
    moved["quality"]["hex8"]["1"]["det_over_h_dim"]["quantiles"][1] = .511
    assert matrix.drift(base, moved) == ["hex8:1:det_over_h_dim"]
    moved = json.loads(json.dumps(base))
    moved["quality"]["hex8"]["1"]["count"] = 127
    assert not matrix.drift(base, moved)
    moved["quality"]["hex8"]["1"]["count"] = 128
    assert matrix.drift(base, moved) == ["hex8:1:count"]
