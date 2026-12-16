"""The public hex-dominant contract, from an unsweepable CAD skin to INP rows."""
from collections import Counter
import json

import numpy as np
import pytest

from conftest import write_box_step

from caelab_mesher.adapters.calculix_blocks import ccx_element_block
from caelab_mesher.adapters.field_hex_transition import audit_solid
from caelab_mesher.adapters.msh_writer import read_msh_package
from caelab_mesher.application.linear_verification import _read_include, verify
from caelab_mesher.cli import main
from caelab_mesher.errors import MesherError
from caelab_mesher.pipeline import MeshRequest, Sizing, mesh
from caelab_mesher.reconstruction.linear_quality import element_quality, pyramid_distortion
from caelab_mesher.reports import ReportCompatibilityError, reopen_document, reopen_report


def _pocket(gmsh, path, scale=1., *, moved=False, neighbor=None):
    """A blind rectangular cut changes the cap loops and has no through links."""
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        model = gmsh.model
        model.add("part")
        occ = model.occ
        stock = occ.addBox(0, 0, 0, 8*scale, 6*scale, 5*scale)
        tool = occ.addBox(2*scale, 2*scale, 3*scale, 3*scale, 2*scale, 3*scale)
        occ.cut([(3, stock)], [(3, tool)])
        if neighbor is not None:
            occ.addBox(neighbor*scale, 0, 0, 3*scale, 6*scale, 5*scale)
        occ.synchronize()
        if moved:
            regions = model.getEntities(3)
            occ.rotate(regions, 0, 0, 0, 1, 2, 3, .713)
            occ.translate(regions, *(scale*np.array([3000., -5000., 7000.])))
            occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _run(source, folder, **options):
    result = mesh(MeshRequest(source, folder, declared_unit="mm", strategy="hex-dominant",
                              sizing=Sizing(.12), seed=17, calculix=True, **options))
    assert reopen_report(folder, verify_assets=True).accepted
    report = json.loads(result.report_path.read_bytes())
    data = read_msh_package(result.mesh_path)
    assert data["format_version"] == options.get("msh_version", "4.1")
    assert (result.sidecar_path is not None) == (data["format_version"] == "2.2")
    assert report["summary"]["calculix"]["counts"] == report["summary"]["counts"]
    return report, data


def _skin(data):
    # The SDK may enumerate the same oriented facets in another order during 3D fill.
    def cycle(row):
        i = row.index(min(row))
        return tuple(row[i:]+row[:i]) if len(row) == 3 else tuple(row)

    return {(b["dimension"], b["entity_tag"], b["element_type"]): Counter(map(cycle, b["connectivity"]))
            for b in data["blocks"] if b["dimension"] < 3}


def _audit(report, data, path):
    summary = report["summary"]
    hybrid = summary["hybrid"]
    assert hybrid["region_strategies"] == {"1": "hex_core"}
    assert not hybrid["fallback_reasons"] and 0 < hybrid["hex_volume_fraction"] < 1
    assert summary["topology"]["euler"]["regions"] == {"1": 1}
    assert summary["topology"]["surfaces"] == 11
    volumes = {b["element_type"]: b for b in data["blocks"] if b["dimension"] == 3}
    assert set(volumes) == {4, 5, 7}
    for kind, family in ((4, "tet4"), (5, "hex8"), (7, "pyramid5")):
        assert len(volumes[kind]["ids"]) == summary["counts"][family] > 0
        for check in (summary, summary["calculix"]):
            record = check["quality"][family]["1"]
            assert record["det_over_h_dim"]["minimum"] > 0
            assert record["distortion"]["minimum"] >= .10
            assert record["relative_measure_error"] <= .005
            assert min(record[m]["minimum"] for m in ("sj", "sicn")) >= .025
    stage = report["certification"]["optimization"]["stage4"]
    assert stage["tetrahedra_after"] == summary["counts"]["tet4"]
    triangles = [row for b in data["blocks"] if b["dimension"] == 2 for row in b["connectivity"]]
    audit, _ = audit_solid({k: b["connectivity"] for k, b in volumes.items()}, triangles)
    assert audit["exterior_faces"] == len(triangles)
    interfaces = hybrid["interiors"]["1"]["interfaces"]
    assert interfaces["hex_pyramid_faces"] == summary["counts"]["pyramid5"]
    assert interfaces["pyramid_tet_faces"] == 4*summary["counts"]["pyramid5"]
    assert report["verification"]["calculix"]["requires_pyramid_reader"]
    assert "c3d5_interchange" in {d["code"] for d in report["diagnostics"]}
    # Check the literal corner order independently of the writer's permutation table.
    observed = {}
    section = None
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("*ELEMENT"):
            section = line.split("=")[1]
            assert section not in observed
            observed[section] = []
        elif section and not line.startswith("*"):
            observed[section].append(list(map(int, line.split(","))))
    assert observed == {name: [[i, *row] for i, row in zip(volumes[k]["ids"], volumes[k]["connectivity"])]
                        for name, k in (("C3D4", 4), ("C3D8", 5), ("C3D5", 7))}


@pytest.mark.gmsh
def test_interior_regeneration_and_unchanged_skin(gmsh_sdk, tmp_path):
    source = _pocket(gmsh_sdk, tmp_path/"base.brep")
    default, free = _run(source, tmp_path/"free")
    assert default["summary"]["hybrid"]["region_strategies"] == {"1": "tet_fallback"}
    assert {b["element_type"] for b in free["blocks"] if b["dimension"] == 3} == {4}
    with pytest.raises(MesherError, match="Missing hybrid interior"):
        verify({**free, "witnesses": None}, default["support"], {**default["options"], "allow_pyramids": True})
    reference, data = _run(source, tmp_path/"base", allow_pyramids=True)
    _audit(reference, data, tmp_path/"base"/"mesh.inp")
    assert _skin(data) == _skin(free)
    owners = {k: v for k, v in free["node_entities"].items() if v[0] < 3}
    assert {k: v for k, v in data["node_entities"].items() if v[0] < 3} == owners

    def skin_points(original):
        coords = dict(zip(original["nodes"]["ids"], original["nodes"]["coordinates"]))
        return [coords[int(i)] for i in sorted(owners)]

    np.testing.assert_array_equal(skin_points(data), skin_points(free))
    base = reference["summary"]
    for i, scale in enumerate((.01, 1., 100.)):
        folder = tmp_path/f"orbit{i}"
        moved = _pocket(gmsh_sdk, folder.with_suffix(".brep"), scale, moved=True)
        report, mesh_data = _run(moved, folder, allow_pyramids=True, msh_version="2.2")
        _audit(report, mesh_data, folder/"mesh.inp")
        actual = report["summary"]
        assert actual["topology"] == base["topology"] and actual["counts"] == base["counts"]
        assert actual["h"] == pytest.approx(scale*base["h"], rel=1e-10)
        assert abs(actual["max_sampled_deviation_over_h"] - base["max_sampled_deviation_over_h"]) <= .002
        for family, tags in base["quality"].items():
            for tag, record in tags.items():
                for metric in ("sj", "sicn", "distortion", "det_over_h_dim"):
                    relative = metric == "det_over_h_dim"
                    np.testing.assert_allclose(actual["quality"][family][tag][metric]["quantiles"],
                                               record[metric]["quantiles"], atol=0 if relative else .01,
                                               rtol=.02 if relative else 0)


@pytest.mark.gmsh
@pytest.mark.parametrize("neighbor,interfaces", [(8, 1), (9, 0)])
def test_shared_skin_or_separate_sweep(gmsh_sdk, tmp_path, neighbor, interfaces):
    source = _pocket(gmsh_sdk, tmp_path/"pair.brep", neighbor=neighbor)
    report, _ = _run(source, tmp_path/"out", allow_pyramids=True)
    summary = report["summary"]
    assert summary["topology"]["interfaces"] == interfaces
    assert set(summary["hybrid"]["region_strategies"].values()) == (
        {"hex_core"} if interfaces else {"swept_hex", "hex_core"})


@pytest.mark.gmsh
def test_cli_opt_in_still_sweeps_quadratic_box(gmsh_sdk, tmp_path, capsys):
    box_step = write_box_step(gmsh_sdk, tmp_path/"stock.step")
    folder = tmp_path/"sweep"
    code = main(["mesh", str(box_step), "-o", str(folder), "--strategy", "hex-dominant",
                 "--order", "2", "--allow-pyramids", "--h-max-rel", ".15", "--calculix"])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)["summary"]
    assert set(summary["hybrid"]["region_strategies"].values()) == {"swept_hex"}
    assert summary["counts"]["hex20"] and not any(k.startswith("pyramid") for k in summary["counts"])
    assert summary["high_order"]["certified_cells"] == sum(summary["counts"].values())


@pytest.mark.gmsh
def test_reject_policy_and_corruption(gmsh_sdk, tmp_path):
    source = _pocket(gmsh_sdk, tmp_path/"cut.brep")
    with pytest.raises(MesherError, match="Quadratic pyramid"):
        _run(source, tmp_path/"quadratic", order=2, allow_pyramids=True)
    assert not (tmp_path/"quadratic").exists()
    folder = tmp_path/"linear"
    report, data = _run(source, folder, allow_pyramids=True, criteria="general_linear")
    assert report["summary"]["criteria_evaluation"]["element_count"] == sum(
        len(b["ids"]) for b in data["blocks"] if b["dimension"] == 3)
    data["witnesses"] = None
    options = report["options"]
    with pytest.raises(MesherError, match="allow_pyramids"):
        verify(data, report["support"], {**options, "allow_pyramids": False})
    pyramid = next(b for b in data["blocks"] if b["element_type"] == 7)
    pyramid["connectivity"][0][:4] = pyramid["connectivity"][0][:4][::-1]
    with pytest.raises(ValueError):
        verify(data, report["support"], options)
    pyramid["connectivity"][0][:4] = pyramid["connectivity"][0][:4][::-1]
    path = folder/"mesh.inp"
    with pytest.raises(ValueError, match="Unexpected C3D5"):
        _read_include(path, data)
    lines = path.read_text().splitlines()
    i = lines.index("*ELEMENT, TYPE=C3D5")+1
    fields = lines[i].split(",")
    fields[-2:] = fields[-2:][::-1]
    lines[i] = ",".join(fields)
    path.write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError, match="connectivity"):
        _read_include(path, data, allow_pyramids=True)
    del options["allow_pyramids"]
    with pytest.raises(ReportCompatibilityError, match="Pyramid family"):
        reopen_document(report, name="report.json", folder=folder)
    options["allow_pyramids"] = True
    hybrid = report["summary"]["hybrid"]
    fraction = hybrid["hex_volume_fraction"]
    hybrid["hex_volume_fraction"] = 1.
    with pytest.raises(ReportCompatibilityError, match="region coverage"):
        reopen_document(report, name="report.json", folder=folder)
    hybrid["hex_volume_fraction"] = fraction
    for section in (report["summary"], report["support"]):
        section["hybrid"]["interiors"]["1"]["interfaces"]["hex_pyramid_faces"] += 1
    with pytest.raises(ReportCompatibilityError, match="interior evidence"):
        reopen_document(report, name="report.json", folder=folder)


@pytest.mark.parametrize("kind", [7, 14, 19])
def test_pyramids_are_opt_in(kind):
    data = {"blocks": [{"element_type": kind, "dimension": 3}]}
    with pytest.raises(MesherError, match="allow_pyramids"):
        verify(data, {}, {})
    with pytest.raises(MesherError, match="Quadratic pyramid"):
        verify(data, {}, {"allow_pyramids": True, "order": 2})


def test_strict_request_and_include_policy(tmp_path):
    for options in (dict(allow_pyramids=1), dict(strategy="hybrid"), dict(strategy="tet", allow_pyramids=True),
                    dict(dimension=2, strategy="tri", allow_pyramids=True)):
        with pytest.raises(MesherError, match="allow_pyramids|strategy"):
            mesh(MeshRequest(tmp_path/"missing.brep", tmp_path/"out", **options))
    with pytest.raises(ValueError, match="allow_pyramids"):
        ccx_element_block([1], [[1, 2, 3, 4, 5]], gmsh_type=7)


def test_pyramid_distortion_uses_the_entire_base():
    points = np.array([[[0., 0, 0], [1, 0, 0], [1, .5, 0], [0, 1, 0], [.5, .4, 1]]])
    q = element_quality("pyramid5", points)
    assert pyramid_distortion(points, q)[0] == pytest.approx(.5)
    points[0, 2, 1] = .05
    with pytest.raises(ValueError, match="distortion"):
        pyramid_distortion(points, element_quality("pyramid5", points))
