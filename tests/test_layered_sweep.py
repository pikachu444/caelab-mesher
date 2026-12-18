"""Conformal height bands on original CAD entities, including periodic walls."""
from dataclasses import asdict
from hashlib import sha256
from itertools import pairwise
import json

import numpy as np
import pytest

from caelab_mesher.adapters.msh_writer import read_msh_package
from caelab_mesher.adapters import gmsh_worker, occ_layers
from caelab_mesher.pipeline import MeshRequest, Sizing, mesh
from caelab_mesher.reports import reopen_report


def _generate(gmsh, path, shape, scale=1., moved=False):
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        model = gmsh.model
        model.add("layers")
        occ = model.occ
        if shape == "stack":
            regions = [(3, occ.addBox(a, b, c, x-a, y-b, z-c))
                       for c, z in pairwise([0., .31, .56, .93, 1.18, 1.5, 1.75, 2.04, 2.3])
                       for a, x in pairwise([0., 3., 7.])
                       for b, y in pairwise([0., 3., 7.])]
        elif shape == "terraces":
            stock = 3, occ.addBox(0, 0, 0, 7, 5, 1)
            pad = 3, occ.addBox(1, 0, 1, 4, 3, 1.25)
            ledge = 3, occ.addBox(2, 1, 2.25, 2, 1, .5)
            regions, _ = occ.fuse([stock], [pad, ledge])
        else:
            def cylinder(z, height, radius):
                return 3, occ.addCylinder(*(scale*np.array([6.8, 3.6, z, 0, 0, height, radius])))

            base = 3, occ.addBox(0, 0, 0, 9*scale, 6*scale, .8*scale)
            rib = 3, occ.addBox(*(scale*np.array([1, 1, .8, 4, .65, 1.2])))
            occ.rotate([rib], scale, scale, 0, 0, 0, 1, .46)
            boss = cylinder(.8, 1.2, 1.15)
            upper = cylinder(2, .7, 1.15)
            regions = [base, rib, boss, upper]
            if shape == "solid":
                regions, _ = occ.fuse([base], regions[1:])
            bore = cylinder(-.5, 4, .55)
            regions, _ = occ.cut(regions, [bore])
        if moved:
            occ.rotate(regions, 0, 0, 0, 2, -5, 3, .83)
            occ.translate(regions, *(scale*np.array([47., -21., 83.])))
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def _verified(path, destination):
    result = mesh(MeshRequest(path, destination, declared_unit="mm", strategy="hex-dominant",
                              sizing=Sizing(.09)))
    assert reopen_report(destination, verify_assets=True).accepted
    report = json.loads(result.report_path.read_bytes())
    summary = report["summary"]
    hybrid = summary["hybrid"]
    assert hybrid["hex_volume_fraction"] == 1 and not hybrid["fallback_reasons"]
    assert set(summary["counts"]) == {"quad4", "hex8"}
    assert all(r["sj"]["minimum"] >= .025 for r in summary["quality"]["hex8"].values())
    data = read_msh_package(result.mesh_path)
    saved = {str(b["entity_tag"]): len(b["ids"]) for b in data["blocks"] if b["dimension"] == 1}
    assert saved == hybrid["edge_divisions"]
    return summary


@pytest.mark.gmsh
def test_coupled_roles_over_many_layers(gmsh_sdk, tmp_path):
    path = tmp_path/"grid.step"
    _generate(gmsh_sdk, path, "stack")
    path.write_bytes(b"\xef\xbb\xbf"+path.read_bytes())
    digest = sha256(path.read_bytes()).hexdigest()
    summary = _verified(path, tmp_path/"grid")
    assert summary["topology"]["regions"] == 32
    assert summary["topology"]["interfaces"] == 60
    assert all("rank" in p for p in summary["hybrid"]["products"].values())
    assert sha256(path.read_bytes()).hexdigest() == digest
    assert digest in (tmp_path/"grid"/"report.json").read_text()


@pytest.mark.gmsh
@pytest.mark.parametrize("shape,regions,interfaces", [("terraces", 1, 0), ("split", 4, 3)])
def test_imprinted_layers(gmsh_sdk, tmp_path, shape, regions, interfaces):
    path = tmp_path/"angled.brep"
    _generate(gmsh_sdk, path, shape)
    summary = _verified(path, tmp_path/"generated")
    assert summary["topology"]["regions"] == regions
    assert summary["topology"]["interfaces"] == interfaces
    assert all(p["bands"] == 3 for p in summary["hybrid"]["products"].values())


@pytest.mark.gmsh
def test_stepped_regeneration_in_intrinsic_frame(gmsh_sdk, tmp_path):
    reference = None
    for i, scale in enumerate((1., .01, 1., 100.)):
        path = tmp_path/f"part{i}.brep"
        _generate(gmsh_sdk, path, "solid", scale, i > 0)
        summary = _verified(path, tmp_path/f"out{i}")
        if reference is None:
            reference = summary
        else:
            assert summary["topology"] == reference["topology"]
            assert summary["counts"] == reference["counts"]
            np.testing.assert_allclose(summary["quality"]["hex8"]["1"]["sj"]["quantiles"],
                                       reference["quality"]["hex8"]["1"]["sj"]["quantiles"], atol=.01)


@pytest.mark.gmsh
def test_excessive_imprint_releases_component_before_fragmentation(gmsh_sdk, tmp_path, monkeypatch):
    path = tmp_path/"steps.brep"
    _generate(gmsh_sdk, path, "terraces")
    monkeypatch.setattr(occ_layers, "_MAX_RIMS", 1)
    monkeypatch.setattr(gmsh_sdk.model.occ, "fragment", lambda *args: pytest.fail("late work guard"))
    with pytest.raises(gmsh_worker.WorkerFailure, match="work budget") as failure:
        gmsh_worker.generate(dict(source_kind="linear_cad", source=str(path), output_dir=str(tmp_path),
                                  dimension=3, sizing=asdict(Sizing(.09)), seed=0,
                                  strategy="hex-dominant", order=1))
    assert failure.value.code == "sweep_rejected"
    assert len(failure.value.details["regions"]) == 1
    assert not (tmp_path/"mesh.msh").exists()
