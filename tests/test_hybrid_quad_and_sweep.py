"""Regenerate CAD, then audit the actual files and adversarial changes to their topology."""
import json
from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher.adapters.msh_writer import read_msh_package
from caelab_mesher.application.linear_verification import _read_include, verify
from caelab_mesher.errors import MesherError
from caelab_mesher.pipeline import MeshRequest, Sizing, mesh
from caelab_mesher.reconstruction.mesh_controls import EdgeDivisionControl, MeshControls
from caelab_mesher.reconstruction.quad_recombination import _matching
from caelab_mesher.reports import reopen_report


def _loft(occ, scale, shear, twist, taper, length, split):
    vertices = [[-4, -3, 0], [4, -3, 0], [4, 3, 0], [-4, 3, 0]]
    if split:
        vertices.insert(1, [-.8, -3, 0])
    wires = []
    for level in (0, 1):
        rotation = Rotation.from_rotvec([0, 0, twist*level])
        p = rotation.apply(vertices)*(taper if level else 1.)
        p += level*np.array([shear*length, .12*length, length])
        tags = [occ.addPoint(*point) for point in scale*p]
        wires.append(occ.addWire([occ.addLine(a, b) for a, b in zip(tags, tags[1:]+tags[:1])]))
    occ.addThruSections(wires, makeSolid=True, makeRuled=True)


def _assembly(occ, gap):
    occ.addBox(0, 0, 0, 4, 4, 4)
    # A quadrilateral base with four triangular sides has no disjoint cap pair.
    tags = [occ.addPoint(a, b, 4+gap) for a, b in ((0, 0), (4, 0), (4, 4), (0, 4))]
    apex = occ.addPoint(2, 2, 7+gap)
    links = [occ.addLine(t, apex) for t in tags]
    rim = [occ.addLine(a, b) for a, b in zip(tags, tags[1:]+tags[:1])]
    faces = [occ.addPlaneSurface([occ.addCurveLoop(rim)])]
    for i in range(4):
        loop = occ.addCurveLoop([rim[i], links[(i+1) % 4], -links[i]])
        faces.append(occ.addPlaneSurface([loop]))
    occ.addVolume([occ.addSurfaceLoop(faces)])


def _cad(gmsh, path, case, scale, moved):
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        m = gmsh.model
        m.add("domain")
        occ = m.occ
        if isinstance(case, tuple):
            _loft(occ, scale, *case)
        elif case in ("plane", "rim"):
            sheet = occ.addRectangle(0, 0, 0, 8*scale, 6*scale)
            if case == "rim":
                disk = occ.addDisk(4*scale, 3*scale, 0, scale, scale)
                occ.cut([(2, sheet)], [(2, disk)])
        elif case == "periodic":
            solid = occ.addCylinder(0, 0, 0, 0, 0, 3*scale, 2*scale)
            occ.synchronize()
            caps = [(2, t) for _, t in m.getEntities(2) if m.getType(2, t) == "Plane"]
            occ.remove([(3, solid)])
            occ.remove(caps, recursive=True)
        elif case == "annulus":
            outer = occ.addCylinder(0, 0, 0, 0, 0, .4, 3)
            inner = occ.addCylinder(0, 0, -1, 0, 0, 3, 2)
            occ.cut([(3, outer)], [(3, inner)])
        elif case == "partition":
            solid = occ.addBox(0, 0, 0, 8, 6, 3)
            edge = occ.addLine(occ.addPoint(3, 0, 3), occ.addPoint(3, 6, 3))
            occ.fragment([(3, solid)], [(1, edge)])
        elif case == "hole":
            box = occ.addBox(0, 0, 0, 8, 6, .45)
            bore = occ.addCylinder(4, 3, -1, 0, 0, 4, 1.35)
            occ.cut([(3, box)], [(3, bore)])
        elif case == "cone":
            occ.addCone(0, 0, 0, 0, 0, 4, 2, 0)
        elif case in ("adjacent", "separate"):
            _assembly(occ, int(case == "separate"))
        else:
            occ.addBox(0, 0, 0, 5, 6, 7)
            if case == "pair":
                occ.addBox(5, 0, 0, 3, 6, 7)
        occ.synchronize()
        if moved:
            entities = m.getEntities(m.getDimension())
            occ.rotate(entities, 0, 0, 0, 1, 2, 3, .713)
            occ.translate(entities, *(scale*np.array([3000., -5000., 7000.])))
            occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def _generate(gmsh, folder, case, order, version="4.1", *, scale=1., moved=False, controls=None, ccx=True):
    source = folder.with_suffix(".brep")
    _cad(gmsh, source, case, scale, moved)
    sheet = case in ("plane", "rim", "periodic")
    strategy = "quad-dominant" if sheet else "hex-dominant"
    result = mesh(MeshRequest(source, folder, declared_unit="mm", dimension=2 if sheet else 3,
                              strategy=strategy, sizing=Sizing(.15), seed=17, order=order,
                              msh_version=version, calculix=ccx and not sheet, controls=controls))
    report = json.loads(result.report_path.read_text())
    assert reopen_report(folder, verify_assets=True).accepted
    data = read_msh_package(result.mesh_path)
    assert data["format_version"] == version
    assert (result.sidecar_path is not None) == (version == "2.2")
    s = report["summary"]
    assert s["hybrid"]["strategy"] == strategy
    assert s["max_carrier_residual_over_h"] <= 1e-7 and s["max_sampled_deviation_over_h"] <= .02
    assert all(b["order"] == order for b in data["blocks"] if b["dimension"])
    if order == 2:
        assert s["high_order"]["certified_cells"] == sum(s["counts"].values())
        assert all(q["det_over_h_dim"]["minimum"] > 0 for family in s["quality"].values() for q in family.values())
    if result.calculix_path:
        assert s["counts"] == s["calculix"]["counts"]
        assert report["verification"]["calculix"]["connectivity_bijection"]
    return report, data


def _compare(base, moved):
    assert base["topology"] == moved["topology"]
    assert base["counts"] == moved["counts"]
    for family, tags in base["quality"].items():
        for tag, quality in tags.items():
            other = moved["quality"][family][tag]
            for metric in ("sj", "sicn", "distortion", "det_over_h_dim"):
                assert np.max(np.abs(np.subtract(quality[metric]["quantiles"], other[metric]["quantiles"]))) < .01


@pytest.mark.gmsh
@pytest.mark.parametrize("case", ["plane", "rim", "periodic"])
@pytest.mark.parametrize("order,version", list(product((1, 2), ("4.1", "2.2"))))
def test_surface_regeneration(gmsh_sdk, tmp_path, case, order, version):
    report, _ = _generate(gmsh_sdk, tmp_path/"base", case, order, version)
    s = report["summary"]
    assert 0 < s["hybrid"]["quad_area_fraction"] <= 1
    assert s["topology"]["euler"]["surfaces"] == {"1": int(case == "plane")}
    if version == "4.1":
        for i, scale in enumerate((.01, 1., 100.)):
            moved, _ = _generate(gmsh_sdk, tmp_path/f"moved{i}", case, order, scale=scale, moved=True)
            _compare(s, moved["summary"])


@pytest.mark.gmsh
@pytest.mark.parametrize("case", [(.15, 0., 1., 6., False), (.7, .3, .85, 6., False),
                                 (.35, .3, .85, 6., True), (.45, 0., 1., 48., False)])
@pytest.mark.parametrize("order", [1, 2])
def test_product_regeneration(gmsh_sdk, tmp_path, case, order):
    report, _ = _generate(gmsh_sdk, tmp_path/"base", case, order, "2.2")
    s = report["summary"]
    assert s["hybrid"]["hex_volume_fraction"] >= .9 and not s["hybrid"]["fallback_reasons"]
    assert report["verification"]["calculix"]["types"] == ["C3D8" if order == 1 else "C3D20"]
    for i, scale in enumerate((.01, 1., 100.)):
        other, _ = _generate(gmsh_sdk, tmp_path/f"moved{i}", case, order, scale=scale, moved=True)
        _compare(s, other["summary"])


@pytest.mark.gmsh
@pytest.mark.parametrize("order", [1, 2])
def test_hole_and_solver_sections(gmsh_sdk, tmp_path, order):
    report, data = _generate(gmsh_sdk, tmp_path/"out", "hole", order, "2.2")
    types = ["C3D8", "C3D6"] if order == 1 else ["C3D20", "C3D15"]
    assert report["verification"]["calculix"]["types"] == types
    assert .9 <= report["summary"]["hybrid"]["hex_volume_fraction"] < 1
    assert report["summary"]["topology"]["euler"]["regions"] == {"1": 0}
    assert len([b for b in data["blocks"] if b["dimension"] == 3]) == 2
    if order == 1:
        # This is a real mixed block. Inverting a prism must break its shared face cycles.
        from caelab_mesher.application.linear_verification import _skin_incidence
        cells = [(b["element_type"], np.array(b["connectivity"])) for b in data["blocks"] if b["dimension"] == 3]
        patches = [np.array(b["connectivity"]) for b in data["blocks"] if b["dimension"] == 2]
        assert _skin_incidence(cells, patches)[0] == 0
        wedge = next(rows for kind, rows in cells if kind == 6)
        wedge[0] = wedge[0, [0, 2, 1, 3, 5, 4]]
        with pytest.raises(ValueError, match="oriented"):
            _skin_incidence(cells, patches)
    text = (tmp_path/"out"/"mesh.inp").read_text()
    for kind in types:
        assert text.count("*ELEMENT, TYPE="+kind+"\n") == 1


@pytest.mark.gmsh
@pytest.mark.parametrize("case", ["pair", "adjacent", "separate", "cone"])
@pytest.mark.parametrize("order", [1, 2])
def test_interface_and_fallback(gmsh_sdk, tmp_path, case, order):
    report, data = _generate(gmsh_sdk, tmp_path/"out", case, order, ccx=case != "cone")
    s = report["summary"]
    h = s["hybrid"]
    assert s["topology"]["interfaces"] == int(case in ("pair", "adjacent"))
    assert all(b["element_type"] != 7 for b in data["blocks"])
    tets = s["counts"].get("tet10" if order == 2 else "tet4", 0)
    assert report["certification"]["optimization"]["stage4"]["tetrahedra_after"] == tets
    if case == "pair":
        assert h["hex_volume_fraction"] == 1 and not h["fallback_reasons"]
    else:
        assert h["fallback_reasons"] and tets
        assert "tet_fallback" in h["region_strategies"].values()
        if case == "separate":
            assert 0 < h["hex_volume_fraction"] < 1
            assert len(report["verification"]["calculix"]["types"]) == 2
        else:
            assert h["hex_volume_fraction"] == 0


@pytest.mark.gmsh
def test_conflicting_traces_and_propagation(gmsh_sdk, tmp_path):
    def controls(*pairs):
        return MeshControls(edge_divisions=tuple(EdgeDivisionControl((tag,), n) for tag, n in pairs))
    first, data = _generate(gmsh_sdk, tmp_path/"first", "pair", 1, controls=controls((1, 6)), ccx=False)
    assert first["summary"]["hybrid"]["hex_volume_fraction"] == 1
    lines = {b["entity_tag"]: len(b["ids"]) for b in data["blocks"] if b["dimension"] == 1}
    assert lines[1] == lines[3] == 6
    other, data = _generate(gmsh_sdk, tmp_path/"other", "pair", 1, controls=controls((1, 6), (3, 5)))
    assert any("divisions" in reason for reason in other["summary"]["hybrid"]["fallback_reasons"].values())
    lines = {b["entity_tag"]: len(b["ids"]) for b in data["blocks"] if b["dimension"] == 1}
    assert (lines[1], lines[3]) == (6, 5)


def test_matching_is_global_and_handles_odd_cycles():
    pairs = np.array([[0, 1], [1, 2], [2, 3], [2, 0]])
    assert _matching(pairs, np.array([.8, .95, .8, .75]), 4).tolist() == [True, False, True, False]


@pytest.mark.gmsh
def test_hanging_skin_and_inverted_elements(gmsh_sdk, tmp_path):
    report, data = _generate(gmsh_sdk, tmp_path/"out", "pair", 1)
    data["witnesses"] = None
    support, options = report["support"], report["options"]
    interface, = set.intersection(*(set(map(abs, shell)) for shell in support["regions"].values()))
    face = next(b for b in data["blocks"] if b["dimension"] == 2 and b["entity_tag"] == interface)
    a, b, c, d = face["connectivity"].pop()
    number = face["ids"].pop()
    data["blocks"].append({**face, "element_type": 2, "ids": [number, 999999],
                           "connectivity": [[a, b, c], [a, c, d]]})
    with pytest.raises(ValueError, match="hanging|skin"):
        verify(data, support, options)
    data["blocks"].pop()
    face["ids"].append(number)
    face["connectivity"].append([a, b, c, d])
    for kind in (3, 5):
        block = next(b for b in data["blocks"] if b["element_type"] == kind)
        block["connectivity"][0][:4] = block["connectivity"][0][:4][::-1]
        with pytest.raises(ValueError):
            verify(data, support, options)
        block["connectivity"][0][:4] = block["connectivity"][0][:4][::-1]


@pytest.mark.gmsh
def test_continuation_corruption(gmsh_sdk, tmp_path):
    _, data = _generate(gmsh_sdk, tmp_path/"out", "single", 2)
    path = tmp_path/"out"/"mesh.inp"
    lines = path.read_text().splitlines()
    i = lines.index("*ELEMENT, TYPE=C3D20")+1
    assert lines[i].endswith(",") and len(lines[i+1].split(",")) == 5
    lines[i+1] = ",".join(reversed(lines[i+1].split(",")))
    path.write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError, match="connectivity"):
        _read_include(path, data)


@pytest.mark.parametrize("dim,strategy", [(2, "hex-dominant"), (3, "quad-dominant")])
def test_invalid_dimension(tmp_path, dim, strategy):
    with pytest.raises(MesherError) as exc:
        mesh(MeshRequest(tmp_path/"missing.step", tmp_path/"out", dimension=dim, strategy=strategy))
    assert exc.value.code == "unsupported_profile"

@pytest.mark.gmsh
@pytest.mark.parametrize("case", ["annulus", "partition"])
@pytest.mark.parametrize("order", [1, 2])
def test_seams_and_split_equivalent_faces(gmsh_sdk, tmp_path, case, order):
    report, _ = _generate(gmsh_sdk, tmp_path/"out", case, order, ccx=False)
    summary = report["summary"]
    assert summary["hybrid"]["hex_volume_fraction"] >= .90
    assert summary["topology"]["euler"]["regions"] == {"1": int(case == "partition")}
    if case == "partition":
        assert summary["topology"]["surfaces"] == 7


@pytest.mark.gmsh
def test_manifest_rejects_false_sweep(gmsh_sdk, tmp_path):
    from caelab_mesher.reports import ReportCompatibilityError, reopen_document

    report, _ = _generate(gmsh_sdk, tmp_path/"out", "adjacent", 1)
    report["summary"]["hybrid"]["hex_volume_fraction"] = 1.
    with pytest.raises(ReportCompatibilityError):
        reopen_document(report, name="report.json", folder=tmp_path/"out")
