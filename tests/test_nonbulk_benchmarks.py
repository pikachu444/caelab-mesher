"""Independent geometry and saved-mesh witnesses for the non-bulk fixtures."""
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher.adapters.msh_writer import read_msh_package
from tools import benchmark_matrix as matrix


def _frame(scale):
    return dict(scale=scale, rotation=(1., -2., 3., .713), shift=(3., -5., 7.))


@pytest.mark.gmsh
@pytest.mark.parametrize("strategy,order,family,scale", [
    ("tri", 1, "tri3", .01), ("quad-dominant", 1, "quad4", 1.),
    ("tri", 2, "tri6", 100.), ("quad-dominant", 2, "quad8", .01),
])
def test_shared_sheet_trace(gmsh_sdk, tmp_path, strategy, order, family, scale):
    path = tmp_path/"panels.brep"
    spec = matrix.parameters("tjunction", [.5]*4)
    matrix.generate(path, "tjunction", spec, **_frame(scale))
    job = matrix._job(path, "tjunction", spec, strategy, order, msh="2.2" if order == 2 else "4.1")
    row = matrix.observe(job)
    assert not row["failed"], row
    assert row["counts"][family] > 0
    witness = row["junction"]
    assert witness["panels"] == 3
    assert witness["nodes"] == order*witness["intervals"]+1

    data = read_msh_package(Path(job["output"])/"mesh.msh")
    trace, = [b for b in data["blocks"] if b["dimension"] == 1 and b["entity_tag"] == witness["seam"]]
    if order == 2:
        # Break only the line's midside correspondence while retaining its inventory.
        a, b = trace["connectivity"][:2]
        a[2], b[2] = b[2], a[2]
        with pytest.raises(ValueError, match="midside"):
            matrix._junction_audit(data, 3, order)
    else:
        nodes = data["nodes"]
        nodes["ids"].append(max(nodes["ids"])+1)
        nodes["coordinates"].append(nodes["coordinates"][nodes["ids"].index(trace["connectivity"][0][0])])
        with pytest.raises(ValueError, match="Duplicate"):
            matrix._junction_audit(data, 3, order)


@pytest.mark.gmsh
@pytest.mark.parametrize("scale", [.01, 1., 100.])
def test_bored_housing_section_and_wall_probes(gmsh_sdk, tmp_path, scale):
    path = tmp_path/"profile.brep"
    spec = matrix.parameters("ribbed_housing", [.5]*4)
    transform = _frame(scale)
    fixture = matrix.generate(path, "ribbed_housing", spec, **transform)
    assert fixture["regions"] == 1
    probes = matrix._wall_probes(spec, **transform)
    edges, minimum = matrix._intervals(path, "ribbed_housing", spec, probes)
    assert len(edges) == 6 and minimum == 3

    t = spec["wall"]
    section = t + 2*t*(.55-t) + t*(.32-t) + .30*.23
    section += (1-math.pi/4)*spec["fillet"]**2 - math.pi*spec["bore"]**2
    gmsh_sdk.initialize(readConfigFiles=False)
    try:
        gmsh_sdk.option.setNumber("General.Terminal", 0)
        model = gmsh_sdk.model
        model.occ.importShapes(str(path))
        model.occ.synchronize()
        region, = model.getEntities(3)
        assert model.occ.getMass(*region)/scale**3 == pytest.approx(section*spec["depth"], rel=1e-8)
        for a, b in np.asarray(probes):
            assert np.linalg.norm(b-a) == pytest.approx(t*scale)
            assert model.isInside(*region, (a+b)/2)
            assert not model.isInside(*region, a-.05*(b-a))
            assert not model.isInside(*region, b+.05*(b-a))
    finally:
        gmsh_sdk.finalize()

    # Audit through-wall connectivity in the saved volume. The campaign
    # reports percentile attainment separately for both orders and methods.
    job = matrix._job(path, "ribbed_housing", spec, "hex-dominant", 1, transform=transform)
    row = matrix.observe(job)
    assert not row["fallback"] and row["hex"] > 0
    assert list(row["topology"]["euler"]["regions"].values()) == [0]
    assert len(row["intervals"]) == 6 and set(row["intervals"].values()) == {3}
    assert len(row["wall_crossings"]) == 3 and min(row["wall_crossings"]) >= 3
    assert row["deviation"] <= .01 and row["carrier"] <= 1e-7
    assert row["measure"] <= .005 and row["minima"]["distortion"] >= .10


@pytest.mark.parametrize("scale", [.01, 1., 100.])
def test_wall_crossings_require_paired_interior_faces(scale):
    # An independent three-cell column. A missing middle cell exposes two skin hits.
    points = [[x, y, z] for z in range(4) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
    probes = [[[.37, .61, 0], [.37, .61, 3]]]
    rotation = Rotation.from_rotvec([.51, -.23, .17]).as_matrix()

    def transform(p):
        return scale*(np.asarray(p) @ rotation.T+[3000, -5000, 7000])

    cells = [list(range(i, i+8)) for i in (0, 4, 8)]
    mesh = {"nodes": {"ids": list(range(16)), "coordinates": transform(points)},
            "blocks": [{"dimension": 3, "element_type": 5, "connectivity": cells}]}
    assert matrix._wall_intervals(mesh, transform(probes)) == [3]
    cells.pop(1)
    with pytest.raises(ValueError, match="wall crossing"):
        matrix._wall_intervals(mesh, transform(probes))
