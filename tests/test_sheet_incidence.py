"""Contacts on a free CAD skin must coincide with its imprinted topology."""
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher.adapters.gmsh_linear import _chart


@pytest.mark.gmsh
@pytest.mark.parametrize("scale", [.01, 1., 100.])
@pytest.mark.parametrize("case, error", [
    ("folded", None),
    ("corner", None),
    ("crossing", "unimprinted"),
    ("touch", "unimprinted"),
    ("overlap", "Overlapping"),
    ("duplicate", "Disconnected"),
    ("concave", "convex"),
])
def test_free_sheet_contacts(case, error, scale):
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        model = gmsh.model
        model.add("panels")
        occ = model.occ
        rotation = Rotation.from_rotvec([.7, -.3, 1.2])
        vertices, edges = {}, {}

        def panel(corners):
            for corner in corners:
                if corner not in vertices:
                    p = scale*(rotation.apply(corner)+[11, -7, 2])
                    vertices[corner] = occ.addPoint(*p)
            loop = []
            for a, b in zip(corners, corners[1:]+corners[:1]):
                u, v = vertices[a], vertices[b]
                if (u, v) not in edges:
                    edges[u, v] = occ.addLine(u, v)
                    edges[v, u] = -edges[u, v]
                loop.append(edges[u, v])
            occ.addPlaneSurface([occ.addCurveLoop(loop)])

        base = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        if case == "concave":
            base.insert(3, (.5, .5, 0))
        panel(base)
        if case == "duplicate":
            vertices.clear()  # Same geometry, distinct CAD vertices and edge.
        if case == "corner":
            panel([(1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0)])
            panel([(0, 1, 0), (1, 1, 0), (1, 2, 0), (0, 2, 0)])
        elif case == "overlap":
            panel([(1, 0, 0), (1, 1, 0), (.2, 1, 0), (.2, 0, 0)])
        else:
            panel([(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)])
            if case in ("folded", "crossing", "touch"):
                # A third panel can intersect the first away from both hinges.
                z = {"folded": .4, "crossing": -.2, "touch": 0.}[case]
                panel([(1, 0, 1), (1, 1, 1), (.2, 1, z), (.2, 0, z)])
        occ.synchronize()
        sizing = {"deviation_over_h": .01, "h_max_rel": .15}
        if error:
            with pytest.raises(ValueError, match=error):
                _chart(model, 2, sizing)
        else:
            _, _, support, _ = _chart(model, 2, sizing)
            assert len(support["trims"]) == 3
    finally:
        gmsh.finalize()
