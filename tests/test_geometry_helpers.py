from __future__ import annotations

import math

import numpy as np
import pytest

from caelab_mesher.adapters import surface_tet
from caelab_mesher.adapters.calculix_blocks import _CCX, ccx_element_block, ccx_node_block, format_real
from caelab_mesher.errors import PrepError
from caelab_mesher.reconstruction.edge_partition import (interval_fractions, native_edge_index,
                                                         seed_parameters, vector)
from caelab_mesher.reconstruction.surface_geometry import convert_face_quads
from caelab_mesher.reconstruction.tet_quality import quality_values

REGULAR = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
CUBE_NODES = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
# Outward oriented cube skin, nodes 1-based.
CUBE_TRIANGLES = [(1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8), (1, 2, 6), (1, 6, 5),
                  (2, 3, 7), (2, 7, 6), (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8)]


def regular_tet():
    a, b, c, d = map(np.asarray, REGULAR)
    if np.dot(b - a, np.cross(c - a, d - a)) < 0:
        return [REGULAR[0], REGULAR[2], REGULAR[1], REGULAR[3]]
    return REGULAR


def surface_msh(triangles, nodes=CUBE_NODES):
    lines = ["$MeshFormat", "4.1 0 8", "$EndMeshFormat", "$Nodes", f"1 {len(nodes)} 1 {len(nodes)}",
             f"2 1 0 {len(nodes)}", *map(str, range(1, len(nodes) + 1)),
             *(" ".join(map(str, p)) for p in nodes), "$EndNodes", "$Elements",
             f"1 {len(triangles)} 1 {len(triangles)}", f"2 1 2 {len(triangles)}",
             *(f"{i} {a} {b} {c}" for i, (a, b, c) in enumerate(triangles, 1)), "$EndElements"]
    return "\n".join(lines) + "\n"


def test_tetra_metrics_regular_and_inverted():
    metrics = surface_tet.tetra_metrics(regular_tet())
    assert metrics["problem"] is None
    assert metrics["corner_scaled_jacobian"] == pytest.approx(1.0)
    assert metrics["edge_aspect_ratio"] == pytest.approx(1.0)
    a, b, c, d = regular_tet()
    inverted = surface_tet.tetra_metrics([a, c, b, d])
    assert inverted["problem"] == "inverted_tetrahedron" and inverted["signed_volume"] < 0
    assert surface_tet.tetra_metrics([a, a, b, c])["problem"] == "zero_length_edge"
    flat = surface_tet.tetra_metrics([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
    assert flat["problem"] == "degenerate_tetrahedron"
    with pytest.raises(PrepError):
        surface_tet.tetra_metrics(REGULAR[:3])


def test_load_closed_cube(tmp_path):
    path = tmp_path / "cube.msh"
    path.write_text(surface_msh(CUBE_TRIANGLES))
    surface = surface_tet.load_closed_surface(path, length_unit="mm")
    assert surface.signed_volume == pytest.approx(1.0)
    assert surface.node_ids == tuple(range(1, 9)) and len(surface.triangles) == 12


@pytest.mark.parametrize("triangles,code", [
    ([tuple(reversed(t)) for t in CUBE_TRIANGLES], "inward_surface"),
    (CUBE_TRIANGLES[:-1], "open_surface"),
    (CUBE_TRIANGLES[:-1] + [(4, 8, 5)], "inconsistent_orientation"),
])
def test_rejects_bad_surfaces(tmp_path, triangles, code):
    path = tmp_path / "bad.msh"
    path.write_text(surface_msh(triangles))
    with pytest.raises(PrepError) as raised:
        surface_tet.load_closed_surface(path, length_unit="mm")
    assert raised.value.code == code


def test_self_intersection_detected():
    coords = {i: p for i, p in enumerate([(0, 0, 0), (2, 0, 0), (0, 2, 0), (.5, .5, -1), (.5, .5, 1), (1.5, 1.5, 0)])}
    exact = {i: surface_tet._fraction_point(p) for i, p in coords.items()}
    with pytest.raises(PrepError) as raised:
        surface_tet._check_intersections([(0, 1, 2), (3, 4, 5)], coords, exact, [10, 11])
    assert raised.value.details["triangle_ids"] == [10, 11]
    # Neighbours sharing an edge or a vertex only are accepted.
    surface_tet._check_intersections([(0, 1, 2), (1, 0, 3)], coords, exact, [1, 2])
    surface_tet._check_intersections([(0, 1, 2), (2, 4, 5)], coords, exact, [1, 2])


def test_smoothing_keeps_boundary_and_validity():
    nodes = {1: (0, 0, 0), 2: (1, 0, 0), 3: (0, 1, 0), 4: (0, 0, 1), 5: (.6, .6, .6)}
    # Four tetrahedra around interior-ish node 5 inside the corner tetrahedron.
    tets = [(1, 2, 3, 5), (1, 2, 5, 4), (1, 5, 3, 4), (2, 3, 4, 5)]
    tets = [t if surface_tet.tetra_metrics([nodes[n] for n in t])["signed_volume"] > 0 else (t[0], t[2], t[1], t[3])
            for t in tets]
    moved, report = surface_tet.smooth_tet4(list(nodes), list(nodes.values()), tets, [1, 2, 3, 4])
    assert moved[:4] == [nodes[i] for i in (1, 2, 3, 4)]
    assert report["method"] == "interior_laplacian"
    after = dict(zip(nodes, moved))
    assert all(surface_tet.tetra_metrics([after[n] for n in t])["signed_volume"] > 0 for t in tets)


def test_tet_quality_measure():
    points = np.array(regular_tet(), float)
    flat = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (.3, .3, 1e-9)])
    values = quality_values(np.vstack([points, flat]), [[0, 1, 2, 3], [4, 5, 6, 7], [0, 2, 1, 3]])
    assert values[0] == pytest.approx(1.0)
    assert 0 < values[1] < 1e-6
    assert values[2] == pytest.approx(-1.0)


def test_calculix_blocks():
    assert _CCX[4, 3, 1, 4] == "C3D4" and _CCX[5, 3, 1, 8] == "C3D8" and _CCX[6, 3, 1, 6] == "C3D6"
    assert format_real(0.1) == "0.1"
    long = -1.2345678901234567e-05
    assert len(format_real(long)) <= 20 and float(format_real(long)) == pytest.approx(long, rel=1e-12)
    xyz = np.array([[0.1, -2.5, 1e-300], [long, 3.0, 1 / 3]])
    text, parsed = ccx_node_block(np.array([1, 2]), xyz, spaces=False)
    lines = text.splitlines()
    assert lines[0].split(",")[0] == "1" and all(len(f) <= 20 for f in lines[1].split(","))
    assert np.allclose(parsed, xyz, rtol=1e-12, atol=0)
    elements = ccx_element_block(np.array([7]), np.array([[1, 2, 3, 4]]), spaces=True)
    assert elements == "7, 1, 2, 3, 4\n"
    twenty = ccx_element_block(np.array([1]), np.arange(1, 21).reshape(1, 20))
    first, second = twenty.splitlines()
    assert len(first.split(",")) == 17 and first.endswith(",") and second == "16,17,18,19,20"
    with pytest.raises(ValueError):
        ccx_node_block(np.array([0]), xyz[:1])
    with pytest.raises(ValueError):
        ccx_node_block(np.array([1]), [[math.nan, 0, 0]])


class Line:
    """Minimal stand-in for a Netgen OCC edge with a nonuniform parameterization."""

    parameter_interval = (0.0, 1.0)

    def Value(self, t):
        return (10.0 * t * t, 0.0, 0.0)


class Segment:
    def __init__(self, edgenr):
        self.edgenr = edgenr


def test_edge_seeding_uses_arc_length():
    values = seed_parameters(Line(), 5, 1.0)
    # x = 10 t^2: arc-length quarter points at t = sqrt(0.25), sqrt(0.5), ...
    assert np.allclose(values, np.sqrt([.25, .5, .75]), atol=1e-6)
    biased = interval_fractions(4, 4.0)
    steps = np.diff(biased)
    assert steps[-1] / steps[0] == pytest.approx(4.0) and biased[-1] == 1.0
    assert len(seed_parameters(Line(), 2)) == 0
    assert native_edge_index(None, Segment(3)) == 2
    assert vector((1, 2, 3)).tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError):
        seed_parameters(Line(), 1)


def test_triangle_pairs_become_quads():
    points = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)], float)
    triangles = np.array([(0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2)])
    xyz, tri, quads, diagnostic = convert_face_quads(points, triangles, np.zeros((6, 2)), None, set(),
                                                     target_size=1.0, mode="quad-dom")
    assert np.array_equal(xyz, points) and len(tri) == 0 and len(quads) == 2
    for quad in quads:
        p = points[quad]
        assert np.cross(p[1] - p[0], p[2] - p[1])[2] > 0  # same orientation as the triangles
    assert diagnostic["quads"] == 2 and diagnostic["minimum_quad_scaled_jacobian"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        convert_face_quads(points, triangles, None, None, set(), target_size=1.0, mode="tri-only")
