"""Regenerate curved boundaries in a translated, rotated and rescaled frame."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from caelab_mesher.adapters.msh_writer import read_msh_package
from caelab_mesher.adapters.quadratic_elevation import _face_targets
from tools import benchmark_matrix as matrix


@pytest.mark.parametrize("scale", [.01, 1., 100.])
def test_trimmed_projection_is_local_and_must_reenter_the_face(scale):
    frame = Rotation.from_rotvec([.58, -.4, .31]).as_matrix()
    shift = np.array([-7., 3., 19.])

    def world(points):
        return shift + scale*np.asarray(points) @ frame.T

    class HalfPlane:
        def getClosestPoint(self, dim, tag, points):
            local = (points.reshape(-1, 3)-shift) @ frame / scale
            local[:, 2] = 0.
            return world(local).ravel(), local[:, :2].ravel()

        def isInside(self, dim, tag, uv, parametric):
            return np.count_nonzero(uv[::2] >= 0.)

    chords = world([[.1, .2, .01], [-.001, .25, 0.]])
    centers = world([[.3, .25, 0.], [-.4, .25, 0.]])
    targets = _face_targets(HalfPlane(), 7, chords, incident=lambda i: (centers, .25*scale))
    local = (targets-shift) @ frame / scale
    np.testing.assert_allclose(local[0], [.1, .2, 0.], atol=1e-11)
    assert 0 <= local[1, 0] < .001
    for callback in (None, lambda i: (centers, .0005*scale), lambda i: (centers[1:], scale)):
        with pytest.raises(ValueError, match="outside trimmed CAD face"):
            _face_targets(HalfPlane(), 7, chords, incident=callback)


def _check_sheet(support):
    # The interior sheet is z = .04 + (x²+y²)/2. Its larger principal
    # curvature is 1/sqrt(1+r²) on the regular 7-by-7 interior sample grid.
    v = np.linspace(-.15, .15, 7)
    k = np.median(1/np.sqrt(1 + v[:, None]**2 + v**2))
    cap = .05/(k*np.hypot(.4, .4))
    face, = support["areas"]
    key = f"2:{face}"
    assert support["entity_caps_rel"][key] == pytest.approx(cap, rel=1e-8)
    assert 0 < support["surface_refinements"][-1][key] < cap


def _check_gap(mesh, intervals, spec, scale):
    # Measure all four actual cross-wall chains, independent of their tags.
    points = dict(zip(mesh["nodes"]["ids"], mesh["nodes"]["coordinates"], strict=True))
    spans = []
    for block in mesh["blocks"]:
        if block["dimension"] == 1 and block["entity_tag"] in intervals:
            chords = [np.linalg.norm(np.subtract(points[a], points[b]))/scale
                      for a, b, *_ in block["connectivity"]]
            assert min(chords) > 0
            trace = [points[node] for row in block["connectivity"] for node in row]
            span = pdist(trace).max()/scale
            assert sum(chords) == pytest.approx(span, rel=1e-7)
            spans.append(span)
    expected = ([spec["thickness"]*(1+s*spec["modulation"]) for s in (-1, 1)]*2
                if "thickness" in spec else [1.]*4)
    np.testing.assert_allclose(sorted(spans), sorted(expected), rtol=1e-7, atol=0)


@pytest.mark.gmsh
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("name,strategy", [
    ("sheet", "tri"), ("shell", "hex-dominant"),
    ("channel", "tet"), ("channel", "hex-dominant"),
])
def test_adaptive_regeneration(gmsh_sdk, tmp_path, name, strategy, order):
    vector = [0., 1/11, .5, .5] if name == "channel" else [.5]*4
    spec = matrix.parameters(name, vector)
    base = None
    for index, scale in enumerate((1., .01, 1., 100.)):
        path = tmp_path/f"frame-{index}.brep"
        transform = dict(rotation=(1., 2., 3., .713), shift=(3., -5., 7.)) if index else {}
        matrix.generate(path, name, spec, scale=scale, **transform)
        job = matrix._job(path, name, spec, strategy, order)
        row = matrix.observe(job)
        output = Path(job["output"])
        report = json.loads((output/"report.json").read_text(encoding="utf8"))
        support = report["support"]
        assert not row["failed"], (index, row["failed"], row["misses"])
        assert not row["fallback"] and not support.get("product_rejections")
        assert report["certification"]["deviation_denominator"] == "entity_size_cap"
        assert row["deviation"] <= .01
        if name == "sheet":
            _check_sheet(support)
        else:
            if strategy == "hex-dominant":
                assert row["hex"] == 1
            else:
                assert support["tet_products"]
            package = read_msh_package(output/"mesh.msh")
            if strategy == "tet":
                counts = {str(b["entity_tag"]): len(b["connectivity"])
                          for b in package["blocks"] if b["dimension"] == 1}
                assert support["tet_edge_divisions"] == counts
            _check_gap(package, row["intervals"], spec, scale)
        if base is None:
            base = row
            continue
        drift = matrix.drift(base, row)
        assert not drift, (index, drift)
        for family, entities in base["quality"].items():
            for tag, record in entities.items():
                n = record["count"]
                assert abs(row["quality"][family][tag]["count"]-n) <= max(1, n//50)


@pytest.mark.gmsh
@pytest.mark.parametrize("scale", [.01, 1., 100.])
def test_two_prescribed_transverse_directions(gmsh_sdk, tmp_path, scale):
    path = tmp_path/"square.brep"
    spec = matrix.parameters("channel", [0.]*4)
    matrix.generate(path, "channel", spec, scale=scale,
                    rotation=(2., -3., 4., .52), shift=(4., 8., -2.))
    job = matrix._job(path, "channel", spec, "tet", 1)
    row = matrix.observe(job)
    assert not row["failed"] and not row["fallback"]
    assert len(row["intervals"]) == 8 and set(row["intervals"].values()) == {4}
    report = json.loads((Path(job["output"])/"report.json").read_text(encoding="utf8"))
    assert report["support"]["tet_products"]
    assert not report["support"].get("paired_traces")


@pytest.mark.gmsh
@pytest.mark.parametrize("strategy,order,scale", [
    ("tet", 1, .01), ("tet", 2, 100.),
    ("hex-dominant", 1, 100.), ("hex-dominant", 2, 1.),
])
def test_tapered_gap_with_two_principal_curvatures(gmsh_sdk, tmp_path, strategy, order, scale):
    path = tmp_path/"taper.brep"
    spec = matrix.parameters("shell", [1.]*4)
    matrix.generate(path, "shell", spec, scale=scale,
                    rotation=(.2, .8, -.4, 1.36), shift=(7., -5., -3.))
    job = matrix._job(path, "shell", spec, strategy, order)
    row = matrix.observe(job)
    assert not row["failed"] and not row["fallback"], row["misses"]
    assert row["deviation"] <= .01
    assert row["hex"] == (1. if strategy == "hex-dominant" else 0.)
    _check_gap(read_msh_package(Path(job["output"])/"mesh.msh"), row["intervals"], spec, scale)
