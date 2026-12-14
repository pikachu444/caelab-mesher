"""Native kernels agree with the NumPy reference paths (skipped when not built)."""
from __future__ import annotations

import numpy as np
import pytest

from caelab_mesher.adapters.gmsh_quality import _CORNERS, _TET, _numpy_corner_jacobians


def random_tets(count, seed=4):
    rng = np.random.default_rng(seed)
    base = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], float)
    return np.ascontiguousarray(base + rng.normal(scale=.2, size=(count, 4, 3)))


def test_version_symbol(native_library):
    from caelab_mesher.reconstruction.native._loader import native_version
    import caelab_mesher

    assert native_version() == caelab_mesher.__version__
    exported = ("caelab_corner_scores", "caelab_facet_pairs", "caelab_int_rows", "caelab_real_rows",
                "caelab_size_field_create", "caelab_size_field_query", "caelab_size_field_destroy",
                "caelab_tet_penalty")
    for name in exported:
        assert hasattr(native_library, name), name


def test_corner_scores_match_numpy(native_library):
    from caelab_mesher.reconstruction.native.corner_scores import corner_scores

    points = random_tets(2000)
    native = corner_scores(points, _CORNERS[_TET])
    assert native is not None
    assert np.allclose(native, _numpy_corner_jacobians(points, _TET), atol=1e-12)


def test_numeric_rows_round_trip(native_library):
    from caelab_mesher.reconstruction.native.numeric_rows import format_rows

    ids = np.arange(1, 6)
    text = format_rows(ids, np.arange(20).reshape(5, 4), spaces=True)
    assert text.splitlines()[1] == "2, 4, 5, 6, 7"
    values = np.random.default_rng(1).normal(scale=1e3, size=(5, 3))
    text = format_rows(ids, values, spaces=False)
    parsed = np.array([[float(v) for v in line.split(",")[1:]] for line in text.splitlines()])
    assert np.array_equal(parsed, values)


def test_tet_penalty_gradient(native_library):
    from caelab_mesher.reconstruction.native.tet_penalty import assembled_penalty

    points = random_tets(1, seed=9)[0] * [1, 1, .05]  # flattened: below the quality targets
    cells = np.array([[0, 1, 2, 3]])
    if np.linalg.det(points[1:] - points[0]) < 0:
        cells = cells[:, [0, 2, 1, 3]]
    loss, grad = assembled_penalty(points, cells, .3, .3)
    assert np.isfinite(loss) and loss > 0
    step = 1e-7
    for node, axis in ((0, 2), (3, 2), (1, 0)):
        moved = points.copy()
        moved[node, axis] += step
        assert (assembled_penalty(moved, cells, .3, .3)[0] - loss) / step == pytest.approx(grad[node, axis], rel=1e-3, abs=1e-6)
    with pytest.raises(ValueError):
        assembled_penalty(points, cells, 0., .3)
