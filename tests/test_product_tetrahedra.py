"""Conformance, intrinsic diagonal choices and signed product subdivisions."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher.reconstruction.linear_quality import cell_measures, element_quality
from caelab_mesher.reconstruction.mesh_complex import _complex
from caelab_mesher.reconstruction.product_tetrahedra import body_centred_split


def _pair():
    points = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                       (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
                       (2, 0, 0), (2, 1, 0), (2, 0, 1), (2, 1, 1),
                       (.5, .5, .5), (1.5, .5, .5), (1, .5, 0)])
    bricks = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [1, 8, 9, 2, 5, 10, 11, 6]])
    patches = {
        3: np.array([[0, 3, 2, 1], [1, 2, 9, 8]]),
        7: np.array([[4, 5, 6, 7], [5, 10, 11, 6]]),
        9: np.array([[0, 1, 5, 4], [1, 8, 10, 5]]),
        12: np.array([[2, 3, 7, 6], [9, 2, 6, 11]]),
        19: np.array([[3, 0, 4, 7]]),
        25: np.array([[8, 9, 11, 10]]),
    }
    return points, bricks, patches, [12, 13]


@pytest.mark.parametrize("splits", [{}, {(1, 2): 14}])
def test_body_centres_share_face_and_boundary_edge_star(splits):
    xyz, bricks, patches, centers = _pair()
    cells, skin = body_centred_split(xyz, bricks, patches, centers, splits)
    _complex(cells, np.vstack(list(skin.values())), require_connected=True)
    assert cell_measures("tet4", xyz[cells]).sum() == pytest.approx(2.)
    assert len(cells) == 24+3*len(splits)
    across = cells[np.isin(cells, centers).sum(axis=1) == 2]
    assert len(across) == 4+len(splits)
    if splits:
        assert not np.any((cells == 1).any(axis=1) & (cells == 2).any(axis=1))
        assert (skin[3] == 14).sum() == 4
    else:
        np.testing.assert_allclose(element_quality("tet4", xyz[across]).sj, 2/3)


@pytest.mark.parametrize("shear", [0., .24])
def test_intrinsic_boundary_diagonal_and_cad_orientation(shear):
    xyz, bricks, patches, centers = _pair()
    xyz[:, 0] += shear*xyz[:, 1]
    # One CAD patch has the opposite orientation to the exterior.
    patches[7] = np.roll(patches[7][:, ::-1], 1, axis=1)
    cells, skin = body_centred_split(xyz, bricks, patches, centers, {})
    diagonal = set(skin[7][0]) & set(skin[7][1])
    assert diagonal == ({5, 7} if shear else {4, 6})
    _complex(cells, np.vstack([rows[:, ::-1] if tag == 7 else rows
                               for tag, rows in skin.items()]), require_connected=True)
    rotation = Rotation.random(random_state=208)
    for scale in (.01, 1., 100.):
        moved = scale*(rotation.apply(xyz)+[1271., -2898., 3674.])
        actual, faces = body_centred_split(moved, bricks, patches, centers, {})
        np.testing.assert_array_equal(actual, cells)
        for tag, triangles in skin.items():
            np.testing.assert_array_equal(faces[tag], triangles)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "crossing", "fold", "orientation", "orphan"])
def test_invalid_product_never_reoriented_or_ignored(defect):
    xyz, bricks, patches, centers = _pair()
    if defect == "missing":
        patches.pop(9)
    elif defect == "duplicate":
        patches[29] = patches[3]
    elif defect == "crossing":
        patches[9][0, [0, 1]] = patches[9][0, [1, 0]]
    elif defect == "fold":
        xyz[12] = xyz[0]
    elif defect == "orientation":
        bricks[1] = bricks[1, [3, 2, 1, 0, 7, 6, 5, 4]]
    with pytest.raises(ValueError):
        body_centred_split(xyz, bricks, patches, centers, {(0, 6): 14} if defect == "orphan" else {})
