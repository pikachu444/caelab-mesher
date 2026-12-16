"""The fast hull must return the same binary64 extrema as the exact net."""
from dataclasses import fields

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher.reconstruction import high_order_quality as quality


@pytest.mark.parametrize("family", ["tet10", "wedge15", "hex20", "hex27"])
def test_extrema_match_integer_net_under_similarities(family, monkeypatch):
    rng = np.random.default_rng(3417)
    nodes = quality.reference_nodes(family)
    points = np.broadcast_to(nodes, (12, *nodes.shape)).copy()
    points[1:5] += rng.normal(size=points[1:5].shape)*.012
    points[5:8] += rng.normal(size=points[5:8].shape)*np.finfo(float).eps
    points[8:, :, 0] *= 1 + .02*nodes[:, 1]
    points[9:, :, 1] *= 1 - .03*nodes[:, 2]
    points[10:, :, 2] += .032*nodes[:, 0]**2
    points[11, 0, 2] = np.nextafter(points[11, 0, 2], np.inf)
    rotations = Rotation.random(len(points), random_state=rng).as_matrix()
    shifts = rng.normal(size=(len(points), 1, 3))
    shifts[1] *= 1000
    samples = [points, *(s*(points @ rotations + shifts) for s in (.01, 1., 100.))]
    for p in samples:
        observed = quality.element_quality(family, p)
        assert observed.certified_positive.all()
        with monkeypatch.context() as context:
            context.setattr(quality, "_positive_hull", lambda *_: None)
            reference = quality.element_quality(family, p)
        for field in fields(observed):
            np.testing.assert_array_equal(getattr(observed, field.name), getattr(reference, field.name))
    assert quality._positive_hull(family, samples[-1]) is not None


@pytest.mark.parametrize("family", ["tet10", "wedge15", "hex20", "hex27"])
def test_extrema_revert_to_exact_net_on_uncertain_sign_or_range(family):
    nodes = quality.reference_nodes(family)
    curved = nodes.copy()
    curved[:, 0] += (.6 if family.startswith("hex") else -.52)*curved[:, 0]**2
    assert quality._positive_hull(family, np.stack([nodes, curved])) is None
    assert quality.element_quality(family, [nodes, curved]).status.tolist() == ["positive", "invalid"]
    assert quality._positive_hull(family, nodes[None]*2.**200) is None
    tiny = nodes.copy()
    tiny[0, 0] = np.nextafter(0., 1.)
    assert quality._positive_hull(family, tiny[None]) is None
