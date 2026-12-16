"""Exact division counts for linked traces and the compound-path solver."""
from itertools import permutations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher.reconstruction.sweep_topology import Product, Wall, divisions


def _products():
    first = Product((1,), (2,), (
        Wall(3, (1,), (-2,), (5,), (-6,)),
        Wall(4, (-2,), (3,), (6,), (7,)),
    ), (), matches=((3, -4),))
    second = Product((5,), (6,), (Wall(7, (-4,), (8,), (9,), (10,)),), ())
    return first, second


@pytest.mark.parametrize("fixed", [{}, {1: 2, 8: 2}, {5: 12, 9: 3}])
def test_equal_edge_solution_matches_integer_program(fixed):
    # An independent split path forces the general solver without changing
    # the optimum of the other components.
    split = Product((8,), (9,), (Wall(10, (11, -12), (13,), (14,), (15,)),), ())
    rng = np.random.default_rng(184)
    for _ in range(4):
        lengths = {edge: rng.uniform(.001, 1.) for edge in range(1, 16)}
        caps = {edge: rng.uniform(.02, .4) for edge in lengths}
        reference = divisions((*_products(), split), lengths, caps, fixed)
        assert reference[11]+reference[12] == reference[13]
        expected = {edge: reference[edge] for edge in range(1, 11)}
        for order in permutations(_products()):
            assert divisions(order, lengths, caps, fixed) == expected


def test_incompatible_transitive_prescriptions():
    sizes = dict.fromkeys(range(1, 11), 1.)
    with pytest.raises(ValueError, match="Incompatible prescribed divisions"):
        divisions(_products(), sizes, sizes, {1: 3, 8: 4})


@pytest.mark.parametrize("scale", [.01, 1., 100.])
def test_metric_lengths_and_even_ties_in_moved_frames(scale):
    directions = Rotation.random(10, random_state=18).as_matrix()[:, 0]
    vectors = directions * np.array([2, 3, 2, 3, 4.5, 1, 3, 5.5, .4, .1])[:, None]
    rotation = Rotation.from_rotvec([.3, -.6, 1.2])
    origin = np.array([1000., -2000., 3000.])*scale
    moved = scale*rotation.apply(vectors)+origin
    lengths = dict(enumerate(np.linalg.norm(moved-origin, axis=1), 1))
    counts = divisions(_products(), lengths, dict.fromkeys(lengths, scale), {})
    assert counts == {**dict.fromkeys((1, 2, 3, 4, 8), 6),
                      **dict.fromkeys((5, 6, 7), 4), **dict.fromkeys((9, 10), 1)}
