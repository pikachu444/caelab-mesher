"""Incidence, transactions, and compatibility of the four fixed-skin callers."""
from copy import deepcopy
import json
from time import monotonic

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher.reconstruction.mesh_complex import (
    TetComplex, _FACES, _oriented_boundary, _shell, color_disjoint_cavities,
)
from caelab_mesher.reconstruction.tet_edge_ring_repair import repair_edge_rings
from caelab_mesher.reconstruction.tet_face_repair import repair_two_to_three
from caelab_mesher.reconstruction.tet_star_fill import fill_edge_stars
from caelab_mesher.reconstruction.tet_topology_repair import repair_three_to_two


def ring(n, height=1.):
    angle = np.arange(n)*2*np.pi/n
    xyz = np.vstack(([0, 0, -height], [0, 0, height], np.c_[np.cos(angle), np.sin(angle), angle*0]))
    cells = np.array([(0, 1, i+2, (i+1) % n+2) for i in range(n)])
    return xyz, cells


def state(m):
    return deepcopy((m.revision, m.points.tobytes(), m.tetrahedra.tobytes(), m.region_ids.tobytes(),
                     m.vertex_stars, m.edge_links, m.face_incidence, m.region_skins, m.cell_index))


def test_material_interface_and_disconnected_regions():
    p, t = ring(3)
    cells = TetComplex(p, t).propose_flip_3_to_2((0, 1)).add_cells
    mesh = TetComplex(np.vstack((p, p+4)), np.vstack((cells, cells+5)), [7, 8, 7, 7])
    key = (2, 3, 4)
    assert mesh.interface_faces == {key}
    assert mesh.region_skins[7][key] == -mesh.region_skins[8][key]
    assert len(mesh.boundary_faces) == 12
    assert mesh.propose_flip_2_to_3(key) is None
    assert mesh.propose_interior_vertex_insertion([0, 1], [0, 0, 0]) is None
    before = state(mesh)
    with pytest.raises(ValueError):
        mesh.apply_transaction([0, 1], t, add_region_ids=[7, 7, 8])
    with pytest.raises(ValueError):
        mesh.apply_transaction([0, 1], cells, add_region_ids=[8, 7])
    assert state(mesh) == before
    # A legal change next door also preserves material labels on compacted rows.
    mesh.propose_flip_2_to_3((7, 8, 9)).apply(mesh)
    mesh.propose_flip_3_to_2((5, 6)).apply(mesh)
    assert mesh.region_ids.tolist() == [7, 8, 7, 7]
    assert mesh.region_skins == before[-2]


def test_validation_rejects_wrong_orientation_nonmanifold_and_duplicates():
    p, t = ring(4)
    for invalid in (np.vstack((t, t[0])), t[:, [0, 1, 3, 2]], t[::2]):
        with pytest.raises(ValueError):
            TetComplex(p, invalid)
    with pytest.raises(ValueError, match="outward"):
        TetComplex(p, t, boundary_faces=_shell(t)[:, ::-1])
    with pytest.raises(ValueError, match="oriented"):
        TetComplex(p, np.vstack((t[0], t[1, [1, 0, 2, 3]])), allow_tangled=True)
    with pytest.raises(ValueError):
        TetComplex(p, t, locked_faces=[(0, 2, 4)])


@pytest.mark.parametrize("degree,count", [(3, 1), (4, 2), (5, 5), (6, 14), (7, 42)])
def test_all_closed_link_templates(degree, count):
    p, t = ring(degree)
    mesh = TetComplex(p, t)
    proposals = mesh.propose_edge_ring_retriangulation((1, 0))
    assert len(proposals) == count
    assert len({frozenset(tuple(sorted(row)) for row in op.add_cells) for op in proposals}) == count
    if degree == 4:
        assert len(mesh.propose_flip_4_to_4((0, 1))) == 2
    for op in proposals:
        trial = TetComplex(p, t)
        op.apply(trial)
        assert len(trial.tetrahedra) == 2*(degree-2)
        assert _oriented_boundary(trial.tetrahedra) == _oriented_boundary(t)
        assert (0, 1) not in trial.edge_links
        rebuilt = TetComplex(p, trial.tetrahedra)
        assert state(trial)[1:] == state(rebuilt)[1:]
    if degree == 3:
        mesh.propose_flip_3_to_2((0, 1)).apply(mesh)
        mesh.propose_flip_2_to_3((2, 3, 4)).apply(mesh)
        np.testing.assert_array_equal(mesh.tetrahedra, t)
        assert mesh.revision == 2
        with pytest.raises(ValueError, match="Stale"):
            proposals[0].apply(mesh)


def test_steiner_and_atomic_rollback():
    p, t = ring(4)
    mesh = TetComplex(p, t, reference_points=p)
    assert mesh.propose_interior_vertex_insertion(range(4), [3, 0, 0]) is None
    proposal = mesh.propose_interior_vertex_insertion(range(4), [0, 0, 0])
    proposal.apply(mesh)
    assert len(mesh.vertex_stars[6]) == 8
    assert mesh.reference_points.shape == mesh.points.shape == (7, 3)
    assert mesh.boundary_faces == _oriented_boundary(t)
    saved = state(mesh)
    poll = iter([False, True])
    for args, kwargs, error in [
        (([0], np.repeat(mesh.tetrahedra[:1], 2, axis=0)), {}, ValueError),
        (([0], mesh.tetrahedra[1:2]), {}, ValueError),
        ((), {"moved_nodes": {6: [3, 0, 0]}}, ValueError),
        ((), {"moved_nodes": {6: [np.nan]*3}}, ValueError),
        ((), {"moved_nodes": {0: [.01]*3}}, ValueError),
        ((), {"moved_nodes": {6: [.01]*3}, "cancel": lambda: next(poll)}, InterruptedError),
        ((), {"moved_nodes": {6: [.01]*3}, "cancel": lambda: True}, InterruptedError),
    ]:
        with pytest.raises(error):
            mesh.apply_transaction(*args, **kwargs)
        assert state(mesh) == saved
    for lock in (dict(locked_edges=[(0, 1)]), dict(locked_faces=[(0, 1, 2)])):
        locked = TetComplex(p, t, **lock)
        before = state(locked)
        assert not locked.propose_flip_4_to_4((0, 1))
        with pytest.raises(ValueError):
            proposal.apply(locked)
        assert state(locked) == before


def test_coloring_uses_stars_and_stable_keys_across_frames():
    p, t = ring(6)
    p, t = np.vstack((p, p+5)), np.vstack((t, t+8))
    r = Rotation.from_rotvec([.41, -.27, .83]).as_matrix()
    for xyz in (p, .01*p @ r + 300, 100*p @ r - 5e4):
        mesh = TetComplex(xyz, t)
        items = [mesh.cavity([i], (-.2, 1), (i,)) for i in (3, 6, 0, 7)]
        result = color_disjoint_cavities(items)
        assert result == mesh.color_disjoint_cavities(reversed(items))
        assert [[c.stable_key for c in batch] for batch in result] == [[(0,), (6,)], [(3,), (7,)]]
        for a, b in result:
            assert set(a.cells).isdisjoint(b.cells) and set(a.nodes).isdisjoint(b.nodes)


@pytest.mark.parametrize("operation,n,height,floor", [
    (repair_three_to_two, 3, 2., .3), (repair_two_to_three, 3, .4, .33),
    (repair_edge_rings, 4, 2., .3),
])
def test_legacy_flip_admission_and_budget(operation, n, height, floor):
    p, t = ring(n, height)
    if operation is repair_two_to_three:
        t = TetComplex(p, t).propose_flip_3_to_2((0, 1)).add_cells
    original = t.copy()
    skin = _shell(t)
    unchanged, skipped = operation(p, t, skin, minimum_sj=floor, max_flips=0)
    np.testing.assert_array_equal(unchanged, original)
    result, stats = operation(p, t, skin, minimum_sj=floor)
    np.testing.assert_array_equal(t, original)
    assert _oriented_boundary(result) == _oriented_boundary(t)
    assert stats["below_after"] == 0 < skipped["below_after"]
    assert len(stats["changes"]) == 1
    assert stats["volume_before"] == pytest.approx(stats["volume_after"])
    json.dumps(stats, allow_nan=False)


def test_legacy_star_insertion_and_expiry():
    p, t = ring(4, 1.1)
    p[:2, :2] = p[2, :2]*.999
    xyz, cells, stats = fill_edge_stars(p, t, _shell(t), deadline=monotonic()+10)
    assert len(xyz) == len(p)+1 and stats["insertions"] == 1 and stats["below_after"] == 0
    np.testing.assert_array_equal(xyz[:-1], p)
    assert _oriented_boundary(cells) == _oriented_boundary(t)
    assert fill_edge_stars(p, t, _shell(t), deadline=monotonic()-1)[2]["expired"]
    json.dumps(stats, allow_nan=False)
