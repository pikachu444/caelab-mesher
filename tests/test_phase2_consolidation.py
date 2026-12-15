"""Frozen Phase 2 decisions, transport laws and compatibility dispatch."""
from importlib.util import find_spec, module_from_spec
import json
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from caelab_mesher import pipeline
from caelab_mesher.adapters import axisymmetric_blocks, gmsh_worker
from caelab_mesher.adapters.gmsh_backend import GmshBackend
from caelab_mesher.adapters.industrial import industrial_ruled, pipeline as industrial
from caelab_mesher.adapters.tet_cavity_repair import repair_tet_stars
from caelab_mesher.application import pyramid_free
from caelab_mesher.errors import MesherError
from caelab_mesher.reconstruction.mesh_complex import TetComplex, _oriented_boundary, _shell
from caelab_mesher.reconstruction.tet_batch_repair import batch_proposal
from caelab_mesher.reconstruction.tet_complex_repair import PairedPatch, bisect_rows
from caelab_mesher.reconstruction.tet_edge_ring_repair import repair_edge_rings
from caelab_mesher.reconstruction.tet_face_repair import repair_two_to_three
from caelab_mesher.reconstruction.tet_joint_repair import CadChart, _penalty, _trial, repair_joint_stars
from caelab_mesher.reconstruction.tet_seed_repair import (
    apply_edge_retry_plan, diagnose_seed_boundary, fixed_facet_sicn_bounds,
    measure_curve_discretization, plan_boundary_edge_retry,
)
from caelab_mesher.reconstruction.tet_seed_smoothing import (
    _star_position, repair_seed_interior, tet_corner_quality, tet_quality,
)
from caelab_mesher.reconstruction.tet_tolerance_repair import repair_tet_boundary_tolerance
from caelab_mesher.reconstruction.tet_topology_repair import repair_three_to_two
from test_mesh_complex import ring, state
from test_tet_optimizer import star


@pytest.fixture(params=[None, .01, 1., 100.], ids=["original", "small", "rigid", "large"])
def frame(request):
    if request.param is None:
        return 1., np.eye(3), np.zeros(3)
    return (request.param, Rotation.from_rotvec([-.7, .31, .94]).as_matrix(),
            np.array([1e4, -2e4, 3e4]))


class VolumeMesh:
    """Non-contiguous tags, reverse read order and a deliberately overbroad volume list."""
    def __init__(self, points, cells):
        self.xyz = points.copy()
        self.cells = cells
        self.tags = 11+7*np.arange(len(points))
        self.moves = []

    def getNodes(self, *args):
        return self.tags[::-1], self.xyz[::-1].ravel(), []

    def getElementsByType(self, kind):
        assert kind == 4
        return [], self.tags[self.cells].ravel()

    def setNode(self, tag, position, uv):
        assert not uv
        node = int(np.searchsorted(self.tags, tag))
        self.moves.append(node)
        self.xyz[node] = position


def test_frozen_signed_samples_and_gradient():
    p = np.vstack((np.zeros(3), np.eye(3)))
    cases = np.array([p, p[[1, 0, 2, 3]], p[[0, 0, 2, 3]], np.zeros_like(p),
                      np.full_like(p, np.nan), [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]])
    q = np.sqrt(2/3)
    expected = np.array([[1, .5, .5, .5, q], [-.5, -1, -.5, -.5, -q],
                         [-1, -1, 0, 0, 0], [-1]*5, [-1]*5, [0]*5])
    np.testing.assert_allclose(tet_corner_quality(cases), expected, atol=1e-15)
    np.testing.assert_allclose(tet_quality(cases), np.c_[expected[:, :4].min(1), expected[:, 4]], atol=1e-15)
    assert tet_quality(cases[:0]).shape == (0, 2)
    assert tet_corner_quality(cases[:0]).shape == (0, 5)
    assert fixed_facet_sicn_bounds(p, [[0, 1, 2], [0, 0, 2]]) == pytest.approx([.9065084377558866, 0.])
    target = np.array([[.61]*4+[.9], [.7]*4+[.95]])
    x = cases[:2].copy()
    _, grad = _penalty(x, target)
    delta = np.arange(x.size).reshape(x.shape)**2 / x.size**2
    step = 1e-6
    numeric = (_penalty(x+step*delta, target)[0]-_penalty(x-step*delta, target)[0])/(2*step)
    assert (grad*delta).sum() == pytest.approx(numeric, abs=1e-8)


@pytest.mark.parametrize("operation,n,height,floor", [
    (repair_three_to_two, 3, 2., .3), (repair_two_to_three, 3, .4, .33),
    (repair_edge_rings, 4, 2., .3),
])
def test_frozen_topology_passes(frame, operation, n, height, floor):
    scale, rotation, shift = frame
    p, cells = ring(n, height)
    if operation is repair_two_to_three:
        cells = TetComplex(p, cells).propose_flip_3_to_2((0, 1)).add_cells
    xyz = scale*p@rotation+shift
    result, stats = operation(xyz, cells, _shell(cells), minimum_sj=floor)
    assert len(stats["changes"]) == 1 and stats["below_after"] == 0
    assert _oriented_boundary(result) == _oriented_boundary(cells)
    assert TetComplex(xyz, result).boundary_faces == _oriented_boundary(cells)


def test_frozen_interior_decisions_and_volume(frame):
    scale, rotation, shift = frame
    p, cells = star([.001, .3, .2])
    xyz = scale*p@rotation+shift
    skin = _shell(cells)
    original = xyz.copy()
    seed, stats = repair_seed_interior(xyz, cells, skin)
    assert [c["node"] for c in stats["changes"]] == [4]
    assert stats["single_trials"] == 1 and not stats["coupled_trials"]
    np.testing.assert_allclose(_star_position(xyz[cells], cells == 4, [.025, .08]), seed[4], atol=1e-8*scale)
    batch, uv, independent = batch_proposal(xyz, cells, skin, {}, scale**3/6,
                                             deadline=monotonic()+10, validate_skin=None)
    assert not uv and independent["batches"] == 1
    joint, uv, coupled = repair_joint_stars(xyz, cells, skin)
    assert not uv and coupled["components_before"] == [1] and coupled["updates"] == 1
    for result, record in ((seed, stats), (batch, independent), (joint, coupled)):
        assert record["below_before"] == 1 and record["below_after"] == 0
        assert record["volume_after"] == pytest.approx(record["volume_before"], rel=1e-10, abs=0)
        np.testing.assert_array_equal(result[:4], xyz[:4])
        np.testing.assert_allclose((result[4]-shift)@rotation.T/scale,
                                   [.252656258, .252673916, .252666734], atol=1e-7)
        json.dumps(record, allow_nan=False)
    np.testing.assert_array_equal(xyz, original)


def test_tied_stars_cutoff_and_skin_locks(frame):
    scale, rotation, shift = frame
    p, t = star([.001, .3, .2])
    xyz = scale*np.vstack([p+[3*i, 0, 0] for i in range(34)])@rotation+shift
    cells = np.vstack([t+5*i for i in range(34)])
    sdk = VolumeMesh(xyz, cells)
    assert repair_tet_stars(sdk, .025, .08) == dict(below_before=34, stars_tried=32, nodes_relocated=32)
    assert sdk.moves == list(range(4, 160, 5))
    np.testing.assert_array_equal(sdk.xyz[np.unique(_shell(cells))], xyz[np.unique(_shell(cells))])
    _, stats = repair_seed_interior(xyz, cells, _shell(cells))
    assert [c["node"] for c in stats["changes"]] == list(range(4, 170, 5))


def test_tangled_interior_and_detached_insert():
    p, t = star([-.02, .3, .2])
    sdk = VolumeMesh(p, t)
    assert repair_tet_stars(sdk, .025, .08)["nodes_relocated"] == 1
    assert np.all(tet_quality(sdk.xyz[t]) > [.025, .08])
    xyz = np.vstack((p, [np.nan]*3))
    positions, uv = next(_trial(xyz, t, [4], {}, [.025, .08], lambda: None))
    assert positions.shape == (1, 3) and not uv and np.isfinite(positions).all()


def test_reference_radius_and_whole_proposal_rollback(frame):
    scale, rotation, shift = frame
    p, cells = star([.001, .3, .2])
    xyz = scale*p@rotation+shift
    limit = .01*scale
    options = dict(protected_cad_vertices=[1, 2, 3], allowed_boundary_nodes=[0],
                   reference_points=xyz, maximum_displacement=limit)
    def run(distance):
        return repair_tet_boundary_tolerance(xyz, cells, _shell(cells), **options,
            cad_distances=lambda nodes, points: np.full((len(nodes), 2), distance))

    result = run(.5*limit)
    assert result.accepted and result.moved_nodes.tolist() == [0, 4]
    assert result.moved_boundary_nodes.tolist() == [0]
    assert result.stats["cad_distance_verified"] and result.stats["trials"][0]["seed"] == 1
    assert 0 < result.stats["maximum_boundary_displacement"] <= limit
    assert not result.points.flags.writeable
    denied = run(1.1*limit)
    assert not denied.accepted and not len(denied.moved_nodes)
    assert denied.stats["candidate_maximum_boundary_displacement"] > 0
    assert denied.stats["maximum_boundary_displacement"] == 0
    np.testing.assert_array_equal(denied.points, xyz)
    json.dumps(denied.stats, allow_nan=False)


def test_paired_commit_and_reference_rollback(frame):
    scale, rotation, shift = frame
    p, t = ring(3, .05)
    t = TetComplex(p, t).propose_flip_3_to_2((0, 1)).add_cells
    xyz = scale*p@rotation+shift
    patch = PairedPatch(xyz, xyz, t, _shell(t), np.zeros(5, bool), np.full(5, 2), .01*scale)
    patch.flip()
    assert patch.history == [{"operation": "flip", "below": 0}]
    assert patch.mesh.revision == 1 and len(patch.cells) == 3
    np.testing.assert_array_equal(patch.ref, xyz)
    saved = state(patch.mesh)
    with pytest.raises(ValueError):
        patch.mesh.apply_transaction(moved_nodes={0: xyz[0]}, moved_reference_nodes={0: xyz[1]},
                                     _chart_nodes=[0])
    assert saved == state(patch.mesh)
    np.testing.assert_array_equal(patch.mesh.reference_points, xyz)


def test_paired_insertion_split_slide_and_artificial_cut(frame):
    scale, rotation, shift = frame
    p, t = ring(4, 1.1)
    p[:2, :2] = p[2, :2]*.999
    p = scale*p@rotation+shift
    patch = PairedPatch(p, p, t, _shell(t), np.zeros(6, bool), np.full(6, 2), .01*scale)
    patch.insert()
    assert patch.history == [dict(operation="insert", below=0)] and len(patch.ref) == 7
    assert patch.mesh.revision == 1 and _oriented_boundary(t) == _oriented_boundary(patch.cells)
    xyz = scale*np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [4, .3, 1]])@rotation+shift
    t = np.array([[0, 1, 2, 3]])
    def make(faces):
        return PairedPatch(xyz, xyz, t, faces, [False]*3+[True], [0, 0, 0, 1], .1*scale)

    skin = _shell(t)
    assert bisect_rows(skin, (0, 5), 6) is skin
    patch = make(skin)
    events = []
    patch.split(lambda key, x: (x, 1), lambda *args: events.append(args))
    assert events == [((0, 3), 4)] and patch.history == [dict(operation="split", below=0)]
    assert np.all(np.linalg.norm(patch.trial-patch.ref, axis=1) <= .1*scale)
    assert _oriented_boundary(patch.cells) == _oriented_boundary(bisect_rows(t, (0, 3), 4))
    patch = make(skin[:1])
    patch.split(lambda key, x: (x, 1), lambda *args: pytest.fail("split on artificial cut"))
    assert not patch.history and patch.mesh.revision == 0
    patch = make(skin)
    target = scale*np.array([1., .3, 1.])@rotation+shift
    patch.slide(lambda n: [target])
    assert patch.history == [dict(operation="slide", below=0)]
    np.testing.assert_array_equal(patch.ref[3], target)


def test_chord_split_survives_rounding_of_temporary_world_midpoint():
    # In two of these frames the rounded midpoint changes the apparent
    # volume by more than 1e-10 before any CAD projection has taken place.
    rng = np.random.default_rng(1047)
    p = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [4, .3, 1]])
    t = np.array([[0, 1, 2, 3]])
    for rotation in Rotation.random(4, random_state=rng).as_matrix():
        xyz = .01*p@rotation + 1e4*rng.uniform(-3, 3, 3)
        patch = PairedPatch(xyz, xyz, t, _shell(t), [False]*3+[True], [0, 0, 0, 1], .001)
        events = []
        patch.split(lambda key, x: (x, 1), lambda *args: events.append(args))
        assert events == [((0, 3), 4)]
        assert patch.history == [dict(operation="split", below=0)]


@pytest.mark.parametrize("run", [batch_proposal, repair_joint_stars])
def test_actual_chart_and_veto(run):
    xyz = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [4, .3, 1]])
    cells = np.array([[0, 1, 2, 3]])
    def make(inside):
        return CadChart(xyz[3, :1], np.array([[-5., 5.]]),
                        lambda u: (np.array([u[0], .3, 1.]), np.array([[1., 0, 0]])), inside)

    def proposal(valid, chart):
        options = dict(charts={3: chart}, cad_volume=1/6, validate_skin=lambda x, uv: valid)
        if run is batch_proposal:
            options["deadline"] = monotonic()+10
        return run(xyz, cells, _shell(cells), **options)

    chart = make(lambda u: True)
    moved, uv, stats = proposal(True, chart)
    assert set(uv) == {3} and stats["below_before"] == 1 and not stats["below_after"]
    assert stats["volume_after"] == stats["volume_before"]
    np.testing.assert_array_equal(moved[3], chart.evaluate(uv[3])[0])
    for ok, carrier in ((False, chart), (True, make(lambda u: u[0] == 4.))):
        rejected, uv, stats = proposal(ok, carrier)
        assert not uv and stats["below_after"] == 1
        np.testing.assert_array_equal(rejected, xyz)


class Vertex:
    def __init__(self, p):
        self.p = p

class Edge:
    def __init__(self, start, delta, scale):
        self.vertices = (start, Vertex(start.p+delta))
        self.delta = delta
        self.mass = scale
        self.parameter_interval = (0., 1.)
        self.partition = None

    def Value(self, t):
        return self.vertices[0].p+t*self.delta

    def Tangent(self, t):
        return SimpleNamespace(**dict(zip("xyz", self.delta)))

def curve_case(scale, rotation, shift):
    v = Vertex(shift)
    edges = [Edge(v, scale*d, scale) for d in rotation[:2]]
    complete = SimpleNamespace(edges=edges, faces=[SimpleNamespace(edges=edges)])
    topology = SimpleNamespace(complete=complete, original_edges={e:i for i,e in enumerate(edges)},
                               rebuild=lambda: None)
    a, b = edges
    xyz = np.array([v.p, a.Value(.002), a.Value(.2), a.Value(.5), a.Value(1.),
                    b.Value(.2), b.Value(.5), b.Value(1.)])
    arrays = dict(points=xyz, triangles=np.array([[0, 1, 5]]), face_ids=np.array([0]),
                  boundary_edges=np.array([[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7]]),
                  boundary_edge_ids=np.array([0,0,0,0,1,1,1]))
    return topology, arrays


def test_fixed_facet_feedback_and_locked_edges(frame):
    topology, arrays = curve_case(*frame)
    scale = frame[0]
    diagnosis = diagnose_seed_boundary(arrays)
    assert diagnosis["edge_ids"] == [0, 1] and diagnosis["face_ids"] == [0]
    assert diagnosis["deficient_facets"] == 1
    assert not plan_boundary_edge_retry(topology, arrays, .62*scale, locked_edge_ids=[0])["eligible"]
    plan = plan_boundary_edge_retry(topology, arrays, .62*scale)
    assert plan["eligible"] and plan["kind"] == "junction"
    assert [item["first_original_node"] for item in plan["selection"]] == [3, 6]
    assert plan["affected_edge_ids"] == [0, 1] and plan["requires_surface_repair"]
    measured = measure_curve_discretization(topology, arrays, [0, 1])
    assert [m["intervals"] for m in measured.values()] == [4, 3]
    json.dumps(plan, allow_nan=False)
    apply_edge_retry_plan(topology, plan)
    for e in topology.complete.edges:
        np.testing.assert_allclose(e.partition, [.5], atol=1e-8)
    topology.complete.edges[0].mass *= 1+1e-11
    with pytest.raises(ValueError, match="does not match"):
        apply_edge_retry_plan(topology, plan)


def test_budget_and_invalid_skin_produce_no_move():
    p, t = star([.001, .3, .2])
    with pytest.raises(TimeoutError):
        batch_proposal(p, t, _shell(t), {}, 1/6, deadline=monotonic()-1, validate_skin=None)
    for run in (repair_joint_stars, repair_seed_interior):
        with pytest.raises(ValueError, match="outward"):
            run(p, t, _shell(t)[:, ::-1])
    with pytest.raises(ValueError, match="outward"):
        batch_proposal(p, t, _shell(t)[:-1], {}, 1/6, deadline=monotonic()+10, validate_skin=None)


class StopWorker(Exception):
    """Stop at a worker boundary without invoking an SDK."""


def test_public_pipeline_worker_payload(tmp_path, monkeypatch):
    source = tmp_path/"domain.step"
    source.write_bytes(b"input")
    seen = []
    def capture(self, request, work, cancel):
        seen.append(request)
        raise StopWorker

    monkeypatch.setattr(GmshBackend, "_run", capture)
    with pytest.raises(StopWorker):
        pipeline.mesh(pipeline.MeshRequest(source, tmp_path/"mesh"))
    assert seen[0]["source_kind"] == "linear_cad"
    assert not {"advanced", "allow_two_face_template", "allow_ruled_template", "block_partition"} & seen[0].keys()


def _sdk(monkeypatch):
    def ignore(*args, **kwargs):
        pass

    fake = SimpleNamespace(libpath="mock", __version__="mock", initialize=ignore, finalize=ignore,
                           isInitialized=lambda: True, model=SimpleNamespace(add=ignore),
                           option=SimpleNamespace(setNumber=ignore, setString=ignore, getNumber=lambda k: 1.),
                           logger=SimpleNamespace(start=ignore, get=lambda: [], stop=ignore))
    monkeypatch.setitem(sys.modules, "gmsh", fake)
    return fake


def test_revolved_needs_explicit_validated_advanced_settings(tmp_path, monkeypatch):
    sdk = _sdk(monkeypatch)
    source = tmp_path/"domain.step"
    source.write_bytes(b"input")
    request = dict(source=str(source), mesh_size=1., dimension=3, output_dir=str(tmp_path/"out"))
    calls = []
    monkeypatch.setattr(gmsh_worker, "_import_cad", lambda *a: None)
    monkeypatch.setattr(axisymmetric_blocks, "partition_revolved_solid", lambda model: calls.append(model))
    def stop(*args):
        raise gmsh_worker.WorkerFailure("stop", "reached interface preparation")

    monkeypatch.setattr(gmsh_worker, "_prepare_interfaces", stop)
    for options in ({}, dict(source_kind="linear_cad"), dict(advanced={"structured_blocks": True})):
        with pytest.raises(gmsh_worker.WorkerFailure, match="reached interface"):
            gmsh_worker.generate(dict(request, **options))
    with pytest.raises(gmsh_worker.WorkerFailure, match="fresh mapped CAD"):
        gmsh_worker.generate(dict(request, advanced={"block_partition": "revolved"}))
    assert not calls
    with pytest.raises(gmsh_worker.WorkerFailure, match="reached interface"):
        gmsh_worker.generate(dict(request, advanced=dict(structured_blocks=True, block_partition="revolved")))
    assert calls == [sdk]


def test_failed_default_seed_never_queries_signature(tmp_path, monkeypatch):
    sdk = _sdk(monkeypatch)
    from caelab_mesher.adapters import gmsh_two_face

    # Do not cache a worker with a fake SDK in the interpreter.
    spec = find_spec("caelab_mesher.adapters.pyramid_free_worker")
    worker = module_from_spec(spec)
    spec.loader.exec_module(worker)
    assert worker.gmsh is sdk
    source = tmp_path/"domain.step"
    source.write_bytes(b"input")
    calls = []
    def broken(*args, **kwargs):
        raise ValueError("unrecovered facet")

    def recover(*args):
        calls.append("recover")
        raise ValueError("compatibility replay")

    monkeypatch.setattr(worker, "cad_seed", broken)
    monkeypatch.setattr(gmsh_two_face, "eligible", lambda model: calls.append("eligible") or True)
    monkeypatch.setattr(gmsh_two_face, "recover", recover)
    report = worker.build(source, tmp_path/"default")
    assert not calls and not report["accepted"]
    assert report["seed_failure"]["next_stage"] == "edge_or_surface_refinement"
    assert report["seed_failure"]["cause"] == "unrecovered facet"
    replay = worker.build(source, tmp_path/"replay", allow_two_face_template=True)
    assert calls == ["eligible", "recover"] and replay["error"] == "compatibility replay"
    with pytest.raises(ValueError):
        worker.build(source, tmp_path/"invalid", allow_two_face_template="false")


def test_ruled_requires_separate_opt_in_before_staging(tmp_path, monkeypatch):
    source = tmp_path/"domain.step"
    source.write_bytes(b"input")
    calls = []
    def stop(root, name, worker, args, products):
        calls.append((worker, args))
        raise StopWorker

    monkeypatch.setattr(industrial, "_stage", stop)
    with pytest.raises(StopWorker):
        industrial._prepare(tmp_path, source, 1., 0., (), False)
    assert calls.pop()[0] == "graded_industrial_tet"
    with pytest.raises(MesherError) as error:
        industrial.build(source, tmp_path/"out", size=1., ruled=True, tolerance=.01)
    assert error.value.code == "template_opt_in_required" and not calls
    with pytest.raises(MesherError):
        industrial_ruled.generate(source, tmp_path)
    with pytest.raises(StopWorker):
        industrial.build(source, tmp_path/"out", size=1., ruled=True, tolerance=.01, allow_ruled_template=True)
    assert calls[0][0] == "industrial_ruled" and "--allow-ruled-template" in calls[0][1]


def test_legacy_request_flags_reach_only_compatibility_workers(tmp_path, monkeypatch):
    source = tmp_path/"domain.step"
    source.write_bytes(b"input")
    monkeypatch.setattr(pyramid_free, "_generate", lambda command, *args: command)
    def fresh(**kw):
        return pyramid_free.generate_pyramid_free_candidate(source, tmp_path, size_mm=1., generator="gmsh", **kw)
    assert "--allow-two-face-template" not in fresh()
    assert "--allow-two-face-template" in fresh(allow_two_face_template=True)
    options = dict(size_mm=1., feedback_bands=[], ruled=True, boundary_tolerance_mm=.01)
    with pytest.raises(MesherError):
        pyramid_free.generate_graded_candidate(source, tmp_path, **options)
    command = pyramid_free.generate_graded_candidate(source, tmp_path, **options, allow_ruled_template=True)
    assert "--allow-ruled-template" in command and "--ruled" in command


@pytest.mark.parametrize("run", [batch_proposal, repair_joint_stars])
def test_chart_transport_and_cad_volume(frame, run):
    scale, rotation, shift = frame

    def transform(x):
        return scale*np.asarray(x)@rotation+shift

    def evaluate(u):
        p = transform([u[0], .3, 1-.003*(u[0]-4)])
        return p, scale*np.array([[1., 0, -.003]])@rotation

    u = np.array([4.])
    chart = CadChart(u, np.array([[-5., 5.]]), evaluate, lambda v: True)
    xyz = np.vstack((transform(np.zeros(3)), transform(np.eye(3)[:2]), evaluate(u)[0]))
    cells = np.array([[0, 1, 2, 3]])
    target = 1.02*scale**3/6
    options = dict(charts={3: chart}, cad_volume=target, validate_skin=lambda x, uv: True)
    if run is batch_proposal:
        options["deadline"] = monotonic()+10
    result, uv, stats = run(xyz, cells, _shell(cells), **options)
    assert set(uv) == {3} and stats["below_after"] == 0
    assert abs(stats["volume_after"]-target) < abs(stats["volume_before"]-target)
    np.testing.assert_array_equal(result[3], evaluate(uv[3])[0])
    # Twelve barrier iterations on the untransformed, parameterized line.
    np.testing.assert_allclose(uv[3], [.3430445234091259], atol=1e-9, rtol=0)


def test_shared_cells_color_separately_but_joint_solve_is_atomic(frame):
    scale, rotation, shift = frame
    p, t = star([.001, .3, .2])
    mesh = TetComplex(p, t)
    center = .995*p[4]+.005*p[t[0]].mean(0)
    mesh.propose_interior_vertex_insertion([0], center).apply(mesh)
    xyz, cells = scale*mesh.points@rotation+shift, mesh.tetrahedra
    skin = _shell(cells)
    _, _, stats = batch_proposal(xyz, cells, skin, {}, scale**3/6, deadline=monotonic()+10, validate_skin=None)
    assert stats["batches"] == 2 and stats["trials"] == 2 and stats["below_after"] == 1
    moved, _, stats = repair_joint_stars(xyz, cells, skin)
    assert stats["components_before"] == [4] and stats["updates"] == 1 and stats["below_after"] == 0
    assert np.flatnonzero(np.any(moved != xyz, axis=1)).tolist() == [4, 5]


def test_checkpoint_schedule():
    from caelab_mesher.reconstruction.tet_optimizer import repair_schedule

    args = dict(below=64, infeasible_fixed_facets=1)
    assert repair_schedule(topology=False, **args) == ("joint",)
    moves = ("grade", "batch", "joint")
    edits = ("three_to_two", "fill", "ring", "two_to_three")
    assert repair_schedule(topology=True, **args) == moves+edits
    assert repair_schedule(topology=True, pending_topology=True, **args) == edits+moves
