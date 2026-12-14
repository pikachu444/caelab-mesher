"""Refine an explicit ruled BREP from a previously audited non-exact Tet seed.

PYTHONPATH=src python scripts/research/industrial_candidate_feedback.py \
  changed/candidate.brep previous output --candidate-of part.step --feedback-band .088 .18
Repeat with --resume after interruption. The original-only adapter deliberately
cannot open these seeds. Never interpret a nonzero deficit as mesh approval.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from .surface import (
    atomic_json,
    configure_limits,
    digest,
    load_json,
    native_face_completion,
    work_lock,
)
from .industrial_tet import _checkpoint, _generate, _resume


def _verified_seed(args):
    from caelab_mesher.adapters.pyramid_free_provenance import (
        read_seed_geometry_provenance,
        validate_seed_source,
    )

    prior = load_json(args.previous / "result.json")
    report = load_json(args.source.with_suffix(".json"))
    path = args.previous / "candidate-seed.msh"
    saved = prior["seed"]
    if (prior.get("source_policy") not in ("explicit_geometry_candidate", "ruled_feedback")
            or prior.get("geometry_report") != report or not report.get("patches")
            or report["exact_original_geometry"] is not False
            or report["original_cad_vertices_unchanged"] is not True
            or report["original_sha256"] != digest(args.candidate_of)
            or report["candidate_sha256"] != digest(args.source)
            or prior["source_sha256"] != report["candidate_sha256"]
            or saved["path"] != path.name or saved["sha256"] != digest(path)):
        raise ValueError("Expected the original STEP, ruled BREP and matching candidate seed")
    validate_seed_source(path, args.source)
    provenance = read_seed_geometry_provenance(path)
    if (not provenance or provenance != saved["geometry"]
            or provenance["exact_original_geometry"] is not False
            or any(provenance[k] != report[k] for k in ("original_sha256", "candidate_sha256"))):
        raise ValueError("Missing or inconsistent ruled seed provenance")
    return path, prior, report


def _input(args, version):
    path, prior, report = _verified_seed(args)
    saved = prior["seed"]
    settings = prior["settings"].copy()
    settings["Mesh.MeshSizeExtendFromBoundary"] = 0
    if not 0 < args.feedback_band[0] <= args.feedback_band[1] <= settings["Mesh.MeshSizeMax"]:
        raise ValueError("Expected 0 < minimum <= maximum <= mesh size")
    binding = {
        "source_policy": "ruled_feedback", "source_sha256": report["candidate_sha256"],
        "geometry_report": report, "gmsh_version": version, "settings": settings,
        "recover_skin": True,
        "feedback": {"seed_sha256": saved["sha256"], "pitch_mm": args.feedback_band,
                     "recipe": "ruled-recover-v1"},
    }
    return path, binding


def _wire(model, key):
    tags, coords, params = model.mesh.getNodes(*key)
    segments = model.mesh.getElementsByType(1, key[1])[1]
    vertices = {}
    for node in set(segments) - set(tags):
        _, _, dim, owner = model.mesh.getNode(int(node))
        if dim != 0:
            raise ValueError("Expected CAD vertex at wire endpoint")
        vertices[node] = owner
    return tags, coords, params, segments, vertices


def _restore(model, wires, edges):
    import numpy as np

    mesh = model.mesh
    keys = sorted(k for k in edges if len(wires[k][3]))
    if not keys:
        return
    mesh.clear(keys)
    next_node = mesh.getMaxNodeTag() + 1
    for key in keys:
        tags, coords, params, segments, vertices = wires[key]
        mapping = {i: mesh.getNodes(0, v)[0][0] for i, v in vertices.items()}
        new = np.arange(next_node, next_node + len(tags), dtype=np.uint64)
        next_node += len(tags)
        mapping.update(zip(tags, new))
        if len(tags):
            mesh.addNodes(*key, new, coords, params)
        mesh.addElementsByType(key[1], 1, [], [mapping[i] for i in segments])


def _frozen(model, keys):
    """Canonical support coordinates and UV, independent of node renumbering."""
    import numpy as np

    result = {}
    for key in keys:
        tags, coords, params = model.mesh.getNodes(*key)
        rows = np.column_stack((coords.reshape(-1, 3), params.reshape(-1, key[0])))
        if len(tags) != len(rows):
            raise ValueError("Incomplete patch parameters")
        result[key] = rows[np.lexsort(rows.T[::-1])].tobytes()
    return result


def _earlier_guides(gmsh, args, binding):
    """Rebuild earlier fields from source-bound meshes, newest first."""
    from caelab_mesher.adapters.gmsh_joint_repair import _load

    earlier = []
    previous = args.previous
    for directory in args.earlier:
        recipe = load_json(previous / "result.json").get("feedback", {})
        if recipe.get("recipe") != "ruled-recover-v1":
            raise ValueError("Missing earlier candidate feedback recipe")
        source = SimpleNamespace(source=args.source, candidate_of=args.candidate_of,
                                 previous=directory, feedback_band=recipe["pitch_mm"])
        path, saved = _input(source, gmsh.__version__)
        if saved["feedback"]["seed_sha256"] != recipe["seed_sha256"]:
            raise ValueError("Earlier sizing seed does not match the previous feedback pass")
        model = _load(gmsh, args.source)
        gmsh.merge(str(path))
        if digest(path) != recipe["seed_sha256"]:
            raise ValueError("Earlier sizing seed changed while loading")
        volume = recipe.get("volume_guides", False)
        rows = _guides(model, recipe["pitch_mm"], volume)
        if len(rows) != recipe["guides"]:
            raise ValueError("Recomputed guide count differs from previous feedback pass")
        earlier.append(rows)
        retained = {
            "seed_sha256": recipe["seed_sha256"], "pitch_mm": recipe["pitch_mm"],
            "guides": len(rows),
        }
        if volume:
            retained["volume_guides"] = True
        binding["feedback"].setdefault("retained", []).append(retained)
        previous = directory
    return earlier


def _guides(model, band, volume=False):
    import numpy as np

    from caelab_mesher.adapters.pyramid_free_mesh import _indexed_mesh
    from caelab_mesher.adapters.tet_size_feedback import deficit_guides

    xyz, blocks = _indexed_mesh(model)
    skin = np.vstack([v for (d, _), v in blocks.items() if d == 2])
    solid, = model.getEntities(3)
    return deficit_guides(xyz, blocks[solid], skin, *band, .8, only_boundary=not volume)


def _surface(gmsh, work, model, wires, protected):
    import numpy as np
    from .industrial_skin import fill_missing, resolve_corners

    faces = model.getEntities(2)
    edges = {key for key in protected if key[0] == 1}
    attempts = []
    gmsh.option.setNumber("Mesh.MeshOnlyEmpty", 1)
    for attempt in range(4):
        if attempt:
            model.mesh.clear()
            gmsh.merge(str(work / "curve.msh"))
        _restore(model, wires, edges)
        model.mesh.generate(2)
        ids, xyz, _ = model.mesh.getNodes()
        points = xyz.reshape(-1, 3)[np.argsort(ids)]
        ids.sort()
        failed = []
        for _, tag in faces:
            flat = model.mesh.getElementsByType(2, tag)[1]
            if len(flat):
                tri = points[np.searchsorted(ids, flat).reshape(-1, 3)]
                uv = model.getParametrization(2, tag, tri.mean(axis=1).ravel())
                normals = model.getNormal(tag, uv).reshape(-1, 3)
                area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                if np.all(np.sum(area * normals, axis=1) > 0):
                    continue
            failed.append(tag)
        more = {e for f in failed for e in model.getBoundary([(2, f)], combined=False)} - edges
        attempts.append({"failed": failed, "restored": [t for _, t in sorted(edges)]})
        atomic_json(work / "retrials.json", attempts)
        if not more:
            filled = fill_missing(model)
            support = resolve_corners(model)
            atomic_json(work / "patches.json", {"retriangulated": filled, "plane_support": support})
            return
        edges.update(more)
    raise ValueError("Unresolved CAD wires after local sampling recovery")


def _run(gmsh, args):
    import numpy as np
    from .graded_industrial_tet import _plan, endpoint_groups
    from .industrial_ruled import changed_faces
    from .industrial_skin import steer_curves

    from caelab_mesher.adapters.gmsh_joint_repair import _load
    from caelab_mesher.adapters.gmsh_size_index import indexed_sizing, wire_profiles

    path, binding = _input(args, gmsh.__version__)
    earlier = _earlier_guides(gmsh, args, binding)
    model = _load(gmsh, args.source)
    gmsh.merge(str(path))
    if digest(path) != binding["feedback"]["seed_sha256"]:
        raise ValueError("Candidate seed changed while loading")
    patches = [(2, t) for t, _, _ in changed_faces(model, args.candidate_of, binding["geometry_report"])]
    keys = set(patches + model.getBoundary(patches, combined=False))
    expected = _frozen(model, keys)
    wires = {k: _wire(model, k) for k in model.getEntities(1)}
    guides = _guides(model, args.feedback_band, args.volume_guides)
    if not len(guides):
        raise ValueError("No eligible long chords incident to deficient Tet")
    binding["feedback"]["guides"] = len(guides)
    if args.adaptive_wires:
        binding["feedback"]["adaptive_wires"] = True
    if args.volume_guides:
        binding["feedback"]["volume_guides"] = True
    model = _load(gmsh, args.source)
    for key, value in binding["settings"].items():
        gmsh.option.setNumber(key, value)
    work = args.work
    stage = _resume(gmsh, work, binding) if args.resume else 0
    if stage < 3:
        # Reconstruct the size callback even for a resumed surface. Gmsh
        # does not serialize size fields into its MSH checkpoints.
        model.mesh.clear()
        size = binding["settings"]["Mesh.MeshSizeMax"]
        steer_curves(model, size)
        lengths, counts, targets = _plan(model, SimpleNamespace(size=size, aspect=10., fraction=.05))
        groups = endpoint_groups(model, lengths, size, counts)
        base = wire_profiles(model, lengths, targets, .9, groups)
        if args.adaptive_wires:
            # Transfinite curves take precedence over the callback, even at
            # nearby narrow gaps. Use their counts only for the sizing plan.
            model.mesh.removeConstraints(model.getEntities(1))
        with indexed_sizing(gmsh, np.vstack((guides, *earlier, base))):
            if stage:
                gmsh.merge(str(work / ("surface.msh" if stage == 2 else "curve.msh")))
            else:
                model.mesh.generate(1)
                _checkpoint(gmsh, work, binding, "curve")
            if stage < 2:
                _surface(gmsh, work, model, wires, keys)
                _checkpoint(gmsh, work, binding, "surface")
            states = native_face_completion(model, [t for _, t in model.getEntities(2)])
            if not all(item["complete"] for item in states.values()) or _frozen(model, keys) != expected:
                raise ValueError("Surface has an incomplete wire or changed a corrected patch node")
            gmsh.option.setNumber("Mesh.MeshOnlyEmpty", 1)
            gmsh.option.setNumber("Mesh.MeshOnlyVisible", 1)
            model.setVisibility(model.getEntities(), 0, recursive=False)
            model.setVisibility(model.getEntities(3), 1, recursive=False)
            model.mesh.generate(3)
            _checkpoint(gmsh, work, binding, "raw")
    if _frozen(model, keys) != expected:
        raise ValueError("Volume recovery changed a corrected patch node")
    verify = SimpleNamespace(source=args.source, candidate_of=args.candidate_of,
                             work=work, recover_skin=True, grade_strips=None,
                             resume=True, smooth_interior=False)
    _generate(gmsh, verify, binding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--candidate-of", type=Path, required=True)
    parser.add_argument("--feedback-band", nargs=2, type=float, required=True)
    parser.add_argument("--earlier", type=Path, nargs="+", default=[],
                        help="Recompute earlier guides from linked seed directories, newest first")
    parser.add_argument("--adaptive-wires", action="store_true",
                        help="Release transfinite curves after computing the initial pitch plan")
    parser.add_argument("--volume-guides", action="store_true",
                        help="Also refine long chords incident to interior nodes of deficient cells")
    parser.add_argument("--seconds", type=float, default=235.)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    configure_limits(args.seconds)
    import gmsh

    if not args.resume:
        args.work.mkdir(parents=True)
    with work_lock(args.work):
        gmsh.initialize(["", "-nt", "1"], readConfigFiles=False)
        try:
            gmsh.option.setNumber("General.Verbosity", 1)
            _run(gmsh, args)
        finally:
            gmsh.finalize()


if __name__ == "__main__":
    main()
