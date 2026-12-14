"""Grade long CAD edges from the actual transverse sampling of narrow faces.

PYTHONPATH=src python scripts/research/graded_industrial_tet.py part.step work --size 3
Repeat with --resume to reuse a hashed curve, surface or volume checkpoint.
The worker recomputes the inexpensive 1D sampling plan and checks the source
hash, Gmsh version, settings, target pitches and checkpoint bytes before use.
The default distance field grades both the interior and the surface. Use
--field extend to extend actual line element lengths across faces, or
--field intervals to change curve sampling alone. The optional --field
indexed evaluates a continuous ramp around line and polyline guides in
the native library built by scripts/reconstruction/build_native.py. It
can produce different intervals from distance sampling. Size is a target cap,
not a guaranteed bound on element length. The worker also checks for simple
CAD fans with diagonals longer than twice that size. Any replacement must
preserve the directed perimeter, improve the weakest fixed-facet SICN bound
and eliminate the long diagonals without adding or removing any nodes.
With --wire-grading the endpoint pitch uses the average native segment
length. For a long fan with up to eight interior points, reinsert them in
their original chart before filling the volume. Inspect interior-fans.json
for changes to the saved surface on this path.

The CLI limits memory, wall time and native threads. Inspect fans.json for
retessellated faces. Only result.json and seed.msh together represent a
reopened, CAD-audited seed. Positive quality_deficits means further repair
is needed. Production approval remains outside this generator.

On the original Dust Bin STEP (SHA-256 560af6f6f59093afd661523c69440d6d23d5fa0b682a6cbd727bbd0a5d3273b5),
Gmsh 4.15.2 on Linux aarch64, --size 3 and the default transverse-interval-v2
profile gave 374,103 Tet4 with 1,045 failing SJ >= .025 or SICN >= .08.
The initial ungraded mesh had 80,225 Tet4 and 9,339 deficits. Two narrow
face fans were retriangulated on unchanged CAD wires. The fixed-facet SICN
bound ruled out 90 remaining triangles, down from 2,486 in the initial mesh.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import math
from pathlib import Path
from statistics import median

from .surface import atomic_json, configure_limits, digest, load_json, native_face_completion, work_lock
from .industrial_tet import _checkpoint, _graded_audit, _resume, _settings


def spacing_targets(lengths, counts, faces, size, aspect, fraction):
    """Return refinements only, shared by all faces incident to each CAD edge.

    For long strips, twice the area divided by perimeter estimates their
    width. Short transverse curves already resolve the local radius or trim.
    Their median mesh interval limits the longitudinal spacing. The floor
    applies only to the extra refinement and never coarsens native edges.
    """
    if (not all(map(math.isfinite, (size, aspect, fraction))) or size <= 0
            or aspect < 1 or not 0 < fraction <= 1):
        raise ValueError("Expected a positive size, aspect >= 1 and fraction in (0, 1]")
    targets = {}
    for area, edges in faces:
        edges = [e for e in edges if lengths[e] > 0 and counts[e]]
        if len(edges) < 2 or area <= 0:
            continue
        width = 2 * area / sum(lengths[e] for e in edges)
        transverse = [lengths[e] / counts[e] for e in edges if .5 * width <= lengths[e] <= 2 * width]
        if not transverse:
            continue
        spacing = max(fraction * size, min(size, aspect * median(transverse)))
        for e in edges:
            if lengths[e] >= 2 * width and counts[e] * spacing < lengths[e]:
                targets[e] = min(targets.get(e, size), spacing)
    return targets


def _intervals(model):
    return {tag: len(model.mesh.getElementsByType(1, tag)[0]) for _, tag in model.getEntities(1)}


def _plan(model, args):
    lengths = {tag: model.occ.getMass(1, tag) for _, tag in model.getEntities(1)}
    # Recompute the same inexpensive 1D proposal on resume to bind its
    # intervals to the current source, settings and native implementation.
    model.mesh.generate(1)
    counts = _intervals(model)
    faces = (
        (model.occ.getMass(2, f),
         [e for _, e in model.getBoundary([(2, f)], combined=False, oriented=False)])
        for _, f in model.getEntities(2)
    )
    proposals = spacing_targets(lengths, counts, faces, args.size, args.aspect, args.fraction)
    model.mesh.clear()
    return lengths, counts, proposals


def endpoint_groups(model, lengths, size, counts=None):
    """Grade at short trim endpoints down to OCC's nominal length tolerance.

    Bin lengths by octave to bound the number of native searches. A pitch
    up to three curve lengths allows a transition out of tiny trim features.
    When measured counts are available, apply the same rule to the average
    sampled arc interval. With no intervals, fall back to the curve length.
    """
    groups = {}
    for edge, length in lengths.items():
        if counts is not None:
            length /= max(1, counts[edge])
        if 1.e-7 < length < size / 30.:
            vertices = model.getBoundary([(1, edge)], combined=False, oriented=False)
            if vertices:
                pitch = 2 ** math.floor(math.log2(3 * length))
                groups.setdefault(pitch, set()).update(tag for _, tag in vertices)
    return groups


def _distance_grading(field, lengths, proposals, size, growth, vertices):
    """Use one sampled CAD distance search per half octave of local pitch.

    Gmsh t10 describes Distance, Threshold and Min fields. Rounding each
    group down preserves or improves its requested resolution. Distance
    sampling is approximate and the output still requires a complete audit.
    https://gmsh.info/doc/texinfo/gmsh.html#t10
    """
    groups = {}
    for edge, pitch in proposals.items():
        base = 2 ** (math.floor(math.log2(pitch) * 2) / 2)
        groups.setdefault(base, []).append(edge)
    profiles = []

    def profile(distance, base, slope):
        ramp = field.add("Threshold")
        field.setNumber(ramp, "InField", distance)
        field.setNumber(ramp, "SizeMin", base)
        field.setNumber(ramp, "SizeMax", size)
        field.setNumber(ramp, "DistMin", base)
        field.setNumber(ramp, "DistMax", base + (size - base) / slope)
        profiles.append(ramp)

    for base, edges in groups.items():
        distance = field.add("Distance")
        field.setNumbers(distance, "CurvesList", edges)
        samples = max(5, int(max(lengths[e] for e in edges) / base))
        field.setNumber(distance, "Sampling", samples)
        profile(distance, base, growth)
    for base, tags in sorted(vertices.items()):
        distance = field.add("Distance")
        field.setNumbers(distance, "PointsList", sorted(tags))
        profile(distance, base, min(growth, .75))
    if profiles:
        minimum = field.add("Min")
        field.setNumbers(minimum, "FieldsList", profiles)
        field.setAsBackgroundMesh(minimum)


def _orient_wire(loop, triangles):
    """Match the original triangulation even for a reversed CAD chart."""
    directed = Counter((int(a), int(b)) for row in triangles
                       for a, b in zip(row, (row[1], row[2], row[0])))
    if any(count != 1 for count in directed.values()):
        raise ValueError("Repeated directed edge in original CAD fan")
    boundary = {(a, b) for a, b in directed if (b, a) not in directed}
    for order in (loop, loop[::-1]):
        if {(int(v), int(order[(i + 1) % len(order)])) for i, v in enumerate(order)} == boundary:
            return order
    raise ValueError("Directed triangulation does not cover the CAD wire")


def _insert_points(rows, uv, first):
    """Split the unique containing UV triangle for each retained interior node."""
    import numpy as np

    for i in range(first, len(uv)):
        t = uv[rows]
        edges = np.roll(t, -1, axis=1) - t
        delta = uv[i] - t
        side = edges[:, :, 0] * delta[:, :, 1] - edges[:, :, 1] * delta[:, :, 0]
        inside = np.flatnonzero((side > 0).all(1) | (side < 0).all(1))
        if len(inside) != 1:
            raise ValueError("Ambiguous or exterior face point")
        j = inside[0]
        a, b, c = rows[j]
        rows = np.vstack((rows[:j], [[a, b, i], [b, c, i], [c, a, i]], rows[j+1:]))
    return rows


def _recover_long_fans(model, size, *, weak=False, interior=False):
    """Retriangulate simple wires while retaining all classified CAD nodes."""
    import numpy as np
    from .industrial_skin import _loop, _triangulate
    from caelab_mesher.reconstruction.tet_seed_repair import fixed_facet_sicn_bounds

    mesh = model.mesh
    tags, xyz, _ = mesh.getNodes()
    points = xyz.reshape(-1, 3)[np.argsort(tags)]
    tags.sort()
    improved = []
    for _, face in model.getEntities(2):
        inner = mesh.getNodes(2, face)[0]
        if bool(len(inner)) != interior or len(inner) > 8:
            continue
        labels, cells = mesh.getElementsByType(2, face)
        if not 2 <= len(labels) - 2 * len(inner) <= 62:
            continue
        old = np.searchsorted(tags, cells).reshape(-1, 3)

        def longest(rows):
            return np.linalg.norm(points[rows] - points[np.roll(rows, 1, axis=1)], axis=2).max()

        def bound(rows):
            ids, local = np.unique(rows, return_inverse=True)
            return fixed_facet_sicn_bounds(points[ids], local.reshape(-1, 3)).min()

        if longest(old) <= 2 * size and (not weak or bound(old) >= .08):
            continue
        try:
            loop = _orient_wire(_loop(model, face), cells.reshape(-1, 3))
            if len(loop) + 2 * len(inner) != len(labels) + 2:
                continue
            n = len(loop)
            loop = np.concatenate((loop, inner))
            if not np.array_equal(np.unique(cells), np.sort(loop)):
                continue
            boundary = points[np.searchsorted(tags, loop)]
            uv = model.getParametrization(2, face, boundary.ravel()).reshape(-1, 2)
            local = _triangulate(boundary[:n], uv[:n], lambda p: model.getNormal(
                face, model.getParametrization(2, face, p)))
            if interior:
                local = _insert_points(local, uv, n)
                if not np.array_equal(_orient_wire(loop[:n], loop[local]), loop[:n]):
                    continue
                tri = boundary[local]
                normals = model.getNormal(face, model.getParametrization(
                    2, face, tri.mean(axis=1).ravel())).reshape(-1, 3)
                cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
                if not (np.sum(cross * normals, axis=1) > 0).all():
                    continue
        except ValueError:
            continue
        new = np.searchsorted(tags, loop[local])
        if longest(new) <= 2 * size and bound(new) > bound(old):
            mesh.removeElements(2, face, labels)
            mesh.addElementsByType(face, 2, labels, loop[local].ravel())
            improved.append(face)
    return improved


def _generate(gmsh, args, binding, stack):
    from caelab_mesher.adapters.gmsh_joint_repair import _load, _save

    feedback = None
    if args.feedback_from:
        from caelab_mesher.adapters.tet_size_feedback import from_checkpoint
        feedback, binding["feedback"] = from_checkpoint(
            gmsh, args.source, args.feedback_from, args.feedback_band, args.growth)
    model = _load(gmsh, args.source)
    for key, value in binding["settings"].items():
        gmsh.option.setNumber(key, value)
    lengths, counts, proposals = _plan(model, args)
    binding["target_pitch"] = {str(k): v for k, v in proposals.items()}
    stage = _resume(gmsh, args.work, binding) if args.resume else 0
    if args.field in ("distance", "indexed"):
        if stage < 3:
            groups = {}
            if args.vertex_grading or args.wire_grading:
                groups = endpoint_groups(model, lengths, args.size, counts if args.wire_grading else None)
            if args.field == "indexed":
                from caelab_mesher.adapters.gmsh_size_index import indexed_sizing, wire_profiles
                profiles = wire_profiles(model, lengths, proposals, args.growth, groups)
                if feedback is not None:
                    import numpy as np
                    profiles = np.vstack((profiles, feedback))
                stack.enter_context(indexed_sizing(gmsh, profiles))
            else:
                _distance_grading(model.mesh.field, lengths, proposals, args.size, args.growth, groups)
    else:
        for tag, pitch in proposals.items():
            counts[tag] = math.ceil(lengths[tag] / pitch)
            if stage < 2:
                model.mesh.setTransfiniteCurve(tag, counts[tag] + 1)
    if not stage:
        model.mesh.generate(1)
        _checkpoint(gmsh, args.work, binding, "curve")
    if args.field == "extend" and stage < 3:
        field = model.mesh.field
        extension = field.add("Extend")
        field.setNumbers(extension, "CurvesList", list(lengths))
        field.setNumber(extension, "SizeMax", args.size)
        field.setNumber(extension, "DistMax", args.size / args.growth)
        field.setNumber(extension, "Power", 1)
        field.setAsBackgroundMesh(extension)
    if stage < 2:
        model.mesh.generate(2)
        improved = _recover_long_fans(model, args.size, weak=args.vertex_grading or args.wire_grading)
        atomic_json(args.work / "fans.json", dict(retriangulated=improved))
        _checkpoint(gmsh, args.work, binding, "surface")

    faces = [tag for _, tag in model.getEntities(2)]

    def audit_skin(*, verified_perimeters=False):
        actual = _intervals(model)
        if any(actual[tag] < count for tag, count in counts.items()):
            raise ValueError("A native curve or proposed interval count was lost")
        if verified_perimeters:
            return
        incomplete = [tag for tag, row in native_face_completion(model, faces).items()
                      if not row["complete"]]
        if incomplete:
            raise ValueError(f"Incomplete CAD face perimeters on {len(incomplete)} faces")

    if stage < 3:
        from .industrial_retry import retry_perimeters
        if args.wire_grading:
            improved = _recover_long_fans(model, args.size, interior=True)
            atomic_json(args.work / "interior-fans.json", dict(retriangulated=improved))
        repaired = retry_perimeters(gmsh, faces)
        if repaired:
            atomic_json(args.work / "face-retry.json", repaired)
    # retry_perimeters verifies all faces and fingerprints the unchanged ones.
    audit_skin(verified_perimeters=stage < 3)
    if stage < 3:
        gmsh.option.setNumber("Mesh.MeshOnlyEmpty", 1)
        gmsh.option.setNumber("Mesh.MeshOnlyVisible", 1)
        model.setVisibility(model.getEntities(), 0, recursive=False)
        model.setVisibility(model.getEntities(3), 1, recursive=False)
        model.mesh.generate(3)
        _checkpoint(gmsh, args.work, binding, "raw")
        audit_skin()
    if digest(args.source) != binding["source_sha256"]:
        raise ValueError("CAD changed during generation")
    stack.close()
    stats = _graded_audit(model, args.work, resume=stage == 3, stage="raw")
    from caelab_mesher.adapters.gmsh_wedge import planar_wedges
    wedges = planar_wedges(model)
    atomic_json(args.work / "audit.json", stats)
    seed = _save(gmsh, args.source, args.work / "seed.msh", stats, {})
    atomic_json(args.work / "result.json", dict(binding, seed=seed, faces=len(faces),
                planar_wedges=wedges, production_approved=False, quality_deficits=stats["below"]))
    print("verified seed", stats["tets"], "deficient", stats["below"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--size", type=float, required=True)
    parser.add_argument("--aspect", type=float, default=10.,
                        help="Longitudinal pitch in units of median transverse edge interval")
    parser.add_argument("--fraction", type=float, default=.1,
                        help="Lower fraction of target size for additional pitch proposals")
    parser.add_argument("--field", choices=("distance", "indexed", "extend", "intervals"), default="distance")
    parser.add_argument("--feedback-from", type=Path, help="Published original Tet4 checkpoint directory")
    parser.add_argument("--feedback-band", type=float, nargs=2, metavar=("MIN_MM", "MAX_MM"),
                        help="Pitch limits for additional guides along weak boundary chords")
    parser.add_argument("--growth", type=float, default=.9,
                        help="Size increase per unit distance from the refinement band")
    parser.add_argument("--circle-points", type=int, default=14)
    parser.add_argument("--curve-points", type=int, default=3)
    parser.add_argument("--algorithm", type=int, choices=(5, 6), default=6)
    parser.add_argument("--retries", type=int, default=6)
    grading = parser.add_mutually_exclusive_group()
    grading.add_argument("--vertex-grading", action="store_true",
                         help="Grade short trim endpoints and reconsider SICN-infeasible CAD fans")
    grading.add_argument("--wire-grading", action="store_true",
                         help="Use the measured average line interval to grade trim endpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seconds", type=float, default=220.)
    args = parser.parse_args(argv)
    if not math.isfinite(args.growth) or args.growth <= 0:
        parser.error("Growth must be finite and positive")
    if (args.vertex_grading or args.wire_grading) and args.field not in ("distance", "indexed"):
        parser.error("Vertex grading requires the distance field")
    if args.feedback_from or args.feedback_band:
        if (args.field != "indexed" or not args.feedback_from or not args.feedback_band
                or not 0 < args.feedback_band[0] <= args.feedback_band[1] <= args.size):
            parser.error("Feedback requires --field indexed, a checkpoint and a positive pitch band within size")
    settings = _settings(args)
    settings["Mesh.MeshSizeExtendFromBoundary"] = 0
    metadata = args.source.with_suffix(".json")
    if metadata.is_file():
        record = load_json(metadata)
        if isinstance(record, dict) and ("candidate_sha256" in record or
                                         record.get("exact_original_geometry") is False):
            parser.error("The graded worker only accepts original geometry")
    configure_limits(args.seconds)
    import gmsh

    binding = dict(source_policy="original_geometry", source_sha256=digest(args.source),
                   gmsh_version=gmsh.__version__, settings=settings, aspect=args.aspect,
                   fraction=args.fraction, field=args.field, growth=args.growth,
                   recipe="endpoint-interval-v1" if args.vertex_grading else "transverse-interval-v2")
    if args.wire_grading:
        binding["recipe"] = "wire-interval-v1"
    if not args.resume:
        args.work.mkdir(parents=True)
    with work_lock(args.work):
        gmsh.initialize(["", "-nt", "1"], readConfigFiles=False)
        try:
            gmsh.option.setNumber("General.Verbosity", 1)
            with ExitStack() as stack:
                _generate(gmsh, args, binding, stack)
        finally:
            gmsh.finalize()


if __name__ == "__main__":
    main()
