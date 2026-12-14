"""Bounded, resumable original-CAD simplex seed generator for a single solid.

Example: PYTHONPATH=src python scripts/research/industrial_tet.py part.step work --size 3
Repeat with the same settings and --resume after interruption. This alternative
sizes circles and curved edges directly. A bounded curvature field may also
be enabled with --curvature-points and --minimum-size.
With --recover-skin --grade-strips 7, limit long line and circle pitches
from the measured transverse intervals of narrow faces. Smaller ratios
request a denser mesh. Additional refinement stops at size / 20.
Size is Gmsh's target cap, not a certified maximum edge or CAD distance bound.
The exported seed is for repair, never a production quality approval.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from .surface import (
    atomic_json, configure_limits, digest, load_json, native_face_completion, work_lock,
)


def _settings(args):
    if not math.isfinite(args.size) or args.size <= 0:
        raise ValueError("Size must be finite and positive")
    if args.circle_points < 12 or args.curve_points < 3 or not 0 <= args.retries <= 10:
        raise ValueError("Expected >=12 circle points, >=3 curve points and 0..10 retries")
    curvature = getattr(args, "curvature_points", 0)
    minimum = getattr(args, "minimum_size", 0)
    if (not math.isfinite(minimum) or not 0 <= minimum <= args.size
            or (curvature != 0 and (curvature < 3 or minimum == 0))):
        raise ValueError("Expected a valid bounded curvature field and minimum size")
    return {
        "Mesh.MeshSizeMax": args.size, "Mesh.MeshSizeMin": minimum,
        "Mesh.MeshSizeFromCurvature": curvature, "Mesh.MeshSizeFromPoints": 0,
        "Mesh.MinimumCirclePoints": args.circle_points,
        "Mesh.MinimumCurvePoints": args.curve_points,
        "Mesh.MeshSizeExtendFromBoundary": 1,
        "Mesh.Algorithm": args.algorithm, "Mesh.Algorithm3D": 1,
        "Mesh.Optimize": 1, "Mesh.MaxRetries": args.retries,
        "Mesh.SaveAll": 1, "Mesh.SaveParametric": 1,
        "Mesh.Binary": 1, "Mesh.MshFileVersion": 4.1,
    }


def _checkpoint(gmsh, work, binding, name):
    model = gmsh.model
    pending = work / (name + ".pending.msh")
    final = work / (name + ".msh")
    gmsh.write(str(pending))
    with pending.open("rb") as stream:
        os.fsync(stream.fileno())
    pending.replace(final)
    record = dict(binding, mesh_sha256=digest(final), stage=name,
                  nodes=len(model.mesh.getNodes()[0]),
                  lines=len(model.mesh.getElementsByType(1)[0]),
                  triangles=len(model.mesh.getElementsByType(2)[0]),
                  tetrahedra=len(model.mesh.getElementsByType(4)[0]))
    atomic_json(final.with_suffix(".json"), record)
    print(name, record["nodes"], record["triangles"], record["tetrahedra"], flush=True)


def _resume(gmsh, work, binding):
    for dim, name in ((3, "raw"), (2, "surface"), (1, "curve")):
        path = work / (name + ".msh")
        if path.with_suffix(".json").exists():
            record = load_json(path.with_suffix(".json"))
            if (record.get("feedback") != binding.get("feedback")
                    or record.get("recover_skin") != binding.get("recover_skin")
                    or record.get("grade_strips") != binding.get("grade_strips")
                    or record.get("source_policy") != binding.get("source_policy")
                    or record.get("geometry_report") != binding.get("geometry_report")
                    or any(record.get(k) != v for k, v in binding.items())
                    or record["stage"] != name or record["mesh_sha256"] != digest(path)):
                raise ValueError("CAD source, mesh bytes or settings differ from checkpoint")
            gmsh.merge(str(path))
            return dim
    return 0


def _graded_audit(model, work, *, resume, stage="oriented"):
    """Checkpoint the first full audit ahead of an expensive fresh import.

    Only reuse it for the same checked Tet file and recipe. The
    independently loaded seed must still pass _measure and match exactly.
    """
    from caelab_mesher.adapters.gmsh_joint_repair import _measure

    checkpoint = load_json(work / f"{stage}.json")
    path = work / f"{stage}-audit.json"
    if resume and path.is_file():
        previous = load_json(path)
        if previous.get("checkpoint") == checkpoint:
            return previous["audit"]
    audit = _measure(model)
    atomic_json(path, {"checkpoint": checkpoint, "audit": audit})
    return audit


def _generate(gmsh, args, binding):
    from caelab_mesher.adapters.gmsh_joint_repair import _load, _measure, _save

    model = _load(gmsh, args.source)
    for key, value in binding["settings"].items():
        gmsh.option.setNumber(key, value)
    work = args.work
    dim = _resume(gmsh, work, binding) if args.resume else 0
    if args.recover_skin:
        from .industrial_skin import fill_missing, orient_and_diagnose, resolve_corners, steer_curves
    if dim == 0:
        if args.recover_skin:
            steer_curves(model, args.size)
        if args.grade_strips is not None:
            from .industrial_skin import grade_strips
            refined = grade_strips(model, args.size, args.grade_strips)
        model.mesh.generate(1)
        if args.grade_strips is not None:
            if any(len(model.mesh.getElementsByType(1, e)[0]) < n for e, n in refined.items()):
                raise ValueError("A refined strip edge lost requested intervals")
            atomic_json(work / "strips.json", {"intervals": refined})
        _checkpoint(gmsh, work, binding, "curve")
    if dim < 2:
        model.mesh.generate(2)
        if args.recover_skin:
            filled = fill_missing(model)
            support = resolve_corners(model)
            atomic_json(work / "patches.json", dict(retriangulated=filled, plane_support=support))
        _checkpoint(gmsh, work, binding, "surface")
    faces = [tag for _, tag in model.getEntities(2)]
    status = native_face_completion(model, faces)
    failed = {tag: row for tag, row in status.items() if not row["complete"]}
    if failed:
        atomic_json(work / "failed-faces.json", failed)
        raise ValueError(f"Incomplete CAD face perimeters: {len(failed)}")
    if dim < 3:
        gmsh.option.setNumber("Mesh.MeshOnlyEmpty", 1)
        gmsh.option.setNumber("Mesh.MeshOnlyVisible", 1)
        model.setVisibility(model.getEntities(), 0, recursive=False)
        model.setVisibility(model.getEntities(3), 1, recursive=False)
        model.mesh.generate(3)
        _checkpoint(gmsh, work, binding, "raw")
        # The 3D kernel may alter the surface while recovering constraints.
        if any(not r["complete"] for r in native_face_completion(model, faces).values()):
            raise ValueError("3D boundary recovery broke the CAD face perimeter")
    if binding["source_sha256"] != digest(args.source):
        raise ValueError("CAD source changed during meshing")
    if args.recover_skin:
        diagnostics = orient_and_diagnose(model)
        _checkpoint(gmsh, work, binding, "oriented")
        atomic_json(work / "incidence.json", diagnostics)
    try:
        if (args.grade_strips is not None or binding.get("feedback")) and not args.smooth_interior:
            stats = _graded_audit(model, work, resume=args.resume)
        else:
            stats = _measure(model)
    except ValueError as error:
        atomic_json(work / "rejected.json", dict(binding, reason=str(error),
                    production_approved=False))
        raise
    smoothing = None
    if args.smooth_interior:
        from .industrial_skin import smooth_interior
        stats, smoothing = smooth_interior(model, stats)
        atomic_json(work / "interior.json", smoothing)
    if "geometry_report" in binding:
        from .industrial_skin import candidate_geometry, save_candidate
        geometry = candidate_geometry(model, binding["geometry_report"], args.candidate_of)
        seed = save_candidate(gmsh, args.source, work / "candidate-seed.msh", stats, geometry)
    else:
        seed = _save(gmsh, args.source, work / "seed.msh", stats, {})
    atomic_json(work / "result.json", dict(binding, seed=seed, faces=len(faces), interior=smoothing,
                production_approved=False, quality_deficits=stats["below"]))
    print("verified seed", stats["tets"], "deficient", stats["below"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--size", type=float, required=True)
    parser.add_argument("--circle-points", type=int, default=20)
    parser.add_argument("--curve-points", type=int, default=3)
    parser.add_argument("--curvature-points", type=int, default=0,
                        help="Optional target elements per full turn of local surface curvature")
    parser.add_argument("--minimum-size", type=float, default=0.,
                        help="Positive sizing-field floor required with curvature sampling")
    parser.add_argument("--algorithm", type=int, choices=(5, 6), default=5)
    parser.add_argument("--retries", type=int, default=7)
    parser.add_argument("--recover-skin", action="store_true",
                        help="Adapt narrow trims and recover small simple CAD wires")
    parser.add_argument("--grade-strips", type=float, metavar="ASPECT",
                        help="Refine long lines and arcs in units of transverse spacing (requires --recover-skin)")
    parser.add_argument("--candidate-of", type=Path,
                        help="Original STEP used by industrial_ruled.py to generate the input BREP")
    parser.add_argument("--smooth-interior", action="store_true",
                        help="Try batched interior smoothing after validation, preserving every boundary point")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seconds", type=float, default=180)
    args = parser.parse_args(argv)
    if args.grade_strips is not None and (not args.recover_skin or
            not math.isfinite(args.grade_strips) or args.grade_strips < 1):
        parser.error("--grade-strips requires --recover-skin and a finite aspect >= 1")
    settings = _settings(args)
    configure_limits(args.seconds)
    import gmsh

    binding = dict(source_policy="original_geometry", source_sha256=digest(args.source),
                   gmsh_version=gmsh.__version__, settings=settings)
    if args.recover_skin:
        binding["recover_skin"] = True
    if args.grade_strips is not None:
        binding["grade_strips"] = {"recipe": "analytic-interval-v1", "aspect": args.grade_strips}
    report = args.source.with_suffix(".json")
    record = load_json(report) if report.exists() else {}
    if args.candidate_of or (isinstance(record, dict)
                             and ("candidate_sha256" in record
                                  or record.get("exact_original_geometry") is False)):
        if (not args.candidate_of or record["original_sha256"] != digest(args.candidate_of)
                or record["candidate_sha256"] != binding["source_sha256"]
                or record["exact_original_geometry"] is not False
                or record["original_cad_vertices_unchanged"] is not True):
            raise ValueError("Require the original STEP, candidate BREP and matching deviation report")
        binding.update(source_policy="explicit_geometry_candidate", geometry_report=record)
    if not args.resume:
        args.work.mkdir(parents=True)
    with work_lock(args.work):
        gmsh.initialize(["", "-nt", "1"], readConfigFiles=False)
        try:
            gmsh.option.setNumber("General.Verbosity", 2)
            _generate(gmsh, args, binding)
        finally:
            gmsh.finalize()


if __name__ == "__main__":
    main()
