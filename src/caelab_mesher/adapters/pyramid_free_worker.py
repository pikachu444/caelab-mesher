"""Build and reopen a pyramid-free MSH from a single STEP/BREP or a saved Tet4 checkpoint.

Run with PYTHONPATH=src and the project's [cad] dependencies. The output directory
must be new. It contains report.json and, on acceptance, mesh.msh (MSH 4.1).
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from ..reconstruction.worker_limits import arm_worker_limits, alarm_deadline_expired, with_worker_deadline

if __name__ == "__main__":
    arm_worker_limits()

import gmsh
import numpy as np

from caelab_mesher.adapters.pyramid_free_mesh import (
    MIN_TET_SICN, audit_reopened_model, inherited_tet_quality, refine_tetrahedral_model,
)
from caelab_mesher.adapters.pyramid_free_netgen import summarize_netgen_log
from caelab_mesher.adapters.pyramid_free_provenance import (
    bind_gmsh_seed, digest, generation_record, read_seed_geometry_provenance, validate_seed_source,
)
from caelab_mesher.reconstruction.tet_seed_repair import fixed_facet_sicn_bounds


def save_report(output, report):
    """Keep the last completed stage readable if meshing or the host stops."""
    pending = output / "report.json.pending"
    with pending.open("w", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(output / "report.json")


def cad_seed(source, *, maximum=None):
    model = gmsh.model
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
    model.occ.importShapes(str(source))
    model.occ.synchronize()
    solids = model.getEntities(3)
    if len(solids) != 1:
        raise ValueError("Select one closed CAD solid")
    box = model.getBoundingBox(-1, -1)
    diagonal = math.dist(box[:3], box[3:])
    for name, value in {
        "Mesh.MeshSizeMax": diagonal / 20 if maximum is None else maximum,
        "Mesh.MeshSizeMin": diagonal / 200 if maximum is None else min(maximum / 10, diagonal / 200),
        "Mesh.MeshSizeFromCurvature": 12,
        "Mesh.Algorithm3D": 1,
        "Mesh.Optimize": 1,
        "Mesh.OptimizeNetgen": 1,
    }.items():
        gmsh.option.setNumber(name, value)
    model.mesh.generate(3)
    return model.occ.getMass(*solids[0])


def checkpoint_seed(source):
    """Restore the archived Netgen Tet4 domain and every zero-based CAD face ID."""
    model = gmsh.model
    with np.load(source, allow_pickle=False) as data:
        if any(len(data[key]) for key in ("hexahedra", "wedges", "pyramids", "quads")):
            raise ValueError("Checkpoint must contain only Tet4 cells and a Tri3 skin")
        exact, body_ids = data["cad_body_volumes"], data["body_ids"]
        tets, faces, ids, points = (data[k] for k in ("tetrahedra", "triangles", "face_ids", "points"))
        if exact.shape != (1,) or body_ids.shape != (len(tets),) or np.any(body_ids != 0):
            raise ValueError("Expected one complete checkpoint body")
        if not np.isfinite(exact[0]) or exact[0] <= 0:
            raise ValueError("Expected positive finite checkpoint CAD volume")
        if not np.isfinite(points).all() or points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Invalid checkpoint coordinates")
        if tets.ndim != 2 or tets.shape[1] != 4 or faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("Invalid checkpoint connectivity")
        if ids.shape != (len(faces),) or ids.dtype.kind not in "iu":
            raise ValueError("Invalid checkpoint CAD face labels")
        tags = np.unique(ids)
        if not np.array_equal(tags, np.arange(len(data["cad_face_areas"]))):
            raise ValueError("Incomplete CAD face groups in checkpoint")
        if any(
            block.dtype.kind not in "iu"
            or not len(block)
            or block.min() < 0
            or block.max() >= len(points)
            for block in (tets, faces)
        ):
            raise ValueError("Invalid checkpoint node index")
        edges, edge_ids = None, None
        if "boundary_edge_ids" in data:
            edge_ids, edges = data["boundary_edge_ids"], data["boundary_edges"]
            if (
                edges.ndim != 2
                or edges.shape[1] != 2
                or edges.dtype.kind not in "iu"
                or edge_ids.shape != (len(edges),)
                or edge_ids.dtype.kind not in "iu"
                or (len(edges) and (edges.min() < 0 or edges.max() >= len(points) or edge_ids.min() < 0))
            ):
                raise ValueError("Invalid checkpoint CAD curve connectivity")
            for tag in np.unique(edge_ids):
                model.addDiscreteEntity(1, int(tag) + 1)
        for tag in tags:
            model.addDiscreteEntity(2, int(tag) + 1)
        model.addDiscreteEntity(3, 1, (tags + 1).tolist())
        model.mesh.addNodes(3, 1, np.arange(1, len(points) + 1), points.ravel())
        if edges is not None:
            for tag in np.unique(edge_ids):
                model.mesh.addElementsByType(int(tag) + 1, 1, [], (edges[edge_ids == tag] + 1).ravel())
        for tag in tags:
            model.mesh.addElementsByType(int(tag) + 1, 2, [], (faces[ids == tag] + 1).ravel())
        model.mesh.addElementsByType(1, 4, [], (tets + 1).ravel())
        model.mesh.reclassifyNodes()
        return float(exact[0])


def original_cad_reference(path, *, volume_reference=None):
    if path.suffix.lower() not in {".step", ".stp", ".brep"} or not path.is_file():
        raise ValueError("Expected the original STEP or BREP reference")
    gmsh.model.add("reference-cad")
    try:
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        solids = gmsh.model.getEntities(3)
        if len(solids) != 1:
            raise ValueError("Expected one solid in original CAD reference")
        volume = gmsh.model.occ.getMass(*solids[0])
        if volume_reference is not None:
            from .gmsh_volume_reference import select
            volume = select(gmsh, path, volume, {}, required=volume_reference)
        return {
            "input": path.name,
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "volume": volume,
            "faces": len(gmsh.model.getEntities(2)),
        }
    finally:
        gmsh.model.remove()


def fresh_netgen_seed(source, output, size, python, timeout, report, sizing="auto", *,
                      boundary_tolerance_mm=0.):
    if not math.isfinite(boundary_tolerance_mm) or boundary_tolerance_mm < 0:
        raise ValueError("Boundary tolerance must be finite and nonnegative")
    from caelab_mesher.reconstruction.geometry_runtime import netgen_runtime
    python, env, _ = netgen_runtime(python=python)
    src = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src, env.get("PYTHONPATH"))))
    # Keep completed seed archives outside the temporary mixed-mesh staging
    # area. They can be resumed through the existing NPZ input path.
    policies = ("stock", "trim") if sizing == "auto" else (sizing,)
    attempts = report["seed_attempts"] = []
    env = with_worker_deadline(env, timeout)
    start = monotonic()

    def generate(policy, *, feature_sizing=False, repair_seed=None):
        seed = output / f"seed-{policy}.npz"
        log = output / f"netgen-{policy}.log"
        command = [str(python), "-u", "-X", "faulthandler", "-m",
                   "caelab_mesher.adapters.pyramid_free_netgen", str(source), str(seed), str(size)]
        if feature_sizing:
            command.append("--feature-sizing")
        if repair_seed is not None:
            command.extend(("--repair-seed", str(repair_seed)))
            if policy == "cavity":
                command.extend(("--repair-kind", "cavity"))
            else:
                if boundary_tolerance_mm > 0:
                    command.append("--defer-boundary-quality")
                command.extend(("--repair-kind", "boundary"))
        attempt_start = monotonic()
        remaining = None if timeout is None else timeout - (attempt_start - start)
        if remaining is not None and remaining <= 0:
            raise ValueError(f"Netgen seed exceeded {timeout:g} s")
        attempt_env = with_worker_deadline(env, remaining)
        report.update(stage="seed_running", active_seed_policy=policy)
        save_report(output, report)
        with log.open("wb") as stream:
            try:
                result = subprocess.run(command, env=attempt_env, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=remaining, check=False)
                code = None if alarm_deadline_expired(result.returncode, attempt_env) else result.returncode
            except subprocess.TimeoutExpired:
                code = None
        report["seed_seconds"] = round(monotonic() - start, 3)
        attempt = dict(sizing=policy, log=log.name, seconds=round(monotonic() - attempt_start, 3),
                       exit_code=code, timed_out=code is None, **summarize_netgen_log(log))
        plan = seed.with_suffix(".plan.json")
        if plan.is_file():
            attempt["retry_plan"] = json.loads(plan.read_text(encoding="utf8"))
        attempts.append(attempt)
        save_report(output, report)
        if code == 0 and seed.is_file():
            return seed, attempt
        if code == 0:
            raise ValueError(f"Netgen worker returned without a Tet4 seed (see {log.name})")
        return None, attempt

    def select(seed, attempt):
        with np.load(seed, allow_pickle=False) as data:
            report["netgen"] = str(data["netgen_version"])
            if "cad_domain_selection" in data:
                report["cad_domain_selection"] = json.loads(str(data["cad_domain_selection"]))
        report.update(stage="seed_saved", seed_checkpoint=seed.name,
                      selected_seed_policy=attempt["sizing"],
                      seed_checkpoint_sha256=sha256(seed.read_bytes()).hexdigest())
        save_report(output, report)

    for policy in policies:
        seed, attempt = generate(policy, feature_sizing=policy == "trim")
        code = attempt["exit_code"]
        if seed is not None:
            select(seed, attempt)
            exact = checkpoint_seed(seed)
            quality = attempt["quality"] = inherited_tet_quality(gmsh.model)
            save_report(output, report)
            break
        if code is None:
            raise ValueError(f"Netgen seed exceeded {timeout:g} s (see {attempt['log']})")
        if code <= 0 or not (attempt["surface_error_faces"] or
                             "boundary mesh is overlapping" in attempt["kernel_message"]):
            break
    if seed is None:
        raise ValueError(f"Netgen seed failed (exit {code}): {attempt['kernel_message']} (see {attempt['log']})")

    # First distinguish an obstruction in the fixed boundary from one in the
    # Tet connectivity. Both bounded repairs share the total seed budget.
    def score(value):
        return min(value["min_abs_sicn"] / MIN_TET_SICN, value["min_corner_sj"] / .025)

    if sizing == "auto" and score(quality) < 1 - 1e-10:
        if timeout is not None and monotonic() - start >= timeout:
            report["quality_retry_skipped"] = "Shared seed time budget exhausted"
        else:
            with np.load(seed, allow_pickle=False) as data:
                bounds = fixed_facet_sicn_bounds(data["points"], data["triangles"])
            repair = "tangent" if np.any(bounds < MIN_TET_SICN) else "cavity"
            candidate, retry = generate(repair, feature_sizing=policy == "trim", repair_seed=seed)
            if candidate is not None:
                original_model = gmsh.model.getCurrent()
                candidate_model = repair + "-seed"
                gmsh.model.add(candidate_model)
                try:
                    new_exact = checkpoint_seed(candidate)
                    new_quality = retry["quality"] = inherited_tet_quality(gmsh.model)
                    if score(new_quality) > score(quality):
                        gmsh.model.setCurrent(original_model)
                        gmsh.model.remove()
                        gmsh.model.setCurrent(candidate_model)
                        exact, seed, attempt = new_exact, candidate, retry
                        retry["selected"] = True
                    else:
                        gmsh.model.remove()
                        gmsh.model.setCurrent(original_model)
                        retry["selected"] = False
                except Exception:
                    # A malformed retry cannot discard the completed first
                    # seed. Preserve it for a subsequent diagnostic/restart.
                    gmsh.model.remove()
                    gmsh.model.setCurrent(original_model)
                    raise
            select(seed, attempt)
    return exact


def _finish_native(output, report, reference, exact, face_counts):
    seed_info, expected_skin = refine_tetrahedral_model(gmsh.model)
    curves = seed_info.pop("oriented_curves")
    report.update(seed_info, stage="auditing_saved_mesh", storage_backend="gmsh_full_model")
    save_report(output, report)
    with TemporaryDirectory(dir=output) as directory:
        candidate = Path(directory) / "mesh.msh"
        gmsh.write(str(candidate))
        gmsh.clear()
        gmsh.open(str(candidate))
        report.update(audit_reopened_model(gmsh.model,
            cad_volume=reference["volume"] if reference else exact,
            source_face_counts=face_counts, expected_skin=expected_skin, expected_curves=curves))
        mesh_volume = sum(q["volume"] for q in report["quality"].values())
        report["relative_seed_mesh_volume_error"] = abs(mesh_volume / report["seed_mesh_volume"] - 1)
        if report["relative_seed_mesh_volume_error"] > 1e-9:
            report["failed"].append("Tet subdivision volume conservation")
            report["accepted"] = False
        if reference is not None:
            report["relative_checkpoint_volume_error"] = abs(mesh_volume / exact - 1)
            if report["relative_checkpoint_volume_error"] > .03:
                report["failed"].append("checkpoint CAD volume")
                report["accepted"] = False
        if report["accepted"]:
            candidate.replace(output / "mesh.msh")
            report["mesh_sha256"] = digest(output / "mesh.msh")


def _finish_stream(output, report, reference, exact, preview_output=None, *, defer_audit=False):
    import gc
    from caelab_mesher.adapters.pyramid_free_stream import prepare_stream_seed, write_pyramid_free_msh, atomic_json
    from caelab_mesher.adapters.pyramid_free_stream_inspect import inspect_stream_mesh
    from caelab_mesher.adapters.pyramid_free_resume import save_completed_stream_checkpoint

    prepared = prepare_stream_seed(gmsh.model, source_cad=output / report["source_cad"] if reference is not None else None)
    report.update(vertex_order=prepared.vertex_order, storage_backend="chunked_msh41")
    gmsh.finalize()
    last_update, previous_stage = 0., None

    def progress(value):
        nonlocal last_update, previous_stage
        now = monotonic()
        if now - last_update >= 1. or value["stage"] != previous_stage:
            report.update(value)
            save_report(output, report)
            last_update, previous_stage = now, value["stage"]

    candidate = output / "mesh-unverified.msh"
    manifest = write_pyramid_free_msh(candidate, prepared.points, prepared.tetrahedra,
        prepared.entity_cells, prepared.entities, progress=progress)
    # Anchor the complete writer before freeing its arrays or starting a long
    # native audit. A new process can validate these same bytes after a stop.
    save_completed_stream_checkpoint(output, report, manifest, checkpoint_cad_volume=exact)
    if defer_audit:
        return
    manifest = report["stream_manifest"]
    del prepared
    gc.collect()
    reference = reference or {"volume": exact, "faces": len(manifest["source_face_counts"])}
    result = inspect_stream_mesh(candidate, manifest, reference, report["seed_mesh_volume"],
                                 output=preview_output, progress=progress)
    report.update(result["audit"])
    mesh_volume = sum(q["volume"] for q in report["quality"].values())
    report["relative_checkpoint_volume_error"] = abs(mesh_volume / exact - 1)
    if report["relative_checkpoint_volume_error"] > .03:
        report["failed"].append("checkpoint CAD volume")
        report["accepted"] = False
    if report["accepted"]:
        candidate.replace(output / "mesh.msh")
        report["mesh_sha256"] = digest(output / "mesh.msh")
        manifest["path"] = "mesh.msh"
        if preview_output is not None:
            result.update(mesh_sha256=report["mesh_sha256"], compact_sha256=digest(preview_output / "mesh.npz"))
            atomic_json(preview_output / "result.json", result)


def _repair_fresh_gmsh(source, output, report):
    """Recover only a failing fresh seed, without changing caller checkpoints."""
    from .gmsh_joint_repair import repair_attached
    from ..reconstruction.worker_limits import environment_deadline

    deadline = monotonic() + 120.
    inherited = environment_deadline(os.environ)
    if inherited is not None:
        deadline = min(deadline, inherited)
    state = dict(source_sha256=report["sha256"], attempts=[], stage="initializing")
    report.update(stage="repairing_gmsh_seed", joint_repair=state)

    def publish():
        if "checkpoint" in state:
            seed = state["checkpoint"]
            report.update(seed_checkpoint=seed["path"], seed_checkpoint_sha256=seed["sha256"],
                          seed_source_binding=validate_seed_source(output / seed["path"], source))
        save_report(output, report)

    publish()
    try:
        repair_attached(gmsh, source, output, state, deadline=deadline, topology=True, publish=publish,
                        fresh_default=True)
    finally:
        gmsh.option.setNumber("Mesh.SaveParametric", 0)
    publish()
    if state["stage"] != "seed_quality_passed":
        report.update(rejected_stage="seed_quality")
        raise ValueError("Repaired Tet4 checkpoint still fails the required quality floors")


def _refine_fresh_volume(output, report, exact):
    """Only refine an original Gmsh mesh that would miss the CAD volume gate."""
    mesh = gmsh.model.mesh
    ids = mesh.getElementsByType(4)[0]
    volume = float(np.abs(mesh.getElementQualities(ids, "volume")).sum())
    if not (np.isfinite(exact) and exact > 0. and np.isfinite(volume) and abs(volume/exact-1.) > .03):
        return
    from .gmsh_volume_refinement import refine_volume

    state = dict(initial_volume=volume, cad_volume=exact, initial_relative_error=abs(volume/exact-1.),
                 applied=False)
    report.update(stage="refining_cad_face_volume", volume_refinement=state)
    save_report(output, report)
    if refine_volume(gmsh.model, exact, report["gmsh_size_mm"], state):
        state["refined_volume"] = float(np.abs(mesh.getElementQualities(
            mesh.getElementsByType(4)[0], "volume")).sum())
        if abs(state["refined_volume"]/exact-1.) > .03:
            raise ValueError("Native refinement failed the CAD volume limit")
    save_report(output, report)


def _try_boundary_tolerance(output, report, source_cad, tolerance, seconds):
    from caelab_mesher.adapters.pyramid_free_tolerance import repair_boundary_tolerance
    if "seed_checkpoint" not in report:
        seed = output / "seed-before-tolerance.msh"
        gmsh.write(str(seed))
        bind_gmsh_seed(seed, source_cad, volume_reference=report.get("cad_volume_reference"))
        report.update(seed_checkpoint=seed.name, seed_checkpoint_sha256=digest(seed))
    seed = output / report["seed_checkpoint"]
    report.update(stage="repairing_boundary_with_tolerance")
    save_report(output, report)
    try:
        attempt = repair_boundary_tolerance(gmsh.model, source_cad, tolerance,
            source_seed=seed, source_record=report, max_seconds=seconds)
    except (ValueError, TimeoutError) as error:
        report["boundary_tolerance_attempt"] = {"accepted": False, "error": str(error)}
        save_report(output, report)
        return
    report["boundary_tolerance_attempt"] = attempt
    if attempt.get("accepted") and attempt.get("applied"):
        geometry = attempt if attempt.get("exact_original_geometry") is False else report.get("geometry_provenance")
        repaired = output / "seed-tolerance.msh"
        gmsh.write(str(repaired))
        bind_gmsh_seed(repaired, source_cad, geometry_provenance=geometry,
                       volume_reference=report.get("cad_volume_reference"))
        report.update(seed_checkpoint=repaired.name, seed_checkpoint_sha256=digest(repaired),
                      selected_seed_policy="boundary_tolerance",
                      seed_source_binding=validate_seed_source(repaired, source_cad))
        if geometry is not None:
            report["geometry_provenance"] = geometry
    save_report(output, report)


def _retry_tangent_trims(source, output, report, tolerance):
    """Only entered for an unaccepted fresh Gmsh seed and an explicit tolerance."""
    from .gmsh_tangent_grading import retry, tangent_groups
    maximum = report["gmsh_size_mm"]
    if not 0 < tolerance < maximum:
        return
    groups = tangent_groups(gmsh.model, tolerance)
    if not groups:
        return
    report.update(stage="grading_tangent_trims", tangent_trim_groups=groups)
    save_report(output, report)
    # The failing seed has already been archived. Preserve it independently
    # from the parametric reference and the final tolerance-adjusted seed.
    result = retry(gmsh, source, output, maximum, tolerance, groups)
    seed = output / "bounded.msh"
    report.update(tangent_trim_retry=result, seed_checkpoint=seed.name,
                  seed_checkpoint_sha256=result["seed_sha256"],
                  seed_source_binding=validate_seed_source(seed, source),
                  selected_seed_policy="tangent_trim_grading",
                  geometry_provenance=result["geometry_provenance"])
    save_report(output, report)


def build(source, output, *, reference_cad=None, netgen_size=None, netgen_python=None, gmsh_size=None,
          resume_gmsh_size=None, reuse_placed_seed=None,
          seed_timeout=None, netgen_sizing="auto", audit_rejected_seed=False,
          storage_mode="auto", preview_output=None, boundary_tolerance_mm=0., defer_stream_audit=False,
          allow_two_face_template=False):
    if type(allow_two_face_template) is not bool:
        raise ValueError("Expected a boolean two-face compatibility flag")
    is_checkpoint = source.suffix.lower() in {".npz", ".msh"}
    if source.suffix.lower() not in {".step", ".stp", ".brep", ".npz", ".msh"} or not source.is_file():
        raise ValueError("Expected a STEP, BREP or bound Tet4 NPZ/MSH input")
    if reference_cad is not None and not is_checkpoint:
        raise ValueError("A separate original CAD reference is used only with a Tet4 checkpoint")
    if source.suffix.lower() == ".msh" and reference_cad is None:
        raise ValueError("A saved MSH Tet seed requires its original CAD reference")
    if defer_stream_audit and (storage_mode != "stream" or reference_cad is None
                               or not is_checkpoint or preview_output is not None):
        raise ValueError("Staged writing requires a bound stream checkpoint and no preview")
    if storage_mode not in {"auto", "native", "stream"}:
        raise ValueError("Expected auto, native or stream storage")
    if not math.isfinite(boundary_tolerance_mm) or boundary_tolerance_mm < 0:
        raise ValueError("Boundary tolerance must be finite and nonnegative")
    if boundary_tolerance_mm > 0 and is_checkpoint and reference_cad is None:
        raise ValueError("A boundary tolerance requires the original CAD reference")
    if gmsh_size is not None:
        if netgen_size is not None or is_checkpoint or not math.isfinite(gmsh_size) or gmsh_size <= 0:
            raise ValueError("Gmsh requires a fresh STEP/BREP and a positive exclusive maximum size")
    if reuse_placed_seed is not None and (gmsh_size is None or source.suffix.lower() != ".brep"):
        raise ValueError("Reusing a placement requires a fresh BREP and explicit Gmsh size")
    if netgen_size is not None:
        if is_checkpoint or not math.isfinite(netgen_size) or netgen_size <= 0:
            raise ValueError("Use a positive Netgen target size in mm with a STEP/BREP input")
    elif netgen_python is not None or seed_timeout is not None or netgen_sizing != "auto":
        raise ValueError("Netgen worker options require --netgen-size-mm")
    if netgen_sizing not in {"auto", "stock", "trim"}:
        raise ValueError("Netgen sizing must be auto, stock or trim")
    if seed_timeout is not None and (not math.isfinite(seed_timeout) or seed_timeout <= 0):
        raise ValueError("Seed timeout must be finite and positive")
    legacy_record = generation_record(source.parent) if is_checkpoint else None
    if resume_gmsh_size is not None:
        from .pyramid_free_assembly import _GMSH_SEEDS, _check_geometry
        if (source.suffix.lower() != ".msh" or not legacy_record
                or legacy_record.get("stage") not in {"seed_saved", "seed_quality_checked", "subdividing", "writing"}
                or legacy_record.get("seed") not in _GMSH_SEEDS
                or not math.isfinite(resume_gmsh_size) or resume_gmsh_size <= 0.
                or legacy_record.get("gmsh_size_mm") != resume_gmsh_size
                or legacy_record.get("gmsh_automatic_size") is not False
                or legacy_record.get("seed_checkpoint") != source.name):
            raise ValueError("Missing the matching interrupted Gmsh generation report")
        _check_geometry(legacy_record, source, digest(reference_cad), boundary_tolerance_mm)
    output.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    report = {
        "input": source.name,
        "source_original_path": str(source.resolve()),
        "original_input_paths": [str(source.resolve())] + ([str(reference_cad.resolve())] if reference_cad is not None else []),
        "sha256": sha256(source.read_bytes()).hexdigest(),
        "gmsh": gmsh.__version__,
        "method": "ordered-simplex-thirding",
        "seed": "REA Tet4 checkpoint" if is_checkpoint else "Gmsh Delaunay",
        "stage": "initializing",
        "requested_boundary_tolerance_mm": boundary_tolerance_mm,
    }
    if gmsh_size is not None:
        report.update(gmsh_size_mm=gmsh_size, gmsh_automatic_size=False)
    if netgen_size is not None:
        report.update(seed="Netgen OCC", netgen_size_mm=netgen_size)
    if not is_checkpoint:
        saved_source = output / ("source" + source.suffix.lower())
        shutil.copyfile(source, saved_source)
        report["source_cad"] = saved_source.name
        # Both native readers use the archived bytes, so a caller changing the
        # original path cannot silently change a retry's geometry.
        source = saved_source
    elif reference_cad is not None:
        saved_source = output / ("source" + reference_cad.suffix.lower())
        shutil.copyfile(reference_cad, saved_source)
        report["source_cad"] = saved_source.name
        reference_cad = saved_source
    if is_checkpoint:
        saved_seed = output / ("seed-input" + source.suffix.lower())
        shutil.copyfile(source, saved_seed)
        source = saved_seed
        report.update(seed_checkpoint=saved_seed.name,
                      seed_checkpoint_sha256=sha256(saved_seed.read_bytes()).hexdigest())
    report["sha256"] = sha256(source.read_bytes()).hexdigest()
    save_report(output, report)
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.SaveAll", 1)
        if netgen_size is not None:
            reference_cad = source
        from .gmsh_volume_reference import read_receipt, select
        seed_record = (legacy_record if legacy_record and
                       legacy_record.get("seed_checkpoint") == report["input"] else None)
        receipt = read_receipt(source, seed_record) if is_checkpoint else None
        if (receipt is not None and seed_record is not None
                and seed_record.get("seed_checkpoint_sha256") != report["seed_checkpoint_sha256"]):
            raise ValueError("The seed carrying the OCCT volume reference changed")
        if resume_gmsh_size is not None:
            if (digest(reference_cad) != legacy_record.get("sha256")
                    or digest(source) != legacy_record.get("seed_checkpoint_sha256")
                    or receipt != legacy_record.get("cad_volume_reference")):
                raise ValueError("The interrupted Gmsh seed or original CAD changed")
            report.update(sha256=legacy_record["sha256"], gmsh_size_mm=resume_gmsh_size,
                          gmsh_automatic_size=False, seed=legacy_record["seed"], resumed_gmsh_seed=True)
            if report["seed"] == "Gmsh placed Tet4":
                report["placement"] = legacy_record["placement"]
        if receipt is not None:
            report["cad_volume_reference"] = receipt
        reference = (original_cad_reference(reference_cad, volume_reference=receipt)
                     if reference_cad is not None else None)
        if is_checkpoint and reference_cad is not None:
            report["seed_source_binding"] = validate_seed_source(source, reference_cad, record=legacy_record)
            geometry = read_seed_geometry_provenance(source)
            if geometry is not None:
                if boundary_tolerance_mm > 0 and max(geometry[k] for k in (
                    "maximum_boundary_displacement_mm", "maximum_changed_node_curve_distance_mm",
                    "maximum_changed_node_face_distance_mm")) > boundary_tolerance_mm:
                    raise ValueError("The saved repair exceeds this tolerance; resume its unregularized seed")
                report["geometry_provenance"] = geometry
        gmsh.model.add("seed")
        if netgen_size is not None:
            seed_options = ({"boundary_tolerance_mm": boundary_tolerance_mm}
                            if boundary_tolerance_mm > 0 else {})
            exact = fresh_netgen_seed(source, output, netgen_size, netgen_python, seed_timeout, report,
                                      netgen_sizing, **seed_options)
            report["seed_source_binding"] = validate_seed_source(output / report["seed_checkpoint"], source)
        else:
            if source.suffix.lower() == ".npz":
                exact = checkpoint_seed(source)
            elif source.suffix.lower() == ".msh":
                gmsh.open(str(source))
                if set(gmsh.model.mesh.getElementTypes(3)) != {4} or set(gmsh.model.mesh.getElementTypes(2)) != {2}:
                    raise ValueError("A saved MSH seed must contain Tet4 volume and Tri3 boundary")
                exact = reference["volume"]
            elif reuse_placed_seed is not None:
                from .gmsh_placement import reuse
                state = dict(applied=False)
                report.update(stage="placing_unadjusted_seed", seed="Gmsh placed Tet4", placement=state)
                save_report(output, report)
                exact = reuse(gmsh, source, reuse_placed_seed, gmsh_size, boundary_tolerance_mm, state)
                if state["target_sha256"] != report["sha256"]:
                    raise ValueError("The target placement changed during generation")
                exact = select(gmsh, source, exact, report)
                save_report(output, report)
            else:
                try:
                    exact = cad_seed(source) if gmsh_size is None else cad_seed(source, maximum=gmsh_size)
                    if 4 not in gmsh.model.mesh.getElementTypes(3):
                        raise ValueError("No Tet4 seed elements")
                except Exception as error:  # Gmsh can fail during boundary recovery.
                    if isinstance(error, (InterruptedError, TimeoutError, MemoryError)):
                        raise
                    if not allow_two_face_template:
                        report["seed_failure"] = dict(
                            code="boundary_refinement_required", cause=str(error),
                            next_stage="edge_or_surface_refinement")
                        raise ValueError(f"Tet4 seed failed. Refine CAD edges or surface facets. {error}") from error
                    from .gmsh_two_face import eligible, recover
                    if not eligible(gmsh.model):
                        raise
                    state = dict(initial_error=str(error))
                    report.update(stage="sweeping_two_face_sections", two_face_sweep=state)
                    save_report(output, report)
                    exact = recover(gmsh.model, gmsh.option.getNumber("Mesh.MeshSizeMax"), state)
                    report.update(seed="Gmsh two-face section sweep", selected_seed_policy="two_face_sections")
                report.update(gmsh_size_mm=gmsh.option.getNumber("Mesh.MeshSizeMax"),
                              gmsh_automatic_size=gmsh_size is None)
                exact = select(gmsh, source, exact, report)
                if not audit_rejected_seed and report["seed"] == "Gmsh Delaunay":
                    _refine_fresh_volume(output, report, exact)
        if reference is not None:
            report.update(reference_cad=reference, checkpoint_cad_volume=exact)
            if reference["faces"] != len(gmsh.model.getEntities(2)):
                raise ValueError("Face count does not match the supplied original CAD reference")
        seed_quality = inherited_tet_quality(gmsh.model)
        # Try exact CAD recovery only where the existing parent gate would reject.
        # Leave successful generation, explicit tolerance, audit and replay unchanged.
        if (not is_checkpoint and netgen_size is None and not audit_rejected_seed
                and boundary_tolerance_mm == 0 and (seed_quality["min_abs_sicn"] < MIN_TET_SICN - 1e-10
                                                    or seed_quality["min_corner_sj"] < .025 - 1e-10)):
            report.update(seed_quality_before_repair=seed_quality)
            _repair_fresh_gmsh(source, output, report)
            if "chord_retry" in report["joint_repair"]:
                report["seed"] = "Gmsh HXT after chord refinement"
            seed_quality = inherited_tet_quality(gmsh.model)
        if resume_gmsh_size is None and boundary_tolerance_mm > 0 and (seed_quality["min_abs_sicn"] < MIN_TET_SICN - 1e-10
                                         or seed_quality["min_corner_sj"] < .025 - 1e-10):
            seconds = 180. if seed_timeout is None else min(180., seed_timeout - (monotonic() - start))
            if seconds > 0:
                _try_boundary_tolerance(output, report, reference_cad if is_checkpoint else source,
                                        boundary_tolerance_mm, seconds)
                seed_quality = inherited_tet_quality(gmsh.model)
            else:
                report["boundary_tolerance_attempt"] = {"accepted": False, "error": "Shared seed time budget exhausted"}
        if (not is_checkpoint and netgen_size is None and not audit_rejected_seed
                and boundary_tolerance_mm > 0 and (seed_quality["min_abs_sicn"] < MIN_TET_SICN - 1e-10
                                                   or seed_quality["min_corner_sj"] < .025 - 1e-10)):
            _retry_tangent_trims(source, output, report, boundary_tolerance_mm)
            seed_quality = inherited_tet_quality(gmsh.model)
        report.update(seed_tets=seed_quality["count"], seed_quality=seed_quality)
        seed_volumes = gmsh.model.mesh.getElementQualities(gmsh.model.mesh.getElementsByType(4)[0], "volume")
        if not np.isfinite(seed_volumes).all() or np.any(seed_volumes == 0):
            raise ValueError("The Tet seed contains a degenerate or nonfinite cell")
        report["seed_mesh_volume"] = float(np.abs(seed_volumes).sum())
        report["stage"] = "seed_quality_checked"
        save_report(output, report)
        # Leave borderline cases to the saved-mesh audit to allow for roundoff.
        if not audit_rejected_seed and (seed_quality["min_abs_sicn"] < MIN_TET_SICN - 1e-10
                                       or seed_quality["min_corner_sj"] < .025 - 1e-10):
            problems = (["Tet4 SICN"] if seed_quality["min_abs_sicn"] < MIN_TET_SICN - 1e-10 else [])
            if seed_quality["min_corner_sj"] < .025 - 1e-10:
                problems.append("Tet4 corner Jacobian")
            report.update(failed=problems, rejected_stage="seed_quality")
            raise ValueError(
                f"Parent Tet4 SICN {seed_quality['min_abs_sicn']:.8g} (limit {MIN_TET_SICN:g}), "
                f"corner Jacobian {seed_quality['min_corner_sj']:.8g} (limit 0.025); "
                "its similar Tet4 children inherit this quality"
            )
        face_counts = {
            tag: len(gmsh.model.mesh.getElementsByType(2, tag)[0]) for _, tag in gmsh.model.getEntities(2)
        }
        # A Gmsh-created seed has no Netgen NPZ. Preserve its actual mesh before
        # subdivision so reopening never needs to regenerate an earlier stage.
        receipt = report.get("cad_volume_reference")
        if ("seed_checkpoint" not in report or
                (receipt is not None and read_receipt(output / report["seed_checkpoint"]) != receipt)):
            seed_path = output / "seed.msh"
            gmsh.write(str(seed_path))
            cad = reference_cad if reference_cad is not None else source
            bind_gmsh_seed(seed_path, cad, geometry_provenance=report.get("geometry_provenance"),
                           volume_reference=receipt)
            report["seed_source_binding"] = validate_seed_source(seed_path, cad)
            report.update(seed_checkpoint=seed_path.name,
                          seed_checkpoint_sha256=sha256(seed_path.read_bytes()).hexdigest())
        report["stage"] = "subdividing"
        save_report(output, report)
        memory_budget = int(os.environ.get("CAELAB_MESHER_MEMORY_LIMIT_MIB", "3072")) * 1024**2
        estimate = 128 * 1024**2 + seed_quality["count"] * 10 * 600
        report["estimated_full_model_bytes"] = estimate
        use_stream = storage_mode == "stream" or storage_mode == "auto" and estimate > memory_budget * .7
        if use_stream:
            if defer_stream_audit:
                _finish_stream(output, report, reference, exact, defer_audit=True)
                return report
            _finish_stream(output, report, reference, exact, preview_output)
        else:
            _finish_native(output, report, reference, exact, face_counts)
    except Exception as error:  # noqa: BLE001 - Gmsh reports CAD kernel failures as Exception.
        report.update(accepted=False, error=str(error))
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()
    report["seconds"] = round(monotonic() - start, 3)
    report["stage"] = "complete" if report.get("accepted") else "rejected"
    save_report(output, report)
    return report


def main():
    arm_worker_limits()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--reference-cad", type=Path, help="Original STEP/BREP for a checkpoint CAD volume comparison"
    )
    parser.add_argument("--gmsh-size-mm", type=float, help="Maximum size for a fresh Gmsh Tet4 seed")
    parser.add_argument("--resume-gmsh-size-mm", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--reuse-placed-seed", type=Path,
                        help="Accepted Gmsh package of the same solid in another rigid placement")
    parser.add_argument(
        "--netgen-size-mm", type=float, help="Use stock Netgen OCC for a fresh Tet4 seed at this size"
    )
    parser.add_argument(
        "--netgen-python",
        type=Path,
        help="Interpreter with NumPy and netgen-mesher; defaults to the current interpreter",
    )
    parser.add_argument("--seed-timeout", type=float, help="Seconds allowed for the Netgen seed worker")
    parser.add_argument("--netgen-sizing", choices=("auto", "stock", "trim"), default="auto",
                        help="Auto retries surface failures or diagnosed boundary/connectivity quality issues within one budget")
    parser.add_argument("--audit-rejected-seed", action="store_true",
                        help="Subdivide and audit even when parent Tet4 SICN already precludes acceptance")
    parser.add_argument("--allow-two-face-template", action="store_true",
                        help="Allow legacy two-face replay after a failed Gmsh seed")
    parser.add_argument("--storage-mode", choices=("auto", "native", "stream"), default="auto")
    parser.add_argument("--boundary-tolerance-mm", type=float, default=0.,
                        help="Opt in to bounded CAD curve-node movement; default 0 preserves the original boundary policy")
    parser.add_argument("--preview-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    report = build(
        args.source.resolve(),
        args.output.resolve(),
        reference_cad=args.reference_cad,
        netgen_size=args.netgen_size_mm,
        gmsh_size=args.gmsh_size_mm,
        resume_gmsh_size=args.resume_gmsh_size_mm,
        reuse_placed_seed=args.reuse_placed_seed,
        netgen_python=args.netgen_python,
        seed_timeout=args.seed_timeout,
        netgen_sizing=args.netgen_sizing,
        audit_rejected_seed=args.audit_rejected_seed,
        allow_two_face_template=args.allow_two_face_template,
        storage_mode=args.storage_mode,
        preview_output=args.preview_output,
        boundary_tolerance_mm=args.boundary_tolerance_mm,
    )
    print(json.dumps(report))
    raise SystemExit(0 if report["accepted"] else 1)


if __name__ == "__main__":
    main()
