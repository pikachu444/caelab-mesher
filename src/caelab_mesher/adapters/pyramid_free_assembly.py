"""Generate or resume independent, placed Hex8/Wedge6/Tet4 parts in the CAD runtime.

The assembly is an index into unchanged, independently reopenable MSH packages.
CAD IDs stay zero based. Local MSH tags are one based. No coordinates are welded.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np

from . import gmsh_assembly_map
from .pyramid_free_provenance import read_seed_geometry_provenance, validate_seed_source
from .pyramid_free_stream import Msh41Index, atomic_json, file_digest
from .pyramid_free_package import package_assets, worker_environment
from ..reconstruction.geometry_runtime import netgen_runtime


_GMSH_SEEDS = {"Gmsh Delaunay", "Gmsh HXT after chord refinement", "Gmsh two-face section sweep",
               "Gmsh placed Tet4"}


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _prepare(source, output, size, gap, python, *, defer_pairs=False):
    job = dict(schema="independent-pyramid-free-v1", source_sha256=file_digest(source),
               source="source" + source.suffix.lower(), size_mm=size, search_gap_mm=gap)
    path = output / "job.json"
    if path.exists():
        saved = _read(path)
        if saved != job:
            raise ValueError("Assembly source or options changed. Use a new output directory.")
    else:
        if any(p.name != ".assembly.lock" for p in output.iterdir()):
            raise ValueError("Select an empty directory or a matching assembly job")
        atomic_json(path, job)
    archived = output / job["source"]
    if not archived.exists():
        pending = archived.with_suffix(".pending")
        shutil.copyfile(source, pending)
        pending.replace(archived)
    if file_digest(archived) != job["source_sha256"]:
        raise ValueError("The archived CAD changed")
    inputs = output / "input"
    deferred = defer_pairs and not inputs.exists()
    if deferred:
        inputs = output / "placement"
    if not inputs.exists():
        program, env, _ = netgen_runtime(python=python)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[2]),
                                                          env.get("PYTHONPATH"))))
        with TemporaryDirectory(dir=output) as temp:
            staging = Path(temp) / "input"
            staging.mkdir()
            subprocess.run([program, "-m", "caelab_mesher.adapters.assembly_domains",
                            str(archived), str(staging), str(gap), "--pair-cache", str(output / "face-cache"),
                            *(["--defer-pairs"] if deferred else [])],
                           env=env, check=True)
            if not deferred and (output / "placement").exists():
                # A separate domain extraction must prove identical STEP IDs,
                # BREP bytes and placements before prior part meshes are used.
                prior = _read(output / "placement" / "domains.json")
                if dict(_read(staging / "domains.json"), face_pairs=None) != prior:
                    raise ValueError("Assembly placement changed during face search")
            atomic_json(staging / "binding.json", dict(job=job, domains=file_digest(staging / "domains.json")))
            staging.rename(inputs)
    binding = _read(inputs / "binding.json")
    if binding != dict(job=job, domains=file_digest(inputs / "domains.json")):
        raise ValueError("Assembly CAD domain mapping changed")
    domains = _read(inputs / "domains.json")
    if (domains["face_pairs"] is None) != deferred:
        raise ValueError("Assembly face search is incomplete or changed")
    if domains["source_sha256"] != job["source_sha256"] or domains["search_gap_mm"] != gap:
        raise ValueError("Unexpected CAD or search gap in assembly domains")
    for i, part in enumerate(domains["parts"]):
        if part["solid"] != i or file_digest(inputs / f"solid-{i}.brep") != part["brep_sha256"]:
            raise ValueError(f"Assembly solid {i} changed")
    return domains


def _worker(name, arguments, log):
    with log.open("ab") as stream:
        return subprocess.run([sys.executable, "-m", "caelab_mesher.adapters.pyramid_free_" + name,
                               *map(str, arguments)], env=worker_environment(),
                              stdout=stream, stderr=subprocess.STDOUT, check=False).returncode


def _placed_brep(output, i):
    inputs = output / "input"
    if not inputs.is_dir() and (output / "placement").is_dir():
        inputs = output / "placement"
    return inputs / f"solid-{i}.brep"


def _run_part(output, part, size, python, retry, *, gmsh_first=False, tolerance=0., donor=None):
    """Retain failed attempts. Resume complete writes, or a checked Tet before rewriting."""
    i = part["solid"]
    brep = _placed_brep(output, i)
    parent = output / f"part-{i}"
    parent.mkdir(exist_ok=True)
    runs = sorted(p for p in parent.glob("run-*") if p.is_dir() and p.name[4:].isdigit())
    args = [brep, "--netgen-size-mm", size]
    if python:
        args += ["--netgen-python", python]
    if runs:
        last = runs[-1]
        if last.resolve().parent != parent:
            raise ValueError(f"Unexpected location for solid {i}")
        report = _read(last / "report.json") if (last / "report.json").exists() else {}
        if report.get("accepted") is True:
            return last, "reused"
        if (last / "stream-write-complete.json").exists() and not report.get("failed") and not retry:
            code = _worker("resume", [last], parent / "resume.log")
            return last, "resumed_audit" if code == 0 else f"audit_exit_{code}"
        if report.get("stage") == "rejected":
            if not retry:
                return last, "rejected"
        elif report.get("stage") in {"seed_saved", "seed_quality_checked", "subdividing", "writing"}:
            name = report.get("seed_checkpoint")
            if name and Path(name).name == name and name.endswith(".npz"):
                seed = last / name
                if seed.resolve().parent != last or file_digest(seed) != report["seed_checkpoint_sha256"]:
                    raise ValueError(f"Saved seed changed for part {i}")
                args = [seed, "--reference-cad", brep]
            elif name and Path(name).name == name and name.endswith(".msh") and report.get("seed") in _GMSH_SEEDS:
                seed = last / name
                if (seed.resolve().parent != last or file_digest(seed) != report.get("seed_checkpoint_sha256")
                        or report.get("sha256") != part["brep_sha256"] or file_digest(brep) != part["brep_sha256"]
                        or report.get("gmsh_size_mm") != size or report.get("gmsh_automatic_size") is not False):
                    raise ValueError(f"Saved Gmsh seed inputs changed for part {i}")
                _check_geometry(report, seed, part["brep_sha256"], tolerance)
                args = [seed, "--reference-cad", brep, "--resume-gmsh-size-mm", size,
                        "--boundary-tolerance-mm", tolerance]
    number = 1 + max((int(p.name[4:]) for p in runs), default=0)
    run = parent / f"run-{number:06d}"
    if (gmsh_first or donor is not None) and args[0] == brep:
        folder, action = _gmsh_attempt(brep, run, size, tolerance, donor=donor)
        saved = folder / "report.json"
        if not saved.is_file() or _read(saved).get("stage") != "rejected":
            return folder, action
        # Preserve the rejection, including its original CAD, for diagnosis.
        # Give Netgen one turn at the same placement and maximum size.
        run = parent / f"run-{int(folder.name[4:]) + 1:06d}"
    code = _worker("worker", [args[0], run, *args[1:], "--storage-mode", "stream"], run.with_suffix(".log"))
    if "--resume-gmsh-size-mm" in args:
        return run, "resumed_gmsh_seed" if code == 0 else f"gmsh_resume_exit_{code}"
    if (gmsh_first or donor is not None) and args[0] == brep:
        return run, "netgen_retry" if code == 0 else f"netgen_exit_{code}"
    return run, "generated" if code == 0 else f"worker_exit_{code}"


def _retry_gmsh(output, part, size, failed, report, tolerance, *, donor=None):
    """Retain the rejected run and use exactly the same placed BREP."""
    i = part["solid"]
    brep = _placed_brep(output, i)
    archived = failed / report["source_cad"]
    previous_size = report.get("netgen_size_mm") if report["seed"] == "Netgen OCC" else report.get("gmsh_size_mm")
    if (previous_size is None and report.get("seed") in _GMSH_SEEDS
            and report.get("stage") == "rejected" and report.get("accepted") is False):
        # Older Gmsh reports could stop before recording the requested size.
        # Require the preceding Netgen failure on the identical placed BREP.
        prior = failed.with_name(f"run-{int(failed.name[4:]) - 1:06d}")
        if prior.is_dir() and prior.resolve().parent == failed.parent and (prior / "report.json").is_file():
            initial = _read(prior / "report.json")
            if (initial.get("seed") == "Netgen OCC" and initial.get("stage") == "rejected"
                    and initial.get("accepted") is False and initial.get("sha256") == part["brep_sha256"]
                    and initial.get("source_cad") == "source.brep"
                    and file_digest(prior / "source.brep") == part["brep_sha256"]):
                previous_size = initial.get("netgen_size_mm")
    if (previous_size != size or report.get("sha256") != part["brep_sha256"]
            or archived.resolve().parent != failed or file_digest(archived) != part["brep_sha256"]
            or file_digest(brep) != part["brep_sha256"]):
        raise ValueError(f"Rejected run does not match assembly solid {i}")
    run = failed.with_name(f"run-{int(failed.name[4:]) + 1:06d}")
    return _gmsh_attempt(brep, run, size, tolerance, donor=donor)


def _gmsh_attempt(brep, run, size, tolerance, *, donor=None):
    args = [brep, run, "--gmsh-size-mm", size, "--storage-mode", "stream"]
    if tolerance:
        args.extend(["--boundary-tolerance-mm", tolerance])
    if donor is not None:
        code = _worker("worker", [*args, "--reuse-placed-seed", donor], run.with_suffix(".log"))
        if not code:
            return run, "placed_gmsh_seed"
        saved = run / "report.json"
        if not saved.is_file() or _read(saved).get("stage") != "rejected":
            return run, f"placement_exit_{code}"
        # A candidate key is not a proof. Keep the rejection and use the
        # usual fresh mesher if placement or quality verification failed.
        run = run.with_name(f"run-{int(run.name[4:]) + 1:06d}")
        args[1] = run
    code = _worker("worker", args, run.with_suffix(".log"))
    return run, "gmsh_retry" if code == 0 else f"gmsh_exit_{code}"


def _check_geometry(report, checkpoint, source_hash, tolerance):
    """Admit bounded movement only on the original, hash-bound BREP."""
    geometry = read_seed_geometry_provenance(checkpoint)
    if geometry != report.get("geometry_provenance"):
        raise ValueError("Gmsh seed and report disagree on boundary displacement")
    requested = report.get("requested_boundary_tolerance_mm")
    if type(requested) not in (float, int) or not math.isfinite(requested) or requested < 0:
        raise ValueError("Invalid saved Gmsh boundary tolerance")
    if geometry is None:
        if report.get("selected_seed_policy") in {"tangent_trim_grading", "boundary_tolerance"}:
            raise ValueError("Missing Gmsh boundary repair evidence")
        return None
    if ("recovered_patch_geometry" in geometry
            or any(geometry.get(key, source_hash) != source_hash
                   for key in ("original_sha256", "candidate_sha256", "source_sha256"))
            or geometry.get("source_binding", {}).get("cad_sha256", source_hash) != source_hash):
        raise ValueError("The repair uses a different CAD from the assembly solid")
    if (type(tolerance) not in (float, int) or not tolerance
            or tolerance != geometry["requested_tolerance_mm"] or tolerance != requested):
        raise ValueError("Boundary movement requires the same explicit assembly tolerance")
    return geometry


def _index_part(folder, part, size, *, edge_ids=None, boundary_tolerance_mm=0.):
    """Map the kernel's compact domain through its BREP and back to the STEP."""
    _, report, assets = package_assets(folder)
    hashes = {a.kind: a.sha256 for a in assets}
    if (hashes["source"] != part["brep_sha256"] or report.get("netgen_size_mm", size) != size
            or report.get("storage_backend") != "chunked_msh41"
            or hashes["msh"] != report.get("mesh_sha256")):
        raise ValueError("Mixed package does not match this assembly part")
    index = Msh41Index(folder / "mesh.msh")
    checkpoint = folder / report["seed_checkpoint"]
    extra = {}
    if checkpoint.suffix == ".msh":
        if (report.get("gmsh_size_mm") != size or report.get("gmsh_automatic_size") is not False
                or report.get("sha256") != hashes["source"]
                or report.get("seed") not in _GMSH_SEEDS
                or validate_seed_source(checkpoint, folder / report["source_cad"]) != report.get("seed_source_binding")):
            raise ValueError("Gmsh retry must use the unmodified BREP and original assembly size")
        geometry = _check_geometry(report, checkpoint, hashes["source"], boundary_tolerance_mm)
        if report["seed"] == "Gmsh placed Tet4":
            placement = report.get("placement", {})
            if placement.get("applied") is not True or placement.get("target_sha256") != hashes["source"]:
                raise ValueError("Missing or mismatched target placement")
            extra["placement"] = placement
        if geometry is not None:
            extra["geometry_provenance"] = geometry
        from .gmsh_volume_reference import verify_assembly
        volume_reference = verify_assembly(folder / report["source_cad"], checkpoint, report)
        if volume_reference is not None:
            extra["cad_volume_reference"] = volume_reference
        collapsed = {}
        faces_map, edges_map, digest = gmsh_assembly_map.verify_map(folder, hashes, index, collapsed=collapsed)
        if collapsed:
            extra["collapsed_curve_vertices"] = {str(k): v for k, v in collapsed.items()}
        hashes["assembly_map"] = digest
        if (sorted(faces_map.values()) != list(range(len(part["faces"])))
                or sorted(edges_map.values()) != list(range(len(part["edges"])))):
            raise ValueError("Incomplete Gmsh assembly mapping")
        if {b.entity for b in index.element_blocks if b.dimension == 1} != set(edges_map) - collapsed.keys():
            raise ValueError("Missing Gmsh assembly curve elements")
        extra["edges"] = {str(tag): part["edges"][i] for tag, i in edges_map.items()}
    else:
        if report.get("geometry_provenance") or read_seed_geometry_provenance(checkpoint) is not None:
            raise ValueError("Assembly Netgen seeds must retain the original geometry")
        with np.load(checkpoint, allow_pickle=False) as seed:
            if str(seed["source_sha256"]) != hashes["source"]:
                raise ValueError("Assembly Tet seed belongs to a different BREP")
            mapping = json.loads(str(seed["cad_domain_selection"]))["domain_to_source"]
        for kind in ("faces", "edges"):
            if sorted(mapping[kind]) != list(range(len(part[kind]))):
                raise ValueError(f"Incomplete assembly mapping of {kind}")
        faces_map = dict(enumerate(mapping["faces"], 1))
        edges_map = dict(enumerate(mapping["edges"], 1))
    faces, counts = {}, {4: 0, 5: 0, 6: 0}
    for block in index.element_blocks:
        if block.dimension == 2:
            original = part["faces"][faces_map[block.entity]]
            faces.setdefault(str(original), []).append([block.kind, block.first_tag, block.count])
        if block.dimension == 3:
            counts[block.kind] += block.count
    if set(map(int, faces)) != set(part["faces"]):
        raise ValueError("A placed solid has an incomplete mixed skin")
    for kind, name in ((4, "tet4"), (5, "hex8"), (6, "wedge6")):
        q = report["quality"][name]
        if not counts[kind] or counts[kind] != q["count"] or q["accepted"] is not True:
            raise ValueError(f"Missing or rejected {name} elements")
    if edge_ids is not None:
        edge_ids.update({tag: part["edges"][i] for tag, i in edges_map.items()})
    return dict(nodes=index.nodes, elements=index.elements, faces=faces, quality=report["quality"],
                assets=hashes, relative_volume_error=report["relative_volume_error"], **extra)


def _summarize(domains, rows):
    """Global offsets are published only when all independent parts are present."""
    ready = {r["solid"] for r in rows if r["accepted"]}
    complete = len(rows) == len(domains["parts"]) and ready == set(range(len(rows)))
    pairs = domains["face_pairs"]
    complete = complete and pairs is not None
    resolved = [pair for pair in (pairs or ()) if pair[0] in ready and pair[2] in ready]
    result = dict(accepted=complete, completed_parts=len(ready), total_parts=len(domains["parts"]),
                  part_results=rows, cad_face_pairs=None if pairs is None else len(pairs),
                  meshed_face_pairs=resolved, contact_conditions_created=False, overlap_resolved=False)
    if pairs is None:
        result.update(face_search_pending=True)
    adjusted = {r["solid"]: r["geometry_provenance"] for r in rows if r.get("geometry_provenance")}
    if adjusted:
        limits = {g["requested_tolerance_mm"] for g in adjusted.values()}
        if len(limits) != 1:
            raise ValueError("Inconsistent assembly boundary tolerances")
        result.update(exact_original_geometry=False, original_cad_preserved=True,
                      boundary_tolerance_mm=limits.pop(), adjusted_solids=sorted(adjusted),
                      maximum_boundary_displacement_mm=max(g["maximum_boundary_displacement_mm"]
                                                           for g in adjusted.values()),
                      changed_boundary_nodes_count=sum(g["changed_boundary_nodes_count"] for g in adjusted.values()))
    if complete:
        nodes = elements = 0
        for row in sorted(rows, key=lambda r: r["solid"]):
            row.update(node_tag_offset=nodes, element_tag_offset=elements)
            nodes += row["nodes"]
            elements += row["elements"]
        result.update(nodes=nodes, elements_including_skin=elements,
                      cells={k: sum(r["quality"][k]["count"] for r in rows)
                             for k in ("hex8", "wedge6", "tet4")})
    return result


@dataclass(frozen=True)
class AssemblyPart:
    """One independent MSH referenced into the assembly's one-based tag space."""

    solid: int
    mesh: Msh41Index
    node_offset: int
    element_offset: int
    face_blocks: dict
    edge_ids: dict[int, int] | None = None
    geometry_provenance: dict | None = None

    def nodes(self):
        """First global node tag and coordinates in consecutive global tag order."""
        return self.node_offset + 1, self.mesh.read_points()[0]

    def elements(self, *, skin_only=False):
        """Yield original face (None for volume), family, first element tag, node tags."""
        owner = {first: int(face) for face, blocks in self.face_blocks.items() for _, first, _ in blocks}
        families = (2, 3) if skin_only else (2, 3, 4, 5, 6)
        for block, first, nodes in self.mesh.iter_elements(families):
            face = owner[block.first_tag] if block.dimension == 2 else None
            yield (face, block.kind, self.element_offset + block.first_tag + first,
                   nodes.astype(np.int64) + (self.node_offset + 1))


def open_assembly(output):
    """Re-index all bound assets before exposing any part or face pair."""
    output = Path(output).resolve()
    with FileLock(output / ".assembly.lock", timeout=0):
        saved = _read(output / "assembly.json")
        if saved["accepted"] is not True:
            raise ValueError("Complete every assembly part before opening the mixed mesh")
        job = _read(output / "job.json")
        source = output / job["source"]
        if source.resolve().parent != output or not (output / "input").is_dir():
            raise ValueError("Missing assembly input")
        domains = _prepare(source, output, job["size_mm"], job["search_gap_mm"], None)
        rows, parts = [], []
        for previous in saved["part_results"]:
            i = previous["solid"]
            folder = (output / previous["package"]).resolve()
            if folder.parent != output / f"part-{i}":
                raise ValueError("Unexpected assembly package location")
            edge_ids = {}
            indexed = _index_part(folder, domains["parts"][i], job["size_mm"], edge_ids=edge_ids,
                                  boundary_tolerance_mm=saved.get("boundary_tolerance_mm", 0.))
            rows.append(dict(solid=i, package=previous["package"], action=previous["action"],
                             accepted=True, **indexed))
            parts.append(AssemblyPart(i, Msh41Index(folder / "mesh.msh"), previous["node_tag_offset"],
                                      previous["element_tag_offset"], indexed["faces"], edge_ids,
                                      indexed.get("geometry_provenance")))
        if _summarize(domains, rows) != saved:
            raise ValueError("Assembly parts or face correspondences changed")
        return sorted(parts, key=lambda p: p.solid), domains["face_pairs"]


def _part_order(parts, prior, interleave):
    """Change work order only. Face/edge counts never identify reusable geometry."""
    ordered = sorted(parts, key=lambda p: len(p["faces"]))
    if not interleave:
        return ordered
    # Revalidate all completed packages before replacing a partial manifest.
    # Then alternate topology sizes. Each repeat costs one doubling of face
    # count, so neither repeated simple parts nor huge parts monopolize the run.
    saved = {r["solid"]: r["accepted"] for r in prior.get("part_results", ())}
    complete, groups = [], {}
    for part in ordered:
        if saved.get(part["solid"]):
            complete.append(part)
        else:
            key = len(part["faces"]), len(part["edges"])
            groups.setdefault(key, []).append(part)
    pending = []
    for (faces, edges), group in groups.items():
        # Prefer a new member before repeating an already rejected attempt.
        group.sort(key=lambda p: p["solid"] in saved)
        failures = sum(p["solid"] in saved for p in group)
        for rank, part in enumerate(group):
            score = faces.bit_length() + rank + failures
            pending.append(((score, faces, edges, part["solid"]), part))
    return complete + [part for _, part in sorted(pending, key=lambda item: item[0])]


def build(source, output, *, size_mm, search_gap_mm, netgen_python=None, retry_rejected=False,
          retry_gmsh=False, boundary_tolerance_mm=0., defer_pairs=False, rerun_gmsh=False, gmsh_first=False,
          interleave_parts=False, reuse_placed_seeds=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    retry_gmsh = retry_gmsh or rerun_gmsh or gmsh_first
    if (retry_gmsh or reuse_placed_seeds) and retry_rejected:
        raise ValueError("Select either Netgen or Gmsh for the retry")
    if (isinstance(boundary_tolerance_mm, bool) or not math.isfinite(boundary_tolerance_mm)
            or boundary_tolerance_mm < 0 or (boundary_tolerance_mm and not (retry_gmsh or reuse_placed_seeds))):
        raise ValueError("A positive finite boundary tolerance requires --retry-gmsh")
    if (source.suffix.lower() not in {".step", ".stp", ".brep"} or not math.isfinite(size_mm)
            or size_mm <= 0 or not math.isfinite(search_gap_mm) or search_gap_mm < 0):
        raise ValueError("Expected STEP/BREP, positive size and nonnegative search gap in mm")
    output.mkdir(exist_ok=True, parents=True)
    with FileLock(output / ".assembly.lock", timeout=0):
        domains = _prepare(source, output, size_mm, search_gap_mm, netgen_python, defer_pairs=defer_pairs)
        manifest = output / "assembly.json"
        prior = _read(manifest) if manifest.exists() else {}
        if prior.get("boundary_tolerance_mm", boundary_tolerance_mm) != boundary_tolerance_mm:
            raise ValueError("Resume with --retry-gmsh and the saved --boundary-tolerance-mm")
        cached = {r["solid"]: r["assets"] for r in prior.get("part_results", []) if r["accepted"]}
        donors = {}
        if reuse_placed_seeds:
            from .gmsh_placement import candidate_key
            from .gmsh_volume_reference import PROGRAM
            helper = Path(os.environ.get(PROGRAM, "")).expanduser()
            reuse_placed_seeds = helper.is_absolute() and helper.is_file()
        rows = []
        # Small independent parts are available for inspection even when a
        # difficult large body later exceeds its time or memory budget.
        for part in _part_order(domains["parts"], prior, interleave_parts):
            key = candidate_key(_placed_brep(output, part["solid"])) if reuse_placed_seeds else None
            donor = donors.get(key)
            folder, action = _run_part(output, part, size_mm, netgen_python, retry_rejected,
                                       gmsh_first=gmsh_first, tolerance=boundary_tolerance_mm, donor=donor)
            report = _read(folder / "report.json") if (folder / "report.json").exists() else {}
            retry_policy = report.get("seed") == "Netgen OCC" or (
                report.get("seed") in _GMSH_SEEDS
                and (rerun_gmsh or (donor is not None and action == "rejected")
                     or report.get("requested_boundary_tolerance_mm") != boundary_tolerance_mm)
            )
            if ((retry_gmsh or donor is not None) and retry_policy and not action.startswith("netgen_")
                    and report.get("stage") == "rejected" and report.get("accepted") is False):
                folder, action = _retry_gmsh(output, part, size_mm, folder, report, boundary_tolerance_mm,
                                             donor=donor)
                report = _read(folder / "report.json") if (folder / "report.json").exists() else {}
            row = dict(solid=part["solid"], package=folder.relative_to(output).as_posix(),
                       action=action, accepted=report.get("accepted") is True)
            if row["accepted"]:
                previous = cached.get(part["solid"])
                if (previous is None and report["seed_checkpoint"].endswith(".msh")
                        and not (folder / gmsh_assembly_map.NAME).exists()):
                    # The mesh is already written. Resume an interrupted CAD comparison
                    # independently of the option authorizing a new Gmsh run.
                    try:
                        gmsh_assembly_map.create_map(folder, netgen_python)
                    except subprocess.CalledProcessError as exc:
                        row.update(accepted=False, error=f"CAD correspondence failed: {exc}")
                if row["accepted"]:
                    row.update(_index_part(folder, part, size_mm, boundary_tolerance_mm=boundary_tolerance_mm))
                if action == "reused" and previous is not None and previous != row["assets"]:
                    raise ValueError(f"Previously accepted package changed for solid {part['solid']}")
                if (row["accepted"] and key and report.get("seed") == "Gmsh Delaunay"
                        and (not report.get("geometry_provenance") or (folder / "seed-before-tolerance.msh").is_file())
                        and report.get("requested_boundary_tolerance_mm") == boundary_tolerance_mm):
                    donors.setdefault(key, folder)
            else:
                row.update(error=report.get("error") or report.get("failed") or "Incomplete worker output")
            rows.append(row)
            result = _summarize(domains, rows)
            # Preserve every previous asset binding if revalidation itself
            # is interrupted, even when the scheduling policy has changed.
            if (len(rows) == len(domains["parts"]) or
                    (not prior.get("accepted") and cached.keys() <= {r["solid"] for r in rows})):
                atomic_json(manifest, result)
            print(f"Solid {part['solid']} {action}, accepted {row['accepted']}", flush=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size-mm", type=float, required=True)
    parser.add_argument("--search-gap-mm", type=float, required=True)
    parser.add_argument("--netgen-python", type=Path)
    parser.add_argument("--defer-pairs", action="store_true",
                        help="Mesh independent solids first. Run again without this flag to inspect interfaces.")
    parser.add_argument("--interleave-parts", action="store_true",
                        help="Alternate parts by face and edge counts, preserving original assembly IDs")
    parser.add_argument("--gmsh-first", action="store_true",
                        help="Start new placed solids with Gmsh and try Netgen if rejected")
    parser.add_argument("--reuse-placed-seeds", action="store_true",
                        help="Try an accepted Gmsh seed on another verified placement before fresh meshing")
    retry = parser.add_mutually_exclusive_group()
    retry.add_argument("--retry-rejected", action="store_true")
    retry.add_argument("--retry-gmsh", action="store_true",
                       help="Retry rejected Netgen solids with Gmsh at the original maximum size")
    retry.add_argument("--rerun-gmsh", action="store_true",
                       help="Retry rejected Netgen and Gmsh parts once each, keeping their earlier attempts")
    parser.add_argument("--boundary-tolerance-mm", type=float, default=0.,
                        help="For Gmsh attempts allow bounded node movement on the original CAD (default 0)")
    args = parser.parse_args()
    raise SystemExit(0 if build(**vars(args))["accepted"] else 1)
