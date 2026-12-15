"""Generate a source-bound mixed mesh with iterative sizing and optional bounded CAD repair.

Only launched inside an owned worker. Each native invocation inherits the job
deadline and may use at most 240 s. A retry with the same input, output parent
and settings reuses verified stages. No saved command is executed.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
import shutil
import signal
from time import monotonic
import subprocess
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock

from .surface import atomic_json, digest, encoded, load_json


def _run(worker, *args):
    print(worker, flush=True)
    command = [sys.executable, "-u", "-m", "caelab_mesher.adapters.industrial." + worker, *map(str, args)]
    if worker == "bounded_industrial_tet":
        # Avoid converting a native SIGALRM into a generic exit code in a
        # nested supervisor. Each phase still runs in a fresh process.
        from .bounded_industrial_tet import run_phases
        run_phases(command, args[2], resume="--resume" in args, repair_complex="--repair-complex" in args)
    else:
        subprocess.run(command, check=True)


def _stage(root, name, worker, args, products):
    """Bind completed stage outputs to the input job and actual procedure."""
    folder = root / name
    receipt = root / (name + ".json")
    command = [worker, *map(str, args)]
    if receipt.exists():
        saved = load_json(receipt)
        if (saved["command"] != command or saved["products"] !=
                {filename: digest(folder / filename) for filename in products}):
            raise ValueError(f"Changed {name} inputs or output. Choose a new work directory.")
        print("reused", name, flush=True)
        return folder
    if folder.is_symlink():
        raise ValueError("Unexpected checkpoint directory")
    if worker == "industrial_ruled":
        # This single CAD transformation cannot resume inside OCC.
        if not folder.exists():
            with TemporaryDirectory(dir=root) as temp:
                generated = Path(temp) / "candidate"
                _run(worker, args[0], generated, *args[2:])
                generated.rename(folder)
    else:
        from ...reconstruction.worker_limits import environment_deadline

        # Retry only a native timer interruption that made durable progress.
        # Every invocation still observes the same outer absolute deadline.
        progress = ("curve.json", "surface.json", "raw.json", "raw-audit.json", "oriented.json",
                    "oriented-audit.json", "plan.json", "reference.json", "reference-audit.json")

        def saved():
            return {f for f in progress if (folder / f).is_file()}

        completed = saved()
        while True:
            try:
                _run(worker, *args, *(["--resume"] if folder.exists() else []))
                break
            except subprocess.CalledProcessError as error:
                limit = environment_deadline(os.environ)
                if (os.name == "nt" or error.returncode != -signal.SIGALRM
                        or (limit is not None and limit <= monotonic()) or not saved() - completed):
                    raise
                completed.update(saved())
                print("resuming", name, flush=True)
    atomic_json(receipt, dict(command=command, products={f: digest(folder / f) for f in products}))
    return folder


def _tet(root, name, cad, generator, args, corrected):
    filename = "candidate-seed.msh" if corrected else "seed.msh"
    folder = _stage(root, name, generator, args, ("result.json", filename))
    result = load_json(folder / "result.json")
    seed = folder / filename
    if (result["source_sha256"] != digest(cad) or result["seed"]["sha256"] != digest(seed)
            or result["seed"]["path"] != filename
            or result["source_policy"] not in (("explicit_geometry_candidate", "ruled_feedback")
                                               if corrected else ("original_geometry",))):
        raise ValueError("Tet checkpoint or CAD identity changed")
    return seed, result["quality_deficits"]


def require_ruled_opt_in(ruled, allow_ruled_template):
    from ...errors import MesherError

    if type(ruled) is not bool or type(allow_ruled_template) is not bool:
        raise MesherError("invalid_request", "Expected boolean ruled compatibility settings")
    if ruled and not allow_ruled_template:
        raise MesherError("template_opt_in_required",
                          "Ruled CAD replay requires --allow-ruled-template.",
                          {"template": "industrial_ruled", "option": "allow_ruled_template"})


def _prepare(root, source, size, tolerance, bands, ruled, *, allow_ruled_template=False):
    require_ruled_opt_in(ruled, allow_ruled_template)
    cad = source
    if ruled:
        folder = _stage(root, "geometry", "industrial_ruled",
                        [source, root / "geometry", "--tolerance-mm", tolerance, "--allow-ruled-template"],
                        ("candidate.json", "candidate.brep"))
        cad = folder / "candidate.brep"
        meta = load_json(folder / "candidate.json")
        if (meta["original_sha256"] != digest(source) or meta["candidate_sha256"] != digest(cad)
                or meta["requested_tolerance_mm"] != tolerance or meta["exact_original_geometry"] is not False):
            raise ValueError("Ruled BREP does not match this STEP")
    candidate = ["--candidate-of", source] if ruled else []
    graded = ["--size", size, "--algorithm", 5, "--wire-grading", "--circle-points", 20,
              "--retries", 7, "--field", "indexed", "--fraction", .001, "--seconds", 235]
    base = root / "base"
    if ruled:
        seed, bad = _tet(root, "base", cad, "industrial_tet",
                         [cad, base, *candidate, "--size", size, "--curve-points", 4,
                          "--recover-skin", "--grade-strips", 10, "--retries", 0, "--seconds", 235], True)
    else:
        seed, bad = _tet(root, "base", cad, "graded_industrial_tet", [cad, base, *graded], False)

    previous = [base]
    for index, band in enumerate(bands):
        if not bad:
            break
        name = f"feedback-{index}"
        if ruled:
            earlier = ["--adaptive-wires", "--earlier", *reversed(previous[:-1])] if index else []
            seed, bad = _tet(root, name, cad, "industrial_candidate_feedback",
                             [cad, previous[-1], root / name, *candidate, "--feedback-band", *band, *earlier], True)
        else:
            seed, bad = _tet(root, name, cad, "graded_industrial_tet",
                             [cad, root / name, *graded, "--feedback-from", previous[-1],
                              "--feedback-band", *band], False)
        previous.append(root / name)

    # A corrected BREP must always be audited against its original STEP.
    # Even a perfect Tet quality score cannot certify the original volume.
    if ruled or (bad and tolerance > 0):
        extra = [*candidate, "--repair-complex"] if ruled and bad else candidate
        folder = _stage(root, "repair", "bounded_industrial_tet",
                        [cad, previous[-1], root / "repair", "--tolerance-mm", tolerance, *extra],
                        ("bounded.json", "bounded.msh"))
        record = load_json(folder / "bounded.json")
        seed = folder / "bounded.msh"
        if record["seed_sha256"] != digest(seed):
            raise ValueError("The bounded seed changed")
        bad = record["quality_deficits"]
    if bad:
        raise ValueError(f"{bad} Tet elements fail quality. No mixed mesh was published.")
    return cad, seed


def _finish(root, output, cad, seed, preview_output):
    """Keep a completed stream stable even if the UI chooses another output UUID."""
    from ..pyramid_free_resume import CHECKPOINT, resume_package
    from ..pyramid_free_stages import stage

    if preview_output is not None and (not preview_output.is_dir() or any(preview_output.iterdir())):
        raise ValueError("Expected a private empty preview directory")
    pending = root / "mixed"
    if pending.is_symlink():
        raise ValueError("Unexpected mixed package location")
    checkpoint = pending / CHECKPOINT
    if not checkpoint.is_file():
        if pending.exists():
            # No completed writer manifest, so the MSH cannot be trusted.
            from uuid import uuid4
            pending.rename(root / ("unfinished-" + uuid4().hex))
        stage("write", pending, source=str(cad), seed=str(seed))
    assets = load_json(checkpoint)["assets"]
    if assets["source"]["sha256"] != digest(cad) or assets["seed"]["sha256"] != digest(seed):
        raise ValueError("The prior mixed writer used a different CAD or seed")
    report = load_json(pending / "report.json")
    if report.get("accepted") is True:
        # The previous worker stopped between publication and the last rename.
        from ..pyramid_free_archive import inspect_package
        result = inspect_package(pending, preview_output, audit_only=preview_output is None, staged=True)
        if preview_output is not None:
            result.update(mesh_sha256=digest(pending / "mesh.msh"),
                          compact_sha256=digest(preview_output / "mesh.npz"))
            atomic_json(preview_output / "result.json", result)
    else:
        result = resume_package(pending, staged=True, preview_output=preview_output)
    if not result["ok"] or output.exists():
        raise ValueError("Cannot publish the mixed package")
    pending.rename(output)


def build(source, output, *, size, tolerance=0., bands=(), ruled=False, preview_output=None,
          allow_ruled_template=False):
    require_ruled_opt_in(ruled, allow_ruled_template)
    source, output = Path(source).resolve(), Path(output).resolve()
    if (source.suffix.lower() not in (".step", ".stp", ".brep") or not source.is_file()
            or not math.isfinite(size) or size <= 0 or not 0 <= tolerance < size):
        raise ValueError("Expected CAD input, positive size and a smaller nonnegative tolerance in mm")
    if ruled and (source.suffix.lower() == ".brep" or not 0 < tolerance <= .025):
        raise ValueError("Ruled repair requires original STEP and explicit tolerance in (0, 0.025] mm")
    if any(not 0 < lo <= hi <= size for lo, hi in bands):
        raise ValueError("Feedback intervals must be positive, ordered and within the maximum size")
    sidecar = source.with_suffix(".json")
    if sidecar.is_file():
        meta = load_json(sidecar)
        if isinstance(meta, dict) and ("candidate_sha256" in meta or meta.get("exact_original_geometry") is False):
            raise ValueError("Start from the original CAD, not an already corrected candidate")
    if output.exists():
        raise ValueError("A new mixed package requires a new output path")
    job = dict(recipe="thin-wall-v1", original=digest(source), suffix=source.suffix.lower(),
               size=size, tolerance=tolerance, bands=[list(b) for b in bands], ruled=ruled)
    if ruled:
        # The worker command now includes an explicit replay flag. Keep
        # pre-opt-in receipts intact in their original job directory.
        job["allow_ruled_template"] = True
    root = output.parent / ("grading-" + sha256(encoded(job)).hexdigest()[:20])
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / ".job.lock", timeout=0):
        path = root / "job.json"
        if path.exists():
            if load_json(path) != job:
                raise ValueError("Industrial job inputs changed")
        else:
            if any(p.name != ".job.lock" for p in root.iterdir()):
                raise ValueError("Incomplete job identity")
            atomic_json(path, job)
        original = root / ("original" + job["suffix"])
        if not original.exists():
            pending = root / "original.pending"
            shutil.copyfile(source, pending)
            pending.replace(original)
        if digest(original) != job["original"]:
            raise ValueError("Archived CAD changed")
        cad, seed = _prepare(root, original, size, tolerance, bands, ruled,
                             allow_ruled_template=allow_ruled_template)
        from ..pyramid_free_provenance import read_seed_geometry_provenance, validate_seed_source
        validate_seed_source(seed, cad)
        geometry = read_seed_geometry_provenance(seed)
        if ruled and (not geometry or geometry.get("original_sha256") != job["original"]
                      or not 0 <= geometry.get("original_relative_volume_error", math.inf) <= .03):
            raise ValueError("Ruled repair lost its STEP identity")
        if geometry and (geometry["requested_tolerance_mm"] > tolerance
                         or geometry["maximum_boundary_displacement_mm"] > tolerance):
            raise ValueError("Stored repair exceeds the requested tolerance")
        if digest(original) != job["original"] or digest(source) != job["original"]:
            raise ValueError("Input CAD changed during sizing")
        _finish(root, output, cad, seed, preview_output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=float, required=True)
    parser.add_argument("--tolerance", type=float, default=0.)
    parser.add_argument("--band", dest="bands", action="append", nargs=2, type=float, default=[])
    parser.add_argument("--ruled", action="store_true")
    parser.add_argument("--allow-ruled-template", action="store_true")
    parser.add_argument("--preview-output", type=Path)
    from ...reconstruction.worker_limits import arm_worker_limits
    args = parser.parse_args()
    arm_worker_limits()
    build(**vars(args))
