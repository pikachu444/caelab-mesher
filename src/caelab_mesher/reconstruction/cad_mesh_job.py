"""Validated CAD requests and isolated job lifetime, independent of Qt/Netgen.

The application submits one request. The job owns its temporary input snapshot,
child process and audited result, so cancellation and failed runs cannot publish
an analysis mesh. CAD topology and surface algorithms live in cad_mesh_pipeline.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


def source_digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(data)
    return value.hexdigest()


@dataclass(frozen=True)
class CadMeshRequest:
    """A validated source identity and detached meshing settings."""

    source: Path
    suffix: str
    source_hash: str
    _settings: dict
    timeout: float | None

    @classmethod
    def create(
        cls,
        path,
        *,
        size,
        dimension=2,
        grading=0.3,
        segments_per_edge=1,
        curvature_safety=2,
        wall_layers=0,
        face_sizes=None,
        threads=1,
        timeout=None,
        brep_unit="mm",
        face_ids=None,
        edge_seeds=None,
        surface_mode="tri-only",
        structured=True,
        thickness_field=None,
        locked_boundary=None,
    ):
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise ValueError("Choose an existing STEP, IGES or BREP file.")
        suffix = source.suffix.lower()
        aliases = {".igs": ".iges", ".brp": ".brep"}
        suffix = aliases.get(suffix, suffix)
        if suffix not in {".step", ".stp", ".iges", ".brep"}:
            raise ValueError("Supported CAD files are STEP, IGES and BREP.")
        if brep_unit not in {"mm", "m", "cm", "um", "in"}:
            raise ValueError("Declare a supported coordinate unit for unitless BREP geometry.")
        if dimension not in (2, 3):
            raise ValueError("Mesh dimension must be two or three.")
        if surface_mode not in {"tri-only", "quad-dom", "quad-only"}:
            raise ValueError("Choose Tri-Only, Quad-Dom or Quad-Only surface meshing.")
        if type(structured) is not bool:
            raise ValueError("Structured surface preference must be boolean.")
        if dimension == 3 and (face_ids is not None or surface_mode != "tri-only"):
            raise ValueError("A volume mesh needs the complete boundary and triangular surface facets.")
        if face_ids is not None and (
            not isinstance(face_ids, (list, tuple))
            or not face_ids
            or any(type(i) is not int or i < 0 for i in face_ids)
            or len(set(face_ids)) != len(face_ids)
        ):
            raise ValueError("Select distinct zero-based CAD face IDs.")
        seeds = {}
        for edge, seed in (edge_seeds or {}).items():
            if (
                type(edge) is not int
                or edge < 0
                or not isinstance(seed, dict)
                or set(seed) - {"n_nodes", "bias"}
            ):
                raise ValueError("Edge seeds require zero-based CAD edge IDs and node count/bias.")
            count = seed.get("n_nodes")
            bias = seed.get("bias", 1.0)
            if type(count) is not int or count < 2 or not np.isfinite(bias) or bias <= 0:
                raise ValueError("An edge seed needs at least two nodes and positive finite bias.")
            seeds[str(edge)] = {"n_nodes": count, "bias": float(bias)}
        if (
            not np.isfinite([size, grading, segments_per_edge, curvature_safety]).all()
            or min(size, grading, segments_per_edge, curvature_safety) <= 0
        ):
            raise ValueError("Mesh size, grading, edge segments and curvature safety must be positive.")
        if type(wall_layers) is not int or wall_layers < 0 or (wall_layers and dimension != 3):
            raise ValueError("Wall layers must be a nonnegative integer for a solid mesh.")
        if type(threads) is not int or threads < 1:
            raise ValueError("Thread count must be a positive integer.")
        if timeout is not None and (not np.isfinite(timeout) or timeout <= 0):
            raise ValueError("Timeout must be positive, or None for no time limit.")
        local_sizes = {}
        for face, value in (face_sizes or {}).items():
            if type(face) is not int or face < 0 or not np.isfinite(value) or value <= 0:
                raise ValueError("Local face sizes require zero-based integer face IDs and positive sizes.")
            local_sizes[str(face)] = float(value)
        before = source_digest(source)
        if locked_boundary is not None:
            if (
                dimension != 2
                or not isinstance(locked_boundary, dict)
                or locked_boundary.get("source_sha256") != before
            ):
                raise ValueError("Locked surface boundaries must refer to this exact CAD source.")
            if not isinstance(locked_boundary.get("nodes"), dict) or not isinstance(
                locked_boundary.get("segments"), list
            ):
                raise ValueError(
                    "Locked surface boundaries need exact native nodes and face-paired segments."
                )
        if thickness_field is not None:
            from .cad_thickness import validate_field

            validate_field(
                thickness_field, source_sha256=before, length_unit=brep_unit if suffix == ".brep" else "mm"
            )
            if dimension != 2:
                raise ValueError("A wall thickness field applies to surface analysis elements.")
        request = {
            "size": float(size),
            "dimension": dimension,
            "grading": float(grading),
            "segmentsperedge": float(segments_per_edge),
            "curvaturesafety": float(curvature_safety),
            "face_sizes": local_sizes,
            "threads": threads,
            "face_ids": face_ids,
            "edge_seeds": seeds,
            "surface_mode": surface_mode,
            "structured": structured,
            "thickness_field": thickness_field,
            "locked_boundary": locked_boundary,
            "coordinate_unit": brep_unit if suffix == ".brep" else "mm",
        }
        if wall_layers:
            request["wall_layers"] = wall_layers
        return cls(source, suffix, before, deepcopy(request), timeout)

    def worker_input(self, snapshot):
        data = deepcopy(self._settings)
        data["path"] = str(snapshot)
        return data

    @property
    def coordinate_unit(self):
        return self._settings["coordinate_unit"]

    def check_source(self, message):
        if source_digest(self.source) != self.source_hash:
            raise RuntimeError(message)


class CadMeshJob:
    """Own one worker invocation from immutable input snapshot to audited output."""

    def __init__(self, request):
        self.request = request

    def run(self, *, cancel=None, output=None, optimizer_checkpoint=None):
        from .geometry_runtime import netgen_runtime
        from .worker_paths import source_root, worker_script

        self._check_cancelled(cancel)
        python, environment, prefix = netgen_runtime()
        environment["PYTHONPATH"] = os.pathsep.join([str(source_root()), environment.get("PYTHONPATH", "")])
        with tempfile.TemporaryDirectory(prefix="caelab-cad-mesh-") as temporary:
            folder = Path(temporary)
            snapshot = self._snapshot(folder, optimizer_checkpoint=optimizer_checkpoint)
            command = [
                python,
                str(worker_script("caelab_mesher.reconstruction.cad_meshing")),
                "--worker",
                str(folder),
            ]
            elapsed = self._execute(command, environment, folder / "worker.log", cancel)
            if (optimizer_checkpoint and optimizer_checkpoint["action"] == "pause"
                    and Path(optimizer_checkpoint["file"]).is_file()):
                self._check_cancelled(cancel)
                self.request.check_source("The CAD source changed while preparing the optimizer checkpoint.")
                return
            result, arrays = self._read_result(folder, prefix, elapsed)
            self._check_cancelled(cancel)
            self.request.check_source("The CAD source changed during meshing.")
            self._check_cancelled(cancel)
            if output is not None:
                self._publish(Path(output), folder, snapshot, arrays, result.report, cancel=cancel)
            return result

    def _snapshot(self, folder, *, optimizer_checkpoint=None):
        snapshot = folder / ("source" + self.request.suffix)
        shutil.copyfile(self.request.source, snapshot)
        message = "The CAD source changed while creating the input snapshot."
        if source_digest(snapshot) != self.request.source_hash:
            raise RuntimeError(message)
        self.request.check_source(message)
        payload = self.request.worker_input(snapshot)
        if optimizer_checkpoint is not None:
            payload["optimizer_checkpoint"] = optimizer_checkpoint
        (folder / "request.json").write_text(json.dumps(payload), encoding="utf8")
        return snapshot

    def _execute(self, command, environment, log_path, cancel):
        from .meshing_process import OwnedMeshingProcess

        worker = OwnedMeshingProcess(command, env=environment, cancel=cancel, timeout=self.request.timeout)
        try:
            process = worker.run(log_path=log_path)
        except InterruptedError as exc:
            raise InterruptedError("CAD meshing cancelled.") from exc
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("CAD meshing exceeded the requested time limit.") from exc
        if process.returncode != 0:
            failure_path = log_path.parent / "failure.json"
            if failure_path.is_file():
                from .cad_meshing import CadMeshingError

                try:
                    details = json.loads(failure_path.read_text(encoding="utf8"))
                    faces = details.get("failed_face_ids")
                    count = details.get("face_count")
                    valid = (
                        details.get("schema_version") == 1
                        and details.get("kind") == "cad_triangulation_failed"
                        and details.get("face_id_base") == 0
                        and details.get("source_sha256") == self.request.source_hash
                        and type(count) is int and count > 0
                        and isinstance(faces, list) and bool(faces)
                        and all(type(i) is int and 0 <= i < count for i in faces)
                        and isinstance(details.get("occt_reasons"), list)
                        and all(isinstance(reason, str) for reason in details["occt_reasons"])
                    )
                except (ValueError, TypeError, AttributeError, OSError):
                    valid = False
                if valid:
                    details.update(source_path=str(self.request.source),
                                   elapsed_seconds=worker.elapsed_seconds,
                                   exit_code=process.returncode)
                    raise CadMeshingError(details, worker_output=process.stdout)
            raise RuntimeError(f"CAD meshing failed (exit {process.returncode}):\n{process.stdout}")
        return worker.elapsed_seconds

    @staticmethod
    def _check_cancelled(cancel):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("CAD meshing cancelled.")

    def _read_result(self, folder, prefix, elapsed):
        from .cad_meshing import CadMesh, _audit

        report = json.loads((folder / "report.json").read_text())
        report.update(
            source_path=str(self.request.source),
            source_sha256=self.request.source_hash,
            runtime=prefix,
            elapsed_seconds=elapsed,
            coordinate_unit=self.request.coordinate_unit,
        )
        self.request.check_source("The CAD source changed during meshing.")
        with np.load(folder / "mesh.npz", allow_pickle=False) as data:
            arrays = {name: data[name].copy() for name in data.files}
        result = CadMesh(**arrays, report=report)
        _audit(result)
        return result, arrays

    def _publish(self, destination, folder, snapshot, arrays, report, *, cancel=None):
        # Finish expensive compression and copying before exposing the result folder.
        # mkdir reserves ownership without replacing an existing user directory.
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".cad-mesh-result-", dir=destination.parent) as temporary:
            staged = Path(temporary)
            np.savez_compressed(staged / "mesh.npz", **arrays)
            (staged / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
            shutil.copyfile(snapshot, staged / snapshot.name)
            shutil.copyfile(folder / "worker.log", staged / "worker.log")
            self.request.check_source("The CAD source changed during meshing.")
            self._check_cancelled(cancel)
            destination.mkdir(exist_ok=False)
            try:
                for artifact in staged.iterdir():
                    self._check_cancelled(cancel)
                    os.replace(artifact, destination / artifact.name)
                self._check_cancelled(cancel)
            except BaseException:
                # Only this job's freshly reserved folder is rolled back.
                shutil.rmtree(destination)
                raise
