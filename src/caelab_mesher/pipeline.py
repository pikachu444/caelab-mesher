"""Public CAD meshing entry point. SDK imports are confined to workers."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from types import MappingProxyType
from typing import Mapping

from .adapters.gmsh_backend import (
    CancelledError as WorkerCancelled, GmshBackendError, cad_coordinate_length_unit,
)
from .application.linear_pipeline import generate
from .errors import MesherError
from .reconstruction.mesh_controls import MeshControls
from .reconstruction.quality_criteria import QualityCriteria, criteria_preset


@dataclass(frozen=True)
class Sizing:
    h_max_rel: float = .04
    deviation_over_h: float = .02
    gradation: float = .25
    h_min_rel: float | None = None


@dataclass(frozen=True)
class MeshRequest:
    source: Path
    output: Path
    dimension: int = 3
    strategy: str = "auto"
    interfaces: str = "conformal"
    sizing: Sizing = Sizing()
    order: int = 1
    msh_version: str = "4.1"
    calculix: bool = False
    seed: int = 0
    declared_unit: str | None = None
    budget: int | None = None
    controls: MeshControls | Mapping | None = None
    criteria: QualityCriteria | str | Mapping | None = None
    allow_pyramids: bool = False


def _convert(value, mapping, sequence):
    if isinstance(value, Mapping):
        return mapping({k: _convert(v, mapping, sequence) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return sequence(_convert(v, mapping, sequence) for v in value)
    return value


@dataclass(frozen=True)
class MeshResult:
    mesh_path: Path
    report_path: Path
    manifest_sha256: str
    diagnostics: tuple[Mapping, ...]
    summary: Mapping
    calculix_path: Path | None = None
    sidecar_path: Path | None = None

    def to_dict(self):
        return {"mesh_path": str(self.mesh_path), "report_path": str(self.report_path),
                "manifest_sha256": self.manifest_sha256,
                "diagnostics": _convert(self.diagnostics, dict, list),
                "summary": _convert(self.summary, dict, list),
                "sidecar_path": str(self.sidecar_path) if self.sidecar_path else None,
                "calculix_path": str(self.calculix_path) if self.calculix_path else None}


class CancelledError(MesherError):
    """The caller cancelled before publication."""


class _Cancellation:
    def __init__(self, cancel):
        self.predicate = getattr(cancel, "is_set", cancel)
        if self.predicate is not None and not callable(self.predicate):
            raise MesherError("invalid_request", "Expected a cancellation predicate or event")

    def is_set(self):
        return self.predicate is not None and self.predicate()


def _validate(r):
    if not isinstance(r, MeshRequest) or not isinstance(r.sizing, Sizing):
        raise MesherError("invalid_request", "Expected MeshRequest with Sizing")
    if type(r.dimension) is not int or r.dimension not in (2, 3):
        raise MesherError("invalid_request", "Dimension must be 2 or 3")
    strategies = ("auto", "tet", "hex-dominant") if r.dimension == 3 else ("tri", "quad-dominant")
    if ((isinstance(r.strategy, str) and r.strategy.endswith("-dominant") and r.strategy not in strategies)
            or (r.calculix and r.dimension != 3)):
        raise MesherError("unsupported_profile", "Unsupported strategy or CalculiX export for this dimension")
    for name, choices in (("interfaces", ("conformal",)), ("order", (1, 2)), ("msh_version", ("4.1", "2.2"))):
        value = getattr(r, name)
        if type(value) is not type(choices[0]) or value not in choices:
            raise MesherError("unsupported_profile", f"Unsupported {name}, expected one of {choices}")
    for name, choices in (("strategy", strategies), ("calculix", (True, False)),
                          ("allow_pyramids", (True, False))):
        value = getattr(r, name)
        if type(value) is not type(choices[0]) or value not in choices:
            raise MesherError("invalid_request", f"Invalid {name}", {"allowed": list(choices)})
    if r.allow_pyramids and r.strategy != "hex-dominant":
        raise MesherError("unsupported_profile", "allow_pyramids requires 3D hex-dominant meshing")
    if type(r.seed) is not int or not 0 <= r.seed < 2**31:
        raise MesherError("invalid_request", "Seed must be a nonnegative signed 32-bit integer")
    if r.budget is not None and (type(r.budget) is not int or r.budget <= 0):
        raise MesherError("invalid_request", "Element budget must be a positive integer")
    sizing = asdict(r.sizing)
    for key, value in sizing.items():
        if key == "h_min_rel" and value is None:
            continue
        if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
            raise MesherError("invalid_request", "Expected a finite positive sizing ratio", {"field": key})
        sizing[key] = float(value)
    if r.sizing.h_min_rel is not None and r.sizing.h_min_rel > r.sizing.h_max_rel:
        raise MesherError("invalid_request", "Minimum relative size exceeds maximum")
    try:
        source, output = Path(r.source).expanduser().resolve(), Path(r.output).expanduser().absolute()
        if not source.is_file() or source.suffix.lower() not in (".step", ".stp", ".brep", ".brp", ".igs", ".iges"):
            raise ValueError("Expected an existing STEP, BREP or IGES input")
        if output.exists() or output.is_symlink():
            raise ValueError("Output must be a fresh directory")
    except (TypeError, ValueError, OSError, RuntimeError) as exc:
        raise MesherError("invalid_request", str(exc)) from exc
    if r.declared_unit is not None and type(r.declared_unit) is not str:
        raise MesherError("cad_coordinate_unit", "Expected a length unit string")
    unit = cad_coordinate_length_unit(source, r.declared_unit)
    options = {k: v for k, v in vars(r).items() if k not in ("source", "output", "controls", "criteria")}
    try:
        if r.controls is not None:
            controls = r.controls if isinstance(r.controls, MeshControls) else MeshControls.from_dict(r.controls)
            options["controls"] = controls.to_dict()
        if r.criteria is not None:
            profile = criteria_preset(r.criteria) if isinstance(r.criteria, str) else r.criteria
            if not isinstance(profile, QualityCriteria):
                profile = QualityCriteria.from_dict(profile)
            options["criteria"] = profile.to_dict()
    except (MesherError, TypeError, ValueError, OverflowError) as exc:
        raise MesherError("invalid_request", str(exc)) from exc
    options["sizing"] = sizing
    return source, output, options, unit


def mesh(request: MeshRequest, *, progress=None, cancel=None) -> MeshResult:
    """Publish once after read-back. Progress receives (stage, completed, 6)."""
    source, output, options, unit = _validate(request)
    event = _Cancellation(cancel)
    if progress is not None and not callable(progress):
        raise MesherError("invalid_request", "Expected a progress callback")

    def checkpoint(stage, completed):
        if progress is not None:
            progress(stage, completed, 6)
        if event.is_set():
            raise CancelledError("cancelled", "Meshing cancelled", {"stage": stage})

    try:
        digest, diagnostics, summary = generate(source, output, options, unit, checkpoint, event)
    except WorkerCancelled as exc:
        raise CancelledError("cancelled", str(exc), exc.details) from exc
    except GmshBackendError as exc:
        raise MesherError(exc.code, str(exc), exc.details) from exc
    except (OSError, MemoryError) as exc:
        raise MesherError("resource_error", str(exc)) from exc
    except (ValueError, KeyError, IndexError, ArithmeticError) as exc:
        raise MesherError("verification_failed", str(exc)) from exc
    return MeshResult(output / "mesh.msh", output / "report.json", digest,
                      _convert(diagnostics, MappingProxyType, tuple), _convert(summary, MappingProxyType, tuple),
                      output / "mesh.inp" if request.calculix else None,
                      output / "mesh.msh22.meta.json" if request.msh_version == "2.2" else None)
