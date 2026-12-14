"""Neutral re-admission records for generated solid mesh candidates.

The mesher re-reads its own saved packages (pyramid-free and Tet-to-Hex) and
returns the verified mesh with the quality floors and part volumes recorded at
generation time. Solver capability gates are *not* part of this package: an
application that adopts meshes into a solver model passes its own
``solver_gate(native, solver_selection=...)`` callable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..errors import PrepError

GENERATED_SOLID_SOURCES = frozenset({
    "revolved_hex_sweep", "hybrid_hex_core", "hybrid_assembly", "tet4_to_hex8", "pyramid_free"})
#: Generated kinds whose saved packages this package can re-admit by itself.
MESHER_ADMITTED_SOURCES = frozenset({"tet4_to_hex8", "pyramid_free"})


@dataclass(frozen=True)
class GeneratedSolidAdmission:
    mesh: object
    minimum_scaled_jacobian: float
    minimum_tet_sicn: float
    volumes: dict = field(default_factory=dict)
    source_original_path: str | None = None
    original_input_paths: tuple = ()

    @classmethod
    def read(cls, native, *, solver_gate=None, solver_selection=None):
        kind = getattr(native, "source_kind", None)
        try:
            if kind == "pyramid_free":
                from .pyramid_free import read_native_admission
                return read_native_admission(native, solver_gate=solver_gate, solver_selection=solver_selection)
            if kind == "tet4_to_hex8":
                from .tet_hex_conversion import read_native_admission
                return read_native_admission(native, solver_gate=solver_gate)
        except (PrepError, InterruptedError):
            raise
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise PrepError("invalid_native_mesh", "Malformed generated mesh package.",
                            {"reason": str(error), "source_kind": kind}) from error
        if kind in GENERATED_SOLID_SOURCES:
            raise PrepError("admission_unavailable",
                            "This generated solid is re-admitted by the application that adopts it.",
                            {"source_kind": kind})
        raise PrepError("invalid_native_mesh", "Expected a generated solid candidate.", {"source_kind": kind})

    def validate_coordinates(self, coordinates):
        kind = self.mesh.source_kind
        if kind == "pyramid_free":
            from .pyramid_free import validate_native_coordinates
            return validate_native_coordinates(self, coordinates)
        if kind == "tet4_to_hex8":
            from .tet_hex_conversion import validate_native_coordinates
            return validate_native_coordinates(self, coordinates)
        raise PrepError("admission_unavailable", "Coordinate validation is unavailable for this source.",
                        {"source_kind": kind})


__all__ = ["GENERATED_SOLID_SOURCES", "GeneratedSolidAdmission", "MESHER_ADMITTED_SOURCES"]
