"""Per-face wall-thickness fields attached to a CAD surface meshing request.

A field record is a JSON object::

    {"schema": 1, "state": "current", "geometry_sha256": <source sha256>,
     "coordinate_space": "cad", "length_unit": <unit>,
     "faces": [{"face_id": 0, "value_kind": "constant", "thickness": 2.0,
                "value_method": "<how it was measured>"}, ...],
     "samples": [{"face_id": 3, "position": [x, y, z], "thickness": 1.5}, ...]}

Constant faces are mapped exactly onto every surface element of that face.
Sampled faces need a surface-parameter interpolation that lives with the tool
that measured them; their elements are reported as unmapped (NaN) and the
mapping is then not adoptable.
"""
from __future__ import annotations

import math

import numpy as np


def _positive(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def validate_field(field, *, source_sha256, length_unit):
    """Return ``field`` if it describes the given source and unit, else raise."""
    if not isinstance(field, dict) or field.get("schema") != 1:
        raise ValueError("Unknown CAD thickness field schema.")
    if field.get("state") != "current" or field.get("geometry_sha256") != source_sha256:
        raise ValueError("The CAD thickness field belongs to different or edited geometry.")
    if field.get("coordinate_space") != "cad" or field.get("length_unit") != length_unit:
        raise ValueError("CAD thickness values must use the CAD coordinate unit.")
    faces = field.get("faces", [])
    if not isinstance(faces, list):
        raise ValueError("CAD thickness face records must be a list.")
    seen, constant = set(), set()
    for record in faces:
        face = record.get("face_id") if isinstance(record, dict) else None
        if type(face) is not int or face < 0 or face in seen:
            raise ValueError("CAD thickness face records need unique zero-based face IDs.")
        seen.add(face)
        kind = record.get("value_kind", "samples")
        if kind not in ("constant", "samples"):
            raise ValueError("Unknown CAD thickness value kind.")
        if record.get("periodic") and kind != "constant":
            raise ValueError("Periodic faces need a constant thickness.")
        if kind == "constant":
            if not _positive(record.get("thickness")) or not record.get("value_method"):
                raise ValueError("A constant thickness needs a positive value and its measuring method.")
            constant.add(face)
    samples = field.get("samples", [])
    if not isinstance(samples, list) or (not samples and not constant):
        raise ValueError("The CAD thickness field has no values.")
    for sample in samples:
        face = sample.get("face_id") if isinstance(sample, dict) else None
        if type(face) is not int or face < 0:
            raise ValueError("Thickness samples need zero-based face IDs.")
        if face in constant:
            raise ValueError("A CAD face cannot have both sampled and constant thickness.")
        position = np.asarray(sample.get("position"), dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all() or not _positive(sample.get("thickness")):
            raise ValueError("Thickness samples need a finite 3D position and a positive thickness.")
    return field


def map_constant_thickness(field, triangle_faces, quad_faces):
    """Per-element thickness for constant faces; NaN elsewhere."""
    constants = {record["face_id"]: float(record["thickness"])
                 for record in field.get("faces", []) if record.get("value_kind") == "constant"}
    values = {}
    for name, faces in (("triangle", triangle_faces), ("quad", quad_faces)):
        faces = np.asarray(faces, dtype=np.int64)
        values[name] = np.array([constants.get(int(f), np.nan) for f in faces], dtype=float)
    mapped = sorted(constants)
    used = {int(f) for f in np.concatenate([np.asarray(triangle_faces), np.asarray(quad_faces)])}
    unmapped = sorted(used - set(mapped))
    report = {"method": "exact_constant_faces", "mapped_face_ids": mapped,
              "unmapped_face_ids": unmapped, "adoptable": not unmapped}
    return values, report


__all__ = ["map_constant_thickness", "validate_field"]
