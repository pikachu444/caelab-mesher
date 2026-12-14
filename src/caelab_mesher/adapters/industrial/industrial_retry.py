"""Recover only failed CAD faces by extending the existing wire sizes locally."""
from __future__ import annotations

from .surface import check_preserved, fingerprints, native_face_completion


def retry_perimeters(gmsh, faces):
    """Retriangulate incomplete faces without changing any pre-existing wire.

    Call on a disposable, uncommitted surface candidate before 3D meshing.
    A failed retry raises and the caller must discard the native model.
    """
    model = gmsh.model
    status = native_face_completion(model, faces)
    failed = {int(tag): row["reason"] for tag, row in status.items() if not row["complete"]}
    if not failed:
        return {}
    if any(len(ids) for ids in model.mesh.getElements(3)[1]):
        raise ValueError("Refusing to remesh a face underneath volume elements")
    before = fingerprints(model)
    settings = {
        "Mesh.MeshOnlyVisible": 1,
        "Mesh.MeshOnlyEmpty": 1,
        "Mesh.MeshSizeExtendFromBoundary": 1,
        "Mesh.Renumber": 0,
    }
    previous = {key: gmsh.option.getNumber(key) for key in settings}
    entities = model.getEntities()
    visible = [pair for pair in entities if model.getVisibility(*pair)]
    selected = [(2, tag) for tag in sorted(failed)]
    try:
        for name, value in settings.items():
            gmsh.option.setNumber(name, value)
        model.setVisibility(entities, 0, recursive=False)
        model.setVisibility(selected, 1, recursive=False)
        model.mesh.clear(selected)
        model.mesh.generate(2)
    finally:
        model.setVisibility(entities, 0, recursive=False)
        model.setVisibility(visible, 1, recursive=False)
        for name, value in previous.items():
            gmsh.option.setNumber(name, value)
    check_preserved(before, before, fingerprints(model), failed)
    repaired = native_face_completion(model, sorted(failed))
    if not all(row["complete"] for row in repaired.values()):
        raise ValueError("Local extension did not recover every failed CAD perimeter")
    return {name: dict(previous_reason=failed[int(name)], triangles=row["triangles"])
            for name, row in repaired.items()}
