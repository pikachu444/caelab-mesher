"""Generate, persist and re-admit a field-aligned conforming CAD hybrid candidate."""

from itertools import chain
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from ..adapters.field_hex_transition import audit_solid
from ..adapters.field_hex_worker import _flux, _signature
from ..adapters.gmsh_backend import cad_coordinate_length_unit
from ..adapters.hybrid_hex_core_geometry import audit_faces
from ..adapters.msh_worker import read_msh
from ..errors import PrepError
from .hybrid_hex_core import HybridHexCoreCandidate, _native_mesh, _run_worker
from .mesh_candidates import AssetDigest, _sha


ENGINE = "gmsh_rtree_hxt_combine"


def verify_interior(groups, skin, coordinates, evidence, volume):
    """Audit the serialized mixed region against its original unit-diameter shell."""
    cells = {kind: rows.tolist() for kind, rows in groups}
    facets = [row for patch in skin for row in patch.tolist()]
    _, exterior = audit_solid(cells, facets)
    used = set(chain.from_iterable(row for rows in cells.values() for row in rows))
    nodes = {i: tuple(coordinates[i]) for i in used}
    if (len(cells[5]) != evidence["core"]["core_voxels"]
            or audit_faces(nodes, cells, exterior) != evidence["interfaces"]):
        raise ValueError("Hybrid core or interface inventory changed")
    flux = _flux(exterior, nodes)
    if (not math.isclose(flux, volume, rel_tol=1e-8)
            or not math.isclose(flux, evidence["faceted_volume_rel"], rel_tol=1e-8)):
        raise ValueError("Hybrid volume differs from the fixed CAD skin")


def verify_field_export(raw, report):
    """Independently verify all CAD entity/element records and all standard-cell faces."""
    if raw["format_version"] != "4.1" or report["sdk_reopen_verified"] is not True or report["field_backend"] != ENGINE:
        raise ValueError("A field-aligned SDK-reopened Gmsh 4.1 artifact is required")
    solid = report["solid"]
    groups = raw["physical_groups"]
    if len(groups) != 1 or groups[0]["dimension"] != 3 or groups[0]["name"] != "CAD solid":
        raise ValueError("The field-aligned candidate must have one named CAD solid")
    blocks, cells, skin = {}, {}, []
    allowed = {0: {15}, 1: {1}, 2: {2, 3}, 3: {4, 5, 7}}
    for block in raw["blocks"]:
        dim, tag, typ = (block[k] for k in ("dimension", "entity_tag", "element_type"))
        if typ not in allowed[dim] or (dim, tag, typ) in blocks:
            raise ValueError(f"Unexpected field-aligned block {dim}/{tag}/{typ}")
        rows = list(map(tuple, block["connectivity"]))
        blocks[dim, tag, typ] = block["ids"], rows
        if dim == 3:
            if tag != solid or block["physical_tags"] != [groups[0]["tag"]]:
                raise ValueError("Field-aligned element has a different CAD solid owner")
            cells[typ] = rows
        elif dim == 2:
            skin.extend(rows)
    expected = {**report["cad_element_signature"], **report["volume_element_signature"]}
    if _signature(blocks) != expected:
        raise ValueError("Field-aligned CAD entity, element ID or oriented connectivity changed")
    if not cells.get(5):
        raise ValueError("The field-aligned candidate has no Hex8 cells")
    entities = {(r["dimension"], r["tag"]): r for r in raw["entities"]}
    expected_faces = {abs(t) for t in entities[3, solid]["boundary_tags"]}
    if {tag for dim, tag, _ in blocks if dim == 2} != expected_faces:
        raise ValueError("The field-aligned mesh misses a boundary of the original CAD solid")
    used = set(chain.from_iterable(row for rows in cells.values() for row in rows))
    if used != set(raw["nodes"]["ids"]):
        raise ValueError("Missing or orphaned node in the field-aligned CAD mesh")
    audit, _ = audit_solid(cells, skin)
    if audit != report["face_audit"]:
        raise ValueError("Field-aligned face connectivity differs from its original checked CAD skin")
    return raw


def generate_field_hex_candidate(source_path, output_dir, mesh_size, *, length_unit="mm",
                                 min_scaled_jacobian=.025, min_tet_sicn=.08, relative_volume_tolerance=.03,
                                 timeout=120., cancel_event=None):
    """Create an immutable single-solid STEP/BREP candidate with local transition adaptation."""
    source = Path(source_path).expanduser().resolve()
    if source.suffix.lower() not in {".step", ".stp", ".brep", ".brp"} or not source.is_file():
        raise PrepError("invalid_hybrid_source", "Choose a readable STEP or BREP solid")
    unit = cad_coordinate_length_unit(source, length_unit)
    settings = {"mesh_size": mesh_size, "min_scaled_jacobian": min_scaled_jacobian, "min_tet_sicn": min_tet_sicn,
                "relative_volume_tolerance": relative_volume_tolerance, "timeout": timeout}
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in settings.values()):
        raise PrepError("invalid_hybrid_request", "Field-aligned sizes, tolerances and time limit must be finite")
    if min(mesh_size, timeout) <= 0 or max(min_scaled_jacobian, min_tet_sicn, relative_volume_tolerance) > 1:
        raise PrepError("invalid_hybrid_request", "Field-aligned sizes must be positive and fractions at most one")
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    identifier = uuid4()
    folder = target / f"field-hex-{identifier}"
    settings.update(length_unit=unit, assembly=False, field_backend=ENGINE, allow_tet_fallback=False)
    with TemporaryDirectory(dir=target, prefix=".field-hex-") as temporary:
        stage = Path(temporary)
        snapshot = stage / f"source{source.suffix.lower()}"
        digest = _sha(source)
        shutil.copyfile(source, snapshot)
        if _sha(snapshot) != digest:
            raise PrepError("candidate_changed", "The CAD source changed while making its snapshot")
        report = _run_worker(snapshot, stage, settings, cancel_event, timeout,
                             worker_module="caelab_mesher.adapters.field_hex_worker")
        paths = {"source": snapshot.name, "request": "request.json", "msh": "mesh.msh", "report": "report.json"}
        try:
            raw = verify_field_export(read_msh(stage / paths["msh"]), report)
        except (ValueError, KeyError, TypeError) as error:
            raise PrepError("hybrid_mesh_output", str(error)) from error
        if _sha(source) != digest or _sha(snapshot) != digest:
            raise PrepError("candidate_changed", "The source CAD changed during field-aligned meshing")
        report.update(mesh_uuid=str(identifier), source_original_path=str(source), assets={
            role: {"name": name, "sha256": _sha(stage / name)} for role, name in paths.items() if role != "report"})
        (stage / paths["report"]).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        assets = tuple(AssetDigest(role, str(folder / name), _sha(stage / name)) for role, name in paths.items())
        native = _native_mesh(raw, identifier, unit, assets, assembly=False)
        if cancel_event is not None and cancel_event.is_set():
            raise PrepError("cancelled", "Field-aligned meshing was cancelled")
        stage.rename(folder)
    return HybridHexCoreCandidate(native, folder / paths["msh"], folder / paths["report"], report["quality"],
                                  report["face_audit"], report["core_audit"], report["cad_volume"],
                                  report["mesh_volume"], report["backend_version"], None)
