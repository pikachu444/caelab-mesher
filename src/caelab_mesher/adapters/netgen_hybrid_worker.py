"""Two isolated phases: original Netgen CAD certification, then Gmsh PLC fill."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from uuid import uuid4

from .hybrid_hex_core_geometry import require


from .netgen_hybrid_checkpoint import (digest, find_checkpoint, publish_checkpoint,
                                        runtime_identity, write_json)


def progress(folder, state, **details):
    write_json(folder / "progress.json", {"state": state, **details})
    print(json.dumps({"state": state, **details}), flush=True)


def _unpack_skin(data):
    solid, mass, nodes, faces, shells, volume = data
    return (solid, mass, {int(i): tuple(xyz) for i, xyz in nodes.items()},
            {int(i): [tuple(row) for row in rows] for i, rows in faces.items()},
            [[tuple(row) for row in shell] for shell in shells], volume)


def _unpack(data):
    skin = _unpack_skin(data["skin"])
    prepared = data["prepared"]
    for candidate in [prepared] + ([prepared["alternate"]] if "alternate" in prepared else []):
        candidate["nodes"] = {int(i): tuple(xyz) for i, xyz in candidate["nodes"].items()}
        candidate["cells"] = {int(i): [tuple(row) for row in rows] for i, rows in candidate["cells"].items()}
        candidate["cavity"] = [tuple(row) for row in candidate["cavity"]]
    return skin, prepared


def prepare(package, run, request):
    import netgen
    from netgen import occ  # Load the same native geometry libraries before fingerprinting.
    from ..reconstruction.cad_mesh_archive import CadMeshArchive
    from ..reconstruction.cad_mesh_pipeline import CadTopology
    from .hybrid_hex_core_worker import prepare_solid
    from .netgen_hybrid_geometry import read_boundaries, verify_ownership

    archive = CadMeshArchive.load(package)
    mesh = archive.mesh
    require(mesh.report["coordinate_unit"] == request["length_unit"], "Boundary and core coordinate units differ.")
    cache = Path(request["prepared_cache"])
    cache.mkdir(parents=True, exist_ok=True)
    contract = {"signature": request["preparation_signature"], "runtime": runtime_identity(),
                "source_sha256": mesh.report["source_sha256"], "interface_policy": request["interface_policy"]}
    completed = find_checkpoint(cache, "prepared", "prepared.json", contract)
    if completed:
        progress(run, "prepared_checkpoint_reused", path=str(completed[0]))
        return {"prepared": str(completed[0]), "reused": True}
    progress(run, "reading_original_cad")
    topology = CadTopology({"path": mesh.report["source_path"], "dimension": 3})
    model = verify_ownership(mesh, topology, request["interface_policy"])
    boundary = find_checkpoint(cache, "boundary", "boundary.json", contract)
    if boundary:
        boundary_folder, boundary_record = boundary
        preparation = boundary_record["preparation"]
        parts = [_unpack_skin(json.loads((boundary_folder / f"skin-{solid}.json").read_text()))
                 for solid in boundary_record["solids"]]
        progress(run, "boundary_checkpoint_reused", path=str(boundary_folder), solids=len(parts))
    else:
        parts, preparation = read_boundaries(mesh, topology, model, request["interface_policy"], request,
            lambda state, **details: progress(run, state, **details))
        stage = cache / f".incomplete-boundary-{uuid4()}"
        stage.mkdir()
        try:
            for skin in parts:
                write_json(stage / f"skin-{skin[0]}.json", skin)
            boundary_folder, boundary_record = publish_checkpoint(stage, cache, "boundary", "boundary.json", contract,
                {"status": "verified_boundary_only", "preparation": preparation, "solids": [skin[0] for skin in parts]})
            progress(run, "boundary_checkpoint_written", path=str(boundary_folder), solids=len(parts))
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    cores, reused_cores = [], []
    for ordinal, skin in enumerate(parts, 1):
        solid = skin[0]
        owner = next(row for row in preparation["source_volume_map"] if row["backend_tag"] == solid)
        owner_hash = hashlib.sha256(json.dumps(owner, sort_keys=True).encode()).hexdigest()
        part_contract = {**contract, "solid": solid, "source_ownership_sha256": owner_hash,
                         "verified_skin_sha256": boundary_record["files"][f"skin-{solid}.json"]}
        cached = find_checkpoint(cache, f"core-{solid}", "core.json", part_contract)
        if cached:
            core_folder, core_record = cached
            reused_cores.append(solid)
            progress(run, "core_checkpoint_reused", solid=solid, ordinal=ordinal, solids=len(parts), path=str(core_folder))
        else:
            progress(run, "certifying_core", solid=solid, ordinal=ordinal, solids=len(parts))
            prepared = prepare_solid(model, skin, request)
            stage = cache / f".incomplete-core-{solid}-{uuid4()}"
            stage.mkdir()
            try:
                write_json(stage / f"part-{solid}.json", {"skin": skin, "prepared": prepared})
                core_folder, core_record = publish_checkpoint(stage, cache, f"core-{solid}", "core.json", part_contract,
                    {"status": "certified_solid_core_only", "solid": solid})
            finally:
                if stage.exists():
                    shutil.rmtree(stage)
            progress(run, "core_certified", solid=solid, ordinal=ordinal, solids=len(parts),
                     fallback_reason=prepared["fallback_reason"], core_hexes=len(prepared["cells"].get(5, [])))
        cores.append((solid, core_folder))
    stage = cache / f".incomplete-prepared-{uuid4()}"
    stage.mkdir()
    try:
        for solid, core_folder in cores:
            shutil.copyfile(core_folder / f"part-{solid}.json", stage / f"part-{solid}.json")
        complete, record = publish_checkpoint(stage, cache, "prepared", "prepared.json", contract,
            {"status": "certified_core_and_boundary_only", "signature": request["preparation_signature"],
             "netgen_version": netgen.config.version, "preparation": preparation, "solids": [skin[0] for skin in parts],
             "boundary_triangles": len(mesh.triangles), "input_dimension": mesh.dimension, "input_volume_cells_reused": False})
        progress(run, "prepared_checkpoint_written", path=str(complete))
        return {"prepared": str(complete), "reused": False,
                "boundary_reused": boundary is not None, "reused_core_solids": reused_cores}
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def fill(prepared_folder, run, request):
    import gmsh
    from .hybrid_assembly import assemble
    from .hybrid_hex_core_worker import fill_prepared_solid, verify_sdk_export
    record = json.loads((prepared_folder / "prepared.json").read_text())
    require(prepared_folder.name[len("prepared-complete-"):].split("-")[0] == digest(prepared_folder / "prepared.json") and
            record["status"] == "certified_core_and_boundary_only" and
            record["signature"] == request["preparation_signature"], "Prepared CAD/core checkpoint does not match.")
    require(all(Path(name).name == name and digest(prepared_folder / name) == value
                for name, value in record["files"].items()), "Prepared CAD/core checkpoint file changed.")
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        for name, value in {"General.Terminal": 0, "General.NumThreads": 1, "Mesh.ElementOrder": 1,
                "Mesh.Renumber": 0, "Mesh.SaveAll": 1, "Mesh.MshFileVersion": 4.1, "Mesh.Binary": 0}.items():
            gmsh.option.setNumber(name, value)
        gmsh.option.setNumber("Mesh.MeshSizeMax", request["tet_size"])
        all_ids = {int(pair[1]) for part in record["preparation"]["source_volume_map"] for pair in part["source_node_map"]}
        def parts():
            for ordinal, solid in enumerate(record["solids"], 1):
                progress(run, "constrained_fill", solid=solid, ordinal=ordinal, solids=len(record["solids"]))
                skin, prepared = _unpack(json.loads((prepared_folder / f"part-{solid}.json").read_text()))
                part = fill_prepared_solid(gmsh, skin, prepared, request)
                gmsh.model.remove()
                progress(run, "solid_filled", solid=solid, ordinal=ordinal, solids=len(record["solids"]),
                         quality=part["quality"], fallback_reason=part["fallback_reason"])
                yield solid, part
        result = assemble(gmsh, parts(), all_ids, interface_policy=request["interface_policy"])
        output = run / "mesh.msh"
        gmsh.write(str(output))
        progress(run, "assembly_written")
        verify_sdk_export(gmsh, output, result, assembly=True)
        return {**result, "schema_version": 1, "backend_version": gmsh.__version__,
                "mesh_path": str(output), "sdk_reopen_verified": True,
                "preparation": record["preparation"], "boundary_reuse": {
                    "backend": "netgen", "version": record["netgen_version"],
                    "triangles": record["boundary_triangles"], "input_dimension": record["input_dimension"],
                    "input_volume_cells_reused": False, "cad_surface_remeshed": False,
                    "tet_size": request["tet_size"],
                    "prepared_checkpoint": str(prepared_folder)}}
    finally:
        gmsh.finalize()


def main():
    phase, source, directory, settings = sys.argv[1:]
    run = Path(directory)
    try:
        request = json.loads(Path(settings).read_text())
        function = prepare if phase == "prepare" else fill if phase == "fill" else None
        require(function is not None, "Unknown isolated Netgen hybrid phase.")
        result = {"ok": True, **function(Path(source), run, request)}
    except Exception as error:
        result = {"ok": False, "error": str(error)}
        progress(run, "rejected", phase=phase, reason=str(error))
    write_json(run / f"{phase}-report.json", result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
