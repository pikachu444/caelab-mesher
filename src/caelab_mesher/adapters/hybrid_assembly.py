"""Hybrid assemblies with explicit conformal or original independent topology."""
from collections import defaultdict
from itertools import chain
from pathlib import Path

from .gmsh_worker import _prepare_interfaces
from .hybrid_boundary_sizing import install_pole_size_policy, pole_size_policy
from .hybrid_hex_core_geometry import audit_assembly_faces, require, same_cycle
from .hybrid_hex_core_worker import _coordinates, generate_checked, mesh_solid, read_solid_skin


def assemble(gmsh, part_results, all_skin_ids, *, interface_policy="conformal"):
    """Renumber only private nodes. Shared identifiers originate on the common CAD skin."""
    next_node = max(all_skin_ids) + 1
    nodes, faces, owners = {}, {}, defaultdict(list)
    part_cells, part_boundaries, reports = {}, {}, {}
    for solid, part in part_results:
        local_skin = part["skin_by_face"]
        skin_nodes = set(chain.from_iterable(chain.from_iterable(local_skin.values())))
        remap = {}
        for n, xyz in part["nodes"]:
            if n in skin_nodes:
                require(n not in nodes or nodes[n] == xyz, f"CAD interface node {n} moved on part {solid}")
                allocated = n
            else:
                allocated = next_node
                next_node += 1
            nodes[allocated] = xyz
            remap[n] = allocated
        part_boundaries[solid] = []
        for face, tris in local_skin.items():
            orientation = 1
            if face in faces:
                old = {tuple(sorted(tri)): tri for tri in faces[face]}
                require(len(owners[face]) == 1 and len(old) == len(tris)
                        and all(tuple(sorted(t)) in old and same_cycle(old[tuple(sorted(t))], t[::-1])
                                for t in tris), f"Shared CAD surface {face} has inconsistent oriented triangles")
                orientation = -1
            else:
                faces[face] = tris
            owners[face].append(solid)
            part_boundaries[solid].append(orientation * face)
        part_cells[solid] = {typ: [tuple(remap[n] for n in row) for row in rows]
                             for typ, _, rows in part["cells"]}
        reports[solid] = {key: part[key] for key in ("quality", "cad_volume", "mesh_volume",
                          "faceted_volume", "tet_algorithm", "face_audit", "fallback_reason", "core_audit")}
        if "tet_optimization" in part:
            reports[solid]["tet_optimization"] = part["tet_optimization"]
        coordinates = [xyz for _, xyz in part["nodes"]]
        reports[solid]["mesh_bbox"] = [min(p[axis] for p in coordinates) for axis in range(3)] + [
            max(p[axis] for p in coordinates) for axis in range(3)]
    exterior = [tri for face, triangles in faces.items() if len(owners[face]) == 1 for tri in triangles]
    audit = audit_assembly_faces(nodes, part_cells, exterior, interface_policy=interface_policy)
    model = gmsh.model
    model.add("hybrid-assembly")
    used, next_cell, blocks = set(), 1, []
    def add_nodes(dim, tag, required):
        ids = sorted(required - used)
        if ids:
            model.mesh.addNodes(dim, tag, ids, list(chain.from_iterable(nodes[n] for n in ids)))
            used.update(ids)
    for face, tris in sorted(faces.items()):
        model.addDiscreteEntity(2, face)
        add_nodes(2, face, set(chain.from_iterable(tris)))
        model.mesh.addElementsByType(face, 2, list(range(next_cell, next_cell + len(tris))),
                                     list(chain.from_iterable(tris)))
        next_cell += len(tris)
    for solid, typed in sorted(part_cells.items()):
        model.addDiscreteEntity(3, solid, part_boundaries[solid])
        add_nodes(3, solid, {n for rows in typed.values() for row in rows for n in row})
        for typ, rows in sorted(typed.items()):
            ids = list(range(next_cell, next_cell + len(rows)))
            model.mesh.addElementsByType(solid, typ, ids, list(chain.from_iterable(rows)))
            blocks.append([solid, typ, ids, rows])
            next_cell += len(rows)
        model.setPhysicalName(3, model.addPhysicalGroup(3, [solid]), f"CAD solid {solid}")
    require(used == nodes.keys(), "Unused nodes in merged hybrid assembly")
    return dict(nodes=sorted(nodes.items()), blocks=blocks, parts=reports, face_audit=audit,
                surfaces={tag: {"owners": owners[tag], "triangles": tris} for tag, tris in faces.items()},
                interface_checks={"policy": interface_policy,
                    "shared_surface_count": sum(len(values) > 1 for values in owners.values()),
                    "separate_nodes_at_coincident_coordinates": len(nodes) - len(set(nodes.values())),
                    "independent_node_ids_verified": interface_policy == "independent",
                    "overlap_resolution_performed": False,
                    "contact_conditions_created": False})


def generate_assembly(request):
    import gmsh
    source = Path(request["source"])
    policy = request.get("interface_policy", "conformal")
    require(policy in {"conformal", "independent"}, "Unknown hybrid assembly interface policy.")
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.Renumber", 0)
        gmsh.option.setNumber("Mesh.SaveAll", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        model = gmsh.model
        model.add("assembly-cad")
        model.occ.importShapes(str(source), highestDimOnly=False)
        model.occ.synchronize()
        original = {tag: {"source_bbox": list(model.occ.getBoundingBox(3, tag)),
                         "source_center_of_mass": list(model.occ.getCenterOfMass(3, tag)),
                         "source_face_tags": sorted(abs(face) for dim, face in
                             model.getBoundary([(3, tag)], oriented=False))}
                    for _, tag in model.getEntities(3)}
        from .hybrid_cad_ownership import certify_boundary_aliases
        source_aliases = certify_boundary_aliases(gmsh, model.getEntities(3), request.get("adaptive_core", False))
        preparation, closures = _prepare_interfaces(gmsh, policy, source.suffix.lower())
        preparation["interface_policy"] = policy
        preparation["source_boundary_aliases"] = source_aliases
        preparation["independent_is_preflight_only"] = policy == "independent"
        for mapping in preparation["source_volume_map"]:
            mapping.update(original[mapping["source_backend_tag"]])
        solids = sorted(closures)
        require(solids, "Provide closed OCC solids for an assembly")
        owned = {s for closure in closures.values() for s in closure}
        require(all(entity in owned for dim in (0, 1, 2) for entity in model.getEntities(dim)),
                "Assembly contains unowned lower-dimensional CAD entities")
        gmsh.option.setNumber("Mesh.MeshSizeMax", request["boundary_size"])
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        numeric_policy = pole_size_policy(gmsh)
        request = {**request, "boundary_numeric_policy": numeric_policy}
        checkpoint, boundary, curves = None, None, None
        if request.get("boundary_checkpoint_root"):
            from .hybrid_boundary_checkpoint import BoundaryCheckpoint
            checkpoint = BoundaryCheckpoint(gmsh, source, request, preparation)
            boundary = checkpoint.restore()
        if boundary is None:
            if checkpoint:
                curve_checkpoint = BoundaryCheckpoint(gmsh, source, request, preparation,
                                                       dimension=1, run=checkpoint.run)
                curves = curve_checkpoint.restore()
                previous_curves = None
                if curves is None and numeric_policy["entities"]:
                    previous_curves = curve_checkpoint.restore(previous_uncapped_curves=True)
                    if previous_curves:
                        affected = [(1, row["tag"]) for row in numeric_policy["entities"]
                                    if row["dimension"] == 1]
                        gmsh.model.mesh.clear(affected)
                if numeric_policy["entities"]:
                    install_pole_size_policy(gmsh, numeric_policy)
                if curves is None:
                    checkpoint.progress("curves_meshing", solids=len(solids))
                    previous = gmsh.option.getNumber("Mesh.MeshOnlyEmpty")
                    try:
                        if previous_curves:
                            gmsh.option.setNumber("Mesh.MeshOnlyEmpty", 1)
                        generate_checked(gmsh, 1)
                    finally:
                        gmsh.option.setNumber("Mesh.MeshOnlyEmpty", previous)
                    curves = curve_checkpoint.save()
                    if previous_curves:
                        curves["previous_uncapped_checkpoint"] = previous_curves["path"]
                        curves["remeshed_curves"] = [tag for dim, tag in affected]
                checkpoint.progress("boundary_meshing", solids=len(solids))
            elif numeric_policy["entities"]:
                install_pole_size_policy(gmsh, numeric_policy)
            previous = gmsh.option.getNumber("Mesh.MeshOnlyEmpty")
            try:
                if checkpoint:
                    gmsh.option.setNumber("Mesh.MeshOnlyEmpty", 1)
                generate_checked(gmsh, 2)
            finally:
                gmsh.option.setNumber("Mesh.MeshOnlyEmpty", previous)
                if numeric_policy["entities"]:
                    gmsh.model.mesh.removeSizeCallback()
            if checkpoint:
                boundary = checkpoint.save()
        all_ids = _coordinates(model).keys()
        def parts():
            for index, solid in enumerate(solids, 1):
                if checkpoint:
                    checkpoint.progress("solid_meshing", solid=solid, ordinal=index, solids=len(solids))
                model.setCurrent("assembly-cad")
                part = mesh_solid(gmsh, read_solid_skin(gmsh, solid, request), request)
                model.remove()
                if checkpoint:
                    checkpoint.progress("solid_completed", solid=solid, ordinal=index,
                        solids=len(solids), quality=part["quality"], fallback_reason=part["fallback_reason"])
                yield solid, part
        result = assemble(gmsh, parts(), all_ids, interface_policy=policy)
        output = Path(request["output_dir"]) / "mesh.msh"
        gmsh.write(str(output))
        if checkpoint:
            checkpoint.progress("assembly_written", solids=len(solids))
        return {**result, "schema_version": 1, "backend_version": gmsh.__version__,
                "mesh_path": str(output), "preparation": preparation,
                "boundary_checkpoint": boundary, "curve_checkpoint": curves,
                "boundary_numeric_policy": numeric_policy}
    finally:
        gmsh.finalize()
