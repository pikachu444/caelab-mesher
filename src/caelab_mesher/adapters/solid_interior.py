"""Install audited linear interiors without replacing the classified CAD skin."""
from itertools import chain
from math import sqrt

from ..errors import MesherError
from .field_hex_worker import _inventory, _signature
from .hybrid_hex_core_worker import mesh_solid, read_solid_skin


def _install(sdk, tag, skin_nodes, result):
    # The private annulus model allocates its own tags. Only its prescribed
    # shell nodes are already part of the assembly-wide namespace.
    extra = [(i, xyz) for i, xyz in result["nodes"] if i not in skin_nodes]
    first = int(sdk.getMaxNodeTag()) + 1
    mapping = {i: first+j for j, (i, _) in enumerate(extra)}
    sdk.addNodes(3, tag, list(mapping.values()), [v for _, xyz in extra for v in xyz])
    for kind, _, rows in result["cells"]:
        sdk.addElementsByType(tag, kind, [], [mapping.get(i, i) for i in chain.from_iterable(rows)])


def fill_interiors(gmsh, cad, regions, support, sizing, targets):
    """Build each annulus on the same Stage 2 triangles, including shared faces."""
    model = gmsh.model
    chart = model.getCurrent()
    summary = support["hybrid"]
    original = _signature(_inventory(model, (0, 1, 2)))
    controls = support.get("applied_controls", {})
    h = sizing["h_max_rel"]
    for tag in regions:
        floor = controls.get("entity_min_rel", {}).get(f"3:{tag}", sizing["h_min_rel"] or 0.)
        cap = support.get("entity_caps_rel", {}).get(f"3:{tag}", h)
        pitch = max(floor, min(targets.get((3, tag), h), cap))
        # Maximize the square pyramid's base SJ within the cube's certified
        # circumradius. The tip stays inside the adjacent half-cell.
        settings = {"core_size": pitch, "adaptive_core": True, "safety_margin": pitch/8,
                    "pyramid_height_ratio": (sqrt(3)-1)/2,
                    "h_min_rel": floor, "allow_tet_fallback": False,
                    "relative_volume_tolerance": .005, "min_scaled_jacobian": .025, "min_tet_sicn": .08}
        skin = read_solid_skin(gmsh, tag, settings, mass=support["volumes"][tag]/support["diameter"]**3)
        model.setCurrent(cad)
        # The constrained fill owns its own Gmsh logger and temporary models.
        errors = [m for m in gmsh.logger.get() if m.startswith("Error:")]
        if errors:
            raise MesherError("geometry_error", "Gmsh logged errors before interior fill", {"messages": errors[-5:]})
        gmsh.logger.stop()
        try:
            gmsh.option.setNumber("Mesh.MeshSizeMin", floor)
            gmsh.option.setNumber("Mesh.MeshSizeMax", pitch)
            result = mesh_solid(gmsh, skin, settings)
        finally:
            if model.getCurrent() == "hex-core":
                model.remove()
            model.setCurrent(chart)
            gmsh.logger.start()
        _install(model.mesh, tag, skin[2], result)
        summary["region_strategies"][tag] = "hex_core"
        summary.setdefault("interiors", {})[tag] = {
            "sweep_rejection": summary["fallback_reasons"].pop(tag),
            "core": result["core_audit"], "interfaces": result["face_audit"],
            "faceted_volume_rel": skin[-1], "tet_algorithm": result["tet_algorithm"],
            "pyramid_height_ratio": settings["pyramid_height_ratio"]}
    if _signature(_inventory(model, (0, 1, 2))) != original:
        raise ValueError("Interior fill changed the classified CAD skin")
