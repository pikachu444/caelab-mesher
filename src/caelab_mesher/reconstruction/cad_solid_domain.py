"""Select the requested single solid without meshing unrelated lower dimensions.

An OCC compound can contain a valid solid and additional independent faces,
curves or vertices. The bulk 3-D domain is the original solid, including every
one of its outer and inner shells. Keep explicit original-entity mappings and
the excluded context inventory; do not repair, fuse or rewrite the input CAD.
"""
from __future__ import annotations

from copy import copy
import json
import math
import numpy as np


def select_single_solid_domain(topology):
    if topology.solid_count != 1:
        raise ValueError("Pyramid-free meshing requires exactly one original CAD solid")
    source = topology.complete
    geometry = topology._geometry_factory(source.solids[0], dim=3)
    mappings, excluded, inventories = {}, {}, {}
    for kind in ("faces", "edges", "vertices"):
        originals, selected = list(getattr(source, kind)), list(getattr(geometry, kind))
        identity = {shape: index for index, shape in enumerate(originals)}
        try:
            mapping = [identity[shape] for shape in selected]
        except KeyError as error:
            raise ValueError("The selected solid contains an entity outside the original CAD") from error
        if len(set(mapping)) != len(mapping):
            raise ValueError("The selected solid has ambiguous original CAD ownership")
        mappings[kind] = mapping
        excluded[kind] = sorted(set(range(len(originals))) - set(mapping))
        inventories[kind] = {"source": len(originals), "solid_domain": len(selected)}
    if (len(geometry.solids) != 1 or geometry.solids[0] != source.solids[0]
            or not math.isclose(float(geometry.solids[0].mass), float(source.solids[0].mass), rel_tol=1e-12)):
        raise ValueError("Selecting the solid changed the original CAD body")
    result = copy(topology)
    result.complete = result.geometry = geometry
    result.face_count, result.solid_count = len(geometry.faces), 1
    result.chosen = list(range(result.face_count))
    result.original_faces = {shape: i for i, shape in enumerate(geometry.faces)}
    result.original_edges = {shape: i for i, shape in enumerate(geometry.edges)}
    result.face_map = list(range(result.face_count))
    result.edge_map = list(range(len(geometry.edges)))
    result.cad_face_bodies = [["solid:0"] for _ in range(result.face_count)]
    result.cad_bodies = {"solid:0": {"kind": "solid", "index": 0, "face_ids": list(result.chosen)}}
    result.solid_domain_selection = {
        "policy": "original_single_solid", "source_solid_id": 0,
        "cad_geometry_modified": False, "inventory": inventories,
        "domain_to_source": mappings, "excluded_lower_dimensional_entities": excluded,
        "all_original_solid_faces_retained": True,
    }
    return result


def validate_seed_domain(topology, arrays):
    """Require the checkpoint's numeric CAD IDs to mean this same domain.

    Older seeds without a domain record are compatible only when selecting the
    solid removes no source entity and changes no source entity index.
    """
    current = topology.solid_domain_selection
    if "cad_domain_selection" in arrays:
        value = np.asarray(arrays["cad_domain_selection"])
        if value.shape != () or value.dtype.kind not in "US":
            raise ValueError("The Tet checkpoint has an invalid CAD domain mapping")
        try:
            saved = json.loads(value.item())
        except (TypeError, ValueError) as error:
            raise ValueError("The Tet checkpoint has an invalid CAD domain mapping") from error
        if saved != current:
            raise ValueError("The Tet checkpoint uses a different original CAD domain or entity mapping")
        return
    if (any(current["excluded_lower_dimensional_entities"].values()) or any(
            indices != list(range(current["inventory"][kind]["source"]))
            for kind, indices in current["domain_to_source"].items())):
        raise ValueError("An unrecorded legacy CAD mapping cannot be reinterpreted in a selected solid domain")
