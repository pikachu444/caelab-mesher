"""Solver-neutral revolved Hex8 candidates, independent of the Qt consumer."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class RevolvedSweepCandidate:
    """Verified multi-block Hex8 sweep candidate generated via axisymmetric partition."""

    native: object
    quality: dict
    partition: dict
    cad_volume: float
    mesh_volume: float
    metadata_path: Path
    mesh_path: Path
    backend_version: str
    boundary_cells: tuple = ()
    boundary_parts: tuple = ()

    @property
    def mesh_uuid(self) -> str:
        return self.native.mesh_uuid

    @property
    def geometry_resource_uuid(self) -> str | None:
        return self.native.geometry_resource_uuid

    @property
    def dimension(self) -> int:
        return self.native.dimension

    @property
    def length_unit(self) -> str:
        return self.native.length_unit

    @property
    def nodes(self):
        return self.native.nodes

    @property
    def cells(self):
        return (*self.boundary_cells, *self.native.elements)

    @property
    def parts(self):
        return (*self.boundary_parts, *self.native.parts)

    @property
    def assets(self):
        return self.native.assets

    def to_native_mesh(self, *, length_unit=None):
        from ..errors import PrepError
        from .mesh_candidates import _sha

        if length_unit is not None and length_unit != self.native.length_unit:
            raise PrepError("unit_mismatch", "The candidate's coordinate unit cannot be changed by relabeling.")
        if any(not Path(asset.path).is_file() or _sha(Path(asset.path)) != asset.sha256 for asset in self.native.assets):
            raise PrepError("candidate_changed", "A reviewed revolved sweep mesh asset changed.")
        return self.native


def build_revolved_sweep_candidate(raw: dict, *, metadata_path=None) -> RevolvedSweepCandidate:
    """Construct a verified RevolvedSweepCandidate from a GmshBackend worker result."""
    from .mesh_candidates import (
        AssetDigest, CellInventory, MeshCell, MeshNode, MeshPart, NativeMesh, _sha, _candidate_asset_paths,
    )

    nodes = tuple(
        MeshNode(int(nid), tuple(float(v) for v in xyz))
        for nid, xyz in sorted(zip(raw["mesh"]["nodes"]["ids"], raw["mesh"]["nodes"]["coordinates"]))
    )
    volume_parts = []
    surface_parts = []
    for idx, vol in enumerate(sorted(raw["volumes"], key=lambda item: item["backend_tag"]), 1):
        volume_parts.append(
            MeshPart(
                vol["uuid"],
                3,
                int(vol["backend_tag"]),
                f"Revolved sector {idx}",
                tuple(int(i) for i in vol["element_ids"]),
                tuple(vol.get("surface_uuids", ())),
            )
        )
    for idx, surf in enumerate(sorted(raw["surfaces"], key=lambda item: item["backend_tag"]), 1):
        surface_parts.append(
            MeshPart(
                surf["uuid"],
                2,
                int(surf["backend_tag"]),
                f"Boundary surface {idx}",
                tuple(int(i) for i in surf["facet_ids"]),
            )
        )
    elements_3d = []
    cells_2d = []
    inventory_counts = Counter()
    for block in raw["mesh"]["element_blocks"]:
        dim = int(block["dimension"])
        typ = int(block["element_type"])
        name = str(block["element_name"])
        order = int(block["order"])
        owner = str(block["entity_uuid"])
        inventory_counts[(dim, typ, name, order)] += len(block["ids"])
        target = elements_3d if dim == 3 else cells_2d
        for eid, conn in zip(block["ids"], block["connectivity"]):
            target.append(MeshCell(int(eid), dim, typ, name, order, tuple(int(n) for n in conn), owner))
    elements_3d.sort(key=lambda c: c.id)
    cells_2d.sort(key=lambda c: c.id)
    inventory = tuple(
        CellInventory(dim, typ, name, order, count, "physical" if dim == 3 else "boundary", True)
        for (dim, typ, name, order), count in sorted(inventory_counts.items())
    )
    metadata = Path(metadata_path if metadata_path is not None else raw["assets"]["metadata"]).resolve()
    recovered = _candidate_asset_paths(raw, metadata, asset_root=metadata.parent if metadata_path is not None else None)
    asset_paths = {role: recovered[role] for role in ("source", "xao", "msh", "metadata")}
    assets = tuple(AssetDigest(kind, str(path), _sha(path)) for kind, path in asset_paths.items())
    used_nodes = {nid for cell in elements_3d for nid in cell.node_ids}
    unused = tuple(node.id for node in nodes if node.id not in used_nodes)
    native = NativeMesh(
        nodes=nodes,
        elements=tuple(elements_3d),
        parts=tuple(volume_parts),
        length_unit=str(raw["length_unit"]),
        geometry_resource_uuid=str(raw["geometry_resource_uuid"]),
        mesh_uuid=str(raw["mesh_uuid"]),
        dimension=3,
        inventory=inventory,
        omitted_boundary_cells=len(cells_2d),
        unused_node_ids=unused,
        assets=assets,
        source_kind="revolved_hex_sweep",
    )
    partition = dict(raw.get("recipe", {}).get("advanced", {}).get("applied", {}).get("partition", {}))
    quality = dict(raw.get("quality", {}))
    cad_vol = float(partition.get("original_volume") or sum(v["volume"] for v in raw["volumes"]))
    mesh_vol = float(
        sum(metrics.get("measure", 0.0) for key, metrics in quality.get("by_type", {}).items() if key in ("hex8", "hex20"))
        or sum(v.get("mesh_volume", 0.0) for v in quality.get("by_volume", {}).values())
    )
    return RevolvedSweepCandidate(
        native=native,
        quality=quality,
        partition=partition,
        cad_volume=cad_vol,
        mesh_volume=mesh_vol,
        metadata_path=asset_paths["metadata"],
        mesh_path=asset_paths["msh"],
        backend_version=str(raw["backend"]["version"]),
        boundary_cells=tuple(cells_2d),
        boundary_parts=tuple(surface_parts),
    )
