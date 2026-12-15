"""Lossless packages for the neutral ASCII reader's model of MSH 4.1.

MSH 2.2 stores only the first physical tag and the elementary tag. The
companion restores CAD ownership, signed boundaries, all group memberships
and block partitions. Coordinates and connectivity always come from MSH.
"""
import json
from math import isfinite
from pathlib import Path

from ..assets import sha256_file
from .msh_worker import ELEMENT_TYPES, MshFormatError, read_msh

SCHEMA = "caelab-msh22-sidecar-v1"


def _tags(values):
    return isinstance(values, list) and all(type(v) is int for v in values)


def _entity_groups(records):
    entities = {}
    for record in records:
        dim, tag = record["dimension"], record["tag"]
        box = record["bounding_box"]
        if (type(dim) is not int or dim not in range(4) or type(tag) is not int
                or not isinstance(box, list) or len(box) != (6 if dim else 3)
                or not all(type(x) in (float, int) and isfinite(x) for x in box)
                or not _tags(record["physical_tags"]) or not _tags(record["boundary_tags"])
                or (dim, tag) in entities):
            raise MshFormatError("Invalid sidecar entity")
        entities[dim, tag] = record["physical_tags"]
    return entities


def write_msh22(path, mesh):
    """Write ASCII MSH and return the sibling .msh22.meta.json path."""
    path = Path(path)
    groups, blocks, nodes = mesh["physical_groups"], mesh["blocks"], mesh["nodes"]
    metadata = {k: mesh[k] for k in ("node_entities", "entities", "physical_groups")}
    metadata.update(schema=SCHEMA, blocks=[])
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n")
        print(len(groups), file=stream)
        for group in groups:
            name = group["name"]
            if "\n" in name or "\r" in name:
                raise MshFormatError("Multiline physical name")
            print(group["dimension"], group["tag"], f'"{name}"', file=stream)
        stream.write("$EndPhysicalNames\n$Nodes\n")
        print(len(nodes["ids"]), file=stream)
        for tag, xyz in zip(nodes["ids"], nodes["coordinates"], strict=True):
            if len(xyz) != 3:
                raise MshFormatError("Expected three coordinates")
            print(tag, *map(float, xyz), file=stream)
        stream.write("$EndNodes\n$Elements\n")
        print(sum(len(b["ids"]) for b in blocks), file=stream)
        for b in blocks:
            kind = b["element_type"]
            _, dim, order, width = ELEMENT_TYPES[kind]
            if (dim, order) != (b["dimension"], b["order"]):
                raise MshFormatError("Element dimension or order disagrees with type")
            metadata["blocks"].append({k: b[k] for k in (
                "dimension", "entity_tag", "element_type", "physical_tags", "ids")})
            physical = (b["physical_tags"] or [0])[0]
            for tag, row in zip(b["ids"], b["connectivity"], strict=True):
                if len(row) != width:
                    raise MshFormatError("Incorrect element width")
                print(tag, kind, 2, physical, b["entity_tag"], *row, file=stream)
        stream.write("$EndElements\n")
    metadata["msh_sha256"] = sha256_file(path)
    sidecar = path.with_suffix(".msh22.meta.json")
    sidecar.write_bytes(json.dumps(metadata, allow_nan=False, sort_keys=True, separators=(",", ":")).encode())
    return sidecar


def read_msh_package(path):
    """Read 4.1 directly or require a matching 2.2 companion. Retain the wire version."""
    path = Path(path)
    data = read_msh(path)
    if data["format_version"] == "4.1":
        return data
    try:
        meta = json.loads(path.with_suffix(".msh22.meta.json").read_bytes())
        if (meta["schema"] != SCHEMA or meta["msh_sha256"] != sha256_file(path)
                or meta["physical_groups"] != data["physical_groups"]
                or set(meta["node_entities"]) != set(data["node_entities"])):
            raise MshFormatError("Mismatched MSH 2.2 companion")
        entities = _entity_groups(meta["entities"])
        for owner in meta["node_entities"].values():
            if (not _tags(owner) or len(owner) != 2
                    or owner[0] not in range(4) or (entities and tuple(owner) not in entities)):
                raise MshFormatError("Invalid node classification")
        # The raw reader coalesces equal triples. Split them by element ID,
        # requiring a bijection even for repeated or empty source blocks.
        rows = {tag: (b, row) for b in data["blocks"]
                for tag, row in zip(b["ids"], b["connectivity"], strict=True)}
        blocks = []
        for source in meta["blocks"]:
            kind, tag, physical = (source[k] for k in ("element_type", "entity_tag", "physical_tags"))
            name, dim, order, _ = ELEMENT_TYPES[kind]
            if (type(kind) is not int or type(tag) is not int or type(source["dimension"]) is not int
                    or dim != source["dimension"] or not _tags(physical) or not _tags(source["ids"])
                    or (entities and entities[dim, tag] != physical)):
                raise MshFormatError("Invalid block classification")
            connectivity = []
            for identifier in source["ids"]:
                b, row = rows.pop(identifier)
                if (b["entity_tag"] != tag or b["element_type"] != kind
                        or b["physical_tags"] != physical[:1]):
                    raise MshFormatError("Changed MSH element labels")
                connectivity.append(row)
            blocks.append({"element_type": kind, "entity_tag": tag, "dimension": dim, "ids": source["ids"],
                           "physical_tags": physical, "element_name": name, "order": order,
                           "connectivity": connectivity})
        if rows:
            raise MshFormatError("Unaccounted MSH elements")
    except (OSError, KeyError, IndexError, TypeError, AttributeError, OverflowError, json.JSONDecodeError) as exc:
        raise MshFormatError("Missing or invalid MSH 2.2 companion") from exc
    return {**data, "blocks": blocks, "node_entities": meta["node_entities"], "entities": meta["entities"]}
