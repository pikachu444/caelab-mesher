"""Read a complete ASCII Gmsh MSH 4.1 file without the Gmsh SDK.

Written from the "MSH file format" chapter of the Gmsh reference manual
(version 4.1): ``$MeshFormat``, ``$PhysicalNames``, ``$Entities``,
``$Nodes`` and ``$Elements`` are parsed; other sections (``$Comments``,
``$Periodic``, ``$NodeData``...) are skipped. Every element block and node
is retained, so callers can reject unsupported families explicitly.

Run ``python -m caelab_mesher.adapters.msh_worker FILE.msh`` to print
``{"ok": true, "mesh": {...}}`` (or ``{"ok": false, "error": ...}``) as JSON.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

# Element type -> (name, dimension, order, node count), from the Gmsh manual.
ELEMENT_TYPES = {
    1: ("Line 2", 1, 1, 2), 2: ("Triangle 3", 2, 1, 3), 3: ("Quadrilateral 4", 2, 1, 4),
    4: ("Tetrahedron 4", 3, 1, 4), 5: ("Hexahedron 8", 3, 1, 8), 6: ("Prism 6", 3, 1, 6),
    7: ("Pyramid 5", 3, 1, 5), 8: ("Line 3", 1, 2, 3), 9: ("Triangle 6", 2, 2, 6),
    10: ("Quadrilateral 9", 2, 2, 9), 11: ("Tetrahedron 10", 3, 2, 10),
    12: ("Hexahedron 27", 3, 2, 27), 13: ("Prism 18", 3, 2, 18), 14: ("Pyramid 14", 3, 2, 14),
    15: ("Point", 0, 1, 1), 16: ("Quadrilateral 8", 2, 2, 8), 17: ("Hexahedron 20", 3, 2, 20),
    18: ("Prism 15", 3, 2, 15), 19: ("Pyramid 13", 3, 2, 13),
}


class MshFormatError(ValueError):
    """The file is not a complete, consistent ASCII MSH 4.1 mesh."""


def _int(token, *, minimum=None):
    try:
        value = int(token)
    except ValueError as exc:
        raise MshFormatError(f"Expected an integer, found {token!r}") from exc
    if minimum is not None and value < minimum:
        raise MshFormatError(f"Integer {value} is below {minimum}")
    return value


def _real(token):
    try:
        value = float(token)
    except ValueError as exc:
        raise MshFormatError(f"Expected a real number, found {token!r}") from exc
    if not math.isfinite(value):
        raise MshFormatError("Non-finite coordinate")
    return value


class _Section:
    """Whitespace-separated tokens of one ``$Name ... $EndName`` section."""

    def __init__(self, name, lines):
        self.name = name
        self._tokens = [t for line in lines for t in line.split()]
        self._at = 0

    def take(self, count=None):
        if count is None:
            if self._at >= len(self._tokens):
                raise MshFormatError(f"Truncated ${self.name} section")
            self._at += 1
            return self._tokens[self._at - 1]
        if self._at + count > len(self._tokens):
            raise MshFormatError(f"Truncated ${self.name} section")
        values = self._tokens[self._at:self._at + count]
        self._at += count
        return values

    def finish(self):
        if self._at != len(self._tokens):
            raise MshFormatError(f"Unexpected trailing data in ${self.name}")


def _sections(path):
    sections, name, lines = [], None, []
    with Path(path).open("r", encoding="utf-8", errors="strict", newline=None) as stream:
        for raw in stream:
            line = raw.rstrip("\r\n")
            stripped = line.strip()
            if name is None:
                if not stripped:
                    continue
                if not stripped.startswith("$") or stripped.startswith("$End"):
                    raise MshFormatError(f"Unexpected text outside a section: {stripped[:40]!r}")
                name, lines = stripped[1:], []
            elif stripped == "$End" + name:
                sections.append((name, lines))
                name = None
            else:
                lines.append(line)
    if name is not None:
        raise MshFormatError(f"Unterminated ${name} section")
    return sections


def _mesh_format(section):
    version, file_type, data_size = section.take(3)
    section.finish()
    if version not in ("2.2", "4.1"):
        raise MshFormatError(f"Only MSH 2.2 and 4.1 are supported, found {version}")
    if file_type != "0":
        raise MshFormatError(f"Only ASCII MSH {version} is supported")
    if data_size != "8":
        raise MshFormatError("MSH data size must be 8")
    return version


def _physical_names(lines):
    groups = []
    count = _int(lines[0].strip(), minimum=0) if lines else 0
    if len(lines) != count + 1:
        raise MshFormatError("Physical name count differs from its records")
    for line in lines[1:]:
        head, _, rest = line.strip().partition(" ")
        tag, _, name = rest.strip().partition(" ")
        name = name.strip()
        if len(name) < 2 or name[0] != '"' or name[-1] != '"':
            raise MshFormatError("Physical names must be quoted")
        groups.append({"dimension": _int(head, minimum=0), "tag": _int(tag), "name": name[1:-1]})
    if len({(g["dimension"], g["tag"]) for g in groups}) != len(groups):
        raise MshFormatError("Repeated physical group")
    return groups


def _entities(section):
    counts = [_int(t, minimum=0) for t in section.take(4)]
    entities = []
    for dimension, count in enumerate(counts):
        for _ in range(count):
            tag = _int(section.take())
            box = [_real(t) for t in section.take(3 if dimension == 0 else 6)]
            physical = [_int(t) for t in section.take(_int(section.take(), minimum=0))]
            boundary = []
            if dimension:
                boundary = [_int(t) for t in section.take(_int(section.take(), minimum=0))]
            entities.append({"dimension": dimension, "tag": tag, "bounding_box": box,
                             "physical_tags": physical, "boundary_tags": boundary})
    section.finish()
    if len({(e["dimension"], e["tag"]) for e in entities}) != len(entities):
        raise MshFormatError("Repeated model entity")
    return entities


def _nodes(section):
    blocks, total, low, high = (_int(t, minimum=0) for t in section.take(4))
    ids, coordinates, owners = [], [], {}
    for _ in range(blocks):
        dimension, tag, parametric, count = (_int(t) for t in section.take(4))
        if parametric not in (0, 1) or count < 0 or not 0 <= dimension <= 3:
            raise MshFormatError("Invalid node block header")
        block_ids = [_int(t, minimum=1) for t in section.take(count)]
        width = 3 + (dimension if parametric else 0)
        for identifier in block_ids:
            values = section.take(width)
            coordinates.append([_real(v) for v in values[:3]])
            ids.append(identifier)
            owners[str(identifier)] = [dimension, tag]
    section.finish()
    if len(ids) != total or len(owners) != total:
        raise MshFormatError("Node count differs from its header or repeats a node ID")
    if ids and (min(ids) != low or max(ids) != high):
        raise MshFormatError("Node ID range differs from its header")
    return {"ids": ids, "coordinates": coordinates}, owners


def _elements(section, physical_by_entity):
    blocks, total, low, high = (_int(t, minimum=0) for t in section.take(4))
    result, seen = [], set()
    for _ in range(blocks):
        dimension, tag, element_type, count = (_int(t) for t in section.take(4))
        if element_type not in ELEMENT_TYPES:
            raise MshFormatError(f"Unsupported element type {element_type}")
        name, expected_dimension, order, width = ELEMENT_TYPES[element_type]
        if dimension != expected_dimension or count < 0:
            raise MshFormatError("Element block dimension differs from its element type")
        ids, connectivity = [], []
        for _ in range(count):
            values = [_int(t, minimum=1) for t in section.take(width + 1)]
            if values[0] in seen:
                raise MshFormatError(f"Repeated element ID {values[0]}")
            seen.add(values[0])
            ids.append(values[0])
            connectivity.append(values[1:])
        result.append({"dimension": dimension, "entity_tag": tag, "element_type": element_type,
                       "element_name": name, "order": order,
                       "physical_tags": list(physical_by_entity.get((dimension, tag), [])),
                       "ids": ids, "connectivity": connectivity})
    section.finish()
    if len(seen) != total or (seen and (min(seen) != low or max(seen) != high)):
        raise MshFormatError("Element count or ID range differs from its header")
    return result




def _nodes_v2(section):
    total = _int(section.take(), minimum=0)
    ids, coordinates, owners = [], [], {}
    for _ in range(total):
        identifier = _int(section.take(), minimum=1)
        coords = [_real(v) for v in section.take(3)]
        if str(identifier) in owners:
            raise MshFormatError(f"Repeated node ID {identifier}")
        ids.append(identifier)
        coordinates.append(coords)
        owners[str(identifier)] = [0, 0]
    section.finish()
    return {"ids": ids, "coordinates": coordinates}, owners


def _elements_v2(section):
    total = _int(section.take(), minimum=0)
    grouped, seen = {}, set()
    for _ in range(total):
        identifier = _int(section.take(), minimum=1)
        if identifier in seen:
            raise MshFormatError(f"Repeated element ID {identifier}")
        seen.add(identifier)
        element_type = _int(section.take(), minimum=1)
        if element_type not in ELEMENT_TYPES:
            raise MshFormatError(f"Unsupported element type {element_type}")
        name, dimension, order, width = ELEMENT_TYPES[element_type]
        num_tags = _int(section.take(), minimum=0)
        tags = [_int(t) for t in section.take(num_tags)]
        physical_tag = [tags[0]] if num_tags >= 1 and tags[0] > 0 else []
        entity_tag = tags[1] if num_tags >= 2 else (tags[0] if num_tags == 1 else 0)
        nodes = [_int(t, minimum=1) for t in section.take(width)]
        key = (dimension, entity_tag, element_type, tuple(physical_tag))
        if key not in grouped:
            grouped[key] = {
                "dimension": dimension,
                "entity_tag": entity_tag,
                "element_type": element_type,
                "element_name": name,
                "order": order,
                "physical_tags": physical_tag,
                "ids": [],
                "connectivity": [],
            }
        grouped[key]["ids"].append(identifier)
        grouped[key]["connectivity"].append(nodes)
    section.finish()
    return list(grouped.values())


def read_msh(path):
    """Return the complete ASCII MSH 2.2/4.1 content as plain Python values.

    The result has ``format_version``, ``physical_groups``, ``entities``,
    ``nodes`` (``ids``/``coordinates``), ``node_entities`` (node ID string ->
    ``[dimension, tag]``) and ``blocks`` (one record per element block).
    """
    sections = _sections(path)
    names = [name for name, _ in sections]
    for required in ("MeshFormat", "Nodes", "Elements"):
        if names.count(required) != 1:
            raise MshFormatError(f"Expected exactly one ${required} section")
    if names[0] != "MeshFormat":
        raise MshFormatError("$MeshFormat must be the first section")
    data = {"physical_groups": [], "entities": []}
    by_name = {name: lines for name, lines in sections}
    data["format_version"] = _mesh_format(_Section("MeshFormat", by_name["MeshFormat"]))
    if "PhysicalNames" in by_name:
        data["physical_groups"] = _physical_names(by_name["PhysicalNames"])
    if data["format_version"] == "2.2":
        if "Entities" in by_name:
            raise MshFormatError("$Entities is only supported in MSH 4.1")
        data["nodes"], data["node_entities"] = _nodes_v2(_Section("Nodes", by_name["Nodes"]))
        data["blocks"] = _elements_v2(_Section("Elements", by_name["Elements"]))
    else:
        if "Entities" in by_name:
            data["entities"] = _entities(_Section("Entities", by_name["Entities"]))
        physical = {(e["dimension"], e["tag"]): e["physical_tags"] for e in data["entities"]}
        data["nodes"], data["node_entities"] = _nodes(_Section("Nodes", by_name["Nodes"]))
        data["blocks"] = _elements(_Section("Elements", by_name["Elements"]), physical)
    known = set(map(int, data["node_entities"]))
    for block in data["blocks"]:
        for row in block["connectivity"]:
            if not known.issuperset(row):
                raise MshFormatError("An element references an undefined node")
    return data


def inspect_msh(path):
    """Worker result: ``{"ok": True, "mesh": ...}`` or a structured error."""
    try:
        return {"ok": True, "mesh": read_msh(path)}
    except (OSError, UnicodeError, ValueError) as exc:
        return {"ok": False, "error": f"Cannot read the MSH file: {exc}"}


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    result = inspect_msh(args.path)
    json.dump(result, sys.stdout, allow_nan=False)
    sys.stdout.write("\n")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
