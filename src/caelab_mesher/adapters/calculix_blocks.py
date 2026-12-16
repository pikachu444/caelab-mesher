"""Free-format CalculiX ``*NODE`` and ``*ELEMENT`` data lines.

Written from the CalculiX CrunchiX user's manual (input deck format):

* data lines are comma separated and at most 132 characters long;
* each numeric field is read from at most 20 characters, so every coordinate
  is written with the largest number of significant digits that fits in 20
  characters (the exact shortest round-trip text whenever it fits);
* an element line holds the element number followed by its node numbers, at
  most 16 entries per line, continuing on following lines when required.

Gmsh and CalculiX share the corner node order of the linear tetrahedron,
hexahedron and wedge. Pass gmsh_type to permute quadratic midsides.
"""
from __future__ import annotations

import math

import numpy as np

FIELD_WIDTH = 20
LINE_WIDTH = 132
ENTRIES_PER_LINE = 16

# (Gmsh element type, dimension, order, node count) -> CalculiX element type.
_CCX = {
    (4, 3, 1, 4): "C3D4",
    (5, 3, 1, 8): "C3D8",
    (6, 3, 1, 6): "C3D6",
    # INP interchange only. Stock CrunchiX 2.24 does not accept this label.
    (7, 3, 1, 5): "C3D5",
    (11, 3, 2, 10): "C3D10",
    (17, 3, 2, 20): "C3D20",
    (18, 3, 2, 15): "C3D15",
}

CCX_TYPES = {kind: name for (kind, _, _, _), name in _CCX.items()}
C3D5_WARNING = "C3D5 requires a pyramid-capable INP reader. Stock CalculiX 2.24 does not support it."

# Each tuple lists zero-based Gmsh slots in CalculiX order. References:
# Gmsh manual 10.2 and CCX shape10tet, shape20h, shape15w. Coordinates
# below are in CCX order, corresponding one-for-one to the slots listed.
# 10: (0,0,0) (1,0,0) (0,1,0) (0,0,1) (.5,0,0) (.5,.5,0) (0,.5,0)
#     (0,0,.5) (.5,0,.5) (0,.5,.5)
# 20: (-1,-1,-1) (1,-1,-1) (1,1,-1) (-1,1,-1)
#     (-1,-1, 1) (1,-1, 1) (1,1, 1) (-1,1, 1)
#     (0,-1,-1) (1,0,-1) (0,1,-1) (-1,0,-1)
#     (0,-1, 1) (1,0, 1) (0,1, 1) (-1,0, 1)
#     (-1,-1,0) (1,-1,0) (1,1,0) (-1,1,0)
# 15: (0,0,-1) (1,0,-1) (0,1,-1) (0,0,1) (1,0,1) (0,1,1)
#     (.5,0,-1) (.5,.5,-1) (0,.5,-1) (.5,0,1) (.5,.5,1) (0,.5,1)
#     (0,0,0) (1,0,0) (0,1,0)
CCX_ORDER = {
    4: tuple(range(4)), 5: tuple(range(8)), 6: tuple(range(6)),
    7: tuple(range(5)),  # cyclic base, then apex
    11: (*range(8), 9, 8),
    17: (*range(8), 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15),
    18: (*range(6), 6, 9, 7, 12, 14, 13, 8, 10, 11),
}


def format_real(value: float) -> str:
    """Return the most precise decimal text of ``value`` within 20 characters."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("CalculiX coordinates must be finite")
    text = repr(value)
    if len(text) <= FIELD_WIDTH:
        return text
    for digits in range(16, 0, -1):
        text = f"{value:.{digits}g}"
        if len(text) <= FIELD_WIDTH:
            return text
    raise ValueError(f"Cannot represent {value!r} in a {FIELD_WIDTH}-character field")


def _integers(values, label):
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise ValueError(f"{label} must be integers")
    if array.size and (int(array.min()) < 1 or int(array.max()) > 2**31 - 1):
        raise ValueError(f"{label} must be positive 32-bit CalculiX integers")
    return array.astype(np.int64, copy=False)


def _native_rows(ids, fields, spaces):
    try:
        from ..reconstruction.native.numeric_rows import format_rows
    except ImportError:  # pragma: no cover - the wrapper is part of the package
        return None
    if not 0 < len(ids) <= 65536:
        return None
    try:
        return format_rows(ids, fields, spaces=spaces)
    except ValueError:
        return None


def ccx_node_block(ids, coordinates, *, spaces=False):
    """Return ``(text, parsed)`` for ``id, x, y, z`` node lines.

    ``parsed`` holds the float64 values a reader obtains from the written
    tokens, so callers can audit the exact rounded geometry.
    """
    ids = _integers(ids, "Node IDs")
    xyz = np.asarray(coordinates, dtype=np.float64)
    if ids.ndim != 1 or xyz.shape != (len(ids), 3):
        raise ValueError("Expected one 3D coordinate row per node ID")
    if not np.isfinite(xyz).all():
        raise ValueError("CalculiX coordinates must be finite")
    separator = ", " if spaces else ","
    text = _native_rows(ids, xyz, spaces)
    if text is None:
        text = "".join(
            separator.join((str(int(i)), *(format_real(v) for v in row))) + "\n"
            for i, row in zip(ids, xyz))
    parsed = np.empty_like(xyz)
    lines = text.splitlines()
    if len(lines) != len(ids):
        raise ValueError("Node block line count differs from the node count")
    for k, line in enumerate(lines):
        fields = [field.strip() for field in line.split(",")]
        if (len(fields) != 4 or int(fields[0]) != int(ids[k]) or len(line) > LINE_WIDTH
                or any(len(field) > FIELD_WIDTH for field in fields)):
            raise ValueError("A node line exceeds the CalculiX field or line width")
        parsed[k] = [float(field) for field in fields[1:]]
    return text, parsed


def ccx_element_block(ids, connectivity, *, spaces=False, gmsh_type=None, allow_pyramids=False):
    """Return data lines. Without a Gmsh type the caller supplies solver order."""
    ids = _integers(ids, "Element IDs")
    nodes = _integers(connectivity, "Element node IDs")
    if ids.ndim != 1 or nodes.ndim != 2 or len(nodes) != len(ids) or nodes.shape[1] < 1:
        raise ValueError("Expected one connectivity row per element ID")
    if gmsh_type is not None:
        if gmsh_type == 7 and allow_pyramids is not True:
            raise ValueError("C3D5 export requires allow_pyramids=True")
        order = CCX_ORDER.get(gmsh_type)
        if order is None or len(order) != nodes.shape[1]:
            raise ValueError("Incompatible CalculiX element type and width")
        nodes = np.ascontiguousarray(nodes[:, order])
    separator = ", " if spaces else ","
    if nodes.shape[1] + 1 <= ENTRIES_PER_LINE:
        text = _native_rows(ids, nodes, spaces)
        if text is not None and all(len(line) <= LINE_WIDTH for line in text.splitlines()):
            return text
    out = []
    for identifier, row in zip(ids, nodes):
        entries = [str(int(identifier)), *map(str, row.tolist())]
        start = 0
        while start < len(entries):
            end = min(start + ENTRIES_PER_LINE, len(entries))
            while True:
                line = separator.join(entries[start:end]) + ("," if end < len(entries) else "")
                if len(line) <= LINE_WIDTH:
                    break
                end -= 1
            out.append(line + "\n")
            start = end
    return "".join(out)


__all__ = ["CCX_ORDER", "FIELD_WIDTH", "ccx_element_block", "ccx_node_block", "format_real"]
