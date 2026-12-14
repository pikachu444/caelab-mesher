"""Optional exact cyclic facet pairing for compact mixed-mesh connectivity."""
import ctypes as ct
from functools import lru_cache

import numpy as np

from ._loader import load_native


class _Block(ct.Structure):
    _fields_ = (("cells", ct.c_void_p), ("sides", ct.c_void_p), ("count", ct.c_size_t),
                ("columns", ct.c_size_t), ("side_count", ct.c_size_t), ("family", ct.c_int32))


@lru_cache(maxsize=1)
def _kernel():
    try:
        fn = load_native().caelab_facet_pairs
    except (OSError, AttributeError, RuntimeError):
        return None
    fn.argtypes = (ct.POINTER(_Block), ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_uint64))
    fn.restype = ct.c_int
    return fn


def pair_facets(cells, skin, families):
    """Return all incidence counts, or None to use the full NumPy implementation."""
    fn = _kernel()
    if fn is None or not cells.keys() <= {4, 5, 6}:
        return None
    if any(a.ndim != 2 or a.dtype != np.int32 or not a.flags.c_contiguous or not a.flags.aligned
           for a in (*cells.values(), skin[2], skin[3])):
        return None
    stats = {}
    for width, kind, x, y in ((3, 2, 6, 4), (4, 3, 5, 6)):
        blocks = []
        tables = []
        total = 0
        for family, rows in [*cells.items(), (1, skin[kind])]:
            sides = ([tuple(range(width))] if family == 1 else
                     [face for face in families[family][1] if len(face) == width])
            if not sides:
                continue
            if family == 1 and rows.shape[1] != width:
                return None
            table = np.asarray(sides, dtype=np.int32, order='C')
            tables.append(table)  # Keep the underlying allocations alive through the native call.
            blocks.append(_Block(rows.ctypes.data, table.ctypes.data, len(rows), rows.shape[1],
                                 len(sides), family))
            total += len(rows) * len(sides)
        transitions = ct.c_uint64()
        code = fn((_Block * len(blocks))(*blocks), len(blocks), width, ct.byref(transitions))
        if code == -1:
            return None
        if code:
            errors = {1: f"Unpaired {width}-node facet",
                      2: f"Nonconforming or missing {width}-node facet",
                      3: "Non-manifold or duplicate facet",
                      4: "Duplicate CAD surface facet without a volume owner",
                      5: "Inconsistent internal face orientation",
                      6: "CAD surface facet is not outward relative to its volume owner"}
            raise ValueError(errors.get(code, "Unexpected native facet pairing result"))
        stats[f"exterior_{width}"] = len(skin[kind])
        stats[f"interior_{width}"] = total // 2 - len(skin[kind])
        stats[f"{families[x][0]}_{families[y][0]}"] = int(transitions.value)
    return stats
