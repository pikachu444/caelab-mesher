"""Piecewise-linear CAD sizing through the Gmsh C mesh-size callback."""
from contextlib import contextmanager
import ctypes as ct
import math

import numpy as np

from ..reconstruction.native._loader import load_native


def wire_profiles(model, lengths, proposals, growth, vertices):
    """Discretize the sizing guides only. CAD curves themselves remain exact."""
    parts = []
    for tag, target in proposals.items():
        base = 2 ** (math.floor(math.log2(target) * 2) / 2)
        lo, hi = model.getParametrizationBounds(1, tag)
        steps = 1 if model.getType(1, tag) == "Line" else max(4, math.ceil(lengths[tag] / base))
        uv = np.linspace(lo[0], hi[0], steps + 1)
        xyz = model.getValue(1, tag, uv).reshape(-1, 3)
        parts.append(np.column_stack((xyz[:-1], xyz[1:], np.full(steps, base),
                                      np.full(steps, growth))))
    for base, tags in vertices.items():
        for tag in sorted(tags):
            x = model.getValue(0, tag, [])
            parts.append(np.array([[*x, *x, base, min(.75, growth)]]))
    return np.vstack(parts) if parts else np.empty((0, 8))


@contextmanager
def size_index(profiles):
    """Own one immutable C++ search tree, whose storage outlives all queries."""
    rows = np.ascontiguousarray(profiles, dtype=np.float64)
    if (rows.ndim != 2 or rows.shape[1] != 8 or len(rows) == 0
            or not np.isfinite(rows).all() or (rows[:, 6:] <= 0).any()):
        raise ValueError("Expected finite size guides with positive pitches and growth")
    library = load_native()
    build = library.caelab_size_field_create
    build.argtypes = [ct.c_void_p, ct.c_size_t]
    build.restype = ct.c_void_p
    destroy = library.caelab_size_field_destroy
    destroy.argtypes = [ct.c_void_p]
    destroy.restype = None
    query = library.caelab_size_field_query
    query.argtypes = [ct.c_int, ct.c_int, ct.c_double, ct.c_double, ct.c_double, ct.c_double, ct.c_void_p]
    query.restype = ct.c_double
    handle = ct.c_void_p(build(rows.ctypes.data, len(rows)))
    if not handle.value:
        raise MemoryError("Cannot allocate size field index")
    try:
        yield query, handle
    finally:
        destroy(handle)


@contextmanager
def indexed_sizing(gmsh, profiles):
    """Exclusive callback for a disposable worker. No Python call per sample."""
    if not len(profiles):
        yield
        return
    with size_index(profiles) as (query, handle):
        error = ct.c_int()
        try:
            # Same callback signature as gmsh.model.mesh.setSizeCallback,
            # including the trailing user-data pointer used by the C API.
            gmsh.lib.gmshModelMeshSetSizeCallback(query, handle, ct.byref(error))
            if error.value:
                raise ValueError(gmsh.logger.getLastError())
            yield
        finally:
            gmsh.model.mesh.removeSizeCallback()
