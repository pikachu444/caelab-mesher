"""Assemble signed Tet4 deficit gradients without materializing all edge tensors."""
import ctypes as ct
from functools import lru_cache

import numpy as np

from ._loader import load_native


@lru_cache(maxsize=1)
def _kernel():
    fn = load_native().caelab_tet_penalty
    fn.restype = ct.c_double
    fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                   ct.c_double, ct.c_double, ct.c_void_p]
    return fn


def assembled_penalty(points, cells, sj, sicn):
    """Return a loss and one 3D derivative per node. Invalid trials cost infinity."""
    xyz = np.ascontiguousarray(points, dtype=np.float64)
    conn = np.asarray(cells)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or conn.ndim != 2 or conn.shape[1] != 4
            or conn.dtype.kind not in "iu" or len(xyz) > np.iinfo(np.int32).max
            or (conn.size and (conn.min() < 0 or conn.max() >= len(xyz)))
            or not np.isfinite([sj, sicn]).all() or min(sj, sicn) <= 0):
        raise ValueError("Expected 3D points, compact Tet4 indices and positive targets")
    conn = np.ascontiguousarray(conn, dtype=np.int32)
    grad = np.empty_like(xyz)
    loss = _kernel()(xyz.ctypes.data, len(xyz), conn.ctypes.data, len(conn), sj, sicn, grad.ctypes.data)
    if not np.isfinite(loss) or not np.isfinite(grad).all():
        grad.fill(0.)
        return np.inf, grad
    return loss, grad
