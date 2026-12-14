"""Optional native evaluation of oriented corner Jacobians for linear cells."""
import ctypes as ct
from functools import lru_cache

import numpy as np

from ._loader import load_native


@lru_cache(maxsize=1)
def _kernel():
    try:
        fn = load_native().caelab_corner_scores
    except (OSError, AttributeError, RuntimeError):
        return None
    fn.restype = ct.c_int
    fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p]
    return fn


def corner_scores(points, corners):
    """Return None to preserve the Python implementation's error handling."""
    if (points.ndim != 3 or points.shape[2] != 3 or not 4 <= points.shape[1] <= 32
            or points.dtype != np.float64 or not points.flags.c_contiguous or not points.flags.aligned):
        return None
    fn = _kernel()
    if fn is None:
        return None
    indices = np.require(corners, dtype=np.int32, requirements=["C", "A"])
    if indices.ndim != 2 or indices.shape[1] != 4:
        return None
    output = np.empty(len(points))
    if not fn(points.ctypes.data, len(points), points.shape[1], indices.ctypes.data,
              len(indices), output.ctypes.data):
        return None
    return output
