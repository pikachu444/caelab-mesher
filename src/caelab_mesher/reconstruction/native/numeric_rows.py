"""Optional C++20 conversion for bounded blocks of numeric records."""
import ctypes as ct
from functools import lru_cache

import numpy as np

from ._loader import load_native


@lru_cache(maxsize=2)
def _kernel(real):
    try:
        lib = load_native()
        fn = lib.caelab_real_rows if real else lib.caelab_int_rows
    except (OSError, AttributeError, RuntimeError):
        return None
    fn.restype = ct.c_size_t
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
    return fn


def format_rows(ids, fields, *, spaces):
    """Return ASCII or None if no suitable library or integer representation is available."""
    ids, fields = np.asarray(ids), np.asarray(fields)
    if (ids.ndim != 1 or fields.ndim != 2 or not 0 < len(ids) == len(fields) <= 65536
            or not 1 <= fields.shape[1] <= 32 or ids.dtype.kind not in "iu"
            or fields.dtype.kind not in "iuf"):
        raise ValueError("Invalid numeric row dimensions or types")
    for array in (ids, fields):
        if array.dtype.kind == "u" and int(array.max()) > 2**63 - 1:
            return None
    real = fields.dtype.kind == "f"
    fn = _kernel(real)
    if fn is None:
        return None
    ids = np.require(ids, dtype=np.int64, requirements=["C", "A"])
    values = np.require(fields, dtype=np.float64 if real else np.int64, requirements=["C", "A"])
    buffer = ct.create_string_buffer(len(ids) * (values.shape[1] + 1) * 22)
    count = fn(ids.ctypes.data, values.ctypes.data, len(ids), values.shape[1], buffer, len(buffer), spaces)
    if not 0 < count <= len(buffer):
        raise ValueError("Cannot encode numeric rows")
    return buffer[:count].decode("ascii")
