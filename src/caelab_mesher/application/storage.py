"""Memory and disk preflight checks for large mesh arrays and archives.

Uses only documented operating-system interfaces: ``/proc/meminfo``
(``MemAvailable``) and the cgroup v2/v1 memory limit files on Linux,
``GlobalMemoryStatusEx`` on Windows, ``sysconf`` elsewhere, the process
address-space ``RLIMIT_AS`` where available, and ``shutil.disk_usage``.
"""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import zipfile

from ..errors import PrepError

#: Safety margin kept free for the interpreter and the operating system.
RESERVE_BYTES = 256 << 20
#: Largest accepted ratio between uncompressed and compressed member sizes.
MAX_COMPRESSION_RATIO = 1000


class ResourceCapacityError(PrepError, ValueError):
    """Raised before an operation that would exhaust memory or disk."""


def _linux_available():
    try:
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _cgroup_remaining():
    """Remaining bytes under a cgroup v2 or v1 memory limit, if any."""
    candidates = (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                  ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                   "/sys/fs/cgroup/memory/memory.usage_in_bytes"))
    for limit_path, usage_path in candidates:
        try:
            limit = Path(limit_path).read_text(encoding="ascii").strip()
            usage = int(Path(usage_path).read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            continue
        if limit == "max" or not limit.isdigit() or int(limit) >= 1 << 60:
            return None
        return max(0, int(limit) - usage)
    return None


def _windows_available():
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return min(int(status.ullAvailPhys), int(status.ullAvailVirtual))


def _rlimit_remaining():
    try:
        import resource
    except ImportError:
        return None
    try:
        soft, _ = resource.getrlimit(resource.RLIMIT_AS)
    except (OSError, ValueError, AttributeError):
        return None
    if soft in (resource.RLIM_INFINITY, -1) or soft <= 0:
        return None
    used = None
    try:
        with open("/proc/self/statm", encoding="ascii") as stream:
            used = int(stream.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    return max(0, soft - (used or 0))


def available_memory():
    """Best available estimate, in bytes, of memory this process can still use."""
    values = []
    if sys.platform == "win32":
        values.append(_windows_available())
    elif sys.platform.startswith("linux"):
        values += [_linux_available(), _cgroup_remaining()]
    if not any(v is not None for v in values):
        try:
            values.append(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError, AttributeError):
            pass
    values.append(_rlimit_remaining())
    known = [int(v) for v in values if v is not None]
    if not known:
        raise ResourceCapacityError("memory_unknown", "Cannot determine the available memory.")
    return min(known)


def _bytes(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer number of bytes")
    return value


def require_memory(required_bytes, *, label="Working document", available_bytes=None):
    """Raise ``ResourceCapacityError`` unless ``required_bytes`` can be allocated."""
    required = _bytes(int(required_bytes) if not isinstance(required_bytes, bool) else required_bytes,
                      "Required memory")
    available = available_memory() if available_bytes is None else _bytes(available_bytes, "Available memory")
    usable = max(0, available - RESERVE_BYTES)
    if required > usable:
        raise ResourceCapacityError(
            "insufficient_memory",
            f"{label} needs about {required / 2**20:.0f} MiB, but only {usable / 2**20:.0f} MiB is available.",
            {"label": label, "required_bytes": required, "available_bytes": available})
    return {"required_bytes": required, "available_bytes": available}


def preflight_archive(archive, *, label="Project archive", memory_members=None):
    """Check ZIP member names and sizes before any member is decompressed.

    Every member must have a relative POSIX name without ``..`` components and
    a bounded compression ratio. Members selected by ``memory_members`` (all
    members by default) must fit in the available memory once expanded.
    """
    if not isinstance(archive, zipfile.ZipFile):
        raise TypeError("Expected an open zipfile.ZipFile")
    total = 0
    selected = None if memory_members is None else set(memory_members)
    for info in archive.infolist():
        name = PurePosixPath(info.filename)
        if name.is_absolute() or ".." in name.parts or "\\" in info.filename or ":" in info.filename:
            raise ResourceCapacityError("invalid_archive", f"{label} contains an unsafe member name.",
                                        {"member": info.filename})
        if info.file_size and info.file_size > max(info.compress_size, 1) * MAX_COMPRESSION_RATIO:
            raise ResourceCapacityError("invalid_archive", f"{label} contains an implausibly compressed member.",
                                        {"member": info.filename})
        if selected is None or info.filename in selected:
            total += info.file_size
    return require_memory(total, label=label)


def require_disk(path, required_bytes, *, label="Temporary project file"):
    """Raise ``ResourceCapacityError`` unless the file system of ``path`` has room."""
    required = _bytes(required_bytes, "Required disk space")
    target = Path(path).expanduser().absolute()
    while not target.exists() and target != target.parent:
        target = target.parent
    free = shutil.disk_usage(target).free
    if required > free:
        raise ResourceCapacityError(
            "insufficient_disk",
            f"{label} needs about {required / 2**20:.0f} MiB, but only {free / 2**20:.0f} MiB is free.",
            {"label": label, "required_bytes": required, "available_bytes": free, "path": str(target)})
    return {"required_bytes": required, "available_bytes": free}


__all__ = ["ResourceCapacityError", "available_memory", "preflight_archive", "require_disk", "require_memory"]
