"""Immutable verified boundary and per-solid preparation checkpoints."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
from uuid import uuid4


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while data := stream.read(1024 * 1024):
            value.update(data)
    return value.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False), encoding="utf8")
    os.replace(temporary, path)


def _loaded_libraries():
    if sys.platform.startswith("linux"):
        return {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                if "/" in line and not line.endswith(" (deleted)")}
    if os.name == "nt":
        from ctypes import wintypes
        kernel, api = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        handle = kernel.GetCurrentProcess()
        modules = (wintypes.HMODULE * 4096)()
        needed = wintypes.DWORD()
        api.EnumProcessModulesEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE),
                                             wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
        api.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
        if not api.EnumProcessModulesEx(handle, modules, ctypes.sizeof(modules), ctypes.byref(needed), 3):
            raise OSError("Cannot enumerate loaded geometry libraries.")
        if needed.value > ctypes.sizeof(modules):
            raise OSError("Loaded geometry library inventory was truncated.")
        paths = set()
        for module in modules[:needed.value // ctypes.sizeof(wintypes.HMODULE)]:
            name = ctypes.create_unicode_buffer(32768)
            length = api.GetModuleFileNameExW(handle, module, name, len(name))
            if not length or length >= len(name) - 1:
                raise OSError("Cannot identify a loaded geometry library.")
            paths.add(name.value)
        return paths
    return set()


def runtime_identity():
    """Bind caches to the actual loaded Netgen and OCCT bytes, not version text.

    An unsupported loader or incomplete native inventory disables reuse. It
    does not prevent fresh certification in that separately isolated runtime.
    """
    import netgen
    from netgen import libngpy
    try:
        paths = {Path(p).resolve() for p in _loaded_libraries()}
        paths.add(Path(libngpy.__file__).resolve())
        selected = sorted(p for p in paths if p.name.lower().startswith(
            ("libng", "nglib", "ngcore", "libtk", "tk")))
        complete = (any("nglib" in p.name.lower() for p in selected) and
                    any("tkbrep" in p.name.lower() for p in selected))
        files = [{"name": p.name, "sha256": digest(p)} for p in selected]
        return {"netgen_version": netgen.config.version, "native_libraries": files,
                "cache_reusable": complete}
    except (OSError, AttributeError):
        return {"netgen_version": netgen.config.version, "native_libraries": [], "cache_reusable": False}


def find_checkpoint(cache, prefix, manifest_name, contract):
    if not contract["runtime"]["cache_reusable"]:
        return None
    for folder in sorted(cache.glob(f"{prefix}-complete-*")):
        try:
            record = json.loads((folder / manifest_name).read_text())
            if (folder.name[len(prefix) + 10:].split("-")[0] == digest(folder / manifest_name) and
                    record["contract"] == contract and record["files"] and
                    set(record["files"]) == {p.name for p in folder.iterdir() if p.name != manifest_name} and
                    all(Path(name).name == name and digest(folder / name) == value
                        for name, value in record["files"].items())):
                return folder, record
        except (ValueError, KeyError, OSError):
            continue
    return None


def publish_checkpoint(stage, cache, prefix, manifest_name, contract, data):
    files = {p.name: digest(p) for p in stage.iterdir() if p.is_file()}
    record = {"schema_version": 1, "contract": contract, "files": files, **data}
    write_json(stage / manifest_name, record)
    folder = cache / f"{prefix}-complete-{digest(stage / manifest_name)}-{uuid4()}"
    stage.rename(folder)
    return folder, record
