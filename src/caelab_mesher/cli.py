"""Command line entry point: ``caelab-mesher``.

    caelab-mesher --version          package, native kernel and SDK versions
    caelab-mesher native             where the native kernel library was found
    caelab-mesher reopen PATH...     reopen saved report JSON files or packages
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys

from . import __version__


def _sdk_version(module, attribute="__version__"):
    try:
        value = getattr(importlib.import_module(module), attribute, None)
    except Exception:  # an optional SDK may be absent or fail to load
        return None
    return str(value) if value is not None else "installed"


def version_text():
    from .reconstruction.native._loader import native_version

    lines = [f"caelab-mesher {__version__}",
             f"native kernels: {native_version() or 'not built'}"]
    for label, module in (("gmsh", "gmsh"), ("netgen", "netgen")):
        lines.append(f"{label}: {_sdk_version(module) or 'not installed'}")
    return "\n".join(lines)


def _native(_args):
    from .reconstruction.native._loader import candidate_paths, native_version

    found = [str(p) for p in candidate_paths() if p.is_file()]
    print(json.dumps({"version": native_version(), "library": found[0] if found else None}, indent=2))
    return 0 if found else 1


def _reopen(args):
    import tarfile

    from .errors import MesherError
    from .reports import reopen_report

    failures = 0
    for path in args.paths:
        try:
            summary = {"ok": True, **reopen_report(path, verify_assets=args.verify_assets).summary()}
        except (OSError, ValueError, tarfile.TarError, MesherError) as exc:
            failures += 1
            summary = {"path": str(path), "ok": False, "error": str(exc),
                       "code": getattr(exc, "code", type(exc).__name__),
                       "details": getattr(exc, "details", {})}
        print(json.dumps(summary, sort_keys=True))
    return 1 if failures else 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="caelab-mesher", description="caelab-mesher tools")
    parser.add_argument("--version", action="store_true", help="print versions and exit")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("native", help="locate the native kernel library").set_defaults(run=_native)
    reopen = sub.add_parser("reopen", help="reopen saved report JSON files or package folders")
    reopen.add_argument("paths", nargs="+")
    reopen.add_argument("--verify-assets", action="store_true",
                        help="also verify recorded SHA-256 bindings of package files")
    reopen.set_defaults(run=_reopen)
    args = parser.parse_args(argv)
    if args.version:
        print(version_text())
        return 0
    if not getattr(args, "run", None):
        parser.print_help()
        return 2
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
