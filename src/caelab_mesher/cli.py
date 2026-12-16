"""Command line entry point: ``caelab-mesher``.

    caelab-mesher --version          package, native kernel and SDK versions
    caelab-mesher native             where the native kernel library was found
    caelab-mesher mesh CAD -o DIR    publish a verified CAD mesh
    caelab-mesher reopen PATH...     reopen saved report JSON files or packages
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys

from . import __version__
from .errors import MesherError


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


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise MesherError("invalid_request", message)


def _json_object(path):
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return data
    except (ValueError, OSError, RecursionError) as exc:
        raise MesherError("invalid_request", str(exc), {"path": path}) from exc


def _mesh(args):
    from .pipeline import MeshRequest, Sizing, mesh

    def progress(stage, completed, budget):
        print(f"{completed}/{budget} {stage}", file=sys.stderr, flush=True)

    sizing = Sizing(args.h_max_rel, args.deviation_over_h, args.gradation, args.h_min_rel)
    request = MeshRequest(args.source, args.output, dimension=args.dimension, strategy=args.strategy,
                          interfaces=args.interfaces, sizing=sizing, order=args.order,
                          msh_version=args.msh_version, calculix=args.calculix, seed=args.seed,
                          allow_pyramids=args.allow_pyramids,
                          declared_unit=args.unit, budget=args.budget,
                          controls=_json_object(args.controls_file),
                          criteria=args.criteria_profile if args.criteria_file is None
                          else _json_object(args.criteria_file))
    result = mesh(request, progress=progress)
    print(json.dumps({"ok": True, **result.to_dict()}, sort_keys=True, allow_nan=False))
    return 0


def _mesh_error(exc):
    print(json.dumps({"ok": False, "error": exc.to_dict()}, sort_keys=True, allow_nan=False))
    if exc.code == "cancelled":
        return 130
    if exc.code in ("invalid_request", "cad_coordinate_unit", "unsupported_profile"):
        return 2
    if exc.code in ("dependency_error", "worker_protocol_error", "worker_error", "timeout",
                    "resource_error", "resource_limit", "sdk_error"):
        return 4
    return 3


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "mesh":
        try:
            return _main(argv, _Parser)
        except KeyboardInterrupt:
            return _mesh_error(MesherError("cancelled", "Meshing interrupted"))
        except MesherError as exc:
            return _mesh_error(exc)
    return _main(argv, argparse.ArgumentParser)


def _main(argv, parser_type):
    parser = parser_type(prog="caelab-mesher", description="caelab-mesher tools")
    parser.add_argument("--version", action="store_true", help="print versions and exit")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("native", help="locate the native kernel library").set_defaults(run=_native)
    generate = sub.add_parser("mesh", help="mesh CAD in a fresh directory")
    generate.add_argument("source")
    generate.add_argument("-o", "--output", required=True)
    generate.add_argument("--dimension", type=int, default=3)
    generate.add_argument("--strategy", default="auto", help="2D: tri, quad-dominant. 3D: auto, tet, hex-dominant")
    generate.add_argument("--interfaces", default="conformal")
    generate.add_argument("--h-max-rel", type=float, default=.04)
    generate.add_argument("--h-min-rel", type=float)
    generate.add_argument("--deviation-over-h", type=float, default=.02)
    generate.add_argument("--gradation", type=float, default=.25)
    generate.add_argument("--order", type=int, default=1, help="1 (linear) or 2 (shared quadratic edges)")
    generate.add_argument("--msh-version", default="4.1", help="ASCII 4.1 or 2.2 with a metadata sidecar")
    generate.add_argument("--calculix", action="store_true", help="write a CalculiX volume include, grouped by element type")
    generate.add_argument("--allow-pyramids", action="store_true",
                          help="allow linear interior transitions for hex-dominant solids (C3D5 requires a pyramid-capable INP reader)")
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--unit")
    generate.add_argument("--controls-file", metavar="PATH", help="JSON CAD mesh controls")
    profiles = generate.add_mutually_exclusive_group()
    profiles.add_argument("--criteria-profile", metavar="NAME",
                          help="general_linear, radioss_explicit or calculix_structural")
    profiles.add_argument("--criteria-file", metavar="PATH", help="custom JSON quality criteria")
    generate.add_argument("--budget", type=int, help="maximum published top-dimensional element count")
    generate.set_defaults(run=_mesh)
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
