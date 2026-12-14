#!/usr/bin/env python3
"""Check an installed caelab-mesher: every module imports and no GUI/host package loads.

Run with the interpreter of a fresh virtual environment, from outside the
source tree so that the installed copy is the one imported:

    python -I tools/check_clean_install.py [--allow-missing gmsh]
"""
from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys

FORBIDDEN = ("PySide2", "PySide6", "PyQt5", "PyQt6", "shiboken6", "caelab_prep", "cae_core")
OPTIONAL_SDKS = ("gmsh", "netgen", "OCP", "OCC")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-missing", action="append", default=[],
                        help="top-level module whose absence may make worker modules unimportable")
    args = parser.parse_args(argv)
    import caelab_mesher

    if "site-packages" not in caelab_mesher.__file__ and "dist-packages" not in caelab_mesher.__file__:
        raise SystemExit(f"caelab_mesher was imported from a source tree: {caelab_mesher.__file__}")
    names = sorted(m.name for m in pkgutil.walk_packages(caelab_mesher.__path__, "caelab_mesher.")
                   if not m.name.endswith(".__main__"))
    sdk_free = [k for k in sys.modules if k.split(".")[0] in OPTIONAL_SDKS]
    failures, tolerated = {}, {}
    for name in names:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as error:
            (tolerated if error.name and error.name.split(".")[0] in args.allow_missing else failures)[name] = repr(error)
        except Exception as error:  # report every failure, not only the first
            failures[name] = repr(error)
    loaded = sorted(k for k in sys.modules if k.split(".")[0] in FORBIDDEN)
    print(f"caelab-mesher {caelab_mesher.__version__} from {caelab_mesher.__file__}")
    print(f"{len(names)} modules, {len(names) - len(failures) - len(tolerated)} imported, "
          f"{len(tolerated)} skipped for missing {args.allow_missing}, {len(failures)} failed")
    for name, error in {**failures, **tolerated}.items():
        print(f"  {name}: {error}")
    if sdk_free:
        print(f"SDK modules loaded by 'import caelab_mesher': {sdk_free}")
    if loaded:
        print(f"Forbidden modules loaded: {loaded}")
    return 1 if failures or loaded or sdk_free else 0


if __name__ == "__main__":
    raise SystemExit(main())
