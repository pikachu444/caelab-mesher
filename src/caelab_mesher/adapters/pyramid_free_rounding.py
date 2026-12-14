"""Measure all cells at the actual solver coordinates of a freshly audited MSH.

This private worker has no package admission or export path. The caller has
already inspected the original mesh in this transaction and keeps ownership
of the validated arrays, CAD checks, topology and file identities.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..reconstruction.worker_limits import arm_worker_limits


def measure(path, output, mesh_sha, coordinate_sha):
    from .pyramid_free_stages import family_quality
    from .pyramid_free_stream import Msh41Index, atomic_json, file_digest

    if file_digest(path) != mesh_sha:
        raise ValueError("The serialized mesh changed before checking solver precision")
    index = Msh41Index(path)
    # Each bounded quality subprocess loads the transferred array privately
    # and verifies its hash before measuring its interval of native cells.
    encoded = dict(path=str(output / "coordinates.npy"), sha256=coordinate_sha)
    quality = {label: family_quality(index, family, lambda _: None, coordinates=encoded)
               for family, label in ((4, "tet4"), (5, "hex8"), (6, "wedge6"))}
    if file_digest(path) != mesh_sha:
        raise ValueError("The serialized mesh changed while checking solver precision")
    atomic_json(output / "rounded.json", quality)


if __name__ == "__main__":
    arm_worker_limits()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mesh_sha")
    parser.add_argument("coordinate_sha")
    measure(**vars(parser.parse_args()))
