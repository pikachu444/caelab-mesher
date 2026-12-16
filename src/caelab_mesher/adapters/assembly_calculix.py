"""Stream an independent mixed assembly to a CalculiX 2.21 mesh include in mm.

ELSET PART_n and NSET NODES_n use the one-based original solid index.
NSET CAD_FACE_n uses the one-based original face index. These are node groups,
not a request for a tied interface, contact, loads, materials or a solution step.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .pyramid_free_assembly import open_assembly
from .pyramid_free_stream import file_digest
from .calculix_blocks import _CCX, ccx_element_block, ccx_node_block
from .pyramid_free_package import _inspect, package_assets
from ..reconstruction.meshing_process import check_cancelled, current_cancellation


def _write_part(stream, part, cancel):
    folder = part.mesh.path.parent
    _, report, assets = package_assets(folder)
    first, points = part.nodes()
    if max(part.node_offset + len(points), part.element_offset + part.mesh.elements) > np.iinfo(np.int32).max:
        raise ValueError("Assembly tags exceed the CalculiX 32-bit integer profile")
    number = part.solid + 1
    stream.write(f"** CAD solid {part.solid}\n*NODE,NSET=NODES_{number}\n")
    for i in range(0, len(points), 4096):
        check_cancelled(cancel)
        block = points[i:i+4096]
        ids = np.arange(first + i, first + i + len(block))
        text, block[:] = ccx_node_block(ids, block, spaces=False)
        stream.write(text)
    # Inspect the exact coordinate values represented by the 20-character
    # fields, including all three families, CAD ownership and global topology.
    audit = _inspect(folder, assets, cancel=cancel, coordinates=points)
    original = sum(q["volume"] for q in report["quality"].values())
    rounded = sum(q["volume"] for q in audit["quality"].values())
    if not audit["accepted"] or not math.isclose(original, rounded, rel_tol=1e-9):
        raise ValueError(f"CalculiX field rounding changed solid {part.solid}")
    face_nodes = defaultdict(list)
    last_type = None
    for face, kind, start, nodes in part.elements():
        check_cancelled(cancel)
        if face is not None:
            face_nodes[face].append(nodes.ravel())
            continue
        keyword = _CCX[kind, 3, 1, nodes.shape[1]]
        if keyword != last_type:
            stream.write(f"*ELEMENT,TYPE={keyword},ELSET=PART_{number}\n")
            last_type = keyword
        for i in range(0, len(nodes), 4096):
            check_cancelled(cancel)
            block = nodes[i:i+4096]
            stream.write(ccx_element_block(np.arange(start+i, start+i+len(block)), block,
                                           spaces=False, gmsh_type=kind))
    for face, chunks in sorted(face_nodes.items()):
        check_cancelled(cancel)
        stream.write(f"*NSET,NSET=CAD_FACE_{face + 1}\n")
        ids = np.unique(np.concatenate(chunks))
        for i in range(0, len(ids), 16):
            stream.write(",".join(map(str, ids[i:i + 16])) + "\n")


def write_assembly_include(assembly, destination, *, cancel=None, progress=None, expected_manifest=None):
    """Export all admitted solids; never overwrite an input or an existing deck."""
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    assembly = Path(assembly).resolve()
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    manifest = assembly / "assembly.json"
    original = file_digest(manifest)
    if expected_manifest is not None and original != expected_manifest:
        raise ValueError("The saved assembly changed. Reopen it before exporting.")
    parts, _ = open_assembly(assembly)
    pending = NamedTemporaryFile(mode="w", dir=destination.parent, prefix=".assembly-",
                                 suffix=".pending", delete=False, encoding="ascii", newline="\n")
    try:
        with pending as stream:
            stream.write("** caelab-mesher independent solid meshes in mm. No contact conditions assigned.\n")
            for i, part in enumerate(parts):
                check_cancelled(cancel)
                if progress:
                    progress(i, len(parts))
                _write_part(stream, part, cancel)
            stream.flush()
            os.fsync(stream.fileno())
        # Refuse a changed earlier part even if it was edited during the last audit.
        open_assembly(assembly)
        if file_digest(manifest) != original:
            raise ValueError("Assembly changed while exporting the mesh")
        check_cancelled(cancel)
        os.link(pending.name, destination)
    finally:
        Path(pending.name).unlink(missing_ok=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assembly", type=Path)
    parser.add_argument("destination", type=Path)
    print(write_assembly_include(**vars(parser.parse_args())))
