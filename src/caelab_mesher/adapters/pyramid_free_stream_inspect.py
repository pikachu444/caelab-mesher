"""Bounded inspection of large saved mixed meshes for the installed workflow."""
from __future__ import annotations

from contextlib import nullcontext
import gc
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh
import numpy as np

from .pyramid_free_provenance import validate_seed_source
from .pyramid_free_stream import (
    Msh41Index, audit_boundary_ownership, audit_compact_topology, audit_native_family,
    expected_pyramid_free_manifest, prepare_stream_seed, read_compact_mesh,
)


def expected_from_saved_seed(seed, source, *, record=None):
    """Rebuild expected coordinates and ownership from the actual bound seed."""
    from .pyramid_free_worker import checkpoint_seed, original_cad_reference
    from .gmsh_volume_reference import read_receipt
    binding = validate_seed_source(seed, source, record=record)
    if gmsh.isInitialized():
        raise ValueError("Inspect the saved seed in an isolated SDK process")
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        reference = original_cad_reference(source, volume_reference=read_receipt(seed, record))
        gmsh.model.add("saved-stream-seed")
        if Path(seed).suffix.lower() == ".npz":
            checkpoint_seed(seed)
        else:
            gmsh.open(str(seed))
        if set(gmsh.model.mesh.getElementTypes(3)) != {4} or set(gmsh.model.mesh.getElementTypes(2)) != {2}:
            raise ValueError("The saved seed must contain only Tet4 volume and Tri3 boundary")
        if len(gmsh.model.getEntities(2)) != reference["faces"]:
            raise ValueError("The saved seed does not retain every original CAD face")
        tags = gmsh.model.mesh.getElementsByType(4)[0]
        volumes = gmsh.model.mesh.getElementQualities(tags, "volume")
        if not np.isfinite(volumes).all() or np.any(volumes == 0):
            raise ValueError("The saved seed has a degenerate Tet volume")
        seed_volume = float(np.abs(volumes).sum())
        prepared = prepare_stream_seed(gmsh.model, source_cad=source)
    finally:
        gmsh.finalize()
    expected = expected_pyramid_free_manifest(prepared.points, prepared.tetrahedra,
                                               prepared.entity_cells, prepared.entities)
    expected["vertex_order"] = prepared.vertex_order
    del prepared
    gc.collect()
    return expected, reference, seed_volume, binding


def save_compact_arrays(index, output):
    """Return the portable UI arrays without a Python object per element."""
    output = Path(output)
    raw = read_compact_mesh(index)
    points = raw["points"]
    arrays = {"points": points, "node_ids": np.arange(1, len(points) + 1, dtype=np.int64)}
    used = np.zeros(len(points), dtype=bool)
    for typ, name in ((4, "tetrahedra"), (5, "hexahedra"), (6, "wedges")):
        arrays[name] = raw["cells"][typ]
        arrays[name + "_ids"] = raw["element_tags"][typ]
        used[arrays[name].ravel()] = True
    if not used.all():
        raise ValueError("The saved mixed mesh contains unused physical nodes")
    for typ, name in ((2, "triangles"), (3, "quads")):
        arrays[name] = raw["cells"][typ]
        arrays[name + "_tags"] = raw["entity_tags"][typ]
    with (output / "mesh.npz").open("xb") as stream:
        # This is a short-lived IPC file. Avoid compressing and immediately
        # decompressing hundreds of megabytes of floating-point coordinates.
        np.savez(stream, **arrays)


def inspect_stream_mesh(path, expected, reference, seed_volume, *, coordinates=None,
                        output=None, progress=None, staged=False, coordinate_path=None):
    """Inspect serialized bytes, every native cell, global topology and CAD skin."""
    if staged:
        from .pyramid_free_stages import _BATCH, family_quality, stage
    index = Msh41Index(path)
    if index.nodes != expected["nodes"]:
        raise ValueError("The saved node inventory differs from its Tet subdivision")
    solids = [e["tag"] for e in index.entities if e["dim"] == 3]
    if len(solids) != 1:
        raise ValueError("Expected one complete saved solid")
    if progress:
        progress({"stage": "checking_stream_boundary"})
    # For large packages decode the classified MSH node blocks once.
    # Each reader still verifies the entire tag-ordered coordinate digest.
    transfer = staged and coordinates is None and index.nodes >= _BATCH
    with (TemporaryDirectory(prefix="caelab-mesher-classified-") if transfer else nullcontext()) as temp:
        points_path = str(Path(temp) / "points.npy") if transfer else None
        boundary = (stage('boundary', path, expected=expected, points_path=points_path) if staged
                    else audit_boundary_ownership(index, expected))
        encoded = None
        if transfer:
            encoded = {"path": points_path, "sha256": expected["expected_node_coordinates_sha256"]}
        elif staged and coordinates is not None:
            from .pyramid_free_stream import coordinate_digest
            if coordinate_path is None:
                raise ValueError("Missing coordinate transfer for staged inspection")
            encoded = {"path": str(Path(coordinate_path).resolve()), "sha256": coordinate_digest(coordinates)}
        quality = {}
        for family, label in ((4, "tet4"), (5, "hex8"), (6, "wedge6")):
            def update(values, name=label):
                if progress:
                    progress({"stage": "checking_stream_quality", "family": name,
                              "checked_cells": values["count"]})
            quality[label] = (family_quality(index, family, update, coordinates=encoded) if staged
                              else audit_native_family(index, family, coordinates=coordinates, progress=update))
    if progress:
        progress({"stage": "checking_stream_topology"})
    topology = stage('topology', path) if staged else audit_compact_topology(index)
    volume = sum(q["volume"] for q in quality.values())
    if not math.isfinite(volume) or volume <= 0 or reference["volume"] <= 0 or seed_volume <= 0:
        raise ValueError("Expected finite positive mesh, seed and CAD volumes")
    relative_error = abs(volume / reference["volume"] - 1)
    conservation = abs(volume / seed_volume - 1)
    failed = [name + " quality" for name, q in quality.items() if not q["accepted"]]
    if relative_error > .03:
        failed.append("CAD volume")
    if coordinates is None and conservation > 1e-9:
        failed.append("Tet subdivision volume conservation")
    audit = {"accepted": not failed, "failed": failed, "quality": quality, "topology": topology,
             "cad_faces": boundary["cad_faces"], "meshed_cad_curves": boundary["meshed_cad_curves"],
             "cad_vertices": boundary["cad_vertices"], "cad_volume": reference["volume"],
             "relative_volume_error": relative_error, "relative_seed_mesh_volume_error": conservation,
             "hex_volume_fraction": quality["hex8"]["volume"] / volume, "boundary": boundary,
             "inspection_method": "MSH 4.1 bytes, all native cell chunks, global facets and bound seed reconstruction"}
    if output is not None and audit["accepted"] and coordinates is None:
        if progress:
            progress({"stage": "saving_compact_arrays"})
        save_compact_arrays(index, output)
    return {"ok": audit["accepted"], "audit": audit, "solid_tag": int(solids[0])}
