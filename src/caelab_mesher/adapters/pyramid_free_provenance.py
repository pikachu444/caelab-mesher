"""Bind saved Tet bytes to the CAD used to generate them."""
from __future__ import annotations

from hashlib import file_digest
import json
import math
from pathlib import Path
import re

import numpy as np


_MSH_BINDING = re.compile(rb"\$Comments\nREA source CAD sha256: ([0-9a-f]{64})\n\$EndComments\n?\Z")
_CAD_SUFFIXES = {".step", ".stp", ".brep"}


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def bind_gmsh_seed(seed, source, *, geometry_provenance=None, volume_reference=None):
    """Append a standard ignored MSH comment after writing the seed."""
    with Path(seed).open("ab") as stream:
        if volume_reference is not None:
            from .gmsh_volume_reference import write_receipt
            write_receipt(stream, volume_reference)
        if geometry_provenance is not None:
            geometry = _validated_geometry(geometry_provenance)
            encoded = json.dumps(geometry, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            if len(encoded) > 60000:
                raise ValueError("Geometry provenance exceeds the bounded seed metadata size")
            stream.write(("\n$Comments\nREA geometry provenance: " + encoded + "\n$EndComments\n").encode("ascii"))
        stream.write(("\n$Comments\nREA source CAD sha256: " + digest(source)
                      + "\n$EndComments\n").encode("ascii"))


def _validated_geometry(value):
    if not isinstance(value, dict) or value.get("exact_original_geometry") is not False:
        raise ValueError("A geometry repair must explicitly record its deviation from the original CAD")
    fields = ("requested_tolerance_mm", "maximum_boundary_displacement_mm",
              "maximum_changed_node_curve_distance_mm", "maximum_changed_node_face_distance_mm")
    if any(isinstance(value.get(k), bool) or not isinstance(value.get(k), (int, float))
           or not math.isfinite(value[k]) or value[k] < 0 for k in fields):
        raise ValueError("Geometry repair tolerance and measured distances are incomplete or invalid")
    tolerance = value[fields[0]]
    count = value.get("changed_boundary_nodes_count")
    if (tolerance <= 0 or type(count) is not int or count < 0
            or any(value[k] > tolerance + 1e-10 for k in fields[1:])
            or value.get("original_cad_vertices_unchanged") is not True):
        raise ValueError("The geometry repair exceeds its declared tolerance or moves original CAD vertices")
    return dict(value)


def read_seed_geometry_provenance(seed):
    """Retain explicit tolerance policy even when only a bound seed is moved."""
    seed = Path(seed)
    text = None
    if seed.suffix.lower() == ".npz":
        with np.load(seed, allow_pickle=False) as data:
            if "geometry_provenance" in data:
                value = data["geometry_provenance"]
                if value.shape != () or value.dtype.kind != "U":
                    raise ValueError("Invalid geometry provenance in saved Tet seed")
                text = value.item()
    elif seed.suffix.lower() == ".msh":
        with seed.open("rb") as stream:
            stream.seek(max(0, seed.stat().st_size - 65536))
            matches = re.findall(rb"(?:^|\n)REA geometry provenance: ([^\r\n]+)\n", stream.read())
        if len(matches) > 1:
            raise ValueError("Conflicting geometry provenance records in saved Tet seed")
        if matches:
            text = matches[0].decode("ascii")
    if text is None:
        return None
    return _validated_geometry(json.loads(text))


def generation_record(folder):
    """Read a possible old direct-generation record without changing inputs."""
    try:
        value = json.loads((Path(folder) / "report.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def validate_seed_source(seed, source, *, record=None):
    seed, source = Path(seed), Path(source)
    source_hash = digest(source)
    stored = None
    if seed.suffix.lower() == ".npz":
        with np.load(seed, allow_pickle=False) as data:
            if "source_sha256" in data:
                value = data["source_sha256"]
                if value.shape != () or value.dtype.kind not in "US":
                    raise ValueError("The Tet seed has an invalid original CAD fingerprint")
                stored = str(value.item()) if value.dtype.kind == "U" else value.item().decode("ascii")
        kind = "npz_source_sha256"
    elif seed.suffix.lower() == ".msh":
        with seed.open("rb") as stream:
            stream.seek(max(0, seed.stat().st_size - 512))
            match = _MSH_BINDING.search(stream.read())
        stored = match.group(1).decode("ascii") if match else None
        kind = "msh_source_sha256"
    else:
        raise ValueError("A Tet4 NPZ or MSH seed is required")
    if stored is not None:
        if stored != source_hash:
            raise ValueError("The Tet seed belongs to a different original CAD file")
        return {"kind": kind, "cad_sha256": source_hash, "seed_sha256": digest(seed)}

    # Old complete packages recorded both hashes at direct CAD generation.
    # An unbound standalone checkpoint, or a checkpoint-derived report, cannot
    # manufacture this legacy exception merely by supplying another CAD file.
    record = record if isinstance(record, dict) else {}
    prior = record.get("seed_source_binding", {})
    if isinstance(prior, dict) and prior.get("kind") == "legacy_generation_record":
        record = prior.get("generation_record", {})
    if not isinstance(record, dict):
        record = {}
    reference = record.get("reference_cad", {})
    if not isinstance(reference, dict):
        reference = {}
    seed_hash = digest(seed)
    if (record.get("accepted") is not True
            or record.get("method") != "ordered-simplex-thirding"
            or record.get("seed") not in {"Netgen OCC", "Gmsh Delaunay"}
            or Path(str(record.get("input", ""))).suffix.lower() not in _CAD_SUFFIXES
            or record.get("sha256") != source_hash
            or (reference and "sha256" not in reference)
            or reference.get("sha256", source_hash) != source_hash
            or record.get("seed_checkpoint_sha256") != seed_hash):
        raise ValueError("The Tet seed has no verified original CAD fingerprint or direct-generation record")
    origin = {key: record[key] for key in ("accepted", "method", "seed", "input", "sha256",
                                          "seed_checkpoint_sha256")}
    if reference:
        origin["reference_cad"] = {"sha256": reference["sha256"]}
    return {"kind": "legacy_generation_record", "cad_sha256": source_hash,
            "seed_sha256": seed_hash, "generation_record": origin}
