"""Extract placed solids and original CAD interface candidates in the Netgen runtime."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations, islice
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ..reconstruction.cad_mesh_pipeline import CadTopology
from ..reconstruction.worker_limits import arm_worker_limits
from .assembly_bounds import radial_screen
from .pyramid_free_stream import atomic_json, file_digest


def _check_order(before, after):
    """BREP traversal order is the bridge between local mesh tags and assembly IDs."""
    if len(before) != len(after):
        raise ValueError("BREP round trip changed the CAD entity count")

    def properties(items):
        return np.array([[item.mass, *item.center] for item in items])

    if not np.allclose(properties(before), properties(after), rtol=1e-10, atol=1e-8):
        raise ValueError("BREP round trip changed the placement or CAD entity order")


def _candidate_pairs(boxes, parts, gap):
    ranges = [(boxes[p["faces"], 0].min(0), boxes[p["faces"], 1].max(0)) for p in parts]
    for i, j in combinations(range(len(parts)), 2):
        a, b = ranges[i], ranges[j]
        if np.any(a[0] > b[1] + gap) or np.any(b[0] > a[1] + gap):
            continue
        right = np.asarray(parts[j]["faces"])
        lo, hi = boxes[right, 0], boxes[right, 1]
        for left in parts[i]["faces"]:
            lower, upper = boxes[left]
            near = ((lo <= upper + gap) & (hi + gap >= lower)).all(axis=1)
            for other in right[near].tolist():
                yield (i, left, j, other)


def _key(obj):
    data = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256(data).hexdigest()


def _cached_distances(candidates, directory, offset, *, partial=False):
    if directory is not None:
        suffix = "partial" if partial else "json"
        path = directory / f"{offset:012d}.{suffix}"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf8"))
                values = data["distances"]
                if (isinstance(values, list)
                        and (0 < len(values) < len(candidates) if partial else len(values) == len(candidates))
                        and all(type(x) is float and np.isfinite(x) and x >= 0 for x in values)
                        and data["digest"] == _key([directory.name, candidates, values])):
                    return values
            except (KeyError, TypeError, ValueError, UnicodeError):
                pass  # Recompute damaged chunks from the CAD, including rejected pairs.
    return None


def _measure_batch(faces, candidates, directory, offset):
    existing = _cached_distances(candidates, directory, offset)
    if existing is not None:
        return existing, len(existing)
    # A single trimmed-face distance may take longer than a whole batch
    # of elementary shapes. Bind the prefix to the entire selected sequence.
    values = _cached_distances(candidates, directory, offset, partial=True) or []
    resumed = len(values)
    start = monotonic()
    for _, left, _, other in candidates[resumed:]:
        distance = float(faces[left].Distance(faces[other]))
        if not np.isfinite(distance) or distance < 0:
            raise ValueError(f"Invalid distance between faces {left} and {other}")
        values.append(distance)
        if directory is not None and len(values) < len(candidates) and monotonic() - start >= 10.:
            atomic_json(directory / f"{offset:012d}.partial",
                        dict(distances=values, digest=_key([directory.name, candidates, values])))
            start = monotonic()
    if directory is not None:
        atomic_json(directory / f"{offset:012d}.json",
                    dict(distances=values, digest=_key([directory.name, candidates, values])))
        (directory / f"{offset:012d}.partial").unlink(missing_ok=True)
    return values, resumed


def face_pairs(faces, parts, gap, *, cache=None, binding=None):
    """OCC face distances after per-solid and per-face AABB rejection.

    Zero separation may be point contact, an intersection or a shared patch.
    No contact law or nonpenetration assumption follows from this measurement.
    """
    if not np.isfinite(gap) or gap < 0:
        raise ValueError("Expected a finite, nonnegative CAD search gap in mm")
    boxes = np.asarray([[tuple(p) for p in face.bounding_box] for face in faces])
    if not np.isfinite(boxes).all() or np.any(boxes[:, 0] > boxes[:, 1]):
        raise ValueError("Invalid bounds on an original CAD face")
    directory = None
    if cache is not None:
        if not binding:
            raise ValueError("Distance reuse requires CAD and kernel identity")
        identity = _key(["occ-face-distance-v1", binding, gap, parts, sha256(boxes.tobytes()).hexdigest()])
        directory = cache / identity
        directory.mkdir(parents=True, exist_ok=True)

    def ordered_pairs():
        return _candidate_pairs(boxes, parts, gap)

    screen = radial_screen(faces, boxes, ordered_pairs, gap)
    reduced = None
    if screen is not None:
        print(f"Radial lower bounds exclude {sum(screen.excluded)} of {len(screen.excluded)} CAD pairs", flush=True)
        if directory is not None:
            reduced = cache / _key(["radial-1", directory.name, screen.fingerprint])
            reduced.mkdir(parents=True, exist_ok=True)
    candidates = ordered_pairs()
    pairs = []
    offset = reused = 0
    while batch := list(islice(candidates, 256)):
        selected, store = batch, directory
        if screen is not None:
            omit = screen.excluded[offset:offset + len(batch)]
            # Reuse fully measured batches first, even after enabling the
            # optional filter. Never replace their entries with lower bounds.
            if any(omit) and _cached_distances(batch, directory, offset) is None:
                selected = [entry for entry, skip in zip(batch, omit, strict=True) if not skip]
                store = reduced
        values, cached = _measure_batch(faces, selected, store, offset)
        pairs.extend([*entry, d] for entry, d in zip(selected, values, strict=True) if d <= gap)
        offset += len(batch)
        reused += cached
        if directory is not None and (offset % 4096 == 0 or len(batch) < 256):
            print(f"CAD face distances {offset}, reused {reused}, within gap {len(pairs)}", flush=True)
    return pairs


def _write_placed_solid(solid, original, path, reader):
    """Retry a failed text round trip through a lossless intermediate."""
    def verify(file):
        local = reader(str(file), dim=3)
        for group in ("solids", "faces", "edges"):
            _check_order(getattr(original, group), getattr(local, group))

    solid.WriteBrep(str(path), False)
    try:
        verify(path)
        return "standard"
    except ValueError:
        helper = os.environ.get("CAELAB_MESHER_PRECISE_BREP_WRITER")
        if not helper:
            raise
    with TemporaryDirectory(dir=path.parent) as temp:
        binary = Path(temp) / "transfer.brep"
        candidate = Path(temp) / "precise.brep"
        solid.WriteBrep(str(binary), False, binary=True)
        with candidate.open("xb") as stream:
            subprocess.run([str(Path(helper).resolve(strict=True)), str(binary)], stdout=stream, check=True)
        verify(candidate)
        candidate.replace(path)
    return "round_trip_precision"


def extract(source, output, gap, pair_cache=None, *, defer_pairs=False):
    from netgen.config import NETGEN_VERSION
    from netgen.occ import OCCGeometry, occ_version
    from pyngcore import SetNumThreads

    SetNumThreads(1)
    source_sha = file_digest(source)
    top = CadTopology({"path": str(source), "dimension": 3})
    if top.solid_count < 2 or any(len(owners) != 1 or not owners[0].startswith("solid:")
                                  for owners in top.cad_face_bodies):
        raise ValueError("Expected independent solids owning every original face exactly once")
    if set(top.complete.vertices) != {v for solid in top.complete.solids for v in solid.vertices}:
        raise ValueError("The assembly contains vertices outside the selected solids")
    parts = []
    for index, solid in enumerate(top.complete.solids):
        original = OCCGeometry(solid, dim=3)
        faces = [top.original_faces[face] for face in original.faces]
        edges = [top.original_edges[edge] for edge in original.edges]
        if sorted(faces) != top.cad_bodies[f"solid:{index}"]["face_ids"]:
            raise ValueError(f"Face membership changed for solid {index}")
        path = output / f"solid-{index}.brep"
        writer = _write_placed_solid(solid, original, path, OCCGeometry)
        if writer != "standard":
            print(f"Solid {index} verified with increased BREP precision", flush=True)
        parts.append(dict(solid=index, faces=faces, edges=edges, volume_mm3=solid.mass,
                          brep_sha256=file_digest(path), brep_writer=writer))
    if set(range(len(top.complete.edges))) != {e for part in parts for e in part["edges"]}:
        raise ValueError("The assembly contains edges outside the selected solids")
    pairs = None
    if not defer_pairs:
        pairs = face_pairs(list(top.complete.faces), parts, gap, cache=pair_cache,
                           binding=[source_sha, NETGEN_VERSION, str(occ_version)])
    if file_digest(source) != source_sha:
        raise ValueError("Archived CAD changed during domain extraction")
    atomic_json(output / "domains.json", dict(source_sha256=source_sha, parts=parts,
                face_count=top.face_count, search_gap_mm=gap, face_pairs=pairs))


def prime_pairs(source, placement, gap, pair_cache):
    """Compute distance chunks alongside independent parts, without publishing domains."""
    from filelock import FileLock
    from netgen.config import NETGEN_VERSION
    from netgen.occ import occ_version
    from pyngcore import SetNumThreads

    SetNumThreads(1)
    source_sha = file_digest(source)
    domains = placement / "domains.json"
    metadata = json.loads((placement / "binding.json").read_text())
    manifest = json.loads(domains.read_text())
    if (metadata["domains"] != file_digest(domains) or metadata["job"]["source_sha256"] != source_sha
            or manifest["source_sha256"] != source_sha or manifest["search_gap_mm"] != gap
            or manifest["face_pairs"] is not None):
        raise ValueError("Expected verified deferred placement for this CAD and gap")
    top = CadTopology({"path": str(source), "dimension": 3})
    parts = manifest["parts"]
    if (len(parts) != top.solid_count or top.face_count != manifest["face_count"]
            or any(p["solid"] != i or sorted(p["faces"]) != top.cad_bodies[f"solid:{i}"]["face_ids"]
                   or p["brep_sha256"] != file_digest(placement / f"solid-{i}.brep")
                   for i, p in enumerate(parts)) or file_digest(source) != source_sha):
        raise ValueError("Placed CAD or original faces changed")
    pair_cache.mkdir(parents=True, exist_ok=True)
    with FileLock(pair_cache / ".prime.lock", timeout=0):
        pairs = face_pairs(list(top.complete.faces), parts, gap, cache=pair_cache,
                           binding=[source_sha, NETGEN_VERSION, str(occ_version)])
    print(f"Measured {len(pairs)} pairs within gap. No assembly published.", flush=True)


if __name__ == "__main__":
    arm_worker_limits()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("gap", type=float)
    parser.add_argument("--pair-cache", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--defer-pairs", action="store_true")
    mode.add_argument("--prime-pairs", action="store_true",
                      help="Read an existing deferred placement and populate the distance cache only")
    args = parser.parse_args()
    if args.prime_pairs:
        if not args.pair_cache:
            parser.error("--prime-pairs requires --pair-cache")
        prime_pairs(args.source, args.output, args.gap, args.pair_cache)
    else:
        extract(args.source, args.output, args.gap, args.pair_cache, defer_pairs=args.defer_pairs)
