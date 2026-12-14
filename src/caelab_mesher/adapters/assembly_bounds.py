"""Optional radial lower bounds on original Netgen/OCC faces, before distance queries."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ..reconstruction.worker_limits import environment_deadline
from .pyramid_free_stream import file_digest


@dataclass(frozen=True)
class RadialScreen:
    excluded: bytes
    fingerprint: str


def _verify(stream, version, boxes, pairs, gap):
    """Require one reply per original face and per ordered pair. No partial results."""
    if stream.readline().split() != ["radial-1", version, str(len(boxes))]:
        raise ValueError("Different helper protocol, OCCT version or CAD face count")
    bounds = np.empty_like(boxes, dtype=float)
    for tag, box in enumerate(bounds):
        row = stream.readline().split()
        if len(row) != 7 or int(row[0]) != tag:
            raise ValueError("Unexpected original CAD face order")
        box[:] = np.asarray(row[1:], dtype=float).reshape(2, 3)
    if not np.allclose(boxes, bounds, rtol=1e-12, atol=1e-9):
        raise ValueError("Original face placement changed in the binary transfer")
    excluded = bytearray()
    for _, left, _, right in pairs:
        row = stream.readline().split()
        if len(row) != 3 or int(row[0]) != left or int(row[1]) != right:
            raise ValueError("Unexpected CAD pair order")
        lower = float(row[2])
        if not math.isfinite(lower) or lower < 0.:
            raise ValueError("Invalid radial distance lower bound")
        # A bound is not a measured distance. Keep equality and never emit
        # a bound to a contact list or to a distance cache.
        excluded.append(lower > gap)
    if stream.read(1):
        raise ValueError("Unexpected extra CAD pair")
    return bytes(excluded)


def _screen(program, faces, boxes, pair_factory, gap, directory):
    from netgen.occ import occ_version

    if not program.is_absolute() or not program.is_file():
        raise ValueError("Select an absolute path to a radial bounds executable")
    fingerprint = sha256(file_digest(program).encode("ascii"))
    # The i-th file is exactly the i-th face in CadTopology.complete.faces.
    # No independent import or traversal of a solid can renumber these IDs.
    for i, face in enumerate(faces):
        path = directory / f"{i}.brep"
        face.WriteBrep(str(path), False, binary=True)
        fingerprint.update(file_digest(path).encode("ascii"))
    request = directory / "pairs"
    with request.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(f"radial-1 {len(faces)}\n")
        for _, left, _, right in pair_factory():
            stream.write(f"{left} {right}\n")
        stream.write("-1 -1\n")
    fingerprint.update(file_digest(request).encode("ascii"))
    reply = directory / "reply"
    deadline = environment_deadline(os.environ)
    timeout = None if deadline is None else max(0., deadline - monotonic())
    with request.open("rb") as source, reply.open("xb") as sink:
        subprocess.run([str(program)], cwd=directory, stdin=source, stdout=sink, check=True, timeout=timeout)
    with reply.open(encoding="ascii") as stream:
        excluded = _verify(stream, str(occ_version), boxes, pair_factory(), gap)
    fingerprint.update(excluded)
    return RadialScreen(excluded, fingerprint.hexdigest())


def radial_screen(faces, boxes, pair_factory, gap):
    """A disabled or unavailable helper must leave the original OCC path intact."""
    program = os.environ.get("CAELAB_MESHER_RADIAL_BOUNDS")
    if not program:
        return None
    try:
        with TemporaryDirectory(prefix="caelab-mesher-assembly-radial-") as temp:
            return _screen(Path(program).expanduser(), faces, boxes, pair_factory, gap, Path(temp))
    except (InterruptedError, subprocess.TimeoutExpired):
        raise
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError,
            subprocess.CalledProcessError) as error:
        print(f"Radial screening unavailable. Using original CAD distances. {error}", flush=True)
        return None
