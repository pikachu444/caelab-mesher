"""Reuse an unadjusted Tet4 seed only between identical, rigidly placed BREP solids."""
from __future__ import annotations

from hashlib import sha256
import math
import os
from pathlib import Path
import re
import subprocess
from time import monotonic

import numpy as np

from .pyramid_free_package import package_assets
from ..reconstruction.worker_limits import environment_deadline
from .gmsh_assembly_map import _EDGE_T, _FACE_UV
from .gmsh_volume_reference import PROGRAM, read_receipt, verify_assembly
from .pyramid_free_provenance import digest, read_seed_geometry_provenance, validate_seed_source


def candidate_key(source):
    """Cheap scheduling hint only. Internal locations can differ even for matching keys."""
    with Path(source).open("rb") as stream:
        for line in stream:
            if line.startswith(b"Curve2ds "):
                value = sha256(line)
                tail = b""
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    data = tail + block
                    value.update(data[:-128])
                    tail = data[-128:]
                # The root's location index can differ, including zero for an
                # instance already at the origin. Retain its orientation.
                value.update(re.sub(rb"(\n[+-]1\s+)\d+\s*\Z", rb"\1", tail))
                return value.hexdigest()
    return None


def _placement(source, target):
    program = Path(os.environ.get(PROGRAM, "")).expanduser()
    if not program.is_absolute() or not program.is_file():
        raise ValueError(f"Set {PROGRAM} to the OCCT placement checker")
    deadline = environment_deadline(os.environ)
    result = subprocess.run([str(program), "--placement", str(source), str(target)],
                            capture_output=True, text=True, check=True,
                            timeout=None if deadline is None else max(0., deadline-monotonic()))
    header, *lines = result.stdout.splitlines()
    schema, kernel = header.split()
    transform = np.array([list(map(float, line.split())) for line in lines])
    if schema != "placement-1" or transform.shape != (3, 4) or not np.isfinite(transform).all():
        raise ValueError("Invalid OCCT placement response")
    rotation = transform[:, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-12, rtol=0)
            or not math.isclose(np.linalg.det(rotation), 1., abs_tol=1e-12, rel_tol=0)):
        raise ValueError("Expected a rigid rotation without reflection")
    return transform, kernel


def _unadjusted_seed(folder, size, tolerance, version):
    from .pyramid_free_assembly import _check_geometry

    folder, report, assets = package_assets(folder)
    source = folder / report["source_cad"]
    seed = folder / report["seed_checkpoint"]
    if (source.suffix.lower() != ".brep" or seed.suffix.lower() != ".msh"
            or report.get("seed") != "Gmsh Delaunay" or report.get("gmsh") != version
            or report.get("gmsh_automatic_size") is not False or report.get("gmsh_size_mm") != size
            or report.get("requested_boundary_tolerance_mm") != tolerance
            or report.get("sha256") != digest(source) or report.get("stage") != "complete"
            or report.get("mesh_sha256") != next(a.sha256 for a in assets if a.kind == "msh")
            or report.get("seed_source_binding") != validate_seed_source(seed, source)):
        raise ValueError("Expected a matching accepted direct Gmsh package")
    geometry = _check_geometry(report, seed, report["sha256"], tolerance)
    receipt = verify_assembly(source, seed, report)
    if geometry is not None:
        seed = folder / "seed-before-tolerance.msh"
        if (seed.resolve().parent != folder or geometry.get("source_binding") != validate_seed_source(seed, source)
                or read_receipt(seed) != receipt):
            raise ValueError("Missing or changed unadjusted seed for the donor placement")
    if read_seed_geometry_provenance(seed) is not None:
        raise ValueError("A moved boundary cannot become an original seed")
    return source, seed, report


def _incidence(model):
    return {(d, t): tuple(model.getBoundary([(d, t)], combined=False, oriented=True)) if d else ()
            for d, t in model.getEntities()}


def _cad(gmsh, path):
    gmsh.clear()
    model = gmsh.model
    model.add("seed")
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
    model.occ.importShapes(str(path))
    model.occ.synchronize()
    solid, = model.getEntities(3)
    points, mass = {}, {}
    for d, tag in model.getEntities():
        if d:
            mass[d, tag] = model.occ.getMass(d, tag)
        if d == 3:
            continue
        parameters = []
        if d:
            lo, hi = model.getParametrizationBounds(d, tag)
            parameters = (lo + (hi - lo) * (_EDGE_T if d == 1 else _FACE_UV)).ravel()
        points[d, tag] = model.getValue(d, tag, parameters).reshape(-1, 3)
    return _incidence(model), points, mass, mass[solid]


def reuse(gmsh, target, folder, size, tolerance, state):
    """Attach the donor's pre-repair connectivity to a fresh target OCCT model."""
    source, seed, report = _unadjusted_seed(folder, size, tolerance, gmsh.__version__)
    hashes = [digest(p) for p in (source, target, seed)]
    original = report.get("geometry_provenance", {}).get("source_binding", report["seed_source_binding"])
    if hashes[0] != original["cad_sha256"] or hashes[2] != original["seed_sha256"]:
        raise ValueError("The donor seed or BREP changed during verification")
    key = candidate_key(source)
    if not key or key != candidate_key(target):
        raise ValueError("Original BREP geometry and topology records differ")
    transform, kernel = _placement(source, target)

    def move(points):
        return points @ transform[:, :3].T + transform[:, 3]

    model = gmsh.model
    mesh = model.mesh
    links, donor, masses, _ = _cad(gmsh, source)
    gmsh.clear()
    gmsh.open(str(seed))
    if _incidence(model) != links:
        raise ValueError("Donor seed and BREP have different entity incidence")
    blocks = {}
    for d, tag in links:
        ids, coordinates, _ = mesh.getNodes(d, tag)
        elements = mesh.getElements(d, tag)
        if list(elements[0]) != [(15, 1, 2, 4)[d]]:
            raise ValueError("Expected a complete linear mesh on every donor entity")
        blocks[d, tag] = ids, move(coordinates.reshape(-1, 3)), elements
    actual, points, measured, volume = _cad(gmsh, target)
    if actual != links or any(not math.isclose(v, measured[k], rel_tol=1e-9, abs_tol=1e-10)
                              for k, v in masses.items()):
        raise ValueError("Target BREP incidence, length, area or volume differs")
    worst = 0.
    for key, original in donor.items():
        if not np.allclose(move(original), points[key], rtol=0., atol=1e-8):
            raise ValueError("Placed vertices, curve or surface samples differ")
        worst = max(worst, float(np.linalg.norm(move(original)-points[key], axis=1).max()))
    distances = {1: [], 2: []}
    for (d, tag), (ids, xyz, elements) in blocks.items():
        if not np.isfinite(xyz).all():
            raise ValueError("Invalid donor coordinates")
        if d == 0:
            if len(ids) != 1 or not np.allclose(xyz, points[d, tag], rtol=0., atol=1e-8):
                raise ValueError("Donor vertex differs from the target BREP")
            xyz = points[d, tag]
        elif d in distances and len(ids):
            # Query the trimmed target itself, independently of UV surface samples.
            for row in np.unique(np.linspace(0, len(ids)-1, 3, dtype=int)):
                node = model.occ.addPoint(*xyz[row])
                try:
                    distance = model.occ.getDistance(0, node, d, tag)[0]
                    if not 0. <= distance <= 1.e-7:
                        raise ValueError("Transformed donor node misses its original target curve or face")
                    distances[d].append(distance)
                finally:
                    model.occ.remove([(0, node)])
        mesh.addNodes(d, tag, ids, xyz.ravel())
        mesh.addElements(d, tag, *elements)
    if hashes != [digest(p) for p in (source, target, seed)] or hashes[0] != report["sha256"]:
        raise ValueError("A placement input changed during reuse")
    state.update(donor_sha256=hashes[0], target_sha256=hashes[1], unadjusted_seed_sha256=hashes[2],
                 transform=transform.tolist(), occt=kernel, max_sample_error_mm=worst,
                 samples_by_dimension={str(d): len(v) for d, v in distances.items()},
                 maximum_distance_mm={str(d): max(v, default=None) for d, v in distances.items()},
                 target_area_mm2=sum(v for (d, _), v in measured.items() if d == 2), applied=True)
    return volume
