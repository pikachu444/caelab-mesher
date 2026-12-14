"""Checkpoint ownership and CAD surface integrity shared by the volume workers."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def atomic_json(path, value):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    with pending.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    if os.name == "nt":
        return
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load_json(path):
    return json.loads(Path(path).read_text())


@contextmanager
def work_lock(work):
    """Use kernel-managed locks so a terminated worker releases ownership."""
    if os.name == "nt":
        from filelock import FileLock, Timeout
        lock = FileLock(work / "OWNER.lock", timeout=0)
        try:
            lock.acquire()
        except Timeout as error:
            raise RuntimeError("Another process owns this surface checkpoint folder") from error
        try:
            yield
        finally:
            lock.release()
        return
    import fcntl
    with (work / "OWNER.lock").open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process owns this surface checkpoint folder") from error
        try:
            stream.seek(0); stream.truncate(); stream.write(str(os.getpid()) + "\n"); stream.flush()
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def canonical_cells(node_keys, cells, *, cyclic=False):
    """Coordinate/classification identity permits renumbering, never reversal."""
    import numpy as np
    points = node_keys[cells]
    if cyclic and len(points):
        first = np.lexsort(tuple(points[:, :, i] for i in range(points.shape[2]-1, -1, -1)), axis=1)[:, 0]
        indices = (first[:, None] + np.arange(cells.shape[1])) % cells.shape[1]
        points = np.take_along_axis(points, indices[:, :, None], axis=1)
    rows = points.reshape(len(cells), cells.shape[1] * node_keys.shape[1])
    if len(rows):
        rows = rows[np.lexsort(rows.T[::-1])]
    return np.ascontiguousarray(rows, dtype="<f8")


def fingerprints(model):
    """Record all linear mesh ownership and oriented connectivity, tag-free."""
    import numpy as np
    tags, xyz, _ = model.mesh.getNodes(returnParametricCoord=False)
    order = np.argsort(tags)
    tags = tags[order]
    xyz = np.asarray(xyz).reshape(-1, 3)[order]
    if not np.isfinite(xyz).all() or len(np.unique(tags)) != len(tags):
        raise ValueError("Invalid mesh node coordinates or repeated node tags")
    keys = np.empty((len(tags), 5), dtype=np.float64)
    keys[:, :2] = -1
    keys[:, 2:] = xyz
    node_hashes = {}
    for dim in range(4):
        for _, owner in model.getEntities(dim):
            owned, coords, parameters = model.mesh.getNodes(dim, owner, returnParametricCoord=True)
            locations = np.searchsorted(tags, owned)
            if len(owned) and (locations.max() >= len(tags) or not np.array_equal(tags[locations], owned)):
                raise ValueError("Owned mesh nodes have no global node identity")
            if len(owned) and np.any(keys[locations, 0] != -1):
                raise ValueError("A mesh node is classified on multiple CAD entities")
            keys[locations, :2] = (dim, owner)
            rows = np.asarray(coords).reshape(-1, 3)
            if not np.array_equal(rows, xyz[locations]):
                raise ValueError("Owned node coordinates differ from the global node coordinates")
            permutation = np.arange(len(rows))
            if len(rows):
                permutation = np.lexsort(rows.T[::-1])
                rows = rows[permutation]
            if len(rows) > 1 and np.any(np.all(rows[1:] == rows[:-1], axis=1)):
                raise ValueError("Distinct mesh nodes share a CAD owner and coordinate identity")
            parameters = np.asarray(parameters, dtype=np.float64)
            if not np.isfinite(parameters).all():
                raise ValueError("Non-finite native node parameters")
            layout = "absent"
            if len(parameters):
                if dim == 0 or len(parameters) != dim * len(owned):
                    raise ValueError("Incomplete native node parameter array")
                parameters = parameters.reshape(len(owned), dim)[permutation]
                layout = f"{dim}d"
            node_hashes[f"{dim}:{owner}"] = dict(count=len(owned), sha256=sha256(
                np.ascontiguousarray(rows, dtype="<f8").tobytes()).hexdigest(),
                parametric_layout=layout, parametric_count=int(parameters.size),
                parametric_sha256=sha256(np.ascontiguousarray(parameters, dtype="<f8").tobytes()).hexdigest())
    if np.any(keys[:, 0] < 0):
        raise ValueError("Unclassified mesh nodes cannot be resumed safely")
    result = dict(nodes=len(tags), vertices={}, curves={}, faces={})
    for dim, section, allowed, width in ((0, "vertices", 15, 1), (1, "curves", 1, 2), (2, "faces", 2, 3)):
        for _, owner in model.getEntities(dim):
            types, element_tags, flat = model.mesh.getElements(dim, owner)
            if any(int(kind) != allowed and len(ids) for kind, ids in zip(types, element_tags)):
                raise ValueError("Only Point1, Line2 and Tri3 checkpoints are supported")
            pieces = [np.asarray(nodes, dtype=np.uint64) for kind, nodes in zip(types, flat) if int(kind) == allowed]
            raw = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.uint64)
            locations = np.searchsorted(tags, raw)
            if len(raw) and (locations.max() >= len(tags) or not np.array_equal(tags[locations], raw)):
                raise ValueError("Element references a missing node")
            cells = locations.reshape(-1, width)
            canonical = canonical_cells(keys, cells, cyclic=(dim == 2))
            result[section][str(owner)] = dict(elements=len(cells),
                connectivity_sha256=sha256(canonical.tobytes()).hexdigest(),
                owned_nodes=node_hashes[f"{dim}:{owner}"])
    if any(len(ids) for ids in model.mesh.getElements(3)[1]):
        raise ValueError("Do not resume surfaces underneath existing volume cells")
    return result


def check_preserved(baseline, before, after, selected):
    if after["vertices"] != baseline["vertices"] or after["curves"] != baseline["curves"]:
        raise ValueError("Native surface generation changed original owned 0D/1D data")
    selected = {str(tag) for tag in selected}
    if set(after["faces"]) != set(before["faces"]):
        raise ValueError("CAD face ownership inventory changed")
    for tag in before["faces"]:
        if tag not in selected and after["faces"][tag] != before["faces"][tag]:
            raise ValueError(f"Native generation changed an unselected owned oriented face: {tag}")
    if any(after["faces"][tag]["elements"] == 0 for tag in selected):
        raise ValueError("The native batch left a selected face without triangles")


def face_boundary_status(triangles, signed_curve_lines, *, triangle_coordinates=None):
    """Check complete Tri3 perimeter against CAD wires; opposite seams cancel.

    A whole face may have either orientation relative to its CAD wire. This
    check records that sign and requires consistent interior cancellation; it
    does not claim global solid-outward orientation or geometric injectivity.
    """
    import numpy as np
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if not len(triangles):
        return dict(complete=False, reason="empty_face", triangles=0)
    if np.any(np.diff(np.sort(triangles, axis=1), axis=1) == 0):
        return dict(complete=False, reason="repeated_triangle_node", triangles=len(triangles))
    if triangle_coordinates is not None:
        points = np.asarray(triangle_coordinates, dtype=np.float64)
        if points.shape != (len(triangles), 3, 3) or not np.isfinite(points).all():
            return dict(complete=False, reason="invalid_triangle_coordinates", triangles=len(triangles))
        cross = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
        if not np.isfinite(cross).all() or np.any(np.max(np.abs(cross), axis=1) == 0):
            return dict(complete=False, reason="zero_or_nonfinite_physical_triangle_area", triangles=len(triangles))
    if len(np.unique(np.sort(triangles, axis=1), axis=0)) != len(triangles):
        return dict(complete=False, reason="duplicate_triangle", triangles=len(triangles))

    def balance(edges):
        edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        keys, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0,
                                          return_inverse=True, return_counts=True)
        winding = np.bincount(inverse, weights=np.where(edges[:, 0] < edges[:, 1], 1, -1), minlength=len(keys)).astype(np.int64)
        return keys, counts, winding

    edges = triangles[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2)
    keys, counts, winding = balance(edges)
    if np.any(counts > 2) or np.any((counts == 2) & (winding != 0)):
        return dict(complete=False, reason="nonmanifold_or_inconsistent_interior_edge", triangles=len(triangles))
    actual_keys, actual_signs = keys[winding != 0], winding[winding != 0]
    pieces = []
    for lines, sign in signed_curve_lines:
        lines = np.asarray(lines, dtype=np.int64).reshape(-1, 2)
        # Collapsed source edges contribute no one-dimensional perimeter.
        lines = lines[lines[:, 0] != lines[:, 1]]
        pieces.append(lines if sign > 0 else lines[:, ::-1])
    expected = np.concatenate(pieces) if pieces else np.empty((0, 2), dtype=np.int64)
    expected_keys, _, expected_signs = balance(expected)
    keep = expected_signs != 0
    expected_keys, expected_signs = expected_keys[keep], expected_signs[keep]
    if np.any(np.abs(expected_signs) != 1):
        return dict(complete=False, reason="repeated_or_inconsistent_CAD_wire", triangles=len(triangles))
    if not np.array_equal(actual_keys, expected_keys):
        return dict(complete=False, reason="triangle_perimeter_does_not_match_CAD_curves", triangles=len(triangles),
                    triangle_boundary_edges=len(actual_keys), expected_boundary_edges=len(expected_keys))
    if np.array_equal(actual_signs, expected_signs):
        orientation = 1
    elif np.array_equal(actual_signs, -expected_signs):
        orientation = -1
    else:
        return dict(complete=False, reason="inconsistent_CAD_wire_orientation", triangles=len(triangles))
    return dict(complete=True, reason="complete_topological_face_perimeter", triangles=len(triangles),
                boundary_edges=len(actual_keys), orientation_relative_to_CAD_wire=orientation)


def native_face_completion(model, faces):
    import numpy as np
    node_tags, coordinates, _ = model.mesh.getNodes(returnParametricCoord=False)
    order = np.argsort(node_tags)
    node_tags = node_tags[order]
    coordinates = np.asarray(coordinates).reshape(-1, 3)[order]
    result = {}
    for face in faces:
        _, triangles = model.mesh.getElementsByType(2, int(face))
        triangles = np.asarray(triangles).reshape(-1, 3)
        lines = []
        for dim, signed_curve in model.getBoundary([(2, int(face))], combined=False, oriented=True):
            if dim != 1:
                raise ValueError("Unexpected non-curve boundary of CAD face")
            _, connectivity = model.mesh.getElementsByType(1, abs(signed_curve))
            lines.append((connectivity, 1 if signed_curve > 0 else -1))
        locations = np.searchsorted(node_tags, triangles)
        if len(triangles) and (locations.max() >= len(node_tags) or not np.array_equal(node_tags[locations], triangles)):
            raise ValueError("Face completeness audit found a missing mesh node")
        result[str(face)] = face_boundary_status(triangles, lines, triangle_coordinates=coordinates[locations])
    return result


def configure_limits(seconds):
    # Called only by the disposable CLI, before importing NumPy or Gmsh.
    if not math.isfinite(seconds) or not 0 < seconds <= 240:
        raise ValueError("Worker seconds must be in (0, 240]")
    from caelab_mesher.reconstruction.worker_limits import arm_worker_limits, with_worker_deadline
    environment = with_worker_deadline(os.environ, seconds)
    memory = int(environment.get("CAELAB_MESHER_MEMORY_LIMIT_MIB", "3072"))
    if memory <= 0:
        raise ValueError("Inherited memory limit must be positive MiB")
    environment["CAELAB_MESHER_MEMORY_LIMIT_MIB"] = str(min(memory, 3072))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    os.environ.update(environment)
    arm_worker_limits()
