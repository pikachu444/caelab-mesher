"""Portable, array-backed pyramid-free candidates and owned native workers.

The desktop process never imports a CAD SDK. Opening a package reconstructs its
saved Tet seed and checks the actual MSH against every original CAD boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path, PureWindowsPath
import shutil
import sys
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import numpy as np

from ..errors import PrepError
from ..reconstruction.meshing_process import OwnedMeshingProcess, cancellable_iter, check_cancelled, current_cancellation
from ..adapters.pyramid_free_package import (FAMILIES, SOURCE_KIND, _STAGED_BYTES, _inspect,  # noqa: F401
                                             package_assets, worker_environment)
from .mesh_candidates import CellInventory, MeshCell, MeshNode, MeshPart, NativeMesh, _sha


@dataclass(frozen=True)
class PyramidFreeCandidate:
    folder: Path
    arrays: dict
    report: dict
    audit: dict
    assets: tuple
    solid_tag: int

    @property
    def mesh_uuid(self):
        digest = next(a.sha256 for a in self.assets if a.kind == "msh")
        return str(uuid5(NAMESPACE_URL, "rea-pyramid-free:" + digest))

    @property
    def part_uuid(self):
        return str(uuid5(UUID(self.mesh_uuid), f"CAD solid {self.solid_tag}"))

    @property
    def admissible(self):
        return self.audit.get("accepted") is True

    @property
    def element_count(self):
        return sum(len(self.arrays[name]) for _, name, _ in FAMILIES)

    def _parts_and_inventory(self):
        cancel = current_cancellation()
        ids = sorted(int(i) for _, name, _ in FAMILIES
                     for i in cancellable_iter(self.arrays[name + "_ids"], cancel))
        check_cancelled(cancel)
        parts = (MeshPart(self.part_uuid, 3, self.solid_tag, "CAD solid", tuple(ids)),)
        inventory = tuple(CellInventory(3, typ, title, 1, len(self.arrays[name]), "physical", True)
                          for typ, name, title in FAMILIES)
        inventory += tuple(CellInventory(2, typ, title, 1, len(self.arrays[name]), "boundary", True)
                           for typ, name, title in ((2, "triangles", "Triangle 3"), (3, "quads", "Quadrilateral 4")))
        return parts, inventory

    def to_native_mesh(self, *, length_unit=None):
        cancel = current_cancellation()
        check_cancelled(cancel)
        if length_unit not in (None, "mm"):
            raise PrepError("unit_mismatch", "This CAD mesh was generated in millimetres; relabeling is not a conversion.")
        if not self.admissible or package_assets(self.folder)[2] != self.assets:
            raise PrepError("candidate_changed", "Reopen the complete accepted candidate before adoption.")
        a = self.arrays
        from .mesh_adoption_resources import preflight_adoption
        preflight_adoption(len(a["points"]),
            ((a[name].shape[1], len(a[name]), int(typ == 6)) for typ, name, _ in FAMILIES))
        check_cancelled(cancel)
        owner = self.part_uuid
        nodes = []
        for index, (i, xyz) in enumerate(zip(a["node_ids"], a["points"])):
            if index % 4096 == 0:
                check_cancelled(cancel)
            nodes.append(MeshNode(int(i), tuple(map(float, xyz))))
        nodes = tuple(nodes)
        cells = []
        for typ, name, title in FAMILIES:
            for index, (i, row) in enumerate(zip(a[name + "_ids"], a[name])):
                if index % 4096 == 0:
                    check_cancelled(cancel)
                cells.append(MeshCell(int(i), 3, typ, title, 1, tuple(map(int, a["node_ids"][row])), owner))
        cells.sort(key=lambda cell: cell.id)
        check_cancelled(cancel)
        parts, inventory = self._parts_and_inventory()
        return NativeMesh(nodes, tuple(cells), parts, "mm", None, self.mesh_uuid, 3, inventory,
                          len(a["triangles"]) + len(a["quads"]), (), self.assets, SOURCE_KIND)

    def save(self, parent, cancel=None):
        cancel = current_cancellation(cancel)
        check_cancelled(cancel)
        if package_assets(self.folder)[2] != self.assets:
            raise PrepError("candidate_changed", "The source package changed before saving.")
        target = Path(parent).expanduser().resolve() / ("pyramid-free-" + uuid4().hex[:12])
        pending = target.with_name(target.name + ".pending")
        try:
            pending.mkdir(parents=True)
            files = [(Path(asset.path), asset.sha256) for asset in self.assets]
            required = {path.name for path, _ in files}
            files.extend((path, _sha(path)) for path in self.folder.iterdir()
                         if path.is_file() and not path.is_symlink() and path.name not in required)
            for source, digest in files:
                check_cancelled(cancel)
                shutil.copyfile(source, pending / source.name)
                if _sha(pending / source.name) != digest:
                    raise PrepError("candidate_changed", "An input changed while the package was being copied.")
            check_cancelled(cancel)
            pending.rename(target)
        finally:
            if pending.exists():
                shutil.rmtree(pending)
        return target


def load_pyramid_free_candidate(path, *, cancel=None, timeout=300.):
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    folder, report, assets = package_assets(path)
    arrays, audit, solid_tag = _inspect(folder, assets, cancel=cancel, timeout=timeout)
    return PyramidFreeCandidate(folder, arrays, report, audit, assets, solid_tag)


def generate_pyramid_free_candidate(source, parent, *, size_mm, cancel=None, timeout=300.,
                                    netgen_python=None, memory_limit_mib=3072, storage_mode="auto",
                                    boundary_tolerance_mm=0., generator="netgen", allow_two_face_template=False):
    if type(allow_two_face_template) is not bool or (allow_two_face_template and generator != "gmsh"):
        raise ValueError("Two-face compatibility replay requires the Gmsh generator")
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    if generator not in ("netgen", "gmsh") or (generator == "gmsh" and netgen_python is not None):
        raise ValueError("Choose a single supported Tet generator")
    automatic = generator == "gmsh" and size_mm is None
    if ((not automatic and (size_mm is None or not math.isfinite(size_mm) or size_mm <= 0))
            or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("Mesh size and computation time limit must be finite and positive.")
    if storage_mode not in {"auto", "native", "stream"}:
        raise ValueError("Expected auto, native or stream storage.")
    if not math.isfinite(boundary_tolerance_mm) or boundary_tolerance_mm < 0:
        raise ValueError("Boundary tolerance must be finite and nonnegative.")
    source = Path(source).expanduser().resolve()
    if source.suffix.lower() not in (".step", ".stp", ".brep") or not source.is_file():
        raise ValueError("Choose a STEP or BREP file containing one closed solid.")
    parent = Path(parent).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / ("pyramid-free-" + uuid4().hex[:12])
    command = [sys.executable, "-u", "-X", "faulthandler", "-m", "caelab_mesher.adapters.pyramid_free_worker",
               str(source), str(output),
               "--storage-mode", storage_mode, "--boundary-tolerance-mm", str(boundary_tolerance_mm)]
    if allow_two_face_template:
        command.append("--allow-two-face-template")
    if generator == "netgen":
        command.extend(("--netgen-size-mm", str(size_mm), "--seed-timeout", str(timeout * .75)))
    elif not automatic:
        command.extend(("--gmsh-size-mm", str(size_mm)))
    if netgen_python is not None:
        command.extend(("--netgen-python", str(netgen_python)))
    return _generate(command, output, timeout, cancel, memory_limit_mib)


def generate_graded_candidate(source, parent, *, size_mm, feedback_bands, boundary_tolerance_mm=0.,
                              ruled=False, cancel=None, timeout=300., memory_limit_mib=3072,
                              allow_ruled_template=False):
    """Run iterative sizing in isolated workers and reuse input-bound stages after interruption."""
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    from ..adapters.industrial.pipeline import require_ruled_opt_in
    require_ruled_opt_in(ruled, allow_ruled_template)
    source, parent = (Path(p).expanduser().resolve() for p in (source, parent))
    if not source.is_file() or source.suffix.lower() not in (".stp", ".step", ".brep"):
        raise ValueError("Select an original STEP or BREP.")
    if (not math.isfinite(size_mm) or not 0 <= boundary_tolerance_mm < size_mm
            or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("Use a positive size and time limit with a nonnegative tolerance below the size.")
    if ruled and (source.suffix.lower() == ".brep" or not 0 < boundary_tolerance_mm <= .025):
        raise ValueError("Ruled correction requires original STEP and a positive tolerance up to 0.025 mm.")
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / ("pyramid-free-" + uuid4().hex[:12])
    command = [sys.executable, "-u", "-X", "faulthandler", "-m", "caelab_mesher.adapters.industrial.pipeline",
               str(source), str(output), "--size", str(size_mm), "--tolerance", str(boundary_tolerance_mm)]
    for low, high in feedback_bands:
        if not 0 < low <= high <= size_mm:
            raise ValueError("Use positive ordered feedback pitches within the requested maximum size.")
        command.extend(["--band", str(low), str(high)])
    if ruled:
        command.extend(("--ruled", "--allow-ruled-template"))
    return _generate(command, output, timeout, cancel, memory_limit_mib)


def subdivide_pyramid_free_seed(source, seed, parent, *, timeout=300., cancel=None, memory_limit_mib=3072):
    """Subdivide an existing source-bound Tet4 seed, retaining any repair provenance."""
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("The computation time limit must be finite and positive.")
    source, seed, parent = (Path(path).expanduser().resolve() for path in (source, seed, parent))
    if source.suffix.lower() not in (".step", ".stp", ".brep") or not source.is_file():
        raise ValueError("Choose the original CAD reference of the checkpoint.")
    if seed.suffix.lower() not in (".msh", ".npz") or not seed.is_file():
        raise ValueError("Choose a source-bound Tet4 MSH or NPZ checkpoint.")
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / ("pyramid-free-" + uuid4().hex[:12])
    command = [sys.executable, "-u", "-X", "faulthandler", "-m", "caelab_mesher.adapters.pyramid_free_stages",
               str(output), "--from-seed", str(seed), "--reference-cad", str(source)]
    return _generate(command, output, timeout, cancel, memory_limit_mib)


def _generate(command, output, timeout, cancel, memory_limit_mib):
    with TemporaryDirectory(prefix="caelab-mesher-pyramid-preview-") as temp:
        preview = Path(temp)
        command.extend(("--preview-output", str(preview)))
        try:
            result = OwnedMeshingProcess(command, env=worker_environment(memory_limit_mib=memory_limit_mib, timeout=timeout),
                                         cancel=cancel, timeout=timeout).run(log_path=output.parent / (output.name + ".log"))
        except Exception as error:
            # Completed CAD/Tet stages intentionally survive cancellation or a
            # timeout. The next invocation can reopen them without repeating work.
            if isinstance(error, InterruptedError):
                raise
            raise PrepError("pyramid_free_worker", "Meshing stopped; completed stages are retained.",
                            {"folder": str(output), "reason": str(error)}) from error
        report_path = output / "report.json"
        report = json.loads(report_path.read_text(encoding="utf8")) if report_path.is_file() else {}
        if result.returncode or report.get("accepted") is not True:
            reason = report.get("error") or "Meshing did not produce an accepted mesh."
            raise PrepError("mesh_quality", reason, {"folder": str(output), "stage": report.get("stage"),
                                                    "log": str(output.with_suffix(".log"))})
        if report.get("storage_backend") == "chunked_msh41":
            # The owned generation process already inspected every saved byte
            # and native cell. Its private transfer avoids immediately repeating
            # that expensive inspection; future saved-package opens recheck it.
            folder, report, assets = package_assets(output)
            reply = json.loads((preview / "result.json").read_text(encoding="utf8"))
            path = preview / "mesh.npz"
            if (reply.get("ok") is not True or reply.get("mesh_sha256") != report.get("mesh_sha256")
                    or reply.get("compact_sha256") != _sha(path) or reply["audit"]["quality"] != report["quality"]):
                raise PrepError("candidate_changed", "The generated mesh transfer is incomplete or changed.")
            check_cancelled(cancel)
            with np.load(path, allow_pickle=False) as data:
                arrays = {key: data[key] for key in data.files}
            for array in arrays.values():
                array.setflags(write=False)
            if _sha(path) != reply["compact_sha256"] or package_assets(folder)[2] != assets:
                raise PrepError("candidate_changed", "The generated mesh changed during preview transfer.")
            check_cancelled(cancel)
            return PyramidFreeCandidate(folder, arrays, report, reply["audit"], assets, int(reply["solid_tag"]))
    return load_pyramid_free_candidate(output, cancel=cancel, timeout=timeout)


def read_native_admission(native, *, solver_gate=None, solver_selection=None):
    cancel = current_cancellation()
    check_cancelled(cancel)
    from .generated_admission import GeneratedSolidAdmission
    if solver_gate is not None:
        solver_gate(native, solver_selection=solver_selection)
    manifests = [a for a in native.assets if a.kind == "pyramid_free_report"]
    if len(manifests) != 1:
        raise PrepError("invalid_native_mesh", "A complete pyramid-free package is required.")
    c = load_pyramid_free_candidate(manifests[0].path)
    a = c.arrays
    parts, inventory = c._parts_and_inventory()
    if (native.assets != c.assets or native.groups or native.source_kind != SOURCE_KIND or native.dimension != 3
            or native.geometry_resource_uuid is not None or native.mesh_uuid != c.mesh_uuid or native.length_unit != "mm"
            or native.parts != parts or native.inventory != inventory or native.unused_node_ids
            or native.omitted_boundary_cells != len(a["triangles"]) + len(a["quads"])
            or len(native.nodes) != len(a["points"]) or len(native.elements) != c.element_count):
        raise PrepError("invalid_native_mesh", "Native ownership or inventory differs from its saved mesh.")
    for index, (node, i, xyz) in enumerate(zip(native.nodes, a["node_ids"], a["points"])):
        if index % 4096 == 0:
            check_cancelled(cancel)
        if node != MeshNode(int(i), tuple(map(float, xyz))):
            raise PrepError("invalid_native_mesh", "Native coordinates differ from the saved candidate.")
    # Compare without allocating a second million-element Python object graph.
    by_id = {cell.id: cell for cell in cancellable_iter(native.elements, cancel)}
    if len(by_id) != c.element_count:
        raise PrepError("invalid_native_mesh", "Duplicate native element IDs.")
    owner = c.part_uuid
    for typ, name, title in FAMILIES:
        for index, (i, row) in enumerate(zip(a[name + "_ids"], a[name])):
            if index % 4096 == 0:
                check_cancelled(cancel)
            expected = MeshCell(int(i), 3, typ, title, 1, tuple(map(int, a["node_ids"][row])), owner)
            if by_id.get(int(i)) != expected:
                raise PrepError("invalid_native_mesh", "Native connectivity differs from the saved candidate.")
    volumes = {c.solid_tag: sum(q["volume"] for q in c.audit["quality"].values())}
    original = c.report.get("source_original_path")
    origins = c.report.get("original_input_paths", [original] if original is not None else [])
    if (not isinstance(origins, list) or any(not isinstance(path, str) or not path.strip()
            or not (Path(path).is_absolute() or PureWindowsPath(path).is_absolute()) for path in origins)
            or original is not None and (not isinstance(original, str) or original not in origins)):
        raise PrepError("invalid_native_mesh", "Original pyramid-free input paths are incomplete or invalid.")
    return GeneratedSolidAdmission(native, .025, .08, volumes, original,
                                   tuple(dict.fromkeys([*(asset.path for asset in c.assets), *origins])))


def validate_native_coordinates(admission, coordinates):
    manifest = next(a.path for a in admission.mesh.assets if a.kind == "pyramid_free_report")
    folder, _, assets = package_assets(manifest)
    if (set(coordinates) != {n.id for n in admission.mesh.nodes}
            or any(len(row) != 3 or not all(map(math.isfinite, row)) for row in coordinates.values())):
        raise PrepError("native_precision", "Native coordinates are incomplete or nonfinite.")
    values = np.array([coordinates[n.id] for n in admission.mesh.nodes], dtype=float)
    audit = _inspect(folder, assets, coordinates=values)
    actual = sum(q["volume"] for q in audit["quality"].values())
    if not audit["accepted"] or not math.isclose(actual, sum(admission.volumes.values()), rel_tol=1e-9):
        raise PrepError("native_precision", "Native coordinate rounding changed the mesh quality or volume.")
    return audit


def _check_export_rounding(fresh, encoded, cancel, timeout):
    """Keep CAD and incidence checks from this export only, never the preview."""
    original = fresh.audit["quality"]
    path = fresh.folder / "mesh.msh"
    if fresh.report.get("storage_backend") == "chunked_msh41" and path.stat().st_size >= _STAGED_BYTES:
        from ..adapters.pyramid_free_stream import coordinate_digest

        mesh_sha = next(a.sha256 for a in fresh.assets if a.kind == "msh")
        with TemporaryDirectory(prefix="caelab-mesher-ccx-precision-") as temp:
            transfer = Path(temp)
            np.save(transfer / "coordinates.npy", encoded, allow_pickle=False)
            cmd = [sys.executable, "-u", "-X", "faulthandler", "-m",
                   "caelab_mesher.adapters.pyramid_free_rounding", str(path), temp, mesh_sha,
                   coordinate_digest(encoded)]
            result = OwnedMeshingProcess(cmd, env=worker_environment(timeout=timeout),
                                         cancel=cancel, timeout=timeout).run()
            check_cancelled(cancel)
            reply = transfer / "rounded.json"
            if result.returncode or not reply.is_file():
                raise PrepError("native_precision", "Solver coordinate audit failed.",
                                {"reason": result.stdout[-2000:]})
            quality = json.loads(reply.read_text(encoding="utf8"))
        if (quality.keys() != original.keys() or any(
                row["count"] != original[name]["count"] or row["accepted"] is not True
                for name, row in quality.items())):
            raise PrepError("native_precision", "CalculiX field rounding failed the native cell checks.")
        total = sum(q["volume"] for q in quality.values())
        if not (0. < total and abs(total / fresh.audit["cad_volume"] - 1.) <= .03):
            raise PrepError("native_precision", "CalculiX field rounding failed the CAD volume check.")
    else:
        rounded = _inspect(fresh.folder, fresh.assets, cancel=cancel, coordinates=encoded, timeout=timeout)
        total = sum(q["volume"] for q in rounded["quality"].values())
    volume = sum(q["volume"] for q in original.values())
    if not math.isclose(total, volume, rel_tol=1e-9):
        raise PrepError("native_precision", "CalculiX field rounding changed the mesh volume.")


def write_calculix_include(candidate, destination, *, cancel=None, length_unit="mm", timeout=300.):
    """Stream every native C3D4/C3D8/C3D6 without building a Python cell graph."""
    from ..adapters.calculix_blocks import ccx_element_block, ccx_node_block
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    # Check the same assets we inspect and export, even when files are replaced
    # between opening the preview and starting this operation.
    folder, report, assets = package_assets(candidate.folder)
    if assets != candidate.assets:
        raise PrepError("candidate_changed", "The saved candidate changed before export.")
    arrays, audit, solid_tag = _inspect(folder, assets, cancel=cancel, timeout=timeout)
    c = PyramidFreeCandidate(folder, arrays, report, audit, assets, solid_tag)
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new output file: {destination}")
    if any(destination == Path(a.path).resolve() for a in c.assets):
        raise PrepError("original_source_required", "The mesh export cannot replace an input file.")
    if length_unit not in ("mm", "um"):
        raise ValueError("Expected mm or um coordinates")
    factor = 1000. if length_unit == "um" else 1.
    points = c.arrays["points"]
    encoded = np.empty_like(points)
    pending = destination.with_name(destination.name + "." + uuid4().hex[:12] + ".pending")
    try:
        with pending.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(f"** caelab-mesher pyramid-free CAD mesh; coordinates in {length_unit}\n"
                         "** Mesh include: assign material, solid section, loads and analysis step separately.\n*NODE\n")
            # Format each field once. The exact tokens written to the private
            # file also supply the coordinates for the second native inspection.
            node_ids = c.arrays["node_ids"]
            for start in range(0, len(points), 4096):
                check_cancelled(cancel)
                part = slice(start, start + 4096)
                text, encoded[part] = ccx_node_block(node_ids[part], points[part] * factor, spaces=True)
                stream.write(text)
            encoded /= factor
            check_cancelled(cancel)
            if not np.array_equal(encoded, points):
                _check_export_rounding(c, encoded, cancel, timeout)
            del encoded
            for typ, name, _ in FAMILIES:
                keyword = {4: "C3D4", 5: "C3D8", 6: "C3D6"}[typ]
                stream.write(f"*ELEMENT, TYPE={keyword}, ELSET=PART_1\n")
                for start in range(0, len(c.arrays[name]), 4096):
                    check_cancelled(cancel)
                    part = slice(start, start + 4096)
                    stream.write(ccx_element_block(c.arrays[name + "_ids"][part],
                                                   node_ids[c.arrays[name][part]], spaces=True))
            stream.flush()
            os.fsync(stream.fileno())
        check_cancelled(cancel)
        if package_assets(c.folder)[2] != c.assets:
            raise PrepError("candidate_changed", "The saved package changed during export.")
        os.link(pending, destination)  # Atomic no-overwrite publication.
    finally:
        pending.unlink(missing_ok=True)
    return destination
