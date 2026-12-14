"""Saved pyramid-free package bindings shared by workers and the application.

Opening a package verifies that the report, CAD source, Tet seed and MSH are
kept together with their recorded SHA-256 digests. Inspection of the MSH runs
in an owned worker process so the caller never imports a CAD SDK.
"""
from __future__ import annotations

import json
import os
from pathlib import Path, PureWindowsPath
import sys
from tempfile import TemporaryDirectory

import numpy as np

from ..assets import AssetDigest, sha256_file as _sha
from ..errors import PrepError
from ..reconstruction.meshing_process import OwnedMeshingProcess, check_cancelled, current_cancellation
from ..reconstruction.worker_limits import with_worker_deadline


SOURCE_KIND = "pyramid_free"
FAMILIES = ((4, "tetrahedra", "Tetrahedron 4"), (5, "hexahedra", "Hexahedron 8"),
            (6, "wedges", "Prism 6"))


def package_assets(path):
    folder = Path(path).expanduser().resolve()
    if folder.is_file():
        folder = folder.parent
    report_path = folder / "report.json"
    report = json.loads(report_path.read_text(encoding="utf8"))
    if report.get("accepted") is not True or report.get("method") != "ordered-simplex-thirding":
        raise PrepError("invalid_candidate", "Select a completed, accepted pyramid-free mesh package.")
    assets = [AssetDigest("pyramid_free_report", str(report_path), _sha(report_path))]
    for role, name in (("msh", "mesh.msh"), ("source", report.get("source_cad")),
                       ("seed", report.get("seed_checkpoint"))):
        if (not isinstance(name, str) or Path(name).name != name or PureWindowsPath(name).name != name
                or (folder / name).resolve().parent != folder):
            raise PrepError("invalid_candidate", "The complete saved CAD, Tet seed and MSH must remain together.")
        item = folder / name
        assets.append(AssetDigest(role, str(item), _sha(item)))
    by_role = {a.kind: a for a in assets}
    source_hash = report.get("reference_cad", {}).get("sha256", report.get("sha256"))
    if (by_role["seed"].sha256 != report.get("seed_checkpoint_sha256")
            or by_role["source"].sha256 != source_hash
            or report.get("mesh_sha256", by_role["msh"].sha256) != by_role["msh"].sha256):
        raise PrepError("candidate_changed", "A saved pyramid-free input or mesh changed.")
    return folder, report, tuple(assets)


def worker_environment(*, memory_limit_mib=3072, timeout=None):
    if type(memory_limit_mib) is not int or memory_limit_mib < 256:
        raise ValueError("The meshing memory limit must be an integer of at least 256 MiB.")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH"))))
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", CAELAB_MESHER_MEMORY_LIMIT_MIB=str(memory_limit_mib))
    return with_worker_deadline(env, timeout)


_STAGED_BYTES = 128 * 1024**2


def _inspect(folder, assets, *, cancel=None, timeout=300., coordinates=None):
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    with TemporaryDirectory(prefix="caelab-mesher-pyramid-free-") as temp:
        temporary = Path(temp)
        command = [sys.executable, "-u", "-X", "faulthandler", "-m",
                   "caelab_mesher.adapters.pyramid_free_archive", str(folder), str(temporary)]
        if (folder / "mesh.msh").stat().st_size >= _STAGED_BYTES:
            command.append("--staged")
        if coordinates is not None:
            np.save(temporary / "coordinates.npy", coordinates, allow_pickle=False)
            command.append("--coordinates")
        result = OwnedMeshingProcess(command, env=worker_environment(timeout=timeout), cancel=cancel, timeout=timeout).run()
        check_cancelled(cancel)
        reply = temporary / "result.json"
        if not reply.is_file():
            raise PrepError("pyramid_free_worker", "The mesh inspection stopped before completion.",
                            {"reason": result.stdout[-2000:]})
        report = json.loads(reply.read_text(encoding="utf8"))
        if result.returncode or not report.get("ok"):
            raise PrepError("invalid_candidate", report.get("error", "Pyramid-free mesh inspection failed."))
        if package_assets(folder)[2] != assets:
            raise PrepError("candidate_changed", "The saved package changed during mesh inspection.")
        if coordinates is not None:
            return report["audit"]
        with np.load(temporary / "mesh.npz", allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        for array in arrays.values():
            array.setflags(write=False)
        return arrays, report["audit"], int(report["solid_tag"])
