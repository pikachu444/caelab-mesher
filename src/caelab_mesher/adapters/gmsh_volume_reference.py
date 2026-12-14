"""Opt-in, mesh-independent OCCT BREP volume cross-check for one CAD solid."""
from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
from time import monotonic

import numpy as np

from ..reconstruction.worker_limits import environment_deadline
from .pyramid_free_provenance import digest


PROGRAM = "CAELAB_MESHER_OCCT_VOLUME_CHECK"
KEY = "cad_volume_reference"
_MARKER = b"REA OCCT volume: "


def write_receipt(stream, record):
    raw = json.dumps(record, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")
    if len(raw) > 3072:
        raise ValueError("Oversized OCCT volume receipt")
    stream.write(b"\n$Comments\n"+_MARKER+raw+b"\n$EndComments\n")


def read_receipt(seed, report=None):
    value = None
    if Path(seed).suffix.lower() == ".msh":
        with Path(seed).open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2)-65536))
            tail = stream.read()
        matches = re.findall(rb"(?:^|\n)"+_MARKER+rb"([^\r\n]+)\n", tail)
        if tail.count(_MARKER) != len(matches) or len(matches) > 1:
            raise ValueError("Conflicting or incomplete OCCT volume records")
        if matches:
            value = json.loads(matches[0])
            if not isinstance(value, dict) or not value:
                raise ValueError("Invalid OCCT volume receipt")
    if report is not None and report.get(KEY) != value:
        raise ValueError("CAD volume reference differs from the bound seed")
    if value is not None and report is not None:
        saved = value.get("volume")
        if (not isinstance(saved, (int, float)) or not math.isfinite(saved) or saved <= 0
                or value.get("gmsh") != report.get("gmsh")
                or any(report.get(k, saved) != saved for k in ("cad_volume", "checkpoint_cad_volume"))
                or report.get("reference_cad", {}).get("volume", saved) != saved):
            raise ValueError("Inconsistent OCCT volume or kernel in the saved report")
    return value


def _positive(value):
    if not math.isfinite(value) or value <= 0.:
        raise ValueError("Invalid CAD volume")
    return value


def _check_measurements(lines, source_hash, version, stock, *, vertices=None, face_count=None):
    schema, kernel, solids, faces, count = lines[0].split()
    n = int(count)
    if schema != "volume-1" or not kernel or solids != "1" or int(faces) < 1 or n < 1:
        raise ValueError("Expected one closed OCCT solid with faces and vertices")
    if face_count is not None and int(faces) != face_count:
        raise ValueError("OCCT CAD face count differs from Gmsh")
    points = np.array(sorted(tuple(map(float, row.split())) for row in lines[1:n+1]), dtype="<f8")
    if points.shape != (n, 3) or not np.isfinite(points).all():
        raise ValueError("Invalid OCCT placement coordinates")
    if vertices is not None and (len(vertices) != n or not np.allclose(
            sorted(map(tuple, vertices)), points, rtol=1e-12, atol=1e-9)):
        raise ValueError("OCCT vertices differ from the original Gmsh placement")
    default, adaptive, err = map(float, lines[n+1].split())
    if not math.isclose(_positive(stock), _positive(default), rel_tol=1e-8):
        raise ValueError("The two kernels disagree on the default BREP volume")
    if not 0. <= err <= 1.e-4:
        raise ValueError("Unconverged adaptive Gauss volume")
    result = dict(schema=schema, occt=kernel, gmsh=version, source_sha256=source_hash,
                  solid_count=1, faces=int(faces), vertices=n, vertices_sha256=sha256(points.tobytes()).hexdigest(),
                  gmsh_volume=stock, occt_default=default, adaptive_gauss=_positive(adaptive), gauss_error=err)
    if abs(default-adaptive) <= .001*adaptive:
        if len(lines) != n+2:
            raise ValueError("Unexpected extra volume measurements")
        return dict(result, decision="retain_default")
    if len(lines) != n+6:
        raise ValueError("Missing independent BREP volume measurements")
    coarse, coarse_error = map(float, lines[n+2].split())
    fine, fine_error = map(float, lines[n+3].split())
    first, second = map(float, lines[n+4:])
    _positive(fine)
    if (not 0. <= coarse_error <= 1.e-4 or not 0. <= fine_error <= 1.e-5
            or abs(_positive(coarse)/fine-1.) > 1.e-5 or abs(adaptive/fine-1.) > .001
            or max(abs(_positive(v)/fine-1.) for v in (first, second)) > 1.e-4
            or abs(first/second-1.) > 1.e-4):
        raise ValueError("OCCT and independent surface flux do not converge on the same volume")
    discrepancy = abs(default/fine-1.)
    return dict(result, gauss_kronrod=[coarse, fine], gk_errors=[coarse_error, fine_error],
                flux=[first, second], relative_discrepancy=discrepancy,
                decision="use_span_gk" if discrepancy > .001 else "retain_default", volume=fine)


def _measure(path, version, stock, *, vertices=None, face_count=None):
    program = Path(os.environ.get(PROGRAM, "")).expanduser()
    if not program.is_absolute() or not program.is_file() or path.suffix.lower() != ".brep":
        raise ValueError(f"Set {PROGRAM} to an absolute path to the OCCT volume checker for this BREP")
    before = digest(path)
    deadline = environment_deadline(os.environ)
    timeout = None if deadline is None else max(0., deadline-monotonic())
    result = subprocess.run([str(program), str(path.resolve())], capture_output=True, text=True,
                            check=True, timeout=timeout)
    if before != digest(path):
        raise ValueError("Original BREP changed during OCCT volume measurement")
    return _check_measurements(result.stdout.splitlines(), before, version, stock,
                               vertices=vertices, face_count=face_count)


def select(gmsh, path, stock, report, *, required=None):
    """The selection depends only on the original CAD. Never compare to FE volume."""
    if required is None and (not os.environ.get(PROGRAM) or path.suffix.lower() != ".brep"):
        return stock
    model = gmsh.model
    vertices = [model.getValue(0, tag, []) for _, tag in model.getEntities(0)]
    try:
        measure = _measure(path, gmsh.__version__, stock, vertices=vertices, face_count=len(model.getEntities(2)))
    except (InterruptedError, subprocess.TimeoutExpired):
        raise
    except (ValueError, OSError, IndexError, subprocess.CalledProcessError) as error:
        if required is not None:
            raise ValueError(f"Cannot reproduce saved OCCT volume. {error}") from error
        report["cad_volume_check"] = dict(decision="retain_default", reason=str(error))
        return stock
    if required is not None and (measure != required or measure["decision"] != "use_span_gk"):
        raise ValueError("Saved volume does not reproduce on the original OCCT BREP")
    if measure["decision"] != "use_span_gk":
        report["cad_volume_check"] = measure
        return stock
    report[KEY] = measure
    return measure["volume"]


def verify_assembly(source, seed, report):
    """Recheck the BREP in its original placement, without importing Gmsh in the GUI."""
    record = read_receipt(seed, report)
    if record is None:
        return None
    try:
        current = _measure(source, report["gmsh"], record["gmsh_volume"])
    except InterruptedError:
        raise
    except (OSError, IndexError, KeyError, subprocess.CalledProcessError) as error:
        raise ValueError("Cannot recheck the assembly OCCT volume") from error
    if current != record or current["decision"] != "use_span_gk" or current["volume"] != report["cad_volume"]:
        raise ValueError("Assembly CAD volume reference changed")
    total = sum(_positive(report["quality"][key]["volume"]) for key in ("tet4", "wedge6", "hex8"))
    error = abs(total/current["volume"]-1.)
    if error > .03 or not math.isclose(error, report["relative_volume_error"], abs_tol=1e-12):
        raise ValueError("Assembly part no longer satisfies its verified CAD volume")
    return record
