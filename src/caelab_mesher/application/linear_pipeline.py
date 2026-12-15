"""Stage the linear CAD profile privately, then publish a verified folder."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ..adapters.gmsh_backend import GmshBackend
from ..assets import sha256_file
from ..errors import MesherError
from ..reports import reopen_report, write_linear_report
from .linear_verification import read_candidate, verify, write_include


def generate(source, output, options, unit, checkpoint, event):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".mesher-") as tmp:
        package = Path(tmp) / "package"
        package.mkdir()
        checkpoint("cad", 0)
        raw, captured, digest, msh = GmshBackend().generate_linear(
            source, tmp, dimension=options["dimension"], sizing=options["sizing"],
            seed=options["seed"], controls=options.get("controls"), cancel_event=event)
        checkpoint("surface", 1)
        if sha256_file(captured) != digest:
            raise MesherError("verification_failed", "Captured input changed")
        shutil.copyfile(captured, package / captured.name)
        shutil.copyfile(msh, package / "mesh.msh")
        mesh = read_candidate(package / "mesh.msh", raw)
        checkpoint("volume" if options["dimension"] == 3 else "surface_only", 2)
        count = sum(len(b["ids"]) for b in mesh["blocks"] if b["dimension"] == options["dimension"])
        if options["budget"] is not None and count > options["budget"]:
            raise MesherError("resource_limit", "Element budget exceeded", {"elements": count})
        checkpoint("quality", 3)
        summary = verify(mesh, raw["support"], options)
        optimization = raw["optimization"]
        if options["dimension"] == 3 and optimization["stage4"]["tetrahedra_after"] != count:
            raise ValueError("Stage 4 count differs from the saved volume mesh")
        checkpoint("linear_order", 4)
        if options["calculix"]:
            rounded = write_include(package / "mesh.inp", mesh)
            summary["calculix"] = verify(rounded, raw["support"], options)
        checkpoint("export", 5)
        diagnostics = [{"code": "linear_profile", "severity": "info",
                        "message": "Sampled CAD and incidence checks. Full CAD certification pending."}]
        if any(s.get("criteria_evaluation", {}).get("off_count") for s in (summary, summary.get("calculix", {}))):
            diagnostics.append({"code": "criteria_off", "severity": "warning",
                                "message": "Review criteria_evaluation for failing element IDs and metrics."})
        if summary["missed_benchmark_targets"] or summary.get("calculix", {}).get("missed_benchmark_targets"):
            diagnostics.append({"code": "benchmark_quality", "severity": "warning",
                                "message": "See missed_benchmark_targets for failed release percentiles."})
        report = {"stage": "complete", "accepted": True, "source_cad": captured.name,
                  "source_sha256": digest, "length_unit": unit, "options": options,
                  "strategy": "tet" if options["dimension"] == 3 else "tri",
                  "summary": summary, "diagnostics": diagnostics,
                  "certification": {"geometry": "carrier_and_measure_checks", "order": "linear",
                                    "orientation": "every_triangle_at_projected_centroid",
                                    "deviation_denominator": "entity_size_cap",
                                    "optimization": optimization,
                                    "cad_angle_limits": summary["cad_angle_limits"]},
                  "assets": {p.name: sha256_file(p) for p in package.iterdir()},
                  **{k: raw[k] for k in ("backend", "support", "preparation", "sdk_quality")}}
        manifest = write_linear_report(package, report)
        reopened = reopen_report(package, verify_assets=True)
        if not reopened.accepted:
            raise MesherError("verification_failed", "Reopened report was not accepted")
        checkpoint("verified", 6)
        if output.exists():
            raise MesherError("invalid_request", "Output appeared during generation")
        package.rename(output)
        return manifest, diagnostics, summary
