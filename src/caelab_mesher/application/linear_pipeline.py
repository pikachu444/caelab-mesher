"""Stage the conformal CAD profile privately, then publish a verified folder."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ..adapters.calculix_blocks import C3D5_WARNING
from ..adapters.gmsh_backend import GmshBackend, GmshBackendError
from ..adapters.msh_writer import read_msh_package, write_msh22
from ..assets import sha256_file
from ..errors import MesherError
from ..reports import reopen_report, write_linear_report
from .linear_verification import include_types, read_candidate, verify, write_include


def generate(source, output, options, unit, checkpoint, event):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".mesher-") as tmp:
        package = Path(tmp) / "package"
        package.mkdir()
        checkpoint("cad", 0)
        fallback = {}
        while True:
            try:
                raw, captured, digest, msh = GmshBackend().generate_linear(
                    source, tmp, dimension=options["dimension"], sizing=options["sizing"],
                    seed=options["seed"], order=options["order"], strategy=options["strategy"],
                    controls=options.get("controls"), fallback=fallback, cancel_event=event,
                    allow_pyramids=options["allow_pyramids"])
            except GmshBackendError as exc:
                if exc.code != "sweep_rejected" or options["strategy"] not in ("hex-dominant", "tet"):
                    raise
                rejected = exc.details["worker_details"]["regions"]
                if not set(rejected).difference(fallback):
                    raise
                fallback.update(dict.fromkeys(rejected, str(exc)))
                continue
            mesh = read_candidate(msh, raw, options["order"], allow_pyramids=options["allow_pyramids"])
            count = sum(len(b["ids"]) for b in mesh["blocks"] if b["dimension"] == options["dimension"])
            if options["budget"] is not None and count > options["budget"]:
                raise MesherError("resource_limit", "Element budget exceeded", {"elements": count})
            swept = [tag for tag, method in raw["support"].get("hybrid", {}).get("region_strategies", {}).items()
                     if method.startswith("swept")]
            swept.extend(raw["support"].get("tet_products", {}))
            try:
                summary = verify(mesh, raw["support"], options)
            except ValueError as exc:
                if not swept or not set(swept).difference(fallback):
                    raise
                fallback.update(dict.fromkeys(swept, f"Sweep read-back certification failed: {exc}"))
                continue
            break
        checkpoint("surface", 1)
        if sha256_file(captured) != digest:
            raise MesherError("verification_failed", "Captured input changed")
        shutil.copyfile(captured, package / captured.name)
        path = package / "mesh.msh"
        curved = options["order"] == 2
        if options["msh_version"] == "2.2":
            write_msh22(path, mesh)
            reopened = read_msh_package(path)
            if any(reopened[k] != mesh[k] for k in ("nodes", "blocks", "node_entities", "entities", "physical_groups")):
                raise ValueError("MSH 2.2 package changed the CAD complex")
            mesh.update(reopened)
        else:
            shutil.copyfile(msh, path)
            if sha256_file(path) != sha256_file(msh):
                raise ValueError("MSH bytes changed while staging")
        checkpoint("volume" if options["dimension"] == 3 else "surface_only", 2)
        checkpoint("quality", 3)
        optimization = raw["optimization"]
        tetrahedra = summary["counts"].get("tet10" if curved else "tet4", 0)
        if options["dimension"] == 3 and optimization["stage4"]["tetrahedra_after"] != tetrahedra:
            raise ValueError("Stage 4 count differs from the saved volume mesh")
        checkpoint("quadratic_order" if curved else "linear_order", 4)
        verification = {"msh_version": mesh["format_version"], "round_trip": True}
        if curved:
            verification["bernstein"] = summary["high_order"]
        if options["calculix"]:
            rounded = write_include(package / "mesh.inp", mesh, allow_pyramids=options["allow_pyramids"])
            summary["calculix"] = verify(rounded, raw["support"], options)
            types = include_types(mesh)
            verification["calculix"] = {"types": types, **({"type": types[0]} if len(types) == 1 else {}),
                                         "connectivity_bijection": True, "positive_jacobians": True}
        checkpoint("export", 5)
        diagnostics = [{"code": "quadratic_profile" if curved else "linear_profile", "severity": "info",
                        "message": "Sampled CAD and incidence checks. Full CAD certification pending."}]
        if options["calculix"] and "pyramid5" in summary["counts"]:
            verification["calculix"]["requires_pyramid_reader"] = True
            diagnostics.append({"code": "c3d5_interchange", "severity": "warning", "message": C3D5_WARNING})
        if curved and summary["high_order"]["damped_nodes"]:
            diagnostics.append({"code": "curvature_backtracked", "severity": "warning",
                                "message": "Damped shared midsides. See high_order for factors and CAD target gap."})
        if any(s.get("criteria_evaluation", {}).get("off_count") for s in (summary, summary.get("calculix", {}))):
            diagnostics.append({"code": "criteria_off", "severity": "warning",
                                "message": "Review criteria_evaluation for failing element IDs and metrics."})
        if summary["missed_benchmark_targets"] or summary.get("calculix", {}).get("missed_benchmark_targets"):
            diagnostics.append({"code": "benchmark_quality", "severity": "warning",
                                "message": "See missed_benchmark_targets for failed release percentiles."})
        report = {"stage": "complete", "accepted": True, "source_cad": captured.name,
                  "source_sha256": digest, "length_unit": unit, "options": options,
                  "strategy": "tet" if options["strategy"] == "auto" else options["strategy"],
                  "summary": summary, "diagnostics": diagnostics,
                  "verification": verification,
                  "certification": {"geometry": "carrier_and_measure_checks",
                                    "order": "quadratic" if curved else "linear",
                                    "orientation": ("centroid_frame_and_projected_gauss_normals" if curved
                                                    else "every_facet_at_projected_centroid" if "hybrid" in summary
                                                    else "every_triangle_at_projected_centroid"),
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
