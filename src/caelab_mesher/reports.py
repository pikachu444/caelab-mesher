"""Reopen saved mesher reports without importing any CAD or meshing SDK.

Saved packages written by earlier releases keep their on-disk schema names,
seed labels and file layout. This module classifies each saved JSON document,
checks the fields that the mesher relies on when a package is opened again,
and optionally re-hashes the files a report binds to.

Reports can be read from a folder on disk or streamed straight out of an
uncompressed or compressed tar archive, so large recovery archives do not have
to be unpacked first.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import tarfile

from .assets import AssetDigest, sha256_file
from .errors import PrepError

__all__ = [
    "KNOWN_SEED_LABELS", "PYRAMID_FREE_METHOD", "COMPLETED_STREAM_SCHEMA", "AUDIT_RESUME_SCHEMA",
    "ReportCompatibilityError", "ReopenedReport", "ArchiveReopen", "reopen_report", "reopen_document",
    "reopen_archive",
]

# Seed labels written into pyramid-free reports. They are persisted values and
# must stay byte-for-byte identical so that saved packages keep reopening.
KNOWN_SEED_LABELS = frozenset({
    "Gmsh Delaunay",
    "Gmsh HXT after chord refinement",
    "Gmsh placed Tet4",
    "Gmsh two-face section sweep",
    "Netgen OCC",
    "REA Tet4 checkpoint",
})
PYRAMID_FREE_METHOD = "ordered-simplex-thirding"
COMPLETED_STREAM_SCHEMA = "rea-pyramid-free-completed-stream-v1"
AUDIT_RESUME_SCHEMA = "rea-pyramid-free-audit-resume-v1"
ASSEMBLY_JOB_SCHEMA = "independent-pyramid-free-v1"
TET_HEX_FORMAT = "caelab-tet4-to-hex8"
CAD_MESH_FORMAT = "caelab-cad-mesh"
LINEAR_SCHEMA = "caelab-linear-mesh-v1"
# A completed stream writer records its mesh under the pending name; the audit
# that follows renames the same bytes to the final name.
PENDING_MESH, FINAL_MESH = "mesh-unverified.msh", "mesh.msh"
GRADED_STAGES = frozenset({"raw", "surface", "curve", "oriented"})

_HEX = re.compile(r"[0-9a-f]{64}")
_MAX_JSON_BYTES = 256 * 1024**2


class ReportCompatibilityError(PrepError):
    """A saved report can no longer be reopened by this release."""

    def __init__(self, message, details=None):
        super().__init__("report_incompatible", message, details or {})


@dataclass(frozen=True)
class ReopenedReport:
    path: str
    kind: str
    owner: str
    accepted: bool | None = None
    seed: str | None = None
    stage: str | None = None
    checks: tuple[str, ...] = ()
    assets: tuple[AssetDigest, ...] = ()

    def summary(self):
        return {"path": self.path, "kind": self.kind, "owner": self.owner, "accepted": self.accepted,
                "seed": self.seed, "stage": self.stage, "checks": list(self.checks),
                "verified_assets": [{"kind": a.kind, "path": a.path, "sha256": a.sha256} for a in self.assets]}


@dataclass
class ArchiveReopen:
    path: str
    reports: list = field(default_factory=list)

    def counts(self):
        counts = {}
        for report in self.reports:
            counts[report.kind] = counts.get(report.kind, 0) + 1
        return dict(sorted(counts.items()))

    def summary(self):
        seeds = {}
        for report in self.reports:
            if report.seed is not None:
                seeds[report.seed] = seeds.get(report.seed, 0) + 1
        return {"path": self.path, "documents": len(self.reports), "kinds": self.counts(),
                "seed_labels": dict(sorted(seeds.items())),
                "mesher_documents": sum(r.owner == "mesher" for r in self.reports),
                "verified_assets": sum(len(r.assets) for r in self.reports)}


# ---------------------------------------------------------------- sources

class _Folder:
    """Files addressed relative to one folder on disk."""

    def __init__(self, root):
        self.root = Path(root)

    def _path(self, name):
        return self.root / PurePosixPath(name)

    def exists(self, name):
        return self._path(name).is_file()

    def read_json(self, name):
        path = self._path(name)
        if path.stat().st_size > _MAX_JSON_BYTES:
            raise ReportCompatibilityError("The saved JSON document is too large.", {"path": str(path)})
        return json.loads(path.read_text(encoding="utf8"))

    def digest(self, name):
        return sha256_file(self._path(name))

    def label(self, name):
        return str(self._path(name))


class _Tar:
    """Regular file members of one tar archive."""

    def __init__(self, archive, path):
        self.archive = archive
        self.path = str(path)
        self.members = {m.name.lstrip("./"): m for m in archive.getmembers() if m.isfile()}
        self._digests = {}

    def exists(self, name):
        return name in self.members

    def _open(self, name):
        member = self.members.get(name)
        if member is None:
            raise ReportCompatibilityError("A file bound by the report is missing from the archive.",
                                           {"archive": self.path, "member": name})
        return self.archive.extractfile(member)

    def read_json(self, name):
        if self.members[name].size > _MAX_JSON_BYTES:
            raise ReportCompatibilityError("The saved JSON document is too large.", {"member": name})
        with self._open(name) as stream:
            return json.loads(stream.read().decode("utf8"))

    def digest(self, name):
        if name not in self._digests:
            hasher = hashlib.sha256()
            with self._open(name) as stream:
                for block in iter(lambda: stream.read(1 << 22), b""):
                    hasher.update(block)
            self._digests[name] = hasher.hexdigest()
        return self._digests[name]

    def label(self, name):
        return f"{self.path}!{name}"


# ---------------------------------------------------------------- checks

def _fail(message, path, **details):
    raise ReportCompatibilityError(message, {"path": path, **details})


def _hex(value, what, path):
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        _fail(f"The saved {what} digest is not a SHA-256 hex string.", path, field=what)
    return value


def _basename(value, what, path):
    if (not isinstance(value, str) or not value or value in (".", "..")
            or PurePosixPath(value).name != value or PureWindowsPath(value).name != value):
        _fail(f"The saved {what} must be a file next to the report.", path, field=what)
    return value


def _relative(value, path):
    parts = PurePosixPath(value).parts if isinstance(value, str) else ()
    if (not parts or PurePosixPath(value).is_absolute() or any(p in ("", ".", "..") for p in parts)
            or "\\" in value or ":" in value):
        _fail("An archive manifest names a file outside its package.", path, member=value)
    return value


def _size(report, key, path):
    value = report.get(key)
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(value) or value <= 0):
        _fail(f"The saved {key} must be a positive finite number.", path, field=key)


def _join(folder, name):
    return f"{folder}/{name}" if folder else name


def _verify(source, folder, kind, name, expected, path):
    member = _join(folder, name)
    observed = source.digest(member)
    if observed != expected:
        raise PrepError("candidate_changed", "A saved file no longer matches its recorded digest.",
                        {"path": path, "asset": kind, "file": source.label(member)})
    return AssetDigest(kind, source.label(member), observed)


def _pyramid_free_report(report, path, *, pending=False):
    seed = report.get("seed")
    if seed not in KNOWN_SEED_LABELS:
        _fail("The saved pyramid-free report names an unknown Tet seed.", path, seed=seed)
    accepted = report.get("accepted")
    if accepted not in ((True, False, None) if pending else (True, False)):
        _fail("The saved pyramid-free acceptance flag is invalid.", path)
    if not isinstance(report.get("stage"), str):
        _fail("The saved pyramid-free report has no stage.", path)
    for key in ("gmsh_size_mm", "netgen_size_mm"):
        _size(report, key, path)
    checks = ["method", "seed_label", "stage", "sizes"]
    bindings = {}
    if accepted is True or pending:
        bindings["source"] = _basename(report.get("source_cad"), "source_cad", path)
        bindings["seed"] = _basename(report.get("seed_checkpoint"), "seed_checkpoint", path)
        reference = report.get("reference_cad")
        reference = reference if isinstance(reference, dict) else {}
        digests = {"seed": _hex(report.get("seed_checkpoint_sha256"), "seed_checkpoint_sha256", path),
                   "source": _hex(reference.get("sha256", report.get("sha256")), "source CAD", path)}
        if "mesh_sha256" in report:
            digests["msh"] = _hex(report["mesh_sha256"], "mesh_sha256", path)
        checks.append("bindings")
        return seed, accepted, checks, bindings, digests
    return seed, accepted, checks, bindings, {}


def _json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf8")).hexdigest()


def write_linear_report(folder, report):
    """The canonical report is also the relative-path manifest. Hash its exact bytes."""
    path = Path(folder) / "report.json"
    path.write_bytes(json.dumps(dict(report, schema=LINEAR_SCHEMA), sort_keys=True,
                                separators=(",", ":"), allow_nan=False).encode("utf8"))
    digest = sha256_file(path)
    path.with_name("manifest.sha256").write_bytes((digest + "\n").encode("ascii"))
    return digest


def _check_interiors(data, cores, path):
    """Bind each reported transition to its own accepted cell and face counts."""
    summary, support = data["summary"], data["support"]
    try:
        interiors, quality = summary["hybrid"]["interiors"], summary["quality"]
        if (set(interiors) != cores or interiors != support["hybrid"]["interiors"]
                or set(quality["pyramid5"]) != cores or set(quality["tet4"]) != cores
                or data["certification"]["optimization"]["stage4"]["tetrahedra_after"] != summary["counts"]["tet4"]):
            _fail("Missing hybrid interior evidence.", path)
        for family in ("tet4", "hex8", "pyramid5"):
            counts = [record["count"] for record in quality[family].values()]
            if any(type(n) is not int or n <= 0 for n in counts) or sum(counts) != summary["counts"][family]:
                _fail("Inconsistent hybrid family count.", path)
        for tag in cores:
            record = interiors[tag]
            faces = record["interfaces"]
            pyramids = quality["pyramid5"][tag]["count"]
            triangles = sum(quality["tri3"][str(abs(f))]["count"] for f in support["regions"][tag])
            if (not record["sweep_rejection"] or not 0 < record["faceted_volume_rel"] < math.inf
                    or record["core"]["core_voxels"] != quality["hex8"][tag]["count"]
                    or faces["external_triangle_faces"] != triangles
                    or faces["hex_pyramid_faces"] != pyramids or faces["pyramid_tet_faces"] != 4*pyramids):
                _fail("Inconsistent hybrid interior evidence.", path)
    except (KeyError, TypeError, AttributeError):
        _fail("Missing hybrid interior evidence.", path)


def _linear_assets(source, folder, name, data, verify):
    path = source.label(name)
    if (not isinstance(data, dict) or data.get("schema") != LINEAR_SCHEMA
            or data.get("accepted") is not True or data.get("stage") != "complete"
            or data.get("length_unit") not in ("mm", "cm", "m")
            or not isinstance(data.get("summary"), dict) or not isinstance(data.get("options"), dict)):
        _fail("Invalid linear mesh report.", path)
    options = data["options"]
    if options.get("controls") is not None:
        from .reconstruction.mesh_controls import MeshControls
        try:
            MeshControls.from_dict(options["controls"])
        except ValueError as exc:
            _fail(str(exc), path)
        if not isinstance(data.get("support", {}).get("applied_controls"), dict):
            _fail("Missing applied CAD controls.", path)
    if options.get("criteria") is not None:
        from .reconstruction.quality_criteria import QualityCriteria
        try:
            profile = QualityCriteria.from_dict(options["criteria"])
        except ValueError as exc:
            _fail(str(exc), path)
        evaluation = data["summary"].get("criteria_evaluation")
        if (not isinstance(evaluation, dict) or evaluation.get("criteria_name") != profile.name
                or (profile.strict and evaluation.get("off_count") != 0)):
            _fail("Inconsistent quality criteria evaluation.", path)
    table = data.get("assets")
    cad = _basename(data.get("source_cad"), "source CAD", path)
    required = {cad, "mesh.msh"}
    version, order = options.get("msh_version", "4.1"), options.get("order", 1)
    verification = data.get("verification")
    if type(order) is not int or order not in (1, 2) or version not in ("4.1", "2.2"):
        _fail("Invalid mesh export profile.", path)
    if order == 2 or version == "2.2" or options.get("strategy") in ("quad-dominant", "hex-dominant"):
        if (not isinstance(verification, dict) or verification.get("msh_version") != version
                or verification.get("round_trip") is not True):
            _fail("Missing mesh read-back verification.", path)
    if version == "2.2":
        required.add("mesh.msh22.meta.json")
    summary = data["summary"]
    counts = summary.get("counts", {})
    strategy = options.get("strategy")
    hybrid = strategy in ("quad-dominant", "hex-dominant")
    solid = options.get("dimension") == 3
    surfaces = {"tri6", "quad8"} if order == 2 else {"tri3", "quad4"}
    volumes = ({"tet10": "C3D10", "hex20": "C3D20", "wedge15": "C3D15"} if order == 2
               else {"tet4": "C3D4", "hex8": "C3D8", "wedge6": "C3D6"})
    pyramids = options.get("allow_pyramids", False)
    if type(pyramids) is not bool or (pyramids and (not solid or strategy != "hex-dominant")):
        _fail("Invalid pyramid policy.", path)
    if pyramids and order == 1:
        volumes["pyramid5"] = "C3D5"
    if isinstance(counts, dict) and any(str(k).startswith("pyramid") and k not in volumes for k in counts):
        _fail("Pyramid family conflicts with the element policy.", path)
    if hybrid:
        info = summary.get("hybrid")
        allowed = surfaces | (set(volumes) if solid else set())
        if (not isinstance(info, dict) or info.get("strategy") != strategy or data.get("strategy") != strategy
                or solid != (strategy == "hex-dominant") or not isinstance(counts, dict)
                or not set(counts) <= allowed or not set(counts) & surfaces
                or (solid and not set(counts).difference(surfaces))
                or not all(type(v) is int and v > 0 for v in counts.values())
                or not isinstance(info.get("region_strategies"), dict)
                or not isinstance(info.get("fallback_reasons"), dict)
                or not all(type(info.get(k)) in (int, float) and 0 <= info[k] <= 1
                           for k in ("quad_area_fraction", "hex_volume_fraction"))):
            _fail("Invalid hybrid generation summary.", path)
        methods = info["region_strategies"]
        support = data.get("support")
        allowed_methods = {"swept_hex", "swept_wedge", "tet_fallback"} if solid else {"quad_recombined", "tri_retained"}
        cores = {tag for tag, method in methods.items() if method == "hex_core"}
        if pyramids and order == 1:
            allowed_methods.add("hex_core")
        if (not isinstance(support, dict) or not isinstance(support.get("hybrid"), dict)
                or any(info.get(k) != support["hybrid"].get(k) for k in ("region_strategies", "fallback_reasons"))
                or not methods or set(methods) != set(support.get("regions" if solid else "areas", {}))
                or not all(isinstance(v, str) and v in allowed_methods for v in methods.values())
                or (info["hex_volume_fraction"] > 0) != bool({"hex8", "hex20"} & counts.keys())
                or (cores and info["hex_volume_fraction"] >= 1)
                or (info["quad_area_fraction"] > 0 and not {"quad4", "quad8"} & counts.keys())
                or bool(cores or "swept_hex" in methods.values()) != (info["hex_volume_fraction"] > 0)
                or bool(cores or "tet_fallback" in methods.values()) != bool({"tet4", "tet10"} & counts.keys())
                or bool(cores) != ("pyramid5" in counts)
                or (pyramids and "tet_fallback" in methods.values())
                or (not solid and ("quad_recombined" in methods.values()) != (info["quad_area_fraction"] > 0))
                or set(info["fallback_reasons"]) != {k for k, v in methods.items() if v == "tet_fallback"}
                or not all(isinstance(v, str) and v for v in info["fallback_reasons"].values())):
            _fail("Incomplete hybrid region coverage.", path)
        if cores:
            _check_interiors(data, cores, path)
    if order == 2:
        audit = summary.get("high_order")
        if (not isinstance(audit, dict) or not isinstance(counts, dict)
                or (not hybrid and set(counts) != ({"tri6", "tet10"} if solid else {"tri6"}))
                or not all(type(v) is int and v > 0 for v in counts.values())
                or audit.get("certified_cells") != sum(counts.values())
                or verification.get("bernstein") != audit):
            _fail("Incomplete quadratic certificate.", path)
    if (order == 2 or hybrid) and options.get("calculix"):
        ccx = summary.get("calculix")
        check = verification.get("calculix") if isinstance(verification, dict) else None
        types = [name for family, name in volumes.items() if family in counts]
        if (not types or not isinstance(ccx, dict) or ccx.get("counts") != counts
                or (order == 2 and (not isinstance(ccx.get("high_order"), dict)
                                    or ccx["high_order"].get("certified_cells") != sum(counts.values())))
                or not isinstance(check, dict) or check.get("types", [check.get("type")]) != types
                or ("C3D5" in types and check.get("requires_pyramid_reader") is not True)
                or (len(types) == 1 and check.get("type") != types[0])
                or check.get("connectivity_bijection") is not True or check.get("positive_jacobians") is not True):
            _fail("Incomplete CalculiX read-back verification.", path)
    if data["options"].get("calculix"):
        required.add("mesh.inp")
    if (not isinstance(table, dict) or set(table) != required
            or table[cad] != data.get("source_sha256")):
        _fail("Incomplete linear mesh manifest.", path)
    for file, value in table.items():
        _hex(value, file, path)
    if not verify:
        return []
    digest = _json_digest(data)
    detached = hashlib.sha256((digest + "\n").encode("ascii")).hexdigest()
    if (source.digest(name) != digest
            or source.digest(_join(folder, "manifest.sha256")) != detached):
        raise PrepError("candidate_changed", "The report or detached digest changed.", {"path": path})
    return [_verify(source, folder, file, file, expected, path) for file, expected in sorted(table.items())]


def _sibling_report(source, folder):
    name = _join(folder, "report.json")
    return source.read_json(name) if source.exists(name) else None


def _classify(data, name):
    base = PurePosixPath(name).name
    if not isinstance(data, dict):
        return "auxiliary"
    if data.get("method") == PYRAMID_FREE_METHOD and isinstance(data.get("seed"), str):
        return "pyramid_free_report"
    schema = data.get("schema")
    if schema == COMPLETED_STREAM_SCHEMA:
        return "pyramid_free_stream_checkpoint"
    if schema == AUDIT_RESUME_SCHEMA:
        return "pyramid_free_audit_resume"
    if schema == ASSEMBLY_JOB_SCHEMA:
        return "assembly_job"
    if base == "gmsh-assembly-map.json" or set(data) == {"assets", "gmsh", "netgen"}:
        return "gmsh_assembly_map"
    if data.get("format") == TET_HEX_FORMAT:
        return "tet_hex_archive"
    if data.get("format") == CAD_MESH_FORMAT:
        return "cad_mesh_archive"
    if data.get("source_kind") == "tet4_to_hex8":
        return "tet_hex_report"
    if {"dimension", "face_count", "solid_count", "selected_face_ids"} <= set(data):
        return "cad_mesh_report"
    if {"completed_parts", "part_results", "total_parts"} <= set(data):
        return "assembly_summary"
    if data.get("stage") in GRADED_STAGES and {"mesh_sha256", "source_sha256", "settings"} <= set(data):
        return "graded_stage"
    if isinstance(data.get("seed"), dict) and {"source_sha256", "production_approved"} <= set(data):
        return "graded_result"
    if {"manifest_sha256", "open_seconds", "preview_only"} <= set(data):
        return "viewer_review"
    return "auxiliary"


_EXTERNAL = {"auxiliary", "viewer_review"}


def _reopen(source, name, data, verify_assets):
    path = source.label(name)
    folder = str(PurePosixPath(name).parent)
    folder = "" if folder == "." else folder
    kind = _classify(data, name)
    accepted = seed = stage = None
    checks, assets = [], []
    if isinstance(data, dict):
        stage = data.get("stage") if isinstance(data.get("stage"), str) else None
        accepted = data.get("accepted") if isinstance(data.get("accepted"), bool) else None

    if ((isinstance(data, dict) and data.get("schema") == LINEAR_SCHEMA)
            or (name == _join(folder, "report.json") and source.exists(_join(folder, "manifest.sha256")))):
        kind = "linear_mesh_report"
        assets = _linear_assets(source, folder, name, data, verify_assets)
        checks = ["schema", "asset_table"] + (["detached_digest", "asset_digests"] if verify_assets else [])

    elif kind == "pyramid_free_report":
        seed, accepted, checks, bindings, digests = _pyramid_free_report(data, path)
        if verify_assets and accepted is True:
            for role, file in (("msh", "mesh.msh"), ("source", bindings["source"]), ("seed", bindings["seed"])):
                expected = digests.get(role) or source.digest(_join(folder, file))
                assets.append(_verify(source, folder, role, file, expected, path))
            checks.append("asset_digests")

    elif kind == "pyramid_free_stream_checkpoint":
        snapshot = data.get("report_snapshot")
        if data.get("writer_complete") is not True or not isinstance(snapshot, dict):
            _fail("The stream writer checkpoint is incomplete.", path)
        if _json_digest(snapshot) != data.get("report_snapshot_sha256"):
            _fail("The stream writer report snapshot changed.", path)
        if snapshot.get("method") != PYRAMID_FREE_METHOD:
            _fail("The stream writer checkpoint does not hold a pyramid-free report.", path)
        seed, _, checks, _, _ = _pyramid_free_report(snapshot, path, pending=True)
        checks = ["schema", "snapshot_digest"] + checks
        recorded = data.get("assets")
        if not isinstance(recorded, dict):
            _fail("The stream writer checkpoint has no asset table.", path)
        for role, entry in sorted(recorded.items()):
            if not isinstance(entry, dict):
                _fail("The stream writer asset table is invalid.", path, role=role)
            file = _basename(entry.get("name"), f"{role} asset", path)
            expected = _hex(entry.get("sha256"), f"{role} asset", path)
            if role == "msh" and file == PENDING_MESH and not source.exists(_join(folder, file)):
                file = FINAL_MESH
            if verify_assets:
                assets.append(_verify(source, folder, role, file, expected, path))
        checks.append("asset_table")

    elif kind == "pyramid_free_audit_resume":
        if not isinstance(data.get("stage"), str) or not isinstance(data.get("attempt"), str):
            _fail("The audit progress record is incomplete.", path)
        table = data.get("assets_sha256", {})
        if not isinstance(table, dict):
            _fail("The audit progress asset table is invalid.", path)
        for role, value in table.items():
            _hex(value, f"{role} asset", path)
        if "mesh_sha256" in data:
            _hex(data["mesh_sha256"], "mesh_sha256", path)
        checks = ["schema", "stage", "digests"]
        mesh = _join(folder, FINAL_MESH)
        if verify_assets and data.get("stage") == "complete" and "msh" in table and source.exists(mesh):
            assets.append(_verify(source, folder, "msh", "mesh.msh", table["msh"], path))

    elif kind == "gmsh_assembly_map":
        table = data.get("assets")
        if not isinstance(table, dict) or not isinstance(data.get("gmsh"), dict):
            _fail("The Gmsh assembly map is incomplete.", path)
        for role, value in table.items():
            _hex(value, f"{role} asset", path)
        checks = ["assets", "gmsh_geometry"]
        report = _sibling_report(source, folder) if verify_assets else None
        if report is not None:
            names = {"msh": "mesh.msh", "source": report.get("source_cad"), "seed": report.get("seed_checkpoint")}
            for role in ("msh", "source", "seed"):
                if role in table:
                    assets.append(_verify(source, folder, role, _basename(names[role], role, path),
                                          table[role], path))

    elif kind in ("tet_hex_archive", "cad_mesh_archive"):
        versions = (1, 2, 3) if kind == "tet_hex_archive" else (1,)
        table = data.get("sha256")
        if data.get("version") not in versions or not isinstance(table, dict) or not table:
            _fail("The saved archive manifest version or digest table is not supported.", path)
        for member, value in sorted(table.items()):
            _relative(member, path)
            _hex(value, member, path)
            if verify_assets:
                assets.append(_verify(source, folder, member, member, value, path))
        checks = ["format", "version", "digest_table"]

    elif kind == "tet_hex_report":
        if not isinstance(data.get("metrics"), dict):
            _fail("The Tet-to-Hex report has no metrics.", path)
        checks = ["source_kind", "metrics"]

    elif kind == "cad_mesh_report":
        if data.get("dimension") not in (2, 3) or any(
                type(data.get(k)) is not int or data[k] < 0 for k in ("face_count", "solid_count")):
            _fail("The CAD mesh report dimension or counts are invalid.", path)
        checks = ["dimension", "counts"]

    elif kind == "assembly_job":
        _size(data, "size_mm", path)
        _hex(data.get("source_sha256"), "source_sha256", path)
        checks = ["schema", "source_digest"]

    elif kind == "assembly_summary":
        if type(data.get("total_parts")) is not int or not isinstance(data.get("part_results"), (list, dict)):
            _fail("The assembly summary is incomplete.", path)
        checks = ["parts"]

    elif kind == "graded_stage":
        _hex(data.get("mesh_sha256"), "mesh_sha256", path)
        _hex(data.get("source_sha256"), "source_sha256", path)
        checks = ["stage", "digests"]

    elif kind == "graded_result":
        record = data["seed"]
        if not isinstance(record.get("path"), str):
            _fail("The graded result seed record has no path.", path)
        _hex(record.get("sha256"), "seed", path)
        _hex(data.get("source_sha256"), "source_sha256", path)
        checks = ["seed_record", "digests"]

    owner = "external" if kind in _EXTERNAL else "mesher"
    return ReopenedReport(path, kind, owner, accepted, seed, stage, tuple(checks), tuple(assets))


# ---------------------------------------------------------------- public API

def reopen_document(data, *, name="report.json", folder=None, verify_assets=False):
    """Reopen an already parsed JSON document, optionally beside its saved files."""
    source = _Folder(folder if folder is not None else ".")
    return _reopen(source, name, data, verify_assets and folder is not None)


def reopen_report(path, *, verify_assets=False):
    """Reopen one saved JSON report from disk, or every JSON document in a tar archive."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "report.json"
    if path.suffix != ".json" and tarfile.is_tarfile(path):
        return reopen_archive(path, verify_assets=verify_assets)
    source = _Folder(path.parent)
    return _reopen(source, path.name, source.read_json(path.name), verify_assets)


def reopen_archive(path, *, verify_assets=False):
    """Reopen every JSON document inside a saved tar archive without unpacking it."""
    path = Path(path).expanduser().resolve()
    result = ArchiveReopen(str(path))
    with tarfile.open(path, "r:*") as archive:
        source = _Tar(archive, path)
        for name in sorted(n for n in source.members if n.endswith(".json")):
            try:
                data = source.read_json(name)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ReportCompatibilityError("A saved JSON document cannot be parsed.",
                                               {"path": source.label(name), "error": str(error)}) from error
            result.reports.append(_reopen(source, name, data, verify_assets))
    return result
