# CONS-02 extraction report

## Post-extraction development · MESHER-GEN-05

[PR-C2](general-mesher-architecture.md#phase-3--general-hybrid-generation-and-curved-release)
adds three original Python modules to the 155-module C1 checkout.
`reconstruction/quad_recombination.py` implements dual matching and projected
surface-star updates. `reconstruction/sweep_topology.py` owns labelled paths
and compatible integer divisions. `adapters/occ_sweep.py` realizes product
charts against the worker's OCC model. The numerical modules use the existing
NumPy and SciPy dependencies. The solver path reuses the existing Gmsh and
CalculiX edge tables and checks section and continuation boundaries on disk.
The MSH reader and sidecar writer already preserve mixed block identities.
The tests exercise those implementations unchanged. No upstream template,
new SDK dependency, native kernel or host application code was added.


[PR-C1](general-mesher-architecture.md#phase-3--general-hybrid-generation-and-curved-release)
adds three locally authored modules. The numerical layer derives quadratic
shape functions, exact signs and subdivision in `high_order_quality.py`.
The existing `tet_optimizer.py` accepts a surface chart callback for a
constrained midside trial. The adapter layer owns OCC elevation in
`quadratic_elevation.py` and neutral ASCII conversion in `msh_writer.py`.
No SDK enters the numerical layer. The implementation uses the published
[Bernstein method](https://gmsh.info/doc/preprints/gmsh_curved_preprint.pdf),
[Gmsh format and node definitions](https://gmsh.info/doc/texinfo/gmsh.html#MSH-file-format)
and [CalculiX documentation](https://www.dhondt.de/ccx_2.23.pdf).
No solver implementation or new dependency was imported. The original
extraction inventory below remains a historical snapshot.

**Interoperability checks, 2026-12-15.** With Gmsh 4.15.2 on Windows the
periodic cylinder had 17,865 nodes, 147 Line3, 3,654 Tri6 and 10,565 Tet10
elements plus two point elements. The SDK reopened the same ordered
connectivity in 4.1 and 2.2. The two neutral reader results matched exactly
apart from the wire version. The SDK's decimal reader differed from the
neutral reader by up to $2.23\times10^{-16}$ in both files.

WSL Ubuntu's CalculiX 2.21 completed separate static input checks for
asymmetric C3D10, C3D15 and C3D20 cells. Each used a fixed lower face and
a unit nodal load on the opposite side. The test used the first node on
the upper side in Gmsh order. Each reference row was right-multiplied by
`[[1.7, .12, .31], [.13, 1.2, -.2], [.03, -.4, 2.3]]` then translated by
`[2, 7, 5]`. A separate job included the public
pipeline's `mesh.inp` from a 12 × 7 × 4 STEP box at relative size 0.16
with 326 C3D10 elements and 693 nodes. The fixed end was at $x=0$. Under
a unit axial load on node 7, the reported axial displacement was
$4.993531\times10^{-5}$ for $E=210000$ and $\nu=0.3$. These local
checks establish input compatibility for the tested blocks. They do not
qualify a material model or a production analysis.

## Post-extraction development · MESHER-GEN-04

[PR-B1](general-mesher-architecture.md#phase-2--one-optimizer-and-retirement-of-special-routes)
adds two numerical modules. `mesh_complex.py` promotes local incidence, ring and
shell helpers and owns transactions for four compatible entry points.
`tet_optimizer.py` implements Stage 4 from the project equations and reuses
the signed linear evaluator and GEN-03 criteria. Gmsh translation stays in
the existing isolated adapter. No reference implementation, SDK dependency
in the numerical layer, new native library or persisted schema was introduced.

PR-B2 completes Phase 2 by consolidating the remaining star, paired,
tolerance and boundary-retry paths with the same three numerical modules.
No new repair file, native dependency or reference implementation was added.
The two-face and ruled workers require explicit replay flags. Revolved
partitioning stays limited to validated advanced settings. Existing reports
remain readable. The [nine-pass inventory and frozen comparison](general-mesher-architecture.md#phase-2-consolidation-of-the-nine-repair-passes)
record changes in ordering, coordinates and refusal behavior.

## Post-extraction development · MESHER-GEN-02

The Phase 1 linear profile adds a public Python and CLI entry point, an isolated
normalized Gmsh path, signed quality and sizing operators, serialized simplex
verification and a detached report digest. The original extraction counts below
describe the historical snapshot. The new modules use local contracts and the
[general mesher design](general-mesher-architecture.md). No external application
code or additional runtime dependency was imported. Archived readers remain available.

The curved linear path uses the existing isolated OCC runtime. The local
`adapters/occ_carriers.py` module supplies sizing and projection witnesses.
The serialized-mesh verifier checks periodic incidence, per-triangle orientation
and corner-specific CAD angle evidence before publication.
The local `adapters/occ_fans.py` module constructs finite periodic fans on
ruled patches using the same OCC and numerical dependencies.

This document records how the `caelab-mesher` package was extracted from the
upstream REA application repository (branch `codex/mesher-placed-volumes`,
reference commit `7ec4390`; its `src/` and `native/` trees are identical to
those at the Stage 1 audit base `88df4bf`). It follows the Stage 1
provenance audit (`docs/provenance-audit-stage1.md` on that branch).

No upstream git history was imported. Each file was copied from a read-only
`git archive` snapshot. Files that were not classified `CLEAN` were either
excluded or rewritten from public documentation.

## 1. Scope

The mesher import closure has 144 modules: 121 `CLEAN`, 4 `RESTORED_DERIVED`
and 19 `AMBIGUOUS`.

| Group | Count | Treatment |
|---|---:|---|
| `CLEAN` mesher modules | 113 | Copied, then mechanically renamed (section 4) |
| `CLEAN` solver-adoption / solver-deck layers (`application/{generated_mesh_adoption,mesher_solver_gate,solver_capabilities}.py`, `radioss/{modeling,solid_wedge,tetra10}.py`) | 6 | **Excluded.** These belong to `caelab-prep`. Call sites take an injected `solver_gate` instead (section 3). |
| `CLEAN` `cae_core/{__init__,errors}.py` | 2 | Replaced by `caelab_mesher.errors` |
| `RESTORED_DERIVED` Python modules | 4 | **Excluded.** Call sites were moved to public Gmsh/Netgen APIs or NumPy (section 2.1). |
| `AMBIGUOUS` helpers | 19 | Re-implemented from public documentation, or dropped when no extracted caller needs them (section 2.2). |
| `CLEAN` native kernels | 10 | Copied. `--version` was added (section 5). |
| `RESTORED_DERIVED` native sources (`native/reconstruction/{quad,tetra,qmorph}.{cpp,hpp}`) | 6 | **Excluded.** |
| Oracle fixtures / oracle tests | 46 / 37 | **Excluded.** None were copied. New tests were written (section 6). |

Two `CLEAN` modules moved between layers to remove reverse imports:

- `application/tet10_geometry.py` → `adapters/tet10_geometry.py`. Adapters imported it.
- `adapters/solidcraft_source.py` → `application/solidcraft_source.py`. It imported application code.

Layering is enforced by `tests/test_dependency_boundaries.py`:
`errors`/`assets` < `reconstruction` < `adapters` < `application`/`reports` < `cli`.

## 2. Replacements

### 2.1 `RESTORED_DERIVED` call sites

| Excluded module | Former use | Replacement (public source) |
|---|---|---|
| `reconstruction/native/tetra.py` and `native/reconstruction/tetra.{cpp,hpp}` | Tet quality values in `cad_volume_quality` | `reconstruction/tet_quality.py`. NumPy computes minimum altitude over longest edge, normalized to 1 for the regular tetrahedron (textbook geometry; Verdict-style normalization). |
| `reconstruction/native/quad.py` and `native/reconstruction/quad.{cpp,hpp}` | Quad shape metrics | `surface_geometry.quad_scaled_jacobian`. NumPy computes the minimum normalized corner Jacobian (Verdict quad scaled Jacobian definition). |
| `reconstruction/structured_surface.py` and `native/reconstruction/qmorph.{cpp,hpp}` | Mapped (transfinite) faces, and quad conversion for Quad-Dom/Quad-Only | Mapped faces are **not provided**; each face records the structured-unavailable reason. Quads come from `surface_geometry.convert_face_quads`, a greedy triangle-pair merge with a quality floor and fold limit. Edge seeding comes from `edge_partition.seed_parameters` (arc-length table plus geometric bias), passed to Netgen's public `Edge.partition` API. |
| `reconstruction/netgen_fill.py` | Netgen runtime discovery in `CadMeshJob` | `geometry_runtime.netgen_runtime()` (a `CLEAN` module). The worker uses only the public `netgen.occ.OCCGeometry.GenerateMesh(...)` and `MeshingStep` API. |

### 2.2 `AMBIGUOUS` helpers

| Helper | Status in caelab-mesher |
|---|---|
| `adapters/msh_worker.py` | Rewritten. An ASCII MSH 4.1 reader follows the Gmsh reference manual §10.1 (sections, entity blocks, element type table) and has a JSON CLI. |
| `application/storage.py` | Rewritten. Memory/disk preflight uses `/proc/meminfo`, cgroup v1/v2 limits, `GlobalMemoryStatusEx`, `os.sysconf` and `RLIMIT_AS`. Zip preflight uses `zipfile` metadata. |
| `application/surface_tet.py` | Rewritten as `adapters/surface_tet.py`, because adapters are its callers. It loads closed TRI3 surfaces, runs exact rational intersection predicates, computes tet metrics (signed volume, corner scaled Jacobian, edge ratio) and does interior Laplacian smoothing. |
| `reconstruction/cad_meshing.py` | Rewritten. `CadMesh`, an array audit, and a worker that calls the Netgen OCC public API. Unsupported request keys (`optimizer_checkpoint`, `wall_layers`) are rejected explicitly. |
| `reconstruction/cad_thickness.py` | Rewritten. It validates thickness fields (schema 1) and maps constant thickness per face exactly. Sampled fields are reported as unmapped and are not interpolated. |
| `reconstruction/surface_geometry.py` | Rewritten (see 2.1). |
| `reconstruction/native/_loader.py` | Rewritten. A `ctypes` loader that searches `CAELAB_MESHER_NATIVE_LIBRARY`, the package directory, then CMake build trees. |
| `reconstruction/runner/_windows.py` | Rewritten from the Win32 Job Object, Toolhelp32 and `ResumeThread` documentation, using `ctypes`. It imports cleanly on POSIX. |
| `reconstruction/worker_paths.py` | Rewritten with `importlib.util.find_spec`. |
| `native/reconstruction/CMakeLists.txt` and `common.hpp` | Rewritten. They build **only** the 5 `CLEAN` kernels plus `version.cpp` into `caelab_mesher_kernels`. |
| `reconstruction/native/surface.py` (and its kernel `native/reconstruction/surface_predicates.cpp`, which is not among the 10 `CLEAN` native files) | Not needed. Its only caller was replaced; exact predicates now live in `adapters/surface_tet.py`. |
| `application/structured_geometry.py`, `application/structured_mesh.py`, `application/recipe_io.py`, `application/feature_archives.py`, `reconstruction/cad_bindings.py`, `reconstruction/cad_mesh_ancestry.py` | Not needed. Their only callers were the structured-recipe adoption path (now `unsupported_source`) or `caelab-prep` document code. |
| `cae_core/document.py`, `product_identity.py` | Not needed. `cae_core.errors.PrepError` became `caelab_mesher.errors` (`MesherError`, with `PrepError` as an alias). |
| `radioss/deck.py` | Excluded (solver layer owned by `caelab-prep`). |

### 2.3 Other new modules

| Module | Purpose |
|---|---|
| `errors.py`, `assets.py` | Base error type, and the `AssetDigest`/`sha256_file` used for package bindings. |
| `adapters/calculix_blocks.py` | CalculiX `*NODE`/`*ELEMENT` block writers, written from the CalculiX CCX input-deck manual (free format, 16 entries per line, at most 20 characters per numeric field). They replace imports from the excluded solver gate. |
| `adapters/pyramid_free_package.py` | Package binding and inspection helpers, moved out of `application/pyramid_free.py` so adapters no longer import the application layer. |
| `application/generated_admission.py` | The mesher side of generated-solid admission (`tet4_to_hex8`, `pyramid_free`). Solver checks are injected (`solver_gate=`) by the caller. |
| `reconstruction/edge_partition.py`, `reconstruction/tet_quality.py` | See 2.1. |
| `reports.py`, `cli.py` | Reopen saved reports and archives; `caelab-mesher --version`. |

## 3. Leakage points removed

- `from ..cae_core.errors import PrepError` → `from ..errors import PrepError`.
- `product_identity` was removed. No module reads product branding.
- `adapters → application` reverse imports were resolved with the moves listed in section 1 and the new `adapters/pyramid_free_package.py` and `adapters/calculix_blocks.py`.
- The solver-adoption hooks became parameters. `read_native_admission(native, *, solver_gate=None)` no longer imports the solver layer.
- Every legacy environment variable, temp-directory prefix and runtime-config path was renamed to the `CAELAB_MESHER_*` / `caelab-mesher` namespace:
  - `CAELAB_MESHER_MEMORY_LIMIT_MIB`, `CAELAB_MESHER_DEADLINE_MONOTONIC`
  - `CAELAB_MESHER_RADIAL_BOUNDS`, `CAELAB_MESHER_PRECISE_BREP_WRITER`, `CAELAB_MESHER_OCCT_VOLUME_CHECK`
  - `CAELAB_MESHER_TET_OPTIMIZER_AUDIT`, `CAELAB_MESHER_GEOMETRY_CONFIG`
  - the `CAELAB_MESHER_RUNTIME=` probe prefix and the `CAELab/caelab-mesher/geometry/runtimes.json` config path

  This includes the strings in `cad_volume_quality.py` and `geometry_runtime.py`.
- `tests/test_forbidden_markers.py` scans every tracked file for the legacy product and tooling markers listed in the CONS-02 issue. It requires 0 hits, no `caelab_prep` string in `src/`, and no legacy-prefixed environment-variable literals.

## 4. Persisted compatibility

Saved packages must keep reopening. These **persisted values are unchanged on purpose**:

- Seed labels: `Gmsh Delaunay`, `Gmsh HXT after chord refinement`, `Gmsh placed Tet4`, `Gmsh two-face section sweep`, `Netgen OCC`, `REA Tet4 checkpoint`.
- Schemas: `rea-pyramid-free-completed-stream-v1`, `rea-pyramid-free-audit-resume-v1`, `independent-pyramid-free-v1`.
- Archive formats: `caelab-tet4-to-hex8` (versions 1–3) and `caelab-cad-mesh` (version 1).
- MSH comment keys written by the stream writer (`REA source CAD sha256`, `REA geometry provenance`), the OCCT volume tool output prefix, and the uuid5 namespace string used for mesh UUIDs.

`caelab_mesher.reports` classifies saved JSON documents. It validates the fields that reopening relies on. With `--verify-assets`, it re-hashes every file a report binds to, streaming straight from tar archives without unpacking them.

## 5. Native components

| Target | Sources | Dependencies | `--version` |
|---|---|---|---|
| `caelab_mesher_kernels` (shared library) | `corner_scores`, `facet_pairs`, `numeric_rows`, `size_field`, `tet_penalty`, `version.cpp` | none (C++20) | `caelab_mesher_kernels_version()` |
| `medial_distance` (shared library) | `medial/medial_distance.cpp` | Open CASCADE | `medial_distance_version()` |
| `occt_volume`, `precise_brep`, `radial_bounds` (executables) | `assembly/*.cpp` | Open CASCADE | `--version` / `-V` prints `<tool> 0.1.0 (OCCT x.y.z)` |
| `tools/build_native.py` | | CMake ≥ 3.20 | `--version` |

## 6. Verification

The tests are new; no oracle fixture or oracle test was used.

| Suite | What it checks |
|---|---|
| `test_dependency_boundaries.py` | AST import graph: no Qt, `caelab_prep`, `cae_core` or solver imports; layer order; excluded modules absent; module strings resolve; import without SDKs. |
| `test_forbidden_markers.py` | Marker scan with 0 hits required. |
| `test_base_modules.py`, `test_geometry_helpers.py`, `test_msh_worker.py`, `test_cli_and_cad_helpers.py` | Unit tests for rewritten helpers. |
| `test_native_kernels.py` | Native results agree with NumPy (finite-difference gradient for `tet_penalty`). |
| `test_reports.py` | Every seed label reopens, tampering is detected, tar streaming works, persisted identifiers are unchanged. |
| `test_mesh_controls.py`, `test_quality_criteria.py` | GEN-03 immutable controls and profiles, signed six-family diagnostics, variable-curvature SDK sizing, automatic and fixed washer counts, measured annulus refinement and invalid constraints. |
| `test_mesh_complex.py`, `test_tet_optimizer.py` | Labelled Tet4 incidence, atomic edits, legacy callers, analytic gradients, chart constraints, invariance and local optimization. |
| `test_phase2_consolidation.py` | Nine legacy entry points, signed trials, stable IDs under rotation and scale, reference and CAD rejection, compatibility-only dispatch. |
| `test_high_order_quality.py` | Seven quadratic bases, exact algebraic signs, false positives, adaptive bounds, reference permutations and coordinate transforms. |
| `test_msh22_and_order2_pipeline.py` | Ownership and group round trips, shared-edge elevation, singular CAD charts, backtracking, C3D10 read-back and sidecar tampering. |
| `test_general_pipeline.py`, `test_invariance_laws.py` | API and CLI publication, optional strict screening, asset reopening, transport and independent transformed CAD regeneration, including controlled traces. |
| `test_integration_gmsh.py` | STEP → pyramid-free package → reopen → CalculiX export; Gmsh surface → closed-surface loader. |
| `test_integration_netgen.py` | Box STEP through the isolated Netgen worker: Tri-Only, Quad-Dom, Quad-Only (2D) and Tet (3D), with exact area and volume. |
| `test_recovery_archives.py` | Reopens every JSON in `CAELAB_MESHER_RECOVERY_DIR/*.tar` (`CAELAB_MESHER_RECOVERY_VERIFY=1` re-hashes the bound files). |

**PR-C2 verification, 2026-12-15.** Windows reported
`403 passed in 147.74s (0:02:27)` across dependency boundaries, forbidden
markers, high-order quality, the C1 package suite and the new hybrid suite.
The full runs on implementation commit `522868d92718a165eac4d22aac50f2bb9e3af952`
ran sequentially and collected 842 cases each. Windows reported
`835 passed, 7 skipped in 472.74s (0:07:52)`. WSL Ubuntu reported
`831 passed, 11 skipped in 430.02s (0:07:10)`. Both environments skipped
six Netgen cases and one recovery archive case. WSL skipped an additional
four native-kernel cases because its optional build was absent.

See the [regeneration results](general-mesher-architecture.md#phase-3--general-hybrid-generation-and-curved-release)
for family counts, weighted fractions and measured transformation drift.
The C2 include checks are file and numerical read-backs. No native solver
campaign was run for this change.

**PR-C1 verification, 2026-12-15.** The final full `python -m pytest -q`
runs collected 793 cases each. Windows reported
`786 passed, 7 skipped in 603.40s (0:10:03)`. WSL Ubuntu reported
`782 passed, 11 skipped in 579.19s (0:09:39)`. Both skipped six Netgen
checks and one recovery archive check. WSL also skipped four optional
native kernel checks. The dependency and provenance gates passed unchanged.

**PR-B2 verification, 2026-12-15.** Both full `python -m pytest -q` runs
collected 750 cases, including 60 new consolidation cases. Windows passed
743 and skipped 7 in 307.25 seconds. WSL Ubuntu passed 739 and skipped 11
in 325.32 seconds. Both runs had zero failures. Both skipped six Netgen
cases and one recovery archive case. WSL also skipped four native kernel
cases because the optional library was absent. Dependency boundaries,
forbidden markers, Gmsh integration and transformed CAD regeneration passed.
The template tests intercept dispatch at the worker boundary. They do not
qualify the geometry of a production template replay.

**PR-B1 verification, 2026-12-15.** Both full `python -m pytest -q` runs
collected 690 cases, including 38 new kernel tests. Windows passed 683 and
skipped 7. WSL Ubuntu passed 679 and skipped 11. Both environments lacked
Netgen and recovery archives. WSL also lacked the optional native kernel
build. Neither run had a failure. The dependency and marker checks and all
CAD regeneration cases passed with the existing tolerances. See the
[benchmark record](general-mesher-architecture.md#phase-1--one-pipeline-and-dimensionless-core)
for raw quality and the remaining percentile shortfalls.

## GEN-06 provenance and verification

Issue #16 extends the existing pure product graph and worker-only CAD
adapter. No host dependencies, reference assets or new package layers were
introduced. The independent fixtures use Gmsh OCC primitives, sections,
sewn Bézier patches and Boolean fragments. The tools-only runner samples
Win32 Tool Help process ancestry and PSAPI working sets, or Linux procfs.
See [observations and gaps](benchmark-matrix-report.md). The regression
suite checks transformed one-sided, matched and annular partitions, shared
interface choices, seeded generators and fresh-process growth calculations.


Issue #18 adds independently written CAD sampling and sheet incidence
checks to the existing worker and a pure-array body-centred subdivision
in `reconstruction/product_tetrahedra.py`. It reuses the product topology
solver, TetComplex optimizer and exact polynomial certificate machinery.
The two additional OCC fixtures and their independent readback checks live
in the benchmark tool and tests. No comparison assets, GUI imports, solver
runtime dependencies or new native libraries were introduced. The separate
`mesh_cad` schema stays unchanged. See the [campaign](benchmark-matrix-report.md)
and [wire audit](general-mesher-architecture.md#standalone-wires-and-structural-members-gen-07-audit).

## GEN-08 provenance and verification

Issue #20 connects the existing Cartesian core and constrained tetrahedral
fill to `pipeline.mesh` through `adapters/solid_interior.py`. The adapter
works on the worker's classified CAD mesh and shares the field-hex boundary
inventory, face incidence and volume checks. Standalone workers retain
their defaults. No SDK import moved into the host process. No solver,
host UI, native dependency or comparison asset was added.

The linear INP permutation follows the cyclic base and apex convention
in the [Gmsh node ordering](https://gmsh.info/doc/texinfo/gmsh.html#Node-ordering)
and [Abaqus solid element library](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEELMRefMap/simaelm-r-3delem.htm).
The [CalculiX element reader](https://github.com/Dhondtguido/CalculiX/blob/master/src/elements.f#L147-L274)
limits native solver compatibility. The opted-in C3D5 section is for INP
interchange. `tests/test_unified_solid_hybrid.py` checks both saved formats,
literal include rows, per-region ownership, transformed BREP regeneration
and refusal of damaged or unauthorized transitions. The [measurements](benchmark-matrix-report.md)
separate the new interior probes from the nine-family sweep campaign.

## Issue #21 – planar edge divisions

GEN-07 disabled [Gmsh boundary size interpolation](https://gmsh.info/doc/texinfo/gmsh.html#Specifying-mesh-element-sizes)
even when an edge count supplied no sizing field. On the 10 × 10 × 10 STEP
case with four segments on edge 1, relative size 0.25 and seed 42, both
failing tetrahedra had four fixed surface nodes before Stage 4. Restoring
interpolation alone reproduced the uniform sizing result in Gmsh 4.15.2.
Maximum aspect ratio fell from 5.119 to 3.126 and maximum skew from
62.45° to 52.49°. The strict `calculix_structural` failure count fell from
two to zero with the same four saved segments. The corrected MSH matched
`c801917` byte for byte. After rotation and translation at scales 0.01, 1
and 100, all three meshes retained 205 tetrahedra and zero failures.

`occ_carriers.configure_sizing` now keeps the uniform bounds and SDK
defaults when there are no entity caps, field sources or transverse targets.
`tests/test_mesh_controls.py` checks the strict result and saved edge count
and verifies that a complete set of transverse links still refines free edges.

## Issue #24 – conformal stacked and stepped sweeps

At `0954a92` the 12-region reproduction exhausted 256 product assignments
on shared cap/wall conflicts. A split-cap product could also consume an
interface before the adjoining product supplied its chart. A monolithic
stepped shell had no single product map. The [layered sweep design](general-mesher-architecture.md#coupled-sweeps-and-stepped-extrusions-24)
records the bounded search and the common planar subdivision. The worker
also strips a UTF-8 BOM from a temporary STEP import copy while preserving
the original asset and its hash.

Gmsh 4.15.2, default sizing, linear `hex-dominant`, one CLI run each.
All six external inputs produced only Hex8 volume elements and passed
`reopen --verify-assets`. Times include the CLI and worker, excluding reopen.

| Input | Regions | Shared faces | Hex8 | Min SJ | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1×1×3 | 3 | 2 | 972 | 1.000000 | 3.13 |
| 2×2×1 | 4 | 4 | 324 | 1.000000 | 2.81 |
| 2×2×2 | 8 | 12 | 648 | 1.000000 | 2.86 |
| 2×2×3 | 12 | 20 | 972 | 1.000000 | 3.13 |
| Stepped solid | 1 | 0 | 68,880 | 0.330840 | 26.88 |
| Pre-split solid | 11 | 10 | 68,832 | 0.330840 | 24.78 |

The two stepped cases had minimum Hex8 SICN 0.193849. Respectively 7 and
22 face or region measurements missed the 0.45 median SICN target. These
single runs establish regression coverage only. The synthetic cases in
`tests/test_layered_sweep.py` generate their own CAD, including a rotated
rib, bored cylindrical boss, stepped planar walls and a 32-region stack.

## 7. Known limitations

GEN-03 [Track 1](commercial-and-academic-meshing-reference.md) adds independent
implementations based on public documentation and papers. The older advanced
CAD adapter and saved-package identifiers are unchanged. Quality presets are
project screening policies. Solver behavior and interactive adoption remain downstream.

- The older Netgen adapter has no mapped/transfinite structured faces. Its Quad-Dom/Quad-Only modes use triangle pairing plus the planar strip completion in `quad_strips`. Quad-Only can still leave triangles on faces that cannot be completed; the per-face diagnostics report them.
- Sampled (non-constant) CAD thickness fields are reported as unmapped and are not interpolated.
- The structured-recipe source kind (`structured_recipe`) returns `unsupported_source`.
- Admission of hybrid or revolved generated solids is left to `caelab-prep`.
- The worker rejects resumable optimizer checkpoints and boundary layers (`wall_layers`).
- The Open CASCADE tools need OCCT 7.7 or newer, because they use the exact-check `BRepCheck_Analyzer` overload. CI builds them against conda-forge OCCT 8.0; Ubuntu 24.04's OCCT 7.6 packages are rejected at configure time.
- PyPI has no Gmsh wheel for Linux aarch64. On that platform, install Gmsh from conda-forge or the Gmsh SDK and install this package with `--no-deps`.
