# caelab-mesher

A standalone, geometry-bound finite element mesher for the CAELab toolchain. It has no Qt dependency and is licensed under Apache-2.0.

- **Inputs**: CAD geometry (`STEP` / `BREP` / `IGES`)
- **Outputs**: neutral meshes (ASCII MSH 4.1 or 2.2 with metadata), diagnostics JSON, and CalculiX mesh includes
- **Backends**: [Gmsh](https://gmsh.info) (required) and [Netgen/NGSolve](https://ngsolve.org) (optional), plus optional Open CASCADE command-line tools
- **Status**: Stage 2 clean extraction (CONS-02). See [docs/extraction-report.md](docs/extraction-report.md).

## Licensing and Backend Obligations

- `caelab-mesher` source code is licensed under the **Apache License, Version 2.0** (see `LICENSE`).
- **Gmsh** (required backend) is licensed under **GPL-2.0-or-later** with an exception. When distributed together with Apache-2.0 code as a combined binary or bundle, the combined distributable work incorporating Gmsh is conveyed under **GPL-3.0** terms for the Gmsh-combined part.
- For online binary distribution, distributors must provide access to the matching Corresponding Source (under **GPLv3 §6(d)**), e.g. for Gmsh `4.15.2`: `https://gmsh.info/src/gmsh-4.15.2-source.tgz`.
- **Netgen/NGSolve** (optional backend) retains its own license terms (LGPL).

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install .                 # numpy, scipy, gmsh, filelock
pip install ".[netgen]"       # optional Netgen OCC backend
caelab-mesher --version
```

PyPI has no Gmsh wheel for Linux aarch64. On that platform, use the Gmsh SDK or conda-forge `gmsh` and install with `pip install --no-deps .`.

## Native components (optional)

```bash
python tools/build_native.py                          # caelab_mesher_kernels (C++20, no dependencies)
python tools/build_native.py --occt --occt-prefix ... # also occt_volume, precise_brep, radial_bounds, medial_distance (OCCT >= 7.7)
```

Each wrapper falls back to NumPy when the kernel library is missing. To use a library from somewhere else, set `CAELAB_MESHER_NATIVE_LIBRARY` to its path.

## Generate a linear mesh (Phase 1)

```console
caelab-mesher mesh domain.step --output run --h-max-rel 0.04 --calculix
caelab-mesher mesh sheet.brep --unit cm --output skin --dimension 2 --strategy tri
caelab-mesher reopen --verify-assets run
```

```python
from pathlib import Path
from caelab_mesher.pipeline import MeshRequest, Sizing, mesh

result = mesh(MeshRequest(Path("domain.step"), Path("run-api"),
                          sizing=Sizing(.04, .02, .25), calculix=True))
print(result.mesh_path, result.report_path, result.manifest_sha256)
```

Use a **new directory** for each run. The linear elements can follow planar or curved
OCC geometry, including circular holes, periodic faces, cones and fillets. Use a
single free patch, an imprinted assembly of strictly convex planar panels with
straight edges, a solid skin or conformal solids. Use `tri` or `quad-dominant`
for dimension 2 and `auto`, `tet` or `hex-dominant` for dimension 3. STEP and IGES import in millimetres. BREP
requires the actual coordinate unit (`mm`, `cm` or `m`). The worker preserves that unit.
Independent interfaces and surface includes return errors.

The maximum target is `h_max_rel` times the intrinsic diameter. On curved CAD the
diameter uses sampled support points. Curvature and turning caps reduce the
target locally, with distance fields for gradation. `h_min_rel` bounds the field.
Collapsed chart endpoints use a finite size floor. For periodic ruled patches
with a single tip, the worker connects graded rings to one physical vertex.
The report lists explicitly meshed patches in `support.radial_faces`.
The worker projects the restored mesh onto the original CAD and checks the normal
at every facet centroid. `deviation_over_h` limits sampled chord and facet
deviation. The node residual limit is also capped at 1e-7. Both ratios use the
entity size cap, which can exceed the local SDK field near a pole. These samples
do not certify the entire surface. The optional integer `budget` limits the published top-dimensional
element count. A progress callback receives `(stage, completed, 6)`. Cancellation
accepts a predicate or event and raises `pipeline.CancelledError`, a `MesherError`.

The default profile publishes the captured CAD, ASCII 4.1 `mesh.msh`, optional C3D4 `mesh.inp`,
canonical `report.json` and detached `manifest.sha256`. The report contains the sorted
asset hashes. Keep the returned digest separately to identify the original package.
Acceptance covers the [Phase 1 checks](docs/general-mesher-architecture.md#phase-1--one-pipeline-and-dimensionless-core).
Review `summary.missed_benchmark_targets` for release percentile failures.
`summary.cad_angle_limits` records the raw SJ, ceiling and attainment at each
proven acute corner. The 0.025 floor still applies to all other corners and to SICN.

`mesh` prints one JSON object on stdout and progress on stderr. Exit codes are
0 for publication, 2 for invalid or unsupported requests, 3 for geometry or
verification failure, 4 for backend or resource failure and 130 for cancellation.

## Generate and reopen a quadratic mesh (GEN-05, PR-C1)

```console
caelab-mesher mesh domain.step -o curved --order 2 --msh-version 2.2 --calculix
caelab-mesher mesh sheet.brep --unit mm -o patch --dimension 2 --strategy tri --order 2
caelab-mesher reopen --verify-assets curved
```

```python
from pathlib import Path
from caelab_mesher.pipeline import MeshRequest, mesh
from caelab_mesher.adapters.msh_writer import read_msh_package

result = mesh(MeshRequest(Path("domain.step"), Path("curved-api"),
                          order=2, msh_version="2.2", calculix=True))
data = read_msh_package(result.mesh_path)
print(result.sidecar_path, result.calculix_path, result.summary["high_order"])
```

Both orders support either MSH version. Keep `mesh.msh22.meta.json` beside
`mesh.msh` for 2.2. A raw 2.2 reader sees the elementary tag and first
physical tag. The package reader restores the rest of the 4.1 reader's
entity, ownership and group data. The detached manifest covers the companion.

Order 2 shares one node per edge across Line3, Tri6, Quad8, Tet10, Hex20 and Wedge15. The worker
evaluates curve parameters and projects surface midsides onto trimmed CAD.
If projection folds a cell, the worker damps the shared displacement and can
redistribute midsides in the surface chart. It refuses unresolved cells or
excessive CAD residuals. Inspect `summary.high_order` for backtracking,
redistribution, remaining damping factors and normalized projection errors.
The verifier repeats the signed checks on the serialized MSH and on the
rounded CalculiX include after reversing each element permutation.

The [quadratic certificate](docs/general-mesher-architecture.md#phase-3--general-hybrid-generation-and-curved-release)
covers local Jacobians over each entire reference cell. Orientation against
varying CAD normals and CAD distance are sampled. Global overlap and
continuous CAD error bounds remain open.

## Generate a mixed mesh (GEN-05, PR-C2)

```console
caelab-mesher mesh sheet.brep --unit mm -o skin-q --dimension 2 --strategy quad-dominant --order 2
caelab-mesher mesh solid.step -o swept --strategy hex-dominant --order 2 --msh-version 2.2 --calculix
caelab-mesher reopen --verify-assets swept
```

| Request | Order 1 | Order 2 |
|---|---|---|
| `quad-dominant` | Quad4 and residual Tri3 | Quad8 and residual Tri6 |
| `hex-dominant` | Hex8, Wedge6 and fallback Tet4 | Hex20, Wedge15 and fallback Tet10 |
| Volume include | C3D8, C3D6, C3D4 | C3D20, C3D15, C3D10 |

Both strategies accept ASCII 4.1 and 2.2 with the same sidecar rules.
Use the same strategy strings in `MeshRequest`. The worker protects CAD
traces while pairing triangles. It tests cap and wall connectivity, solves
integer divisions and validates swept columns against the original CAD.
Each shared face has a single mesh. If an interface cannot conform or a
sweep fails certification, the worker can release the connected regions
to tetrahedral fill. Both orders use this pyramid-free policy by default.

For stepped extrusions, the worker looks for parallel caps and straight
rulings in the CAD frame. It imprints the cap outlines on one plane,
meshes that plane once and lifts the occupied patches through each height
band. Adjacent solids share interface nodes. Cuts inside a single solid
create no extra CAD regions. Look for `method = layered`, `bands` and
`caps` in `summary.hybrid.products`. This path supports line and circular
trims on planes and cylinders with automatic sizing. Explicit CAD controls
or a minimum size retain the existing product and fallback paths.

Read `summary.hybrid.region_strategies` and `fallback_reasons` by CAD tag.
The strategy is a request. A valid all-tetrahedral result has
`hex_volume_fraction = 0`. The fractions weight elements by integrated volume
and exterior surface area. Internal material interfaces contribute no exterior
area. The 90% hex target applies to the certified sweepable benchmark cases.
Arbitrary polycube decomposition and the full [release matrix](docs/general-mesher-architecture.md#3-benchmark-and-invariance-matrix)
remain open. The include lists one section per present volume type. See
`verification.calculix.types` in the report and `type` for a single section.

## Fill an unsweepable solid with a hex core (GEN-08, experimental)

> **Experimental, opt-in feature (disabled by default):** `allow_pyramids=True`
> generates Pyramid5 transition elements (`C3D5` / `/PYRA5`) that are rejected
> by default stock target solvers (including stock CalculiX 2.24). Keep
> `allow_pyramids=False` for standard production meshing and solver compatibility.

```console
caelab-mesher mesh solid.step -o mixed --strategy hex-dominant --allow-pyramids --msh-version 2.2
caelab-mesher reopen --verify-assets mixed
```

In Python use `mesh(MeshRequest(source, output, strategy="hex-dominant", allow_pyramids=True))`.
The option applies only to 3D `hex-dominant`. Each connected component
tries a conformal sweep first. For an unswept region at order 1 the worker
holds the original CAD triangles fixed and fills around a Cartesian Hex8
core with Pyramid5 transitions and a Tet4 outer layer. Both MSH packages
preserve node ownership. Check `summary.hybrid.interiors` for each
`hex_core` region, its sweep rejection and interface counts. The measured
hex volume share can be small.

If the worker cannot certify a mixed interior it raises `MesherError`.
Order 2 sweeps remain available. A request that needs quadratic pyramids
fails explicitly. Leave `allow_pyramids=False` for the standard tetrahedral
fallback and for solvers that require pyramid-free meshes. The separate
`mesh_cad` API retains its existing return schema.

**Solver compatibility.** With `--calculix`, a Pyramid5 produces an opt-in
`C3D5` section for pyramid-capable INP readers. The [stock CalculiX 2.24
element reader](https://github.com/Dhondtguido/CalculiX/blob/master/src/elements.f#L147-L274)
does **not** accept `C3D5`. The include and report flag this limitation.
Readback checks IDs, connectivity and signed geometry on rounded coordinates.
It does not run a solver.

## Adaptive surfaces and thin solids (GEN-07)

Curved surface meshing can retry with finer local targets when sampled
chords or facet centroids exceed their CAD budgets. See
`support.surface_refinements` for the attempted targets. The verification
denominator stays fixed. On thin products, prescribe equal divisions on
the complete set of cross-wall curves to propagate the gap resolution
into the surrounding mesh. Compatible curved `tet` products can use a
body-centred subdivision, with the selected charts in `support.tet_products`.
The output still contains triangles and tetrahedra at the requested order.

For a sheet junction, imprint the common CAD edge before import. All
incident panels must use that edge and its nodes, including midsides.
Standalone wire generation and beam/truss includes remain unsupported.
See the [wire audit](docs/general-mesher-architecture.md#standalone-wires-and-structural-members-gen-07-audit)
for the outstanding checks. The separate `mesh_cad` return schema is unchanged.

## Multi-patch products and measurements

Logical caps can span adjacent tangent patches. The saved mesh keeps
individual face and curve labels. `summary.hybrid.products` records the
selected source and target tags, zero-based rank and locally preferred caps.
A bounded component search checks shared roles and solves one integer system
before installing any edge counts. Certification can still reject a product.

```console
python tools/benchmark_matrix.py --smoke --output build/smoke
python tools/benchmark_matrix.py --matrix --output build/matrix
python tools/benchmark_matrix.py --full --output build/full
```

The nine fixtures include an oblique sheet junction and a thin ribbed
housing with a filleted flange and a through-bore. The runner reads the
saved seam chains and samples cell crossings through both walls and the rib.
Use a fresh output directory. Smoke uses linear interior cases and one
measurement per resolution. Matrix covers both orders and both strategies
on interior BREP cases, plus five measurements after each warm-up. Full
also includes endpoint and held-out vectors, BREP/STEP/IGES attempts,
both MSH encodings and 54-frame regeneration orbits. This is a large
offline campaign; per-frame results stream to separate JSONL files.
Smoke caps each matrix request at 15 seconds instead of 120; timeouts fail.
Keep the CAD, worker logs, packages, `matrix.json` and `matrix.md` together.
The [Windows observations](docs/benchmark-matrix-report.md) distinguish
published output, measured checks and open Section 3 gates.


## CAD controls and quality screening (GEN-03, PR-A)

The optional `MeshRequest.controls` accepts a frozen `MeshControls` or its JSON object.
Use tags from the conformal CAD import recorded in `support`. A different CAD revision
may assign different tags. For example, save this as `controls.json` to request
eight segments on edge 1 and a local cap of 3% of the diameter on face 2.

```json
{"edge_divisions":[{"edge_tags":[1],"divisions":8}],
 "entity_sizing":[{"dimension":2,"entity_tags":[2],"h_max_rel":0.03}]}
```

```console
caelab-mesher mesh domain.step -o screened --controls-file controls.json --criteria-profile general_linear
caelab-mesher reopen --verify-assets screened
```

If the only control on straight-edged planar geometry is a single edge
division, Gmsh keeps its default boundary size interpolation and enforces
the requested segment count. Entity sizing and complete sets of cross-wall
divisions can also control the surrounding mesh.

Omit `circumferential_divisions` on a washer to select an even segment count
from the rim's turning and chord limits. An explicit count remains fixed and
can fail verification. Global curvature rules also refine local high-curvature
regions through Gmsh's curvature sizing.

`MeshRequest.criteria` accepts `general_linear`, `radioss_explicit`, `calculix_structural`,
a frozen `QualityCriteria` or its JSON object. Use `--criteria-file profile.json` for a
custom profile. Inspect `summary.criteria_evaluation` for the mean penalty (lower is
better), failing IDs and per-entity results. Presets warn by default. A custom
`"strict": true` prevents publication on any failure. Existing geometry and signed
quality gates always apply. See the [control schema, metric definitions and sources](docs/commercial-and-academic-meshing-reference.md)
for curvature, washer sizing, locks, solver limitations and the phase roadmap.

## Improve a Tet4 mesh (GEN-04, Phase 2 complete)

Tetrahedral regions in three-dimensional `mesh()` jobs run a bounded Stage 4 pass in the worker's
unit-diameter frame. Exterior triangles, shared interfaces and CAD locks stay
fixed. The report records operation counts and raw minimum and nearest-rank
median SJ and SICN in `certification.optimization.stage4`. A fixed skin can
prevent further improvement. Check the published quality and missed targets.

For local work, supply finite points, zero-based oriented Tet4 connectivity
and one integer material label per cell. The two operations below update the
complex in place. Each selection uses the **current zero-based row indices**.
A committed edit can compact the rows. QI summaries number each snapshot from 1.

```python
from caelab_mesher.reconstruction.mesh_complex import TetComplex
from caelab_mesher.reconstruction.tet_optimizer import fix_quality, reconstruct_cavity

domain = TetComplex(points, tetrahedra, region_ids)
result = fix_quality(domain, criteria="general_linear", max_work=128)
failing = result.after_evaluation["failing_element_ids"]
if failing:
    patch = reconstruct_cavity(domain, [failing[0] - 1], rings=1)
    print(patch.to_dict())
```

`fix_quality` starts at failing cells and includes all neighbors affected by
a move. `reconstruct_cavity` expands by face adjacency within a material and
pins the selected shell. Both accept additional node indices or edge and face
tuples in `locked_entities`. Pass a physical `h_ref` for size-based criteria.
Use `allow_tangled=True` on construction only for a consistently oriented
complex with misplaced vertices. Check the reported determinant after repair.
An infeasible solve can leave defects. A cancellation predicate or event raises
`InterruptedError` and leaves the input revision intact.

PR-B2 completes the [nine-pass consolidation](docs/general-mesher-architecture.md#phase-2-consolidation-of-the-nine-repair-passes).
Fixed-skin, chart-constrained and paired trials use the same incidence and
signed metrics. A fixed-facet obstruction supplies edge and surface feedback.
A tolerance study still requires the original CAD and explicit displacement cap.

Public `mesh()` requests cannot select legacy templates. The pyramid-free Gmsh
worker accepts `--allow-two-face-template` for explicit replay. The industrial
worker requires both `--ruled` and `--allow-ruled-template`. The advanced CAD
adapter requires `structured_blocks=True, block_partition="revolved"` for a
revolved partition. Existing report readers remain available.

## Reopen saved reports

```bash
caelab-mesher reopen path/to/package            # one report folder or report.json
caelab-mesher reopen --verify-assets saved.tar  # every JSON in an archive, with SHA-256 bindings
```

## Tests

```bash
pip install ".[test]"
python -m pytest                                  # unit + Gmsh integration
CAELAB_NETGEN_PYTHON=/path/to/python python -m pytest -m netgen
CAELAB_MESHER_RECOVERY_DIR=~/saved python -m pytest -m recovery
```

`tests/test_phase2_consolidation.py` covers all nine passes, signed trial
arrays, transformed decisions, failed CAD checks and the three replay guards.
The suite includes an AST dependency-boundary test (no Qt, host-application or solver-layer imports) and a forbidden-marker scan.
Control and criteria tests cover all six linear quality families, fresh planar and
curved CAD regeneration, saved edge counts, CLI errors and verified reopening.
The quadratic tests compare seven sets of reference gradients with Gmsh,
exercise cancellation and subdivisions, and regenerate curved periodic solids
at three scales. They also check shared midsides, both MSH versions, sidecar
tampering and the three quadratic CalculiX permutations.
`tests/test_hybrid_quad_and_sweep.py` regenerates skewed and split products,
checks mixed interface incidence and exercises the continuation parser.

## Environment variables

| Variable | Purpose |
|---|---|
| `CAELAB_NETGEN_PYTHON`, `CAELAB_NETGEN_ROOT`, `CAELAB_NETGEN_PREFIX` | Python runtime used for Netgen workers |
| `CAELAB_MESHER_GEOMETRY_CONFIG` | Path of the runtime configuration JSON |
| `CAELAB_MESHER_NATIVE_LIBRARY` | Explicit kernel library |
| `CAELAB_MESHER_MEMORY_LIMIT_MIB`, `CAELAB_MESHER_DEADLINE_MONOTONIC` | Worker limits (set by the parent process) |
| `CAELAB_MESHER_RADIAL_BOUNDS`, `CAELAB_MESHER_PRECISE_BREP_WRITER`, `CAELAB_MESHER_OCCT_VOLUME_CHECK` | Paths of the Open CASCADE tools |

## Repository Ownership (4-Repo Architecture)

| Repository | Owned Scope | Current Status |
|---|---|---|
| **caelab-mesher** (this repo) | Standalone CAD mesher, report reopening CLI and C++20/OCCT kernels | `PUBLIC`, Apache-2.0. Phase 2 complete. GEN-05 adds quadratic simplices, mixed surface and swept volume generation and MSH 2.2 packages. |
| `caelab-prep` | Shared CAE core, desktop preprocessor GUI, solver gates, adoption and undo | PR #106 merged. Consumes the public `caelab-mesher` package. |
| `caelab-workbench` | Project workspace, solver runner, result viewer, expert chat, MDO and Windows bundle | PR #151 merged. |
| Upstream equivalence reference repo | Original-product equivalence benchmarks and reference records | Stage 3A PR #31 merged. |
