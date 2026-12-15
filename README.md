# caelab-mesher

A standalone, geometry-bound finite element mesher for the CAELab toolchain. It has no Qt dependency and is licensed under Apache-2.0.

- **Inputs**: CAD geometry (`STEP` / `BREP` / `IGES`)
- **Outputs**: neutral meshes (`MSH 4.1`), diagnostics JSON, and CalculiX mesh includes
- **Backends**: [Gmsh](https://gmsh.info) (required) and [Netgen/NGSolve](https://ngsolve.org) (optional), plus optional Open CASCADE command-line tools
- **Status**: Stage 2 clean extraction (CONS-02). See [docs/extraction-report.md](docs/extraction-report.md).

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

Use a **new directory** for each run. This profile accepts planar faces with straight trims,
including a single sheet, a solid skin or conformal solids. Use `tri` for dimension 2
and `auto` or `tet` for dimension 3. STEP and IGES import in millimetres. BREP
requires the actual coordinate unit (`mm`, `cm` or `m`). The worker preserves that unit.
Independent interfaces, curved supports, dominant families, order 2, MSH 2.2
publication and surface includes return errors.

The constant target is `h_max_rel` times the intrinsic support diameter. It satisfies
any positive gradation bound. `h_min_rel` bounds the field and `deviation_over_h`
limits the measured carrier residual, capped at 1e-7. Neither sets an edge-length
guarantee. The optional integer `budget` limits the published top-dimensional
element count. A progress callback receives `(stage, completed, 6)`. Cancellation
accepts a predicate or event and raises `pipeline.CancelledError`, a `MesherError`.

Success publishes the captured CAD, ASCII 4.1 `mesh.msh`, optional C3D4 `mesh.inp`,
canonical `report.json` and detached `manifest.sha256`. The report contains the sorted
asset hashes. Keep the returned digest separately to identify the original package.
Acceptance covers the [Phase 1 checks](docs/general-mesher-architecture.md#phase-1--one-pipeline-and-dimensionless-core).
Review `summary.missed_benchmark_targets` for release percentile failures.

`mesh` prints one JSON object on stdout and progress on stderr. Exit codes are
0 for publication, 2 for invalid or unsupported requests, 3 for geometry or
verification failure, 4 for backend or resource failure and 130 for cancellation.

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

The suite includes an AST dependency-boundary test (no Qt, host-application or solver-layer imports) and a forbidden-marker scan.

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
| **caelab-mesher** (this repo) | Qt-free, host-free standalone CAD mesher, recovery reopen CLI, and C++20/OCCT kernels | **Stage 2 active** (`PR #2`, Apache-2.0, `PRIVATE`) |
| `caelab-prep` | Canonical shared CAE core, desktop preprocessor GUI, solver gates, adoption & Undo | Active (`PR #102` merged) |
| `caelab-workbench` | Project workspace, solver runner, result viewer, expert chat, MDO, Windows bundle | Active (`PR #151` merged) |
| Upstream equivalence reference repo | Original-product equivalence benchmarks, `RESTORED_DERIVED` & oracle records | Transitioning to reference role (`Stage 3A` pending) |
