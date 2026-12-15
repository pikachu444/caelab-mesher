"""Explicit mesh tolerance study on an audited, source-bound Tet4 seed.

Run again with --resume after an interruption. A newly positioned but exactly
parametric reference and the tolerance-adjusted candidate are separate files.
Thresholds apply to every Tet. A local trial is never a published result.
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

from .surface import (
    atomic_json,
    configure_limits,
    digest,
    load_json,
    work_lock,
)


def _reproject(model, ids, original, candidate, tet, protected=()):
    """Try the residual stars on their actual CAD charts, before regularization."""
    import numpy as np

    from caelab_mesher.adapters.gmsh_joint_repair import _chart
    from caelab_mesher.reconstruction.tet_envelope import FLOORS
    from caelab_mesher.reconstruction.tet_joint_repair import _trial
    from caelab_mesher.reconstruction.tet_seed_smoothing import tet_quality

    q = np.vstack([tet_quality(candidate[tet[i:i+16384]]) for i in range(0, len(tet), 16384)])
    weak = tet[(q < FLOORS).any(axis=1)]
    if not len(weak):
        return []
    if len(weak) > 128:
        raise ValueError(f'Refine further before CAD relocation, {len(weak)} Tet remaining')
    charts, curves = {}, {}
    for i in np.setdiff1d(np.unique(weak), protected):
        _, params, dim, tag = model.mesh.getNode(int(ids[i]))
        if dim in (1, 2):
            charts[i] = _chart(model, dim, tag, params)
            if dim == 1 and tag not in curves:
                labels, _, values = model.mesh.getNodes(1, tag)
                order = np.argsort(values)
                curves[tag] = (np.searchsorted(ids, labels[order]), values[order])
    if not charts:
        raise ValueError('No movable CAD nodes in residual')
    nodes = np.array(sorted(charts))
    mask = np.zeros(len(ids), bool)
    mask[nodes] = True
    cells = tet[mask[tet].any(axis=1)]
    trial = candidate.copy()
    trial[nodes] = original[nodes]
    trials = _trial(trial.copy(), cells, nodes, charts, FLOORS, lambda: None)
    for xyz, params in trials or ():
        if not all(charts[n].inside(params[n]) for n in nodes):
            continue
        if any(np.any(np.diff([params[n][0] if n in params else u
                               for n, u in zip(chain, values)]) <= 0.)
               for chain, values in curves.values()):
            continue
        trial[nodes] = xyz
        if np.all(tet_quality(trial[cells]) >= FLOORS):
            for n in nodes:
                model.mesh.setNode(int(ids[n]), trial[n], params[n])
            candidate[nodes] = xyz
            return nodes.tolist()
    raise ValueError('CAD relocation did not satisfy all residual stars')


def _reference(gmsh, args, seed, binding):
    import numpy as np

    from caelab_mesher.adapters.gmsh_joint_repair import _load
    from caelab_mesher.adapters.pyramid_free_mesh import _indexed_mesh
    from caelab_mesher.reconstruction.tet_envelope import propose

    work = args.work
    if args.candidate_of:
        from .industrial_original_guard import patch_indices
        from .industrial_skin import candidate_geometry
        model = _load(gmsh, args.source)
        gmsh.merge(str(seed))
    else:
        model = _load(gmsh, args.source, seed)
    for name, value in [('Mesh.SaveAll', 1), ('Mesh.SaveParametric', 1),
                        ('Mesh.Binary', 1), ('Mesh.MshFileVersion', 4.1)]:
        gmsh.option.setNumber(name, value)
    p, blocks = _indexed_mesh(model)
    ids = np.sort(model.mesh.getNodes()[0])
    solid, = model.getEntities(3)
    tet = blocks[solid]
    skin = np.vstack([rows for (d, _), rows in blocks.items() if d == 2])
    vertices = np.unique(np.concatenate([v.ravel() for (d, _), v in blocks.items() if d == 0]))
    protected = []
    if args.candidate_of:
        protected = patch_indices(model, ids, args.candidate_of, binding['recovery'])
        vertices = np.union1d(vertices, protected)
    inserted = 0
    moved = []
    if args.repair_complex and args.phase == 'reference':
        from caelab_mesher.adapters.gmsh_paired_cavity import install_reference
        from caelab_mesher.reconstruction.tet_envelope import separate_skin
        info = load_json(work / "plan.json")
        plan = work / "plan.npz"
        if info["binding"] != binding or digest(plan) != info["sha256"]:
            raise ValueError('Coupled repair inputs or proposal checkpoint changed')
        with np.load(plan, allow_pickle=False) as data:
            reference, candidate, tet = data['reference'], data['candidate'], data['tet']
            splits = data['surface_splits']
        inserted = len(reference)-len(p)
        moved = install_reference(model, reference, tet, splits, vertices)
        p, blocks = _indexed_mesh(model)
        ids = np.sort(model.mesh.getNodes()[0])
        skin = np.vstack([rows for (d, _), rows in blocks.items() if d == 2])
        touched = np.zeros(len(p), bool)
        touched[moved] = True
        candidate, contacts = separate_skin(p, candidate, tet, skin, vertices,
                                            args.tolerance_mm, changed_nodes=touched)
        atomic_json(work / "separation.json", contacts)
    else:
        candidate, history = propose(p, tet, skin, vertices, args.tolerance_mm)
        atomic_json(work / "trials.json", history)
    if args.phase == "plan":
        from caelab_mesher.adapters.gmsh_paired_cavity import repair_complex
        reference, candidate, tet, splits, steps = repair_complex(
            model, p, candidate, blocks, vertices, protected, args.tolerance_mm)
        pending = work / "plan.pending.npz"
        np.savez(pending, reference=reference, candidate=candidate, tet=tet,
                 surface_splits=np.asarray(splits, np.int64).reshape(-1, 3))
        if digest(seed) != binding["seed"] or digest(args.source) != binding["source"]:
            raise ValueError("Source changed during planning")
        plan = work / "plan.npz"
        pending.replace(plan)
        atomic_json(work / "plan.json", {'binding': binding, 'sha256': digest(plan), 'history': steps})
        print("coupled proposal", len(tet), "cells", flush=True)
        return
    if args.refine_stars:
        from caelab_mesher.reconstruction.tet_paired_cavity import refine_pair
        refined, candidate, tet, stats = refine_pair(p, candidate, tet, skin, vertices,
                                                    args.tolerance_mm)
        atomic_json(work / "refinement.json", stats)
        inserted = stats['insertions']
        if inserted:
            added = np.arange(int(ids[-1])+1, int(ids[-1])+inserted+1, dtype=ids.dtype)
            model.mesh.addNodes(*solid, added, refined[len(p):].ravel())
            ids = np.r_[ids, added]
            model.mesh.removeElements(*solid)
            model.mesh.addElementsByType(solid[1], 4, [], ids[tet].ravel())
            p = refined
    moved.extend(_reproject(model, ids, p, candidate, tet, protected))
    if digest(seed) != binding["seed"] or digest(args.source) != binding["source"]:
        raise ValueError("Source changed during optimization")
    print('parametric relocations', len(moved), flush=True)
    if args.candidate_of:
        geometry = candidate_geometry(model, binding['recovery'], args.candidate_of)
        if geometry != binding['recovered_geometry']:
            raise ValueError("Changed a protected patch during relocation")
        if not moved and not inserted and not args.repair_complex:
            import shutil
            destination = work / 'reference.msh'
            shutil.copyfile(seed, destination)
            if digest(destination) != binding['seed']:
                raise ValueError("Seed changed while copying the reference")
            checkpoint = {'path': destination.name, 'sha256': binding['seed'],
                              'audit': load_json(args.previous / 'result.json')['seed']['audit']}
        else:
            checkpoint = _private_reference(gmsh, args.source, work, geometry)
    else:
        # The following publish phase always performs the independent CAD
        # re-import, even for an unmodified original STEP. Keep the same
        # pre-write audit and exact MSH snapshot comparison for every mode.
        checkpoint = _private_reference(gmsh, args.source, work, None)
    proposal = work / "proposal.npy"
    with proposal.open("wb") as f:
        np.save(f, candidate, allow_pickle=False)
    atomic_json(work / "reference.json", {'binding': binding, 'reference': checkpoint,
                'relocated': len(moved), 'relocated_rows': moved, 'proposal': digest(proposal)})
    print("saved parametric reference", flush=True)


def _private_reference(gmsh, source, work, geometry):
    """Keep full pre-write CAD audit here, fresh CAD readback in the publish worker."""
    import numpy as np

    from caelab_mesher.adapters.gmsh_joint_repair import _measure, _snapshot
    from caelab_mesher.adapters.pyramid_free_provenance import bind_gmsh_seed

    pending = work / 'reference.pending.msh'
    audit = _measure(gmsh.model)
    expected = _snapshot(gmsh.model)
    gmsh.write(str(pending))
    bind_gmsh_seed(pending, source, geometry_provenance=geometry)
    gmsh.clear()
    gmsh.merge(str(pending))
    actual = _snapshot(gmsh.model)
    if actual.keys() != expected.keys() or any(not np.array_equal(actual[k], expected[k]) for k in actual):
        raise ValueError("Private reference changed during serialization")
    destination = work / 'reference.msh'
    pending.replace(destination)
    return {'path': destination.name, 'sha256': digest(destination), 'audit': audit}


def run_phases(command, work, *, resume, repair_complex):
    """Propagate native worker timeouts directly to the supervising process."""
    if not resume or not (work / 'reference.json').is_file():
        if repair_complex and (not resume or not (work / 'plan.json').is_file()):
            subprocess.run([*command, "--phase", "plan"], check=True)
        subprocess.run([*command, "--phase", "reference"], check=True)
    subprocess.run([*command, "--phase", "publish"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--tolerance-mm", type=float, required=True)
    parser.add_argument("--candidate-of", type=Path, help="Require the original STEP for a ruled BREP")
    parser.add_argument("--seconds", type=float, default=235.)
    refinement = parser.add_mutually_exclusive_group()
    refinement.add_argument("--repair-complex", action="store_true",
                            help="Try coupled insertions, flips, splits and CAD curve relocation")
    refinement.add_argument("--refine-stars", action="store_true",
                        help="Subdivide weak cavities on reference and trial meshes together")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--phase", choices=("plan", "reference", "publish"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance_mm) or args.tolerance_mm <= 0:
        parser.error("An explicit positive tolerance in mm is required")
    if args.phase is None:
        # Independently recoverable, resource-limited processes. Each
        # inherits any earlier absolute deadline set by an enclosing job.
        command = [sys.executable, "-m", "caelab_mesher.adapters.industrial.bounded_industrial_tet", *sys.argv[1:]]
        run_phases(command, args.work, resume=args.resume, repair_complex=args.repair_complex)
        return
    configure_limits(args.seconds)
    import gmsh

    from caelab_mesher.adapters.gmsh_joint_repair import _previous_seed
    from caelab_mesher.adapters.pyramid_free_provenance import (
        read_seed_geometry_provenance,
    )

    sha = digest(args.source)
    if args.candidate_of:
        from .industrial_candidate_feedback import _verified_seed
        seed, prior, report = _verified_seed(args)
        saved = prior['seed']
        base = saved['geometry']
        if not base['maximum_boundary_displacement_mm'] <= args.tolerance_mm <= base['requested_tolerance_mm']:
            raise ValueError("Tolerance incompatible with the previously measured CAD recovery")
    else:
        seed, saved = _previous_seed(args.previous, sha)
        if digest(seed) != saved["sha256"] or read_seed_geometry_provenance(seed) is not None:
            raise ValueError("Expected an unchanged original Tet checkpoint")
    binding = {'source': sha, 'seed': saved["sha256"], 'tolerance_mm': args.tolerance_mm,
                   'gmsh_version': gmsh.__version__, 'recipe': 'bounded-xyz-cad-v1'}
    if args.refine_stars:
        binding["refinement"] = "paired-cavity-v1"
    if args.repair_complex:
        binding["refinement"] = "paired-complex-v1"
    original_audit = None
    if args.candidate_of:
        from functools import partial

        from .industrial_original_guard import verify_original
        binding.update(recovery=report, recovered_geometry=base, recipe='bounded-fixed-recovery-v1')
        original_audit = partial(verify_original, step=args.candidate_of, binding=binding)
    if args.phase == 'plan' and not args.repair_complex:
        parser.error('Coupled planning requires --repair-complex')
    if args.phase == ("plan" if args.repair_complex else "reference") and not args.resume:
        args.work.mkdir(parents=True)
    with work_lock(args.work):
        gmsh.initialize(["", "-nt", "1"], readConfigFiles=False)
        try:
            gmsh.option.setNumber("General.Verbosity", 1)
            if args.phase in ("reference", "plan"):
                _reference(gmsh, args, seed, binding)
            else:
                from caelab_mesher.adapters.gmsh_envelope import publish
                record = load_json(args.work / "reference.json")
                if record["binding"] != binding:
                    raise ValueError('Source, seed or tolerance changed since reference')
                stats = publish(gmsh, args.source, args.work, record, original_audit=original_audit,
                                resume=args.resume)
                atomic_json(args.work / "bounded.json", stats)
                print("reopened tolerance seed", stats["tets"], flush=True)
        finally:
            gmsh.finalize()


if __name__ == "__main__":
    main()
