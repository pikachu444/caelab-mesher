"""Create or improve a CAD-bound Tet checkpoint in a fresh directory."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from ..reconstruction.worker_limits import MEMORY_ENV, arm_worker_limits, with_worker_deadline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    origins = parser.add_mutually_exclusive_group()
    origins.add_argument('--seed', type=Path)
    origins.add_argument('--resume-from', type=Path, metavar='PREVIOUS',
                         help='Reaudit the last published original-CAD seed from a previous directory')
    origins.add_argument('--local-size-mm', type=float)
    parser.add_argument('--size-mm', type=float)
    parser.add_argument('--seconds', type=float, default=120.)
    parser.add_argument('--mixed', action='store_true',
                        help='Subdivide a passing seed, then independently audit the saved mixed mesh')
    parser.add_argument('--joint-only', action='store_true')
    args = parser.parse_args()
    env = with_worker_deadline(os.environ, 240.)
    env[MEMORY_ENV] = str(min(3072, int(env.get(MEMORY_ENV, 3072))))
    arm_worker_limits(env)
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    from .gmsh_joint_repair import run
    report = run(args.source, args.output, seed=args.seed, size=args.size_mm,
                 resume_from=args.resume_from,
                 local_size=args.local_size_mm, seconds=args.seconds, topology=not args.joint_only)
    if args.mixed and report['stage'] == 'seed_quality_passed':
        from .pyramid_free_provenance import digest
        from .pyramid_free_worker import save_report

        source = args.output / report['source']
        seed = args.output / report['checkpoint']['path']
        if digest(seed) != report['checkpoint']['sha256'] or digest(source) != report['source_sha256']:
            raise ValueError('Repair snapshot changed before subdivision')
        package = args.output / 'mixed'
        audit = args.output / 'independent'
        env.update({name: '1' for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')})
        for name, module, command in (
            ('subdivide', 'pyramid_free_worker', [seed, package, '--reference-cad', source, '--storage-mode', 'stream']),
            ('reopen', 'pyramid_free_archive', [package, audit, '--audit-only']),
        ):
            report['mixed_stage'] = name
            save_report(args.output, report)
            with (args.output / (name + '.log')).open('xb') as log:
                result = subprocess.run([sys.executable, '-m', 'caelab_mesher.adapters.' + module, *command],
                                        env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                report['mixed_failure'] = result.returncode
                save_report(args.output, report)
                return 1
        result = json.loads((audit / 'result.json').read_text(encoding='utf8'))
        if not result['ok'] or not result['audit']['accepted']:
            raise ValueError('Independent mixed audit rejected the saved package')
        report.update(mixed_stage='verified', mixed_audit='independent/result.json')
        save_report(args.output, report)
    print(json.dumps(report, allow_nan=False))
    return 0 if report['stage'] == 'seed_quality_passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
