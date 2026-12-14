"""Coordinate full mixed-mesh audits in separate, bounded SDK processes.

python -m caelab_mesher.adapters.pyramid_free_stages PACKAGE [--audit-only OUTPUT]

An optional --from-seed SEED --reference-cad CAD starts a new staged build.
Otherwise use the completed stream writer or an already accepted package.
The parent holds the existing resume lock and publication contract when
resuming. It never reads cached quality verdicts. External deadlines apply
to the entire command, including all of its children.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from ..reconstruction.worker_limits import MEMORY_ENV, arm_worker_limits

_BATCH = 1_000_000


def stage(name, path, **data):
    with TemporaryDirectory(prefix='mixed-audit-') as temp:
        result = Path(temp) / 'result.json'
        cmd = [sys.executable, '-m', 'caelab_mesher.adapters.pyramid_free_stages',
               str(path), '--worker', name, '--output', str(result)]
        process = subprocess.run(cmd, input=json.dumps(data, allow_nan=False).encode(),
                                 capture_output=True, timeout=245)
        if process.returncode or not result.is_file():
            error = process.stderr[-1400:].decode(errors='replace')
            raise ValueError(f'{name} inspection stopped ({process.returncode}) {error}')
        return json.loads(result.read_text(encoding='utf8'))


def reconstruct(seed, source, record):
    return stage('reference', seed, source=str(source), record=record)


def family_quality(index, family, update, *, coordinates=None):
    total = sum(block.count for block in index.element_blocks if block.kind == family)
    if not total:
        raise ValueError('Missing required volume cell family')
    combined = None
    for start in range(0, total, _BATCH):
        count = min(total-start, _BATCH)
        q = stage('quality', index.path, family=family, start=start, count=count,
                  coordinates=coordinates)
        if q['count'] != count:
            raise ValueError('Incomplete mixed quality interval')
        if combined is None:
            combined = q
        else:
            for key in ('corner_sj', 'minSJ', 'minSICN', 'minDetJac'):
                combined[key] = min(combined[key], q[key])
            combined['volume'] += q['volume']
            combined['count'] += count
            combined['accepted'] &= q['accepted']
        update(combined)
    return combined


class _Window:
    """Subrange of one family. Preserve native tag checks and chunk boundaries."""

    def __init__(self, index, start, count):
        self.start, self.end = start, start+count
        self.index = index
        self.nodes = index.nodes
        self.read_points = index.read_points

    def iter_elements(self, families, *, cancel=None):
        yield from self.index.iter_elements(families, cancel=cancel, start=self.start, stop=self.end)


def _worker(name, path, data):
    from .pyramid_free_stream import (
        Msh41Index, audit_boundary_ownership, audit_compact_topology, audit_native_family,
    )
    if name == 'write':
        from .pyramid_free_worker import build
        report = build(Path(data['seed']), path, reference_cad=Path(data['source']),
                       storage_mode='stream', defer_stream_audit=True)
        if report.get('stage') != 'awaiting_saved_mesh_audit' or report.get('accepted'):
            raise ValueError(report.get('error') or 'Missing completed writer checkpoint')
        return {'stage': report['stage']}
    if name == 'reference':
        from .pyramid_free_stream_inspect import expected_from_saved_seed
        return expected_from_saved_seed(path, Path(data['source']), record=data['record'])
    index = Msh41Index(path)
    if name == 'quality':
        window = _Window(index, data['start'], data['count'])
        coords = data.get('coordinates')
        values = None
        if coords is not None:
            import numpy as np
            from .pyramid_free_stream import coordinate_digest
            values = np.load(coords['path'], allow_pickle=False)
            if coordinate_digest(values) != coords['sha256']:
                raise ValueError('Encoded coordinates changed during native quality inspection')
        return audit_native_family(window, data['family'], coordinates=values)
    if name == 'topology':
        return audit_compact_topology(index)
    if name == 'boundary':
        return audit_boundary_ownership(index, data['expected'], points_path=data.get('points_path'))
    raise ValueError('Unexpected inspection stage')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--audit-only', type=Path, metavar='OUTPUT')
    parser.add_argument('--from-seed', type=Path, help='Create a new package from a source-bound Tet mesh')
    parser.add_argument('--reference-cad', type=Path, help='Verified source CAD for --from-seed')
    parser.add_argument('--preview-output', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    parser.add_argument('--output', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if bool(args.from_seed) != bool(args.reference_cad) or (args.from_seed and (args.audit_only or args.worker)):
        parser.error('Use --from-seed with --reference-cad for a new staged build only')
    if args.preview_output is not None and (not args.from_seed or not args.preview_output.is_dir()
                                            or any(args.preview_output.iterdir())):
        parser.error('A new staged preview requires a separate empty transfer directory')
    if args.worker:
        from .pyramid_free_resume import _arm_cli_limits
        _arm_cli_limits()
        value = _worker(args.worker, args.folder, json.load(sys.stdin))
        with args.output.open('x', encoding='utf8') as f:
            json.dump(value, f, allow_nan=False)
        return
    os.environ[MEMORY_ENV] = str(min(int(os.environ.get(MEMORY_ENV, 3072)), 3072))
    arm_worker_limits()
    if args.audit_only:
        from .pyramid_free_archive import inspect_package
        from .pyramid_free_stream import atomic_json
        args.audit_only.mkdir(parents=True)
        result = inspect_package(args.folder, args.audit_only, audit_only=True, staged=True)
        atomic_json(args.audit_only / 'result.json', result)
    else:
        from .pyramid_free_resume import resume_package
        if args.from_seed:
            if args.folder.exists():
                parser.error('A new staged build requires an unused package path')
            print('writing_stream', flush=True)
            stage('write', args.folder.resolve(), source=str(args.reference_cad.resolve()),
                  seed=str(args.from_seed.resolve()))
        result = resume_package(args.folder, staged=True, preview_output=args.preview_output, progress=lambda s: print(
            s['stage'], s.get('family', ''), s.get('checked_cells', ''), flush=True))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
