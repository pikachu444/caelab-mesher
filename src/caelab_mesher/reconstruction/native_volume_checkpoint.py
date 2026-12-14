"""Exact, trusted-local Netgen state at a volume-optimizer call boundary.

This is independent of CAD mesh result packages and legacy .vol/pickle files.
It does not resume an interrupted C++ stack. A ``before_call`` checkpoint can
repeat its whole pending call; ``after_call`` records completed work and cannot
silently repeat it. The caller owns the mesh exclusively in an isolated worker.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import uuid
import zipfile

_SCHEMA = 1
_MEMBERS = {'manifest.json', 'state.bin'}
_MAX_STATE_BYTES = 1024 ** 3


class OptimizerCheckpointError(ValueError):
    pass


@dataclass(frozen=True)
class VolumeOptimizerRecipe:
    """All mp fields read by the pinned m/s implementation, made explicit."""
    optimize3d: str = 'ms'
    optsteps3d: int = 3
    opterrpow: float = 2.
    only3D_domain_nr: int = 0
    nthreads: int = 1
    parallel_meshing: bool = True

    def __post_init__(self):
        if (self.optimize3d != 'ms' or type(self.optsteps3d) is not int or self.optsteps3d < 1
                or type(self.opterrpow) not in (int, float) or not math.isfinite(self.opterrpow)
                or self.opterrpow < 1 or type(self.only3D_domain_nr) is not int
                or self.only3D_domain_nr < 0 or type(self.nthreads) is not int or self.nthreads != 1
                or self.parallel_meshing is not True):
            raise OptimizerCheckpointError('Checkpoint v1 supports one serial ms call with explicit valid parameters.')


def _native():
    try:
        import netgen.meshing as ng
        # Register geometry archive types before any decoding, even in a fresh worker.
        import netgen.occ  # noqa: F401
    except ImportError as exc:
        raise OptimizerCheckpointError('Netgen checkpoint runtime is not available.') from exc
    feature = getattr(ng, 'VolumeOptimizerStateVersion', None)
    if (not callable(feature) or feature() != 1
            or not all(callable(getattr(ng.Mesh, name, None)) for name in
                       ('ExportVolumeOptimizerState', 'ImportVolumeOptimizerState', 'VolumeOptimizerStateInfo'))):
        raise OptimizerCheckpointError('This Netgen runtime lacks exact optimizer checkpoint v1; .vol is not a substitute.')
    return ng


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def runtime_binding():
    """Bind to the actually loaded native binaries, Python ABI and CPU contract.

    v1 is verified on Linux only. Generic CAD meshing remains available elsewhere.
    File paths are deliberately excluded: an unchanged runtime may be relocated.
    No existing install's version string alone grants checkpoint support.
    """
    _native()
    if sys.platform != 'linux':
        raise OptimizerCheckpointError('Exact optimizer checkpoint v1 has only been validated on Linux.')
    prefixes = ('libnglib', 'libngcore', 'libngpy', 'pyngcore', 'libTK', 'libTKernel',
                'libstdc++', 'libgcc_s', 'libm.so', 'libc.so', 'libz.so', 'libpython')
    libraries = {}
    seen_paths = set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith('/'):
            continue
        path = Path(fields[5])
        if path in seen_paths:
            continue
        seen_paths.add(path)
        if not path.name.startswith(prefixes):
            continue
        if not path.is_file():
            raise OptimizerCheckpointError('A loaded optimizer library was removed or replaced.')
        previous = libraries.get(path.name)
        value = {'sha256': _digest(path), 'bytes': path.stat().st_size}
        if previous is not None and previous != value:
            raise OptimizerCheckpointError('Ambiguous loaded optimizer libraries.')
        libraries[path.name] = value
    if not all(any(name.startswith(prefix) for name in libraries) for prefix in ('libnglib', 'libngcore', 'libngpy', 'pyngcore', 'libTKernel')):
        raise OptimizerCheckpointError('Cannot identify every loaded optimizer library.')
    cpu = {}
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        key, sep, value = line.partition(':')
        if sep and key.strip() in {'model name', 'flags', 'Features', 'CPU implementer', 'CPU part'}:
            cpu.setdefault(key.strip(), value.strip())
    return {'schema': _SCHEMA, 'native_state_version': 1, 'platform': sys.platform,
            'machine': platform.machine(), 'byteorder': sys.byteorder,
            'python': sys.version, 'cpu': cpu, 'libraries': dict(sorted(libraries.items()))}


def _recipe(value):
    try:
        return VolumeOptimizerRecipe(**value)
    except (TypeError, ValueError) as exc:
        raise OptimizerCheckpointError('Invalid or unsupported optimizer recipe.') from exc


@dataclass(frozen=True)
class LoadedVolumeCheckpoint:
    mesh: object
    recipe: VolumeOptimizerRecipe
    phase: str
    call_id: str
    provenance: dict
    binding: dict
    state_sha256: str

    def run_pending(self):
        """Run exactly one whole recorded call. Never split ms3 into 3×ms1."""
        if self.phase != 'before_call':
            raise OptimizerCheckpointError('This checkpoint has no pending optimizer call.')
        if runtime_binding() != self.binding:
            raise OptimizerCheckpointError('The optimizer runtime changed after checkpoint loading.')
        # Check the current native thread manager, supported mesh and layer ranges
        # again just before launch. Do not silently rebuild or substitute LocalH.
        self.mesh.VolumeOptimizerStateInfo()
        current = hashlib.sha256(self.mesh.ExportVolumeOptimizerState()).hexdigest()
        if current != self.state_sha256:
            raise OptimizerCheckpointError('The restored mesh or size state changed before the pending call.')
        ng = _native()
        from netgen.libngpy import _meshing
        if _meshing._GetTerminate():
            raise OptimizerCheckpointError('Native cancellation is pending; no optimizer call was started.')
        object.__setattr__(self, 'phase', 'running')
        try:
            self.mesh.OptimizeVolumeMesh(ng.MeshingParameters(**asdict(self.recipe)))
            if _meshing._GetTerminate():
                raise OptimizerCheckpointError('Optimization was cancelled; reload the before-call checkpoint.')
        except BaseException:
            object.__setattr__(self, 'phase', 'interrupted')
            raise
        object.__setattr__(self, 'phase', 'after_call')
        return self.mesh


def load_volume_checkpoint(path, *, expected_recipe=None, expected_phase=None, expected_provenance=None):
    """Verify framing, SHA256, recipe and exact runtime BEFORE native decoding."""
    binding = runtime_binding()
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            if len(infos) != 2 or {info.filename for info in infos} != _MEMBERS:
                raise OptimizerCheckpointError('Unexpected optimizer checkpoint members.')
            if archive.getinfo('manifest.json').file_size > 1024 * 1024:
                raise OptimizerCheckpointError('Optimizer manifest is too large.')
            manifest = json.loads(archive.read('manifest.json'))
            if set(manifest) != {'schema', 'phase', 'call_id', 'runtime', 'recipe', 'state', 'provenance', 'native_info'}:
                raise OptimizerCheckpointError('Unsupported optimizer checkpoint manifest.')
            if manifest['schema'] != _SCHEMA or manifest['phase'] not in {'before_call', 'after_call'}:
                raise OptimizerCheckpointError('Unsupported optimizer checkpoint version or phase.')
            if manifest['runtime'] != binding:
                raise OptimizerCheckpointError('Optimizer checkpoint requires the exact original runtime and ABI.')
            recipe = _recipe(manifest['recipe'])
            if expected_recipe is not None and recipe != expected_recipe:
                raise OptimizerCheckpointError('Optimizer recipe differs from the pending call.')
            if not isinstance(manifest['call_id'], str) or not manifest['call_id'] or not isinstance(manifest['provenance'], dict):
                raise OptimizerCheckpointError('Invalid optimizer call identity/provenance.')
            if expected_phase is not None and manifest['phase'] != expected_phase:
                raise OptimizerCheckpointError('Checkpoint phase does not match the requested optimizer call.')
            if expected_provenance is not None and manifest['provenance'] != expected_provenance:
                raise OptimizerCheckpointError('The optimizer state does not match the original CAD and meshing settings.')
            info = archive.getinfo('state.bin')
            if not 0 < info.file_size <= _MAX_STATE_BYTES or info.file_size != manifest['state']['bytes']:
                raise OptimizerCheckpointError('Invalid optimizer state length.')
            payload = archive.read('state.bin')
            if hashlib.sha256(payload).hexdigest() != manifest['state']['sha256']:
                raise OptimizerCheckpointError('Optimizer state checksum mismatch.')
    except (KeyError, TypeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        raise OptimizerCheckpointError('Invalid optimizer checkpoint.') from exc
    mesh = _native().Mesh.ImportVolumeOptimizerState(payload)
    if mesh.VolumeOptimizerStateInfo() != manifest['native_info']:
        raise OptimizerCheckpointError('Restored optimizer metadata differs from the checkpoint.')
    restored_hash = hashlib.sha256(mesh.ExportVolumeOptimizerState()).hexdigest()
    return LoadedVolumeCheckpoint(mesh, recipe, manifest['phase'], manifest['call_id'], manifest['provenance'], binding, restored_hash)


def save_volume_checkpoint(path, mesh, recipe=VolumeOptimizerRecipe(), *, phase='before_call',
                           call_id=None, provenance=None, cancelled=lambda: False):
    """Publish a complete verified state atomically; leave prior files on failure.

    This must run while the owning worker is quiescent. Concurrent meshing or
    direct mutation of ``mesh`` is outside the API contract. Cancellation is
    checked before encoding, before verification and immediately before publish.
    """
    if phase not in {'before_call', 'after_call'} or not isinstance(recipe, VolumeOptimizerRecipe):
        raise OptimizerCheckpointError('Choose a stable native-call boundary and an explicit optimizer recipe.')
    if provenance is not None and not isinstance(provenance, dict):
        raise OptimizerCheckpointError('Optimizer provenance must be an object.')
    def check_cancel():
        if cancelled():
            raise InterruptedError('Checkpoint publication cancelled; previous checkpoint retained.')
    check_cancel()
    binding = runtime_binding()
    native_info = mesh.VolumeOptimizerStateInfo()
    payload = mesh.ExportVolumeOptimizerState()
    if not 0 < len(payload) <= _MAX_STATE_BYTES:
        raise OptimizerCheckpointError('Optimizer state exceeds the checkpoint byte budget.')
    manifest = {'schema': _SCHEMA, 'phase': phase, 'call_id': call_id or str(uuid.uuid4()),
                'runtime': binding, 'recipe': asdict(recipe), 'native_info': native_info,
                'state': {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()},
                'provenance': provenance or {}}
    serialized = json.dumps(manifest, sort_keys=True, allow_nan=False).encode('utf8')
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '-', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w+b') as stream:
            with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED) as archive:
                archive.writestr('manifest.json', serialized)
                archive.writestr('state.bin', payload)
            stream.flush()
            os.fsync(stream.fileno())
        del payload
        check_cancel()
        restored = load_volume_checkpoint(temporary, expected_recipe=recipe)
        del restored
        check_cancel()
        os.replace(temporary, path)
        # Ensure the rename survives a worker/OS failure on the verified platform.
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest
