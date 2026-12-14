"""Product-owned CAD/Netgen configuration and isolated runtime checks.

Only interpreter paths are persisted. Environment variables remain explicit
overrides, and a configured path is never itself evidence of a working kernel.
This module has no Qt dependency so external workers and installers can use it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def configuration_path():
    override = os.environ.get('CAELAB_MESHER_GEOMETRY_CONFIG')
    if override:
        return Path(override).expanduser()
    if sys.platform == 'win32':
        base = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData/Local')
    elif sys.platform == 'darwin':
        base = Path.home() / 'Library/Application Support'
    else:
        base = Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local/share')
    return base / 'CAELab/caelab-mesher/geometry/runtimes.json'


def load_configuration():
    path = configuration_path()
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value,dict) or value.get('schema') != 1 or not isinstance(value.get('runtimes'), dict):
            raise ValueError('Unknown geometry runtime configuration')
        result = value['runtimes']
        for kind, entry in result.items():
            if kind not in {'cad', 'netgen'} or not isinstance(entry, dict):
                raise ValueError('Unknown geometry runtime entry')
            if set(entry) - {'python', 'prefix'} or any(not isinstance(v, str) or '\0' in v for v in entry.values()):
                raise ValueError('Invalid geometry runtime path')
        return result
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(f'Cannot read geometry runtime configuration {path}: {exc}') from exc


def save_runtime(kind, python, prefix=''):
    if kind not in {'cad', 'netgen'}:
        raise ValueError('Choose CAD or Netgen')
    selected = Path(python).expanduser().absolute()
    if not selected.is_file():
        raise ValueError('Choose an existing Python executable')
    # Do not resolve venv symlinks: their location selects the Python environment.
    values = load_configuration()
    entry = {'python': str(selected)}
    if prefix:
        target = Path(prefix).expanduser().resolve()
        if not target.is_dir():
            raise ValueError('Choose an existing Netgen installation prefix')
        entry['prefix'] = str(target)
    values[kind] = entry
    path = configuration_path(); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.runtimes-', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump({'schema': 1, 'runtimes': values}, stream, indent=2)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return entry


def cad_interpreter(explicit=None, saved=None):
    # A per-window edit and a process override take precedence over global setup.
    return str(explicit or os.environ.get('CAELAB_CAD_PYTHON') or
               load_configuration().get('cad', {}).get('python') or saved or '')


def interpreter_environment(python, environment=None):
    env = dict(os.environ if environment is None else environment)
    for key in ('PYTHONHOME', 'PYTHONUSERBASE'):
        env.pop(key, None)
    env['PYTHONNOUSERSITE'] = '1'
    program = Path(python).expanduser().absolute()
    prefix = program.parent if program.name.lower().endswith('.exe') and program.parent.name.lower()!='scripts' else program.parent.parent
    if os.name == 'nt':
        directories = [prefix, prefix / 'Library/bin', prefix / 'Library/usr/bin', prefix / 'Scripts']
        env['PATH'] = os.pathsep.join([str(p) for p in directories if p.is_dir()] + [env.get('PATH', '')])
    else:
        libraries = prefix / 'lib'
        if libraries.is_dir():
            env['LD_LIBRARY_PATH'] = os.pathsep.join([str(libraries), env.get('LD_LIBRARY_PATH', '')]).rstrip(os.pathsep)
    return env


def netgen_runtime(*, python=None, prefix=None, configured=True):
    config = load_configuration().get('netgen', {}) if configured else {}
    root_value = os.environ.get('CAELAB_NETGEN_ROOT') if configured else None
    root = Path(root_value).expanduser().resolve() if root_value else None
    explicit_environment = bool(root or (configured and os.environ.get('CAELAB_NETGEN_PYTHON')))
    python = python or (os.environ.get('CAELAB_NETGEN_PYTHON') if configured else None)
    if not python and root:
        python = str(root / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
    python = python or (None if explicit_environment else config.get('python'))
    if not python and getattr(sys, 'frozen', False):
        raise RuntimeError('Open Tools → CAD and meshing runtime setup to install or select Netgen.')
    python = python or sys.executable
    if prefix is None:
        prefix = (os.environ.get('CAELAB_NETGEN_PREFIX') if configured else None) or (
            str(root / 'patched-install') if root else None if explicit_environment else config.get('prefix'))
    target = Path(prefix).expanduser().resolve() if prefix else None
    env = interpreter_environment(python)
    if target:
        sites = [target / 'Lib/site-packages', target / 'lib/site-packages']
        sites += sorted((target / 'lib').glob('python*/site-packages'))
        sites = [p for p in sites if (p / 'netgen').is_dir()]
        if not sites:
            raise RuntimeError('Configured Netgen prefix has no netgen Python package')
        env['PYTHONPATH'] = os.pathsep.join(map(str, sites))
        libraries = [target / 'bin', target / 'lib']
        libraries += [Path(python).resolve().parent.parent / 'lib']
        key = 'PATH' if os.name == 'nt' else 'LD_LIBRARY_PATH'
        env[key] = os.pathsep.join([str(p) for p in libraries if p.is_dir()] + [env.get(key, '')])
    return str(python), env, str(target) if target else 'installed Python runtime'


_CAD_PROBE = '''
import json, numpy
from OCC.Core import VERSION
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import brepgprop
shape=BRepPrimAPI_MakeBox(2.,3.,4.).Shape()
props=GProp_GProps(); brepgprop.VolumeProperties(shape,props)
assert BRepCheck_Analyzer(shape).IsValid() and abs(props.Mass()-24.)<1e-9
print('CAELAB_MESHER_RUNTIME='+json.dumps({'kind':'cad','version':VERSION,'usable':True,'detail':'Open CASCADE constructed a valid box of volume 24.'}))
'''

_NETGEN_PROBE = '''
import json, math, sys
import netgen
from netgen.occ import Box,Pnt,OCCGeometry
from netgen.meshing import SetMessageImportance
SetMessageImportance(0)
shape=Box(Pnt(0,0,0),Pnt(1,1,1))
edge=shape.edges[0]
required=all(callable(getattr(edge,n,None)) for n in ('UniformParameters','ArcLengthParameters'))
if required:
    a=list(edge.UniformParameters(5)); b=list(edge.ArcLengthParameters([.25,.5,.75]))
    assert len(a)==len(b)==3 and all(abs(float(x)-y)<1e-10 for x,y in zip(a,[.25,.5,.75]))
    assert all(abs(float(x)-y)<1e-10 for x,y in zip(b,[.25,.5,.75]))
    edge.partition=a
mesh=OCCGeometry(shape).GenerateMesh(maxh=.7,nthreads=1)
assert len(list(mesh.Elements3D()))>0
import netgen.meshing as meshing
checkpoint=False
checkpoint_detail='This runtime lacks exact optimizer checkpoint v1; regular CAD meshing is independent.'
if callable(getattr(meshing,'VolumeOptimizerStateVersion',None)) and meshing.VolumeOptimizerStateVersion()==1:
    try:
        restored=meshing.Mesh.ImportVolumeOptimizerState(mesh.ExportVolumeOptimizerState())
        assert restored.VolumeOptimizerStateInfo()==mesh.VolumeOptimizerStateInfo()
        checkpoint=sys.platform=='linux'
        checkpoint_detail=('Native state round-trip passed; exact-runtime binding is verified when saving/loading.'
                           if checkpoint else 'Native state API is present; this platform remains unvalidated for exact resume.')
    except Exception as exc:
        checkpoint_detail='Native optimizer checkpoint check failed: '+str(exc)
print('CAELAB_MESHER_RUNTIME='+json.dumps({'kind':'netgen','version':getattr(netgen,'__version__','unknown'),'usable':required,'edge_parameters':required,'exact_volume_optimizer_checkpoint':checkpoint,'optimizer_checkpoint_detail':checkpoint_detail,'detail':'CAD volume meshing and exact edge parameter bindings passed.' if required else 'Basic meshing works, but required exact edge bindings are absent. Build the pinned patched runtime.'}))
'''


def probe_command(kind, python, prefix=''):
    selected = Path(str(python)).expanduser().absolute()
    if not str(python).strip() or not selected.is_file():
        raise ValueError('Choose an existing Python executable')
    if os.name != 'nt' and not os.access(selected, os.X_OK):
        raise ValueError('The selected Python file is not executable')
    if getattr(sys, 'frozen', False) and selected.resolve() == Path(sys.executable).resolve():
        raise ValueError('The desktop executable is not an external Python interpreter')
    if kind == 'cad':
        env = interpreter_environment(selected); env.pop('PYTHONPATH', None); code = _CAD_PROBE
    elif kind == 'netgen':
        _, env, _ = netgen_runtime(python=str(selected), prefix=prefix, configured=False); code = _NETGEN_PROBE
        if not prefix: env.pop('PYTHONPATH', None)
    else:
        raise ValueError('Choose CAD or Netgen')
    # Python 3.8+ does not use PATH alone for Windows extension dependencies.
    bootstrap = ('import os,sys; _dll_handles=[]; '
                 '_dll_handles.extend(os.add_dll_directory(p) for p in os.environ.get("PATH","").split(os.pathsep) '
                 'if os.name=="nt" and p and os.path.isdir(p)); ')
    return [str(selected), '-s', '-c', bootstrap + code], env


def parse_probe(text):
    for line in reversed(text.splitlines()):
        if line.startswith('CAELAB_MESHER_RUNTIME='):
            result = json.loads(line.partition('=')[2])
            if not isinstance(result.get('usable'), bool):
                break
            return result
    raise RuntimeError('The geometry runtime did not return a complete check result')


def inspect_runtime(kind, python, prefix='', *, timeout=45):
    command, env = probe_command(kind, python, prefix)
    result = subprocess.run(command, env=env, text=True, errors='replace', capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or 'Geometry runtime check failed')[-6000:])
    return parse_probe(result.stdout)
