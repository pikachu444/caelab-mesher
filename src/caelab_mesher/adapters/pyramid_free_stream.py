"""Bounded binary MSH 4.1 I/O for large pyramid-free single-solid meshes.

Native Gmsh never needs to hold every output cell simultaneously. Entity
incidence and classification survive serialization; quality and topology are
measured from reopened bytes. Format: https://gmsh.info/doc/texinfo/gmsh.html
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import numpy as np
from ..reconstruction.meshing_process import check_cancelled
from ..reconstruction.pyramid_free import PyramidFreeSubdivision
from .gmsh_quality import FAMILIES, _corner_jacobians

_WIDTH = {15: 1, 1: 2, 2: 3, 3: 4, 4: 4, 5: 8, 6: 6}
_DIM = {15: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 3}
_CHUNK = 20000


def file_digest(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    pending = path.with_name(path.name + '.pending')
    with pending.open('w', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def _chunks(values):
    for first in range(0, len(values), _CHUNK):
        yield values[first:first + _CHUNK]


def coordinate_digest(points):
    """Hash canonical tag-order float64 coordinates without a full copy."""
    value = sha256()
    for part in _chunks(points):
        value.update(np.asarray(part, dtype='<f8').tobytes())
    return value.hexdigest()


def _entity_key(entity):
    return int(entity['dim']), int(entity['tag'])


def write_msh41(path, points, blocks, entities, *, cancel=None, progress=None):
    """Write dense tags and linear cells, without constructing a native model.

    blocks[(gmsh_type, entity_tag)] is zero-based connectivity. Entity records
    contain dim, tag, bbox, physical_tags and signed bounding_entities. Writing
    alone is not acceptance: audit the reopened bytes before adopting a mesh.
    """
    path = Path(path)
    xyz = np.asarray(points)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('Expected finite nonempty 3D points')
    if len(xyz) > np.iinfo(np.int32).max:
        raise ValueError('Compact MSH node index exceeds int32 budget')
    metadata = sorted((dict(e) for e in entities), key=_entity_key)
    keys = [_entity_key(e) for e in metadata]
    if len(keys) != len(set(keys)) or any(d not in range(4) or t <= 0 for d, t in keys):
        raise ValueError('Invalid or duplicate CAD entity')
    lookup = {key: i for i, key in enumerate(keys)}
    volumes = [i for i, key in enumerate(keys) if key[0] == 3]
    if len(volumes) != 1:
        raise ValueError('Expected one output solid entity')
    for entity in metadata:
        dim, _ = _entity_key(entity)
        if any((dim - 1, abs(int(t))) not in lookup for t in entity.get('bounding_entities', [])):
            raise ValueError('CAD incidence references an absent entity')
        box = np.asarray(entity['bbox'])
        if box.shape != (6,) or not np.isfinite(box).all():
            raise ValueError('Invalid entity bounds')
    for (typ, tag), cells in blocks.items():
        a = np.asarray(cells)
        if (typ not in _WIDTH or (_DIM[typ], int(tag)) not in lookup or a.ndim != 2
                or a.shape[1] != _WIDTH[typ] or a.dtype.kind not in 'iu'
                or (len(a) and (a.min() < 0 or a.max() >= len(xyz)))):
            raise ValueError('Invalid linear MSH element block')
    classification = np.full(len(xyz), volumes[0], np.int32)
    for dim in (2, 1, 0):
        for (typ, tag), cells in blocks.items():
            if _DIM[typ] == dim:
                for part in _chunks(cells):
                    classification[part.ravel()] = lookup[dim, int(tag)]
    ordered = np.argsort(classification, kind='stable')
    counts = np.bincount(classification, minlength=len(metadata))
    offsets = np.r_[0, counts.cumsum()]
    bounds = [np.asarray(e['bbox'], float).copy() for e in metadata]
    for key, cells in blocks.items():
        i = lookup[_DIM[key[0]], int(key[1])]
        for part in _chunks(cells):
            coordinates = xyz[part.ravel()]
            if len(coordinates):
                bounds[i][:3] = np.minimum(bounds[i][:3], coordinates.min(axis=0))
                bounds[i][3:] = np.maximum(bounds[i][3:], coordinates.max(axis=0))
    pending = path.with_name(path.name + '.pending')
    nonempty = [(key, np.asarray(cells)) for key, cells in sorted(blocks.items()) if len(cells)]
    total = sum(len(c) for _, c in nonempty)
    try:
        with pending.open('wb') as stream:
            stream.write(b'$MeshFormat\n4.1 1 8\n' + struct.pack('<i', 1) + b'\n$EndMeshFormat\n$Entities\n')
            stream.write(struct.pack('<4Q', *(sum(d == dim for d, _ in keys) for dim in range(4))))
            for i, entity in enumerate(metadata):
                dim, tag = keys[i]
                stream.write(struct.pack('<i', tag))
                if dim == 0:
                    if counts[i] != 1:
                        raise ValueError('Expected one original node per CAD vertex')
                    coordinate = xyz[ordered[offsets[i]]]
                else:
                    coordinate = bounds[i]
                stream.write(np.asarray(coordinate, dtype='<f8').tobytes())
                physical = entity.get('physical_tags', [])
                stream.write(struct.pack('<Q', len(physical)))
                stream.write(np.asarray(physical, dtype='<i4').tobytes())
                if dim:
                    boundary = entity.get('bounding_entities', [])
                    stream.write(struct.pack('<Q', len(boundary)))
                    stream.write(np.asarray(boundary, dtype='<i4').tobytes())
            stream.write(b'\n$EndEntities\n$Nodes\n')
            stream.write(struct.pack('<4Q', int(np.count_nonzero(counts)), len(xyz), 1, len(xyz)))
            for i, count in enumerate(counts):
                if not count:
                    continue
                check_cancelled(cancel)
                dim, tag = keys[i]
                indices = ordered[offsets[i]:offsets[i + 1]]
                stream.write(struct.pack('<iiiQ', dim, tag, 0, int(count)))
                for part in _chunks(indices):
                    stream.write(np.asarray(part + 1, dtype='<u8').tobytes())
                for part in _chunks(indices):
                    stream.write(np.asarray(xyz[part], dtype='<f8').tobytes())
            stream.write(b'\n$EndNodes\n$Elements\n')
            stream.write(struct.pack('<4Q', len(nonempty), total, 1, total))
            element_tag = 1
            for (typ, tag), cells in nonempty:
                stream.write(struct.pack('<iiiQ', _DIM[typ], int(tag), typ, len(cells)))
                for part in _chunks(cells):
                    check_cancelled(cancel)
                    records = np.empty((len(part), part.shape[1] + 1), dtype='<u8')
                    records[:, 0] = np.arange(element_tag, element_tag + len(part))
                    records[:, 1:] = part + 1
                    stream.write(records.tobytes())
                    element_tag += len(part)
                if progress is not None:
                    progress({'stage': 'writing', 'type': typ, 'entity': int(tag), 'elements_written': element_tag - 1})
            stream.write(b'\n$EndElements\n')
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    return {'path': str(path), 'sha256': file_digest(path), 'bytes': path.stat().st_size,
            'nodes': len(xyz), 'elements': total,
            'expected_node_coordinates_sha256': coordinate_digest(xyz),
            'families': {str(typ): sum(len(c) for (t, _), c in nonempty if t == typ) for typ in _WIDTH}}


def write_pyramid_free_msh(path, points, tetrahedra, entity_cells, entities, *,
                          source_seed=None, source_cad=None, cancel=None, progress=None):
    """Use the existing simplex-thirding kernel and supplied global vertex order."""
    from .pyramid_free_mesh import _check_connected_seed, _line_digest, _oriented_digest
    binding = None
    if source_seed is not None or source_cad is not None:
        if source_seed is None or source_cad is None:
            raise ValueError('Provide both the original CAD and bound Tet seed')
        from .pyramid_free_provenance import validate_seed_source
        binding = validate_seed_source(source_seed, source_cad)
    _check_connected_seed(np.asarray(tetrahedra))
    check_cancelled(cancel)
    if progress is not None:
        progress({'stage': 'subdividing'})
    result = PyramidFreeSubdivision.from_tetrahedra(points, tetrahedra)
    blocks, skin, curves, counts, vertex_positions = {}, {}, {}, {}, {}
    solids = [int(e['tag']) for e in entities if e['dim'] == 3]
    if len(solids) != 1:
        raise ValueError('Expected one original solid')
    for (dim, tag), cells in entity_cells.items():
        check_cancelled(cancel)
        if dim == 0:
            blocks[15, tag] = result.source_vertices(cells).reshape(-1, 1)
            vertex_positions[str(tag)] = np.asarray(points)[np.asarray(cells).ravel()].tolist()
        elif dim == 1:
            blocks[1, tag] = result.refine_lines(cells)
            curves[str(tag)] = _line_digest(blocks[1, tag] + 1)
        elif dim == 2:
            blocks[2, tag], blocks[3, tag] = result.refine_triangles(cells)
            counts[str(tag)] = len(cells)
            skin[str(tag)] = {str(typ): _oriented_digest(blocks[typ, tag] + 1) for typ in (2, 3)}
    blocks[4, solids[0]], blocks[5, solids[0]], blocks[6, solids[0]] = result.tet4, result.hex8, result.wedge6
    written = write_msh41(path, result.points, blocks, entities, cancel=cancel, progress=progress)
    written.update(seed_tets=len(tetrahedra), source_face_counts=counts, expected_skin=skin,
                   expected_curves=curves, cad_vertex_positions=vertex_positions,
                   entities=[dict(e) for e in entities])
    if binding is not None:
        written['seed_source_binding'] = binding
    return written


@dataclass(frozen=True)
class MeshBlock:
    dimension: int
    entity: int
    kind: int  # parametric flag for nodes, Gmsh family for elements
    count: int
    offset: int
    first_tag: int = 0


class Msh41Index:
    """Index dense binary linear MSH blocks without loading cell arrays."""
    def __init__(self, path):
        self.path = Path(path)
        self.node_blocks, self.element_blocks, self.entities = [], [], []
        self.nodes = self.elements = 0
        self.endian = '<'
        size = self.path.stat().st_size
        with self.path.open('rb') as stream:
            if stream.readline().strip() != b'$MeshFormat' or stream.readline().split() != [b'4.1', b'1', b'8']:
                raise ValueError('Expected binary MSH 4.1 with 64-bit tags')
            flag = stream.read(4)
            if flag == struct.pack('<i', 1):
                self.endian = '<'
            elif flag == struct.pack('>i', 1):
                self.endian = '>'
            else:
                raise ValueError('Invalid MSH byte-order marker')
            self._end(stream, b'$EndMeshFormat')
            while True:
                header = stream.readline().strip()
                if not header:
                    if stream.tell() == size:
                        break
                    continue
                if header == b'$Comments':
                    while True:
                        line = stream.readline()
                        if not line:
                            raise ValueError('Unterminated MSH comments')
                        if line.strip() == b'$EndComments':
                            break
                elif header == b'$PhysicalNames':
                    count = int(stream.readline())
                    if not 0 <= count <= size // 4:
                        raise ValueError('Invalid physical-name count')
                    for _ in range(count):
                        stream.readline()
                    self._end(stream, b'$EndPhysicalNames')
                elif header == b'$Entities':
                    counts = self._unpack(stream, '4Q')
                    if sum(counts) > size // 36:
                        raise ValueError('Invalid entity count')
                    for dim, count in enumerate(counts):
                        for _ in range(count):
                            tag, = self._unpack(stream, 'i')
                            box = list(self._unpack(stream, '3d' if dim == 0 else '6d'))
                            physical = self._vector(stream, 'i')
                            boundary = self._vector(stream, 'i') if dim else []
                            self.entities.append({'dim': dim, 'tag': tag, 'bbox': box + box if dim == 0 else box,
                                                  'physical_tags': physical, 'bounding_entities': boundary})
                    self._end(stream, b'$EndEntities')
                elif header in (b'$Nodes', b'$Elements'):
                    nblocks, total, low, high = self._unpack(stream, '4Q')
                    if low != 1 or high != total or nblocks > size // 20 or total > np.iinfo(np.int32).max:
                        raise ValueError('Expected bounded dense MSH tags')
                    nodes = header == b'$Nodes'
                    if (nodes and self.node_blocks) or (not nodes and self.element_blocks):
                        raise ValueError('Repeated mesh section')
                    entries = self.node_blocks if nodes else self.element_blocks
                    if nodes:
                        self.nodes = total
                    else:
                        self.elements = total
                    used = 0
                    for _ in range(nblocks):
                        dim, entity, kind, count = self._unpack(stream, 'iiiQ')
                        if dim not in range(4) or entity <= 0 or not count:
                            raise ValueError('Invalid mesh block')
                        if nodes:
                            if kind not in (0, 1):
                                raise ValueError('Invalid parametric node flag')
                            width = 4 + (dim if kind else 0)
                        else:
                            if kind not in _WIDTH or _DIM[kind] != dim:
                                raise ValueError('Unsupported or misclassified linear cell family')
                            width = 1 + _WIDTH[kind]
                        length = count * width * 8
                        if stream.tell() + length > size:
                            raise ValueError('Truncated mesh block')
                        entries.append(MeshBlock(dim, entity, kind, count, stream.tell(), 0 if nodes else used + 1))
                        stream.seek(length, 1)
                        used += count
                    if used != total:
                        raise ValueError('MSH block counts do not match header')
                    self._end(stream, b'$EndNodes' if nodes else b'$EndElements')
                else:
                    raise ValueError(f'Unsupported MSH section: {header!r}')
        if not self.nodes or not self.elements or not self.entities:
            raise ValueError('Incomplete classified MSH file')
        keys = {_entity_key(e) for e in self.entities}
        if len(keys) != len(self.entities):
            raise ValueError('Duplicate CAD entity')
        if any((b.dimension, b.entity) not in keys for b in self.node_blocks + self.element_blocks):
            raise ValueError('Mesh block references absent CAD entity')

    def _unpack(self, stream, form):
        length = struct.calcsize(self.endian + form)
        data = stream.read(length)
        if len(data) != length:
            raise ValueError('Truncated MSH field')
        return struct.unpack(self.endian + form, data)

    def _vector(self, stream, form):
        count, = self._unpack(stream, 'Q')
        if count > self.path.stat().st_size // struct.calcsize(form):
            raise ValueError('Invalid MSH vector size')
        return list(self._unpack(stream, str(count) + form))

    @staticmethod
    def _end(stream, marker):
        line = stream.readline().strip()
        if not line:
            line = stream.readline().strip()
        if line != marker:
            raise ValueError(f'Missing MSH section terminator {marker!r}')

    def read_points(self, *, cancel=None):
        xyz = np.empty((self.nodes, 3), dtype=float)
        owner = np.full(self.nodes, -1, np.int32)
        entities = {_entity_key(e): i for i, e in enumerate(self.entities)}
        with self.path.open('rb') as stream:
            for block in self.node_blocks:
                check_cancelled(cancel)
                stream.seek(block.offset)
                tags = np.fromfile(stream, dtype=self.endian + 'u8', count=block.count)
                if len(tags) != block.count or tags.min() < 1 or tags.max() > self.nodes:
                    raise ValueError('Invalid or repeated node tag')
                indices = tags.astype(np.int64) - 1
                if np.any(owner[indices] >= 0):
                    raise ValueError('Node classified more than once')
                width = 3 + (block.dimension if block.kind else 0)
                values = np.fromfile(stream, dtype=self.endian + 'f8', count=block.count * width).reshape(-1, width)
                if not np.isfinite(values).all():
                    raise ValueError('Non-finite serialized node')
                xyz[indices] = values[:, :3]
                owner[indices] = entities[block.dimension, block.entity]
        # The header and block sum both equal N. With N tags in [1,N],
        # any duplicate within a block necessarily leaves an unclaimed slot.
        # Reuse the owner map instead of allocating a hash table per block.
        if np.any(owner < 0):
            raise ValueError('Missing serialized node or repeated node tag')
        return xyz, owner

    def iter_elements(self, families=None, *, chunk_size=_CHUNK, cancel=None, start=0, stop=None):
        """Read [start, stop) among matching families with absolute tag validation."""
        if start < 0 or (stop is not None and stop < start):
            raise ValueError('Invalid element interval')
        if not 1 <= chunk_size <= 100000:
            raise ValueError('Expected a bounded element chunk size')
        wanted = None if families is None else set(families)
        offset = 0
        with self.path.open('rb') as stream:
            for block in self.element_blocks:
                if wanted is not None and block.kind not in wanted:
                    continue
                if stop is not None and offset >= stop:
                    break
                low = max(start - offset, 0)
                high = block.count if stop is None else min(stop - offset, block.count)
                offset += block.count
                if low >= high:
                    continue
                expected_tag = block.first_tag + low
                stream.seek(block.offset + low * (_WIDTH[block.kind] + 1) * 8)
                for first in range(low, high, chunk_size):
                    check_cancelled(cancel)
                    count = min(chunk_size, high - first)
                    records = np.fromfile(stream, dtype=self.endian + 'u8', count=count * (_WIDTH[block.kind] + 1)).reshape(count, -1)
                    if not np.array_equal(records[:, 0], np.arange(expected_tag, expected_tag + count)):
                        raise ValueError('Element tags are not the expected dense sequence')
                    nodes = records[:, 1:]
                    if nodes.min() < 1 or nodes.max() > self.nodes or (_WIDTH[block.kind] > 1 and np.any(np.diff(np.sort(nodes, axis=1), axis=1) == 0)):
                        raise ValueError('Invalid node reference in serialized cell')
                    expected_tag += count
                    yield block, first, (nodes - 1).astype(np.int32)


def read_compact_cells(index, *, cancel=None):
    """Read connectivity into int32 arrays; no native full-mesh model."""
    counts = {typ: sum(b.count for b in index.element_blocks if b.kind == typ) for typ in _WIDTH}
    cells = {typ: np.empty((count, _WIDTH[typ]), np.int32) for typ, count in counts.items() if count}
    cursor = {typ: 0 for typ in cells}
    for block, _, part in index.iter_elements(cancel=cancel):
        start = cursor[block.kind]
        cells[block.kind][start:start + len(part)] = part
        cursor[block.kind] += len(part)
    return cells


def audit_native_family(index, family, *, coordinates=None, cancel=None, progress=None):
    """Measure every serialized cell with bounded native Gmsh chunk models."""
    import gmsh
    if family not in (4, 5, 6):
        raise ValueError('Expected Tet4, Hex8 or Wedge6')
    if gmsh.isInitialized():
        raise ValueError('Run the native family audit in a fresh isolated Gmsh process')
    if coordinates is None:
        xyz, _ = index.read_points(cancel=cancel)
    else:
        xyz = np.asarray(coordinates)
        if xyz.shape != (index.nodes, 3) or xyz.dtype.kind not in 'fiu' or not np.isfinite(xyz).all():
            raise ValueError('Expected finite tag-order coordinates for every saved node')
    stats = {'count': 0, 'corner_sj': 1., 'minSJ': 1., 'minSICN': 1.,
             'minDetJac': float('inf'), 'volume': 0.}
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.option.setNumber('General.NumThreads', 1)
        for _, _, cells in index.iter_elements((family,), cancel=cancel):
            gmsh.clear()
            gmsh.model.add('serialized-quality-chunk')
            gmsh.model.addDiscreteEntity(3, 1)
            nodes, local = np.unique(cells, return_inverse=True)
            gmsh.model.mesh.addNodes(3, 1, np.arange(1, len(nodes) + 1), xyz[nodes].ravel())
            tags = np.arange(1, len(cells) + 1)
            gmsh.model.mesh.addElementsByType(1, family, tags, (local + 1).ravel())
            corner = _corner_jacobians(xyz[cells], FAMILIES[family][1])
            if not np.isfinite(corner).all():
                raise ValueError('Non-finite serialized corner Jacobian')
            stats['corner_sj'] = min(stats['corner_sj'], float(corner.min()))
            for metric in ('minSJ', 'minSICN', 'minDetJac', 'volume'):
                values = gmsh.model.mesh.getElementQualities(tags, metric)
                if not np.isfinite(values).all():
                    raise ValueError('Non-finite native serialized cell quality')
                if metric == 'volume':
                    stats[metric] += float(values.sum())
                else:
                    stats[metric] = min(stats[metric], float(values.min()))
            stats['count'] += len(cells)
            if progress is not None:
                progress(dict(stats))
    finally:
        gmsh.finalize()
    if not stats['count']:
        raise ValueError('Missing required volume cell family')
    stats['accepted'] = bool(stats['corner_sj'] >= .025 and stats['minSJ'] > 0
                             and stats['minDetJac'] > 0 and stats['minSICN'] > 0
                             and (family != 4 or stats['minSICN'] >= .08))
    return stats


def audit_boundary_ownership(index, manifest, *, cancel=None, points_path=None):
    """Check every CAD group, oriented skin/curve connectivity and node owner."""
    from .pyramid_free_mesh import _line_digest, _oriented_digest
    actual = {_entity_key(e): e for e in index.entities}
    expected = {_entity_key(e): e for e in manifest['entities']}
    if set(actual) != set(expected):
        raise ValueError('Serialized CAD entity IDs changed')
    for key in expected:
        for field in ('physical_tags', 'bounding_entities'):
            if actual[key].get(field, []) != expected[key].get(field, []):
                raise ValueError('Serialized signed CAD incidence or physical membership changed')
    entity_index = {_entity_key(e): i for i, e in enumerate(index.entities)}
    descendants = {}
    for key in sorted(actual):
        mask = np.zeros(len(actual), bool)
        mask[entity_index[key]] = True
        if key[0]:
            for tag in actual[key]['bounding_entities']:
                child = key[0] - 1, abs(int(tag))
                if child not in descendants:
                    raise ValueError('Invalid signed CAD incidence')
                mask |= descendants[child]
        descendants[key] = mask
    xyz, owner = index.read_points(cancel=cancel)
    if coordinate_digest(xyz) != manifest['expected_node_coordinates_sha256']:
        raise ValueError('Serialized node coordinates changed')
    parts = {}
    for block, _, cells in index.iter_elements((15, 1, 2, 3), cancel=cancel):
        parts.setdefault((block.kind, block.entity), []).append(cells)
    blocks = {key: np.concatenate(rows) for key, rows in parts.items()}
    # A discrete NPZ may contain no 0D CAD entities. Its genuine curve junction
    # is then classified on one of the incident curves. Retain that source
    # topology instead of inventing a CAD vertex ID.
    memberships = {}
    if not any(dim == 0 for dim, _ in actual):
        for (typ, tag), cells in blocks.items():
            if typ == 1:
                for node in np.unique(cells):
                    memberships.setdefault(int(node), set()).add(tag)
    for block, _, cells in index.iter_elements(cancel=cancel):
        valid = descendants[block.dimension, block.entity][owner[cells]]
        if np.all(valid):
            continue
        for node in np.unique(cells[~valid]):
            links = memberships.get(int(node), set())
            assigned = _entity_key(index.entities[int(owner[node])])
            if assigned[0] != 1 or assigned[1] not in links or len(links) < 2:
                raise ValueError('Serialized cell references a node classified outside its CAD entity')
            if block.dimension == 1:
                permitted = block.entity in links
            elif block.dimension == 2:
                permitted = bool(links & {abs(int(t)) for t in actual[2, block.entity]['bounding_entities']})
            else:
                permitted = False
            if not permitted:
                raise ValueError('Serialized cell references a node classified outside its CAD entity')
    faces = {tag for typ, tag in blocks if typ in (2, 3)}
    curves = {tag for typ, tag in blocks if typ == 1}
    vertices = {tag for typ, tag in blocks if typ == 15}
    if faces != set(map(int, manifest['source_face_counts'])) or curves != set(map(int, manifest['expected_curves'])):
        raise ValueError('Serialized CAD mesh group inventory changed')
    if vertices != set(map(int, manifest['cad_vertex_positions'])):
        raise ValueError('Original CAD vertex group was lost')
    for tag in faces:
        for typ in (2, 3):
            block = blocks.get((typ, tag))
            if block is None or len(block) != 3 * manifest['source_face_counts'][str(tag)] or _oriented_digest(block + 1) != manifest['expected_skin'][str(tag)][str(typ)]:
                raise ValueError('Oriented CAD surface subdivision changed')
    for tag in curves:
        if _line_digest(blocks[1, tag] + 1) != manifest['expected_curves'][str(tag)]:
            raise ValueError('Oriented CAD curve subdivision changed')
    for tag in vertices:
        if not np.array_equal(xyz[blocks[15, tag].ravel()], manifest['cad_vertex_positions'][str(tag)]):
            raise ValueError('Original CAD vertex coordinate changed')
    if points_path is not None:
        # Private transfer to this inspection's SDK workers. Never use the
        # producer's coordinates or a transfer from a previous inspection.
        with Path(points_path).open("xb") as stream:
            np.save(stream, xyz, allow_pickle=False)
    return {'cad_faces': len(faces), 'meshed_cad_curves': len(curves), 'cad_vertices': len(vertices),
            'node_classification_checked': index.nodes, 'signed_incidence_unchanged': True,
            'discrete_shared_curve_junctions': sum(len(v) > 1 for v in memberships.values()),
            'oriented_skin_unchanged': True, 'oriented_curves_unchanged': True,
            'original_cad_vertices_unchanged': True}


def audit_compact_topology(index, *, cancel=None):
    """Use the established full facet audit after releasing any native model."""
    from .pyramid_free_mesh import face_incidence
    blocks = read_compact_cells(index, cancel=cancel)
    if not {2, 3, 4, 5, 6} <= blocks.keys():
        raise ValueError('Missing pyramid-free volume or skin family')
    check_cancelled(cancel)
    return face_incidence({typ: blocks[typ] for typ in (4, 5, 6)},
                          {typ: blocks[typ] for typ in (2, 3)})


@dataclass(frozen=True)
class StreamSeed:
    points: np.ndarray
    tetrahedra: np.ndarray
    entity_cells: dict
    entities: list
    vertex_order: str


def _pole_bounds(model, source, missing):
    """Re-evaluate collapsed curves on the original CAD, keeping every tag."""
    from uuid import uuid4
    import gmsh
    from .hybrid_boundary_sizing import collapsed_pole

    original = model.getCurrent()
    model.add('pole-reference-' + uuid4().hex)
    try:
        model.occ.importShapes(str(source))
        model.occ.synchronize()
        for entity, vertex, point in missing:
            evidence = collapsed_pole(gmsh, entity['tag'])
            if (not evidence or evidence['vertex'] != vertex
                    or not np.array_equal(evidence['point'], point)):
                raise ValueError('Unmeshed curve is not a matching collapsed CAD pole')
            entity['bbox'] = evidence['curve_bbox']
    finally:
        model.remove()
        model.setCurrent(original)


def prepare_stream_seed(model, *, source_cad=None):
    """Capture the existing native Tet seed, then release its model before writing."""
    from .pyramid_free_mesh import _indexed_mesh, _vertex_order
    points, cells = _indexed_mesh(model)
    solids = model.getEntities(3)
    if len(solids) != 1:
        raise ValueError('Expected one Tet seed solid')
    # Reconstructing a published file must be independent of OS scheduling.
    # The local search has fixed trial limits and includes a full final scan.
    name, order = _vertex_order(points, cells[solids[0]], .025, repair_seconds=None)
    rank = np.argsort(order)
    prepared = {key: rank[block].astype(np.int32) for key, block in cells.items()}
    entities, missing = [], []
    for dim, tag in model.getEntities():
        boundary = model.getBoundary([(dim, tag)], combined=False, oriented=True, recursive=False) if dim else []
        entity = dict(dim=dim, tag=tag,
                      physical_tags=list(map(int, model.getPhysicalGroupsForEntity(dim, tag))),
                      bounding_entities=[int(t) for _, t in boundary])
        entities.append(entity)
        try:
            entity['bbox'] = list(model.getBoundingBox(dim, tag))
        except Exception as exc:
            if (str(exc) != 'Empty bounding box' or source_cad is None or dim != 1
                    or (dim, tag) in cells or len(model.mesh.getNodes(dim, tag)[0])
                    or len(boundary) != 2 or boundary[0] != boundary[1]
                    or boundary[0] not in cells or cells[boundary[0]].shape != (1, 1)):
                raise
            missing.append((entity, boundary[0][1], points[cells[boundary[0]][0, 0]]))
    if missing:
        _pole_bounds(model, source_cad, missing)
    _complete_discrete_incidence(entities, prepared)
    return StreamSeed(points[order], prepared[solids[0]], prepared, entities, name)


def expected_pyramid_free_manifest(points, tetrahedra, entity_cells, entities, *, cancel=None):
    """Recompute expected output coordinates and skin directly from saved seed arrays."""
    from .pyramid_free_mesh import _check_connected_seed, _line_digest, _oriented_digest
    _check_connected_seed(np.asarray(tetrahedra))
    check_cancelled(cancel)
    result = PyramidFreeSubdivision.from_tetrahedra(points, tetrahedra)
    skin, curves, counts, vertices = {}, {}, {}, {}
    for (dim, tag), cells in entity_cells.items():
        check_cancelled(cancel)
        if dim == 0:
            vertices[str(tag)] = np.asarray(points)[np.asarray(cells).ravel()].tolist()
        elif dim == 1:
            curves[str(tag)] = _line_digest(result.refine_lines(cells) + 1)
        elif dim == 2:
            tri, quad = result.refine_triangles(cells)
            skin[str(tag)] = {'2': _oriented_digest(tri + 1), '3': _oriented_digest(quad + 1)}
            counts[str(tag)] = len(cells)
    return dict(nodes=len(result.points), seed_tets=len(tetrahedra),
                expected_node_coordinates_sha256=coordinate_digest(result.points),
                source_face_counts=counts, expected_skin=skin, expected_curves=curves,
                cad_vertex_positions=vertices, entities=[dict(e) for e in entities])


def read_compact_mesh(index, *, cancel=None):
    """Return tag-order points and per-family connectivity, element and CAD tags."""
    xyz, owner = index.read_points(cancel=cancel)
    counts = {typ: sum(b.count for b in index.element_blocks if b.kind == typ) for typ in _WIDTH}
    cells = {typ: np.empty((count, _WIDTH[typ]), np.int32) for typ, count in counts.items() if count}
    element_tags = {typ: np.empty(count, np.int64) for typ, count in counts.items() if count}
    entity_tags = {typ: np.empty(count, np.int32) for typ, count in counts.items() if count}
    cursor = {typ: 0 for typ in cells}
    for block, first, part in index.iter_elements(cancel=cancel):
        begin = cursor[block.kind]
        end = begin + len(part)
        cells[block.kind][begin:end] = part
        element_tags[block.kind][begin:end] = np.arange(block.first_tag + first, block.first_tag + first + len(part))
        entity_tags[block.kind][begin:end] = block.entity
        cursor[block.kind] = end
    return dict(points=xyz, node_entities=owner, entities=index.entities, cells=cells,
                element_tags=element_tags, entity_tags=entity_tags)


def _complete_discrete_incidence(entities, cells):
    """Infer missing curve/face incidence from actual oriented mesh traces only."""
    lookup = {_entity_key(e): e for e in entities}
    segments = {}
    curve_sets = {}
    point_nodes = {int(np.asarray(rows).ravel()[0]): tag for (dim, tag), rows in cells.items() if dim == 0}
    for (dim, tag), rows in cells.items():
        if dim != 1:
            continue
        curve_sets[tag] = set()
        for a, b in rows:
            a, b = int(a), int(b)
            key = tuple(sorted((a, b)))
            if key in segments:
                raise ValueError('A source curve segment has duplicate entity ownership')
            segments[key] = tag, (1 if a < b else -1)
            curve_sets[tag].add(key)
        entity = lookup[1, tag]
        if not entity.get('bounding_entities') and point_nodes:
            nodes, degree = np.unique(rows, return_counts=True)
            endpoints = nodes[degree == 1]
            if len(endpoints) == 2 and all(int(n) in point_nodes for n in endpoints):
                balance = {int(n): 0 for n in endpoints}
                for a, b in rows:
                    if int(a) in balance:
                        balance[int(a)] -= 1
                    if int(b) in balance:
                        balance[int(b)] += 1
                if set(balance.values()) != {-1, 1}:
                    raise ValueError('Source curve segments have inconsistent orientation')
                entity['bounding_entities'] = [sign * point_nodes[n] for n, sign in sorted(balance.items())]
    for (dim, tag), rows in cells.items():
        if dim != 2 or lookup[2, tag].get('bounding_entities'):
            continue
        edges = rows[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2)
        ordered, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
        winding = np.bincount(inverse, weights=np.where(edges[:, 0] < edges[:, 1], 1, -1))
        if np.any(counts > 2) or np.any(winding[counts == 2] != 0):
            raise ValueError('Nonmanifold or inconsistently oriented source CAD face')
        uses = {}
        for edge, count, sign in zip(ordered, counts, winding):
            key = tuple(map(int, edge))
            if key not in segments:
                if count == 1:
                    raise ValueError('Discrete CAD face boundary lacks its original curve segment')
                continue
            curve, direction = segments[key]
            record = uses.setdefault(curve, {'keys': set(), 'signs': set(), 'seam': 0})
            record['keys'].add(key)
            if count == 2:
                record['signs'].update((-1, 1))
                record['seam'] += 1
            else:
                record['signs'].add(int(sign) * direction)
        boundary = []
        for curve, use in sorted(uses.items()):
            if use['keys'] != curve_sets[curve]:
                raise ValueError('A discrete CAD face uses only part of an original curve')
            if len(use['signs']) > 1 and use['seam'] != len(use['keys']):
                raise ValueError('Discrete curve orientation is inconsistent along a face')
            boundary.extend(sign * curve for sign in sorted(use['signs']))
        lookup[2, tag]['bounding_entities'] = boundary
        lookup[2, tag]['incidence_reconstructed_from_mesh'] = True
    solids = [e for e in entities if e['dim'] == 3]
    if len(solids) == 1 and not solids[0].get('bounding_entities'):
        solids[0]['bounding_entities'] = [tag for dim, tag in sorted(cells) if dim == 2]
