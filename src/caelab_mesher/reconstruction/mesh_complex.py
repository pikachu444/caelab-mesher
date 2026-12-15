"""Revisioned oriented Tet4 incidence and fixed-chain cavity operations.

Cell indices refer to the current compact table. A proposal belongs to a single
revision. Canonical node tuples survive unrelated row compaction.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import NamedTuple

import numpy as np

from .linear_quality import _IDEAL, element_quality


_FACES = np.array(((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)))
_EDGES = tuple(combinations(range(4), 2))
_REFERENCE_INVERSE = np.linalg.inv(np.asarray(_IDEAL["tet4"])[1:].T)
_CORNERS = [[i for i, edge in enumerate(_EDGES) if corner in edge] for corner in range(4)]


def _connectivity(values, width, point_count, name):
    raw = np.asarray(values)
    if raw.ndim != 2 or raw.shape[1] != width or raw.dtype.kind not in "iu" or not len(raw):
        raise ValueError(f"Expected nonempty integer {name} connectivity of width {width}")
    if raw.min() < 0 or raw.max() >= point_count or np.any(np.diff(np.sort(raw, axis=1), axis=1) == 0):
        raise ValueError(f"Repeated or out-of-range node in {name}")
    return np.ascontiguousarray(raw, dtype=np.int64)


def _keys(rows):
    data = np.ascontiguousarray(rows, dtype=np.int64)
    dtype = np.dtype([(f"n{i}", np.int64) for i in range(data.shape[1])])
    return data.view(dtype).ravel()


def _lookup(keys, row):
    key = _keys(np.asarray(row, dtype=np.int64).reshape(1, -1))[0]
    index = int(np.searchsorted(keys, key))
    return index if index < len(keys) and keys[index] == key else None


def _parity(triangles):
    a, b, c = triangles.T
    return 1-2*(((a > b).astype(np.int8)+(a > c)+(b > c)) % 2)


def _face_order(faces):
    """Lexicographic ordering, with a lossless uint64 key for compact node numbers."""
    if (len(faces) >= 1024 and faces.dtype.kind in "iu"
            and int(faces.min()) >= 0 and int(faces.max()) < 1 << 21):
        key = faces[:, 0].astype(np.uint64)
        for column in (1, 2):
            key <<= 21
            key |= faces[:, column].astype(np.uint64, copy=False)
        return np.argsort(key)
    return np.lexsort(faces.T[::-1])


def _require_single_component(size, left, right):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix((np.ones(len(left), dtype=bool), (left, right)), shape=(size, size))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Expected a single face-connected tetrahedral domain")


def _complex(tetrahedra, triangles, *, require_connected=False):
    """Validate the oriented complex; not a global geometric intersection test."""
    cells, order = _cell_order(tetrahedra)
    keys, counts, signs = _skin_incidence(tetrahedra[:, _FACES].reshape(-1, 3), triangles,
                                          len(tetrahedra) if require_connected else None)
    if not np.array_equal(signs, _parity(triangles)):
        raise ValueError("Supplied triangular skin is not outward")
    return keys, counts, cells, order


def _cell_order(tetrahedra):
    if not len(tetrahedra):
        raise ValueError("Expected nonempty tetrahedral complex")
    # Sort integer columns directly. Avoid the generic structured-record
    # comparator and a full inverse map for four faces per tetrahedron.
    rows = np.sort(tetrahedra, axis=1)
    order = np.lexsort(rows.T[::-1])
    cells = _keys(rows[order])
    if np.any(cells[1:] == cells[:-1]):
        raise ValueError("Duplicate input tetrahedron")
    return cells, order


def _skin_incidence(faces, triangles, connected_size=None):
    """Return the verified outward sign in the original skin row order."""
    if not len(faces) or (connected_size is not None and len(faces) != 4 * connected_size):
        raise ValueError("Expected four faces per tetrahedron")
    canonical = np.sort(faces, axis=1)
    permutation = _face_order(canonical)
    sorted_faces = _keys(canonical[permutation])
    del canonical
    starts = np.flatnonzero(np.r_[True, sorted_faces[1:] != sorted_faces[:-1]])
    keys = sorted_faces[starts]
    del sorted_faces
    counts = np.diff(np.r_[starts, len(faces)])
    sums = np.add.reduceat(_parity(faces)[permutation], starts)
    if np.any(counts > 2) or np.any(sums[counts == 2] != 0):
        raise ValueError("Non-manifold or inconsistently oriented tetrahedral face")
    del faces
    if connected_size is not None:
        # After manifold validation every interior face contributes exactly
        # one dual edge. Reuse its two owners from the oriented face check.
        shared = starts[counts == 2]
        _require_single_component(connected_size, permutation[shared] // 4, permutation[shared + 1] // 4)
    boundary = np.sort(triangles, axis=1)
    skin = _keys(boundary)
    skin_order = _face_order(boundary)
    if not np.array_equal(keys[counts == 1], skin[skin_order]):
        raise ValueError("Supplied surface is not the complete Tet skin")
    signs = np.empty(len(triangles), dtype=np.int8)
    signs[skin_order] = sums[counts == 1]
    return keys, counts, signs


def _oriented_boundary(tetrahedra):
    sides = tetrahedra[:, _FACES].reshape(-1, 3)
    counter = Counter()
    for row, sign in zip(np.sort(sides, axis=1).tolist(), _parity(sides).tolist()):
        counter[tuple(row)] += sign
    return {key: value for key, value in counter.items() if value}


@lru_cache(maxsize=16)
def _polygon_triangulations(count):
    """Return Catalan triangulations of a polygon's local indices, not node IDs."""
    def enumerate_polygon(ring):
        if len(ring) < 3:
            return ((),)
        if len(ring) == 3:
            return ((ring,),)
        return tuple(left+right+((ring[0], ring[k], ring[-1]),)
                     for k in range(1, len(ring)-1)
                     for left in enumerate_polygon(ring[:k+1])
                     for right in enumerate_polygon(ring[k:]))
    return enumerate_polygon(tuple(range(count)))


def _ring_cycle(cells, a, b):
    graph = defaultdict(set)
    for tet in cells:
        other = [int(v) for v in tet if v != a and v != b]
        if len(other) != 2:
            return None
        graph[other[0]].add(other[1])
        graph[other[1]].add(other[0])
    if len(graph) != len(cells) or any(len(neighbors) != 2 for neighbors in graph.values()):
        return None
    start = min(graph)
    path, previous, current = [start], None, start
    while True:
        following = min(graph[current]-({previous} if previous is not None else set()))
        if following == start:
            break
        if following in path:
            return None
        path.append(following)
        previous, current = current, following
    return tuple(path) if len(path) == len(graph) else None


def bisect_rows(rows, edge, midpoint):
    """Bisect all uses of one edge without changing simplex orientation."""
    i, j = edge
    hits = (rows == i).any(1) & (rows == j).any(1)
    if not hits.any():
        return rows
    a, b = rows[hits].copy(), rows[hits].copy()
    a[a == j] = midpoint
    b[b == i] = midpoint
    return np.vstack((rows[~hits], a, b))


def _shell(cells):
    faces = cells[:, _FACES].reshape(-1, 3)
    _, first, counts = np.unique(np.sort(faces, axis=1), axis=0,
                                 return_index=True, return_counts=True)
    return faces[first[counts == 1]]


def _quality_and_volume(points, tetrahedra):
    quality = np.empty((len(tetrahedra), 2))
    volume = np.empty(len(tetrahedra))
    for start in range(0, len(tetrahedra), 16384):
        rows = slice(start, start+16384)
        p = points[tetrahedra[rows]]
        local = p-p[:, :1]
        h = np.linalg.norm(local, axis=2).max(axis=1)
        if np.any(h <= 0):
            raise ValueError("Degenerate tetrahedron")
        q = element_quality("tet4", local/h[:, None, None])
        quality[rows] = np.column_stack((q.sj, q.sicn))
        volume[rows] = np.linalg.det(local[:, 1:])/6
    if (not np.isfinite(volume).all() or np.any(volume <= 0)
            or not np.isfinite(quality).all() or np.any(quality <= 0)):
        raise ValueError("Expected finite positive tetrahedron determinants and quality")
    return quality, volume


def _poll(cancel):
    if cancel is not None and getattr(cancel, "is_set", cancel)():
        raise InterruptedError("Meshing cancelled.")


def _indices(values, count):
    raw = np.asarray(list(values))
    if not len(raw):
        return []
    if (raw.ndim != 1 or raw.dtype.kind not in "iu" or raw.min() < 0 or raw.max() >= count
            or len(np.unique(raw)) != len(raw)):
        raise ValueError("Expected distinct in-range indices")
    return sorted(raw.tolist())


def _regions(values, count):
    raw = np.asarray(values)
    if raw.shape != (count,) or raw.dtype.kind not in "iu" or (
            count and int(raw.max()) > np.iinfo(np.int64).max):
        raise ValueError("Expected one integer region per tetrahedron")
    return raw.astype(np.int64)


def _coordinates(values):
    raw = np.asarray(values)
    if (raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in "fiu"
            or not np.isfinite(raw).all()):
        raise ValueError("Expected finite real 3D coordinates")
    return raw.astype(float)


def _determinants(points, cells):
    p = points[cells]
    return np.linalg.det(p[:, 1:]-p[:, :1])


class FaceUse(NamedTuple):
    cell: int
    region: int
    sign: int


def _incidence(cells, regions, rows):
    """Build either the initial index or the contributions of a local patch."""
    stars, edges, faces, keys = defaultdict(list), defaultdict(list), defaultdict(list), {}
    for i, tet, region in zip(rows, cells.tolist(), regions.tolist()):
        key = tuple(sorted(tet))
        if key in keys:
            raise ValueError("Duplicate tetrahedron")
        keys[key] = i
        for v in key:
            stars[v].append(i)
        for edge in combinations(key, 2):
            edges[edge].append(i)
        a, b, c, d = tet
        for u, v, w in ((b, c, d), (a, d, c), (a, b, d), (a, c, b)):
            sign = -1 if ((u > v)+(u > w)+(v > w)) % 2 else 1
            faces[tuple(sorted((u, v, w)))].append(FaceUse(i, region, sign))
    return (*({k: tuple(v) for k, v in table.items()} for table in (stars, edges, faces)), keys)


def _skin(faces):
    """Each region owns an outward integer chain, including both interface sides."""
    skins = defaultdict(dict)
    for f, uses in faces.items():
        if len(uses) == 2 and uses[0].sign == -uses[1].sign:
            if uses[0].region == uses[1].region:
                continue
        elif len(uses) != 1:
            raise ValueError("Non-manifold or inconsistently oriented face")
        for use in uses:
            skins[use.region][f] = use.sign
    return dict(skins)


def _verify_links(stars, cells, regions):
    """A material vertex link must be a connected sphere or a single disk.

    Opposite face uses already ensure oriented triangle gluings. Check the
    boundary degree and Euler characteristic as well as dual connectivity,
    so pinches along either an edge or a vertex cannot pass as a manifold.
    """
    for v, rows in stars.items():
        groups = defaultdict(list)
        for i in rows:
            groups[int(regions[i])].append(i)
        for group in groups.values():
            vertices, open_edges, adjacency = set(), {}, defaultdict(list)
            for i in group:
                tri = sorted(n for n in cells[i].tolist() if n != v)
                vertices.update(tri)
                for edge in combinations(tri, 2):
                    other = open_edges.pop(edge, None)
                    if other is None:
                        open_edges[edge] = i
                    else:
                        adjacency[i].append(other)
                        adjacency[other].append(i)
            degree = Counter(n for e in open_edges for n in e)
            chi2 = 2*len(vertices)-len(group)-len(open_edges)
            if chi2 != (2 if degree else 4) or any(n != 2 for n in degree.values()):
                raise ValueError("Non-manifold vertex or edge link")
            visited, pending = {group[0]}, [group[0]]
            while pending:
                for i in adjacency[pending.pop()]:
                    if i not in visited:
                        visited.add(i)
                        pending.append(i)
            if len(visited) != len(group):
                raise ValueError("Disconnected material vertex link")


@dataclass(frozen=True)
class Cavity:
    cells: tuple[int, ...]
    nodes: tuple[int, ...]
    priority: tuple
    stable_key: tuple


def color_disjoint_cavities(cavities):
    """First-fit color on complete cell and node footprints, in stable priority order."""
    batches, used = [], defaultdict(set)
    for c in sorted(cavities, key=lambda c: (c.priority, c.stable_key)):
        resources = [(0, i) for i in c.cells]+[(1, v) for v in c.nodes]
        forbidden = set().union(*(used[r] for r in resources))
        color = 0
        while color in forbidden:
            color += 1
        if color == len(batches):
            batches.append([])
        batches[color].append(c)
        for r in resources:
            used[r].add(color)
    return batches


@dataclass(frozen=True)
class Proposal:
    revision: int
    remove_cells: tuple[int, ...]
    add_cells: np.ndarray
    new_points: np.ndarray | None = None

    def apply(self, mesh, **kwargs):
        if self.revision != mesh.revision:
            raise ValueError("Stale cavity proposal")
        return mesh.apply_transaction(self.remove_cells, self.add_cells,
                                      new_points=self.new_points, **kwargs)


def _checked_skin(triangles, expected, size):
    rows = _connectivity(triangles, 3, size, "skin")
    actual = dict(zip(map(tuple, np.sort(rows, axis=1).tolist()), _parity(rows).tolist()))
    if len(rows) != len(actual) or actual != expected:
        raise ValueError("Supplied skin is incomplete or not outward")


def _updated_index(index, old, new, removed, *, faces=False):
    """Prepare replacement entries. Empty entries denote deletion."""
    delta = {}
    for k in sorted(old.keys() | new.keys()):
        outside = [u for u in index.get(k, ()) if (u.cell if faces else u) not in removed]
        delta[k] = tuple(sorted((*outside, *new.get(k, ()))))
    return delta


class TetComplex:
    """Oriented Tet4 complex. All public connectivity and vertex indices are zero-based."""

    def __init__(self, points, tetrahedra, region_ids=None, *, boundary_faces=None,
                 locked_faces=(), locked_edges=(), locked_vertices=(), reference_points=None,
                 allow_tangled=False):
        self.points = _coordinates(points)
        self.tetrahedra = _connectivity(tetrahedra, 4, len(self.points), "Tet4").copy()
        count = len(self.tetrahedra)
        self.region_ids = (np.ones(count, dtype=np.int64) if region_ids is None
                           else _regions(region_ids, count))
        self.reference_points = None if reference_points is None else _coordinates(reference_points)
        if self.reference_points is not None:
            if self.reference_points.shape != self.points.shape:
                raise ValueError("Expected aligned reference points")
            _quality_and_volume(self.reference_points, self.tetrahedra)
        self.revision = 0
        if type(allow_tangled) is not bool:
            raise ValueError("Expected boolean allow_tangled")
        self.allow_tangled = allow_tangled
        det = _determinants(self.points, self.tetrahedra)
        if not np.isfinite(det).all() or (not allow_tangled and np.any(det <= 0)):
            raise ValueError("Expected finite positive tetrahedron determinants")
        self.vertex_stars, self.edge_links, self.face_incidence, self.cell_index = _incidence(
            self.tetrahedra, self.region_ids, range(count))
        self.region_skins = _skin(self.face_incidence)
        _verify_links(self.vertex_stars, self.tetrahedra, self.region_ids)
        self.boundary_faces = {f: u[0].sign for f, u in self.face_incidence.items() if len(u) == 1}
        self.interface_faces = frozenset(f for f, u in self.face_incidence.items()
                                         if len(u) == 2 and u[0].region != u[1].region)
        if isinstance(boundary_faces, dict):
            if boundary_faces.keys() != self.region_skins.keys():
                raise ValueError("Missing region skin")
            for region, triangles in boundary_faces.items():
                _checked_skin(triangles, self.region_skins[region], len(self.points))
        elif boundary_faces is not None:
            _checked_skin(boundary_faces, self.boundary_faces, len(self.points))
        faces = {tuple(sorted(f)) for f in locked_faces} | self.boundary_faces.keys() | self.interface_faces
        edges = {tuple(sorted(e)) for e in locked_edges} | {e for f in faces for e in combinations(f, 2)}
        vertices = set(locked_vertices) | {v for e in edges for v in e}
        if (not faces <= self.face_incidence.keys() or not edges <= self.edge_links.keys()
                or not vertices <= self.vertex_stars.keys()):
            raise ValueError("Protected entity absent from complex")
        self.locked_faces = frozenset(faces)
        self.locked_edges = frozenset(edges)
        self.locked_vertices = frozenset(vertices)
        self._freeze()

    def verify_skins(self):
        """Reconstruct the oriented material chains from the current face index."""
        if _skin(self.face_incidence) != self.region_skins:
            raise ValueError("Changed exterior or material interface chain")

    def _freeze(self):
        for array in (self.points, self.tetrahedra, self.region_ids, self.reference_points):
            if array is not None:
                array.flags.writeable = False

    def star_rows(self, nodes):
        """Union of complete incident stars, in compact row order."""
        return np.asarray(sorted({i for v in nodes for i in self.vertex_stars[v]}), dtype=np.int64)

    @staticmethod
    def vertex_components(cells, rows):
        """Vertex-connected row groups for detached audits and indexed trials.

        Only selected rows enter the graph. Link each incidence to one owner
        to avoid a quadratic clique at high-valence nodes.
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        if not len(rows):
            return []
        _, first, inverse = np.unique(cells[rows].ravel(), return_index=True, return_inverse=True)
        graph = coo_matrix((np.ones(4*len(rows), bool),
                            (np.repeat(np.arange(len(rows)), 4), first[inverse]//4)),
                           shape=(len(rows), len(rows)))
        _, labels = connected_components(graph, directed=False)
        order = np.argsort(labels, kind="stable")
        return np.split(rows[order], np.flatnonzero(np.diff(labels[order]))+1)

    def cavity(self, rows, priority=(), stable_key=None):
        """Expand the footprint through every incident star, including shell touches."""
        rows = _indices(rows, len(self.tetrahedra))
        nodes = tuple(np.unique(self.tetrahedra[rows]).tolist())
        touched = self.star_rows(nodes)
        if stable_key is None:
            stable_key = tuple(sorted(tuple(sorted(t)) for t in self.tetrahedra[rows].tolist()))
        footprint = tuple(touched.tolist())
        neighbors = tuple(np.unique(self.tetrahedra[list(footprint)]).tolist())
        return Cavity(footprint, neighbors, priority, stable_key)

    def color_disjoint_cavities(self, cavities):
        return color_disjoint_cavities(c if isinstance(c, Cavity) else self.cavity(c) for c in cavities)

    def apply_transaction(self, remove_cells=(), add_cells=(), *, add_region_ids=None,
                          moved_nodes=None, new_points=None, cancel=None, allow_tangled=False,
                          _chart_nodes=(), new_reference_points=None, moved_reference_nodes=None):
        """Prepare all arrays and incidence deltas before publishing a new revision.

        Removes and additions are simultaneous. Preserve the chain separately
        for each material. Coordinate-only edits also check the entire star.
        """
        _poll(cancel)
        if type(allow_tangled) is not bool or (allow_tangled and not self.allow_tangled):
            raise ValueError("Untangling requires an explicitly tangled complex")
        remove = _indices(remove_cells, len(self.tetrahedra))
        moved = {} if moved_nodes is None else moved_nodes
        nodes = _indices(moved, len(self.points))
        if (set(nodes) & self.locked_vertices)-set(_chart_nodes):
            raise ValueError("Cannot move a protected vertex")
        if any(n not in self.vertex_stars for n in nodes):
            raise ValueError("Cannot move an unused vertex")
        xyz, ref = self.points, self.reference_points
        if moved_reference_nodes:
            if ref is None or not set(moved_reference_nodes) <= set(nodes).intersection(_chart_nodes):
                raise ValueError("Reference relocation requires a paired carrier move")
            ref = ref.copy()
            ref[list(moved_reference_nodes)] = _coordinates(list(moved_reference_nodes.values()))
        if new_reference_points is not None and (new_points is None or ref is None):
            raise ValueError("Expected aligned paired insertion")
        if nodes:
            xyz = xyz.copy()
            xyz[nodes] = _coordinates([moved[n] for n in nodes])
        if new_points is not None:
            extra = _coordinates(new_points)
            xyz = np.vstack((xyz, extra))
            if ref is not None:
                extra_ref = extra if new_reference_points is None else _coordinates(new_reference_points)
                if extra_ref.shape != extra.shape:
                    raise ValueError("Expected aligned paired insertion")
                ref = np.vstack((ref, extra_ref))
        if bool(remove) != bool(len(add_cells)) or (not remove and new_points is not None):
            raise ValueError("A replacement needs both old and new cells")
        cells, labels = self.tetrahedra, self.region_ids
        deltas = []
        affected = {i for n in nodes for i in self.vertex_stars[n]}
        old_affected = sorted(affected.union(remove))
        if remove:
            add = _connectivity(add_cells, 4, len(xyz), "replacement")
            if set(add.ravel())-set(cells[remove].ravel())-set(range(len(self.points), len(xyz))):
                raise ValueError("Replacement reuses a vertex outside the cavity")
            if not set(range(len(self.points), len(xyz))) <= set(add.ravel()):
                raise ValueError("Unused inserted point")
            if add_region_ids is None:
                if len(np.unique(labels[remove])) != 1:
                    raise ValueError("Specify replacement regions for a mixed cavity")
                add_labels = np.full(len(add), labels[remove[0]], dtype=np.int64)
            else:
                add_labels = _regions(add_region_ids, len(add))
            # Compact only holes left by a shrinking cavity. Other row slots
            # retain their indices. The tail contributes to the index delta.
            length = len(cells)-len(remove)+len(add)
            tail = sorted(set(range(length, len(cells)))-set(remove))
            old_rows = sorted(remove+tail)
            slots = [i for i in old_rows if i < length]+list(range(len(cells), length))
            new_cells = np.vstack((add, cells[tail]))
            new_labels = np.r_[add_labels, labels[tail]]
            old = _incidence(cells[old_rows], labels[old_rows], old_rows)
            new = _incidence(new_cells, new_labels, slots)
            if _skin(old[2]) != _skin(new[2]):
                raise ValueError("Changed oriented cavity boundary or region")
            if any(k in self.cell_index for k in new[3].keys()-old[3].keys()):
                raise ValueError("Duplicate exterior tetrahedron")
            if any(k in self.edge_links for k in new[1].keys()-old[1].keys()):
                raise ValueError("Replacement edge has an outside owner")
            for i, (index, locks) in enumerate(((self.vertex_stars, self.locked_vertices),
                                                (self.edge_links, self.locked_edges),
                                                (self.face_incidence, self.locked_faces))):
                delta = _updated_index(index, old[i], new[i], set(old_rows), faces=i == 2)
                if any(k in locks and not uses for k, uses in delta.items()):
                    raise ValueError("Deleted protected entity")
                if i == 2:
                    _skin({f: u for f, u in delta.items() if u})
                deltas.append((index, delta))
            deltas.append((self.cell_index, {**dict.fromkeys(old[3]), **new[3]}))
            cells = np.empty((length, 4), dtype=np.int64)
            labels = np.empty(length, dtype=np.int64)
            size = min(length, len(self.tetrahedra))
            cells[:size], labels[:size] = self.tetrahedra[:size], self.region_ids[:size]
            cells[slots], labels[slots] = new_cells, new_labels
            _verify_links(deltas[0][1], cells, labels)
            affected.difference_update(old_rows)
            affected.update(slots[:len(add)])
            affected.update(slot for slot, i in zip(slots[len(add):], tail) if i in old_affected)
        if not affected:
            raise ValueError("Empty transaction")
        det = _determinants(xyz, cells[sorted(affected)])
        if not np.isfinite(det).all() or (not allow_tangled and np.any(det <= 0)):
            raise ValueError("Nonpositive or nonfinite affected determinant")
        if ref is not None and (remove or moved_reference_nodes):
            _, updated = _quality_and_volume(ref, cells[sorted(affected)])
            if not moved_reference_nodes:
                original = _determinants(self.reference_points, self.tetrahedra[old_affected])/6
                for region in np.unique(self.region_ids[old_affected]):
                    left = original[self.region_ids[old_affected] == region]
                    right = updated[labels[sorted(affected)] == region]
                    if not np.isclose(left.sum(), right.sum(), rtol=1e-10, atol=0):
                        raise ValueError("Changed fixed reference volume")
        # The signed sums telescope on a fixed oriented shell. Check the
        # floating result independently for every incident material, including
        # the exterior stars of vertices moved in the same transaction.
        if not set(nodes).intersection(_chart_nodes):
            before = _determinants(self.points, self.tetrahedra[old_affected])
            old_regions = self.region_ids[old_affected]
            new_regions = labels[sorted(affected)]
            for region in np.union1d(old_regions, new_regions):
                left, right = before[old_regions == region], det[new_regions == region]
                scale = max(abs(left).sum(), abs(right).sum())
                if abs(left.sum()-right.sum()) > 1e-10*scale:
                    raise ValueError("Changed fixed-skin material volume")
        _poll(cancel)
        for index, delta in deltas:
            for key, value in delta.items():
                if value is None or value == ():
                    index.pop(key, None)
                else:
                    index[key] = value
        self.points, self.reference_points = xyz, ref
        self.tetrahedra, self.region_ids = cells, labels
        self._freeze()
        self.revision += 1
        return self.revision

    def _bisected_patch(self, edge, ref_point, fraction, cad_faces):
        """Stage a conforming split on a paired, single-region patch.

        The only allowed change to the chain is the same subdivision of
        every incident exterior triangle. Never split an artificial cut.
        The initial trial point is on the old chord, preserving its volume.
        """
        if self.reference_points is None or len(self.region_skins) != 1 or edge not in self.edge_links:
            raise ValueError("Expected an existing paired edge")
        if not 0 < fraction < 1:
            raise ValueError("Expected an interior edge fraction")
        shell = _shell(self.tetrahedra)
        active = (shell == edge[0]).any(1) & (shell == edge[1]).any(1)
        carriers = {tuple(sorted(face)) for face in cad_faces}
        if any(tuple(sorted(face)) not in carriers for face in shell[active]):
            raise ValueError("Split touches the artificial patch boundary")
        mid = len(self.points)
        cells = bisect_rows(self.tetrahedra, edge, mid)
        skin = bisect_rows(shell, edge, mid)
        a, b = self.points[list(edge)]
        point = a+fraction*(b-a)
        ref = np.vstack((self.reference_points, ref_point))
        staged = TetComplex(np.vstack((self.points, point)), cells,
                            np.full(len(cells), self.region_ids[0]), boundary_faces=skin,
                            reference_points=ref)
        # Check each parent's chord subdivision before adding a world-space
        # offset to the midpoint. A rounded temporary exterior point need
        # not be exactly collinear. The staged complex above separately
        # checks both sets of stored coordinates, including the CAD projection.
        parents = self.tetrahedra[list(self.edge_links[edge])]
        children = bisect_rows(parents, edge, mid)
        local = np.vstack((self.points-a, fraction*(b-a)))
        old = _determinants(local, parents)
        new = _determinants(local, children).reshape(2, -1).sum(0)
        if not np.allclose(old, new, rtol=1e-10, atol=0):
            raise ValueError("Changed chord subdivision volume")
        if not active.any():
            # Interior insertions must also preserve the stored fixed shell.
            for before, after in ((self.points, staged.points), (self.reference_points, ref)):
                old = _determinants(before, parents).sum()
                new = _determinants(after, children).sum()
                if not np.isclose(old, new, rtol=1e-10, atol=0):
                    raise ValueError("Changed fixed-skin split volume")
        staged.revision = self.revision
        return staged

    def _proposals(self, rows, candidates):
        """Test oriented templates in a batch. Only a *global* reversal is legal."""
        old = self.tetrahedra[list(rows)]
        shell = _oriented_boundary(old)
        det = _determinants(self.points, candidates.reshape(-1, 4)).reshape(candidates.shape[:2])
        # A near-coplanar new diagonal has an unreliable orientation under
        # transport. Reject ambiguous proposals relative to their own edges.
        p = self.points[candidates]
        scale = np.linalg.norm(p[:, :, 1:]-p[:, :, :1], axis=-1).max(2)
        tol = 1e-11*scale**3
        valid = np.isfinite(det).all(1) & ((det > tol).all(1) | (det < -tol).all(1))
        old_edges = {e for t in old.tolist() for e in combinations(sorted(t), 2)}
        old_faces = {tuple(sorted(f)) for f in old[:, _FACES].reshape(-1, 3).tolist()}
        for index in np.flatnonzero(valid):
            cells = candidates[index].copy()
            if det[index, 0] < 0:
                cells[:, [0, 1]] = cells[:, [1, 0]]
            edges = {e for t in cells.tolist() for e in combinations(sorted(t), 2)}
            faces = {tuple(sorted(f)) for f in cells[:, _FACES].reshape(-1, 3).tolist()}
            if ((old_faces-faces) & self.locked_faces or (old_edges-edges) & self.locked_edges
                    or any(f in self.face_incidence for f in faces-old_faces)
                    or any(e in self.edge_links for e in edges-old_edges)
                    or any(tuple(sorted(t)) in self.cell_index for t in cells.tolist())
                    or _oriented_boundary(cells) != shell):
                continue
            yield Proposal(self.revision, tuple(rows), cells)

    def propose_flip_2_to_3(self, face_key):
        key = tuple(sorted(face_key))
        uses = self.face_incidence.get(key, ())
        if len(uses) != 2 or key in self.locked_faces:
            return None
        rows = tuple(u.cell for u in uses)
        d, e = [next(v for v in self.tetrahedra[i] if v not in key) for i in rows]
        if tuple(sorted((d, e))) in self.edge_links:
            return None
        a, b, c = key
        candidate = np.array([[(d, e, a, b), (d, e, b, c), (d, e, c, a)]], dtype=np.int64)
        return next(self._proposals(rows, candidate), None)

    def propose_edge_ring_retriangulation(self, edge_key, max_degree=7):
        edge = tuple(sorted(edge_key))
        rows = self.edge_links.get(edge, ())
        if edge in self.locked_edges or not 3 <= len(rows) <= max_degree:
            return ()
        if len(np.unique(self.region_ids[list(rows)])) != 1:
            return ()
        cycle = _ring_cycle(self.tetrahedra[list(rows)], *edge)
        if cycle is None:
            return ()
        polygon = np.asarray(cycle)[np.asarray(_polygon_triangulations(len(cycle)))]
        # Each diagonal triangle is shared by the two cones with opposite signs.
        candidates = np.empty((len(polygon), 2*(len(cycle)-2), 4), dtype=np.int64)
        candidates[:, 0::2, 0], candidates[:, 1::2, 0] = edge
        candidates[:, 0::2, 1:] = polygon
        candidates[:, 1::2, 1:] = polygon[:, :, [0, 2, 1]]
        return tuple(self._proposals(rows, candidates))

    def propose_flip_3_to_2(self, edge_key):
        return next(iter(self.propose_edge_ring_retriangulation(edge_key, 3)), None)

    def propose_flip_4_to_4(self, edge_key):
        if len(self.edge_links.get(tuple(sorted(edge_key)), ())) != 4:
            return ()
        return self.propose_edge_ring_retriangulation(edge_key, 4)

    def propose_interior_vertex_insertion(self, cavity_cells, position, *, moved_nodes=None):
        rows = _indices(cavity_cells, len(self.tetrahedra))
        if not rows or len(np.unique(self.region_ids[rows])) != 1:
            return None
        old = self.tetrahedra[rows]
        shell = _shell(old)
        if 2*len(np.unique(shell)) != len(shell)+4:
            return None
        interior = set(np.unique(old))-set(np.unique(shell))
        if interior & self.locked_vertices:
            return None
        outside = {tuple(sorted(f)) for f in shell.tolist()}
        inside = {tuple(sorted(f)) for f in old[:, _FACES].reshape(-1, 3).tolist()}-outside
        if inside & self.locked_faces:
            return None
        shell_edges = {e for f in outside for e in combinations(f, 2)}
        if any(e in self.locked_edges and e not in shell_edges
               for t in old.tolist() for e in combinations(sorted(t), 2)):
            return None
        extra = _coordinates([position])
        xyz = np.vstack((self.points, extra))
        if moved_nodes:
            xyz[list(moved_nodes)] = list(moved_nodes.values())
        cells = np.column_stack((np.full(len(shell), len(self.points)), shell))
        det = _determinants(xyz, cells)
        if not np.isfinite(det).all() or np.any(det <= 0):
            return None
        try:
            _complex(cells, shell, require_connected=True)
        except ValueError:
            return None
        return Proposal(self.revision, tuple(rows), cells, extra)
