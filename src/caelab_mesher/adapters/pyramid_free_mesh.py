"""Gmsh adapter for conforming pyramid-free refinement of a single Tet4 solid."""

from hashlib import sha256
from itertools import combinations, permutations
import time

import numpy as np

from ..reconstruction.pyramid_free import PyramidFreeSubdivision
from ..reconstruction.meshing_process import check_cancelled, current_cancellation
from .gmsh_quality import FAMILIES, _corner_jacobians


MIN_TET_SICN = 0.08

_PARENT_EDGES = tuple(combinations(range(4), 2))
# Distinct corner triples of the Hex8, Wedge6 and Tet4 templates. Edge indices
# follow 01, 02, 03, 12, 13, 23; their determinant magnitude is common.
_CHILD_CORNER_TRIPLES = (
    (0, 3, 5), (0, 1, 5), (0, 3, 4), (0, 4, 5),
    (1, 3, 5), (0, 1, 2), (2, 4, 5),
)


def inherited_tet_quality(model):
    """Each parent leaves three similar child Tets, even when reoriented."""
    mesh = model.mesh
    tags, connectivity = mesh.getElementsByType(4)
    if not len(tags):
        raise ValueError("No Tet4 seed elements")
    quality = np.abs(mesh.getElementQualities(tags, "minSICN"))
    if not np.isfinite(quality).all():
        raise ValueError("Non-finite Tet4 seed SICN")
    node_ids, xyz, _ = mesh.getNodes()
    ordering = np.argsort(node_ids)
    points = xyz.reshape(-1, 3)[ordering]
    rows = np.searchsorted(node_ids[ordering], connectivity).reshape(-1, 4)
    minimum_corner = np.empty(len(rows))
    for start in range(0, len(rows), 20000):
        # Reversed input is reoriented by the established subdivision. Orient
        # the temporary quality coordinates before taking the corner minimum.
        coordinates = points[rows[start:start + 20000]]
        reversed_rows = np.linalg.det(coordinates[:, 1:] - coordinates[:, :1]) < 0
        coordinates[reversed_rows] = coordinates[reversed_rows][:, [1, 0, 2, 3]]
        minimum_corner[start:start + 20000] = _corner_jacobians(coordinates, FAMILIES[4][1])
    if not np.isfinite(minimum_corner).all():
        raise ValueError("Non-finite Tet4 seed corner Jacobian")
    worst = int(np.argmin(quality))
    tag = int(tags[worst])
    _, nodes, _, _ = mesh.getElement(tag)
    center = np.mean([mesh.getNode(n)[0] for n in nodes], axis=0)
    return {
        "count": len(tags),
        "min_abs_sicn": float(quality[worst]),
        "below_sicn_floor": int(np.count_nonzero(quality < MIN_TET_SICN)),
        "min_corner_sj": float(minimum_corner.min()),
        "below_sj_floor": int(np.count_nonzero(minimum_corner < .025)),
        "worst_element_tag": tag,
        "worst_centroid_mm": center.tolist(),
    }


def _node_index(tags):
    """Index sorted unique Gmsh tags, with bounded memory even on sparse meshes."""
    if len(tags) and np.any(tags[1:] <= tags[:-1]):
        raise ValueError("Expected unique mesh node tags")
    compact = len(tags) and int(tags[-1]) - int(tags[0]) < 2 * len(tags)
    table = None
    if compact:
        span = int(tags[-1]) - int(tags[0]) + 1
        if span != len(tags):
            table = np.full(span, -1, dtype=np.intp)
            table[tags - tags[0]] = np.arange(len(tags))

    def positions(nodes, label):
        # Keep the binary search for the many tiny point/curve blocks.
        if compact and len(nodes) >= 128 and nodes.dtype == tags.dtype:
            if nodes.min() < tags[0] or nodes.max() > tags[-1]:
                raise ValueError(f"{label} references missing nodes")
            offsets = (nodes - tags[0]).astype(np.intp, copy=False)
            if table is None:
                return offsets
            rows = table[offsets]
            if rows.min() < 0:
                raise ValueError(f"{label} references missing nodes")
        else:
            rows = np.searchsorted(tags, nodes)
            if np.any(rows == len(tags)) or not np.array_equal(tags[rows], nodes):
                raise ValueError(f"{label} references missing nodes")
        return rows

    return positions


def _indexed_mesh(model):
    mesh = model.mesh
    tags, xyz, _ = mesh.getNodes()
    order = np.argsort(tags)
    tags = tags[order]
    positions = _node_index(tags)
    entities = {}
    types = {0: 15, 1: 1, 2: 2, 3: 4}
    widths = {0: 1, 1: 2, 2: 3, 3: 4}
    for dim, tag in model.getEntities():
        families, _, blocks = mesh.getElements(dim, tag)
        if not len(families) and dim <= 1:  # e.g. degenerate OCC pole curves
            continue
        if list(families) != [types[dim]]:
            raise ValueError(f"Expected linear simplex elements on CAD entity {(dim, tag)}")
        con = positions(blocks[0], "Seed")
        entities[dim, tag] = con.reshape(-1, widths[dim])
    return xyz.reshape(-1, 3)[order], entities


def _check_connected_seed(tets):
    """Require a single face-connected Tet4 domain, including via CAD seam faces."""
    from ..reconstruction.tet_topology_repair import _face_order, _require_single_component
    sides = np.array(FAMILIES[4][1])
    faces = np.sort(tets[:, sides], axis=-1).reshape(-1, 3)
    owners = _face_order(faces)
    ordered = faces[owners]
    same = np.all(ordered[1:] == ordered[:-1], axis=1)
    if np.any(same[1:] & same[:-1]):
        raise ValueError("Non-manifold source tetrahedral face")
    left, right = owners[:-1][same] // 4, owners[1:][same] // 4
    _require_single_component(len(tets), left, right)


def _child_corner_scores(points, cells, rank):
    """Minimum child corner score per parent, without creating child arrays."""
    sorted_nodes = np.take_along_axis(cells, np.argsort(rank[cells], axis=1), axis=1)
    xyz = points[sorted_nodes]
    lengths = np.stack(
        [np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1) for a, b in _PARENT_EDGES], axis=1
    )
    denominator = np.maximum.reduce(
        [lengths[:, a] * lengths[:, b] * lengths[:, c] for a, b, c in _CHILD_CORNER_TRIPLES]
    )
    determinant = np.abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1]))
    if np.any(denominator == 0):
        raise ValueError("Degenerate source tetrahedron")
    scores = determinant / denominator
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite child corner quality")
    return scores


def _repair_vertex_order(points, tets, risky, order, scores, floor, *, deadline, cancel):
    """Try at most 16 deficient parents, with 24 rank permutations per parent.

    Publish only a fully passing order.
    Swapping existing ranks leaves every coordinate and coarse simplex intact.
    All cells still use a single global order, so shared-face subdivisions agree.
    Non-risky cells satisfy the order-independent bound in ``_vertex_order``;
    every risky cell incident to a changed node is rechecked before a swap.
    The complete parent inventory is checked again before returning a result.
    """
    rank = np.argsort(order)
    scores = scores.copy()
    bad = np.flatnonzero(scores < floor)
    bad = bad[np.argsort(scores[bad], kind="stable")]
    for target in bad[:16]:
        check_cancelled(cancel)
        if time.monotonic() >= deadline:
            return None
        if scores[target] >= floor:
            continue
        nodes = risky[target]
        positions = rank[nodes].copy()
        affected = np.flatnonzero(np.any(np.isin(risky, nodes), axis=1))
        # Do not let one unusually large vertex star consume an unbounded trial.
        if len(affected) > 4096:
            continue
        best = None
        try:
            for candidate in permutations(sorted(map(int, positions))):
                check_cancelled(cancel)
                if time.monotonic() >= deadline:
                    return None
                rank[nodes] = candidate
                local = _child_corner_scores(points, risky[affected], rank)
                minimum = float(local.min())
                if minimum >= floor and (best is None or minimum > best[0]):
                    best = minimum, candidate, local
        finally:
            rank[nodes] = positions
        if best is not None:
            rank[nodes] = best[1]
            scores[affected] = best[2]
    if np.any(scores < floor):
        return None
    for start in range(0, len(tets), 20000):
        check_cancelled(cancel)
        if time.monotonic() >= deadline:
            return None
        if np.any(_child_corner_scores(points, tets[start:start + 20000], rank) < floor):
            return None
    check_cancelled(cancel)
    if time.monotonic() >= deadline:
        return None
    return np.argsort(rank)


def _vertex_order(points, tets, floor, *, cancel=None, repair_seconds=5.0):
    """Choose a conforming global order, with a bounded local-rank fallback.

    Every child edge is parallel to a parent edge and every child corner uses
    three distinct such edges. Their unnormalized determinant is the parent
    determinant divided by 27. The three longest parent edges thus give a
    lower bound on every child corner score, for every ordering.

    The existing source/x/y/z choices retain priority. Only when all four fail
    do we permute the four ranks of deficient parents. An incomplete or timed
    out fallback returns the original best axis order, never a partial result.
    Stream writers and readers use repair_seconds=None for the same bounded
    number of local trials regardless of scheduling. Worker deadlines and
    cancellation remain active. Saved child checks are the final gate.
    """
    cancel = current_cancellation(cancel)
    check_cancelled(cancel)
    if repair_seconds is not None and (not np.isfinite(repair_seconds) or repair_seconds < 0):
        raise ValueError("The order-repair time budget must be finite and nonnegative")
    risky = []
    for start in range(0, len(tets), 20000):
        check_cancelled(cancel)
        chunk = tets[start : start + 20000]
        xyz = points[chunk]
        lengths = np.stack(
            [np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1) for a, b in _PARENT_EDGES], axis=1
        )
        longest = np.partition(lengths, 3, axis=1)[:, 3:]
        determinant = np.abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1]))
        risky.append(chunk[determinant <= (floor + 1e-10) * longest.prod(axis=1)])
    risky = np.concatenate(risky)
    ids = np.arange(len(points))
    if not len(risky):
        return "source", ids
    best = None
    for axis, name in enumerate(("source", "x", "y", "z")):
        if axis == 0:
            order = ids
        else:
            k = axis - 1
            order = np.lexsort((ids, points[:, (k + 2) % 3], points[:, (k + 1) % 3], points[:, k]))
        rank = np.argsort(order)
        values = np.empty(len(risky))
        for start in range(0, len(risky), 20000):
            check_cancelled(cancel)
            chunk = risky[start : start + 20000]
            values[start:start + len(chunk)] = _child_corner_scores(points, chunk, rank)
        worst = float(values.min())
        if worst >= floor:
            check_cancelled(cancel)
            return name, order
        if best is None or worst > best[0]:
            best = worst, name, order, values
    if repair_seconds is None or repair_seconds > 0:
        repaired = _repair_vertex_order(
            points, tets, risky, best[2], best[3], floor,
            deadline=np.inf if repair_seconds is None else time.monotonic() + repair_seconds, cancel=cancel,
        )
        if repaired is not None:
            return best[1] + "+local-ranks", repaired
    check_cancelled(cancel)
    return best[1], best[2]


def _oriented_digest(rows):
    rows = np.asarray(rows)
    width = rows.shape[1]
    axis = (rows.argmin(axis=1)[:, None] + np.arange(width)) % width
    cycle = np.take_along_axis(rows, axis, axis=1)
    order = np.lexsort(cycle.T[::-1])
    return sha256(np.ascontiguousarray(cycle[order], dtype="<u8").tobytes()).hexdigest()


def refine_tetrahedral_model(model):
    """Replace the active single-solid Tet4 mesh, retaining CAD entity tags and winding."""
    solids = model.getEntities(3)
    if len(solids) != 1:
        raise ValueError("Select one closed CAD solid")
    solid = solids[0]
    xyz, source = _indexed_mesh(model)
    _check_connected_seed(source[solid])
    name, order = _vertex_order(xyz, source[solid], 0.025)
    rank = np.argsort(order)
    source = {entity: rank[cells] for entity, cells in source.items()}
    result = PyramidFreeSubdivision.from_tetrahedra(xyz[order], source[solid])
    blocks = {}
    for (dim, tag), cells in source.items():
        if dim == 0:
            blocks[(15, tag)] = result.source_vertices(cells).reshape(-1, 1)
        elif dim == 1:
            blocks[(1, tag)] = result.refine_lines(cells)
        elif dim == 2:
            blocks[(2, tag)], blocks[(3, tag)] = result.refine_triangles(cells)
    blocks[(4, solid[1])] = result.tet4
    blocks[(5, solid[1])] = result.hex8
    blocks[(6, solid[1])] = result.wedge6
    mesh = model.mesh
    mesh.clear()
    mesh.addNodes(*solid, np.arange(1, len(result.points) + 1), result.points.ravel())
    for (family, tag), cells in blocks.items():
        mesh.addElementsByType(tag, family, [], (cells + 1).ravel())
    mesh.reclassifyNodes()
    skin = {
        tag: {typ: _oriented_digest(blocks[typ, tag] + 1) for typ in (2, 3)}
        for dim, tag in source
        if dim == 2
    }
    curves = {tag: _line_digest(blocks[1, tag] + 1) for dim, tag in source if dim == 1}
    return {"seed_tets": len(source[solid]), "vertex_order": name, "oriented_curves": curves}, skin


def _line_digest(rows):
    order = np.lexsort(rows.T[::-1])
    return sha256(np.ascontiguousarray(rows[order], dtype="<u8").tobytes()).hexdigest()


def _face_key(rows):
    # Rotate to the smallest ID; compare its neighbors to retain cyclic winding on quads.
    axis = np.arange(rows.shape[1])
    cycle = np.take_along_axis(rows, (rows.argmin(axis=1)[:, None] + axis) % len(axis), axis=1)
    forward = cycle[:, 1] < cycle[:, -1]
    cycle[~forward, 1:] = cycle[~forward, :0:-1]
    return cycle, forward


def face_incidence(cells, skin):
    """Require outward skin and oppositely wound internal volume facets.

    Preserving a supplied CAD facet's winding does not prove it was outward.
    Each skin facet must agree with its positive volume owner's outward cycle;
    two volume owners of an internal facet must have opposite cycles.
    """
    if sum(map(len, cells.values())) >= 10000:
        from ..reconstruction.native.facet_pairs import pair_facets
        native = pair_facets(cells, skin, FAMILIES)
        if native is not None:
            return native
    return _numpy_face_incidence(cells, skin)


def _numpy_face_incidence(cells, skin):
    stats = {}
    for width, skin_type in ((3, 2), (4, 3)):
        counts = sum(
            len(block) * sum(len(f) == width for f in FAMILIES[typ][1]) for typ, block in cells.items()
        )
        total = counts + len(skin[skin_type])
        if total % 2:
            raise ValueError(f"Unpaired {width}-node facet")
        # Local zero-based node indices fit into int32 for ordinary single-solid meshes.
        dtype = np.result_type(*(a.dtype for a in [*cells.values(), skin[skin_type]]))
        faces = np.empty((total, width), dtype=dtype)
        owner = np.empty(total, dtype=np.int8)
        cursor = 0
        for typ, block in cells.items():
            for side in FAMILIES[typ][1]:
                if len(side) != width:
                    continue
                end = cursor + len(block)
                faces[cursor:end], forward = _face_key(block[:, side])
                owner[cursor:end] = np.where(forward, typ, -typ)
                cursor = end
        faces[cursor:], forward = _face_key(skin[skin_type])
        # +/-1 identifies a skin facet and retains its cyclic orientation.
        # Volume families use +/-4, +/-5 and +/-6.
        owner[cursor:] = np.where(forward, 1, -1)
        order = np.lexsort(tuple(faces[:, j] for j in reversed(range(width))))
        left, right = order[::2], order[1::2]
        for start in range(0, len(left), 50000):
            l, r = left[start : start + 50000], right[start : start + 50000]
            if not np.array_equal(faces[l], faces[r]):
                raise ValueError(f"Nonconforming or missing {width}-node facet")
            # Adjacent pairs with the same key imply more than two owners.
            end = min(start + 50000, len(left) - 1)
            if np.any(np.all(faces[left[start:end]] == faces[left[start + 1 : end + 1]], axis=1)):
                raise ValueError("Non-manifold or duplicate facet")
        first, second = owner[left], owner[right]
        first_skin, second_skin = np.abs(first) == 1, np.abs(second) == 1
        if np.any(first_skin & second_skin):
            raise ValueError("Duplicate CAD surface facet without a volume owner")
        exterior = first_skin | second_skin
        product = first * second
        if np.any(product[~exterior] > 0):
            raise ValueError("Inconsistent internal face orientation")
        if np.any(product[exterior] < 0):
            raise ValueError("CAD surface facet is not outward relative to its volume owner")
        stats[f"exterior_{width}"] = len(skin[skin_type])
        stats[f"interior_{width}"] = int(len(left) - len(skin[skin_type]))
        for x, y in ((5, 6), (6, 4)):
            if (x == 5 and width == 4) or (y == 4 and width == 3):
                stats[f"{FAMILIES[x][0]}_{FAMILIES[y][0]}"] = int(np.sum(first * second == -x * y))
    return stats


def audit_reopened_model(model, *, cad_volume, source_face_counts, expected_skin, expected_curves=None):
    """Measure the actual serialized inventory, facet ownership, Jacobians and CAD volume."""
    if set(model.mesh.getElementTypes(3)) != {4, 5, 6}:
        raise ValueError("Expected exactly Hex8, Wedge6 and Tet4")
    if set(model.mesh.getElementTypes(2)) != {2, 3}:
        raise ValueError("Expected exactly Tri3 and Quad4 on CAD surfaces")
    tags, xyz, _ = model.mesh.getNodes()
    order = np.argsort(tags)
    tags, xyz = tags[order], xyz.reshape(-1, 3)[order]
    positions = _node_index(tags)
    cells, skin, quality = {}, {}, {}
    for typ, width in ((2, 3), (3, 4), (4, 4), (5, 8), (6, 6)):
        ids, nodes = model.mesh.getElementsByType(typ)
        indices = positions(nodes, "Output")
        block = indices.reshape(-1, width)
        if len(tags) <= np.iinfo(np.int32).max:
            block = block.astype(np.int32)
        if typ <= 3:
            skin[typ] = block
            continue
        cells[typ] = block
        mins = []
        for start in range(0, len(block), 20000):
            mins.append(_corner_jacobians(xyz[block[start : start + 20000]], FAMILIES[typ][1]).min())
        metrics = {}
        for name in ("minSJ", "minSICN", "minDetJac", "volume"):
            values = model.mesh.getElementQualities(ids, name)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite element quality")
            metrics[name] = float(values.sum() if name == "volume" else values.min())
        quality[FAMILIES[typ][0]] = dict(count=len(ids), corner_sj=float(np.min(mins)), **metrics)
    if {int(tag) for _, tag in model.getEntities(2)} != set(source_face_counts):
        raise ValueError("CAD face IDs changed on reopening")
    for tag, n in source_face_counts.items():
        for typ in (2, 3):
            ids, nodes = model.mesh.getElementsByType(typ, tag)
            contents = nodes.reshape(-1, 3 if typ == 2 else 4)
            if len(ids) != 3 * n or _oriented_digest(contents) != expected_skin[tag][typ]:
                raise ValueError(f"Changed oriented subdivision on CAD face {tag}")
    curves = {}
    for _, tag in model.getEntities(1):
        types, _, data = model.mesh.getElements(1, tag)
        if len(types):
            if list(types) != [1]:
                raise ValueError("Expected linear CAD curve elements")
            curves[tag] = _line_digest(data[0].reshape(-1, 2))
    if expected_curves is not None and curves != expected_curves:
        raise ValueError("Changed oriented subdivision on CAD curves")
    topology = face_incidence(cells, skin)
    volume = sum(q["volume"] for q in quality.values())
    if not np.isfinite(cad_volume) or cad_volume <= 0 or not np.isfinite(volume) or volume <= 0:
        raise ValueError("Expected positive CAD and mesh volume")
    relative_error = abs(volume / cad_volume - 1)
    problems = []
    for name, q in quality.items():
        if q["corner_sj"] < 0.025 or q["minSJ"] <= 0 or q["minDetJac"] <= 0 or q["minSICN"] <= 0:
            problems.append(f"{name} quality")
        if name == "tet4" and q["minSICN"] < MIN_TET_SICN:
            problems.append("Tet4 SICN")
    if relative_error > 0.03:
        problems.append("CAD volume")
    return {
        "accepted": not problems,
        "failed": problems,
        "quality": quality,
        "topology": topology,
        "cad_faces": len(source_face_counts),
        "meshed_cad_curves": len(curves),
        "cad_volume": cad_volume,
        "relative_volume_error": relative_error,
        "hex_volume_fraction": quality["hex8"]["volume"] / volume,
    }
