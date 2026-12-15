"""Neutral incidence, geometry and signed quality checks on serialized simplices."""
from collections import Counter
from itertools import combinations
from math import ceil

import numpy as np

from ..adapters.calculix_blocks import ccx_element_block, ccx_node_block
from ..adapters.msh_worker import read_msh
from ..reconstruction.linear_quality import element_quality
from ..reconstruction.tet_topology_repair import _FACES, _skin_incidence


def read_candidate(path, generated):
    mesh = read_msh(path)
    ids = mesh["nodes"]["ids"]
    if (mesh["format_version"] != "4.1" or set(map(str, ids)) != set(generated["nodes"])
            or mesh["node_entities"] != generated["node_entities"]):
        raise ValueError("Unexpected MSH version or node inventory")
    points = np.array(mesh["nodes"]["coordinates"])
    original = np.array([generated["nodes"][str(i)] for i in ids])
    if np.max(np.linalg.norm(points - original, axis=1)) / generated["support"]["diameter"] > 1e-10:
        raise ValueError("MSH coordinates changed in serialization")
    blocks = {(b["dimension"], b["entity_tag"]): b for b in mesh["blocks"]}
    if len(blocks) != len(mesh["blocks"]) or any(
            b["element_type"] != (15, 1, 2, 4)[d] for (d, _), b in blocks.items()):
        raise ValueError("Unexpected element block")
    saved = [{key: b[key] for key in ("dimension", "entity_tag", "ids", "connectivity")}
             for (d, _), b in blocks.items() if d >= 2]
    if saved != generated["blocks"]:
        raise ValueError("MSH labels or ordered connectivity changed")
    return mesh


def write_include(path, mesh):
    nodes = mesh["nodes"]
    text, _ = ccx_node_block(nodes["ids"], nodes["coordinates"])
    rows = [(i, *row) for b in mesh["blocks"] if b["dimension"] == 3
            for i, row in zip(b["ids"], b["connectivity"])]
    cells = np.array(rows)
    elements = ccx_element_block(cells[:, 0], cells[:, 1:])
    header = "*ELEMENT,TYPE=C3D4"
    path.write_bytes(("*NODE\n" + text + header + "\n" + elements).encode("ascii"))
    lines = path.read_text(encoding="ascii").splitlines()
    n = len(nodes["ids"])
    if lines[0] != "*NODE" or lines[n+1] != header:
        raise ValueError("Invalid CalculiX include headers")
    parsed = [line.split(",") for line in lines[1:n+1]]
    if ([int(row[0]) for row in parsed] != nodes["ids"]
            or [tuple(map(int, line.split(","))) for line in lines[n+2:]] != rows):
        raise ValueError("CalculiX identifiers or connectivity changed")
    xyz = np.array([row[1:] for row in parsed], float)
    return {**mesh, "nodes": {**nodes, "coordinates": xyz}}


def _distribution(values, ids):
    indices = [ceil(len(values)*p)-1 for p in (.01, .05, .50)]
    return {"minimum": float(values.min()), "worst_id": int(ids[values.argmin()]),
            "quantiles": np.sort(values)[indices].tolist()}


def _trace(face, triangles, lines, trims, loop_count):
    directed = Counter((a, b) for i, j, k in triangles for a, b in ((i, j), (j, k), (k, i)))
    boundary = {tuple(sorted((i, j))) for i, j in directed if (j, i) not in directed}
    expected = {tuple(sorted(edge)) for tag in trims for edge in lines[abs(tag)]}
    if max(directed.values()) != 1 or boundary != expected:
        raise ValueError(f"Face {face} has inconsistent oriented edges or trim coverage")
    edges = (len(directed) + len(boundary)) // 2
    chi = len(np.unique(triangles)) - edges + len(triangles)
    if chi != 2 - loop_count:
        raise ValueError(f"Face {face} does not preserve CAD loop topology")
    return chi


def _region_euler(cells, face_count, faces, support):
    # For a compact orientable 3-manifold chi(boundary) = 2 chi(region).
    # Compute the two sides independently from CAD loops and mesh incidence.
    curves = {abs(e) for f in faces for e in support["trims"][str(f)]}
    vertices = {abs(v) for e in curves for v in support["edges"][str(e)]}
    boundary = len(vertices) - len(curves) + sum(2-support["loop_counts"][str(f)] for f in faces)
    edges = np.sort(cells[:, list(combinations(range(4), 2))].reshape(-1, 2), axis=1)
    chi = len(np.unique(cells)) - len(np.unique(edges, axis=0)) + face_count - len(cells)
    if 2*chi != boundary:
        raise ValueError("Region Euler characteristic differs from CAD boundary")
    return chi


def verify(mesh, support, options):
    """Check every labelled patch and region, including restored CAD measures."""
    length = support["diameter"]
    h = length * options["sizing"]["h_max_rel"]
    ids = mesh["nodes"]["ids"]
    xyz = np.asarray(mesh["nodes"]["coordinates"])
    index = {i: j for j, i in enumerate(ids)}
    blocks = {(b["dimension"], b["entity_tag"]): b for b in mesh["blocks"]}
    rows = {(d, t): np.array([[index[i] for i in row] for row in b["connectivity"]])
            for (d, t), b in blocks.items()}
    lines = {t: c for (d, t), c in rows.items() if d == 1}
    max_residual = 0.
    for tag, ends in support["edges"].items():
        a, b = (np.asarray(support["vertices"][str(abs(i))]) for i in ends)
        line = lines[int(tag)]
        if (not np.array_equal(line[:-1, 1], line[1:, 0])
                or {line[0, 0], line[-1, 1]} != {rows[0, abs(i)][0, 0] for i in ends}):
            raise ValueError(f"Broken trim chain {tag}")
        chain = xyz[np.r_[line[:, 0], line[-1, 1]]]
        delta = b-a
        u = (chain-a) @ delta / (delta @ delta)
        if not (np.all(np.diff(u) > 0) or np.all(np.diff(u) < 0)):
            raise ValueError(f"Nonmonotone trim {tag}")
        residual = np.linalg.norm(chain-a-np.clip(u, 0, 1)[:, None]*delta, axis=1)
        max_residual = max(max_residual, float(residual.max())/h)
    for tag, point in support["vertices"].items():
        max_residual = max(max_residual, float(np.linalg.norm(xyz[rows[0, int(tag)][0, 0]]-point))/h)

    quality, counts, interface_signs = {}, {}, {}
    euler = {"surfaces": {}, "regions": {}}
    missed_targets = []
    for (dim, tag), block in blocks.items():
        if dim < 2:
            continue
        cells = rows[dim, tag]
        key = str(tag)
        family = "tri3" if dim == 2 else "tet4"
        counts[family] = counts.get(family, 0) + len(cells)
        points = xyz[cells]
        normal = None
        if dim == 2:
            normal = support["normals"][key]
            euler["surfaces"][key] = _trace(tag, cells, lines, support["trims"][key],
                                             support["loop_counts"][key])
            residual = np.abs((points-support["centers"][key]) @ normal).max()
            max_residual = max(max_residual, float(residual)/h)
            measure = support["areas"][key]
        else:
            faces = [abs(i) for i in support["regions"][key]]
            skin = np.concatenate([rows[2, f] for f in faces])
            keys, _, signs = _skin_incidence(cells[:, _FACES].reshape(-1, 3), skin, len(cells))
            euler["regions"][key] = _region_euler(cells, len(keys), faces, support)
            offset = 0
            for f in faces:
                n = len(rows[2, f])
                use = signs[offset:offset+n]
                if f in interface_signs and not np.array_equal(interface_signs[f][0], -use):
                    raise ValueError(f"Inconsistent interface orientation on face {f}")
                interface_signs.setdefault(f, []).append(use)
                if len(interface_signs[f]) > 2:
                    raise ValueError(f"Ambiguous region ownership on face {f}")
                offset += n
            measure = support["volumes"][key]
        q = element_quality(family, (points-points[:, :1])/h, normal=normal)
        failed = (q.determinant_lower <= 0) | (q.sj < .025) | (q.sicn < .025)
        if failed.any():
            i = int(np.flatnonzero(failed)[0])
            raise ValueError(f"Invalid {family} {block['ids'][i]} on entity {tag}, "
                             f"SJ={q.sj[i]}, SICN={q.sicn[i]}, determinant={q.determinant_lower[i]}")
        ratio = q.determinant_lower.sum() / (2 if dim == 2 else 6) / (measure / h**dim)
        if not np.isfinite(ratio) or abs(ratio-1) > .005:
            raise ValueError(f"CAD measure mismatch on entity {(dim, tag)}")
        quality.setdefault(family, {})[key] = {
            "count": len(cells), "relative_measure_error": float(abs(ratio-1)),
            "sj": _distribution(q.sj, block["ids"]), "sicn": _distribution(q.sicn, block["ids"]),
            "det_over_h_dim": _distribution(q.determinant_lower, block["ids"]),
            "distortion": _distribution(np.ones(len(cells)), block["ids"])}
        for metric in ("sj", "sicn"):
            observed = quality[family][key][metric]["quantiles"]
            for rank, target, value in zip((.01, .05, .50), (.10, .20, .45), observed):
                if value < target:
                    missed_targets.append({"family": family, "entity": tag, "metric": metric,
                                           "rank": rank, "target": target, "observed": value})
    if not np.isfinite(max_residual) or max_residual > min(1e-7, options["sizing"]["deviation_over_h"]):
        raise ValueError(f"CAD carrier residual/h exceeds budget ({max_residual})")
    topology = {"surfaces": len(support["areas"]), "regions": len(support["regions"]), "euler": euler,
                "interfaces": sum(len(uses) == 2 for uses in interface_signs.values()),
                "region_faces": {k: sorted(map(abs, v)) for k, v in support["regions"].items()}}
    return {"nodes": len(ids), "counts": counts, "topology": topology, "quality": quality,
            "missed_benchmark_targets": missed_targets,
            "max_carrier_residual_over_h": max_residual, "h": h}
