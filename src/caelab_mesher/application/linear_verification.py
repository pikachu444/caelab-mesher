"""Neutral incidence, geometry and signed quality checks on serialized simplices."""
from collections import Counter
from itertools import combinations
from math import asin, ceil, radians, tau

import numpy as np

from ..adapters.calculix_blocks import CCX_ORDER, ccx_element_block, ccx_node_block
from ..adapters.msh_writer import read_msh_package
from ..errors import MesherError
from ..reconstruction import high_order_quality as quadratic
from ..reconstruction.linear_quality import CornerLimit, corner_attainment, element_quality
from ..reconstruction.mesh_controls import MeshControls
from ..reconstruction.quality_criteria import QualityCriteria, metrics_from_quality, summarize_criteria
from ..reconstruction.tet_topology_repair import _FACES, _parity, _skin_incidence


def read_candidate(path, generated, order=1):
    mesh = read_msh_package(path)
    ids = mesh["nodes"]["ids"]
    if (mesh["format_version"] != "4.1" or set(map(str, ids)) != set(generated["nodes"])
            or mesh["node_entities"] != generated["node_entities"]):
        raise ValueError("Unexpected MSH version or node inventory")
    points = np.array(mesh["nodes"]["coordinates"])
    original = np.array([generated["nodes"][str(i)] for i in ids])
    if np.max(np.linalg.norm(points - original, axis=1)) / generated["support"]["diameter"] > 1e-10:
        raise ValueError("MSH coordinates changed in serialization")
    blocks = {(b["dimension"], b["entity_tag"]): b for b in mesh["blocks"]}
    kinds = (15, 8, 9, 11) if order == 2 else (15, 1, 2, 4)
    if len(blocks) != len(mesh["blocks"]) or any(
            b["element_type"] != kinds[d] for (d, _), b in blocks.items()):
        raise ValueError("Unexpected element block")
    saved = [{key: b[key] for key in ("dimension", "entity_tag", "ids", "connectivity")}
             for (d, _), b in blocks.items() if d >= 1]
    if saved != generated["blocks"]:
        raise ValueError("MSH labels or ordered connectivity changed")
    mesh["witnesses"] = generated["witnesses"]
    mesh["elevation"] = generated.get("elevation")
    return mesh


def write_include(path, mesh):
    nodes = mesh["nodes"]
    text, _ = ccx_node_block(nodes["ids"], nodes["coordinates"])
    rows = [(i, *row) for b in mesh["blocks"] if b["dimension"] == 3
            for i, row in zip(b["ids"], b["connectivity"])]
    cells = np.array(rows)
    kind = 11 if cells.shape[1] == 11 else 4
    elements = ccx_element_block(cells[:, 0], cells[:, 1:], gmsh_type=kind)
    header = "*ELEMENT, TYPE=C3D10" if kind == 11 else "*ELEMENT,TYPE=C3D4"
    path.write_bytes(("*NODE\n" + text + header + "\n" + elements).encode("ascii"))
    lines = path.read_text(encoding="ascii").splitlines()
    n = len(nodes["ids"])
    if lines[0] != "*NODE" or lines[n+1] != header:
        raise ValueError("Invalid CalculiX include headers")
    parsed = [line.split(",") for line in lines[1:n+1]]
    saved = np.array([list(map(int, line.split(","))) for line in lines[n+2:]])
    if ([int(row[0]) for row in parsed] != nodes["ids"] or saved.shape != cells.shape
            or not np.array_equal(saved[:, 0], cells[:, 0])
            or not np.array_equal(saved[:, 1:][:, np.argsort(CCX_ORDER[kind])], cells[:, 1:])):
        raise ValueError("CalculiX identifiers or connectivity changed")
    xyz = np.array([row[1:] for row in parsed], float)
    return {**mesh, "nodes": {**nodes, "coordinates": xyz}}


def _shared_edges(mesh, index, xyz, local_h, budget):
    """Check a bijection, including curve traces, surface seams and region interfaces."""
    edges, corners = {}, set()
    for block in sorted(mesh["blocks"], key=lambda b: b["dimension"]):
        d, tag = block["dimension"], block["entity_tag"]
        if not d:
            continue
        pattern = quadratic.EDGES[("line3", "tri6", "tet10")[d-1]]
        for row in block["connectivity"]:
            corners.update(row[:d+1])
            for (i, j), mid in zip(pattern, row[d+1:], strict=True):
                edge = tuple(sorted((row[i], row[j])))
                if edge not in edges:
                    if mesh["node_entities"][str(mid)] != [d, tag]:
                        raise ValueError("Incorrect quadratic carrier")
                    edges[edge] = mid
                if edges[edge] != mid:
                    raise ValueError("Nonconformal quadratic edge")
    evidence = mesh["elevation"]
    mids = set(edges.values())
    if (len(mids) != len(edges) or corners & mids or corners | mids != set(index)
            or evidence["edges"] != len(edges)):
        raise ValueError("Invalid quadratic node inventory")
    max_gap = max_residual = max_carrier = 0.
    for (a, b), mid in edges.items():
        d, tag = mesh["node_entities"][str(mid)]
        chord = xyz[index[a]] + .5*(xyz[index[b]]-xyz[index[a]])
        target = chord if d == 3 else np.asarray(evidence["targets"][str(mid)])
        alpha = evidence["factors"].get(str(mid), 1.)
        if not 0 <= alpha <= 1:
            raise ValueError("Invalid quadratic displacement factor")
        actual = xyz[index[mid]]
        scale = local_h(d, tag)
        residual = np.linalg.norm(actual-(chord+alpha*(target-chord)))/scale
        gap = np.linalg.norm(actual-target)/scale
        carrier = target if alpha == 1 else evidence["damped_projections"][str(mid)]
        distance = np.linalg.norm(actual-carrier)/scale
        if not np.isfinite(residual+gap+distance) or residual > 1e-7 or distance > min(1e-7, budget):
            raise ValueError(f"Quadratic midpoint {mid} exceeds projection budget")
        max_carrier = max(max_carrier, float(distance))
        max_residual = max(max_residual, float(residual))
        max_gap = max(max_gap, float(gap))
    return {"rule": quadratic.RULE, "shared_edges": len(edges), "backtracking_steps": evidence["steps"],
            "redistributed_nodes": evidence["redistributed"],
            "damped_nodes": evidence["factors"], "max_target_gap_over_h": max_gap,
            "max_midpoint_roundoff_over_h": max_residual, "max_carrier_residual_over_h": max_carrier,
            "certified_cells": 0,
            "subdivisions": 0, "exact_field_cells": 0}


def _distribution(values, ids):
    indices = [ceil(len(values)*p)-1 for p in (.01, .05, .50)]
    return {"minimum": float(values.min()), "worst_id": int(ids[values.argmin()]),
            "quantiles": np.sort(values)[indices].tolist()}


def _trace(face, triangles, lines, support):
    key = str(face)
    trims = support["trims"][key]
    uses = Counter(map(abs, trims))
    collapsed = set(support["collapsed"])
    seams = {t for t, n in uses.items() if n == 2 and t in trims and -t in trims}
    if any(n != 1 and t not in seams for t, n in uses.items()):
        raise ValueError(f"Ambiguous trim uses on face {face}")
    directed = Counter((a, b) for i, j, k in triangles for a, b in ((i, j), (j, k), (k, i)))
    boundary = {tuple(sorted((i, j))) for i, j in directed if (j, i) not in directed}
    expected = {tuple(sorted(edge)) for tag in uses.keys()-seams-collapsed for edge in lines[tag]}
    for tag in seams:
        if any((i, j) not in directed or (j, i) not in directed for i, j in lines[tag]):
            raise ValueError(f"Unpaired seam {tag} on face {face}")
    if max(directed.values()) != 1 or boundary != expected:
        raise ValueError(f"Face {face} has inconsistent oriented edges or trim coverage")
    edges = (len(directed) + len(boundary)) // 2
    chi = len(np.unique(triangles)) - edges + len(triangles)
    # Start with the cut UV domain, then identify duplicated endpoints and
    # paired seam edges and contract the zero-length edges at physical poles.
    vertices = {abs(v) for t in uses for v in support["edges"][str(t)]}
    expected_chi = (2 - support["loop_counts"][key] + len(vertices) - len(trims)
                    + len(seams) + len(collapsed.intersection(uses)))
    if chi != expected_chi:
        raise ValueError(f"Face {face} does not preserve CAD loop topology")
    return chi


def _region_euler(cells, face_count, faces, support):
    # For a compact orientable 3-manifold chi(boundary) = 2 chi(region).
    # Compute the two sides independently from CAD loops and mesh incidence.
    curves = {abs(e) for f in faces for e in support["trims"][str(f)]}
    vertices = {abs(v) for e in curves for v in support["edges"][str(e)]}
    boundary = len(vertices) - len(curves.difference(support["collapsed"]))
    boundary += sum(2-support["loop_counts"][str(f)] for f in faces)
    edges = np.sort(cells[:, list(combinations(range(4), 2))].reshape(-1, 2), axis=1)
    chi = len(np.unique(cells)) - len(np.unique(edges, axis=0)) + face_count - len(cells)
    if 2*chi != boundary:
        raise ValueError("Region Euler characteristic differs from CAD boundary")
    return chi


def _limits(support, rows, dim, tag, cells, xyz, h, outward):
    """Bind CAD proofs to actual trace incidences before evaluating scores."""
    proofs = {}
    faces = {tag} if dim == 2 else set(map(abs, support["regions"][str(tag)]))

    def bind(origin, neighbors, angle, carrier, sector, method):
        # Bound the largest opening change due to the allowed endpoint
        # residual, independently of the observed corner quality.
        shortest = min(np.linalg.norm(xyz[i]-xyz[origin]) for i in neighbors)
        if shortest <= 2e-7*h:
            return
        upper = angle + 2*asin(2e-7*h/shortest)
        if upper >= asin(.025):
            return
        limit = CornerLimit(carrier, sector, upper)
        for i, j in np.argwhere(cells == origin):
            if neighbors.issubset(cells[i]):
                if (i, j) not in proofs or upper < proofs[i, j][0].angle:
                    proofs[i, j] = (limit, method, angle)

    for proof in support["sectors"]:
        if proof["face"] not in faces:
            continue
        origin = rows[0, proof["vertex"]][0, 0]
        neighbors = set()
        for edge in proof["edges"]:
            line = rows[1, edge]
            neighbors.add(line[0, 1] if line[0, 0] == origin else line[-1, 0])
        if len(neighbors) == 2:
            bind(origin, neighbors, proof["angle"], f"vertex {proof['vertex']}",
                 f"face {proof['face']} edges {proof['edges']}", "forced_straight_rays")
    if dim == 3:
        for wedge in support["wedges"]:
            # The same two planes can bound a reflex sector in another
            # region. The CAD proof uses both normals pointing out of this one.
            if not set(wedge["faces"]).issubset(outward):
                continue
            for a, b in rows[1, wedge["edge"]]:
                for origin, end in ((a, b), (b, a)):
                    bind(origin, {end}, radians(wedge["degrees"]), f"edge {wedge['edge']}",
                         f"region {tag} planes {wedge['faces']}", "convex_planar_dihedral")
    return proofs


def _admit(q, proofs, ids, family, tag, records):
    # The SJ exception applies to exactly one corner. SICN remains a separate
    # cell gate and no angle can relax the determinant sign.
    passed = q.corner_sj >= .025
    for (i, j), (limit, method, angle) in proofs.items():
        decision = corner_attainment(float(q.corner_sj[i, j]), limit)
        passed[i, j] = decision["passed"]
        records.append({"element": ids[i], "corner": int(j), "metric": "sj", "family": family,
                        "carrier": limit.carrier, "sector": limit.sector, "method": method,
                        "angle_rad": angle, **decision})
    failed = (q.determinant_lower <= 0) | ~passed.all(axis=1) | (q.sicn < .025)
    if failed.any():
        i = int(np.flatnonzero(failed)[0])
        raise ValueError(f"Invalid {family} {ids[i]} on entity {tag}, "
                         f"SJ={q.sj[i]}, SICN={q.sicn[i]}, determinant={q.determinant_lower[i]}")


def _verify_controls(support, lines, options):
    if "controls" not in options:
        return
    controls = MeshControls.from_dict(options["controls"])
    applied = support["applied_controls"]
    seeds = applied["edge_divisions"]
    expected = {}
    for spec in controls.edge_divisions:
        for tag in spec.edge_tags:
            seed = seeds[str(tag)]
            if (seed["distribution"], seed["bias"]) != (spec.distribution, spec.bias):
                raise ValueError(f"Changed distribution on curve {tag}")
            expected[tag] = spec.divisions or max(1, round(seed["arc_length_rel"]/spec.h_rel))
    for loop in applied["washers"]:
        spec = controls.washers[loop["control_index"]]
        tag, radius = loop["edge_tag"], loop["radius_rel"]
        if (tag in expected or not loop["incident_faces"] or radius <= 0
                or (spec.edge_tags is not None and tag not in spec.edge_tags)
                or (spec.min_radius_rel is not None and radius < spec.min_radius_rel)
                or (spec.max_radius_rel is not None and radius > spec.max_radius_rel)):
            raise ValueError(f"Inconsistent washer evidence on curve {tag}")
        cap = support["entity_caps_rel"][f"1:{tag}"]
        turn, chord, _ = controls.curvature_limits(options["sizing"]["deviation_over_h"], (1, tag))
        count = spec.resolved_divisions(radius, cap, turn, chord)
        if loop["circumferential_divisions"] != count:
            raise ValueError(f"Inconsistent washer division count on curve {tag}")
        if tau/count > turn:
            raise ValueError(f"Washer divisions exceed turning budget on curve {tag}")
        expected[tag] = count
    if set(map(int, seeds)) != set(expected):
        raise ValueError("Inconsistent controlled edge inventory")
    for tag, count in expected.items():
        if seeds[str(tag)]["divisions"] != count or len(lines.get(tag, ())) != count:
            raise ValueError(f"Expected {count} segments on CAD curve {tag}")
    for spec in controls.entity_sizing:
        for tag in spec.entity_tags:
            cap = support["entity_caps_rel"][f"{spec.dimension}:{tag}"]
            if not (spec.h_min_rel or 0) <= cap <= spec.h_max_rel:
                raise ValueError(f"Inconsistent size cap on entity {tag}")
    if controls.protection:
        protection = applied["protection"]
        if (protection["locked_entities"] != controls.protection.to_dict()["locked_entities"]
                or not set(protection["crease_edges"]).issubset(lines)):
            raise ValueError("Missing protected CAD entities")


def _criteria_summary(evaluations, criteria):
    per_entity = {tag: summarize_criteria(values, ids, criteria)
                  for tag, (values, ids) in evaluations.items()}
    if len(per_entity) == 1:
        total = next(iter(per_entity.values()))
    else:
        blocks, ids = zip(*evaluations.values())
        combined = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
        total = summarize_criteria(combined, np.concatenate(ids), criteria)
    if criteria.strict and total["off_count"]:
        raise MesherError("verification_failed", "Strict quality criteria failed", total)
    return {**total, "per_entity": per_entity}


def verify(mesh, support, options):
    """Check every labelled patch and region, including restored CAD measures."""
    length = support["diameter"]
    h = length * options["sizing"]["h_max_rel"]
    def local_h(dim, tag):
        return length * support.get("entity_caps_rel", {}).get(f"{dim}:{tag}", options["sizing"]["h_max_rel"])

    ids = mesh["nodes"]["ids"]
    xyz = np.asarray(mesh["nodes"]["coordinates"])
    index = {i: j for j, i in enumerate(ids)}
    blocks = {(b["dimension"], b["entity_tag"]): b for b in mesh["blocks"]}
    rows = {(d, t): np.array([[index[i] for i in row] for row in b["connectivity"]])
            for (d, t), b in blocks.items()}
    curved = options.get("order", 1) == 2
    if curved:
        audit = _shared_edges(mesh, index, xyz, local_h, options["sizing"]["deviation_over_h"])
        full_rows = rows
        rows = {(d, t): c[:, :d+1] for (d, t), c in rows.items()}
    lines = {t: c for (d, t), c in rows.items() if d == 1}
    _verify_controls(support, lines, options)
    limits = support.get("applied_controls", {}).get("curvature", {})

    def check_deviation(dim, tag, sag):
        ratio = float(sag)/local_h(dim, tag)
        limit = limits.get(f"{dim}:{tag}")
        if limit and ratio > limit["chord_over_h"]:
            raise ValueError(f"Chord budget exceeded on CAD entity {(dim, tag)}")
        return ratio

    witnesses = mesh["witnesses"]
    max_residual = max_deviation = 0.
    for tag, ends in support["edges"].items():
        if int(tag) in support["collapsed"]:
            if int(tag) in lines:
                raise ValueError(f"Unexpected physical segment on collapsed trim {tag}")
            continue
        a, b = (np.asarray(support["vertices"][str(abs(i))]) for i in ends)
        line = lines[int(tag)]
        if (not np.array_equal(line[:-1, 1], line[1:, 0])
                or {line[0, 0], line[-1, 1]} != {rows[0, abs(i)][0, 0] for i in ends}):
            raise ValueError(f"Broken trim chain {tag}")
        sequence = np.r_[line[:, 0], line[-1, 1]]
        chain = xyz[sequence]
        if witnesses:
            evidence = witnesses["edges"][tag]
            if not np.array_equal(np.asarray(ids)[sequence], evidence["chain"]):
                raise ValueError(f"Curve {tag} changed trace order")
            if np.any(np.sum(np.diff(chain, axis=0)*evidence["tangents"], axis=1) <= 0):
                raise ValueError(f"Curve {tag} reverses direction")
            residual = np.linalg.norm(chain-evidence["points"], axis=1)
            mid = (chain[1:]+chain[:-1])/2
            sag = np.linalg.norm(mid-evidence["midpoints"], axis=1)
            max_deviation = max(max_deviation, check_deviation(1, tag, sag.max()))
            max_residual = max(max_residual, float(residual.max())/local_h(1, tag))
            continue
        delta = b-a
        u = (chain-a) @ delta / (delta @ delta)
        if not (np.all(np.diff(u) > 0) or np.all(np.diff(u) < 0)):
            raise ValueError(f"Nonmonotone trim {tag}")
        residual = np.linalg.norm(chain-a-np.clip(u, 0, 1)[:, None]*delta, axis=1)
        max_residual = max(max_residual, float(residual.max())/local_h(1, tag))
    for tag, point in support["vertices"].items():
        vertex = xyz[rows[0, int(tag)][0, 0]]
        max_residual = max(max_residual, float(np.linalg.norm(vertex-point))/local_h(0, tag))

    quality, counts, interface_signs = {}, {}, {}
    euler = {"surfaces": {}, "regions": {}}
    missed_targets = []
    records = []
    evaluations = {}
    for (dim, tag), block in blocks.items():
        if dim < 2:
            continue
        cells = rows[dim, tag]
        key = str(tag)
        family = "tri3" if dim == 2 else "tet4"
        points = xyz[cells]
        normal = None
        outward = set()
        if dim == 2:
            euler["surfaces"][key] = _trace(tag, cells, lines, support)
            if witnesses:
                face = witnesses["faces"][key]
                normal = np.asarray(face["normals"])
                vertices = xyz[[index[i] for i in face["ids"]]]
                residual = np.linalg.norm(vertices-face["points"], axis=1).max()
                sag = np.linalg.norm(points.mean(axis=1)-face["centers"], axis=1).max()
                max_deviation = max(max_deviation, check_deviation(2, tag, sag))
                if curved:
                    samples, areas = quadratic.tri6_gauss_geometry(xyz[full_rows[dim, tag]])
                    normals = np.asarray(face["gauss_normals"])
                    signed = (areas*normals).sum(axis=-1)
                    scale = np.linalg.norm(areas, axis=-1)*np.linalg.norm(normals, axis=-1)
                    if not np.all(signed > 64*np.finfo(float).eps*scale):
                        raise ValueError(f"Unresolved quadratic orientation on CAD face {tag}")
                    gap = np.linalg.norm(samples-face["gauss_points"], axis=-1).max()
                    if not np.isfinite(gap):
                        raise ValueError(f"Nonfinite CAD projection on face {tag}")
                    ratio = check_deviation(2, tag, gap)
                    audit["max_surface_gauss_gap_over_h"] = max(audit.get("max_surface_gauss_gap_over_h", 0.), ratio)
                    max_deviation = max(max_deviation, ratio)
            else:
                normal = support["normals"][key]
                residual = np.abs((points-support["centers"][key]) @ normal).max()
            max_residual = max(max_residual, float(residual)/local_h(2, tag))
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
                relative = use * _parity(rows[2, f])
                if not np.all(relative == relative[0]):
                    raise ValueError(f"Inconsistent region side on CAD face {f}")
                if relative[0] > 0:
                    outward.add(f)
                if f in interface_signs and not np.array_equal(interface_signs[f][0], -use):
                    raise ValueError(f"Inconsistent interface orientation on face {f}")
                interface_signs.setdefault(f, []).append(use)
                if len(interface_signs[f]) > 2:
                    raise ValueError(f"Ambiguous region ownership on face {f}")
                offset += n
            measure = support["volumes"][key]
        proofs = _limits(support, rows, dim, tag, cells, xyz, h, outward)
        normalized = (points-points[:, :1])/h
        q = element_quality(family, normalized, normal=normal)
        _admit(q, proofs, block["ids"], family, tag, records)
        linear_family = family
        if curved:
            family = "tri6" if dim == 2 else "tet10"
            q = quadratic.element_quality(family, xyz[full_rows[dim, tag]], normal=normal, h=h)
            failed = ~q.certified_positive | (q.distortion < .10) | (q.gauss_sj.min(axis=1) < .025)
            if failed.any():
                i = int(np.flatnonzero(failed)[0])
                raise ValueError(f"Failed {family} {block['ids'][i]} on {tag}, {q.status[i]}, "
                                 f"bound={q.determinant_lower[i]}, distortion={q.distortion[i]}, "
                                 f"Gauss SJ={q.gauss_sj[i].min()}")
            _admit(q, proofs, block["ids"], family, tag, records)
            audit["certified_cells"] += len(cells)
            audit["subdivisions"] += int(q.subdivisions.sum())
            audit["exact_field_cells"] += int(q.exact_gauss.sum())
        if "criteria" in options and dim == options["dimension"]:
            values = metrics_from_quality(linear_family, normalized, q, h)
            if curved:
                values["sj"] = q.sj
            evaluations[key] = values, block["ids"]
        if curved:
            ratio = q.measure.sum() / (measure / h**dim)
        elif dim == 2:
            a, b, c = points.transpose(1, 0, 2)
            ratio = np.linalg.norm(np.cross(b-a, c-a), axis=1).sum() / (2*measure)
        else:
            ratio = q.determinant_lower.sum() / 6 / (measure / h**3)
        if not np.isfinite(ratio) or abs(ratio-1) > .005:
            raise ValueError(f"CAD measure ratio {ratio} on entity {(dim, tag)}")
        counts[family] = counts.get(family, 0) + len(cells)
        quality.setdefault(family, {})[key] = {
            "count": len(cells), "relative_measure_error": float(abs(ratio-1)),
            "sj": _distribution(q.sj, block["ids"]), "sicn": _distribution(q.sicn, block["ids"]),
            "det_over_h_dim": _distribution(q.determinant_lower, block["ids"]),
            "distortion": _distribution(q.distortion if curved else np.ones(len(cells)), block["ids"])}
        if curved:
            i, k = np.unravel_index(q.gauss.argmin(), q.gauss.shape)
            quality[family][key].update(
                gauss_min={"element": block["ids"][i], "point": int(k), "value": float(q.gauss[i, k]),
                           "cell_lower": float(q.determinant_lower[i]), "cell_upper": float(q.determinant_upper[i])},
                edge_distortion_max=float(q.edge_distortion.max()))
        for metric in ("sj", "sicn"):
            observed = quality[family][key][metric]["quantiles"]
            for rank, target, value in zip((.01, .05, .50), (.10, .20, .45), observed):
                if value < target:
                    missed_targets.append({"family": family, "entity": tag, "metric": metric,
                                           "rank": rank, "target": target, "observed": value})
    if not np.isfinite(max_residual) or max_residual > min(1e-7, options["sizing"]["deviation_over_h"]):
        raise ValueError(f"CAD carrier residual/h exceeds budget ({max_residual})")
    if not np.isfinite(max_deviation) or max_deviation > options["sizing"]["deviation_over_h"]:
        raise ValueError(f"Sampled CAD deviation/h exceeds budget ({max_deviation})")
    topology = {"surfaces": len(support["areas"]), "regions": len(support["regions"]), "euler": euler,
                "interfaces": sum(len(uses) == 2 for uses in interface_signs.values()),
                "region_faces": {k: sorted(map(abs, v)) for k, v in support["regions"].items()}}
    extra = {}
    if curved:
        extra["high_order"] = audit
        max_residual = max(max_residual, audit["max_carrier_residual_over_h"])
    if evaluations:
        extra["criteria_evaluation"] = _criteria_summary(evaluations, QualityCriteria.from_dict(options["criteria"]))
    return {**extra, "nodes": len(ids), "counts": counts, "topology": topology, "quality": quality,
            "missed_benchmark_targets": missed_targets,
            "cad_angle_limits": records,
            "max_sampled_deviation_over_h": max_deviation,
            "max_carrier_residual_over_h": max_residual, "h": h}
