"""Neutral incidence, geometry and signed quality checks on serialized cell complexes."""
from collections import Counter, defaultdict
from itertools import combinations
from math import asin, ceil, radians, tau

import numpy as np

from ..adapters.calculix_blocks import C3D5_WARNING, CCX_ORDER, CCX_TYPES, ccx_element_block, ccx_node_block
from ..adapters.gmsh_quality import FAMILIES
from ..adapters.msh_worker import ELEMENT_TYPES
from ..adapters.msh_writer import read_msh_package
from ..adapters.quadratic_elevation import ELEVATION
from ..errors import MesherError
from ..reconstruction import high_order_quality as quadratic
from ..reconstruction.linear_quality import (
    CornerLimit, cell_measures, corner_attainment, element_quality, pyramid_distortion, sweep_distortion,
)
from ..reconstruction.mesh_controls import MeshControls
from ..reconstruction.quality_criteria import QualityCriteria, metrics_from_quality, summarize_criteria
from ..reconstruction.mesh_complex import _FACES, _parity, _require_single_component
from ..reconstruction.mesh_complex import _skin_incidence as _tet_skin

_LINEAR = {target: kind for kind, (target, _, _) in ELEVATION.items()}


def _blocks(mesh, order, *, allow_pyramids=False):
    by_key = {}
    allowed = {15, *_LINEAR} if order == 2 else {15, *ELEVATION, 7}
    for block in mesh["blocks"]:
        kind, dim = block["element_type"], block["dimension"]
        if kind in (7, 14, 19) or block.get("element_name", "").lower().startswith("pyramid"):
            if allow_pyramids is not True:
                raise MesherError("verification_failed", "Pyramid elements require allow_pyramids=True")
            if kind != 7 or order != 1:
                raise MesherError("unsupported_profile", "Quadratic pyramid transitions are unsupported")
        key = dim, block["entity_tag"], kind
        if (kind not in allowed or key in by_key or not block["ids"]
                or len(block["ids"]) != len(block["connectivity"])
                or dim != ELEMENT_TYPES[kind][1]
                or any(len(row) != ELEMENT_TYPES[kind][3] for row in block["connectivity"])):
            raise ValueError("Unexpected element block")
        by_key[key] = block
    return by_key


def read_candidate(path, generated, order=1, *, allow_pyramids=False):
    mesh = read_msh_package(path)
    ids = mesh["nodes"]["ids"]
    if (mesh["format_version"] != "4.1" or set(map(str, ids)) != set(generated["nodes"])
            or mesh["node_entities"] != generated["node_entities"]):
        raise ValueError("Unexpected MSH version or node inventory")
    points = np.array(mesh["nodes"]["coordinates"])
    original = np.array([generated["nodes"][str(i)] for i in ids])
    if np.max(np.linalg.norm(points - original, axis=1)) / generated["support"]["diameter"] > 1e-10:
        raise ValueError("MSH coordinates changed in serialization")
    blocks = _blocks(mesh, order, allow_pyramids=allow_pyramids)
    saved = {key: (b["ids"], b["connectivity"]) for key, b in blocks.items() if key[0]}
    expected = {(b["dimension"], b["entity_tag"], b["element_type"]): (b["ids"], b["connectivity"])
                for b in generated["blocks"]}
    if saved != expected or len(expected) != len(generated["blocks"]):
        raise ValueError("MSH labels or ordered connectivity changed")
    mesh["witnesses"] = generated["witnesses"]
    mesh["elevation"] = generated.get("elevation")
    return mesh


def include_types(mesh):
    return [CCX_TYPES[k] for k in sorted({b["element_type"] for b in mesh["blocks"] if b["dimension"] == 3})]


def _read_include(path, mesh, *, allow_pyramids=False):
    """Read our free-format subset, retaining the association of every ID with its type."""
    lines = iter(path.read_text(encoding="ascii").splitlines())
    if next(lines, None) != "*NODE":
        raise ValueError("Invalid CalculiX node header")
    nodes, elements, seen = {}, {}, set()
    types = {name: k for k, name in CCX_TYPES.items()}
    inverse = {k: np.argsort(order).tolist() for k, order in CCX_ORDER.items()}
    kind, pending = None, []
    for line in lines:
        if line == "** " + C3D5_WARNING:
            if allow_pyramids is not True:
                raise ValueError("Unexpected C3D5 interchange warning")
            continue
        if line.startswith("*"):
            header = line.replace(" ", "").split("=")
            if pending or len(header) != 2 or header[0] != "*ELEMENT,TYPE" or header[1] not in types:
                raise ValueError("Invalid CalculiX element header or truncated continuation")
            kind = types[header[1]]
            if kind == 7 and allow_pyramids is not True:
                raise ValueError("Unexpected C3D5 section")
            if kind in seen:
                raise ValueError("Repeated CalculiX element section")
            seen.add(kind)
            continue
        fields = line.removesuffix(",").split(",")
        if len(line) > 132 or len(fields) > 16 or any(not f or len(f) > 20 for f in fields):
            raise ValueError("Invalid CalculiX fields")
        if kind is None:
            if len(fields) != 4 or line.endswith(",") or int(fields[0]) in nodes:
                raise ValueError("Invalid CalculiX node row")
            nodes[int(fields[0])] = list(map(float, fields[1:]))
            continue
        pending.extend(map(int, fields))
        width = len(CCX_ORDER[kind])+1
        if line.endswith(",") and len(pending) < width:
            continue
        if line.endswith(",") or len(pending) != width or pending[0] in elements:
            raise ValueError("Invalid CalculiX element row or continuation")
        elements[pending[0]] = kind, [pending[i+1] for i in inverse[kind]]
        pending = []
    ids = mesh["nodes"]["ids"]
    if (pending or len(nodes) != len(ids) or set(nodes) != set(ids)
            or seen != {b["element_type"] for b in mesh["blocks"] if b["dimension"] == 3}):
        raise ValueError("Changed CalculiX inventory or unfinished continuation")
    parsed = []
    for b in mesh["blocks"]:
        if b["dimension"] != 3:
            parsed.append(b)
            continue
        rows = []
        for i, row in zip(b["ids"], b["connectivity"], strict=True):
            cell = elements.pop(i, None)
            if cell != (b["element_type"], row):
                raise ValueError("CalculiX identifiers or connectivity changed")
            rows.append(cell[1])
        parsed.append({**b, "connectivity": rows})
    if elements:
        raise ValueError("Extra CalculiX elements")
    return {**mesh, "blocks": parsed, "nodes": {**mesh["nodes"], "coordinates": [nodes[i] for i in ids]}}


def write_include(path, mesh, *, allow_pyramids=False):
    nodes = mesh["nodes"]
    text, rounded = ccx_node_block(nodes["ids"], nodes["coordinates"])
    groups = defaultdict(list)
    for b in mesh["blocks"]:
        if b["dimension"] == 3:
            groups[b["element_type"]].append(b)
    if 7 in groups and allow_pyramids is not True:
        raise MesherError("verification_failed", "C3D5 export requires allow_pyramids=True")
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("*NODE\n" + text)
        if 7 in groups:
            stream.write("** " + C3D5_WARNING + "\n")
        for kind, blocks in sorted(groups.items()):
            header = "*ELEMENT,TYPE=C3D4" if kind == 4 else f"*ELEMENT, TYPE={CCX_TYPES[kind]}"
            stream.write(header+"\n")
            for block in blocks:
                stream.write(ccx_element_block(block["ids"], block["connectivity"], gmsh_type=kind,
                                               allow_pyramids=allow_pyramids))
    parsed = _read_include(path, mesh, allow_pyramids=allow_pyramids)
    if not np.array_equal(rounded, parsed["nodes"]["coordinates"]):
        raise ValueError("Changed CalculiX coordinates")
    return parsed


def _shared_edges(mesh, index, xyz, local_h, budget):
    """Check a bijection, including curve traces, surface seams and region interfaces."""
    edges, corners = {}, set()
    for block in sorted(mesh["blocks"], key=lambda b: b["dimension"]):
        d, tag = block["dimension"], block["entity_tag"]
        if not d:
            continue
        _, family, count = ELEVATION[_LINEAR[block["element_type"]]]
        pattern = quadratic.EDGES[family]
        for row in block["connectivity"]:
            corners.update(row[:count])
            for (i, j), mid in zip(pattern, row[count:], strict=True):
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
    owners = defaultdict(list)
    for (a, b), mid in edges.items():
        d, tag = mesh["node_entities"][str(mid)]
        owners[d, tag].append((index[a], index[b], index[mid], mid))
    # The carrier scale is common to a block. Check every stored point
    # again on each readback, without allocating three tiny norms per edge.
    for (d, tag), group in owners.items():
        scale = local_h(d, tag)
        for start in range(0, len(group), 16384):
            a, b, indices, ids = np.asarray(group[start:start+16384]).T
            keys = list(map(str, ids.tolist()))
            chord = xyz[a] + .5*(xyz[b]-xyz[a])
            target = chord if d == 3 else np.asarray([evidence["targets"][k] for k in keys])
            alpha = np.asarray([evidence["factors"].get(k, 1.) for k in keys])
            if not np.all((0 <= alpha) & (alpha <= 1)):
                raise ValueError("Invalid quadratic displacement factor")
            actual = xyz[indices]
            residual = np.linalg.norm(actual-(chord+alpha[:, None]*(target-chord)), axis=1)/scale
            gap = np.linalg.norm(actual-target, axis=1)/scale
            distance = gap.copy()
            damped = np.flatnonzero(alpha != 1)
            if len(damped):
                projected = [evidence["damped_projections"][keys[i]] for i in damped]
                distance[damped] = np.linalg.norm(actual[damped]-projected, axis=1)/scale
            bad = (~np.isfinite(residual+gap+distance) | (residual > 1e-7)
                   | (distance > min(1e-7, budget)))
            if bad.any():
                raise ValueError(f"Quadratic midpoint {ids[bad][0]} exceeds projection budget")
            max_carrier = max(max_carrier, float(distance.max()))
            max_residual = max(max_residual, float(residual.max()))
            max_gap = max(max_gap, float(gap.max()))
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


def _trace(face, patches, lines, support):
    key = str(face)
    trims = support["trims"][key]
    uses = Counter(map(abs, trims))
    collapsed = set(support["collapsed"])
    seams = {t for t, n in uses.items() if n == 2 and t in trims and -t in trims}
    if any(n != 1 and t not in seams for t, n in uses.items()):
        raise ValueError(f"Ambiguous trim uses on face {face}")
    directed = Counter((a, b) for patch in patches for row in patch.tolist()
                       for a, b in zip(row, row[1:]+row[:1]))
    boundary = {tuple(sorted((i, j))) for i, j in directed if (j, i) not in directed}
    expected = {tuple(sorted(edge)) for tag in uses.keys()-seams-collapsed for edge in lines[tag]}
    for tag in seams:
        if any((i, j) not in directed or (j, i) not in directed for i, j in lines[tag]):
            raise ValueError(f"Unpaired seam {tag} on face {face}")
    if max(directed.values()) != 1 or boundary != expected:
        raise ValueError(f"Face {face} has inconsistent oriented edges or trim coverage")
    edges = (len(directed) + len(boundary)) // 2
    chi = len({a for a, _ in directed}) - edges + sum(map(len, patches))
    # Start with the cut UV domain, then identify duplicated endpoints and
    # paired seam edges and contract the zero-length edges at physical poles.
    vertices = {abs(v) for t in uses for v in support["edges"][str(t)]}
    expected_chi = (2 - support["loop_counts"][key] + len(vertices) - len(trims)
                    + len(seams) + len(collapsed.intersection(uses)))
    if chi != expected_chi:
        raise ValueError(f"Face {face} does not preserve CAD loop topology")
    return chi


def _cycle(row):
    """Canonical unoriented polygon and sign. Preserve adjacency, including quad diagonals."""
    at = row.index(min(row))
    ring = row[at:]+row[:at]
    if ring[1] < ring[-1]:
        return tuple(ring), 1
    return (ring[0], *ring[:0:-1]), -1


def _skin_incidence(volumes, patches):
    """Match entire polygons, with opposite internal uses and one face-connected region."""
    if len(volumes) == 1 and volumes[0][0] == 4 and all(p.shape[1] == 3 for p in patches):
        cells = volumes[0][1]
        skin = np.concatenate(patches)
        keys, _, signs = _tet_skin(cells[:, _FACES].reshape(-1, 3), skin, len(cells))
        edges = np.sort(cells[:, list(combinations(range(4), 2))].reshape(-1, 2), axis=1)
        chi = len(np.unique(cells))-len(np.unique(edges, axis=0))+len(keys)-len(cells)
        return chi, signs*_parity(skin)
    uses, vertices, edges = {}, set(), set()
    left, right = [], []
    n = 0
    for kind, cells in volumes:
        for cell in cells.tolist():
            vertices.update(cell)
            for face in FAMILIES[kind][1]:
                key, sign = _cycle([cell[j] for j in face])
                if key in uses:
                    if uses[key] is None or uses[key][0] != -sign:
                        raise ValueError("Non-manifold or inconsistently oriented mixed face")
                    left.append(uses[key][1])
                    right.append(n)
                    uses[key] = None
                else:
                    uses[key] = sign, n
                    edges.update((min(a, b), max(a, b)) for a, b in zip(key, key[1:]+key[:1]))
            n += 1
    skin = {key: use[0] for key, use in uses.items() if use is not None}
    relative = []
    for patch in patches:
        for row in patch.tolist():
            key, sign = _cycle(row)
            if key not in skin:
                raise ValueError("Missing or hanging polygon on region skin")
            relative.append(sign*skin.pop(key))
    if skin:
        raise ValueError("Incomplete mixed region skin")
    _require_single_component(n, left, right)
    return len(vertices)-len(edges)+len(uses)-n, np.array(relative)


def _region_euler(chi, faces, support):
    # For a compact orientable 3-manifold chi(boundary) = 2 chi(region).
    # Compute the two sides independently from CAD loops and mesh incidence.
    curves = {abs(e) for f in faces for e in support["trims"][str(f)]}
    vertices = {abs(v) for e in curves for v in support["edges"][str(e)]}
    boundary = len(vertices) - len(curves.difference(support["collapsed"]))
    boundary += sum(2-support["loop_counts"][str(f)] for f in faces)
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
    order = options.get("order", 1)
    blocks = _blocks(mesh, order, allow_pyramids=options.get("allow_pyramids", False))
    length = support["diameter"]
    h = length * options["sizing"]["h_max_rel"]
    def local_h(dim, tag):
        return length * support.get("entity_caps_rel", {}).get(f"{dim}:{tag}", options["sizing"]["h_max_rel"])

    ids = mesh["nodes"]["ids"]
    xyz = np.asarray(mesh["nodes"]["coordinates"])
    index = {i: j for j, i in enumerate(ids)}
    full_rows = {k: np.array([[index[i] for i in row] for row in b["connectivity"]])
                 for k, b in blocks.items()}
    curved = order == 2
    rows = {}
    patches, volumes = defaultdict(list), defaultdict(list)
    for k, c in full_rows.items():
        d, tag, kind = k
        linear = _LINEAR.get(kind, kind)
        rows[k] = c[:, :ELEVATION[linear][2]] if curved and d else c
        if d == 2:
            patches[tag].append(rows[k])
        if d == 3:
            volumes[tag].append((linear, rows[k]))
    if (set(patches) != set(map(int, support["areas"])) or
            set(volumes) != (set(map(int, support["regions"])) if options["dimension"] == 3 else set())):
        raise ValueError("Missing CAD entity coverage")
    if curved:
        audit = _shared_edges(mesh, index, xyz, local_h, options["sizing"]["deviation_over_h"])
    traces = {(d, t): c for (d, t, _), c in rows.items() if d < 2}
    lines = {t: c for (d, t), c in traces.items() if d == 1}
    _verify_controls(support, lines, options)
    divisions = support.get("tet_edge_divisions", support.get("hybrid", {}).get("edge_divisions", {}))
    for tag, count in divisions.items():
        if len(lines.get(int(tag), ())) != count:
            raise ValueError(f"Sweep division count changed on saved curve {tag}")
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
                or {line[0, 0], line[-1, 1]} != {traces[0, abs(i)][0, 0] for i in ends}):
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
        vertex = xyz[traces[0, int(tag)][0, 0]]
        max_residual = max(max_residual, float(np.linalg.norm(vertex-point))/local_h(0, tag))

    quality, counts, interface_signs = {}, {}, {}
    euler = {"surfaces": {}, "regions": {}}
    missed_targets = []
    records = []
    evaluations = {}
    exterior = {}
    for face, patch in patches.items():
        euler["surfaces"][str(face)] = _trace(face, patch, lines, support)
    for tag, groups in volumes.items():
        kinds = {kind for kind, _ in groups}
        method = support.get("hybrid", {}).get("region_strategies", {}).get(str(tag))
        if options.get("allow_pyramids") and (method == "tet_fallback" or kinds == {4}):
            raise MesherError("verification_failed", f"Missing hybrid interior on region {tag}")
        if 7 in kinds or method == "hex_core":
            if (options.get("strategy") != "hex-dominant" or method != "hex_core"
                    or kinds != {4, 5, 7}):
                raise ValueError(f"Expected a conforming Hex8/Pyramid5/Tet4 interior on region {tag}")
        faces = [abs(f) for f in support["regions"][str(tag)]]
        chi, relative = _skin_incidence(groups, [p for f in faces for p in patches[f]])
        euler["regions"][str(tag)] = _region_euler(chi, faces, support)
        offset = 0
        exterior[tag] = set()
        for face in faces:
            n = sum(map(len, patches[face]))
            use = relative[offset:offset+n]
            if not np.all(use == use[0]):
                raise ValueError(f"Inconsistent region side on CAD face {face}")
            if use[0] > 0:
                exterior[tag].add(face)
            owners = interface_signs.setdefault(face, [])
            if owners and (len(owners) > 1 or owners[0] != -use[0]):
                raise ValueError(f"Inconsistent interface orientation on face {face}")
            owners.append(use[0])
            offset += n
    measures = defaultdict(dict)
    for (dim, tag, kind), block in blocks.items():
        if dim < 2:
            continue
        cells = rows[dim, tag, kind]
        key = str(tag)
        linear = _LINEAR.get(kind, kind)
        family = FAMILIES[linear][0]
        points = xyz[cells]
        normal = None
        if dim == 2:
            if witnesses:
                face = witnesses["faces"][f"{tag}:{linear}"]
                normal = np.asarray(face["normals"])
                vertices = xyz[[index[i] for i in face["ids"]]]
                residual = np.linalg.norm(vertices-face["points"], axis=1).max()
                sag = np.linalg.norm(points.mean(axis=1)-face["centers"], axis=1).max()
                max_deviation = max(max_deviation, check_deviation(2, tag, sag))
                if curved:
                    samples, areas = quadratic.surface_gauss_geometry(
                        FAMILIES[kind][0], xyz[full_rows[dim, tag, kind]])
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
        proofs = (_limits(support, traces, dim, tag, cells, xyz, h, exterior.get(tag, set()))
                  if linear in (2, 4) else {})
        normalized = (points-points[:, :1])/h
        q = element_quality(family, normalized, normal=normal)
        _admit(q, proofs, block["ids"], family, tag, records)
        distortion = sweep_distortion(family, normalized, q) if linear in (5, 6) else np.ones(len(cells))
        if linear == 7:
            distortion = pyramid_distortion(normalized, q)
        linear_family = family
        if curved:
            family = FAMILIES[kind][0]
            q = quadratic.element_quality(family, xyz[full_rows[dim, tag, kind]], normal=normal, h=h)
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
            group_ids = block["ids"]
            if key in evaluations:
                previous, previous_ids = evaluations[key]
                values = {k: np.concatenate((previous[k], v)) for k, v in values.items()}
                group_ids = previous_ids+group_ids
            evaluations[key] = values, group_ids
        measures[dim, tag][family] = float(q.measure.sum()*h**dim if curved
                                            else cell_measures(family, points).sum())
        counts[family] = counts.get(family, 0) + len(cells)
        quality.setdefault(family, {})[key] = {
            "count": len(cells),
            "sj": _distribution(q.sj, block["ids"]), "sicn": _distribution(q.sicn, block["ids"]),
            "det_over_h_dim": _distribution(q.determinant_lower, block["ids"]),
            "distortion": _distribution(q.distortion if curved else distortion, block["ids"])}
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
    for (dim, tag), parts in measures.items():
        measure = support["areas" if dim == 2 else "volumes"][str(tag)]
        ratio = sum(parts.values())/measure
        if not np.isfinite(ratio) or abs(ratio-1) > .005:
            raise ValueError(f"CAD measure ratio {ratio} on entity {(dim, tag)}")
        if "pyramid5" in parts:
            from .field_hex import verify_interior

            faces = support["regions"][str(tag)]
            skin = [patch for f in faces for patch in patches[abs(f)]]
            evidence = support["hybrid"]["interiors"][str(tag)]
            verify_interior(volumes[tag], skin, (xyz-support["centroid"])/length,
                            evidence, sum(parts.values())/length**3)
        for family in parts:
            quality[family][str(tag)]["relative_measure_error"] = float(abs(ratio-1))
    if not np.isfinite(max_residual) or max_residual > min(1e-7, options["sizing"]["deviation_over_h"]):
        raise ValueError(f"CAD carrier residual/h exceeds budget ({max_residual})")
    if not np.isfinite(max_deviation) or max_deviation > options["sizing"]["deviation_over_h"]:
        raise ValueError(f"Sampled CAD deviation/h exceeds budget ({max_deviation})")
    topology = {"surfaces": len(support["areas"]), "regions": len(support["regions"]), "euler": euler,
                "interfaces": sum(len(uses) == 2 for uses in interface_signs.values()),
                "region_faces": {k: sorted(map(abs, v)) for k, v in support["regions"].items()}}
    extra = {}
    if options.get("strategy") in ("quad-dominant", "hex-dominant"):
        def fraction(dim, prefix):
            parts = [(family, amount) for (d, t), group in measures.items()
                     if d == dim and (d == 3 or len(interface_signs.get(t, ())) < 2)
                     for family, amount in group.items()]
            total = sum(amount for _, amount in parts)
            return sum(amount for family, amount in parts if family.startswith(prefix))/total if total else 0.

        extra["hybrid"] = {**support["hybrid"], "strategy": options["strategy"],
                           "quad_area_fraction": fraction(2, "quad"), "hex_volume_fraction": fraction(3, "hex")}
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
