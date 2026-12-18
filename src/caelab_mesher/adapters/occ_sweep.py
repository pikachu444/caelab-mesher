"""Worker-only realization of product charts on the original trimmed supports."""
from collections import defaultdict
from dataclasses import replace
from itertools import chain, combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ..errors import MesherError
from ..reconstruction.linear_quality import cell_measures, element_quality, sweep_distortion
from ..reconstruction.quad_recombination import recombine
from ..reconstruction.sweep_topology import components, joint_assignment, product_candidates
from .occ_carriers import _project, face_normals, transverse_pitch
from .occ_layers import Layers, build_layers, layer_plan


def _locks(support):
    return {tuple(pair) for pair in support.get("applied_controls", {}).get("protection", {}).get("locked_entities", ())}


def _smooth_edges(model, support):
    incident = defaultdict(set)
    for face, trims in support["trims"].items():
        for edge in map(abs, trims):
            incident[edge].add(face)
    for edge, faces in incident.items():
        if edge in support["collapsed"] or faces.issubset(support["planes"]):
            continue
        lower, upper = model.getParametrizationBounds(1, edge)
        points = model.getValue(1, edge, np.linspace(lower[0], upper[0], 7)[1:-1])
        normals = {}
        for face in faces:
            uv = model.getParametrization(2, face, points)
            normals[face] = model.getNormal(face, uv).reshape(-1, 3)
        for first, second in combinations(sorted(faces), 2):
            alignment = np.sum(normals[first]*normals[second], axis=1)
            if np.all(np.abs(alignment) >= 1-5e-13):
                yield edge, first, second


def _balanced_product(plan, lengths):
    """Avoid forcing a nearly triangular cap into a tensor grid."""
    def span(path):
        return sum(lengths[abs(e)] for e in path)

    def balanced(sides):
        return all(max(span(a), span(b)) <= 4*min(span(a), span(b))
                   for a, b in zip(sides[:2], sides[2:]))

    patches = tuple(sides if balanced(sides) else () for sides in plan.patches)
    links = [span(w.left) for w in plan.walls]
    mismatch = max(links) > 4*min(links)
    return replace(plan, patches=patches, sides=patches[0] if plan.sides else (),
                   score=(int(mismatch), *plan.score))


def plan_sweeps(model, support, sizing, rejected, *, simplex=False, curvature=None):
    """Reserve complete interface components. A released component retains its Tet4 skin."""
    reasons, methods, plans, counts = {}, {}, {}, {}
    seeds = support.get("applied_controls", {}).get("edge_divisions", {})
    fixed = {tag: seed["divisions"] for tag, seed in seeds.items()}
    lengths = support["lengths_rel"]
    caps = {tag: support.get("entity_caps_rel", {}).get(f"1:{tag}", sizing["h_max_rel"]) for tag in lengths}
    # A common layer spacing must serve both the finest rim and the
    # coarsest patch of a cap. Minimise the maximum log aspect ratio.
    ruling_caps = {}
    for face in support.get("ruled_grids", {}):
        for edge in set(map(abs, support["trims"][face])) & set(support["lines"]):
            pitch = np.sqrt(caps[edge]*sizing["h_max_rel"])
            ruling_caps[edge] = min(pitch, ruling_caps.get(edge, sizing["h_max_rel"]))
    caps.update(ruling_caps)
    for shell in support["regions"].values():
        pitch = transverse_pitch(support, shell)
        if pitch is not None:
            # A rectangular wall with aspect r has SICN 2r/(1+r²).
            # Allow room for both rounding and obliquity below r = 4.2.
            for f in shell:
                bound = 3.25*pitch
                k = (curvature or {}).get((2, abs(f)), 0.)*support["diameter"]
                if k:
                    # At the centre of a tensor cell the two normal sags
                    # add. Budget half of the permitted sag per direction.
                    key = f"2:{abs(f)}"
                    limit = support["applied_controls"]["curvature"][key]["chord_over_h"]
                    budget = support["entity_caps_rel"][key]*limit
                    bound = min(bound, np.sqrt(4*budget/k))
                for e in map(abs, support["trims"][abs(f)]):
                    caps[e] = min(caps[e], bound)
    if simplex:
        # Match pitches of the three chart directions. A body centre
        # provides a staggered intermediate plane between two grid levels.
        if len(support["regions"]) != 1 or rejected or _locks(support):
            return {}
        region, = support["regions"]
        pitch = transverse_pitch(support, support["regions"][region])
        if fixed and pitch is None:
            return {}
        if pitch is not None:
            def straight(edge):
                a, b = (support["vertices"][v] for v in support["edges"][edge])
                chord = np.linalg.norm(np.subtract(b, a))/support["diameter"]
                return abs(chord-lengths[edge]) <= 1e-10*lengths[edge]

            # On a narrow cap the two subdivided boundary strips can
            # occupy the whole patch. Keep the original spacing there.
            paired = (len({v for e in fixed for v in support["edges"][e]}) == 2*len(fixed)
                      and all(n % 2 == 0 and straight(e) for e, n in fixed.items())
                      and all(lengths[e] >= 4*3.25*pitch for e in lengths.keys()-fixed.keys()))
            # Minimize the worst ratio to the two extreme gap intervals.
            # An isotropic chart based only on the narrow side can create
            # slivers where a tapered gap opens out.
            largest = max(seed["arc_length_rel"]/seed["divisions"] for seed in seeds.values())
            spacing = 3.25*pitch if paired else max(1.55*pitch, np.sqrt(pitch*largest))
            if paired:
                support["paired_traces"] = sorted(fixed)
        else:
            # One quarter of the mean intercept length 4V/A. An
            # arbitrary split of a rim must not refine the entire body.
            area = sum(support["areas"][abs(f)] for f in support["regions"][region])
            spacing = min(min(caps.values()), support["volumes"][region]/(area*support["diameter"]))
        spacing = max(spacing, sizing["h_min_rel"] or 0.)
        caps = {e: min(cap, spacing) for e, cap in caps.items()}
    locked = _locks(support)
    support["smooth_edges"] = list(_smooth_edges(model, support))
    natural = {}
    selected = {}
    for group in components(support["regions"]):
        if (not simplex and not any(str(tag) in rejected for tag in group)
                and not support.get("applied_controls") and not sizing["h_min_rel"]):
            layered = layer_plan(model, support, group)
            if layered is not None:
                plans.update(dict.fromkeys(group, layered))
                for tag in group:
                    selected[tag] = {"method": "layered", "bands": len(layered.levels)-1,
                                     "caps": sorted(set(map(abs, support["regions"][tag])) & layered.caps.keys())}
                continue
        if ruling_caps and not simplex and not rejected and not natural:
            model.mesh.generate(1)
            natural = {e: len(model.mesh.getElementsByType(1, e)[0]) for e in lengths}
            model.mesh.clear()
        options = {}
        for tag in group:
            shell = support["regions"][tag]
            if str(tag) in rejected:
                reasons[tag] = rejected[str(tag)]
            elif ((3, tag) in locked or any((2, abs(face)) in locked for face in shell)
                  or any((1, abs(e)) in locked and abs(e) not in fixed for f in shell for e in support["trims"][abs(f)])):
                reasons[tag] = "Protected CAD entity requires the original trace or triangulation"
            else:
                candidates = product_candidates(support, tag)
                if ruling_caps:
                    candidates = sorted((_balanced_product(plan, lengths) for plan in candidates),
                                        key=lambda plan: plan.score)
                if simplex:
                    candidates = [p for p in candidates if all(p.patches)]
                if candidates:
                    options[tag] = candidates
                else:
                    reasons[tag] = "Non-product shell or incompatible cap loops and linking paths"
        if len(options) == len(group):
            try:
                chosen, proposed = joint_assignment(options, lengths, caps, {**counts, **fixed})
                if natural:
                    # Keep the graded trace where corresponding cap rims
                    # agree. Uniform transfinite spacing can connect a
                    # fine fillet directly to a distant corner.
                    preference = caps.copy()
                    for plan in chosen.values():
                        if all(plan.patches):
                            continue
                        for wall in plan.walls:
                            for e in map(abs, wall.bottom+wall.top):
                                preference[e] = lengths[e]/natural[e]
                    chosen, proposed = joint_assignment(options, lengths, preference, {**counts, **fixed})
            except ValueError as exc:
                reasons.update(dict.fromkeys(group, str(exc)))
            else:
                for tag, plan in chosen.items():
                    selected[tag] = {"rank": options[tag].index(plan), "source": plan.source_faces,
                                     "target": plan.target_faces, "first_caps": options[tag][0].source_faces+
                                     options[tag][0].target_faces}
                plans.update(chosen)
                counts.update(proposed)
                continue
        for tag in group:
            reasons.setdefault(tag, "Shared interface requires conformal triangular fallback")
            methods[tag] = "tet_fallback"
    if simplex and not plans:
        return {}
    for edge, count in counts.items():
        if edge not in fixed and natural.get(edge) != count:
            model.mesh.setTransfiniteCurve(edge, count+1)
    support["hybrid"] = {"region_strategies": methods, "fallback_reasons": reasons,
                         "edge_divisions": counts, "products": selected}
    return plans


def _grid_cells(grid):
    return np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=-1).reshape(-1, 4)


def _coons(bottom, top, left, right):
    """Boolean sum of two opposite-side interpolants, in a local displacement frame."""
    origin = bottom[0]
    a, b, c, d = (p-origin for p in (bottom, top, left, right))
    u = np.linspace(0., 1., len(a))[None, :, None]
    v = np.linspace(0., 1., len(c))[:, None, None]
    ruled = (1-v)*a+v*b
    return origin+ruled+(1-u)*(c[:, None]-ruled[:, :1])+u*(d[:, None]-ruled[:, -1:])


def _lift(cells, boundary, points):
    """Extend each wall displacement by an affine fit plus a harmonic residual."""
    interior = sorted(set(chain.from_iterable(cells))-set(boundary))
    if not interior:
        return interior, lambda values: np.empty((0, 3))
    ids = interior+boundary
    slot = {node: i for i, node in enumerate(ids)}
    edges = {tuple(sorted((slot[a], slot[b]))) for row in cells for a, b in zip(row, row[1:]+row[:1])}
    a, b = np.array(sorted(edges)).T
    ref = points(ids)
    weights = 1/np.linalg.norm(ref[a]-ref[b], axis=1)
    laplace = coo_matrix((np.r_[weights, weights, -weights, -weights],
                          (np.r_[a, b, a, b], np.r_[a, b, b, a])), shape=(len(ids),)*2).tocsc()
    n = len(interior)
    solve = splu(laplace[:n, :n]).solve
    origin = ref[n:].mean(axis=0)
    frame = ref-origin
    inverse = np.linalg.pinv(frame[n:], rcond=1e-7)

    def extend(values):
        displacement = values-ref[n:]
        center = displacement.mean(axis=0)
        affine = frame @ (inverse @ (displacement-center))+center
        residual = displacement-affine[n:]
        return ref[:n]+affine[:n]+solve(-(laplace[:n, n:] @ residual))

    return interior, extend


class _Charts:
    def __init__(self, model, support, sizing, nodes, owners):
        self.model, self.support, self.sizing = model, support, sizing
        self.nodes, self.owners = nodes, owners
        self.next = max(nodes)+1
        self.blocks = {}
        self.traces = {}
        for tag in support["edges"]:
            lines = model.mesh.getElementsByType(1, tag)[1].reshape(-1, 2)
            if len(lines):
                self.traces[tag] = np.r_[lines[:, 0], lines[-1, 1]].astype(int)

    def points(self, ids):
        return np.array([self.nodes[i] for i in ids])

    def path(self, edges):
        result = []
        for e in edges:
            seq = self.traces[abs(e)][::1 if e > 0 else -1]
            if result and result[-1] != seq[0]:
                raise ValueError("Discontinuous CAD trace in product chart")
            result.extend(seq[int(bool(result)):].tolist())
        return np.asarray(result, int)

    def add(self, dim, tag, values):
        pts = values.reshape(-1, 3)
        if dim == 2 and len(pts):
            pts, uv = _project(self.model, tag, pts)
            if self.model.isInside(2, tag, uv, True) != len(pts) or not np.isfinite(pts).all():
                raise ValueError(f"Product map outside trimmed face {tag}")
        ids = np.arange(self.next, self.next+len(pts))
        self.next += len(pts)
        self.nodes.update(zip(ids.tolist(), pts.tolist()))
        self.owners.update((i, [dim, tag]) for i in ids.tolist())
        return ids.reshape(values.shape[:-1])

    def orient(self, face, groups):
        reverse = None
        for kind, rows in groups.items():
            p = self.points(rows.ravel()).reshape(*rows.shape, 3)
            normal, _ = face_normals(self.model, face, p)
            area = np.cross(p[:, 1]-p[:, 0], p[:, -1]-p[:, 0])
            signed = (area*normal).sum(axis=1)
            if reverse is None:
                reverse = signed[0] < 0
            if not np.all(signed < 0 if reverse else signed > 0):
                raise ValueError(f"Folded product surface {face}")
            if reverse:
                groups[kind] = rows[:, ::-1].copy()
        self.blocks[2, face] = groups

    def recombine(self, face):
        triangles = self.model.mesh.getElementsByType(2, face)[1].reshape(-1, 3).astype(int)
        if (2, face) in _locks(self.support) or face in self.support.get("radial_faces", ()):
            self.blocks[2, face] = {2: triangles}
            return
        ids, inverse = np.unique(triangles.ravel(), return_inverse=True)
        points = self.points(ids)
        fixed = []
        for e in set(map(abs, self.support["trims"][face])):
            if e in self.traces:
                trace = np.searchsorted(ids, self.traces[e])
                fixed.extend(zip(trace[:-1], trace[1:]))
        h = self.support["diameter"]*self.support.get("entity_caps_rel", {}).get(
            f"2:{face}", self.sizing["h_max_rel"])
        limit = self.support.get("applied_controls", {}).get("curvature", {}).get(f"2:{face}", {})
        budget = h*limit.get("chord_over_h", self.sizing["deviation_over_h"])

        def project(values):
            xyz, uv = _project(self.model, face, values)
            valid = np.isfinite(xyz).all(axis=1)
            restored = self.model.getValue(2, face, uv).reshape(-1, 3)
            valid &= np.linalg.norm(restored-xyz, axis=1) <= min(1e-7*h, budget)
            if self.model.isInside(2, face, uv, True) != len(values):
                valid &= [bool(self.model.isInside(2, face, p, True)) for p in uv.reshape(-1, 2)]
            return xyz, valid

        def witness(centers):
            xyz, valid = project(centers)
            uv = self.model.getParametrization(2, face, xyz.ravel())
            normals = self.model.getNormal(face, uv).reshape(-1, 3)
            return normals, valid & (np.linalg.norm(xyz-centers, axis=1) <= budget)

        groups = recombine(points, inverse.reshape(-1, 3), fixed, project, witness)
        self.nodes.update(zip(ids.tolist(), points.tolist()))
        self.blocks[2, face] = {k: ids[rows] for k, rows in groups.items()}

    def grid(self, face, bottom, top, left, right):
        if (len(bottom) != len(top) or len(left) != len(right)
                or (bottom[0], bottom[-1], top[0], top[-1]) != (left[0], right[0], left[-1], right[-1])):
            raise ValueError(f"Incompatible edge divisions or endpoints on face {face}")
        grid = np.empty((len(left), len(bottom)), int)
        grid[0], grid[-1], grid[:, 0], grid[:, -1] = bottom, top, left, right
        existing = self.blocks.get((2, face))
        if existing is not None:
            # Walk strips from the prescribed edge. Never attach by nearest spatial node.
            if set(existing) != {3} or len(existing[3]) != (len(left)-1)*(len(bottom)-1):
                raise ValueError("Incompatible shared interface chart")
            opposite = {}
            for row in existing[3].tolist():
                for i, a in enumerate(row):
                    opposite[a, row[(i+1) % 4]] = row[i-1], row[i-2]
            reverse = tuple(bottom[:2]) not in opposite
            for j in range(1, len(left)):
                for i, (a, b) in enumerate(zip(grid[j-1], grid[j-1, 1:])):
                    pair = opposite.get((b, a) if reverse else (a, b))
                    if pair is None:
                        raise ValueError("Shared face strip ends inside a wall")
                    c, d = pair[::-1] if reverse else pair
                    if grid[j, i] != c or (i == len(bottom)-2 and d != right[j]):
                        raise ValueError("Inconsistent shared wall strip")
                    grid[j, i+1] = d
            if not np.array_equal(grid[-1], top):
                raise ValueError("Mismatched target trace on a shared wall")
        else:
            chart = _coons(*(self.points(row) for row in (bottom, top, left, right)))
            grid[1:-1, 1:-1] = self.add(2, face, chart[1:-1, 1:-1])
            self.orient(face, {3: _grid_cells(grid)})
        return grid

    def sweep(self, tag, plan):
        if (not plan.sides and len(plan.source_faces) == 1 and (2, plan.target_faces[0]) in self.blocks
                and (2, plan.source_faces[0]) not in self.blocks):
            plan = plan.reversed()
        columns = {}
        for wall in plan.walls:
            grid = self.grid(wall.face, *(self.path(p) for p in (wall.bottom, wall.top, wall.left, wall.right)))
            for column in grid.T:
                if not np.array_equal(columns.setdefault(column[0], column), column):
                    raise ValueError("Inconsistent linking paths")
        layers = len(next(iter(columns.values())))
        if any(len(col) != layers for col in columns.values()):
            raise ValueError("Incompatible linking path divisions")
        if plan.sides:
            a, b, c, d = [self.path(path) for path in plan.sides]
            sides = [np.stack([columns[i] for i in side]) for side in (a, c[::-1], d[::-1], b)]
            grids = []
            for j in range(layers):
                rim = [side[:, j] for side in sides]
                if j in (0, layers-1):
                    grid = self.grid(plan.source_faces[0] if j == 0 else plan.target_faces[0], *rim)
                else:
                    grid = np.empty((len(d), len(a)), int)
                    grid[0], grid[-1], grid[:, 0], grid[:, -1] = rim
                    chart = _coons(*(self.points(row) for row in rim))
                    grid[1:-1, 1:-1] = self.add(3, tag, chart[1:-1, 1:-1])
                grids.append(grid)
            columns.update(zip(grids[0].ravel(), np.stack(grids, axis=-1).reshape(-1, layers)))
        else:
            self.lift_patches(tag, plan, columns, layers)
        groups = defaultdict(list)
        volume = 0.
        for kind, rows in chain.from_iterable(self.blocks[2, face].items() for face in plan.source_faces):
            family = "hex8" if kind == 3 else "wedge6"
            stack = np.array([[columns[v] for v in row] for row in rows]).transpose(2, 0, 1)
            cells = np.concatenate((stack[:-1], stack[1:]), axis=2).reshape(-1, rows.shape[1]*2)
            p = self.points(cells.ravel()).reshape(*cells.shape, 3)
            if np.linalg.det(p[0, [1, rows.shape[1]-1, rows.shape[1]]]-p[0, 0]) < 0:
                cells = cells.reshape(len(cells), 2, -1)[:, :, ::-1].reshape(cells.shape)
                p = self.points(cells.ravel()).reshape(*cells.shape, 3)
            quality = element_quality(family, p)
            sweep_distortion(family, p, quality)
            measure = cell_measures(family, p)
            groups[5 if kind == 3 else 6].append(cells)
            volume += measure.sum()
        if abs(volume/self.support["volumes"][tag]-1) > .005:
            raise ValueError(f"Linear swept volume outside CAD budget on region {tag}")
        self.blocks[3, tag] = {kind: np.vstack(parts) for kind, parts in groups.items()}
        self.support["hybrid"]["region_strategies"][tag] = "swept_hex" if 5 in groups else "swept_wedge"

    def lift_patches(self, tag, plan, columns, layers):
        matches = dict(plan.matches)
        for lower, upper in plan.matches:
            bottom, top = self.path((lower,)), self.path((upper,))
            if len(bottom) != len(top):
                raise ValueError("Unmatched internal cap divisions")
            for start, finish in zip(bottom, top):
                if start not in columns:
                    values = np.linspace(*self.points([start, finish]), layers)[1:-1]
                    columns[start] = np.r_[start, self.add(3, tag, values), finish]
                if columns[start][-1] != finish:
                    raise ValueError("Inconsistent cap correspondence")
        cells = []
        for index, face in enumerate(plan.source_faces):
            if (2, face) not in self.blocks:
                sides = plan.patches[index] if plan.patches else ()
                if sides:
                    bottom, right, top, left = map(self.path, sides)
                    self.grid(face, bottom, top[::-1], left[::-1], right)
                else:
                    self.recombine(face)
            cells.extend(row for rows in self.blocks[2, face].values() for row in rows.tolist())
        boundary = sorted(columns)
        interior, lift = _lift(cells, boundary, self.points)
        levels = [interior]
        for level in range(1, layers-1):
            values = lift(self.points([columns[node][level] for node in boundary]))
            levels.append(self.add(3, tag, values))
        columns.update(zip(interior, np.array(levels, dtype=int).T))
        targets = defaultdict(lambda: defaultdict(list))
        for face in plan.source_faces:
            target = plan.target_faces[0]
            if matches:
                rim = {abs(matches[abs(edge)]) for edge in self.support["trims"][face]}
                target = next(other for other in plan.target_faces
                              if rim == set(map(abs, self.support["trims"][other])))
            if (2, target) in self.blocks:
                raise ValueError("Incompatible independent target cap charts")
            for kind, rows in self.blocks[2, face].items():
                targets[target][kind].append(rows)
        predicted = dict(zip(interior, lift(self.points([columns[node][-1] for node in boundary]))))
        for target, parts in targets.items():
            rows = {kind: np.vstack(group) for kind, group in parts.items()}
            free = sorted({node for block in rows.values() for node in block.ravel() if node in predicted})
            new = self.add(2, target, np.asarray([predicted[node] for node in free]).reshape(-1, 3))
            for node, end in zip(free, new):
                columns[node] = np.append(columns[node], end)
            self.orient(target, {kind: np.array([[columns[node][-1] for node in row] for row in block])
                                 for kind, block in rows.items()})

    def check_skin(self, face):
        cap = self.support.get("entity_caps_rel", {}).get(f"2:{face}", self.sizing["h_max_rel"])
        h = cap*self.support["diameter"]
        limit = self.support.get("applied_controls", {}).get("curvature", {}).get(f"2:{face}", {})
        budget = h*limit.get("chord_over_h", self.sizing["deviation_over_h"])
        area = 0.
        for kind, rows in self.blocks[2, face].items():
            family = "quad4" if kind == 3 else "tri3"
            p = self.points(rows.ravel()).reshape(*rows.shape, 3)
            normal, centers = face_normals(self.model, face, p)
            quality = element_quality(family, p, normal=normal)
            if (np.min(quality.determinant_lower) <= 0 or np.min(quality.sj) < .025
                    or np.min(quality.sicn) < .025
                    or np.max(np.linalg.norm(centers-p.mean(axis=1), axis=1)) > budget):
                raise ValueError(f"Surface quality or deviation failed on swept face {face}")
            area += cell_measures(family, p).sum()
        if abs(area/self.support["areas"][face]-1) > .005:
            raise ValueError(f"Linear surface area outside CAD budget on swept face {face}")

    def install(self):
        """Replace only complete patches, removing unused interior nodes as well as cells."""
        sdk = self.model.mesh
        first = int(sdk.getMaxElementTag())+1
        sdk.clear(sorted(self.blocks, reverse=True))
        used = {v for groups in self.blocks.values() for rows in groups.values() for v in rows.ravel().tolist()}
        classified = defaultdict(list)
        for node, owner in list(self.owners.items()):
            key = tuple(owner)
            if key not in self.blocks:
                continue
            if node not in used:
                del self.nodes[node], self.owners[node]
            else:
                classified[key].append(node)
        for (dim, tag), ids in classified.items():
            sdk.addNodes(dim, tag, ids, self.points(ids).ravel())
        for (_, tag), groups in sorted(self.blocks.items()):
            for kind, rows in sorted(groups.items()):
                sdk.addElementsByType(tag, kind, np.arange(first, first+len(rows)), rows.ravel())
                first += len(rows)

    def tetrahedralize(self, tag, bisected):
        from ..reconstruction.product_tetrahedra import body_centred_split

        bricks = self.blocks[3, tag][5]
        centers = self.add(3, tag, self.points(bricks.ravel()).reshape(-1, 8, 3).mean(axis=1))
        positions = np.empty((self.next, 3))
        positions[list(self.nodes)] = list(self.nodes.values())
        skin = {face: groups[3] for (dim, face), groups in self.blocks.items() if dim == 2}
        cells, triangles = body_centred_split(positions, bricks, skin, centers, bisected)
        self.blocks[3, tag] = {4: cells}
        for face, patch in triangles.items():
            self.blocks[2, face] = {2: patch}


def build_hybrid(gmsh, nodes, owners, support, sizing, plans, dimension, *, simplex=False):
    model = gmsh.model
    charts = _Charts(model, support, sizing, nodes, owners)
    bisected = {}
    if simplex:
        for e in support.get("paired_traces", ()):
            chain = charts.traces[e]
            for a, mid, b in zip(chain[:-1:2], chain[1::2], chain[2::2], strict=True):
                bisected[min(a, b), max(a, b)] = mid
            charts.traces[e] = chain[::2]
    if dimension == 2:
        strategies = {}
        for face in support["areas"]:
            charts.recombine(face)
            strategies[face] = "quad_recombined" if 3 in charts.blocks[2, face] else "tri_retained"
        support["hybrid"] = {"region_strategies": strategies, "fallback_reasons": {}}
    else:
        for group in components(support["regions"]):
            if group[0] not in plans:
                continue
            try:
                if isinstance(plans[group[0]], Layers):
                    build_layers(gmsh, charts, group, plans[group[0]])
                else:
                    for tag in group:
                        charts.sweep(tag, plans[tag])
                        if simplex:
                            charts.tetrahedralize(tag, bisected)
                for face in sorted({abs(f) for tag in group for f in support["regions"][tag]}):
                    charts.check_skin(face)
            except (ValueError, RuntimeError) as exc:
                raise MesherError("sweep_rejected", f"Sweep certification failed: {exc}",
                                  {"regions": list(map(str, group))}) from exc
    if charts.blocks:
        charts.install()
