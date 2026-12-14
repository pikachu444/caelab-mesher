"""Worker-side CAD topology and shared-edge surface meshing plan.

These objects own the CAD graph and its seed constraints for one job. Netgen is
imported only when a worker creates them; the application can import job/request
contracts without loading the native geometry runtime.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import numpy as np
from .edge_partition import native_edge_index


def generate_native_mesh(geometry, parameters):
    """Record the actual kwargs used by a Netgen worker.

    The upstream 6.2.2602 binding accepts nthreads but rejects facethreads
    while parsing arguments. Only retry that precise pre-meshing error.
    """
    try:
        return geometry.GenerateMesh(**parameters)
    except Exception as error:
        rejected = {"facethreads": parameters.get("facethreads")}
        if "facethreads" not in parameters or str(error).strip() != (
            f"Not all kwargs given to GenerateMesh could be parsed:{rejected}"
        ):
            raise
        parameters.setdefault("nthreads", parameters.pop("facethreads"))
        return geometry.GenerateMesh(**parameters)


STRUCTURED_UNAVAILABLE = ("Mapped structured faces are not available in caelab-mesher; "
                          "quads were formed by pairing Netgen surface triangles.")


class CadTopology:
    """Keep original CAD ownership stable while meshing selected subshapes."""

    def __init__(self, request):
        from netgen.occ import OCCGeometry, Compound

        self._geometry_factory = OCCGeometry
        # dim=2 reflects negative-Z faces; arbitrary CAD surfaces need dim=3.
        self.complete = OCCGeometry(request["path"], dim=3)
        self.face_count, self.solid_count = (len(self.complete.faces), len(self.complete.solids))
        if not self.face_count or (request["dimension"] == 3 and (not self.solid_count)):
            raise ValueError("The CAD source has no faces or no solid for a volume mesh.")
        self.chosen = request.get("face_ids")
        self.chosen = list(range(self.face_count)) if self.chosen is None else self.chosen
        if any((i >= self.face_count for i in self.chosen)):
            raise ValueError("Selected CAD face does not exist.")
        self.geometry = (
            self.complete
            if request.get("face_ids") is None
            else OCCGeometry(Compound([self.complete.faces[i] for i in self.chosen]), dim=3)
        )
        self.original_faces = {face: i for i, face in enumerate(self.complete.faces)}
        self.cad_face_bodies = [[] for _ in range(self.face_count)]
        self.cad_bodies = {}
        for kind, shapes in (("solid", self.complete.solids), ("shell", self.complete.shape.shells)):
            for index, shape in enumerate(shapes):
                members = sorted({self.original_faces[face] for face in shape.faces})
                if kind == "shell":
                    members = [face for face in members if not self.cad_face_bodies[face]]
                if not members:
                    continue
                identity = f"{kind}:{index}"
                self.cad_bodies[identity] = {"kind": kind, "index": index, "face_ids": members}
                for face in members:
                    self.cad_face_bodies[face].append(identity)
        for face, owners in enumerate(self.cad_face_bodies):
            if not owners:
                identity = f"face:{face}"
                owners.append(identity)
                self.cad_bodies[identity] = {"kind": "face", "index": face, "face_ids": [face]}
        self.face_map = [self.original_faces[face] for face in self.geometry.faces]
        self.original_edges = {edge: i for i, edge in enumerate(self.complete.edges)}
        self.edge_map = [self.original_edges[edge] for edge in self.geometry.edges]

    def rebuild(self):
        # OCCGeometry captures edge partitions at construction time.
        self.geometry = self._geometry_factory(self.geometry.shape, dim=3)
        self.face_map = [self.original_faces[face] for face in self.geometry.faces]
        self.edge_map = [self.original_edges[edge] for edge in self.geometry.edges]

    def set_face_sizes(self, sizes):
        for face, size in sizes.items():
            if int(face) not in self.face_map:
                raise ValueError(f"Unknown CAD face {face}.")
            self.geometry.SetFaceMeshsize(self.face_map.index(int(face)), size)


class CadSurfacePlan:
    """Resolve shared edge counts, explicit seeds and locked interfaces together."""

    def __init__(self, request, topology):
        self.request = request
        self.topology = topology
        self.candidates = []
        self.structured_reasons = {}
        self.effective_seeds = dict(request.get("edge_seeds", {}))
        self.locked_partitions = {}
        self.native_minimum_counts = {}
        self.seed_backends = {}

    def apply(self):
        if self.request.get("locked_boundary") is not None:
            from .cad_boundary_constraints import recover_partitions

            self.locked_partitions = recover_partitions(
                self.topology.complete,
                self.request["locked_boundary"],
                source_unit=self.request["coordinate_unit"],
            )
            for edge, values in self.locked_partitions.items():
                self.effective_seeds[str(edge)] = {"n_nodes": len(values) + 2, "bias": 1.0, "preserved": True}
        if (
            self.request.get("structured", True)
            and self.request.get("surface_mode", "tri-only") != "tri-only"
        ):
            # Mapped (transfinite) face classification is not part of this
            # package. Quad elements come from pairing Netgen surface
            # triangles (surface_geometry.convert_face_quads) instead.
            for face in self.topology.chosen:
                self.structured_reasons[face] = STRUCTURED_UNAVAILABLE
        self._apply_partitions()
        self.topology.set_face_sizes(self.request["face_sizes"])

    def _apply_partitions(self):
        from .edge_partition import seed_parameters

        for key, seed in self.effective_seeds.items():
            edge = int(key)
            if edge not in self.topology.edge_map:
                raise ValueError(f"Edge seed {edge} is outside the selected CAD faces.")
            if edge in self.locked_partitions:
                values = self.locked_partitions[edge]
                self.seed_backends[key] = "locked"
            else:
                shape = self.topology.complete.edges[edge]
                backend = "quadrature"
                values = seed_parameters(shape, seed["n_nodes"], seed["bias"], backend=backend)
                self.seed_backends[key] = backend
            self.topology.geometry.edges[self.topology.edge_map.index(edge)].partition = values
        if self.effective_seeds:
            self.topology.rebuild()


def read_netgen_mesh(mesh, topology):
    """Translate every kernel cell and boundary entity without dropping families."""
    points = np.asarray([tuple(p.p) for p in mesh.Points()], dtype=float).reshape(-1, 3)
    triangles, faces, tetrahedra, bodies, edges, edge_ids, uv_rows = ([], [], [], [], [], [], [])
    for element in mesh.Elements2D():
        row = [int(v.nr) - 1 for v in element.vertices]
        if len(row) != 3:
            raise ValueError("Unexpected surface element topology; no elements were discarded.")
        triangles.append(row)
        faces.append(topology.face_map[int(mesh.FaceDescriptor(element.index).surfnr) - 1])
        # Older bindings expose (surface number, u, v) per corner.
        uv_rows.append(element.uv if hasattr(element, "uv") else [(u, v) for _, u, v in element.geominfo])
    for element in mesh.Elements3D():
        row = [int(v.nr) - 1 for v in element.vertices]
        if len(row) != 4:
            raise ValueError("Unexpected volume element topology; no elements were discarded.")
        tetrahedra.append([row[0], row[2], row[1], row[3]])
        bodies.append(int(element.index) - 1)
    for element in mesh.Elements1D():
        row = [int(v.nr) - 1 for v in element.vertices]
        if len(row) != 2:
            raise ValueError("Unexpected CAD edge topology.")
        edges.append(row)
        edge_ids.append(topology.edge_map[native_edge_index(mesh, element)])
    arrays = dict(
        points=points,
        triangles=np.asarray(triangles, np.int64).reshape(-1, 3),
        face_ids=np.asarray(faces, np.int64),
        tetrahedra=np.asarray(tetrahedra, np.int64).reshape(-1, 4),
        body_ids=np.asarray(bodies, np.int64),
        boundary_edges=np.asarray(edges, np.int64).reshape(-1, 2),
        boundary_edge_ids=np.asarray(edge_ids, np.int64),
        quads=np.empty((0, 4), np.int64),
        quad_face_ids=np.empty(0, np.int64),
    )
    return arrays, uv_rows


class CadSurfaceConverter:
    """Build mapped/free surface elements against one shared CAD boundary graph."""

    def __init__(self, topology, plan):
        self.topology = topology
        self.plan = plan

    def _validate_face_boundaries(self, arrays, stage):
        """Reject partial kernel output without assuming the whole CAD is closed.

        Netgen can return triangles after reporting a surface meshing error.
        Having at least one triangle on every CAD face is not complete coverage:
        an unfinished patch may have an open front inside that face. Compare
        each face to its own native CAD edge segments, so intentional open
        shells, periodic seams and shared assembly edges remain valid.
        """
        native_edges = defaultdict(set)
        for identity, endpoints in zip(arrays["boundary_edge_ids"], arrays["boundary_edges"]):
            native_edges[int(identity)].add(tuple(sorted(map(int, endpoints))))
        cells_by_face = defaultdict(list)
        for cell_key, face_key in (("triangles", "face_ids"), ("quads", "quad_face_ids")):
            cells = arrays[cell_key]
            if not len(cells):
                continue
            order = np.argsort(arrays[face_key], kind="stable")
            sorted_faces = arrays[face_key][order]
            starts = np.r_[0, np.flatnonzero(np.diff(sorted_faces)) + 1]
            for start, end in zip(starts, np.r_[starts[1:], len(cells)]):
                selected = cells[order[start:end]]
                cells_by_face[int(sorted_faces[start])].extend(
                    selected[:, [column, (column + 1) % selected.shape[1]]]
                    for column in range(selected.shape[1])
                )
        issues = []
        for face_index in self.topology.chosen:
            expected = set()
            # A periodic face uses its seam twice in one wire. It is an
            # interior mesh line, which a valid triangle-to-quad merge may
            # remove; it must not be mistaken for an open CAD boundary.
            uses = Counter(self.topology.complete.faces[face_index].edges)
            for edge, count in uses.items():
                if count == 1:
                    expected.update(native_edges[self.topology.original_edges[edge]])
            pieces = cells_by_face[face_index]
            if not pieces:
                issues.append((face_index, 0, 0, len(expected), "no elements"))
                continue
            edges, counts = np.unique(np.sort(np.concatenate(pieces), axis=1), axis=0, return_counts=True)
            free = {tuple(edge) for edge in edges[counts == 1]}
            interior = len(free - expected)
            nonmanifold = int(np.count_nonzero(counts > 2))
            # True CAD boundaries must be used once. Merely finding their
            # node pairs would also accept a duplicated entire face patch.
            missing = len(expected - free)
            if interior or nonmanifold or missing:
                issues.append((face_index, interior, nonmanifold, missing, ""))
        if issues:
            details = "; ".join(
                f"face {face}: {free} open interior edges, {nonmanifold} nonmanifold edges, "
                f"{missing} CAD boundary mismatches" + (f" ({extra})" if extra else "")
                for face, free, nonmanifold, missing, extra in issues[:20]
            )
            if len(issues) > 20:
                details += f"; {len(issues) - 20} more faces"
            raise ValueError(
                f"Incomplete CAD surface mesh after {stage}: {len(issues)} face(s). {details}. "
                "No partial mesh was published; adjust the boundary seeding or use free surface meshing."
            )

    def convert(self, arrays, uv_rows):
        from .surface_geometry import convert_face_quads

        self._validate_face_boundaries(arrays, "kernel generation")
        request = self.plan.request
        complete = self.topology.complete
        points = arrays["points"]
        triangles, faces = arrays["triangles"], arrays["face_ids"]
        edges = arrays["boundary_edges"]
        quads, quad_faces, face_diagnostics = [], [], {}
        if request.get("surface_mode", "tri-only") != "tri-only":
            by_face = defaultdict(list)
            for index, face in enumerate(faces):
                by_face[face].append(index)
            boundary_nodes = {node for row in edges for node in row}
            out_points = points.tolist()
            out_triangles = []
            out_faces = []
            for original_face in self.topology.chosen:
                indices = by_face[original_face]
                source_tri = np.asarray([triangles[i] for i in indices], np.int64)
                used = np.unique(source_tri)
                local = {int(n): i for i, n in enumerate(used)}
                compact = np.asarray([[local[n] for n in row] for row in source_tri], np.int32)
                uv = np.zeros((len(used), 2))
                for index in indices:
                    for node, value in zip(triangles[index], uv_rows[index]):
                        uv[local[node]] = value
                boundary = {local[int(n)] for n in used if int(n) in boundary_nodes}
                xyz, new_tri, new_quad, diagnostic = convert_face_quads(
                    points[used],
                    compact,
                    uv,
                    complete.faces[original_face],
                    boundary,
                    target_size=request["face_sizes"].get(str(original_face), request["size"]),
                    mode=request["surface_mode"],
                    adaptive_front=request["surface_mode"] == "quad-only",
                )
                global_ids = used.tolist() + list(
                    range(len(out_points), len(out_points) + len(xyz) - len(used))
                )
                for local_index, node in enumerate(used):
                    out_points[node] = xyz[local_index].tolist()
                out_points.extend(xyz[len(used) :].tolist())
                out_triangles.extend([[global_ids[n] for n in row] for row in new_tri])
                out_faces.extend([original_face] * len(new_tri))
                quads.extend([[global_ids[n] for n in row] for row in new_quad])
                quad_faces.extend([original_face] * len(new_quad))
                face_diagnostics[str(original_face)] = {
                    "triangles": len(new_tri),
                    "quads": len(new_quad),
                    "diagnostic": diagnostic,
                    "structured": False,
                    "structured_reason": self.plan.structured_reasons.get(
                        original_face, "Structured meshing was not requested."
                    ),
                }
            points = np.asarray(out_points)
            triangles = out_triangles
            faces = out_faces
        arrays = dict(
            arrays,
            points=points,
            triangles=np.asarray(triangles, np.int64).reshape(-1, 3),
            face_ids=np.asarray(faces, np.int64),
            quads=np.asarray(quads, np.int64).reshape(-1, 4),
            quad_face_ids=np.asarray(quad_faces, np.int64),
        )
        if request.get("surface_mode", "tri-only") != "tri-only":
            self._validate_face_boundaries(arrays, "surface conversion")
        # Mapped grids, advancing fronts and interior contractions can retire
        # input nodes. Compact all families through the same index map.
        if self.plan.candidates or request.get("surface_mode") == "quad-only":
            active_mask = np.zeros(len(points), bool)
            for key in ("triangles", "quads", "tetrahedra", "boundary_edges"):
                active_mask[arrays[key].ravel()] = True
            active = np.flatnonzero(active_mask)
            remap = np.full(len(points), -1, np.int64)
            remap[active] = np.arange(len(active))
            arrays["points"] = points[active]
            for key in ("triangles", "quads", "tetrahedra", "boundary_edges"):
                arrays[key] = remap[arrays[key]]
        if request.get("surface_mode") == "quad-only" and len(arrays["triangles"]):
            from .quad_strips import complete_planar_strips
            anchors = {face: np.mean(uv_rows[rows[0]], axis=0) for face, rows in by_face.items()}
            arrays = complete_planar_strips(arrays, self.topology, self.plan, anchors, face_diagnostics)
            self._validate_face_boundaries(arrays, "planar quad strips")
        return arrays, face_diagnostics
