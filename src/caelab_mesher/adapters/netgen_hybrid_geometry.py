"""Original Netgen OCC ownership for reuse of an audited triangular boundary.

Netgen indices never stand for a newly imported Gmsh CAD entity. Export tags
are explicitly allocated here; Gmsh receives only the resulting discrete PLC.
This module is loaded only in the separately installed Netgen interpreter.
"""
from itertools import chain, combinations
import math

import numpy as np

from .hybrid_hex_core_geometry import require, signed_shell_volume
from .hybrid_hex_core_worker import _inside_plc, _orient_cad_triangles


def bounds(shape):
    return tuple(float(v) for point in shape.bounding_box for v in point)


class NetgenGeometry:
    """The minimal CAD queries used by the common certified core selector.

    OCC's BRepExtrema_DistShapeShape returns zero when a point is inside an
    individual SOLID. Compounds do not have that contract and are never used
    here. Boundary points also return zero: exact face distance and the full
    cube/pyramid clearance test subsequently exclude them from a core.
    """
    core_clearance_before_inside = True

    def __init__(self, topology):
        from netgen.occ import Pnt, Vertex
        self._vertex = lambda *xyz: Vertex(Pnt(*xyz))
        self.solids = {i + 1: solid for i, solid in enumerate(topology.complete.solids)}
        self.faces = {i + 1: face for i, face in enumerate(topology.complete.faces)}
        self._bounds = {(dimension, tag): bounds(shape) for dimension, shapes in
                        ((2, self.faces), (3, self.solids)) for tag, shape in shapes.items()}
        self._points = {}
        self.occ = self

    def getBoundingBox(self, dimension, tag):
        return self._bounds[dimension, tag]

    def isInside(self, dimension, tag, xyz):
        require(dimension == 3 and tag in self.solids, "Expected an original Netgen SOLID.")
        distance = float(self.solids[tag].Distance(self._vertex(*xyz)))
        require(math.isfinite(distance) and distance >= 0, "Original SOLID classification failed.")
        return distance == 0.

    def addPoint(self, *xyz):
        identifier = len(self._points) + 1
        self._points[identifier] = self._vertex(*xyz)
        return identifier

    def getDistance(self, dim_a, a, dim_b, b):
        require((dim_a, dim_b) == (0, 2), "Only original CAD face clearance is supported.")
        return (float(self._points[a].Distance(self.faces[b])),)

    def remove(self, entities):
        for dimension, tag in entities:
            require(dimension == 0, "Original CAD topology cannot be removed.")
            del self._points[tag]


def verify_ownership(mesh, topology, policy):
    """Verify the saved namespace against the same source and CAD importer."""
    import netgen
    from netgen.occ import Vec
    report = mesh.report
    require(report.get("netgen_version") == netgen.config.version,
            "Saved boundary Netgen version differs from the ownership reader; explicit migration is required.")
    require(topology.solid_count > 0 and report["solid_count"] == topology.solid_count and
            report["face_count"] == topology.face_count, "Original CAD entity inventory changed.")
    require(report["cad_bodies"] == topology.cad_bodies and
            report["cad_face_bodies"] == topology.cad_face_bodies,
            "Saved Netgen face/body ownership differs from the original CAD topology.")
    require(all(body["kind"] == "solid" for body in topology.cad_bodies.values()),
            "Hybrid boundary reuse requires complete solids without unowned lower-dimensional shapes.")
    require(set(report["selected_face_ids"]) == set(range(topology.face_count)) and not len(mesh.quads),
            "Hybrid reuse requires the complete triangular CAD boundary; no face or family may be omitted.")
    require(set(map(int, mesh.face_ids)) == set(range(topology.face_count)),
            "The saved boundary omits an original CAD face.")
    for name, values in (("cad_face_areas", [float(f.mass) for f in topology.complete.faces]),
                         ("cad_body_volumes", [float(s.mass) for s in topology.complete.solids])):
        require(np.allclose(report[name], values, rtol=1e-10, atol=1e-8),
                f"Original CAD {name} differ from the saved measurement.")
    solids = list(topology.complete.solids)
    closures = [{shape for family in (solid.faces, solid.edges, solid.vertices) for shape in family}
                for solid in solids]
    require(set(topology.complete.faces) | set(topology.complete.edges) | set(topology.complete.vertices)
            <= set().union(*closures), "Original CAD contains unowned faces, curves or vertices.")
    for a, b in combinations(range(len(solids)), 2):
        shared = closures[a] & closures[b]
        if policy == "independent":
            require(not shared, f"Independent solids {a} and {b} already share original CAD topology.")
        else:
            # Read-only common shape: it is never substituted for an original.
            distance = float(solids[a].Distance(solids[b]))
            require(math.isfinite(distance) and distance >= 0, "CAD interface distance failed.")
            if distance == 0.:
                require(shared, f"Original solids {a} and {b} touch without shared CAD topology; "
                        "fixed-boundary conformal reuse cannot create an interface.")
                # Netgen's Move binding uses BRepBuilderAPI_Transform(copy=True).
                # Boolean builders may update input tolerances: only exact
                # temporary copies participate, never the original TShapes.
                common = solids[a].Move(Vec(0, 0, 0)) * solids[b].Move(Vec(0, 0, 0))
                require(not any(float(s.mass) > 0 for s in common.solids),
                        f"Original solids {a} and {b} overlap; conformal reuse cannot resolve overlap.")
    return NetgenGeometry(topology)


def read_boundaries(mesh, topology, model, policy, request, progress):
    """Keep every source facet and certify its vertices on the recorded face."""
    from netgen.occ import Pnt, Vertex
    by_face = {i + 1: mesh.triangles[mesh.face_ids == i] for i in range(topology.face_count)}
    max_error = 0.
    checked = 0
    for tag, rows in by_face.items():
        face = model.faces[tag]
        box = model.getBoundingBox(2, tag)
        tolerance = max(1e-7, 64 * math.ulp(max(map(abs, box))))
        for index in np.unique(rows):
            error = float(face.Distance(Vertex(Pnt(*map(float, mesh.points[index])))))
            require(math.isfinite(error) and 0 <= error <= tolerance,
                    f"Saved boundary node {index} is not on its original Netgen face {tag - 1}: distance {error}.")
            max_error = max(max_error, error)
            checked += 1
        if tag % 50 == 0:
            progress("boundary_ownership", face=tag, faces=len(by_face), checked_vertices=checked)
    next_id = 1
    parts = []
    mapping = []
    for solid, shape in model.solids.items():
        identity = f"solid:{solid - 1}"
        face_tags = [i + 1 for i in topology.cad_bodies[identity]["face_ids"]]
        source_ids = sorted(set(chain.from_iterable(chain.from_iterable(by_face[tag] for tag in face_tags))))
        # Independent bodies may have coincident coordinates, but never share
        # an output node. This is exact index/owner renumbering, not welding.
        ids = {int(i): (next_id + j if policy == "independent" else int(i) + 1)
               for j, i in enumerate(source_ids)}
        next_id += len(ids)
        nodes = {ids[int(i)]: tuple(map(float, mesh.points[i])) for i in source_ids}
        require(len(nodes) == len(set(nodes.values())), f"Original solid {solid - 1} contains coincident boundary IDs.")
        faces = {tag: [tuple(ids[int(i)] for i in row) for row in by_face[tag]] for tag in face_tags}
        skin = list(chain.from_iterable(faces.values()))
        shells = _orient_cad_triangles(skin, nodes)
        for shell in shells[1:]:
            require(_inside_plc(nodes[shell[0][0]], shells[0], nodes), "An original CAD cavity is outside its exterior.")
        oriented = {tuple(sorted(face)): face for face in chain.from_iterable(shells)}
        require(len(oriented) == len(skin), "Saved CAD boundary has duplicate triangles.")
        faces = {tag: [oriented[tuple(sorted(row))] for row in rows] for tag, rows in faces.items()}
        volume = math.fsum(signed_shell_volume(shell, nodes) for shell in shells)
        mass = float(shape.mass)
        require(math.isfinite(mass) and mass > 0 and abs(volume - mass) / mass <= request["relative_volume_tolerance"],
                f"Fixed boundary volume {volume:.9g} differs from original solid {solid - 1} volume {mass:.9g}.")
        parts.append((solid, mass, nodes, faces, shells, volume))
        mapping.append({"source_native_index": solid - 1, "source_body_id": identity,
            "source_backend_tag": solid, "backend_tag": solid, "source_volume": mass,
            "source_bbox": list(bounds(shape)), "source_center_of_mass": list(map(float, shape.center)),
            "source_face_tags": face_tags, "source_face_indices": [tag - 1 for tag in face_tags],
            "source_node_map": [[int(i), ids[int(i)]] for i in source_ids]})
    preparation = {"operation": "none", "interface_policy": policy, "source_volume_map": mapping,
        "source_namespace": "netgen.CadTopology: zero-based original indices",
        "output_namespace": "discrete MSH entities; explicit source index + 1 allocation, no Gmsh CAD import",
        "source_face_map": [{"source_native_index": i, "backend_tag": i + 1,
                             "source_body_ids": owners} for i, owners in enumerate(topology.cad_face_bodies)],
        "boundary_checked_vertices": checked, "maximum_boundary_cad_distance": max_error,
        "boundary_cad_distance_tolerance": "max(1e-7 coordinate units, 64 ULP of original face bounds)",
        "original_netgen_version": mesh.report["netgen_version"],
        "classifier": "BRepExtrema_DistShapeShape on each original SOLID, then exact face and PLC clearance"}
    return parts, preparation
