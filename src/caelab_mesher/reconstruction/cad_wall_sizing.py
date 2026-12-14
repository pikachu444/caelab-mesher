"""Sample solid-wall thickness for a graded Netgen volume size field.

A probe stops at the first boundary of its own solid. The OCC facet supplies
the ray footprint and OCC supplies the signed surface normal. These distances
are meshing hints in CAD units, not a certified minimum-wall measurement.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class _Box:
    low: np.ndarray
    high: np.ndarray
    children: tuple = ()
    indices: np.ndarray | None = None


class _SolidBoundary:
    def __init__(self, vertices, normals, faces):
        vertices = np.asarray(vertices, float).reshape(-1, 3, 3)
        normals = np.asarray(normals, float).reshape(-1, 3, 3).mean(axis=1)
        cross = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
        area = np.linalg.norm(cross, axis=1) / 2
        length = np.linalg.norm(normals, axis=1)
        keep = (area > 0) & (length > 0)
        self.vertices = vertices[keep]
        self.area = area[keep]
        self.normals = normals[keep] / length[keep, None]
        self.faces = np.asarray(faces)[keep]
        self.centres = self.vertices.mean(axis=1)
        self.e1 = self.vertices[:, 1] - self.vertices[:, 0]
        self.e2 = self.vertices[:, 2] - self.vertices[:, 0]
        if not len(self.vertices):
            self.root = None
            return
        self.root = self._split(np.arange(len(self.vertices)))
        # The Netgen visualization API returns float32 world coordinates.
        scale = max(np.max(np.abs(self.vertices)), np.finfo(np.float32).tiny)
        self.epsilon = max(4 * float(np.spacing(np.float32(scale))),
                           1e-10 * np.max(self.root.high - self.root.low))

    def _split(self, indices):
        xyz = self.vertices[indices]
        node = _Box(xyz.min(axis=(0, 1)), xyz.max(axis=(0, 1)))
        if len(indices) <= 24:
            node.indices = indices
        else:
            centres = self.centres[indices]
            axis = np.argmax(np.ptp(centres, axis=0))
            half = len(indices) // 2
            ordered = indices[np.argpartition(centres[:, axis], half)]
            node.children = (self._split(ordered[:half]), self._split(ordered[half:]))
        return node

    def first_hit(self, origin, direction, maximum, source):
        best, target = maximum, None
        parallel = np.abs(direction) < 1e-15
        inverse = np.divide(1., direction, out=np.zeros(3), where=~parallel)
        stack = [self.root]
        while stack:
            box = stack.pop()
            lo, hi = box.low - origin, box.high - origin
            if np.any(parallel & ((lo > self.epsilon) | (hi < -self.epsilon))):
                continue
            t0, t1 = lo * inverse, hi * inverse
            entry = np.maximum(np.where(parallel, -np.inf, np.minimum(t0, t1)).max(), 0.)
            leave = np.minimum(np.where(parallel, np.inf, np.maximum(t0, t1)).min(), best)
            if entry > leave + self.epsilon:
                continue
            if box.children:
                stack.extend(box.children)
                continue
            ids = box.indices
            # Möller–Trumbore, two-sided with a triangle-area relative threshold.
            h = np.cross(direction, self.e2[ids])
            det = np.einsum("ij,ij->i", self.e1[ids], h)
            inv = np.divide(1., det, out=np.zeros_like(det), where=np.abs(det) > 1e-12 * self.area[ids])
            s = origin - self.vertices[ids, 0]
            u = inv * np.einsum("ij,ij->i", s, h)
            q = np.cross(s, self.e1[ids])
            v = inv * (q @ direction)
            t = inv * np.einsum("ij,ij->i", self.e2[ids], q)
            hit = ((ids != source) & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
                   & (t > self.epsilon) & (t < best))
            if np.any(hit):
                j = np.argmin(np.where(hit, t, np.inf))
                best, target = t[j], ids[j]
        if target is not None and self.normals[target] @ direction > .7:
            return float(best), int(self.faces[target])
        return None

    def probe_face(self, face, maximum):
        ids = np.flatnonzero(self.faces == face)
        if len(ids) > 12:
            areas = np.cumsum(self.area[ids])
            quantiles = (np.arange(12) + .5) * areas[-1] / 12
            ids = ids[np.unique(np.searchsorted(areas, quantiles))]
        samples = []
        for index in ids:
            origin, inward = self.centres[index], -self.normals[index]
            hit = self.first_hit(origin, inward, maximum, index)
            if hit is not None:
                distance, opposite = hit
                samples.append((origin + .5 * distance * inward, distance, opposite))
        return samples, len(ids)


def _face_sites(triangles, normals, distance, spacing):
    """Place size samples across broad CAD facets at half the measured depth."""
    # Bisecting the longest edge also works for high-aspect-ratio facets.
    for corners, normal in zip(triangles, normals):
        pending = [corners]
        while pending:
            points = pending.pop()
            edges = points - np.roll(points, -1, axis=0)
            lengths = np.einsum("ij,ij->i", edges, edges)
            i = int(np.argmax(lengths))
            if lengths[i] <= spacing * spacing:
                yield points.mean(axis=0) - .5 * distance * normal
                continue
            j, k = (i + 1) % 3, (i + 2) % 3
            middle = (points[i] + points[j]) * .5
            pending.extend((np.array([points[i], middle, points[k]]),
                            np.array([middle, points[j], points[k]])))


def apply_wall_sizes(topology, size, layers, face_sizes, *, estimated_tet_budget=120_000):
    """Apply wall-driven face/volume caps after explicit CAD partitions.

    Size follows wall distance / layers. The estimated local isotropic cost is
    six tetrahedra per cube, with paired face area counted once. Scaling caps
    across the whole job bounds predicted refinement cost, not final cell count.
    """
    from netgen.occ import OCCGeometry, TopLoc_Location, Vec, gp_Trsf
    samples = []
    faces_info = []
    uniform_facets = []
    probe_count = 0
    for solid in topology.complete.solids:
        geometry = OCCGeometry(solid)
        bounds = np.asarray([tuple(p) for p in solid.bounding_box])
        offset = bounds[0] + .5 * (bounds[1] - bounds[0])
        shift = gp_Trsf.Translation(Vec(*(-offset)))
        # Located changes only the root placement. Both OCC face maps traverse
        # the same subshape graph in the same order. Keeping all faceting local
        # prevents float32 world coordinates from erasing thin distant walls.
        placed = solid.Located(TopLoc_Location(shift * solid.location.Transformation()))
        data = OCCGeometry(placed)._visualizationData(deflection=.01, angle=.35)
        boundary = _SolidBoundary(data["vertices"], data["normals"], data["indices"])
        if boundary.root is None:
            continue
        for local_id, face in enumerate(geometry.faces):
            face_id = topology.original_faces[face]
            records, count = boundary.probe_face(local_id, size * layers)
            probe_count += count
            if not records:
                continue
            distances = np.array([entry[1] for entry in records])
            area = float(face.mass) / count
            for position, thickness, _ in records:
                samples.append((position + offset, thickness, area))
            same_wall = len({entry[2] for entry in records}) == 1
            opposite_area = float(geometry.faces[records[0][2]].mass)
            uniform = (count >= 2 and len(records) == count and same_wall
                       and opposite_area >= .95 * float(face.mass)
                       and distances.max() <= 1.15 * distances.min())
            median = float(np.median(distances))
            if uniform:
                ids = np.flatnonzero(boundary.faces == local_id)
                uniform_facets.append((face_id, median, boundary.vertices[ids], boundary.normals[ids], offset))
            faces_info.append((face_id, median, uniform))
    cost = sum(3 * area * thickness / (thickness / layers) ** 3 for _, thickness, area in samples)
    scale = max(1., (cost / estimated_tet_budget) ** (1/3))
    restrictions = {}
    for face, median, uniform in faces_info:
        if uniform:
            cap = min(float(face_sizes.get(str(face), size)), median * scale / layers)
            if cap < size:
                restrictions[face] = min(cap, restrictions.get(face, size))
    if restrictions:
        topology.set_face_sizes(restrictions)
    num_points = 0
    for position, thickness, _ in samples:
        cap = thickness * scale / layers
        if cap < size:
            topology.geometry.RestrictH(tuple(position), cap)
            num_points += 1
    # On a flat face OCC can use just two visualization triangles, even when
    # the physical area requires many finite elements. A graded LocalH applied
    # only at the two centroids leaves most of that wall at the bulk size.
    fill_points = 0
    for face, distance, facets, normals, offset in uniform_facets:
        if face not in restrictions:
            continue
        cap = distance * scale / layers
        if cap >= size:
            continue
        spacing = 3 * cap
        # Large smooth faces can be tessellated densely already. Thin facets
        # sharing a sample bin require just one native point restriction.
        bins = set()
        for position in _face_sites(facets, normals, distance, spacing):
            key = tuple(np.floor(position / cap).astype(np.int64))
            if key not in bins:
                bins.add(key)
                topology.geometry.RestrictH(tuple(position + offset), cap)
                fill_points += 1
    return {"method": "first-interior-ray-of-same-solid", "requested_layers": layers,
            "probes": probe_count, "opposing_hits": len(samples), "point_limits": num_points + fill_points,
            "budget_scale": scale, "estimated_tet_budget": estimated_tet_budget,
            "minimum_sampled_thickness": min((s[1] for s in samples), default=None),
            "minimum_applied_point_size": min((t * scale / layers for _, t, _ in samples
                                               if t * scale / layers < size), default=None),
            "face_limits": {str(k): v for k, v in sorted(restrictions.items())}}
