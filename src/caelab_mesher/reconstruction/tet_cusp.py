"""Graded Tet4 fronts between an isolated short edge and an unsplit cusp.

A radial subdivision of both tangent curves would reproduce their vanishing
angle at every scale. Keep their common triangle, rotate the front as it
expands and triangulate each swept prism in a common vertex order. This is a
local proposal only. Its signed cells, projected skin and entire parent mesh
must pass independently before adoption.
"""

import numpy as np

from .tet_joint_repair import _penalty
from .tet_seed_smoothing import tet_quality


def _unit(vector):
    length = np.linalg.norm(vector)
    if not length > 0:
        raise ValueError("Degenerate cusp basis")
    return vector / length


def graded_front(
    points, rows, anchors, paths, place, *, growth=1.9, angle=1.14, scale=0.79
):
    """Connect the outer link to a fan around a short edge.

    anchors = tip, other endpoint, outgoing neighbour, two cusp neighbours.
    paths run from the two cusp neighbours to the outgoing neighbour on each
    CAD patch. place appends a projected node and records its owner.
    """
    a, b, c, left, right = anchors
    x, y = _unit(points[c] - points[b]), _unit(points[a] - points[left])
    z = _unit(np.cross(x, y))
    if (points[right] - points[a]) @ z < 0:
        z = -z
    basis = np.column_stack((x, y, z))
    sign = np.sign(np.linalg.det(basis))
    h = np.linalg.norm(points[b] - points[a])
    outer = scale * min(
        np.linalg.norm(points[j] - points[a])
        for j in np.unique(rows)
        if j not in (a, b)
    )
    # Start on the outgoing curve, eight edge lengths from the short edge.
    levels = round(np.log(outer / (8 * h)) / np.log(growth))
    if not 3 <= levels <= 48 or abs(x @ y) > 0.25:
        raise ValueError("Unsupported grading range or oblique outgoing edge")

    cells = []

    def add(cell, orientation):
        # The first front has a single common node where the two sides meet.
        if len(set(cell)) == 4:
            cells.append(
                list(cell) if orientation > 0 else [cell[1], cell[0], *cell[2:]]
            )

    for step, radius in enumerate(np.geomspace(8 * h, outer, levels + 1)):
        fraction = step / levels
        theta = -np.arctan(1 / 8) * (1 - fraction) + angle * fraction

        def node(local, owner=None):
            return place(points[a] + basis @ (radius * np.array(local)), owner)

        arc = []
        # The arc faces the cusp. The return path follows the second surface.
        for j, phi in enumerate(np.linspace(0, np.pi, 5)):
            if step == j == 0:
                arc.append(node([1, 0, 0], "curve"))
            else:
                arc.append(
                    node(
                        [
                            np.cos(theta) * np.cos(phi),
                            -np.sin(theta),
                            np.cos(theta) * np.sin(phi),
                        ],
                        {0: "left", 4: "right"}.get(j),
                    )
                )
        tail = [
            node([-0.68, 0.75, 0], "right"),
            node([0, 1.1, 0], "right"),
            node([0.67, 0.75, 0], "right"),
            node([1, 0, 0], "curve") if step else arc[0],
        ]
        hub = node([0, 0.36 - 0.54 * fraction, 0.75])
        rim = arc + tail
        disk = [[hub, j, i] for i, j in zip(rim, rim[1:] + rim[:1])]
        if step == 0:
            for triangle in disk:
                add([b, *triangle], sign)
            for i, j in zip(arc, arc[1:]):
                add([a, b, i, j], -sign)
        else:
            for inner, current in zip(previous_disk, disk):
                sweep = list(inner)
                for d in sorted(range(3), key=current.__getitem__):
                    add([current[d], *sweep], -sign)
                    sweep[d] = current[d]
            for i, j, u, w in zip(previous_arc, previous_arc[1:], arc, arc[1:]):
                add([a, i, j, u], sign)
                add([a, j, w, u], sign)
        previous_arc, previous_disk = arc, disk

    # Close the last arc to the untouched cusp triangle. Cone the remaining
    # gap to an interior point. Its visibility is tested by signed quality.
    for i, j in zip(arc, arc[1:]):
        add([a, i, j, right], sign)
    add([a, left, right, arc[0]], -sign)
    center = node([0.35, -0.3, 1.05])
    for row in rows:
        if len(set(row) & {a, b}) == 1:
            add([center if j in (a, b) else j for j in row], 1)
    for tri in disk:
        add([center, *tri], -sign)
    for i, j in zip(arc, arc[1:]):
        add([center, i, j, right], -sign)
    add([center, left, right, arc[0]], sign)
    for path, inner, orientation in zip(
        paths, ([arc[0], tail[-1]], [arc[-1], *tail]), (-sign, sign)
    ):
        old = new = 0
        while old < len(path) - 1 or new < len(inner) - 1:
            if new == len(inner) - 1 or (
                old < len(path) - 1
                and np.linalg.norm(points[path[old + 1]] - points[inner[new]])
                <= np.linalg.norm(points[path[old]] - points[inner[new + 1]])
            ):
                tri = [path[old], path[old + 1], inner[new]]
                old += 1
            else:
                tri = [path[old], inner[new + 1], inner[new]]
                new += 1
            add([center, *tri], orientation)
    return np.asarray(cells), levels


def fit_front(points, cells, tip, start, project, check, triangles, normals):
    """Optimize only inserted nodes, alternating tangent steps and exact CAD projection."""
    from scipy.optimize import minimize

    moving = slice(start, None)
    radius = np.linalg.norm(points[moving] - points[tip], axis=1)[:, None]
    target = np.broadcast_to(np.array([0.025] * 4 + [0.08]) * 1.012, (len(cells), 5))
    iterations = 0
    for _ in range(4):
        tangent = project(points)
        reference = points[moving].copy()
        # Freeze target normals over one tangent solve. Signed projected
        # area distinguishes folds that can still have positive Tet volumes.
        skin = points[triangles]
        normal = normals(skin.mean(1))
        area = np.sum((skin - np.roll(skin, 1, axis=1)) ** 2, axis=(1, 2)) * 0.02

        def evaluate(values):
            check()
            points[moving] = reference + np.einsum(
                "ijk,ik->ij", tangent, values.reshape(-1, 3) * radius
            )
            loss, gradient = _penalty(points[cells], target)
            total = np.array(
                [
                    np.bincount(cells.ravel(), g.ravel(), minlength=len(points))[moving]
                    for g in gradient.transpose(2, 0, 1)
                ]
            ).T
            tri = points[triangles]
            u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            residual = np.minimum(
                np.sum(np.cross(u, v) * normal, axis=1) / area - 1.0, 0.0
            )
            loss += 0.5 * (residual @ residual)
            if np.any(residual):
                gu, gv = np.cross(v, normal), np.cross(normal, u)
                skin_gradient = (
                    np.stack((-gu - gv, gu, gv), axis=1)
                    * (residual / area)[:, None, None]
                )
                total += np.array(
                    [
                        np.bincount(
                            triangles.ravel(), g.ravel(), minlength=len(points)
                        )[moving]
                        for g in skin_gradient.transpose(2, 0, 1)
                    ]
                ).T
            return loss, (np.einsum("ijk,ik->ij", tangent, total) * radius).ravel()

        result = minimize(
            evaluate,
            np.zeros(reference.size),
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=600, ftol=1e-13, gtol=1e-9, maxcor=20),
        )
        evaluate(result.x)
        iterations += result.nit
        project(points)
        if np.all(tet_quality(points[cells]) >= [0.025, 0.08]):
            return iterations
    raise ValueError("Projected front did not meet both Tet floors")
