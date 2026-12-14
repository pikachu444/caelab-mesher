"""Improve a fixed-boundary Tet4 fill by relocating interior vertex stars."""
import numpy as np

from ..reconstruction.tet_seed_smoothing import _star_position, tet_quality


def repair_tet_stars(mesh, minimum_sj, minimum_sicn):
    """Modify only volume-classified nodes in a tet-only, surface-constrained region."""
    tags, coords, _ = mesh.getNodes()
    order = np.argsort(tags)
    ids = np.asarray(tags)[order]
    xyz = np.asarray(coords).reshape(-1, 3)[order]
    _, flat = mesh.getElementsByType(4)
    cells = np.searchsorted(ids, flat).reshape(-1, 4)
    floors = np.array((minimum_sj, minimum_sicn))
    bad = []
    severity = []
    weights = np.where(floors > 0, floors, 1.)
    for first in range(0, len(cells), 16384):
        values = tet_quality(xyz[cells[first:first + 16384]])
        deficient = np.flatnonzero(np.any((values < floors) | (values <= 0), axis=1))
        bad.extend(first + deficient)
        severity.extend((values[deficient] / weights).min(axis=1))
    stats = {"below_before": len(bad), "stars_tried": 0, "nodes_relocated": 0}
    if not bad:
        return stats
    interior, _, _ = mesh.getNodes(3, -1)
    free = np.intersect1d(np.unique(cells[bad]), np.searchsorted(ids, interior))
    if len(free) > 32:
        # Give the worst deficient stars priority independently of mesh numbering.
        rank = np.full(len(ids), np.inf)
        for corner in range(4):
            np.minimum.at(rank, cells[bad, corner], severity)
        x, y, z = xyz[free].T
        free = free[np.lexsort((z, y, x, rank[free]))[:32]]
    nearby = cells[np.isin(cells, free).any(axis=1)]
    for node in free:
        incident = nearby[np.any(nearby == node, axis=1)]
        patch = xyz[incident]
        if np.all(tet_quality(patch) > floors):
            continue
        stats["stars_tried"] += 1
        position = _star_position(patch, incident == node, floors)
        if position is not None:
            mesh.setNode(int(ids[node]), position, [])
            xyz[node] = position
            stats["nodes_relocated"] += 1
    return stats
