"""Improve a fixed-boundary Tet4 fill by relocating interior vertex stars."""
import numpy as np

from ..reconstruction.mesh_complex import TetComplex
from ..reconstruction.tet_optimizer import repair_interior_stars


def repair_tet_stars(mesh, minimum_sj, minimum_sicn):
    """Modify only volume-classified nodes in a tet-only, surface-constrained region."""
    tags, coords, _ = mesh.getNodes()
    order = np.argsort(tags)
    ids = np.asarray(tags)[order]
    xyz = np.asarray(coords).reshape(-1, 3)[order]
    _, flat = mesh.getElementsByType(4)
    if not len(flat):
        return {"below_before": 0, "stars_tried": 0, "nodes_relocated": 0}
    cells = np.searchsorted(ids, flat).reshape(-1, 4)
    if (len(np.unique(ids)) != len(ids) or np.any(cells >= len(ids))
            or not np.array_equal(ids[cells].ravel(), flat)):
        raise ValueError("Invalid Tet4 node tags")
    interior, _, _ = mesh.getNodes(3, -1)
    locked = np.setdiff1d(np.unique(cells), np.flatnonzero(np.isin(ids, interior)))
    complex_ = TetComplex(xyz, cells, locked_vertices=locked, allow_tangled=True)
    report = {}
    repair_interior_stars(complex_, np.array((minimum_sj, minimum_sicn)), report=report)
    for change in report["changes"]:
        node = change["node"]
        mesh.setNode(int(ids[node]), complex_.points[node], [])
    return dict(below_before=report["below_before"], stars_tried=report["single_trials"],
                nodes_relocated=len(report["changes"]))
