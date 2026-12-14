"""Place continuous size guides along long chords of deficient Tet4s."""
from itertools import combinations

import numpy as np

from ..reconstruction.tet_topology_repair import _quality_and_volume
from .gmsh_joint_repair import _previous_seed
from .pyramid_free_mesh import _indexed_mesh
from .pyramid_free_provenance import (
    digest,
    read_seed_geometry_provenance,
    validate_seed_source,
)


def deficit_guides(xyz, tet, skin, minimum, maximum, growth, *, only_boundary=True):
    """Clamp three times the shortest edge and avoid subdividing similar lengths.

    By default both endpoints must lie on the skin. Include interior points
    to address thin fans with a shared, distant volume vertex.
    """
    if not (0 < minimum <= maximum and growth > 0 and np.isfinite([minimum, maximum, growth]).all()):
        raise ValueError("Invalid feedback pitch range or growth")
    quality, _ = _quality_and_volume(xyz, tet)
    weak = tet[(quality < [.025, .08]).any(axis=1)]
    surface = np.zeros(len(xyz), bool)
    surface[skin] = True
    i, j = np.array(list(combinations(range(4), 2))).T
    guides = []
    for start in range(0, len(weak), 16384):
        rows = weak[start:start+16384]
        lengths = np.linalg.norm(xyz[rows[:, i]] - xyz[rows[:, j]], axis=2)
        pitch = np.clip(3 * lengths.min(axis=1), minimum, maximum)
        for k, (a, b) in enumerate(zip(i, j)):
            u, v = rows[:, a], rows[:, b]
            keep = lengths[:, k] > 1.4 * pitch
            if only_boundary:
                keep &= surface[u] & surface[v]
            guides.append(np.column_stack((xyz[u[keep]], xyz[v[keep]], pitch[keep],
                                           np.full(keep.sum(), growth))))
    return np.unique(np.vstack(guides), axis=0) if guides else np.empty((0, 8))


def from_checkpoint(gmsh, source, directory, band, growth):
    """Read a published, source-bound original mesh only to suggest refinement."""
    path, saved = _previous_seed(directory, digest(source))
    if read_seed_geometry_provenance(path) is not None or digest(path) != saved["sha256"]:
        raise ValueError("Expected the original, unchanged feedback seed")
    validate_seed_source(path, source)
    gmsh.clear()
    gmsh.open(str(path))
    model = gmsh.model
    solid, = model.getEntities(3)
    xyz, blocks = _indexed_mesh(model)
    skin = np.vstack([rows for (d, _), rows in blocks.items() if d == 2])
    profiles = deficit_guides(xyz, blocks[solid], skin, *band, min(.8, growth))
    if digest(path) != saved["sha256"]:
        raise ValueError("Feedback seed changed during sizing")
    gmsh.clear()
    return profiles, {"seed_sha256": saved["sha256"], "pitch_mm": list(band),
                      "guides": len(profiles), "recipe": "weak-boundary-chords-v1"}
