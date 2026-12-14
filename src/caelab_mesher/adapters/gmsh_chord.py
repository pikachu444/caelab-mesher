"""Identity-preserving CAD chord refinement before surface generation."""
import math


def _sample_chords(model, curve, parameters, xyz):
    """Distance from three interior CAD samples to each finite mesh segment."""
    import numpy as np

    t = parameters[:-1, None] + np.diff(parameters)[:, None] * np.array([.25, .5, .75])
    samples = model.getValue(1, curve, t.ravel()).reshape(-1, 3, 3)
    direction = np.diff(xyz, axis=0)
    squared = (direction**2).sum(axis=1)
    if not np.all(squared > 0):
        raise ValueError("Cannot refine a collapsed Line2")
    delta = samples - xyz[:-1, None]
    fraction = np.einsum('ijk,ik->ij', delta, direction) / squared[:, None]
    error = np.linalg.norm(delta - np.clip(fraction, 0, 1)[:, :, None] * direction[:, None], axis=2)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite curve error")
    return error.max(axis=1)


def refine_worst_curve(model, target, check):
    """On a disposable model, refine one wire and require all its empty faces."""
    import numpy as np

    if not math.isfinite(target) or target <= 0:
        raise ValueError("A positive finite chord target is required")
    mesh = model.mesh
    if any(len(ids) for ids in mesh.getElements(3)[1]):
        raise ValueError("Cannot refine underneath a volume")
    worst, selected = target, None
    for _, curve in model.getEntities(1):
        check()
        faces = sorted(set(map(int, model.getAdjacencies(1, curve)[0])))
        if not faces or any(len(mesh.getElementsByType(2, face)[0]) for face in faces):
            continue
        line_ids, flat = mesh.getElementsByType(1, curve)
        if not len(line_ids):
            continue
        tags, coords, params = mesh.getNodes(1, curve)
        if len(tags) != len(params) or len(line_ids) != len(tags) + 1:
            raise ValueError("Incomplete parametric Line2 chain")
        order = np.argsort(params)
        endpoints = model.getBoundary([(1, curve)], combined=False, oriented=False)
        if len(endpoints) != 2:
            raise ValueError("Expected two curve endpoints, possibly coincident")
        ends = [mesh.getNodes(0, vertex) for _, vertex in endpoints]
        if any(len(end[0]) != 1 for end in ends):
            raise ValueError("Missing CAD vertex")
        chain = np.concatenate([ends[0][0], tags[order], ends[1][0]])
        xyz = np.vstack([ends[0][1], coords.reshape(-1, 3)[order], ends[1][1]])
        low, high = model.getParametrizationBounds(1, curve)
        u = np.concatenate([low, params[order], high])
        if not np.all(np.diff(u) > 0):
            raise ValueError("Invalid intrinsic curve order")
        edges = flat.reshape(-1, 2)
        permutation = np.argsort(edges[:, 0])
        positions = np.searchsorted(edges[permutation, 0], chain[:-1])
        if (np.any(positions == len(edges)) or
                not np.array_equal(edges[permutation[positions]], np.column_stack((chain[:-1], chain[1:])))):
            raise ValueError("Line2 direction or connectivity disagrees with CAD parameters")
        errors = _sample_chords(model, curve, u, xyz)
        if errors.max() > worst:
            worst = float(errors.max())
            selected = curve, faces, chain, xyz, u, line_ids[permutation[positions]], errors
    if selected is None:
        raise ValueError("No eligible empty-face curve exceeds the sampled chord target")
    curve, faces, chain, xyz, u, lines, errors = selected
    original = chain.copy(), xyz.copy(), u.copy(), lines.copy()
    next_node, next_line = int(mesh.getMaxNodeTag()) + 1, int(mesh.getMaxElementTag()) + 1
    for _ in range(12):
        check()
        split = np.flatnonzero(errors > target)
        if not len(split):
            break
        if len(chain) - len(original[0]) + len(split) > 256:
            raise ValueError("Curve insertion budget exhausted")
        mid = u[split] + .5 * (u[split+1] - u[split])
        new = model.getValue(1, curve, mid).reshape(-1, 3)
        chain = np.insert(chain, split + 1, np.arange(next_node, next_node + len(split)))
        xyz = np.insert(xyz, split + 1, new, axis=0)
        u = np.insert(u, split + 1, mid)
        lines = np.insert(lines, split + 1, np.arange(next_line, next_line + len(split)))
        next_node += len(split)
        next_line += len(split)
        errors = _sample_chords(model, curve, u, xyz)
    if errors.max() > target or not np.all(np.diff(u) > 0):
        raise ValueError("Failed to reach sampled chord target on a strict parameter chain")
    at = np.searchsorted(u, original[2])
    if not all(np.array_equal(a, b) for a, b in zip(
            (chain[at], xyz[at], u[at], lines[at[:-1]]), original)):
        raise ValueError("Refinement lost an original node, parameter or leading segment ID")
    edges = np.column_stack((chain[:-1], chain[1:])).ravel()
    mesh.clear([(1, curve)])
    mesh.addNodes(1, curve, chain[1:-1], xyz[1:-1].ravel(), u[1:-1])
    mesh.addElementsByType(curve, 1, lines, edges)
    observed = (*mesh.getNodes(1, curve), *mesh.getElementsByType(1, curve))
    expected = (chain[1:-1], xyz[1:-1].ravel(), u[1:-1], lines, edges)
    if not all(np.array_equal(a, b) for a, b in zip(observed, expected)):
        raise ValueError("Native refinement did not retain the requested chain")
    return dict(curve=int(curve), incident_faces=faces, added_nodes=len(chain)-len(original[0]),
                target_mm=target, sampled_before_mm=worst, sampled_after_mm=float(errors.max()))
def retry_chord_seed(gmsh, source, deadline):
    """Rebuild an invalid default CAD seed with a chord-controlled wire and HXT."""
    from time import monotonic
    from .gmsh_joint_repair import _load

    def check():
        if monotonic() >= deadline:
            raise TimeoutError("Surface retry budget expired")

    check()
    h = gmsh.option.getNumber("Mesh.MeshSizeMax")
    model = _load(gmsh, source)
    options = dict(MeshSizeMax=h, MeshSizeMin=0, MeshSizeFromCurvature=12,
                   Algorithm=6, Algorithm3D=10, Optimize=1, OptimizeNetgen=0, Renumber=0)
    for name, value in options.items():
        gmsh.option.setNumber("Mesh." + name, value)
    model.mesh.generate(1)
    refinement = refine_worst_curve(model, min(.02, h / 1000.), check)
    check()
    model.mesh.generate(2)
    check()
    previous = {key: gmsh.option.getNumber(key) for key in ("Mesh.MeshOnlyEmpty", "Mesh.MeshOnlyVisible")}
    try:
        for key in previous:
            gmsh.option.setNumber(key, 1)
        model.setVisibility(model.getEntities(), 0, recursive=False)
        model.setVisibility(model.getEntities(3), 1, recursive=False)
        model.mesh.generate(3)
    finally:
        model.setVisibility(model.getEntities(), 1, recursive=False)
        for key, value in previous.items():
            gmsh.option.setNumber(key, value)
    return dict(options, refinement=refinement)
