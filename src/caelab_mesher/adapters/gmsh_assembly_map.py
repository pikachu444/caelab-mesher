"""Identify Gmsh BREP entities in Netgen's placed-solid traversal.

The kernels run in separate interpreters only at creation. Keep their numeric
evidence bound to the package so indexing on a desktop needs neither SDK.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .pyramid_free_stream import atomic_json, file_digest
from ..reconstruction.worker_limits import arm_worker_limits


NAME = "gmsh-assembly-map.json"
_EDGE_T = np.array([.125, .375, .625, .875])
_FACE_UV = np.array([[.25, .25], [.75, .25], [.25, .75], [.75, .75]])


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _samples(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 3 or not len(a) or a.shape[1:] != (4, 3) or not np.isfinite(a).all():
        raise ValueError("Expected four finite CAD sample points per entity")
    return a


def _same(a, b):
    return np.isclose(a, b, atol=1e-8, rtol=1e-10).all(axis=(-1, -2))


def _match_edges(gmsh, local):
    target = _samples(local)
    points = _samples(list(gmsh.values()))
    # Require a unique match, including on periodic edges. Parameter direction
    # is that of the underlying BREP curve, independent of its use in a wire.
    order = np.argsort(target[:, 0, 0])
    sorted_x = target[order, 0, 0]
    edges = {}
    for tag, xyz in zip(gmsh, points):
        x = xyz[0, 0]
        tol = 1e-8 + 1e-10 * abs(x)
        candidates = order[np.searchsorted(sorted_x, x - tol):np.searchsorted(sorted_x, x + tol, 'right')]
        matches = candidates[_same(target[candidates], xyz)]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous BREP edge for Gmsh curve {tag}")
        edges[int(tag)] = int(matches[0])
    if len(edges) != len(points) or sorted(edges.values()) != list(range(len(target))):
        raise ValueError("Incomplete BREP edge correspondence")
    return edges


def _match_faces(gmsh, local, edges, *, distinguish=None):
    # Keep repeated seam edges in each wire. A shared boundary alone is
    # insufficient evidence, so also verify the underlying surface below.
    owners = {}
    for i, links in enumerate(local):
        owners.setdefault(tuple(sorted(links)), []).append(i)
    faces = {}
    for tag, links in gmsh.items():
        key = tuple(sorted(edges[abs(tag)] for tag in links))
        matches = owners.get(key, [])
        if len(matches) > 1 and distinguish is not None:
            matches = distinguish(str(tag), matches)
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous BREP boundary for Gmsh face {tag}")
        faces[int(tag)] = matches[0]
    if len(faces) != len(gmsh) or sorted(faces.values()) != list(range(len(local))):
        raise ValueError("Incomplete BREP face correspondence")
    if {i for boundary in local for i in boundary} != set(edges.values()):
        raise ValueError("BREP contains an unaccounted edge")
    return faces


def _surface_matches(actual, alternatives, candidates):
    """Compare each possible surface at the same four original (u, v) pairs."""
    if set(alternatives) != {str(i) for i in candidates}:
        raise ValueError("Incomplete surface samples on a shared BREP boundary")
    samples = _samples([alternatives[str(i)] for i in candidates])
    good = _same(_samples([actual]), samples)
    return [i for i, match in zip(candidates, good, strict=True) if match]


def _check_surfaces(gmsh, local, faces):
    actual = _samples([gmsh[str(tag)] for tag in faces])
    expected = _samples(local)
    if len(expected) != len(faces) or not _same(actual, expected[list(faces.values())]).all():
        raise ValueError("Gmsh surface samples differ from the placed BREP")


def _topology(gmsh, samples, links, local_poles, distinguish):
    """Resolve repeated singular edges by their original point and face ownership."""
    poles = {int(k): v for k, v in gmsh.get("poles", {}).items()}
    if not poles and not local_poles:
        edges = _match_edges(gmsh["edges"], samples)
        return _match_faces(gmsh["links"], links, edges, distinguish=distinguish), edges
    if (len(poles) != len(local_poles) or len(set(local_poles)) != len(poles)
            or not set(local_poles) <= set(range(len(samples)))
            or not set(poles) <= set(map(int, gmsh["edges"]))):
        raise ValueError("Inconsistent collapsed CAD pole inventory")
    regular = [i for i in range(len(samples)) if i not in local_poles]
    curves = {k: v for k, v in gmsh["edges"].items() if int(k) not in poles}
    ranked = _match_edges(curves, [samples[i] for i in regular])
    edges = {tag: regular[i] for tag, i in ranked.items()}
    # Resolve face candidates from the physical curves first, keeping seam
    # multiplicities. Recheck every wire with its pole IDs below.
    boundaries = {k: [t for t in row if abs(t) not in poles] for k, row in gmsh["links"].items()}
    wires = [[i for i in row if i not in local_poles] for row in links]
    faces = _match_faces(boundaries, wires, edges, distinguish=distinguish)
    for tag, pole in poles.items():
        point = np.broadcast_to(pole["point"], (4, 3))
        owners = sorted(faces[int(k)] for k, row in gmsh["links"].items() for t in row if abs(t) == tag)
        matches = [i for i in local_poles if _same(point, np.asarray(samples[i]))
                   and sorted(k for k, row in enumerate(links) for t in row if t == i) == owners]
        if (not owners or len(matches) != 1 or matches[0] in edges.values()
                or not _same(point, np.asarray(gmsh["edges"][str(tag)]))):
            raise ValueError("Missing or ambiguous CAD pole")
        edges[tag] = matches[0]
    for tag, i in faces.items():
        if sorted(edges[abs(t)] for t in gmsh["links"][str(tag)]) != sorted(links[i]):
            raise ValueError("Collapsed edge incidence changed")
    return faces, edges


def _check_poles(index, poles):
    """A CAD pole has a unique retained vertex, no line and no private node."""
    entities = {(e["dim"], e["tag"]): e for e in index.entities}
    for key, pole in poles.items():
        tag, vertex = int(key), pole["vertex"]
        point = entities[0, vertex]
        curve = entities[1, tag]
        if (pole["curve"] != tag or curve["bounding_entities"] != [vertex, vertex]
                or curve["bbox"] != pole["curve_bbox"] or point["bbox"] != pole["point"]*2
                or not 0 <= pole["curve_length"] <= pole["minimum_size"]
                or any(b.dimension == 1 and b.entity == tag for b in index.node_blocks + index.element_blocks)):
            raise ValueError("Invalid CAD pole in mixed mesh")
        blocks = [b for b in index.node_blocks if b.dimension == 0 and b.entity == vertex]
        if len(blocks) != 1 or blocks[0].count != 1:
            raise ValueError("Missing CAD pole vertex")
        with index.path.open("rb") as stream:
            stream.seek(blocks[0].offset)
            node, x, y, z = index._unpack(stream, "Qddd")
        if not 1 <= node <= index.nodes or [x, y, z] != pole["point"]:
            raise ValueError("Moved CAD pole vertex")


def _gmsh(source, seed):
    import gmsh

    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        model = gmsh.model
        model.add("original")
        model.occ.importShapes(str(source))
        model.occ.synchronize()

        def incidence():
            if len(model.getEntities(3)) != 1:
                raise ValueError("Expected one placed Gmsh solid")
            return {str(t): [int(e) for _, e in model.getBoundary([(2, t)], combined=False, oriented=True)]
                    for _, t in model.getEntities(2)}

        edges, faces, uv = {}, {}, {}
        for dim, tag in model.getEntities(1) + model.getEntities(2):
            lo, hi = model.getParametrizationBounds(dim, tag)
            params = lo + (hi - lo) * (_EDGE_T if dim == 1 else _FACE_UV)
            samples = model.getValue(dim, tag, params.ravel()).reshape(-1, 3).tolist()
            if dim == 1:
                edges[str(tag)] = samples
            else:
                faces[str(tag)] = samples
                uv[str(tag)] = params.tolist()
        from .hybrid_boundary_sizing import collapsed_pole
        poles = {}
        for key in edges:
            tag = int(key)
            if model.getType(1, tag) == "Unknown":
                evidence = collapsed_pole(gmsh, tag)
                if evidence:
                    poles[key] = evidence
        links = incidence()
        gmsh.clear()
        gmsh.open(str(seed))
        if incidence() != links or set(edges) != {str(t) for _, t in model.getEntities(1)}:
            raise ValueError("Gmsh seed and BREP have different face or curve incidence")
        missing = {k for k in edges if not len(model.mesh.getElementsByType(1, int(k))[0])}
        if missing != set(poles):
            raise ValueError("Gmsh seed does not contain line elements on every physical curve")
        for key, evidence in poles.items():
            vertex = evidence["vertex"]
            ends = model.getBoundary([(1, int(key))], combined=False, oriented=False)
            tags, xyz, _ = model.mesh.getNodes(0, vertex)
            if (ends != [(0, vertex)]*2 or len(tags) != 1 or not np.array_equal(xyz, evidence["point"])
                    or len(model.mesh.getNodes(1, int(key))[0]) or len(model.mesh.getElements(1, int(key))[0])):
                raise ValueError("Gmsh seed does not preserve the collapsed CAD pole")
        return dict(edges=edges, faces=faces, links=links, uv=uv, poles=poles)
    finally:
        gmsh.finalize()


def _netgen(source, gmsh):
    from netgen.occ import OCCGeometry
    from pyngcore import SetNumThreads

    SetNumThreads(1)
    model = OCCGeometry(str(source), dim=3)
    if len(model.solids) != 1:
        raise ValueError("Expected one placed Netgen solid")
    ids = {e: i for i, e in enumerate(model.edges)}
    samples, poles = [], []
    for edge in model.edges:
        lo, hi = edge.parameter_interval
        # Netgen exposes a null 3D curve as an unbounded parameter
        # interval. Evaluating it can terminate the native process.
        if not np.isfinite(hi-lo) or not lo < hi:
            vertices = list(edge.vertices)
            if len(vertices) != 2 or vertices[0] != vertices[1]:
                raise ValueError("Unbounded BREP edge without one collapsed vertex")
            poles.append(len(samples))
            samples.append([tuple(vertices[0].p)]*4)
            continue
        samples.append([tuple(edge.Value(t)) for t in lo + (hi - lo) * _EDGE_T])
    links = [[ids[e] for e in f.edges] for f in model.faces]
    alternatives = {}

    def distinguish(tag, candidates):
        # Two trimmed faces can have exactly the same wire. Preserve evidence
        # for every alternative so reopening can recheck the unique match.
        options = alternatives[tag] = {
            str(i): [tuple(model.faces[i].surf.Value(*p)) for p in gmsh["uv"][tag]]
            for i in candidates
        }
        return _surface_matches(gmsh["faces"][tag], options, candidates)

    faces, edges = _topology(gmsh, samples, links, poles, distinguish)
    surfaces = [None] * len(faces)
    for tag, i in faces.items():
        surface = model.faces[i].surf
        surfaces[i] = [tuple(surface.Value(*p)) for p in gmsh["uv"][str(tag)]]
    _check_surfaces(gmsh["faces"], surfaces, faces)
    return dict(edges=samples, faces=surfaces, links=links, alternatives=alternatives, poles=poles)


def create_map(folder, python):
    from .pyramid_free_package import package_assets, worker_environment
    from ..reconstruction.geometry_runtime import netgen_runtime

    _, report, assets = package_assets(folder)
    source = folder / report["source_cad"]
    seed = folder / report["seed_checkpoint"]
    program, env, _ = netgen_runtime(python=python)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[2]),
                                                      env.get("PYTHONPATH"))))
    cad_env = worker_environment()
    env["CAELAB_MESHER_MEMORY_LIMIT_MIB"] = cad_env["CAELAB_MESHER_MEMORY_LIMIT_MIB"]
    with TemporaryDirectory(dir=folder) as temporary:
        root = Path(temporary)
        for stage, executable, environment in (("gmsh", sys.executable, cad_env), ("netgen", program, env)):
            subprocess.run([executable, "-m", "caelab_mesher.adapters.gmsh_assembly_map",
                            stage, source, seed, root], env=environment, check=True)
        if package_assets(folder)[2] != assets:
            raise ValueError("Assembly assets changed while mapping CAD entities")
        atomic_json(folder / NAME, dict(assets={a.kind: a.sha256 for a in assets},
                                       gmsh=_read(root / "gmsh.json"), netgen=_read(root / "netgen.json")))


def verify_map(folder, hashes, index, *, collapsed=None):
    path = folder / NAME
    if path.resolve().parent != folder:
        raise ValueError("Unexpected assembly map location")
    digest = file_digest(path)
    data = _read(path)
    if data["assets"] != hashes or file_digest(path) != digest:
        raise ValueError("Gmsh assembly mapping or input hashes changed")
    gmsh, local = data["gmsh"], data["netgen"]
    links = {str(e["tag"]): e["bounding_entities"] for e in index.entities if e["dim"] == 2}
    if (links != gmsh["links"] or set(links) != set(gmsh["faces"])
            or {str(e["tag"]) for e in index.entities if e["dim"] == 1} != set(gmsh["edges"])):
        raise ValueError("Mixed MSH changed Gmsh face or curve incidence")
    _check_poles(index, gmsh.get("poles", {}))
    def distinguish(tag, candidates):
        options = local.get("alternatives", {}).get(tag, {})
        return _surface_matches(gmsh["faces"][tag], options, candidates)

    faces, edges = _topology(gmsh, local["edges"], local["links"], local.get("poles", []), distinguish)
    if collapsed is not None:
        collapsed.update({int(k): p["vertex"] for k, p in gmsh.get("poles", {}).items()})
    _check_surfaces(gmsh["faces"], local["faces"], faces)
    return faces, edges, digest


if __name__ == "__main__":
    arm_worker_limits()
    stage, source, seed, root = sys.argv[1:]
    root = Path(root)
    if stage == "gmsh":
        atomic_json(root / "gmsh.json", _gmsh(source, seed))
    elif stage == "netgen":
        atomic_json(root / "netgen.json", _netgen(source, _read(root / "gmsh.json")))
    else:
        raise ValueError("Unexpected mapping stage")
