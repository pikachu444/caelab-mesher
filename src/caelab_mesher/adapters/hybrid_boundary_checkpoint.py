"""Persist only complete assembly skins; these are never mesh candidates."""

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import numpy as np

from .hybrid_hex_core_geometry import require
from .hybrid_boundary_sizing import collapsed_pole


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _geometry(gmsh):
    return {"entities": [list(entity) for entity in gmsh.model.getEntities()],
            "solids": {str(tag): {"volume": gmsh.model.occ.getMass(3, tag),
                                   "bbox": list(gmsh.model.occ.getBoundingBox(3, tag)),
                                   "faces": sorted(abs(face) for dim, face in
                                       gmsh.model.getBoundary([(3, tag)], oriented=False))}
                       for _, tag in gmsh.model.getEntities(3)}}


def _mesh(gmsh, dimension):
    # The completed 2D mesh must cover every original surface. Full manifold,
    # faceted-volume and solid quality checks still run in read_solid_skin.
    faces = {}
    digest = hashlib.sha256()
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    digest.update(tags.tobytes())
    expected = 2 if dimension == 2 else 1
    for _, tag in gmsh.model.getEntities(dimension):
        kinds, identifiers, connectivity = gmsh.model.mesh.getElements(dimension, tag)
        if dimension == 1 and not len(kinds):
            pole = collapsed_pole(gmsh, tag)
            if pole is not None:
                point_nodes = gmsh.model.mesh.getNodes(0, pole["vertex"])[0]
                interior = gmsh.model.mesh.getNodes(1, tag)[0]
                require(len(point_nodes) == 1 and not len(interior),
                        f"Collapsed CAD curve {tag} has inconsistent native node ownership.")
                faces[str(tag)] = 0
                continue
        require(tuple(kinds) == (expected,) and len(identifiers[0]) > 0,
                f"Boundary checkpoint lacks a complete mesh on CAD entity {dimension}:{tag}.")
        faces[str(tag)] = len(identifiers[0])
        for values in (identifiers[0], connectivity[0]):
            digest.update(values.tobytes())
    return {"nodes": len(tags), "face_triangles" if dimension == 2 else "curve_lines": faces,
            "arrays_sha256": digest.hexdigest()}


class BoundaryCheckpoint:
    """A source/settings-bound cache plus a separate durable progress record."""

    def __init__(self, gmsh, source, request, preparation, *, dimension=2, run=None):
        self.gmsh, self.source = gmsh, Path(source)
        self.dimension = dimension
        self.started = time.monotonic()
        self.signature = {
            "schema_version": 3, "dimension": dimension, "source_sha256": _sha(source),
            "source_suffix": self.source.suffix.lower(),
            "interface_policy": request.get("interface_policy", "conformal"),
            "length_unit": request["length_unit"], "boundary_size": request["boundary_size"],
            "curvature_points": 24,
            "gmsh_version": gmsh.__version__,
            "gmsh_build": gmsh.option.getString("General.BuildInfo"),
            "numeric_policy": request.get("boundary_numeric_policy"),
        }
        if dimension == 2:
            self.signature["surface_algorithm"] = 6
        root = Path(request["boundary_checkpoint_root"])
        key = hashlib.sha256(json.dumps(self.signature, sort_keys=True).encode()).hexdigest()
        self.cache = root / "boundaries" / key
        self.run = run or root / "runs" / str(uuid4())
        self.run.mkdir(parents=True, exist_ok=run is not None)
        self.preparation, self.geometry = preparation, _geometry(gmsh)
        if run is None:
            _write(self.run / "source-map.json", {"signature": self.signature,
                   "preparation": preparation, "geometry": self.geometry})
            gmsh.option.setString("General.LogFileName", str(self.run / "gmsh.log"))
            self.progress("cad_prepared", solids=len(self.geometry["solids"]))

    def progress(self, stage, **details):
        _write(self.run / "progress.json", {"stage": stage,
               "seconds": time.monotonic() - self.started, **details})

    def restore(self, *, previous_uncapped_curves=False):
        expected_signature = self.signature
        if previous_uncapped_curves:
            require(self.dimension == 1, "Only complete curve checkpoints can receive a new sizing policy.")
            expected_signature = {k: v for k, v in self.signature.items() if k != "numeric_policy"}
            expected_signature["schema_version"] = 2
            key = hashlib.sha256(json.dumps(expected_signature, sort_keys=True).encode()).hexdigest()
            cache = self.cache.parent / key
        else:
            cache = self.cache
        for folder in sorted(cache.glob("complete-*")):
            try:
                record = json.loads((folder / "boundary.json").read_text(encoding="utf-8"))
                valid = (record["signature"] == expected_signature
                         and record["preparation"] == self.preparation
                         and record["geometry"] == self.geometry
                         and record["source_sha256"] == _sha(folder / ("source" + self.source.suffix.lower()))
                         and record["mesh_sha256"] == _sha(folder / "skin.msh")
                         and record["coordinates_sha256"] == _sha(folder / "coordinates.npz"))
            except (OSError, ValueError, KeyError):
                continue
            if not valid:
                continue
            self.gmsh.merge(str(folder / "skin.msh"))
            require(_geometry(self.gmsh) == self.geometry,
                    "Restored boundary mesh changed the original CAD entities.")
            require(_mesh(self.gmsh, self.dimension) == record["mesh"],
                    "Restored boundary mesh changed node IDs, coordinates or face ownership.")
            tags, xyz, _ = self.gmsh.model.mesh.getNodes()
            with np.load(folder / "coordinates.npz", allow_pickle=False) as arrays:
                require(np.array_equal(tags, arrays["node_ids"])
                        and xyz.shape == arrays["xyz"].shape
                        and np.all(np.abs(xyz - arrays["xyz"]) <= 8 * np.spacing(np.abs(arrays["xyz"]))),
                        "Restored boundary mesh moved original boundary nodes.")
                if self.dimension == 1:
                    _, _, parameters = self.gmsh.model.mesh.getNodes(1, returnParametricCoord=True)
                    require(parameters.shape == arrays["parameters"].shape
                            and np.all(np.abs(parameters - arrays["parameters"]) <=
                                       8 * np.spacing(np.abs(arrays["parameters"]))),
                            "Restored curve mesh changed parametric coordinates.")
            self.progress("boundary_restored" if self.dimension == 2 else "curves_restored",
                          checkpoint=str(folder), **record["mesh"])
            return {"reused": True, "dimension": self.dimension, "path": str(folder),
                    "requires_numeric_policy": previous_uncapped_curves, **record["mesh"]}
        return None

    def save(self):
        mesh = _mesh(self.gmsh, self.dimension)
        self.cache.mkdir(parents=True, exist_ok=True)
        destination = self.cache / ("complete-" + str(uuid4()))
        with TemporaryDirectory(prefix=".incomplete-", dir=self.cache) as temporary:
            stage = Path(temporary)
            source = stage / ("source" + self.source.suffix.lower())
            shutil.copyfile(self.source, source)
            require(_sha(source) == self.signature["source_sha256"],
                    "CAD source changed while saving the completed boundary checkpoint.")
            previous = self.gmsh.option.getNumber("Mesh.SaveParametric")
            try:
                self.gmsh.option.setNumber("Mesh.SaveParametric", self.dimension == 1)
                self.gmsh.write(str(stage / "skin.msh"))
            finally:
                self.gmsh.option.setNumber("Mesh.SaveParametric", previous)
            tags, xyz, _ = self.gmsh.model.mesh.getNodes()
            parameters = self.gmsh.model.mesh.getNodes(1, returnParametricCoord=True)[2]
            np.savez(stage / "coordinates.npz", node_ids=tags, xyz=xyz, parameters=parameters)
            record = {"status": "boundary_mesh_only" if self.dimension == 2 else "curve_mesh_only",
                      "signature": self.signature,
                      "preparation": self.preparation, "geometry": self.geometry,
                      "source_sha256": _sha(source), "mesh_sha256": _sha(stage / "skin.msh"),
                      "coordinates_sha256": _sha(stage / "coordinates.npz"),
                      "mesh": mesh}
            _write(stage / "boundary.json", record)
            # Target does not exist: this also works with Windows directory rename.
            stage.rename(destination)
        self.progress("boundary_completed" if self.dimension == 2 else "curves_completed",
                      checkpoint=str(destination), **mesh)
        return {"reused": False, "dimension": self.dimension, "path": str(destination), **mesh}
