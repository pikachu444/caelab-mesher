"""Independent OCC fixtures and fresh-process Section 3 measurements."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from importlib.metadata import version

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist
from scipy.stats import qmc

SEED = 1706
FAMILIES = ("loft", "sheet", "shell", "manifold", "channel", "block", "split",
            "tjunction", "ribbed_housing")
SHEETS = {"sheet", "tjunction"}


def vectors(seed=SEED):
    yield "low", [0.]*4
    yield "interior", [.5]*4
    yield "high", [1.]*4
    for index, vector in enumerate(qmc.Sobol(4, scramble=True, seed=seed).random_base2(3)):
        yield f"hold{index}", vector.tolist()


def parameters(name, vector):
    first, second, third, fourth = vector
    if name == "loft":
        return dict(twist=first*5*math.pi/6, taper=.45+1.15*second, offset=.35*third,
                    sections=3+round(4*fourth))
    if name in ("sheet", "shell"):
        return dict(thickness=.002+.078*first, modulation=.6*second, curvature=.5+third)
    if name == "manifold":
        return dict(regions=2+round(2*first), angle=(1, 5, 30)[round(2*second)],
                    fillet=.003+.077*third, bore=.005+.045*fourth)
    if name == "channel":
        return dict(ratio=20+230*first, aspect=1+11*second, bend=.3+third)
    if name in ("block", "split"):
        return dict(shear=.1+.7*first, twist=second*math.pi/3, length=1+11*third)
    if name == "tjunction":
        return dict(panels=3, width=.8+.4*first, height=.3+.25*second,
                    angle=math.radians(60+30*third), offset=.35+.3*fourth)
    if name == "ribbed_housing":
        return dict(wall=.08+.04*first, fillet=.05+.04*second,
                    bore=.045+.025*third, depth=.24+.16*fourth)
    raise ValueError(name)


def _loft(occ, name, spec):
    section = np.array([[-.5, -.4, 0], [.5, -.4, 0], [.5, .4, 0], [-.5, .4, 0]])
    length = spec.get("length", 2.)
    shift = spec.get("offset", spec.get("shear", 0.)*length)
    wires = []
    for level in np.linspace(0, 1, spec.get("sections", 2)):
        points = Rotation.from_rotvec([0, 0, spec["twist"]*level]).apply(section)
        points *= 1+level*(spec.get("taper", 1.)-1)
        points += level*np.array([shift, 0, length])
        tags = [occ.addPoint(*point) for point in points]
        wires.append(occ.addWire([occ.addLine(start, end) for start, end in zip(tags, tags[1:]+tags[:1])]))
    solids = occ.addThruSections(wires, makeSolid=True, makeRuled=name != "loft")
    if name == "split":
        trace = occ.addLine(occ.addPoint(0, -.4, 0), occ.addPoint(0, .4, 0))
        occ.fragment(solids, [(1, trace)])


def _shell(occ, name, spec):
    nets = []
    for side in ([0] if name == "sheet" else [0, 1]):
        net = []
        for row in range(3):
            for col in range(3):
                height = .04*((col-1)**2+spec["curvature"]*(row-1)**2)
                height += side*spec["thickness"]*(1+spec["modulation"]*(col-1))
                net.append(occ.addPoint(.2*(col-1), .2*(row-1), height))
        nets.append(np.array(net).reshape(3, 3))
    faces = [occ.addBSplineSurface(net.ravel(), 3, degreeU=2, degreeV=2) for net in nets]
    if name == "shell":
        for turn in range(4):
            tags = np.concatenate([np.rot90(net, turn)[0] for net in nets])
            faces.append(occ.addBSplineSurface(tags, 3, degreeU=2, degreeV=1))
        occ.addVolume([occ.addSurfaceLoop(faces, sewing=True)])


def _manifold(occ, spec):
    radius = spec["fillet"]
    points = [(0, 0), (1-radius, 0), (1, radius), (1, 1), (0, 1)]
    tags = [occ.addPoint(*point, 0) for point in points]
    center = occ.addPoint(1-radius, radius, 0)
    edges = [occ.addCircleArc(start, center, end) if index == 1 else occ.addLine(start, end)
             for index, (start, end) in enumerate(zip(tags, tags[1:]+tags[:1]))]
    face = occ.addPlaneSurface([occ.addCurveLoop(edges)])
    solid = [item for item in occ.extrude([(2, face)], 0, 0, .3) if item[0] == 3]
    bore = occ.addCylinder(.15, .85, -.1, 0, 0, .5, spec["bore"])
    solid, _ = occ.cut(solid, [(3, bore)])
    cuts = []
    for angle in np.linspace(spec["angle"], 65, spec["regions"]-1):
        direction = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
        edge = occ.addLine(occ.addPoint(0, 0, 0), occ.addPoint(*(direction/max(direction)), 0))
        cuts.extend(item for item in occ.extrude([(1, edge)], 0, 0, .3) if item[0] == 2)
    occ.fragment(solid, cuts)


def _channel(occ, spec):
    width = spec["aspect"]
    radius = spec["ratio"]*(2*width/(1+width))/spec["bend"]
    face = occ.addRectangle(radius-.5, -width/2, 0, 1, width)
    occ.revolve([(2, face)], 0, 0, 0, 0, 1, 0, spec["bend"])


def _tjunction(occ, spec, scale):
    """A folded web and both sides of the plate share one CAD edge."""
    a, b = (occ.addPoint(0, y*scale, 0) for y in (0, spec["width"]))
    seam = occ.addLine(a, b)
    angle = spec["angle"]
    for x, z in ((-spec["offset"], 0), (1-spec["offset"], 0),
                 (spec["height"]*math.cos(angle), spec["height"]*math.sin(angle))):
        c, d = (occ.addPoint(x*scale, y*scale, z*scale) for y in (spec["width"], 0))
        loop = occ.addCurveLoop([seam, occ.addLine(b, c), occ.addLine(c, d), occ.addLine(d, a)])
        occ.addPlaneSurface([loop])


def _ribbed_housing(occ, spec, scale):
    """Extruded open housing, with a bored mounting foot and a tangent root blend."""
    t, r = spec["wall"], spec["fillet"]
    outline = [(0, 0), (1.3, 0), (1.3, .23), (1+r, .23), (1, .23+r),
               (1, .55), (1-t, .55), (1-t, t), (.5+t/2, t), (.5+t/2, .32),
               (.5-t/2, .32), (.5-t/2, t), (t, t), (t, .55), (0, .55)]
    points = [occ.addPoint(x*scale, y*scale, 0) for x, y in outline]
    center = occ.addPoint((1+r)*scale, (.23+r)*scale, 0)
    edges = [occ.addCircleArc(a, center, b) if i == 3 else occ.addLine(a, b)
             for i, (a, b) in enumerate(zip(points, points[1:]+points[:1]))]
    hole = occ.addCircle(1.15*scale, .115*scale, 0, spec["bore"]*scale)
    face = occ.addPlaneSurface([occ.addCurveLoop(edges), occ.addCurveLoop([hole])])
    occ.extrude([(2, face)], 0, 0, spec["depth"]*scale)


def _wall_probes(spec, scale=1., rotation=None, shift=(0, 0, 0)):
    """Cross each upright well away from roots, cut ends and curved carriers."""
    t, depth = spec["wall"], spec["depth"]
    points = np.array([[[x, y, depth*z], [x+t, y, depth*z]] for x, y, z in (
        (0, .373, .417), (.5-t/2, .217, .531), (1-t, .429, .613))])
    if rotation is not None:
        axis = np.asarray(rotation[:3])
        points = points @ Rotation.from_rotvec(rotation[3]*axis/np.linalg.norm(axis)).as_matrix().T
    return (scale*(points+shift)).tolist()


def generate(path, name, spec, scale=1., rotation=None, shift=(0, 0, 0)):
    import gmsh
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        model = gmsh.model
        model.add("fixture")
        occ = model.occ
        if name in ("loft", "block", "split"):
            _loft(occ, name, spec)
        elif name in ("sheet", "shell"):
            _shell(occ, name, spec)
        elif name == "manifold":
            _manifold(occ, spec)
        elif name == "channel":
            _channel(occ, spec)
        elif name == "tjunction":
            _tjunction(occ, spec, scale)
        elif name == "ribbed_housing":
            _ribbed_housing(occ, spec, scale)
        else:
            raise ValueError(name)
        occ.synchronize()
        dimension = 2 if name in SHEETS else 3
        entities = model.getEntities(dimension)
        if len(entities) != spec.get("regions", spec.get("panels", 1)):
            raise ValueError(f"Unexpected region count: {entities}")
        if dimension == 3:
            unused = [(2, face) for _, face in model.getEntities(2) if not len(model.getAdjacencies(2, face)[0])]
            occ.remove(unused, recursive=True)
            occ.synchronize()
        # Construct the new fixtures at scale. OCC's general affine dilation
        # rewrites analytic lines/planes as splines and changes their chart.
        if scale != 1 and name not in ("tjunction", "ribbed_housing"):
            occ.dilate(entities, 0, 0, 0, scale, scale, scale)
        if rotation is not None:
            occ.rotate(entities, 0, 0, 0, *rotation)
        if any(shift):
            occ.translate(entities, *(scale*np.asarray(shift)))
        occ.synchronize()
        gmsh.write(str(path))
        vertices = [model.getValue(0, tag, []) for _, tag in model.getEntities(0)]
        return {"dimension": dimension, "regions": len(entities) if dimension == 3 else 0,
                "length": float(pdist(vertices).max()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "incidence": {str(tag): [int(face) for _, face in model.getBoundary([(dimension, tag)], combined=False)]
                              for _, tag in entities}}
    finally:
        gmsh.finalize()


def _intervals(path, name, spec, probes=()):
    if name not in ("shell", "channel", "ribbed_housing"):
        return (), 0
    import gmsh
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        lengths = {tag: gmsh.model.occ.getMass(1, tag) for _, tag in gmsh.model.getEntities(1)}
        if name == "shell":
            return tuple(sorted(lengths, key=lengths.get)[:4]), 3
        if name == "ribbed_housing":
            thickness = np.linalg.norm(np.subtract(*probes[0]))
            return tuple(tag for tag, length in lengths.items()
                         if gmsh.model.getType(1, tag) == "Line"
                         and np.isclose(length, thickness, atol=0, rtol=1e-7)), 3
        return tuple(tag for tag, length in lengths.items() if np.isclose(length, min(lengths.values()))), 4
    finally:
        gmsh.finalize()


def _junction_audit(data, panels, order):
    """Compare each panel's actual edge uses with the serialized Line2/3 chain."""
    boundaries = {e["tag"]: set(map(abs, e["boundary_tags"])) for e in data["entities"]
                  if e["dimension"] == 2}
    if len(boundaries) != panels:
        raise ValueError("Missing junction panel")
    seam, = set.intersection(*boundaries.values())
    line, = [b for b in data["blocks"] if b["dimension"] == 1 and b["entity_tag"] == seam]
    edges = {tuple(sorted(row[:2])): row[2:] for row in line["connectivity"]}
    ids = {i for row in line["connectivity"] for i in row}
    if (line["order"] != order or len(edges) != len(line["ids"])
            or len(ids) != order*len(edges)+1):
        raise ValueError("Invalid shared line inventory")
    points = np.asarray(data["nodes"]["coordinates"])
    coordinates = dict(zip(data["nodes"]["ids"], points, strict=True))
    degrees = Counter(node for edge in edges for node in edge)
    start, end = (coordinates[node] for node, n in degrees.items() if n == 1)
    length = np.linalg.norm(end-start)
    order_along_seam = sorted(degrees, key=lambda node: (coordinates[node]-start) @ (end-start))
    if {tuple(sorted(pair)) for pair in zip(order_along_seam, order_along_seam[1:])} != set(edges):
        raise ValueError("Interrupted junction trace")
    if cKDTree(points).query_pairs(length*1e-10):
        raise ValueError("Duplicate coincident sheet nodes")
    uses = {tag: Counter() for tag in boundaries}
    nodes = {tag: set() for tag in boundaries}
    for block in data["blocks"]:
        if block["dimension"] != 2:
            continue
        tag = block["entity_tag"]
        n = {2: 3, 9: 3, 3: 4, 16: 4}[block["element_type"]]
        for row in block["connectivity"]:
            nodes[tag].update(row)
            for i in range(n):
                edge = tuple(sorted((row[i], row[(i+1) % n])))
                if edge in edges:
                    if row[n+i:n+i+1] != edges[edge]:
                        raise ValueError("Nonconformal junction midside")
                    uses[tag][edge] += 1
    if (any(counts != Counter(edges.keys()) for counts in uses.values())
            or any(left & right != ids for left, right in combinations(nodes.values(), 2))):
        raise ValueError("Panel gap or incorrect junction incidence")
    return dict(panels=panels, seam=seam, intervals=len(edges), nodes=len(ids))


def _wall_intervals(data, probes):
    """Count corner-mesh cell crossings through the wall, rib and opposite wall.

    Each interior crossing must have two owners of the same face, and only
    the probe endpoints may hit the skin. Split quads on the same diagonal
    from either owner. These are discrete samples, not a whole-wall proof.
    """
    from caelab_mesher.adapters.gmsh_quality import FAMILIES
    nodes = dict(zip(data["nodes"]["ids"], data["nodes"]["coordinates"], strict=True))
    hits = [dict() for _ in probes]
    tol = 1e-8
    for block in data["blocks"]:
        if block["dimension"] != 3:
            continue
        faces = FAMILIES[block["element_type"]][1]
        n = 1+max(map(max, faces))
        cells = np.array([row[:n] for row in block["connectivity"]])
        xyz = np.array([[nodes[i] for i in row] for row in cells])
        low, high = xyz.min(axis=1), xyz.max(axis=1)
        for (a, b), crossings in zip(np.asarray(probes), hits, strict=True):
            width = np.linalg.norm(b-a)
            direction = (b-a)/width
            bounds = (low <= np.maximum(a, b)+tol*width) & (high >= np.minimum(a, b)-tol*width)
            for cell in cells[bounds.all(axis=1)]:
                for face in faces:
                    ring = cell[list(face)]
                    ring = np.roll(ring, -ring.argmin())
                    key = tuple(sorted(ring))
                    if key in crossings:
                        crossings[key][1] += 1
                        continue
                    points = (np.array([nodes[i] for i in ring])-a)/width
                    for j in range(1, len(points)-1):
                        u, v = points[[j, j+1]]-points[0]
                        system = np.column_stack((direction, -u, -v))
                        if abs(np.linalg.det(system)) < 1e-14:
                            continue
                        t, p, q = np.linalg.solve(system, points[0])
                        if -tol <= t <= 1+tol and min(p, q, 1-p-q) >= -tol:
                            crossings[key] = [t, 1]
                            break
    counts = []
    for crossings in hits:
        events = sorted(crossings.values())
        if (len(events) < 2 or abs(events[0][0]) > tol or abs(events[-1][0]-1) > tol
                or [owners for _, owners in events] != [1]+[2]*(len(events)-2)+[1]
                or np.min(np.diff([t for t, _ in events])) <= tol):
            raise ValueError("Incomplete or ambiguous wall crossing")
        counts.append(len(events)-1)
    return counts


def observe(job):
    from caelab_mesher.adapters.msh_writer import read_msh_package
    from caelab_mesher.pipeline import MeshRequest, Sizing, mesh
    from caelab_mesher.reconstruction.mesh_controls import EdgeDivisionControl, MeshControls
    from caelab_mesher.reports import reopen_report
    path = Path(job["path"])
    edges, minimum = _intervals(path, job["name"], job["spec"], job.get("probes"))
    controls = MeshControls(edge_divisions=(EdgeDivisionControl(edges, minimum),)) if edges else None
    dimension = job["dimension"]
    request = MeshRequest(path, Path(job["output"]), declared_unit="mm", dimension=dimension,
                          strategy=job["strategy"], order=job["order"], sizing=Sizing(job["size"], .01),
                          msh_version=job["msh"], calculix=dimension == 3, seed=SEED, controls=controls,
                          allow_pyramids=job.get("allow_pyramids", False))
    start = time.perf_counter()
    result = mesh(request)
    if not reopen_report(request.output, verify_assets=True).accepted:
        raise ValueError("Reopen rejected assets")
    elapsed = time.perf_counter()-start
    summary = json.loads(result.report_path.read_text(encoding="utf8"))["summary"]
    data = read_msh_package(result.mesh_path)
    cells = sum(len(block["ids"]) for block in data["blocks"] if block["dimension"] == dimension)
    lines = {block["entity_tag"]: len(block["ids"]) for block in data["blocks"] if block["dimension"] == 1}
    intervals = {edge: lines[edge] for edge in edges}
    checks = [summary]+([summary["calculix"]] if dimension == 3 else [])
    quality = [record for check in checks for group in check["quality"].values() for record in group.values()]
    minima = {metric: min(record[metric]["minimum"] for record in quality)
              for metric in ("sj", "sicn", "distortion", "det_over_h_dim")}
    error = max(record["relative_measure_error"] for record in quality)
    residual = max(check["max_carrier_residual_over_h"] for check in checks)
    deviation = max(check["max_sampled_deviation_over_h"] for check in checks)
    hybrid = summary.get("hybrid", {})
    fraction = hybrid.get("hex_volume_fraction", 0.) if dimension == 3 else None
    misses = [check["missed_benchmark_targets"] for check in checks]
    topology = summary["topology"]
    expected = job["spec"].get("regions", 1) if dimension == 3 else 0
    euler = sorted(topology["euler"]["regions"].values())
    expected_euler = [1]*expected
    if job["name"] in ("manifold", "ribbed_housing"):
        expected_euler[0] = 0
    gates = {"quality": minima["sj"] >= .025 and minima["sicn"] >= .025,
             "percentiles": not any(misses), "measure": error <= .005, "carrier": residual <= 1e-7,
             "deviation_sample": deviation <= .01, "orientation": minima["det_over_h_dim"] > 0,
             "distortion": minima["distortion"] >= .10,
             "incidence": euler == expected_euler and topology["regions"] == expected
                          and topology["interfaces"] == max(0, expected-1),
             "intervals": not minimum or (len(edges) >= 4 and min(intervals.values()) >= minimum)}
    if job["name"] in ("block", "split") and job["strategy"] == "hex-dominant":
        gates["hex"] = fraction >= .90
    extra = {}
    try:
        if job["name"] == "tjunction":
            extra["junction"] = _junction_audit(data, job["spec"]["panels"], job["order"])
            family = "tri" if job["strategy"] == "tri" else "quad"
            gates["panels"] = (set(topology["euler"]["surfaces"].values()) == {1}
                               and any(key.startswith(family) for key in summary["quality"]))
        if job["name"] == "ribbed_housing":
            extra["wall_crossings"] = _wall_intervals(data, job["probes"])
            gates["wall"] = len(edges) == 6 and min(extra["wall_crossings"]) >= minimum
    except ValueError as exc:
        gates["nonbulk"] = False
        extra["audit_error"] = str(exc)
    return dict(seconds=elapsed, cells=cells, counts=summary["counts"], minima=minima, hex=fraction,
                fallback=hybrid.get("fallback_reasons", {}), methods=hybrid.get("region_strategies", {}),
                misses=misses, intervals=intervals,
                topology=topology, quality=summary["quality"], measure=error, carrier=residual,
                deviation=deviation, failed=[key for key, passed in gates.items() if not passed], **extra)


def _worker(job):
    try:
        result = observe(job)
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}", "failed": ["generation/verification"]}
    print(json.dumps(result, allow_nan=False))


def _job(path, name, spec, strategy, order, size=.15, msh="4.1", suffix="", transform=None):
    job = dict(path=str(path), name=name, spec=spec, strategy=strategy, order=order, size=size, msh=msh,
               dimension=2 if name in SHEETS else 3,
               output=str(path.parent/f"{path.stem}-{strategy}-{order}-{msh}{suffix}"))
    if name == "ribbed_housing":
        job["probes"] = _wall_probes(spec, **(transform or {}))
    return job


def _windows_snapshot():
    import ctypes as api
    from ctypes import wintypes as win

    class Entry(api.Structure):
        _fields_ = [("size", win.DWORD), ("usage", win.DWORD), ("pid", win.DWORD),
                    ("heap", api.c_size_t), ("module", win.DWORD), ("threads", win.DWORD),
                    ("parent", win.DWORD), ("priority", win.LONG), ("flags", win.DWORD),
                    ("exe", win.WCHAR*260)]

    class Memory(api.Structure):
        _fields_ = [("size", win.DWORD), ("faults", win.DWORD), ("peak", api.c_size_t),
                    ("rss", api.c_size_t), ("other", api.c_size_t*6)]

    kernel = api.WinDLL("kernel32", use_last_error=True)
    memory_info = api.WinDLL("psapi").GetProcessMemoryInfo
    kernel.CreateToolhelp32Snapshot.restype = kernel.OpenProcess.restype = win.HANDLE
    snapshot = win.HANDLE(kernel.CreateToolhelp32Snapshot(2, 0))
    entry = Entry(api.sizeof(Entry))
    parents = {}
    try:
        valid = kernel.Process32FirstW(snapshot, api.byref(entry))
        while valid:
            parents[entry.pid] = entry.parent
            valid = kernel.Process32NextW(snapshot, api.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)

    def rss(pid):
        handle = win.HANDLE(kernel.OpenProcess(0x410, False, pid))
        if not handle:
            return 0
        try:
            memory = Memory()
            return memory.rss if memory_info(handle, api.byref(memory), api.sizeof(memory)) else 0
        finally:
            kernel.CloseHandle(handle)
    return parents, rss


def _linux_snapshot():
    parents, sizes = {}, {}
    for status in Path("/proc").glob("[0-9]*/status"):
        try:
            fields = dict(line.split(":", 1) for line in status.read_text(errors="replace").splitlines() if ":" in line)
            pid = int(status.parent.name)
            parents[pid] = int(fields["PPid"])
            sizes[pid] = int(fields.get("VmRSS", "0").split()[0])*1024
        except (OSError, KeyError):
            continue
    return parents, lambda pid: sizes.get(pid, 0)


def _sample(root):
    parents, rss = _windows_snapshot() if os.name == "nt" else _linux_snapshot()
    tree = {root}
    while children := {pid for pid, parent in parents.items() if parent in tree}-tree:
        tree.update(children)
    return sum(map(rss, tree)), len(tree)


def isolated(job, monitor=True, timeout=120):
    output = Path(job["output"]+".log")
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]/"src")+os.pathsep+environment.get("PYTHONPATH", "")
    peak = processes = 0
    start = time.monotonic()
    with output.open("wb") as stream:
        with subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(job)],
                              stdout=stream, stderr=subprocess.STDOUT, env=environment,
                              start_new_session=os.name != "nt") as child:
            while child.poll() is None:
                if monitor:
                    resident, count = _sample(child.pid)
                    peak, processes = max(peak, resident), max(processes, count)
                if time.monotonic()-start > timeout:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], capture_output=True)
                    else:
                        import signal
                        os.killpg(child.pid, signal.SIGKILL)
                    return {"failed": ["timeout"], "error": f"Timeout after {timeout} seconds"}
                time.sleep(.02 if monitor else .1)
    log = output.read_text(encoding="utf8", errors="replace")
    if child.returncode:
        return {"failed": ["worker"], "error": f"Exit {child.returncode}: {log[-600:]}"}
    result = json.loads(log.splitlines()[-1])
    if monitor:
        result.update(peak=peak, processes=processes)
    return result


def ratios(first, second):
    growth = second["cells"]/first["cells"]
    memory = second["peak"]/first["peak"]
    elapsed = second["median"]/first["median"]
    bound = 1.5*growth*math.log(2+second["cells"])/math.log(2+first["cells"])
    return dict(growth=growth, memory=memory, memory_bound=1.25*growth, time=elapsed, time_bound=bound,
                passed=growth >= 2 and memory <= 1.25*growth and elapsed <= bound)


def scaling(folder, repeats=5):
    path = folder/"scaling.brep"
    spec = parameters("block", [0.]*4)
    fixture = generate(path, "block", spec)
    levels = []
    for index, size in enumerate((.16, .10, .065)):
        runs = []
        for trial in range(repeats+1):
            job = _job(path, "block", spec, "hex-dominant", 1, size, suffix=f"-{index}-{trial}")
            result = isolated(job)
            runs.append({key: result[key] for key in ("cells", "seconds", "peak", "processes", "error", "failed") if key in result})
        measured = runs[1:]
        level = dict(size=size, warmup=runs[0], runs=measured, stable=False)
        levels.append(level)
        if any("error" in run or not run["peak"] or run["processes"] < 2 for run in runs):
            continue
        times = [run["seconds"] for run in measured]
        peaks = [run["peak"] for run in measured]
        median = statistics.median(times)
        mad = statistics.median(abs(value-median) for value in times)/median
        spread = (max(peaks)-min(peaks))/statistics.median(peaks)
        level.update(cells=measured[0]["cells"], peak=max(peaks), median=median, mad=mad, spread=spread,
                     stable=repeats >= 5 and mad <= .1 and spread <= .1 and
                     len({run["cells"] for run in runs}) == 1 and not any(run["failed"] for run in runs))
    pairs = [ratios(first, second) if "cells" in first and "cells" in second else {"passed": False}
             for first, second in zip(levels, levels[1:])]
    return dict(fixture=fixture, spec=spec, levels=levels, pairs=pairs, qualified=False,
                envelope=all(level["stable"] for level in levels) and all(pair["passed"] for pair in pairs),
                unverified=["predicate/projection/cavity work counters", "swap exclusion", "between-sample RSS peaks"])


def markdown(report):
    lines = ["# Section 3 observations", "",
             f"Profile `{report['mode']}`, seed {report['seed']}, {report['platform']}, {report['cpu']}.",
             f"Python {report['python'].split()[0]} with {report['packages']}. Generator SHA-256 `{report['generator']}`.", "",
             "**Not release qualified.** PASS covers measured checks only. Failed generation has no inferred metrics.",
             "Misses count raw nearest-rank SJ/SICN failures (mesh/include). Minima and maxima span both readbacks.",
             "Continuous Hausdorff and independent distortion bounds remain unverified.",
             "Seconds cover the mesh request through verified reopen. The timeout also includes process startup.",
             "Intervals count prescribed boundary traces. Housing probes count corner-mesh cells",
             "along three interior segments. These samples do not certify the entire wall.", "",
             "| CAD | Strategy | Order | MSH | Cells | Seconds | Deviation/h | Hex volume | SJ / SICN / distortion minima | Measure error / residual | Misses | Observed checks / fallback |",
             "|---|---|---:|---|---:|---:|---:|---:|---|---|---|---|"]
    for fixture in report["fixtures"]:
        if "error" in fixture:
            lines.append(f"| {Path(fixture['path']).name} | CAD FAIL: {fixture['error']} |")
    for row in report["rows"]:
        outcome = "FAIL — "+", ".join(row["failed"]) if row["failed"] else "PASS"
        note = row.get("error", "; ".join(row.get("fallback", {}).values())).replace("|", "/").replace("\n", " ")
        if "audit_error" in row:
            note += " "+row["audit_error"].replace("|", "/")
        if "junction" in row:
            seam = row["junction"]
            note += f" {seam['panels']} panels share {seam['intervals']} segments and {seam['nodes']} nodes"
        if "wall_crossings" in row:
            note += f" wall probes {row['wall_crossings']}, edge intervals {list(row['intervals'].values())}"
        minima = " / ".join(str(row["minima"][metric]) for metric in ("sj", "sicn", "distortion")) if "minima" in row else "—"
        misses = "/".join(str(len(group)) for group in row.get("misses", [])) or "—"
        lines.append(f"| {Path(row['path']).name} | {row['strategy']} | {row['order']} | {row['msh']} | "
                     f"{row.get('cells', '—')} | {row.get('seconds', '—')} | {row.get('deviation', '—')} | "
                     f"{row.get('hex') if row.get('hex') is not None else '—'} | {minima} | "
                     f"{row.get('measure', '—')} / {row.get('carrier', '—')} | {misses} | {outcome} {note} |")
    lines += ["", "## Scaling", "", "Fixed block, order 1, hex-dominant, MSH 4.1 with include. Fresh processes, one warm-up per level.",
              "Peak bytes measure the maximum sampled sum of process-tree RSS with a 20 ms polling delay.",
              "MAD/median and peak spread/median must each be ≤ 0.10. At least five measurements required.", "",
              "~~~json", json.dumps(report["scaling"], indent=2), "~~~", "", "## Fixture parameters", ""]
    for fixture in report["fixtures"]:
        lines.append(f"- `{Path(fixture['path']).name}` — `{fixture['spec']}`")
        if "orbit" in fixture:
            lines.append(f"  Regenerated frames: {fixture['orbit']}")
    return "\n".join(lines)+"\n"


def frames(seed=SEED):
    rotations = [None, (0., 0., 1., math.pi/2), (1., 2., 3., .713)]
    for vector in Rotation.random(3, random_state=seed).as_rotvec():
        angle = np.linalg.norm(vector)
        rotations.append((*vector/angle, angle))
    for scale in (1., .01, 100.):
        for rotation in rotations:
            for shift in ((0, 0, 0), (3, -5, 7), (1000, -2000, 3000)):
                yield scale, rotation, shift


def drift(base, other):
    if "error" in base or "error" in other:
        return ["unverified orbit"]
    if (base["topology"] != other["topology"] or set(base["quality"]) != set(other["quality"])
            or bool(base["fallback"]) != bool(other["fallback"])):
        return ["topology/strategy drift"]
    failed = []
    for family, tags in base["quality"].items():
        if tags.keys() != other["quality"][family].keys():
            return ["entity coverage drift"]
        for tag, record in tags.items():
            actual = other["quality"][family][tag]
            n, m = record["count"], actual["count"]
            if (n == 0) != (m == 0) or abs(m-n) > max(1, n//50):
                failed.append(f"{family}:{tag}:count")
            for metric in ("sj", "sicn", "distortion", "det_over_h_dim"):
                relative = metric == "det_over_h_dim"
                if not np.allclose(actual[metric]["quantiles"], record[metric]["quantiles"],
                                   atol=0 if relative else .01, rtol=.02 if relative else 0):
                    failed.append(f"{family}:{tag}:{metric}")
    if abs(base["deviation"]-other["deviation"]) > .002:
        failed.append("sampled deviation drift")
    return failed


def orbit(folder, fixture, jobs):
    """Stream the transformation cross-product; keep the parent memory bounded."""
    path = Path(fixture["path"])
    name, spec = fixture["name"], fixture["spec"]
    log = folder/f"{path.name}.orbit.jsonl"
    total = failures = 0
    with log.open("x", encoding="utf8") as stream:
        for index, (scale, rotation, shift) in enumerate(frames()):
            if not index:
                continue
            moved = path.with_stem(f"{path.stem}-frame{index}")
            transform = dict(scale=scale, rotation=rotation, shift=(fixture["length"]*np.array(shift)).tolist())
            try:
                witness = generate(moved, name, spec, **transform)
            except Exception as exc:
                stream.write(json.dumps(dict(frame=index, transform=transform, error=str(exc)))+"\n")
                failures += len(jobs)
                total += len(jobs)
                continue
            for base in jobs:
                job = _job(moved, name, spec, base["strategy"], base["order"], msh=base["msh"],
                           suffix=path.suffix, transform=transform)
                result = isolated(job, monitor=False)
                result["failed"].extend(drift(base, result))
                total += 1
                failures += bool(result["failed"])
                stream.write(json.dumps(dict(frame=index, transform=transform, fixture=witness, **job, **result))+"\n")
                stream.flush()
    return dict(log=log.name, rows=total, failures=failures)


def campaign(folder, mode, repeats):
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(mode=mode, seed=SEED, platform=platform.platform(), cpu=platform.processor(),
                  python=sys.version, packages={name: version(name) for name in ("gmsh", "numpy", "scipy")},
                  generator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), fixtures=[], rows=[])
    def save():
        (folder/"matrix.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")

    for key, vector in vectors():
        if mode != "full" and key != "interior":
            continue
        for name in FAMILIES:
            spec = parameters(name, vector)
            for encoding in (["brep", "step", "iges"] if mode == "full" else ["brep"]):
                path = folder/f"{name}-{key}.{encoding}"
                fixture = dict(name=name, key=key, vector=vector, spec=spec, path=str(path))
                report["fixtures"].append(fixture)
                try:
                    fixture.update(generate(path, name, spec))
                except Exception as exc:
                    fixture["error"] = str(exc)
                    save()
                    continue
                first = len(report["rows"])
                strategies = ("tri", "quad-dominant") if name in SHEETS else ("tet", "hex-dominant")
                for strategy in strategies:
                    for order in ([1] if mode == "smoke" else [1, 2]):
                        for msh in (["4.1", "2.2"] if mode == "full" else ["4.1"]):
                            job = _job(path, name, spec, strategy, order, msh=msh, suffix="-"+encoding)
                            result = isolated(job, monitor=False, timeout=15 if mode == "smoke" else 120)
                            report["rows"].append({**job, **result})
                            print(path.name, strategy, order, result.get("cells"), result.get("error", result["failed"]), flush=True)
                            save()
                if mode == "full":
                    fixture["orbit"] = orbit(folder, fixture, report["rows"][first:])
                    save()
    report["scaling"] = scaling(folder, repeats)
    save()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("smoke", "matrix", "full"):
        modes.add_argument("--"+mode, dest="mode", action="store_const", const=mode)
    modes.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, default=Path("build/benchmark-matrix"))
    parser.add_argument("--repeats", type=int)
    args = parser.parse_args()
    if args.worker:
        _worker(json.loads(args.worker))
    else:
        if args.repeats is not None and args.repeats < 1:
            parser.error("positive repeats required")
        evidence = campaign(args.output, args.mode, args.repeats or (1 if args.mode == "smoke" else 5))
        (args.output/"matrix.md").write_text(markdown(evidence), encoding="utf8")
