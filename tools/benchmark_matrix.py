"""Independent OCC fixtures and fresh-process Section 3 measurements."""
import argparse
import hashlib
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
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist
from scipy.stats import qmc

SEED = 1706
FAMILIES = ("loft", "sheet", "shell", "manifold", "channel", "block", "split")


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
        else:
            raise ValueError(name)
        occ.synchronize()
        dimension = 2 if name == "sheet" else 3
        entities = model.getEntities(dimension)
        if len(entities) != spec.get("regions", 1):
            raise ValueError(f"Unexpected region count: {entities}")
        if dimension == 3:
            unused = [(2, face) for _, face in model.getEntities(2) if not len(model.getAdjacencies(2, face)[0])]
            occ.remove(unused, recursive=True)
            occ.synchronize()
        if scale != 1:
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


def _intervals(path, name, spec):
    if name not in ("shell", "channel"):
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
        return tuple(tag for tag, length in lengths.items() if np.isclose(length, min(lengths.values()))), 4
    finally:
        gmsh.finalize()


def observe(job):
    from caelab_mesher.adapters.msh_writer import read_msh_package
    from caelab_mesher.pipeline import MeshRequest, Sizing, mesh
    from caelab_mesher.reconstruction.mesh_controls import EdgeDivisionControl, MeshControls
    from caelab_mesher.reports import reopen_report
    path = Path(job["path"])
    edges, minimum = _intervals(path, job["name"], job["spec"])
    controls = MeshControls(edge_divisions=(EdgeDivisionControl(edges, minimum),)) if edges else None
    dimension = job["dimension"]
    request = MeshRequest(path, Path(job["output"]), declared_unit="mm", dimension=dimension,
                          strategy=job["strategy"], order=job["order"], sizing=Sizing(job["size"], .01),
                          msh_version=job["msh"], calculix=dimension == 3, seed=SEED, controls=controls)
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
    if job["name"] == "manifold":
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
    return dict(seconds=elapsed, cells=cells, counts=summary["counts"], minima=minima, hex=fraction,
                fallback=hybrid.get("fallback_reasons", {}), misses=misses, intervals=intervals,
                topology=topology, quality=summary["quality"], measure=error, carrier=residual,
                deviation=deviation, failed=[key for key, passed in gates.items() if not passed])


def _worker(job):
    try:
        result = observe(job)
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}", "failed": ["generation/verification"]}
    print(json.dumps(result, allow_nan=False))


def _job(path, name, spec, strategy, order, size=.15, msh="4.1", suffix=""):
    return dict(path=str(path), name=name, spec=spec, strategy=strategy, order=order, size=size, msh=msh,
                dimension=2 if name == "sheet" else 3,
                output=str(path.parent/f"{path.stem}-{strategy}-{order}-{msh}{suffix}"))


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
    lines = ["# Section 3 observations — GEN-06", "",
             f"Profile: `{report['mode']}`; seed {report['seed']}; {report['platform']}; {report['cpu']}.",
             f"Python {report['python'].split()[0]}; {report['packages']}. Generator SHA-256: `{report['generator']}`.", "",
             "**Not release qualified.** PASS covers measured checks only. Failed generation has no inferred metrics.",
             "Misses are raw nearest-rank SJ/SICN failures (mesh/include); minima and maxima span both readbacks.",
             "Sampled deviation and pipeline distortion are not continuous Hausdorff and independent min/max proofs.",
             "Intervals count prescribed boundary traces, not an interior thickness or clearance proof.", "",
             "| CAD | Strategy | Order | MSH | Cells | Hex volume | SJ / SICN / distortion minima | Measure error / residual | Misses | Observed checks / fallback |",
             "|---|---|---:|---|---:|---:|---|---|---|---|"]
    for fixture in report["fixtures"]:
        if "error" in fixture:
            lines.append(f"| {Path(fixture['path']).name} | CAD FAIL: {fixture['error']} |")
    for row in report["rows"]:
        outcome = "FAIL: "+", ".join(row["failed"]) if row["failed"] else "PASS"
        note = row.get("error", "; ".join(row.get("fallback", {}).values())).replace("|", "/").replace("\n", " ")
        minima = " / ".join(str(row["minima"][metric]) for metric in ("sj", "sicn", "distortion")) if "minima" in row else "—"
        misses = "/".join(str(len(group)) for group in row.get("misses", [])) or "—"
        lines.append(f"| {Path(row['path']).name} | {row['strategy']} | {row['order']} | {row['msh']} | "
                     f"{row.get('cells', '—')} | {row.get('hex') if row.get('hex') is not None else '—'} | {minima} | "
                     f"{row.get('measure', '—')} / {row.get('carrier', '—')} | {misses} | {outcome} {note} |")
    lines += ["", "## Scaling", "", "Fixed block, order 1, hex-dominant, MSH 4.1 with include. Fresh processes, one warm-up per level.",
              "Elapsed seconds from mesh request through verified reopen. Peak bytes: maximum sampled sum of tree RSS (20 ms polling delay).",
              "MAD/median and peak spread/median must each be ≤ 0.10. At least five measurements required.", "",
              "~~~json", json.dumps(report["scaling"], indent=2), "~~~", "", "## Fixture parameters", ""]
    for fixture in report["fixtures"]:
        lines.append(f"- {Path(fixture['path']).name}: {fixture['spec']}")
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
        for tag, record in tags.items():
            actual = other["quality"][family].get(tag)
            if not actual:
                return ["missing entity"]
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
                job = _job(moved, name, spec, base["strategy"], base["order"], msh=base["msh"], suffix=path.suffix)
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
                strategies = ("tri", "quad-dominant") if name == "sheet" else ("tet", "hex-dominant")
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
