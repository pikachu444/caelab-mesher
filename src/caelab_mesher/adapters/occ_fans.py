"""Finite radial charts for periodic ruled sectors ending at one CAD vertex."""
from collections import Counter
import math

import numpy as np
from scipy.spatial import cKDTree


def _stations(length, first, cap, slope, width=0.):
    """Limit the growth per radial step, distributing the final remainder."""
    distances = [0.]
    while distances[-1] < length:
        r = distances[-1]
        step = min(cap, first + slope*max(0., r-width))
        if r+step <= r:
            raise ValueError("Insufficient precision for radial spacing")
        distances.append(r + step)
    return np.asarray(distances)/distances[-1]


def _strip(inner, outer):
    """Advance the earlier edge midpoint in cyclic order, identifying the seam."""
    a, b = len(inner), len(outer)
    if a == 1:
        return [(inner[0], outer[i], outer[(i+1) % b]) for i in range(b)]
    rows = []
    i = j = 0
    while i < a or j < b:
        if (2*i+1)*b < (2*j+1)*a:
            rows.append((inner[i % a], outer[j % b], inner[(i+1) % a]))
            i += 1
        else:
            rows.append((inner[i % a], outer[j % b], outer[(j+1) % b]))
            j += 1
    return rows


class _PeriodicTrace:
    """Interpolate one closed trace using its cyclic node order as parameter."""

    def __init__(self, points, precision):
        modes = np.fft.rfft(points, axis=0, norm="forward").round(precision)
        if len(points) % 2 == 0:
            # Split the unpaired Nyquist mode between opposite frequencies.
            modes[-1] *= .5
        self.center = modes[0].real
        self.modes = modes[:np.flatnonzero(np.any(modes, axis=1))[-1]+1]
        # A mode contributes 2 [Re, -Im] (cos, sin). Its operator norm
        # bounds the amplitude in every direction, independently of frame.
        harmonic = self.modes[1:]
        amplitude = 2*np.linalg.norm(np.stack((harmonic.real, harmonic.imag), axis=-1),
                                     ord=2, axis=(1, 2))
        omega = 2*math.pi*np.arange(1, len(self.modes))
        self.speed = amplitude @ omega
        self.acceleration = amplitude @ (omega**2)
        self.radius = np.linalg.norm(self(len(points))-self.center, axis=1).max()

    def __call__(self, n):
        # Oversample before decimation to keep all harmonics on inner rings.
        stride = math.ceil((2*len(self.modes)-1)/n)
        return np.fft.irfft(self.modes, n=n*stride, axis=0, norm="forward")[::stride]


def _charts(model, support, sizing, lower):
    """Require a paired generator, a closed rim and straight rays on the CAD."""
    for face, trims in support["trims"].items():
        uses = Counter(map(abs, trims))
        poles = uses.keys() & set(support["collapsed"])
        if len(poles) != 1 or sorted(uses.values()) != [1, 1, 2]:
            continue
        seam = next(e for e in uses if uses[e] == 2)
        if seam not in support["lines"] or -seam not in trims or seam not in trims:
            continue
        rim, = uses.keys()-poles-{seam}
        pole = support["edges"][poles.pop()][0]
        start, end = support["edges"][rim]
        if start != end or set(support["edges"][seam]) != {pole, start}:
            continue
        cap = support["entity_caps_rel"][f"2:{face}"]
        tip = model.getValue(0, pole, [])
        lo, hi = model.getParametrizationBounds(1, rim)
        p = model.getValue(1, rim, np.linspace(lo[0], hi[0], 33)).reshape(-1, 3)
        samples = np.vstack([tip + t*(p-tip) for t in (.25, .5, .75)])
        projected, _ = model.getClosestPoint(2, face, samples.ravel())
        if np.max(np.linalg.norm(samples-projected.reshape(-1, 3), axis=1)) > 1e-7*cap:
            continue
        length = float(f"{np.linalg.norm(p-tip, axis=1).max():.10g}")
        applied = support.get("applied_controls", {})
        slope = applied.get("entity_gradation", {}).get(f"1:{seam}", sizing["gradation"])
        floor = applied.get("entity_min_rel", {}).get(f"1:{seam}", lower)
        stations = _stations(length, max(floor, lower, cap/4), cap, slope)
        yield face, pole, seam, rim, cap, stations


def _fill(model, face, center, stations, rim, profile, cap, sizing, seam=None, width=0.):
    """Homothetic rings. For n intervals, chord sag <= t max|P''|/(8 n²)."""
    mesh = model.mesh
    nxt = int(mesh.getMaxNodeTag())+1
    if seam is None:
        inner = [nxt]
        mesh.addNodes(2, face, inner, center)
        nxt += 1
    else:
        inner = seam[:1]
    rows = []
    for j, t in enumerate(stations[1:], 1):
        if j == len(stations)-1:
            outer = rim
        else:
            size = cap
            if seam is None:
                distance = max(0., (1-t)*profile.radius-width)
                size = min(sizing["h_max_rel"], cap+sizing["gradation"]*distance)
            n = max(5, math.ceil(profile.speed*t/size))
            if seam is not None:
                epsilon = sizing["deviation_over_h"]*cap
                n = max(n, math.ceil(math.sqrt(profile.acceleration*t/(8*epsilon))))
            xyz = center+t*(profile(n)-center)
            offset = int(seam is not None)
            outer = np.arange(nxt-offset, nxt+n-offset)
            nxt += n-offset
            if seam is not None:
                outer[0] = seam[j]
                edge = mesh.getNode(seam[j])[3]
                mesh.setNode(seam[j], xyz[0], model.getParametrization(1, edge, xyz[0]))
            mesh.addNodes(2, face, outer[offset:], xyz[offset:].ravel())
        rows.extend(_strip(inner, outer))
        inner = outer
    mesh.addElementsByType(face, 2, [], np.asarray(rows).ravel())


def mesh_fans(gmsh, support, sizing, lower):
    """Pre-mesh injective radial charts before the SDK fills remaining faces."""
    model = gmsh.model
    mesh = model.mesh
    charts = list(_charts(model, support, sizing, lower))
    if not charts:
        return
    gmsh.option.setNumber("Mesh.MeshOnlyEmpty", 1)
    applied = support.get("applied_controls", {})
    fixed = applied.get("edge_divisions", {})
    loops = {w["edge_tag"]: w for w in applied.get("washers", ())}
    for _, _, edge, _, _, stations in charts:
        if edge not in fixed:
            mesh.setTransfiniteCurve(edge, len(stations))
    mesh.generate(1)
    filled = {}
    profiles = {}
    for face, pole, edge, boundary, cap, stations in charts:
        rows = mesh.getElementsByType(1, edge)[1].reshape(-1, 2)
        seam = np.r_[rows[:, 0], rows[-1, 1]]
        if seam[0] != mesh.getNodes(0, pole)[0][0]:
            seam = seam[::-1]
        if edge in fixed:
            # A straight generator maps affinely to the ring fraction. Use
            # the prescribed distribution in the pole-to-rim direction.
            xyz = np.array([mesh.getNode(i)[0] for i in seam])
            ray = xyz[-1]-xyz[0]
            stations = (xyz-xyz[0]) @ ray / (ray @ ray)
            if np.any(np.diff(stations) <= 0):
                raise ValueError("Nonmonotone prescribed generator")
        rim = mesh.getElementsByType(1, boundary)[1].reshape(-1, 2)[:, 0]
        if len(rim) < 3 or seam[-1] != rim[0] or len(seam) != len(stations):
            raise ValueError("Broken radial chart incidence")
        # Quantize the periodic interpolant in the intrinsic frame, leaving
        # OCC seam parameters untouched. Original CAD checks still apply.
        rim_cap = support["entity_caps_rel"][f"1:{boundary}"]
        precision = max(9, math.ceil(-math.log10(1e-7*rim_cap)))
        tip = model.getValue(0, pole, []).round(precision)
        mesh.setNode(seam[0], tip, [])
        if boundary not in profiles:
            points = np.array([mesh.getNode(i)[0] for i in rim])
            profiles[boundary] = _PeriodicTrace(points, precision)
            for node, x in zip(rim, profiles[boundary](len(rim))):
                mesh.setNode(node, x, mesh.getNode(node)[1])
        profile = profiles[boundary]
        center = profile.center
        _fill(model, face, tip, stations, rim, profile, cap, sizing, seam)
        filled[face] = cap
        # Continue over a singly trimmed planar disk only if its sampled
        # boundary is star-shaped about the same center.
        for other in support["planes"]:
            if other in filled or list(map(abs, support["trims"][other])) != [boundary]:
                continue
            rays = profile(len(rim))-center
            cross = np.cross(rays, np.roll(rays, -1, axis=0))
            if np.any(cross @ cross.sum(axis=0) <= 0):
                continue
            loop = loops.get(boundary, {})
            first = loop.get("target_rel", rim_cap)
            maximum = support["entity_caps_rel"].get(f"2:{other}", sizing["h_max_rel"])
            slope = applied.get("entity_gradation", {}).get(f"1:{boundary}", sizing["gradation"])
            width = loop.get("width_rel", 0.)
            inward = _stations(profile.radius, first, maximum, slope, width)
            local = dict(sizing, h_max_rel=maximum, gradation=slope)
            _fill(model, other, center, 1-inward[::-1], rim, profile, first, local, width=width)
            filled[other] = first
    support["radial_faces"] = sorted(filled)
    if set(filled) == set(support["areas"]):
        # Use the finite boundary sites for the volume cone envelope so a
        # singular UV distance query cannot reintroduce a point sink.
        sites = {}
        for face, value in filled.items():
            xyz = mesh.getNodes(2, face, includeBoundary=True)[1].reshape(-1, 3)
            sites.setdefault(value, []).append(xyz)
        trees = [(value, cKDTree(np.vstack(parts))) for value, parts in sites.items()]

        def volume_size(dim, tag, x, y, z, lc):
            if dim != 3:
                return lc
            local = min(value+sizing["gradation"]*tree.query([x, y, z])[0] for value, tree in trees)
            cap = support["entity_caps_rel"].get(f"3:{tag}", sizing["h_max_rel"])
            floor = applied.get("entity_min_rel", {}).get(f"3:{tag}", 0.)
            return max(floor, min(cap, local))

        mesh.setSizeCallback(volume_size)
