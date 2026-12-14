"""Rigid lattice frames fitted to the area of the original boundary triangles."""
from dataclasses import dataclass
from math import floor, sqrt

import numpy as np

from .hybrid_hex_core_geometry import add, dot, sub


@dataclass(frozen=True)
class CoreFrame:
    name: str
    center: tuple
    axes: tuple
    bounds: tuple
    alignment: float

    def local(self, point):
        delta = sub(point, self.center)
        return tuple(dot(delta, axis) for axis in self.axes)

    def vector(self, local):
        return tuple(sum(x * axis[i] for x, axis in zip(local, self.axes)) for i in range(3))

    def world(self, point):
        return add(self.center, self.vector(point))


def _basis(first, second):
    first = first / np.linalg.norm(first)
    tangent = second - (first @ second) * first
    length = np.linalg.norm(tangent)
    if length < 1e-8:
        return None
    second = tangent / length
    return np.array((first, second, np.cross(first, second)))


def _frames(nodes, faces):
    # Work near the model to keep small features resolved on translated parts.
    origin = np.asarray(next(iter(nodes.values())))
    rows = np.asarray([[nodes[i] for i in t] for tris in faces.values() for t in tris]) - origin
    normal = np.cross(rows[:, 1] - rows[:, 0], rows[:, 2] - rows[:, 0])
    area = np.linalg.norm(normal, axis=1)
    unit = normal / area[:, None]
    total = area.sum()
    mean = np.einsum('i,ij->j', area, rows.mean(axis=1)) / total
    rows -= mean
    # Integrate the covariance over each triangle. Equal vertex weights alone
    # would bias a frame towards patches with finer surface triangulation.
    sums = rows.sum(axis=1)
    covariance = (np.einsum('n,nvi,nvj->ij', area, rows, rows)
                  + np.einsum('n,ni,nj->ij', area, sums, sums)) / (12 * total)
    _, eigenvectors = np.linalg.eigh(covariance)
    principal = eigenvectors[:, ::-1].T
    bases = [('world', np.eye(3)), ('surface-covariance', _basis(*principal[:2]))]
    planar = []
    start = 0
    for triangles in faces.values():
        stop = start + len(triangles)
        vector = normal[start:stop].sum(axis=0)
        weight = area[start:stop].sum()
        length = np.linalg.norm(vector)
        if length >= .99 * weight and weight > 0:
            planar.append((weight, vector / length))
        start = stop
    # A planar CAD face contributes in proportion to area, independently of
    # its triangle count. Construct frames from distinct near-orthogonal pairs.
    directions = []
    for _, vector in sorted(planar, key=lambda item: -item[0]):
        if all(abs(vector @ other) < .99 for other in directions):
            directions.append(vector)
        if len(directions) == 6:
            break
    for i, normal_axis in enumerate(directions):
        tangents = [v for v in directions[i + 1:] if abs(v @ normal_axis) < .15]
        if not tangents:
            tangents = [next(v for v in principal if abs(v @ normal_axis) < .85)]
        bases.extend(('surface-normal', _basis(normal_axis, tangent)) for tangent in tangents)
    center = tuple(float(v) for v in origin + mean)
    points = np.asarray(list(nodes.values())) - center
    frames = []
    for name, axes in bases:
        # Sign changes and permutations describe the same Cartesian lattice.
        if axes is None or any(np.min(np.max(np.abs(axes @ np.asarray(f.axes).T), axis=1)) > 1 - 1e-9 for f in frames):
            continue
        projected = points @ axes.T
        bounds = tuple(float(v) for v in np.r_[projected.min(axis=0), projected.max(axis=0)])
        alignment = float(area @ (np.max(np.abs(unit @ axes.T), axis=1) ** 4) / total)
        frames.append(CoreFrame(name, center, tuple(tuple(float(v) for v in a) for a in axes), bounds, alignment))
    return frames, float(total) / 2


def lattice(bounds, pitch, clearance, phase=0.):
    # Points outside a supporting plane's clearance slab cannot pass the
    # bounding-ball test. Center the maximum number of full-pitch layers in
    # the remaining interval; phase moves only within its unused end slack.
    widths = tuple(hi - lo for lo, hi in zip(bounds[:3], bounds[3:]))
    counts = tuple(max(0, floor((w - 2 * clearance) / pitch) + 1) for w in widths)
    origins = tuple(lo + (w - n*pitch)/2 + phase * max(0., w - 2*clearance - (n-1)*pitch)
                    for lo, w, n in zip(bounds[:3], widths, counts))
    return origins, counts


def core_trials(nodes, faces, volume, pitch, margin, tolerance, *, intermediate=False):
    frames, area = _frames(nodes, faces)
    def widths(frame):
        return np.subtract(frame.bounds[3:], frame.bounds[:3])
    # A compact enclosing box favors the physical axes of slender parts. The
    # fourth-power surface-normal alignment also distinguishes cubic stock and
    # avoids arbitrary PCA axes for repeated eigenvalues.
    min_box = min(float(np.prod(widths(f))) for f in frames)
    def rank(frame):
        return frame.alignment * (min_box / float(np.prod(widths(frame)))) ** (1/3)
    frames = sorted(frames, key=rank, reverse=True)
    best = frames[0]
    free_width = min(widths(best)) - 2 * (margin + tolerance)
    smaller = min(.8*pitch, free_width / (sqrt(3) + .5))
    # Perturbing the pitch moves interior layers away from sliver-producing
    # intersections. If the requested pitch cannot fit, size from thickness.
    wall_pitch = min(smaller, (2*volume/area - 2*(margin+tolerance)) / sqrt(3))
    if intermediate:
        # Bisect the interval in log length. The coarser endpoint sizes the
        # envelope and the finer endpoint estimates double wall volume / area.
        if wall_pitch > 100 * tolerance and smaller > 100 * tolerance:
            yield best, float(sqrt(smaller * wall_pitch)), 0., "intermediate-wall-pitch"
        return
    specs = [(best, pitch, 0., "requested"), (best, smaller, 0., "span-limited")]
    if wall_pitch < .9*smaller:
        specs.append((best, wall_pitch, 0., "volume-to-surface"))
    world = next(f for f in frames if f.name == 'world')
    specs.extend([(world, pitch, None, "fixed-world"), (best, wall_pitch, .375, "offset-layers")])
    seen = set()
    for frame, size, phase, strategy in specs:
        if size < 100*tolerance or (frame, size, phase) in seen:
            continue
        seen.add((frame, size, phase))
        yield frame, float(size), phase, strategy
