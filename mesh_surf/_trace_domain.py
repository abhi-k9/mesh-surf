"""Knot events, one-sided barriers and oriented chart transitions for tracing."""

from bisect import bisect_left, bisect_right
from itertools import product

import numpy as np

from ._fan import CORNERS
from ._spatial import common_frame, selection
from .panel import SplinePanel


def _grid(surface, chart):
    """Active knot lines and degrees. Mesh LR knots use chart coordinates."""
    if isinstance(surface, SplinePanel):
        if chart is not None:
            raise ValueError("panel sites must have chart=None")
        return surface._layout.mesh.lines, surface.degree

    selection(surface, [chart])
    site = ("face" if surface._topology is surface._base else "chart", chart)
    detail = surface._details.get(site)
    if detail and detail.lr:
        return detail.lr.layout.mesh.lines, (3, 3)
    return {}, ()


def _profiles(surface, chart):
    """Probe at each edited profile scale, even inside an otherwise flat arc.

    These are nominal UV locations. The smooth coordinate change at an
    irregular corner can shift the actual transition.
    """
    for k in range(4):
        key = chart, k
        for detail in surface._in_cell.get(key, ()):
            if detail.lr is not None:
                continue
            for window, level, _ in detail.changes(key, surface._values):
                for axis, scale in enumerate(window.scales):
                    anchor = window.anchor[axis]
                    yield axis, anchor
                    for fraction in (0.25, 0.5, 0.75, 1):
                        yield axis, anchor + fraction * 4.0 ** (-level) / scale


def _across(topology, chart, edge, u, v):
    """Reverse edge orientation to keep the point fixed across the seam."""
    eid = topology.face_edges[chart][edge]
    other = topology.other_face(eid, chart)
    k = topology.face_edges[other].index(eid)
    t = (u, v, 1 - u, 1 - v)[edge]
    return other, ((1 - t, 0), (1, 1 - t), (t, 1), (0, t))[k]


def _sharp(surface, chart, edge):
    axis = (edge + 1) % 2
    for detail in surface._in_cell.get((chart, edge), ()):
        window = detail.windows[chart, edge]
        if window.sharp_axis == axis and window.anchor[axis] == CORNERS[edge][axis]:
            return True
    return False


def _sites(surface, chart, u, v, across_creases):
    yield chart, (u, v)
    if chart is None:
        return
    topology = surface._topology
    if (u, v) in CORNERS:
        # A section along a seam can have its boundary seeds in either
        # chart. Traverse just the incident fan without crossing sharp edges.
        seen = {chart}
        pending = [(chart, (u, v))]
        while pending:
            face, xy = pending.pop()
            k = CORNERS.index(xy)
            for edge in (k, (k - 1) % 4):
                eid = topology.face_edges[face][edge]
                if len(topology.edge_faces[eid]) == 2 and (
                    across_creases or not _sharp(surface, face, edge)
                ):
                    other, uv = _across(topology, face, edge, *xy)
                    if other not in seen:
                        seen.add(other)
                        pending.append((other, uv))
                        yield other, uv
        return
    for edge, d in enumerate((v, 1 - u, 1 - v, u)):
        if (
            d == 0
            and (across_creases or not _sharp(surface, chart, edge))
            and len(topology.edge_faces[topology.face_edges[chart][edge]]) == 2
        ):
            yield _across(topology, chart, edge, u, v)


class Domain:
    """One chart pair in native UV coordinates."""

    def __init__(self, surfaces, charts):
        self.surfaces, self.charts = surfaces, charts
        # The origin stays fixed across chart changes and self-site swaps.
        self.origin = common_frame(*surfaces)
        self.offset = surfaces[0]._origin - self.origin
        self.args = tuple(() if c is None else (c,) for c in charts)
        boxes = [s.domain if isinstance(s, SplinePanel) else (0, 1, 0, 1) for s in surfaces]
        self.lo, self.hi = np.array(boxes, dtype=float).reshape(4, 2).T
        self.span = self.hi - self.lo
        cuts = [{a, b} for a, b in zip(self.lo, self.hi)]
        self.sharp = {}
        for i, (surface, chart) in enumerate(zip(surfaces, charts)):
            lines, degrees = _grid(surface, chart)
            if chart is not None:
                for axis, value in _profiles(surface, chart):
                    cuts[2 * i + axis].add(value)
            for (axis, x), pieces in lines.items():
                k = 2 * i + axis
                if self.lo[k] < x < self.hi[k]:
                    cuts[k].add(x)
                    for a, b, m in pieces:
                        if m == degrees[axis]:
                            self.sharp.setdefault((k, x), []).append((a, b))
        self.cuts = tuple(sorted(c) for c in cuts)

    def representations(self, x, *, across_creases=False):
        """Include equivalent smooth seam coordinates and swapped self sites."""
        left = _sites(self.surfaces[0], self.charts[0], *x[:2], across_creases)
        right = _sites(self.surfaces[1], self.charts[1], *x[2:], across_creases)
        for (i, uv), (j, st) in product(left, right):
            yield (i, j), np.array(uv + st)
            if self.surfaces[0] is self.surfaces[1]:
                yield (j, i), np.array(st + uv)

    def shared(self, x):
        """Exclude a self trace falling back onto the same parameter site."""
        if self.surfaces[0] is not self.surfaces[1]:
            return False
        chart, other = self.charts
        eps = 64 * np.finfo(float).eps
        if chart == other:
            return np.all(np.abs(x[:2] - x[2:]) <= eps * self.span[:2])
        topology = self.surfaces[0]._topology
        u, v, s, t = x
        if (u, v) in CORNERS and (s, t) in CORNERS:
            return (
                topology.faces[chart][CORNERS.index((u, v))]
                == topology.faces[other][CORNERS.index((s, t))]
            )
        for edge, d in enumerate((v, 1 - u, 1 - v, u)):
            if d <= eps and other in topology.edge_faces[topology.face_edges[chart][edge]]:
                _, uv = _across(topology, chart, edge, u, v)
                if np.all(np.abs(x[2:] - uv) <= eps):
                    return True
        return False

    def on_crease(self, x):
        for k, value in enumerate(x):
            if any(a <= x[k ^ 1] <= b for a, b in self.sharp.get((k, value), ())):
                return True
        return False

    def crossing(self, x, delta):
        """First knot or chart edge along a proposed parameter displacement."""
        hits = []
        for k, d in enumerate(delta):
            cuts = self.cuts[k]
            if d > 0 and x[k] < self.hi[k]:
                value = cuts[bisect_right(cuts, x[k])]
            elif d < 0 and x[k] > self.lo[k]:
                value = cuts[bisect_left(cuts, x[k]) - 1]
            else:
                continue
            if abs(value - x[k]) <= abs(d):
                hits.append(((value - x[k]) / d, k, value))
        return min(hits, default=None)

    def transition(self, x, velocity):
        """Return a stop reason or remap all simultaneous outward crossings."""
        charts, y = list(self.charts), x.copy()
        for i, (s, chart) in enumerate(zip(self.surfaces, self.charts)):
            j = 2 * i
            edges = []
            for k in (j, j + 1):
                if x[k] == self.lo[k] and velocity[k] < 0:
                    edges.append((3, 0)[k - j])
                if x[k] == self.hi[k] and velocity[k] > 0:
                    edges.append((1, 2)[k - j])
            if not edges:
                continue
            if chart is None:
                return "boundary"
            topology = s._topology
            ids = [topology.face_edges[chart][edge] for edge in edges]
            if any(len(topology.edge_faces[e]) == 1 for e in ids):
                return "boundary"
            u, v = x[j : j + 2]
            if (u, v) in CORNERS:
                return "vertex"
            edge = edges[0]
            if _sharp(s, chart, edge):
                return "crease"

            charts[i], y[j : j + 2] = _across(topology, chart, edge, u, v)
        if tuple(charts) != self.charts:
            return Domain(self.surfaces, tuple(charts)), y
        return None
