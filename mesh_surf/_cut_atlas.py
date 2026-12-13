"""Insert graph chords and matching perimeter subdivisions in an oriented atlas."""

from collections import defaultdict
from itertools import pairwise, product
from math import floor

import numpy as np

from ._arrangement import EPS, InvalidCut, Source, Vertex
from ._fan import CORNERS
from ._spatial import selection
from .panel import SplinePanel


class _Pool:
    """Merge only nearby coordinates within a single chart or shared edge."""

    def __init__(self, start):
        self.size = start
        self.cells = defaultdict(list)

    def intern(self, space, uv):
        i, j = (floor(x / EPS) for x in uv)
        for di, dj in product((-1, 0, 1), repeat=2):
            for v in self.cells.get((space, i + di, j + dj), ()):
                if max(abs(x - y) for x, y in zip(uv, v.uv)) <= EPS:
                    return v
        vertex = Vertex(self.size, uv)
        self.size += 1
        self.cells[space, i, j].append(vertex)
        return vertex


def sides(uv):
    u, v = uv
    for k, d in enumerate((v, 1 - u, 1 - v, u)):
        if d == 0:
            yield k


def along(k, t):
    return ((t, 0.0), (1.0, t), (1 - t, 1.0), (0.0, 1 - t))[k]


class _Border:
    """The lower vertex ID fixes one common parameter for the two charts."""

    def __init__(self, a, b):
        self.positions = {min(a, b): 0.0, max(a, b): 1.0}
        self.cuts = []

    def intervals(self, chart, k, reverse):
        # A graph arc along a seam is a barrier on both incident charts.
        ids = sorted(self.positions, key=self.positions.get, reverse=reverse)
        order = {key: i for i, key in enumerate(ids)}
        labels = [None] * (len(ids) - 1)
        for a, b, source in self.cuts:
            i, j = order[a], order[b]
            if i > j:
                i, j, source = j, i, source.reverse()
            for pos in range(i, j):
                if labels[pos] is not None:
                    raise InvalidCut("overlap", chart, source.edge)
                labels[pos] = source
        vertices = []
        for key in ids:
            t = self.positions[key]
            vertices.append(Vertex(key, along(k, 1 - t if reverse else t)))
        for (a, b), source in zip(pairwise(vertices), labels, strict=True):
            yield a, b, source, True


class Atlas:
    """Chart-local unit coordinates with matching global IDs on each seam."""

    def __init__(self, surface):
        self.surface = surface
        selection(surface, None)
        self.panel = isinstance(surface, SplinePanel)
        if self.panel:
            self.faces = {None: (0, 1, 2, 3)}
            self.pool = _Pool(4)
            self.lo, self.hi = np.array(surface.domain).reshape(2, 2).T
        else:
            topology = surface._topology
            self.faces = dict(enumerate(topology.faces))
            self.pool = _Pool(topology.size)
            self.lo, self.hi = np.zeros(2), np.ones(2)
        self.span = self.hi - self.lo
        self.segments = defaultdict(list)
        self.sides = defaultdict(list)
        borders = {}
        links = {c: [None] * 4 for c in self.faces}
        for chart, face in self.faces.items():
            for k, (a, b) in enumerate(pairwise(face + (face[0],))):
                key = min(a, b), max(a, b)
                if key in borders:
                    border, other, j = borders[key]
                    links[chart][k] = other, j
                    links[other][j] = chart, k
                else:
                    border = _Border(a, b)
                    borders[key] = border, chart, k
                self.sides[chart].append((border, a > b))
        self.seams = () if self.panel else tuple(tuple(row) for row in links.values())

    def native(self, uv):
        if not self.panel:
            return uv
        return tuple(
            float(self.hi[k] if x == 1 else self.lo[k] + x * self.span[k]) for k, x in enumerate(uv)
        )

    def _vertex(self, chart, row):
        uv = tuple(0.0 if x <= EPS else 1.0 if x >= 1 - EPS else float(x) for x in row)
        if uv in CORNERS:
            return Vertex(self.faces[chart][CORNERS.index(uv)], uv)
        for k in sides(uv):
            u, v = uv
            t = (u, v, 1 - u, 1 - v)[k]
            border, reverse = self.sides[chart][k]
            vtx = self.pool.intern(border, (1 - t if reverse else t, 0.0))
            s = border.positions[vtx.key] = vtx.uv[0]
            return Vertex(vtx.key, along(k, 1 - s if reverse else s))
        return self.pool.intern(chart, uv)

    def _span(self, sites, tolerance):
        chart = sites[0].chart
        if chart not in self.faces or any(site.chart != chart for site in sites):
            raise ValueError("span charts do not match surface")
        uv = np.array([s.uv for s in sites], dtype=float)
        if not np.all((uv >= self.lo) & (uv <= self.hi)):
            raise ValueError("span parameters outside surface domain")
        args = () if self.panel else (chart,)
        points = self.surface.point(*args, *uv.T)
        distance = np.hypot.reduce(points - np.array([s.point for s in sites]), axis=1)
        if not np.all(distance <= tolerance):
            raise ValueError("graph sites no longer match the selected surface")
        return [self._vertex(chart, row) for row in (uv - self.lo) / self.span]

    def add(self, edge, spans, side, tolerance):
        chord = 0
        last = None
        for span in spans:
            sites = [getattr(p, side) for p in span]
            if len(sites) < 2:
                raise InvalidCut("degenerate", edge=edge)
            chart = sites[0].chart
            vertices = self._span(sites, tolerance)
            if last is not None and vertices[0].key != last:
                raise InvalidCut("seam", chart, edge)
            last = vertices[-1].key
            for a, b in pairwise(vertices):
                source = Source(edge, side, True, chord)
                chord += 1
                if a.key == b.key:
                    raise InvalidCut("degenerate", chart, edge)
                along = set(sides(a.uv)).intersection(sides(b.uv))
                if along:
                    border, _ = self.sides[chart][along.pop()]
                    border.cuts.append((a.key, b.key, source))
                else:
                    self.segments[chart].append((a, b, source, False))

    def lines(self, chart):
        segments = self.segments[chart].copy()
        for k, (border, reverse) in enumerate(self.sides[chart]):
            segments.extend(border.intervals(chart, k, reverse))
        return segments
