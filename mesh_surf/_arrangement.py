"""Oriented face walks of a planar straight-line graph in one unit chart."""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from math import atan2, fsum
from sys import float_info

EPS = 4096 * float_info.epsilon
UV = tuple[float, float]


class InvalidCut(Exception):
    """A graph for which we cannot construct an unambiguous partition."""

    def __init__(self, reason, chart=None, edge=None):
        self.reason, self.chart, self.edge = reason, chart, edge
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class Source:
    edge: int
    side: str
    forward: bool
    # Group consecutive segments into spans independently of their indices.
    chord: int = field(compare=False)

    def reverse(self):
        return Source(self.edge, self.side, not self.forward, self.chord)


@dataclass(frozen=True, slots=True)
class Vertex:
    # The same vertex ID can have different coordinates in different charts.
    key: int
    uv: UV


class HalfEdge:
    """One directed chord with its face on the left."""

    __slots__ = ("a", "b", "chart", "face", "next", "source", "twin")

    def __init__(self, chart, a, b, source):
        self.chart = chart
        self.a, self.b = a, b
        self.source = source
        self.twin = self.next = self.face = None

    @property
    def seam(self):
        return self.source is None and self.twin is not None


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def area(ring):
    """Signed area of a closed ring, using a local origin."""
    return 0.5 * fsum(_cross(ring[0], a, b) for a, b in pairwise(ring))


def locate(ring, point, eps=EPS):
    """One inside, zero on the boundary and minus one outside."""
    x, y = point
    inside = False
    for a, b in pairwise(ring):
        if y < min(a[1], b[1]) - eps or y > max(a[1], b[1]) + eps:
            continue
        c = _cross(a, b, point)
        if abs(c) <= eps * max(abs(a[0] - b[0]), abs(a[1] - b[1])) and (
            min(a[0], b[0]) - eps <= x <= max(a[0], b[0]) + eps
        ):
            return 0
        if (a[1] > y) != (b[1] > y) and (c > 0) == (b[1] > a[1]):
            inside = not inside
    return 1 if inside else -1


def _straddles(a, b, c, d):
    tol = EPS * max(abs(b[0] - a[0]), abs(b[1] - a[1]))
    x, y = _cross(a, b, c), _cross(a, b, d)
    return min(x, y) <= tol and max(x, y) >= -tol


def _validate(edges):
    """Sweep the chord boxes. A crossing needs an explicit graph vertex."""
    boxes = []
    for e in edges:
        (x, y), (u, v) = e.a.uv, e.b.uv
        boxes.append((min(x, u), max(x, u), min(y, v), max(y, v), e))
    # A section can have thousands of samples on a line of constant u.
    # Sweep along the direction with greater total projected length.
    if sum(hi - lo for lo, hi, _, _, _ in boxes) < sum(hi - lo for _, _, lo, hi, _ in boxes):
        boxes = [(c, d, a, b, e) for a, b, c, d, e in boxes]
    active = []
    for lo, hi, low, high, e in sorted(boxes, key=lambda b: b[0]):
        active = [box for box in active if box[0] + EPS >= lo]
        a, b = e.a.uv, e.b.uv
        for _, bottom, top, other in active:
            if top + EPS < low or high + EPS < bottom:
                continue
            c, d = other.a.uv, other.b.uv
            if a in (c, d) or b in (c, d):
                # Two chords can share an end, but cannot leave on the same ray.
                p, q = (a, b) if a in (c, d) else (b, a)
                r = d if p == c else c
                dx, dy = q[0] - p[0], q[1] - p[1]
                u, v = r[0] - p[0], r[1] - p[1]
                if dx * u + dy * v > 0 and abs(dx * v - dy * u) <= EPS * max(
                    abs(dx), abs(dy), abs(u), abs(v)
                ):
                    raise InvalidCut("overlap", e.chart, e.source.edge if e.source else None)
            elif _straddles(a, b, c, d) and _straddles(c, d, a, b):
                raise InvalidCut("crossing", e.chart, e.source.edge if e.source else None)
        active.append((hi, low, high, e))


def walks(edges, successor):
    """Walk the permutation of inward half-edges, once per directed chord."""
    visited = set()
    for start in edges:
        if start in visited:
            continue
        path = []
        edge = start
        while edge not in visited:
            visited.add(edge)
            path.append(edge)
            edge = successor(edge)
        if edge is not start:
            raise InvalidCut("connectivity", start.chart)
        yield path


def split(path):
    """Separate rings meeting at a repeated vertex, including pinched holes."""
    stack = []
    index = {}
    for edge in path:
        index[edge.a.key] = len(stack)
        stack.append(edge)
        if edge.b.key in index:
            i = index[edge.b.key]
            ring = stack[i:]
            if len(ring) < 3:
                raise InvalidCut("open_cut", edge.chart, edge.source.edge if edge.source else None)
            yield ring
            for h in ring:
                del index[h.a.key]
            del stack[i:]
    if stack:
        raise InvalidCut("connectivity", stack[0].chart)


def _angle(edge):
    (x, y), (u, v) = edge.a.uv, edge.b.uv
    return atan2(v - y, u - x)


def _walks(chart, segments):
    """Include the rectangle in CCW order. Omit its exterior face."""
    fans = defaultdict(list)
    forward = []
    interior = []
    for a, b, source, border in segments:
        e = HalfEdge(chart, a, b, source)
        f = HalfEdge(chart, b, a, source.reverse() if source else None)
        e.twin, f.twin = f, e
        fans[a].append(e)
        fans[b].append(f)
        forward.append(e)
        interior.append(e)
        if not border:
            interior.append(f)
    _validate(forward)
    for fan in fans.values():
        if len(fan) == 1:
            raise InvalidCut("open_cut", chart, fan[0].source.edge)
        fan.sort(key=_angle)
        # Predecessor in CCW order keeps the walked face on the left.
        for i, e in enumerate(fan):
            e.twin.next = fan[i - 1]
    for e, (_, _, _, border) in zip(forward, segments, strict=True):
        if border:
            e.twin = None
    for path in walks(interior, lambda e: e.next):
        yield from split(path)


def coords(ring):
    return tuple(e.a.uv for e in ring) + (ring[-1].b.uv,)


def faces(chart, segments):
    """Group disconnected rings by strict containment in a positive face."""
    positive, negative = [], []
    for ring in _walks(chart, segments):
        poly = coords(ring)
        size = area(poly)
        if abs(size) <= EPS**2:
            raise InvalidCut("degenerate", chart)
        if size > 0:
            positive.append((size, poly, ring, []))
        else:
            negative.append(ring)
    # The midpoint is on the opposite face's boundary. Strict inclusion
    # skips that face even when it is the smallest surrounding polygon.
    positive.sort(key=lambda p: p[0])
    for ring in negative:
        (x, y), (u, v) = ring[0].a.uv, ring[0].b.uv
        p = ((x + u) / 2, (y + v) / 2)
        for _, poly, _, holes in positive:
            if locate(poly, p) > 0:
                holes.append(ring)
                break
        else:
            raise InvalidCut("containment", chart)
    for _, _, outer, holes in positive:
        yield outer, holes
