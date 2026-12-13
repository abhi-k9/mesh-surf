"""Triangulate oriented chart polygons without inserting any perimeter sites."""

from heapq import heappop, heappush
from itertools import pairwise
from math import dist, fsum
from sys import float_info

from ._arrangement import _cross

_TOL = 64 * float_info.epsilon


class TriangulationError(ValueError):
    """An ambiguous or numerically collapsed trim triangulation."""


def _links(ring):
    return pairwise(ring + ring[:1])


def _left(a, b, p):
    return _cross(a, b, p) > _TOL * max(abs(b[0] - a[0]), abs(b[1] - a[1]))


def _in_cone(a, b, c, p):
    """Strictly inside the sector at b with the filled side on the left."""
    first, second = _left(a, b, p), _left(b, c, p)
    return (first or second) if _left(c, b, a) else (first and second)


def _blocked(a, b, x, y):
    if a in (x, y) or b in (x, y):
        # A shorter collinear incident edge would put a vertex inside the bridge.
        p = y if x in (a, b) else x
        return (
            not _left(a, b, p)
            and not _left(b, a, p)
            and (p[0] - a[0]) * (p[0] - b[0]) + (p[1] - a[1]) * (p[1] - b[1]) < 0
        )
    if any(max(a[i], b[i]) < min(x[i], y[i]) or max(x[i], y[i]) < min(a[i], b[i]) for i in (0, 1)):
        return False
    for p, q, r, s in ((a, b, x, y), (x, y, a, b)):
        if (_left(p, q, r) and _left(p, q, s)) or (_left(q, p, r) and _left(q, p, s)):
            return False
    return True


def _bridge(shell, holes):
    """Open one clockwise hole onto the shell, duplicating the bridge in reverse."""
    hole = holes.pop()
    shared = set(hole).intersection(shell)
    if shared:
        h = min(shared)
        j = hole.index(h)
        hole = hole[j:] + hole[:j]
        for i, p in enumerate(shell):
            if p == h and _in_cone(shell[i - 1], p, shell[(i + 1) % len(shell)], hole[1]):
                return shell[:i] + hole + shell[i:]
    else:
        # The leftmost remaining hole has a visible shell vertex to its left.
        j = hole.index(min(hole))
        hole = hole[j:] + hole[:j]
        h = hole[0]
        walls = [e for ring in (shell, hole, *holes) for e in _links(ring)]
        for i in sorted(range(len(shell)), key=lambda i: dist(h, shell[i])):
            p = shell[i]
            if p[0] > h[0] or not _in_cone(shell[i - 1], p, shell[(i + 1) % len(shell)], h):
                continue
            if _in_cone(hole[-1], h, hole[1], p) and not any(_blocked(h, p, *e) for e in walls):
                return shell[: i + 1] + hole + [h] + shell[i:]
    raise TriangulationError("cannot resolve a visible bridge for the trim hole")


def _clip(points):
    """Remove convex ears in order of quality, preserving collinear cut sites."""
    n = len(points)
    prev = [(i - 1) % n for i in range(n)]
    after = [(i + 1) % n for i in range(n)]
    queue = []

    def candidate(i):
        l, r = prev[i], after[i]
        a, b, c = points[l], points[i], points[r]
        if not _left(c, a, b):
            return
        quality = _cross(a, b, c) / (dist(a, b) ** 2 + dist(b, c) ** 2 + dist(c, a) ** 2)
        heappush(queue, (-quality, i, l, r))

    for i in range(n):
        candidate(i)
    remaining = set(range(n))
    while len(remaining) > 2:
        while queue:
            _, i, l, r = heappop(queue)
            if i not in remaining or (l, r) != (prev[i], after[i]):
                continue
            a, b, c = points[l], points[i], points[r]
            x0, x1 = min(a[0], b[0], c[0]) - _TOL, max(a[0], b[0], c[0]) + _TOL
            y0, y1 = min(a[1], b[1], c[1]) - _TOL, max(a[1], b[1], c[1]) + _TOL
            for k in remaining:
                p = points[k]
                if (
                    x0 <= p[0] <= x1
                    and y0 <= p[1] <= y1
                    and p not in (a, b, c)
                    and not (_left(b, a, p) or _left(c, b, p) or _left(a, c, p))
                ):
                    break
            else:
                yield a, b, c
                remaining.remove(i)
                after[l], prev[r] = r, l
                candidate(l)
                candidate(r)
                break
        else:
            raise TriangulationError("cannot resolve trim triangulation at parameter precision")


def triangulate(piece):
    """Return triangles with native UV sites. Test predicates in a unit box."""
    low = tuple(map(min, zip(*piece.outer)))
    span = tuple(b - a for a, b in zip(low, map(max, zip(*piece.outer))))
    native = {}

    def normalize(ring):
        out = []
        for p in ring[:-1]:
            q = tuple((x - a) / s for x, a, s in zip(p, low, span))
            if native.setdefault(q, p) != p:
                raise TriangulationError("trim vertices collapse at parameter precision")
            out.append(q)
        return out

    shell = normalize(piece.outer)
    holes = sorted(map(normalize, piece.holes), key=min, reverse=True)
    while holes:
        shell = _bridge(shell, holes)
    triangles = [tuple(native[p] for p in tri) for tri in _clip(shell)]
    if abs(0.5 * fsum(_cross(*t) for t in triangles) - piece.uv_area) > 1e-11 * span[0] * span[1]:
        raise TriangulationError("inconsistent trim triangulation area")
    return triangles
