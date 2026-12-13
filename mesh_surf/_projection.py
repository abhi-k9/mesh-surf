"""Closest points on proper triangles using integer Voronoi tests."""

from dataclasses import dataclass
from itertools import chain
from math import hypot, isfinite

from ._dyadic import dot, lattice, normal, subtract


def _weights(a, b, c, p):
    """Unnormalized barycentric coordinates of the closest feature.

    Dot products test vertex wedges. The three signed areas test which
    edges face the query. The final branch is the triangle interior.
    """
    ab, ac = subtract(b, a), subtract(c, a)
    ap, bp, cp = subtract(p, a), subtract(p, b), subtract(p, c)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return 1, 0, 0
    d3, d4 = dot(ab, bp), dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return 0, 1, 0
    d5, d6 = dot(ab, cp), dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return 0, 0, 1

    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return -d3, d1, 0
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return -d6, 0, d2
    va = d3 * d6 - d5 * d4
    if va <= 0 and d4 >= d3 and d5 >= d6:
        return 0, d5 - d6, d4 - d3
    return va, vb, vc


@dataclass(frozen=True)
class Projection:
    face: int
    weights: tuple[int, int, int]
    position: tuple[int, int, int]
    delta: tuple[int, int, int]
    denominator: int
    squared: int
    inside: bool | None

    def precedes(self, other):
        """Compare exact squared distances, breaking ties by source row."""
        if other is None:
            return True
        left = self.squared * other.denominator**2
        right = other.squared * self.denominator**2
        return left < right or (left == right and self.face < other.face)

    def result(self):
        distance = hypot(*(v / self.denominator for v in self.delta))
        if not isfinite(distance) or (distance == 0 and self.squared):
            raise ValueError("distance outside floating-point range")
        closest = tuple(v / self.denominator for v in self.position)
        total = sum(self.weights)
        return distance, closest, tuple(w / total for w in self.weights)


def project(triangle, point, face):
    """Exact projection on a triangle with its component's positive winding."""
    points, scale = lattice(chain(triangle, (point,)))
    a, b, c, p = points
    weights = _weights(a, b, c, p)
    total = sum(weights)
    position = tuple(dot(weights, column) for column in zip(a, b, c, strict=True))
    delta = tuple(total * x - y for x, y in zip(p, position, strict=True))
    squared = dot(delta, delta)
    # A nearest point in a face interior has a unique local sidedness.
    # Edges and vertices require a separate containment test.
    inside = dot(normal((a, b, c)), delta) < 0 if squared and all(weights) else None
    return Projection(face, weights, position, delta, scale * total, squared, inside)
